"""Одна ночь Verity → времена ударов выбранного варианта ФПГ.

CLI: uv run python -m analysis.common.ppg.run --night p1_n01 --rate-hz 44 --interpolation parabola
Один вариант: process_ppg_night("p1_n01", channel="mean"). По умолчанию — best.
Сетка В3: process_ppg_grid("p1_n01", rates_hz=(175, 44), interpolations=("none", "parabola")).
Общая маска ночи: ppg_quality_intervals("p1_n01"), независимо от варианта.
Python возвращает массивы в память, CLI выводит число ударов для каждого варианта.
"""

import argparse
from collections.abc import Iterable
from functools import partial

import numpy as np
import yaml
from numpy.typing import NDArray

from analysis.common.ppg.channels import (
    CHANNEL_MODES,
    CHANNELS,
    channel_quality,
    detect_channel_modes,
)
from analysis.common.ppg.reference_core import detect_block
from analysis.common.ppg.timing import (
    INTERPOLATIONS,
    NATIVE_HZ,
    STUDY_RATES,
    at_rate,
    native_blocks,
    rate_grid,
    refine_times,
)
from analysis.common.sync.sync import ROOT, load_stream

V0_STEPS = "maxd_0.5-8_175_parabola"
V0_VARIANT = f"best_{V0_STEPS}"


def ppg_quality_intervals(night: str) -> NDArray[np.int64] | None:
    """Общие для вариантов участки хорошего ФПГ за ночь на шкале ЭКГ, в нс.

    Пока критерии не реализованы, возвращает None (качество не оценивалось).
    После оценки результат — массив (K, 2) интервалов [начало, конец);
    пустой массив (0, 2) означает, что хороших участков не найдено.
    """
    return None


def _modes(channels):
    if isinstance(channels, str):
        raise TypeError(
            "Для группы передайте список каналов, например ['best', 'mean']"
        )
    modes = tuple(dict.fromkeys(channels))
    if not modes or any(m not in CHANNEL_MODES for m in modes):
        raise ValueError(
            f"Укажите один или несколько вариантов: {', '.join(CHANNEL_MODES)}"
        )
    return modes


def _beat_times(t, signal, *, fs, cfg, rate, methods):
    if len(signal) < 3 or signal.max() == signal.min():
        return {method: np.empty(0, dtype=np.int64) for method in methods}
    signal = at_rate(signal, rate, len(t))
    feature, indices = detect_block(
        t, signal, fs, cfg["band_hz"], cfg["detector_refractory_s"]
    )
    indices = np.asarray(indices, dtype=np.intp)
    return {method: refine_times(t, feature, indices, method) for method in methods}


def _process_grid(stream, cfg, modes, rates, methods, *, window_ns=None):
    if (
        cfg["channels"],
        cfg["fiducial"],
        cfg["band_hz"],
        cfg["rate_hz"],
        cfg["interpolation"],
        cfg["variant"],
    ) != ("best", "maxd", [0.5, 8], 175, "parabola", V0_VARIANT):
        raise ValueError("Для В3–В4 ожидаются базовые настройки v0")
    t_ns, values = np.asarray(stream["t_ns"]), np.asarray(stream["values"])
    columns, fs = list(stream["columns"]), float(stream["fs_hz"])
    if values.shape != (len(t_ns), len(columns)):
        raise ValueError(
            "Размер массива отсчётов не соответствует времени и списку каналов"
        )
    signals = [values[:, columns.index(name)] for name in CHANNELS]
    blocks = native_blocks(t_ns, fs)
    needs_quality = any(m in ("best", "best_window", "snr") for m in modes)
    quality = channel_quality(signals, blocks, fs) if needs_quality else None
    parts = {
        (mode, rate, method): []
        for mode in modes
        for rate in rates
        for method in methods
    }
    for k, block in enumerate(blocks):
        # Для просмотра фрагмента обрабатываем целиком затронутые блоки:
        # границы фильтра и исходная сетка прореживания совпадают с расчётом ночи.
        if window_ns is not None and (
            t_ns[block.stop - 1] < window_ns[0] or t_ns[block.start] >= window_ns[1]
        ):
            continue
        raw = [x[block] for x in signals]
        for rate in rates:
            t = rate_grid(t_ns[block], rate)
            detect = partial(
                _beat_times,
                t,
                fs=fs * (rate / NATIVE_HZ),
                cfg=cfg,
                rate=rate,
                methods=methods,
            )
            for mode, by_method in detect_channel_modes(raw, modes, quality, k, detect):
                for method, times in by_method.items():
                    if window_ns is not None:
                        lo, hi = times.searchsorted(window_ns)
                        times = times[lo:hi]
                    parts[mode, rate, method].append(times)
    return {
        key: np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)
        for key, chunks in parts.items()
    }


def process_v0(stream, cfg) -> NDArray[np.int64]:
    """Исходный v0 на уже загруженном потоке."""
    return _process_grid(stream, cfg, ("best",), (175,), ("parabola",))[
        "best", 175, "parabola"
    ]


def _grid_options(channels, rates_hz, interpolations):
    modes = _modes(channels)
    rates = tuple(dict.fromkeys(rates_hz))
    if not rates or any(
        not isinstance(r, (int, np.integer)) or not 25 <= r <= NATIVE_HZ for r in rates
    ):
        raise ValueError("rate_hz: ожидается целая номинальная частота от 25 до 175 Гц")
    if isinstance(interpolations, str):
        raise TypeError("Для сетки передайте список методов, например ['parabola']")
    methods = tuple(dict.fromkeys(interpolations))
    if not methods or any(m not in INTERPOLATIONS for m in methods):
        raise ValueError(f"Интерполяция: выберите из {', '.join(INTERPOLATIONS)}")
    return modes, rates, methods


def process_ppg_grid(
    night: str,
    *,
    channels: Iterable[str] = ("best",),
    rates_hz: Iterable[int] = STUDY_RATES,
    interpolations: Iterable[str] = INTERPOLATIONS,
) -> dict[tuple[str, int, str], NDArray[np.int64]]:
    """Одна загрузка ночи. Ключ результата: (канал, номинальная частота, интерполяция).
    Качество каналов фиксируется на исходной записи. При смене интерполяции
    используем те же кандидаты детектора. Детекция при разных частотах независима.
    """
    modes, rates, methods = _grid_options(channels, rates_hz, interpolations)
    cfg = yaml.safe_load((ROOT / "analysis/config/v0.yaml").read_text())["ppg"]
    return _process_grid(
        load_stream(night, "Verity", "ppg"), cfg, modes, rates, methods
    )


def process_ppg_variants(
    night: str,
    *,
    channels: Iterable[str] = CHANNEL_MODES,
    rate_hz: int = 175,
    interpolation: str = "parabola",
) -> dict[str, NDArray[np.int64]]:
    """Сравнить каналы при фиксированных частоте и интерполяции; ключ — канал."""
    grid = process_ppg_grid(
        night, channels=channels, rates_hz=(rate_hz,), interpolations=(interpolation,)
    )
    return {channel: result for (channel, _, _), result in grid.items()}


def process_ppg_night(
    night: str,
    *,
    channel: str = "best",
    rate_hz: int = 175,
    interpolation: str = "parabola",
) -> NDArray[np.int64]:
    """Времена найденных ударов по возрастанию: массив (N,), int64, нс на шкале ЭКГ."""
    grid = process_ppg_grid(
        night, channels=(channel,), rates_hz=(rate_hz,), interpolations=(interpolation,)
    )
    return grid[channel, rate_hz, interpolation]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--night", required=True, help="код ночи из analysis/config/nights.yaml"
    )
    parser.add_argument("--channel", default="best", choices=(*CHANNEL_MODES, "all"))
    parser.add_argument(
        "--rate-hz",
        nargs="+",
        type=int,
        default=[NATIVE_HZ],
        help="номинальные частоты (25–175 Гц)",
    )
    parser.add_argument(
        "--interpolation", nargs="+", choices=INTERPOLATIONS, default=["parabola"]
    )
    args = parser.parse_args()
    modes = CHANNEL_MODES if args.channel == "all" else (args.channel,)
    grid = process_ppg_grid(
        args.night,
        channels=modes,
        rates_hz=args.rate_hz,
        interpolations=args.interpolation,
    )
    for (channel, rate, method), beat_times_ns in grid.items():
        print(
            f"{args.night}: {channel}, {rate} Гц, {method} — ударов: {len(beat_times_ns)}"
        )


if __name__ == "__main__":
    main()
