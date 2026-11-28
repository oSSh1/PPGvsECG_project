"""Одна ночь Verity → времена ударов выбранного варианта ФПГ.

CLI: uv run python -m analysis.common.ppg.run --night p1_n01 --rate-hz 44 --interpolation none
Один вариант: process_ppg_night("p1_n01", channel="mean"). По умолчанию — best.
Сетка В3: process_ppg_grid("p1_n01", rates_hz=(175, 44), interpolations=("none", "parabola")).
Шаги: выбор каналов → частота → фильтр/волны/опорная точка → уточнение → median.
Маска исключения: ppg_quality_intervals("p1_n01"), независимо от варианта.
Python возвращает массивы в память, CLI выводит число ударов для каждого варианта.
"""

import argparse
from collections.abc import Iterable
from functools import partial

import neurokit2 as nk
import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray

from analysis.common.ppg.channels import (
    CHANNEL_MODES,
    CHANNELS,
    channel_quality,
    detect_channel_modes,
)
from analysis.common.ppg.reference_core import (
    BANDS_HZ,
    FIDUCIALS,
    detect_waves,
    locate_points,
    prepare_block,
)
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

VariantKey = tuple[str, int, str, tuple[float, float], str]


def _stream_arrays(stream):
    """Массивы load_stream; ambient не участвует в обработке ФПГ."""
    t_ns, values = np.asarray(stream["t_ns"]), np.asarray(stream["values"])
    columns, fs = list(stream["columns"]), float(stream["fs_hz"])
    if values.shape != (len(t_ns), len(columns)):
        raise ValueError(
            "Размер массива отсчётов не соответствует времени и списку каналов"
        )
    if any(name not in columns for name in CHANNELS):
        raise ValueError(f"Ожидаются три оптических канала: {CHANNELS}")
    signals = [values[:, columns.index(name)] for name in CHANNELS]
    return t_ns, signals, fs, native_blocks(t_ns, fs)


def _define_quality_mask(stream: dict, cfg) -> pd.DataFrame:
    """Общая оценка форм волн: best на исходной частоте, по систолическим пикам.

    Фильтрация и детекция идут внутри непрерывных блоков. Окно, пересекающее
    разрыв, и неполное последнее окно непригодны. Выбор maxd/интерполяции
    экспериментального конвейера не меняет эту маску.
    """
    t_ns, signals, fs_hz, blocks = _stream_arrays(stream)
    quality_window_s = cfg["quality_window_s"]
    beat_similarity_min = cfg["beat_similarity_min"]
    template_similarity_min = cfg["template_similarity_min"]
    min_beats = cfg.get("min_beats_per_window", 5)
    if not np.isfinite(quality_window_s) or quality_window_s <= 0:
        raise ValueError("Окно качества должно быть положительным")
    if not (0 <= beat_similarity_min <= 1 and 0 <= template_similarity_min <= 1):
        raise ValueError("Пороги сходства должны быть от 0 до 1")
    if min_beats < 3:
        raise ValueError("Для шаблона нужны минимум три удара")

    if len(t_ns) == 0:
        return pd.DataFrame(
            {
                "start_ns": np.empty(0, dtype=np.int64),
                "end_ns": np.empty(0, dtype=np.int64),
                "quality": np.empty(0, dtype=object),
            }
        )

    window_ns = round(quality_window_s * 1e9)
    recording_end_ns = t_ns[-1] + round(1e9 / fs_hz)
    start_ns = np.arange(t_ns[0], recording_end_ns, window_ns, dtype=np.int64)
    end_ns = np.minimum(start_ns + window_ns, recording_end_ns)
    quality = np.full(len(start_ns), "Unacceptable", dtype=object)

    scores = channel_quality(signals, blocks, fs_hz)
    signal = signals[int(np.argmax(scores.night))]
    for block in blocks:
        t = t_ns[block]
        wave, peaks = detect_waves(
            signal[block], fs_hz, cfg["band_hz"], cfg["detector_refractory_s"]
        )
        if not len(peaks):
            continue
        first = start_ns.searchsorted(t[0])
        stop = end_ns.searchsorted(t[-1] + round(1e9 / fs_hz), side="right")
        for k in range(first, stop):
            if end_ns[k] - start_ns[k] != window_ns:
                continue
            lo, hi = t.searchsorted([start_ns[k], end_ns[k]])
            left, right = peaks.searchsorted([lo, hi])
            indices = peaks[left:right] - lo
            if len(indices) < min_beats:
                continue
            q = np.asarray(
                nk.ppg_quality(
                    wave[lo:hi],
                    peaks=indices,
                    sampling_rate=fs_hz,
                    method="templatematch",
                ),
                dtype=float,
            )
            # NeuroKit возвращает оценку каждого отсчёта; порог в конфиге
            # относится к доле УДАРОВ, поэтому берём оценки в их пиках.
            q = q[indices]
            fraction = np.mean(np.isfinite(q) & (q >= beat_similarity_min))
            if fraction >= template_similarity_min:
                quality[k] = "Acceptable"

    return pd.DataFrame(
        {
            "start_ns": start_ns,
            "end_ns": end_ns,
            "quality": quality,
        }
    )


def _merge_intervals(
    intervals: pd.DataFrame,
    quality_window_s: float,
) -> pd.DataFrame:
    """Объединяет плохие интервалы через промежутки до четырёх окон включительно.

    Промежуток между ними тоже становится исключённым: при окне 16 с это
    удаляет хорошие участки длительностью до 64 с между плохими участками.
    """
    if intervals.empty:
        return pd.DataFrame(columns=["start_ns", "end_ns"], dtype=np.int64)

    window_ns = round(quality_window_s * 1e9)
    # Сортировка обязательна для корректного последовательного слияния
    sorted_intervals = intervals.sort_values("start_ns", kind="mergesort")

    merged = []
    for row in sorted_intervals.itertuples(index=False):
        if merged and row.start_ns - merged[-1][1] <= 4 * window_ns:
            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], row.end_ns),
            )
        else:
            merged.append((row.start_ns, row.end_ns))

    return pd.DataFrame(merged, columns=["start_ns", "end_ns"], dtype=np.int64)


def ppg_quality_intervals(night: str) -> pd.DataFrame:
    """Общая маска ИСКЛЮЧЕНИЯ: участки плохого качества, независимо от варианта.

    DataFrame: start_ns, end_ns (int64), полуоткрытые интервалы на шкале ЭКГ.
    Интервалы объединены через промежутки до 4 × quality_window_s включительно
    (сейчас 64 с); эти промежутки тоже исключены. Пустая таблица означает
    отсутствие исключений внутри записи, но не подтверждает наличие записи.
    Результат остаётся в памяти и не применяется к process_ppg_night автоматически.
    """
    stream = load_stream(night, "Verity", "ppg")
    cfg = yaml.safe_load(
        (ROOT / "analysis/config/v0.yaml").read_text(encoding="utf-8")
    )["ppg"]
    quality_window_s = cfg["quality_window_s"]

    quality = _define_quality_mask(
        stream,
        cfg,
    )

    intervals = quality.loc[
        quality["quality"] == "Unacceptable",
        ["start_ns", "end_ns"],
    ].sort_values("start_ns")

    return _merge_intervals(intervals, quality_window_s)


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


def _beat_times(t, signal, *, fs, cfg, rate, methods, bands, fiducials):
    if len(signal) < 3 or signal.max() == signal.min():
        return {
            (band, fiducial, method): np.empty(0, dtype=np.int64)
            for band in bands
            for fiducial in fiducials
            for method in methods
        }
    signal = at_rate(signal, rate, len(t))
    result = {}
    for band in bands:
        # Прореживание общее для полос, фильтр и волны — общие для точек В1.
        waves = prepare_block(t, signal, fs, band, cfg["detector_refractory_s"])
        for fiducial in fiducials:
            points = locate_points(waves, fiducial)
            for method in methods:
                result[band, fiducial, method] = refine_times(
                    t, points.feature, points.indices, method, levels=points.levels
                )
    return result


def _process_grid(
    stream, cfg, modes, rates, methods, *, bands=None, fiducials=None, window_ns=None
):
    bands, fiducials = _reference_options(
        (cfg["band_hz"],) if bands is None else bands,
        (cfg["fiducial"],) if fiducials is None else fiducials,
    )
    t_ns, signals, fs, blocks = _stream_arrays(stream)
    needs_quality = any(m in ("best", "best_window", "snr") for m in modes)
    quality = channel_quality(signals, blocks, fs) if needs_quality else None
    parts = {
        (mode, rate, method, band, fiducial): []
        for mode in modes
        for rate in rates
        for method in methods
        for band in bands
        for fiducial in fiducials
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
                bands=bands,
                fiducials=fiducials,
            )
            for mode, by_method in detect_channel_modes(raw, modes, quality, k, detect):
                for (band, fiducial, method), times in by_method.items():
                    if window_ns is not None:
                        lo, hi = times.searchsorted(window_ns)
                        times = times[lo:hi]
                    parts[mode, rate, method, band, fiducial].append(times)
    return {
        key: np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)
        for key, chunks in parts.items()
    }


def process_v0(stream, cfg) -> NDArray[np.int64]:
    """Вариант из v0.yaml на уже загруженном потоке."""
    modes, rates, methods = _grid_options(
        (cfg["channels"],), (cfg["rate_hz"],), (cfg["interpolation"],)
    )
    return next(iter(_process_grid(stream, cfg, modes, rates, methods).values()))


def _grid_options(channels, rates_hz, interpolations):
    modes = _modes(channels)
    rates = tuple(dict.fromkeys(rates_hz))
    if not rates or any(
        not isinstance(r, (int, np.integer)) or not 25 <= r <= NATIVE_HZ for r in rates
    ):
        raise ValueError("rate_hz: ожидается целая номинальная частота от 25 до 175 Гц")
    if isinstance(interpolations, str):
        raise TypeError("Для сетки передайте список методов, например ['none']")
    methods = tuple(dict.fromkeys(interpolations))
    if not methods or any(m not in INTERPOLATIONS for m in methods):
        raise ValueError(f"Интерполяция: выберите из {', '.join(INTERPOLATIONS)}")
    return modes, rates, methods


def _reference_options(bands_hz, fiducials):
    try:
        bands = tuple(dict.fromkeys(tuple(b) for b in bands_hz))
    except TypeError as exc:
        raise ValueError("bands_hz: нужен список пар, например [(0.5, 8)]") from exc
    if not bands or any(b not in BANDS_HZ for b in bands):
        raise ValueError(f"band_hz: выберите полосу из {BANDS_HZ}")
    if isinstance(fiducials, str):
        raise TypeError("Для сетки передайте список точек, например ['maxd']")
    points = tuple(dict.fromkeys(fiducials))
    if not points or any(p not in FIDUCIALS for p in points):
        raise ValueError(f"fiducial: выберите из {FIDUCIALS}")
    return bands, points


def process_ppg_grid(
    night: str,
    *,
    channels: Iterable[str] = ("best",),
    rates_hz: Iterable[int] = STUDY_RATES,
    interpolations: Iterable[str] = INTERPOLATIONS,
    bands_hz: Iterable[tuple[float, float]] = ((0.5, 8),),
    fiducials: Iterable[str] = ("maxd",),
) -> dict[VariantKey, NDArray[np.int64]]:
    """Одна загрузка ночи, все сочетания В1–В4.

    Ключ: (channel, rate_hz, interpolation, band_hz, fiducial).
    Для всех В2–В1 передайте bands_hz=BANDS_HZ, fiducials=FIDUCIALS.
    Качество каналов фиксируется на исходной записи. При смене интерполяции
    используем те же кандидаты детектора. Детекция при разных частотах независима.
    """
    modes, rates, methods = _grid_options(channels, rates_hz, interpolations)
    bands, points = _reference_options(bands_hz, fiducials)
    cfg = yaml.safe_load(
        (ROOT / "analysis/config/v0.yaml").read_text(encoding="utf-8")
    )["ppg"]
    return _process_grid(
        load_stream(night, "Verity", "ppg"),
        cfg,
        modes,
        rates,
        methods,
        bands=bands,
        fiducials=points,
    )


def process_ppg_variants(
    night: str,
    *,
    channels: Iterable[str] = CHANNEL_MODES,
    rate_hz: int = 175,
    interpolation: str = "none",
    band_hz: tuple[float, float] = (0.5, 8),
    fiducial: str = "maxd",
) -> dict[str, NDArray[np.int64]]:
    """Сравнить каналы при фиксированных частоте и интерполяции; ключ — канал."""
    grid = process_ppg_grid(
        night,
        channels=channels,
        rates_hz=(rate_hz,),
        interpolations=(interpolation,),
        bands_hz=(band_hz,),
        fiducials=(fiducial,),
    )
    return {key[0]: result for key, result in grid.items()}


def process_ppg_night(
    night: str,
    *,
    channel: str = "best",
    rate_hz: int = 175,
    interpolation: str = "none",
    band_hz: tuple[float, float] = (0.5, 8),
    fiducial: str = "maxd",
) -> NDArray[np.int64]:
    """Времена выбранной опорной точки: массив (N,), int64, нс на шкале ЭКГ.

    rate_hz задаёт прореживание ДО фильтра/детектора; interpolation уточняет
    выбранную точку ПОСЛЕ детектора. 175 сохраняет исходную сетку.
    maxd — максимум производной; peak — вершина волны; onset — минимум;
    midpoint — первое пересечение половины высоты переднего фронта.
    Качество оценивается отдельно; здесь удары по маске не отбрасываются.
    """
    grid = process_ppg_grid(
        night,
        channels=(channel,),
        rates_hz=(rate_hz,),
        interpolations=(interpolation,),
        bands_hz=(band_hz,),
        fiducials=(fiducial,),
    )
    return next(iter(grid.values()))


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
        "--interpolation", nargs="+", choices=INTERPOLATIONS, default=["none"]
    )
    parser.add_argument(
        "--band-hz",
        nargs=2,
        type=float,
        action="append",
        metavar=("LOW", "HIGH"),
        help="полоса, например --band-hz 0.3 4; можно повторить",
    )
    parser.add_argument("--fiducial", nargs="+", choices=FIDUCIALS, default=["maxd"])
    args = parser.parse_args()
    modes = CHANNEL_MODES if args.channel == "all" else (args.channel,)
    grid = process_ppg_grid(
        args.night,
        channels=modes,
        rates_hz=args.rate_hz,
        interpolations=args.interpolation,
        bands_hz=args.band_hz or ((0.5, 8),),
        fiducials=args.fiducial,
    )
    for (channel, rate, method, band, fiducial), beat_times_ns in grid.items():
        print(
            f"{args.night}: {channel}, {rate} Гц, {method}, {band} Гц, {fiducial} — ударов: {len(beat_times_ns)}"
        )


if __name__ == "__main__":
    main()
