"""Полный расчёт одной ночи для одного варианта обработки ФПГ.

Собирает вместе результаты чужих модулей и наш слой:

1. общая маска (сон, покой, наличие сигналов) — `common_mask.mark_common`;
2. удары ЭКГ и качество — `ecg.detector.ecg_detector`;
3. маска задачи 1 — `task1.mask.build_mask`;
4. удары ФПГ выбранного варианта — `ppg.run.process_ppg_night`;
5. таблица пар — `pairs.match.match_beats`;
6. метрики ударов и окон.

Запуск:

    .tools/uv run python -m analysis.task1.night p1_n01
    .tools/uv run python -m analysis.task1.night p1_n01 --channel best --rate-hz 44

Результаты остаются в памяти; печатается сводка. Файлы не сохраняются.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from analysis.common.ecg.detector import ecg_detector
from analysis.common.marking.common_mask import discover_events, mark_common
from analysis.common.pairs.labels import annotate_pairs
from analysis.common.pairs.match import PairConfig, match_beats
from analysis.common.ppg.run import ppg_quality_intervals, process_ppg_night
from analysis.common.sync.sync import load_stream
from analysis.task1.mask.build_mask import (
    MaskConfig,
    build_mask,
    mask_to_intervals,
)
from analysis.task1.mask.ecg_reliability import (
    agree,
    agreement_summary,
    sleepecg_peaks_ns,
)
from analysis.task1.metrics.beats.metrics import (
    beat_metrics,
    beats_in_mask,
    pat_summary,
)
from analysis.task1.metrics.windows.metrics import (
    WindowConfig,
    build_windows,
    compare_segments,
    removed_share_per_window,
    segments_from_pairs,
    summarize_windows,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "analysis/config/v0.yaml"


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _reliable_seconds(
    mask: pd.DataFrame,
    r_peaks_ns: np.ndarray,
    reliable: np.ndarray,
) -> np.ndarray:
    """Секунды, где есть хотя бы один подтверждённый удар ЭКГ.

    Второй детектор срывается на шумных участках (на `p1_n02` — 41 % ночи).
    Считать там удары «надёжными по молчанию» нельзя, поэтому секунда без
    подтверждённых ударов выпадает из маски.
    """
    r = np.asarray(r_peaks_ns, dtype=np.int64)
    flags = np.asarray(reliable, dtype=bool)
    result = np.zeros(len(mask), dtype=bool)
    if r.size == 0 or flags.size != r.size:
        return result
    starts = mask["start_ns"].to_numpy(np.int64)
    ends = mask["end_ns"].to_numpy(np.int64)
    good = np.sort(r[flags])
    if good.size == 0:
        return result
    lo = np.searchsorted(good, starts, side="left")
    hi = np.searchsorted(good, ends, side="left")
    return hi > lo


def night_columns(night: str, cfg: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Посекундная общая маска ночи. Тяжёлый шаг, кешируется вызывающим."""
    ecg = load_stream(night, "H10", "ecg")
    ppg = load_stream(night, "Verity", "ppg")
    gyro = load_stream(night, "Verity", "gyro")
    verity_acc = load_stream(night, "Verity", "acc")
    h10_acc = load_stream(night, "H10", "acc")
    events = discover_events(night)
    common = mark_common(
        ecg,
        ppg,
        gyro,
        verity_acc=verity_acc,
        h10_acc=h10_acc,
        events_csv=events,
    )
    return common, {"ecg": ecg, "ppg": ppg}


def run_night(
    night: str,
    *,
    channel: str = "best",
    rate_hz: int = 175,
    interpolation: str = "none",
    band_hz: tuple[float, float] = (0.5, 8),
    fiducial: str = "maxd",
    cfg: dict | None = None,
) -> dict:
    """Таблица пар и метрики для одной ночи и одного варианта обработки."""
    cfg = cfg or load_config()
    common, streams = night_columns(night, cfg)
    ecg_stream = streams["ecg"]

    ecg_result = ecg_detector(night)
    # detector.py не гарантирует порядок ударов между кусками: на p1_n02 и
    # p1_n03 массив не отсортирован. Сортируем у себя, чтобы поиск пар не зависел
    # от этой ошибки; исправлять чужой модуль не наше дело.
    raw_peaks = np.asarray(ecg_result["r_peaks"], dtype=np.int64)
    order = np.argsort(raw_peaks, kind="stable")
    r_peaks = raw_peaks[order]
    normality = np.asarray(ecg_result["normality_RR"], dtype=int)[order]

    ppg_gaps = ppg_quality_intervals(night)
    mask = build_mask(
        common_mask=common,
        ecg_quality_gaps=ecg_result["gaps"],
        ppg_quality_gaps=ppg_gaps,
        r_peaks_ns=r_peaks,
        normality_rr=normality,
        cfg=MaskConfig.from_config(cfg.get("mask")),
    )
    ppg_beats = process_ppg_night(
        night,
        channel=channel,
        rate_hz=rate_hz,
        interpolation=interpolation,
        band_hz=band_hz,
        fiducial=fiducial,
    )

    pairs = match_beats(
        r_peaks,
        ppg_beats,
        config=PairConfig.from_config(cfg["pairs"]),
    )

    # Надёжность ЭКГ: второе мнение sleepecg. Пока этого поля нет в
    # detector.py, проверка считается здесь и не меняет чужой модуль.
    ecg_frame = pd.DataFrame(
        {"t_ns": np.asarray(ecg_stream["t_ns"], dtype=np.int64),
         "values": np.asarray(ecg_stream["values"]).ravel()}
    )
    second = sleepecg_peaks_ns(ecg_frame, ecg_stream["gaps"], ecg_stream["fs_hz"])
    reliable = agree(r_peaks, second)
    pairs_annotated = annotate_pairs(
        pairs,
        common_mask=common,
        reliable=reliable,
        r_peaks_ns=r_peaks,
    )
    # По постановке «ЭКГ надёжна» — часть маски задачи 1, а не отдельная
    # метрика: считаем только участки, где оба детектора согласны.
    mask["ecg_reliable"] = _reliable_seconds(mask, r_peaks, reliable)
    mask["candidate"] = mask["candidate"] & mask["ecg_reliable"]
    intervals = mask_to_intervals(
        mask, merge_gap_s=WindowConfig.from_config(cfg.get("windows")).merge_gap_s
    )

    pairs_in_mask = beats_in_mask(pairs_annotated, intervals)
    pairs_reliable = pairs_in_mask.loc[pairs_in_mask["ecg_reliable"]]

    windows = build_windows(intervals, cfg=WindowConfig.from_config(cfg.get("windows")))
    share = removed_share_per_window(pairs_in_mask, windows, mask=mask)
    window_table = compare_segments(
        [segments_from_pairs(pairs_in_mask, int(s), int(e)) for s, e in
         zip(windows["start_ns"], windows["end_ns"])],
        windows,
        removed_share=share,
        cfg=WindowConfig.from_config(cfg.get("windows")),
    )

    return {
        "night": night,
        "variant": {
            "channel": channel,
            "rate_hz": rate_hz,
            "interpolation": interpolation,
            "band_hz": list(band_hz),
            "fiducial": fiducial,
        },
        "mask": mask,
        "mask_intervals": intervals,
        "mask_stats": {
            "seconds": len(mask),
            "candidate_seconds": int(mask["candidate"].sum()),
            "candidate_share": float(mask["candidate"].mean()),
            "sleep_share": float(mask["sleep"].mean()),
            "rest_share": float(mask["rest"].mean()),
            "ecg_ok_share": float(mask["ecg_ok"].mean()),
            "ppg_ok_share": float(mask["ppg_ok"].mean()),
            "ectopic_share": float(1 - mask["no_ectopic"].mean()),
        },
        "ecg_beats": int(r_peaks.size),
        "ppg_beats": int(np.asarray(ppg_beats).size),
        "ecg_reliable": agreement_summary(r_peaks, second),
        "pairs": pairs_annotated,
        "pairs_in_mask": pairs_in_mask,
        "pairs_reliable": pairs_reliable,
        "beat_metrics_all": beat_metrics(pairs_annotated),
        "beat_metrics_masked": beat_metrics(pairs_in_mask),
        "beat_metrics_reliable": beat_metrics(pairs_reliable) if len(pairs_reliable) else beat_metrics(None),
        "segments": {
            name: int((pairs_annotated["segment"] == name).sum())
            for name in ("rest", "motion", "outside_sleep", "unknown")
        },
        "pat": pat_summary(pairs_in_mask),
        "windows": window_table,
        "window_summary": summarize_windows(window_table),
        "config": asdict(PairConfig.from_config(cfg["pairs"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("night", help="код ночи из analysis/config/nights.yaml")
    parser.add_argument("--channel", default="best")
    parser.add_argument("--rate-hz", type=int, default=175)
    parser.add_argument(
        "--interpolation",
        default="none",
        choices=("none", "parabola", "spline", "upsample"),
    )
    parser.add_argument("--band-hz", nargs=2, type=float, default=[0.5, 8.0])
    parser.add_argument("--fiducial", default="maxd")
    args = parser.parse_args()

    result = run_night(
        args.night,
        channel=args.channel,
        rate_hz=args.rate_hz,
        interpolation=args.interpolation,
        band_hz=tuple(args.band_hz),
        fiducial=args.fiducial,
    )
    print(f"Ночь {result['night']}, вариант {result['variant']}")
    stats = result["mask_stats"]
    print(
        "маска: {candidate_seconds} с из {seconds} ({candidate_share:.1%}); "
        "сон {sleep_share:.1%}, покой {rest_share:.1%}, "
        "ЭКГ {ecg_ok_share:.1%}, ФПГ {ppg_ok_share:.1%}, "
        "экстрасистолы {ectopic_share:.1%}".format(**stats)
    )
    print(f"ударов ЭКГ {result['ecg_beats']}, ударов ФПГ {result['ppg_beats']}")
    rel = result["ecg_reliable"]
    print(
        f"надёжность ЭКГ: подтверждено {rel['confirmed']} из {rel['first']} "
        f"({rel['share_reliable']:.1%}), сдвиг {rel['shift_ms']:+.1f} мс, "
        f"согласие {rel['agreement']:.1%}"
    )
    seg = result["segments"]
    print(
        "участки: покой {rest}, движение {motion}, вне сна {outside_sleep}".format(**seg)
    )
    for name in ("beat_metrics_all", "beat_metrics_masked", "beat_metrics_reliable"):
        m = result[name]
        print(
            f"{name}: пар {m['pairs']}, MAE {m['mae_ms']:.1f} мс, "
            f"смещение {m['bias_ms']:.1f}, пропусков {m['missed_per_1000']:.1f}/1000, "
            f"лишних {m['extra_per_1000']:.1f}/1000"
        )
    pat = result["pat"]
    print(
        f"PAT: медиана {pat['pat_median_ms']:.0f} мс, "
        f"межквартильный размах {pat['pat_iqr_ms']:.0f} мс, пар {pat['pat_count']}"
    )
    summary = result["window_summary"]
    if len(summary):
        print("окна:")
        print(summary.to_string(index=False))
    else:
        print("окна: полных 5-минутных окон в маске нет")


if __name__ == "__main__":
    main()
