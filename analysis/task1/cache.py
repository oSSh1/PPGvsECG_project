"""Подготовка одной ночи: всё, что не зависит от варианта обработки ФПГ.

ЭКГ, общая маска, маска задачи 1 и маска качества ФПГ считаются один раз на
ночь. Перебор вариантов (В1–В4) меняет только удары ФПГ и всё, что после них,
поэтому без этого кеша каждый вариант заново детектировал ЭКГ (12 с) и считал
качество ФПГ (11 с) — на 16 сочетаний это часы вместо минут.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from analysis.common.ecg.detector import ecg_detector
from analysis.common.marking.common_mask import discover_events, mark_common
from analysis.common.pairs.labels import annotate_pairs
from analysis.common.pairs.match import PairConfig, match_beats
from analysis.common.ppg.run import ppg_quality_intervals, process_ppg_night
from analysis.common.sync.sync import load_stream
from analysis.task1.mask.build_mask import MaskConfig, build_mask, mask_to_intervals
from analysis.task1.mask.ecg_reliability import (
    ReliabilityConfig,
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


@dataclass
class NightData:
    """Всё, что считается один раз на ночь."""

    night: str
    common: pd.DataFrame
    ecg_stream: dict
    r_peaks: np.ndarray
    normality: np.ndarray
    reliable: np.ndarray
    second_peaks: np.ndarray
    mask: pd.DataFrame
    intervals: pd.DataFrame
    ppg_gaps: pd.DataFrame
    cfg: dict
    extra: dict = field(default_factory=dict)

    @property
    def mask_stats(self) -> dict:
        mask = self.mask
        return {
            "seconds": len(mask),
            "candidate_seconds": int(mask["candidate"].sum()),
            "candidate_share": float(mask["candidate"].mean()),
            "sleep_share": float(mask["sleep"].mean()),
            "rest_share": float(mask["rest"].mean()),
            "ecg_ok_share": float(mask["ecg_ok"].mean()),
            "ppg_ok_share": float(mask["ppg_ok"].mean()),
            "ectopic_share": float(1 - mask["no_ectopic"].mean()),
            "ecg_reliable_share": float(mask["ecg_reliable"].mean()),
        }


def _reliable_seconds(
    mask: pd.DataFrame,
    r_peaks_ns: np.ndarray,
    reliable: np.ndarray,
) -> np.ndarray:
    """Секунды, где есть хотя бы один подтверждённый удар ЭКГ."""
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


def prepare_night(night: str, cfg: dict) -> NightData:
    """Считает всё, не зависящее от варианта обработки ФПГ."""
    windows_cfg = WindowConfig.from_config(cfg.get("windows"))

    ecg = load_stream(night, "H10", "ecg")
    ppg = load_stream(night, "Verity", "ppg")
    gyro = load_stream(night, "Verity", "gyro")
    verity_acc = load_stream(night, "Verity", "acc")
    h10_acc = load_stream(night, "H10", "acc")

    common = mark_common(
        ecg,
        ppg,
        gyro,
        verity_acc=verity_acc,
        h10_acc=h10_acc,
        events_csv=discover_events(night),
    )

    ecg_result = ecg_detector(night)
    # detector.py не гарантирует порядок ударов между кусками: на p1_n02 и
    # p1_n03 массив не отсортирован. Сортируем у себя вместе с метками.
    raw = np.asarray(ecg_result["r_peaks"], dtype=np.int64)
    order = np.argsort(raw, kind="stable")
    r_peaks = raw[order]
    normality = np.asarray(ecg_result["normality_RR"], dtype=int)[order]

    ecg_frame = pd.DataFrame(
        {
            "t_ns": np.asarray(ecg["t_ns"], dtype=np.int64),
            "values": np.asarray(ecg["values"]).ravel(),
        }
    )
    rel_cfg = ReliabilityConfig.from_config(cfg["ecg"])
    second = sleepecg_peaks_ns(ecg_frame, ecg["gaps"], ecg["fs_hz"], rel_cfg)
    reliable = agree(r_peaks, second, rel_cfg)

    ppg_gaps = ppg_quality_intervals(night)
    mask = build_mask(
        common_mask=common,
        ecg_quality_gaps=ecg_result["gaps"],
        ppg_quality_gaps=ppg_gaps,
        r_peaks_ns=r_peaks,
        normality_rr=normality,
        cfg=MaskConfig.from_config(cfg.get("mask")),
    )
    # «ЭКГ надёжна» — часть маски задачи 1, как в постановке.
    mask["ecg_reliable"] = _reliable_seconds(mask, r_peaks, reliable)
    mask["candidate"] = mask["candidate"] & mask["ecg_reliable"]
    intervals = mask_to_intervals(mask, merge_gap_s=windows_cfg.merge_gap_s)

    return NightData(
        night=night,
        common=common,
        ecg_stream=ecg,
        r_peaks=r_peaks,
        normality=normality,
        reliable=reliable,
        second_peaks=second,
        mask=mask,
        intervals=intervals,
        ppg_gaps=ppg_gaps,
        cfg=cfg,
        extra={"ecg_result": ecg_result},
    )


def run_variant(
    data: NightData,
    *,
    channel: str = "best",
    rate_hz: int = 175,
    interpolation: str = "parabola",
    band_hz: tuple[float, float] = (0.5, 8),
    fiducial: str = "maxd",
) -> dict:
    """Пары и метрики одного варианта на уже подготовленной ночи."""
    cfg = data.cfg
    windows_cfg = WindowConfig.from_config(cfg.get("windows"))

    ppg_beats = process_ppg_night(
        data.night,
        channel=channel,
        rate_hz=rate_hz,
        interpolation=interpolation,
        band_hz=band_hz,
        fiducial=fiducial,
    )
    pairs = match_beats(
        data.r_peaks,
        ppg_beats,
        config=PairConfig.from_config(cfg["pairs"]),
    )
    pairs = annotate_pairs(
        pairs,
        common_mask=data.common,
        reliable=data.reliable,
        r_peaks_ns=data.r_peaks,
    )
    pairs_in_mask = beats_in_mask(pairs, data.intervals)

    windows = build_windows(data.intervals, cfg=windows_cfg)
    share = removed_share_per_window(pairs_in_mask, windows, mask=data.mask)
    window_table = compare_segments(
        [
            segments_from_pairs(pairs_in_mask, int(start), int(end))
            for start, end in zip(windows["start_ns"], windows["end_ns"])
        ],
        windows,
        removed_share=share,
        cfg=windows_cfg,
    )

    return {
        "night": data.night,
        "variant": {
            "channel": channel,
            "rate_hz": rate_hz,
            "interpolation": interpolation,
            "band_hz": list(band_hz),
            "fiducial": fiducial,
        },
        "mask_stats": data.mask_stats,
        "ecg_beats": int(data.r_peaks.size),
        "ppg_beats": int(np.asarray(ppg_beats).size),
        "ecg_reliable": agreement_summary(
            data.r_peaks, data.second_peaks, ReliabilityConfig.from_config(data.cfg["ecg"])
        ),
        "pairs": pairs,
        "pairs_in_mask": pairs_in_mask,
        "beat_metrics_all": beat_metrics(pairs),
        "beat_metrics_masked": beat_metrics(pairs_in_mask),
        "pat": pat_summary(pairs_in_mask),
        "windows": window_table,
        "window_summary": summarize_windows(window_table),
        "segments": {
            name: int((pairs["segment"] == name).sum())
            for name in ("rest", "motion", "outside_sleep", "unknown")
        },
    }
