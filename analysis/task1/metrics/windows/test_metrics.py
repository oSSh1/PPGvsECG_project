"""Проверки метрик окон на данных с известным ответом."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.conftest import window_config
from analysis.task1.metrics.windows.metrics import (
        beats_in_windows,
    build_windows,
    compare_segments,
    heart_rate_bpm,
    hf_power,
    removed_share_per_window,
    rmssd_ms,
    sdnn_ms,
    segments_from_pairs,
    segments_metrics,
    summarize_windows,
    variant_summary,
    window_metrics,
)

NS = 1_000_000_000
MS = 1_000_000


def regular(count=400, rr_ms=1000) -> np.ndarray:
    return 1_700_000_000 * NS + np.arange(count, dtype=np.int64) * rr_ms * MS


def test_build_windows_cuts_full_windows_only():
    intervals = pd.DataFrame(
        {"start_ns": [0], "end_ns": [12 * 60 * NS], "duration_s": [720.0]}
    )
    windows = build_windows(intervals, cfg=window_config(hrv_window_min=5))
    assert len(windows) == 2
    assert (windows["duration_s"] == 300.0).all()


def test_partial_tail_is_dropped():
    intervals = pd.DataFrame(
        {"start_ns": [0], "end_ns": [7 * 60 * NS], "duration_s": [420.0]}
    )
    windows = build_windows(intervals, cfg=window_config(hrv_window_min=5))
    assert len(windows) == 1


def test_heart_rate():
    beats = regular(21, rr_ms=1000)  # 20 интервалов по 1 с
    assert heart_rate_bpm(beats) == pytest.approx(60.0)


def test_rmssd_matches_formula():
    """При известном чередовании RR RMSSD считается точно."""
    rr = np.array([1000, 1020, 1000, 1020, 1000], dtype=np.int64)
    beats = 1_700_000_000 * NS + np.r_[0, np.cumsum(rr)] * MS
    expected = np.sqrt(np.mean(np.diff(rr.astype(float)) ** 2))
    assert rmssd_ms(beats) == pytest.approx(expected)


def test_sdnn_matches_formula():
    rr = np.array([980, 1010, 995, 1025, 990], dtype=np.int64)
    beats = 1_700_000_000 * NS + np.r_[0, np.cumsum(rr)] * MS
    expected = np.std(rr.astype(float), ddof=1)
    assert sdnn_ms(beats) == pytest.approx(expected)


def test_hf_zero_for_constant_rhythm():
    beats = regular(400)
    assert hf_power(beats) == pytest.approx(0.0, abs=1e-6)


def test_hf_sees_respiratory_oscillation():
    """Синус 0.25 Гц в RR даёт заметную мощность в полосе HF."""
    t = np.arange(0, 300, 1.0)
    rr = 1000 + 40 * np.sin(2 * np.pi * 0.25 * t)
    beats = 1_700_000_000 * NS + np.r_[0, np.cumsum(rr)].astype(np.int64) * MS
    power = hf_power(beats)
    assert power > 100


def test_hf_ignores_slow_oscillation():
    """Медленная волна 0.05 Гц лежит вне HF и не должна туда попадать."""
    t = np.arange(0, 600, 1.0)
    rr = 1000 + 60 * np.sin(2 * np.pi * 0.05 * t)
    beats = 1_700_000_000 * NS + np.r_[0, np.cumsum(rr)].astype(np.int64) * MS
    assert hf_power(beats) < 50


def test_beats_are_distributed_by_window():
    beats = regular(700)
    windows = pd.DataFrame(
        {"start_ns": [int(beats[0]), int(beats[300])],
         "end_ns": [int(beats[300]), int(beats[-1]) + NS]}
    )
    split = beats_in_windows(beats, windows)
    assert len(split["beats"].iloc[0]) == 300
    assert len(split["beats"].iloc[1]) == 400


def test_empty_window_is_preserved():
    beats = regular(10)
    windows = pd.DataFrame(
        {"start_ns": [int(beats[-1]) + 10 * NS], "end_ns": [int(beats[-1]) + 310 * NS]}
    )
    split = beats_in_windows(beats, windows)
    assert len(split) == 1
    assert split["beats"].iloc[0].size == 0


def test_segments_break_at_missing_pair():
    """Пропуск браслета рвёт участок и не раздувает RMSSD."""
    beats = regular(400)
    pairs = pd.DataFrame(
        {
            "r_peak_ns": pd.array(beats, dtype="Int64"),
            "ppg_peak_ns": pd.array(beats + 250 * MS, dtype="Int64"),
            "status": ["pair"] * len(beats),
            "pat_ms": 250.0,
        }
    )
    # Убираем удар из середины: браслет его потерял.
    pairs.loc[200, "ppg_peak_ns"] = pd.NA
    pairs.loc[200, "status"] = "miss"

    segments = segments_from_pairs(pairs, int(beats[0]), int(beats[-1]) + NS)
    assert len(segments) == 2

    metrics = segments_metrics(segments, 1)
    assert metrics["rmssd_ms"] < 50


def test_segments_skip_long_ecg_gap():
    """Разрыв детекции ЭКГ тоже рвёт участок."""
    beats = regular(100)
    pairs = pd.DataFrame(
        {
            "r_peak_ns": pd.array(beats, dtype="Int64"),
            "ppg_peak_ns": pd.array(beats + 250 * MS, dtype="Int64"),
            "status": ["pair"] * len(beats),
            "pat_ms": 250.0,
        }
    )
    kept = pairs.drop(index=range(40, 60)).reset_index(drop=True)
    segments = segments_from_pairs(kept, int(beats[0]), int(beats[-1]) + NS)
    assert len(segments) == 2


def test_segments_need_at_least_three_beats():
    beats = regular(10)
    pairs = pd.DataFrame(
        {
            "r_peak_ns": pd.array(beats[:2], dtype="Int64"),
            "ppg_peak_ns": pd.array(beats[:2] + 250 * MS, dtype="Int64"),
            "status": ["pair", "pair"],
            "pat_ms": 250.0,
        }
    )
    assert segments_from_pairs(pairs, int(beats[0]), int(beats[-1])) == []


def test_compare_segments_identical_series_has_zero_diff():
    beats = regular(400)
    pairs = pd.DataFrame(
        {
            "r_peak_ns": pd.array(beats, dtype="Int64"),
            "ppg_peak_ns": pd.array(beats + 250 * MS, dtype="Int64"),
            "status": ["pair"] * len(beats),
            "pat_ms": 250.0,
        }
    )
    windows = pd.DataFrame(
        {"start_ns": [int(beats[0])], "end_ns": [int(beats[-1]) + NS]}
    )
    segments = [segments_from_pairs(pairs, int(beats[0]), int(beats[-1]) + NS)]
    table = compare_segments(segments, windows, cfg=window_config())
    assert table["diff_heart_rate_bpm"].iloc[0] == pytest.approx(0.0, abs=1e-6)
    assert table["diff_rmssd_ms"].iloc[0] == pytest.approx(0.0, abs=1e-6)
    assert table["in_mask"].all()


def test_removed_share_disables_window():
    beats = regular(400)
    pairs = pd.DataFrame(
        {
            "r_peak_ns": pd.array(beats, dtype="Int64"),
            "ppg_peak_ns": pd.array(beats + 250 * MS, dtype="Int64"),
            "status": ["pair"] * len(beats),
            "pat_ms": 250.0,
        }
    )
    windows = pd.DataFrame(
        {"start_ns": [int(beats[0])], "end_ns": [int(beats[-1]) + NS]}
    )
    segments = [segments_from_pairs(pairs, int(beats[0]), int(beats[-1]) + NS)]
    table = compare_segments(
        segments,
        windows,
        removed_share=pd.Series([0.5]),
        cfg=window_config(max_removed_beats_share=0.1),
    )
    assert not table["in_mask"].iloc[0]


def test_removed_share_counts_misses():
    beats = regular(100)
    pairs = pd.DataFrame(
        {
            "r_peak_ns": pd.array(beats, dtype="Int64"),
            "ppg_peak_ns": pd.array(beats + 250 * MS, dtype="Int64"),
            "status": ["pair"] * len(beats),
            "pat_ms": 250.0,
        }
    )
    pairs.loc[::10, "ppg_peak_ns"] = pd.NA
    pairs.loc[::10, "status"] = "miss"
    windows = pd.DataFrame(
        {"start_ns": [int(beats[0])], "end_ns": [int(beats[-1]) + NS]}
    )
    share = removed_share_per_window(pairs, windows)
    assert share.iloc[0] == pytest.approx(0.1)


def test_summary_reports_bias_and_loa():
    beats = regular(400)
    windows = pd.DataFrame(
        {"start_ns": [int(beats[0])], "end_ns": [int(beats[-1]) + NS]}
    )
    shifted = beats.copy()
    shifted[1:] += 5 * MS  # все интервалы короче на 5 мс
    pairs = pd.DataFrame(
        {
            "r_peak_ns": pd.array(beats, dtype="Int64"),
            "ppg_peak_ns": pd.array(shifted, dtype="Int64"),
            "status": ["pair"] * len(beats),
            "pat_ms": 250.0,
        }
    )
    segments = [segments_from_pairs(pairs, int(beats[0]), int(beats[-1]) + NS)]
    table = compare_segments(segments, windows, cfg=window_config())
    summary = summarize_windows(table)
    rmssd = summary.loc[summary["metric"] == "rmssd_ms"].iloc[0]
    assert np.isfinite(rmssd["error_mean"])


def test_variant_summary_pools_windows_across_nights():
    """Итоговая таблица: по строке на вариант и метрику, окна из всех ночей."""
    beats = regular(400)
    windows = pd.DataFrame(
        {"start_ns": [int(beats[0])], "end_ns": [int(beats[-1]) + NS]}
    )
    pairs = pd.DataFrame(
        {
            "r_peak_ns": pd.array(beats, dtype="Int64"),
            "ppg_peak_ns": pd.array(beats + 250 * MS, dtype="Int64"),
            "status": ["pair"] * len(beats),
            "pat_ms": 250.0,
        }
    )
    segments = [segments_from_pairs(pairs, int(beats[0]), int(beats[-1]) + NS)]
    table = compare_segments(segments, windows, cfg=window_config())

    results = {
        "ночь 1": {"windows": table},
        "ночь 2": {"windows": table},
        "пустая": {"windows": pd.DataFrame()},
    }
    summary = variant_summary(results)

    assert len(summary) == 9  # 4 метрики × 2 ночи + строка «нет окон»
    rmssd = summary[(summary["variant"] == "ночь 1") & (summary["metric"] == "rmssd_ms")]
    assert rmssd["windows"].iloc[0] == 1
    assert summary.loc[summary["variant"] == "пустая", "windows"].iloc[0] == 0


def test_window_metrics_returns_no_zero_for_missing():
    metrics = window_metrics(np.array([], dtype=np.int64))
    assert metrics["beats"] == 0
    assert np.isnan(metrics["heart_rate_bpm"])
