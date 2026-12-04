"""Проверки маски задачи 1 на придуманных данных."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.conftest import mask_config
from analysis.task1.mask.build_mask import (
    build_mask,
    ectopic_beat_indices,
    ectopic_intervals,
    intervals_to_seconds_mask,
    mask_to_intervals,
    summarize,
)

NS = 1_000_000_000


def common_mask(seconds: int, *, sleep=True, rest=True) -> pd.DataFrame:
    start = 1_700_000_000 * NS
    t = start + np.arange(seconds, dtype=np.int64) * NS
    return pd.DataFrame(
        {
            "start_ns": t,
            "end_ns": t + NS,
            "sleep_window": np.full(seconds, sleep),
            "motion_rest_final": np.full(seconds, rest),
        }
    )


def regular_beats(count: int = 100, rr_ms: int = 1000, start_s: int = 0) -> np.ndarray:
    start = 1_700_000_000 * NS + start_s * NS
    return start + np.arange(count, dtype=np.int64) * rr_ms * 1_000_000


def test_all_conditions_true_gives_full_mask():
    mask = common_mask(60)
    r = regular_beats(60)
    result = build_mask(
        common_mask=mask,
        ecg_quality_gaps=pd.DataFrame(columns=["start_ns", "end_ns"]),
        ppg_quality_gaps=pd.DataFrame(columns=["start_ns", "end_ns"]),
        r_peaks_ns=r,
        normality_rr=np.ones(len(r), dtype=int),
        cfg=mask_config(),
    )
    assert result["candidate"].all()


def test_each_condition_removes_its_seconds():
    mask = common_mask(60)
    r = regular_beats(60)
    empty = pd.DataFrame(columns=["start_ns", "end_ns"])

    bad_ecg = pd.DataFrame(
        {"start_ns": [mask["start_ns"].iloc[10]], "end_ns": [mask["start_ns"].iloc[20]]}
    )
    result = build_mask(
        common_mask=mask,
        ecg_quality_gaps=bad_ecg,
        ppg_quality_gaps=empty,
        r_peaks_ns=r,
        normality_rr=np.ones(len(r), dtype=int),
        cfg=mask_config(),
    )
    assert not result["candidate"].iloc[10:20].any()
    assert result["candidate"].iloc[:10].all()
    assert result["ecg_ok"].iloc[10:20].sum() == 0

    result = build_mask(
        common_mask=common_mask(60, rest=False),
        ecg_quality_gaps=empty,
        ppg_quality_gaps=empty,
        r_peaks_ns=r,
        normality_rr=np.ones(len(r), dtype=int),
        cfg=mask_config(),
    )
    assert not result["candidate"].any()


def test_ectopic_cuts_neighbours():
    """Удары слева и справа от экстрасистолы вырезаются."""
    r = regular_beats(20)
    # Экстрасистола: 15-й удар пришёл раньше, интервал укорочен.
    r = r.copy()
    r[15] = r[14] + 400 * 1_000_000
    normality = np.ones(len(r), dtype=int)
    normality[15] = 0  # RR-интервал, заканчивающийся на 15-м ударе, подозрителен

    ectopic = ectopic_beat_indices(r, normality, short_factor=0.8, pause_factor=1.2)
    assert 15 in ectopic

    windows = ectopic_intervals(r, ectopic, 2, max_rr_factor=1.5)
    assert len(windows) >= 1
    assert windows["start_ns"].iloc[0] <= r[13]
    assert windows["end_ns"].iloc[0] >= r[15]


def test_ectopic_rr_shape_detects_even_without_labels():
    """Если метки нет, но есть короткий RR и пауза — удар всё равно вырезается."""
    r = regular_beats(20).copy()
    r[10] = r[9] + 350 * 1_000_000  # короткий интервал перед 10-м ударом
    r[11] = r[10] + 1200 * 1_000_000  # компенсаторная пауза после него
    ectopic = ectopic_beat_indices(r, np.ones(len(r), dtype=int), short_factor=0.8, pause_factor=1.2)
    assert 10 in ectopic


def test_normal_rhythm_has_no_ectopics():
    """Ровный ритм не должен вырезаться."""
    r = regular_beats(60)
    ectopic = ectopic_beat_indices(r, np.ones(len(r), dtype=int), short_factor=0.8, pause_factor=1.2)
    assert ectopic.size == 0


def test_ectopic_window_stops_at_detection_gap():
    """Окно не растягивается на разрыв детекции в несколько часов."""
    r = regular_beats(20).copy()
    r[10:] += 2 * 3600 * NS  # потеряли два часа записи
    ectopic = np.array([9, 10], dtype=np.int64)
    windows = ectopic_intervals(r, ectopic, 2, max_rr_factor=1.5)
    longest = (windows["end_ns"] - windows["start_ns"]).max() / NS
    assert longest < 60


def test_empty_quality_does_not_mean_good():
    """Пустая таблица плохих участков — это «нет данных», а не «всё плохо»."""
    mask = intervals_to_seconds_mask(
        pd.DataFrame(columns=["start_ns", "end_ns"]), 0, 10 * NS
    )
    assert mask.size == 10
    assert not mask.any()


def test_intervals_merge_back():
    mask = common_mask(30)
    mask.loc[10:19, "sleep_window"] = False
    r = regular_beats(30)
    empty = pd.DataFrame(columns=["start_ns", "end_ns"])
    result = build_mask(
        common_mask=mask,
        ecg_quality_gaps=empty,
        ppg_quality_gaps=empty,
        r_peaks_ns=r,
        normality_rr=np.ones(len(r), dtype=int),
        cfg=mask_config(),
    )
    intervals = mask_to_intervals(result)
    assert len(intervals) == 2
    assert intervals["duration_s"].tolist() == [10.0, 10.0]


def test_summary_counts_beats_inside():
    mask = common_mask(60)
    r = regular_beats(60)
    empty = pd.DataFrame(columns=["start_ns", "end_ns"])
    result = build_mask(
        common_mask=mask,
        ecg_quality_gaps=empty,
        ppg_quality_gaps=empty,
        r_peaks_ns=r,
        normality_rr=np.ones(len(r), dtype=int),
        cfg=mask_config(),
    )
    stats = summarize(result, r)
    assert stats["candidate_share"] == pytest.approx(1.0)
    assert stats["beats_inside"] == len(r)


def test_missing_columns_raise():
    with pytest.raises(KeyError):
        build_mask(
            cfg=mask_config(),
            common_mask=pd.DataFrame({"start_ns": [0], "end_ns": [NS]}),
            ecg_quality_gaps=None,
            ppg_quality_gaps=None,
            r_peaks_ns=np.array([0]),
            normality_rr=np.array([1]),
        )


def test_merge_close_glues_short_gaps():
    """Разрывы в 1 с между окнами качества не должны дробить маску."""
    mask = common_mask(60)
    # Вырезаем одиночные секунды — как несовпадающие границы окон 10 и 16 с.
    for second in (10, 25, 40):
        mask.loc[second, ["sleep_window", "motion_rest_final"]] = False
    r = regular_beats(60)
    empty = pd.DataFrame(columns=["start_ns", "end_ns"])
    result = build_mask(
        common_mask=mask,
        ecg_quality_gaps=empty,
        ppg_quality_gaps=empty,
        r_peaks_ns=r,
        normality_rr=np.ones(len(r), dtype=int),
        cfg=mask_config(),
    )
    without = mask_to_intervals(result)
    with_merge = mask_to_intervals(result, merge_gap_s=10)
    assert len(without) == 4
    assert len(with_merge) == 1
    # Склейка соединяет интервалы через короткий разрыв: окно становится
    # сплошным, а потерянные секунды попадают внутрь него.
    assert with_merge["duration_s"].iloc[0] == pytest.approx(60.0)
