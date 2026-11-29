"""Проверки пометок участков на придуманных данных."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.common.pairs.labels import annotate_pairs, label_reliable, label_segments

NS = 1_000_000_000
MS = 1_000_000

START = 1_700_000_000 * NS


def common_mask(seconds: int = 60, *, sleep=True, rest=True) -> pd.DataFrame:
    t = START + np.arange(seconds, dtype=np.int64) * NS
    return pd.DataFrame(
        {
            "start_ns": t,
            "end_ns": t + NS,
            "sleep_window": np.full(seconds, sleep),
            "motion_rest_final": np.full(seconds, rest),
        }
    )


def pairs_at(offsets_s: list[int], *, status: str = "pair") -> pd.DataFrame:
    r = np.array([START + o * NS for o in offsets_s], dtype=np.int64)
    table = pd.DataFrame(
        {
            "r_peak_ns": pd.array(r, dtype="Int64"),
            "ppg_peak_ns": pd.array(r + 250 * MS, dtype="Int64"),
            "pat_ms": 250.0,
            "status": status,
            "pat_median_ms": 250.0,
            "error_ms": 0.0,
        }
    )
    if status == "miss":
        table["ppg_peak_ns"] = pd.NA
    return table


def test_rest_inside_sleep():
    table = pairs_at([1, 2, 3])
    labels = label_segments(table, common_mask(60))
    assert (labels == "rest").all()


def test_motion_is_labelled():
    mask = common_mask(60)
    mask.loc[0:9, "motion_rest_final"] = False
    table = pairs_at([1, 2, 20])
    labels = label_segments(table, mask)
    assert labels.iloc[0] == "motion"
    assert labels.iloc[1] == "motion"
    assert labels.iloc[2] == "rest"


def test_outside_sleep():
    mask = common_mask(60, sleep=False)
    table = pairs_at([1, 2])
    assert (label_segments(table, mask) == "outside_sleep").all()


def test_extra_beat_uses_ppg_time():
    """У лишнего удара нет R-зубца: метка берётся по времени ФПГ."""
    mask = common_mask(60, sleep=False)
    table = pairs_at([1])
    table.loc[0, "status"] = "extra"
    table.loc[0, "r_peak_ns"] = pd.NA
    table.loc[0, "ppg_peak_ns"] = pd.array([START + 30 * NS], dtype="Int64")[0]
    labels = label_segments(table, mask)
    assert labels.iloc[0] == "outside_sleep"


def test_unknown_when_no_time():
    table = pairs_at([1])
    table.loc[0, "r_peak_ns"] = pd.NA
    table.loc[0, "ppg_peak_ns"] = pd.NA
    labels = label_segments(table, common_mask(60))
    assert labels.iloc[0] == "unknown"


def test_reliable_flag_maps_to_r_peaks():
    r = np.array([START + i * NS for i in range(5)], dtype=np.int64)
    reliable = np.array([True, True, False, True, False])
    # R-зубцы пар должны совпадать с массивом r — берём их напрямую.
    table = pairs_at([1, 2, 3])
    table["r_peak_ns"] = pd.array([r[1], r[2], r[3]], dtype="Int64")
    labels = label_reliable(table, reliable, r)
    assert labels.tolist() == [True, False, True]


def test_extra_beat_is_not_reliable():
    r = np.array([START + i * NS for i in range(5)], dtype=np.int64)
    table = pairs_at([1])
    table.loc[0, "status"] = "extra"
    table.loc[0, "r_peak_ns"] = pd.NA
    labels = label_reliable(table, np.ones(5, dtype=bool), r)
    assert labels.tolist() == [False]


def test_annotate_keeps_original_columns():
    table = pairs_at([1, 2])
    result = annotate_pairs(
        table,
        common_mask=common_mask(60),
        reliable=np.array([True, False]),
        r_peaks_ns=np.array([START + NS, START + 2 * NS], dtype=np.int64),
    )
    for column in table.columns:
        assert column in result.columns
    assert "segment" in result.columns
    assert "ecg_reliable" in result.columns
    assert result["ecg_reliable"].tolist() == [True, False]


def test_empty_table_does_not_crash():
    empty = pd.DataFrame(columns=["r_peak_ns", "ppg_peak_ns", "status"])
    assert label_segments(empty, common_mask(10)).empty
