"""Проверки метрик ударов на данных с известным ответом."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.task1.metrics.beats.metrics import (
    beat_metrics,
    beats_in_mask,
    interval_errors_ms,
    pat_summary,
)

NS = 1_000_000_000
MS = 1_000_000


def pairs_table(r_ns, offsets_ms=None, statuses=None) -> pd.DataFrame:
    r = np.asarray(r_ns, dtype=np.int64)
    if offsets_ms is None:
        offsets_ms = np.full(len(r), 250.0)
    # Целые наносекунды: float64 на 1.7e18 теряет микросекунды.
    p = r + np.rint(np.asarray(offsets_ms) * MS).astype(np.int64)
    status = statuses or ["pair"] * len(r)
    table = pd.DataFrame(
        {
            "r_peak_ns": pd.array(r, dtype="Int64"),
            "ppg_peak_ns": pd.array(p, dtype="Int64"),
            "pat_ms": np.asarray(offsets_ms, dtype=float),
            "status": status,
            "pat_median_ms": 250.0,
            "error_ms": np.asarray(offsets_ms, dtype=float) - 250.0,
        }
    )
    table.loc[table["status"] == "miss", "ppg_peak_ns"] = pd.NA
    return table


def regular(count=100, rr_ms=1000) -> np.ndarray:
    return 1_700_000_000 * NS + np.arange(count, dtype=np.int64) * rr_ms * MS


def mask_all(r_ns):
    start = int(r_ns[0])
    end = int(r_ns[-1]) + NS
    return pd.DataFrame({"start_ns": [start], "end_ns": [end]})


def test_perfect_pairs_give_zero_mae():
    r = regular(10)
    stats = beat_metrics(pairs_table(r))
    assert stats["mae_ms"] == pytest.approx(0, abs=1e-9)
    assert stats["missed_per_1000"] == 0
    assert stats["extra_per_1000"] == 0


def test_interval_error_is_visible_in_mae():
    """Каждый третий интервал растянут на 10 мс."""
    r = regular(12)
    offsets = np.full(len(r), 250.0)
    # Сдвигаем удары ФПГ так, чтобы половина интервалов стала короче на 10 мс.
    offsets[1::2] -= 10
    stats = beat_metrics(pairs_table(r, offsets))
    assert stats["mae_ms"] == pytest.approx(10.0)


def test_missing_pairs_count_per_1000():
    r = regular(100)
    statuses = ["pair"] * 100
    statuses[10] = "miss"
    statuses[20] = "miss"
    stats = beat_metrics(pairs_table(r, statuses=statuses))
    assert stats["missed_per_1000"] == pytest.approx(20.0)
    assert stats["pairs"] == 98


def test_extra_count_per_1000():
    r = regular(100)
    table = pairs_table(r)
    extra = pd.DataFrame(
        {
            "r_peak_ns": pd.array([0], dtype="Int64"),
            "ppg_peak_ns": pd.array([int(r[50] + 500 * MS)], dtype="Int64"),
            "pat_ms": [np.nan],
            "status": ["extra"],
            "pat_median_ms": [np.nan],
            "error_ms": [np.nan],
        }
    )
    # Лишний удар: момента R-зубца у него нет — только удар ФПГ.
    extra = pd.DataFrame(
        {
            "r_peak_ns": pd.array([0], dtype="Int64"),
            "ppg_peak_ns": pd.array([int(r[50] + 500 * MS)], dtype="Int64"),
            "pat_ms": [np.nan],
            "status": ["extra"],
            "pat_median_ms": [np.nan],
            "error_ms": [np.nan],
        }
    )
    extra.loc[0, "r_peak_ns"] = pd.NA
    stats = beat_metrics(pd.concat([table, extra], ignore_index=True))
    assert stats["extra_per_1000"] == pytest.approx(10.0)


def test_gap_between_pairs_is_not_an_interval_error():
    """Пропуск между парами не должен давать огромную ложную ошибку интервала."""
    r = regular(10)
    statuses = ["pair"] * 10
    statuses[5] = "miss"
    errors = interval_errors_ms(pairs_table(r, statuses=statuses))
    # Остаются только интервалы до и после пропуска с обеих сторон целыми парами.
    assert errors.size == 7
    assert np.allclose(errors, 0)


def test_mask_filters_to_inside_only():
    r = regular(20)
    table = pairs_table(r)
    mask = pd.DataFrame(
        {"start_ns": [int(r[5])], "end_ns": [int(r[10])]}
    )
    kept = beats_in_mask(table, mask)
    assert len(kept) == 5
    assert kept["r_peak_ns"].min() == r[5]
    assert kept["r_peak_ns"].max() < r[10]


def test_empty_mask_keeps_nothing():
    r = regular(10)
    kept = beats_in_mask(
        pairs_table(r), pd.DataFrame(columns=["start_ns", "end_ns"])
    )
    assert kept.empty


def test_pat_summary_uses_pairs_only():
    r = regular(10)
    table = pairs_table(r, offsets_ms=np.full(10, 260.0))
    stats = pat_summary(table)
    assert stats["pat_median_ms"] == pytest.approx(260.0)
    assert stats["pat_count"] == 10
