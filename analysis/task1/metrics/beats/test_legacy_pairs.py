"""Сценарии Вики, переписанные как pytest-проверки.

Раньше это был скрипт с `print` (`my_first_test.py`): pytest не находил в нём
ни одного теста, и регрессии проходили незаметно. Здесь те же сценарии, но с
утверждениями.
"""
from __future__ import annotations

import numpy as np

from analysis.common.pairs.pairs_logic import find_pairs

MS = 1_000_000


def test_fake_data_finds_all_pairs_and_misses():
    """Синтетика: 50 ударов, 5 потеряно, 3 лишних."""
    rng = np.random.default_rng(0)
    ecg = np.arange(0, 50_000, 1000, dtype=np.int64) * MS
    ppg = ecg + 250 * MS + rng.normal(0, 5, len(ecg)).astype(np.int64) * MS

    ppg = np.delete(ppg, [10, 20, 30, 40, 45])
    ppg = np.sort(np.concatenate([ppg, np.array([15000, 25000, 35000], dtype=np.int64) * MS]))

    table = find_pairs(ecg, ppg)

    assert (table["status"] == "pair").sum() == 45
    assert (table["status"] == "miss").sum() == 5
    assert (table["status"] == "extra").sum() == 3


def test_ecg_against_ecg_finds_everything():
    """«ЭКГ против ЭКГ»: пар почти 100 %, задержка около нуля."""
    rng = np.random.default_rng(123)
    ecg = np.arange(0, 50_000, 1000, dtype=np.int64) * MS
    noisy = ecg + rng.uniform(-20, 20, len(ecg)).astype(np.int64) * MS

    table = find_pairs(ecg, noisy, expected_pat=0, window=50)

    pairs = table[table["status"] == "pair"]
    assert len(pairs) == len(ecg)
    delays = (pairs["ppg_peak"] - pairs["r_peak"]) / MS
    assert abs(delays.mean()) < 5


def test_old_interface_returns_old_columns():
    ecg = np.array([0, 1000, 2000], dtype=np.int64) * MS
    ppg = np.array([250, 1250, 2250], dtype=np.int64) * MS
    table = find_pairs(ecg, ppg)
    assert list(table.columns) == ["r_peak", "ppg_peak", "status"]


def test_far_beat_is_miss_not_pair():
    """Удар за пределами окна не должен считаться парой."""
    ecg = np.array([0], dtype=np.int64) * MS
    ppg = np.array([500], dtype=np.int64) * MS
    table = find_pairs(ecg, ppg, expected_pat=250, window=150)
    assert (table["status"] == "miss").sum() == 1
    assert (table["status"] == "extra").sum() == 1


def test_missing_ppg_does_not_crash():
    table = find_pairs(np.array([0, 1000], dtype=np.int64) * MS, np.array([]))
    assert (table["status"] == "miss").all()
