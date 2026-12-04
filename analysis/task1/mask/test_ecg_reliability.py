"""Проверки второго детектора на придуманных данных."""
from __future__ import annotations

import numpy as np
import pytest

from analysis.conftest import reliability_config
from analysis.task1.mask.ecg_reliability import (
    agree,
    agreement_summary,
    estimate_shift_ms,
    plausible_rhythm,
)

NS = 1_000_000_000
MS = 1_000_000


def regular(count=100, rr_ms=1000) -> np.ndarray:
    return 1_700_000_000 * NS + np.arange(count, dtype=np.int64) * rr_ms * MS


def test_agree_finds_shifted_beats_within_tolerance():
    first = regular(50)
    second = first + 10 * MS  # сдвиг 10 мс — внутри ±20
    assert agree(first, second, reliability_config()).all()


def test_agree_rejects_shift_beyond_tolerance():
    first = regular(50)
    second = first + 30 * MS  # 30 мс — больше ±20
    assert not agree(first, second, reliability_config(), shift_ms=0).any()


def test_agree_aligns_systematic_shift():
    """sleepecg ставит удар на начало QRS, а не на вершину R: сдвиг −55 мс."""
    first = regular(200)
    second = first - 55 * MS
    assert agree(first, second, reliability_config()).all()


def test_local_shift_handles_switch_midnight():
    """Детектор перещёлкнулся посреди ночи с одной точки на другую."""
    first = regular(600)  # 10 минут по 1 с
    second = first.copy()
    second[:300] -= 55 * MS  # первая половина — сдвиг −55 мс
    assert agree(first, second, reliability_config()).all()


def test_global_shift_cannot_fix_two_regimes():
    """Одна медиана на ночь не описывает два разных сдвига."""
    first = regular(600)
    second = first.copy()
    second[:300] -= 55 * MS
    global_shift = estimate_shift_ms(first, second, max_ms=150, min_pairs=30)
    # Медиана садится между пиками, поэтому глобальное выравнивание хуже.
    assert agree(first, second, reliability_config(), shift_ms=global_shift).mean() < 0.95


def test_boundary_is_inclusive():
    first = regular(10)
    second = first + 20 * MS
    assert agree(first, second, reliability_config(), shift_ms=0).all()


def test_plausible_rhythm_rejects_sleepecg_blowup():
    """Медиана RR 240 мс — детектор сорвался, вере ему нет."""
    peaks = 1_700_000_000 * NS + np.arange(100, dtype=np.int64) * 240 * MS
    assert not plausible_rhythm(peaks, min_rr_ms=450, max_rr_ms=2000, min_beats=20)


def test_plausible_rhythm_accepts_normal_sleep_rhythm():
    peaks = regular(100, rr_ms=900)
    assert plausible_rhythm(peaks, min_rr_ms=450, max_rr_ms=2000, min_beats=20)


def test_plausible_rhythm_needs_enough_beats():
    assert not plausible_rhythm(regular(5), min_rr_ms=450, max_rr_ms=2000, min_beats=20)


def test_missing_beats_are_not_confirmed():
    first = regular(50)
    second = np.delete(first, [5, 15])
    confirmed = agree(first, second, reliability_config())
    assert confirmed.sum() == 48
    assert not confirmed[5]
    assert not confirmed[15]


def test_extra_beats_do_not_confirm_others():
    """Лишний удар второго детектора не подтверждает чужой удар первого."""
    first = np.array([0, 1000, 2000], dtype=np.int64) * MS
    second = np.array([0, 1500, 2000], dtype=np.int64) * MS
    confirmed = agree(first, second, reliability_config())
    assert confirmed.tolist() == [True, False, True]


def test_empty_inputs():
    assert agree(np.array([], dtype=np.int64), regular(5), reliability_config()).size == 0
    assert not agree(regular(5), np.array([], dtype=np.int64), reliability_config()).any()


def test_summary_is_consistent():
    first = regular(100)
    second = np.delete(first, list(range(0, 100, 10)))  # потеряли 10 %
    summary = agreement_summary(first, second, reliability_config())
    assert summary["first"] == 100
    assert summary["second"] == 90
    assert summary["confirmed"] == 90
    assert summary["share_reliable"] == pytest.approx(0.9)
    assert summary["coverage"] == pytest.approx(1.0)


def test_summary_agreement_matches_document_formula():
    """A = 2·N_оба / (N1 + N2) — как в papers/Основные метрики.pdf."""
    first = regular(10)
    second = first
    summary = agreement_summary(first, second, reliability_config())
    assert summary["agreement"] == pytest.approx(1.0)
