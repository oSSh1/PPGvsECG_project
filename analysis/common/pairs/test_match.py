"""Проверки модуля пар на придуманных данных: ответ известен заранее."""
from __future__ import annotations

import numpy as np
import pytest

from analysis.common.pairs.match import match_beats, sliding_pat_ms
from analysis.conftest import pair_config

NS_PER_MS = 1_000_000


def make_beats(
    *,
    count: int = 300,
    rr_ms: float = 1000.0,
    pat_ms: float = 250.0,
    jitter_ms: float = 0.0,
    seed: int = 0,
    start_ns: int = 1_700_000_000 * 10**9,
) -> tuple[np.ndarray, np.ndarray]:
    """Ровный ритм ЭКГ и те же удары на запястье с задержкой и шумом."""
    rng = np.random.default_rng(seed)
    r_ns = start_ns + np.round(np.arange(count) * rr_ms * NS_PER_MS).astype(np.int64)
    delay = pat_ms + rng.normal(0, jitter_ms, count) if jitter_ms else np.full(count, pat_ms)
    p_ns = r_ns + np.round(delay * NS_PER_MS).astype(np.int64)
    return r_ns, p_ns


def test_all_pairs_found_without_noise():
    r_ns, p_ns = make_beats()
    table = match_beats(r_ns, p_ns, config=pair_config())

    assert (table["status"] == "pair").all()
    assert len(table) == len(r_ns)
    assert np.allclose(table["pat_ms"], 250.0, atol=0.001)


def test_ecg_against_ecg_gives_zero_delay():
    """Тот же тест, что в плане: второй детектор ЭКГ вместо ФПГ."""
    r_ns, _ = make_beats()
    rng = np.random.default_rng(1)
    second = r_ns + np.round(rng.uniform(-20, 20, len(r_ns)) * NS_PER_MS).astype(np.int64)

    table = match_beats(r_ns, second, config=pair_config(window_ms=50))

    pairs = table[table["status"] == "pair"]
    assert len(pairs) == len(r_ns)
    assert abs(pairs["pat_ms"].mean()) < 2.0


def test_missing_beats_are_misses():
    r_ns, p_ns = make_beats(count=50)
    dropped = np.delete(p_ns, [5, 17, 33])

    table = match_beats(r_ns, dropped, config=pair_config())

    assert (table["status"] == "miss").sum() == 3
    assert (table["status"] == "pair").sum() == 47
    # У пропуска момента ФПГ нет: это «нет данных», а не ноль.
    assert table.loc[table["status"] == "miss", "ppg_peak_ns"].isna().all()


def test_extra_beats_are_flagged():
    r_ns, p_ns = make_beats(count=50)
    extra = r_ns[10] + 500 * NS_PER_MS
    p_ns = np.sort(np.append(p_ns, extra))

    table = match_beats(r_ns, p_ns, config=pair_config())

    extras = table[table["status"] == "extra"]
    assert len(extras) == 1
    assert int(extras["ppg_peak_ns"].iloc[0]) == extra


def test_one_ppg_beat_cannot_pair_twice():
    """Один удар ФПГ не может быть парой двум R-зубцам."""
    r_ns = np.array([0, 120, 400], dtype=np.int64) * NS_PER_MS
    p_ns = np.array([250], dtype=np.int64) * NS_PER_MS

    table = match_beats(r_ns, p_ns, config=pair_config(window_ms=200))

    assert (table["status"] == "pair").sum() == 1
    assert (table["status"] == "miss").sum() == 2


def test_order_is_preserved():
    """Пары не перекрещиваются: порядок ударов ФПГ совпадает с порядком ЭКГ."""
    r_ns, p_ns = make_beats(count=30, jitter_ms=10, seed=7)

    table = match_beats(r_ns, p_ns, config=pair_config())
    pairs = table[table["status"] == "pair"]

    assert np.all(np.diff(pairs["ppg_peak_ns"].to_numpy()) > 0)


def test_pat_drift_is_followed():
    """Если задержка плавно уехала на 100 мс, пары всё равно находятся."""
    r_ns, _ = make_beats(count=600)
    drift = 250.0 + 100.0 * np.linspace(0, 1, len(r_ns))
    p_ns = r_ns + np.round(drift * NS_PER_MS).astype(np.int64)

    table = match_beats(r_ns, p_ns, config=pair_config(pat_median_window_s=120))

    assert (table["status"] == "pair").sum() >= int(0.95 * len(r_ns))


def test_sliding_pat_ignores_outliers():
    r_ns, p_ns = make_beats(count=200, pat_ms=250)
    noisy = p_ns.copy()
    noisy[100] += 400 * NS_PER_MS

    _pc = pair_config(pat_median_window_s=120)
    pat = sliding_pat_ms(
        r_ns, noisy,
        window_s=120,
        initial_window_ms=_pc.initial_window_ms,
        min_pat_ms=_pc.min_pat_ms,
        max_pat_ms=_pc.max_pat_ms,
        min_pat_samples=_pc.min_pat_samples,
    )

    assert np.nanmedian(pat) == pytest.approx(250, abs=1)


def test_empty_input_is_not_zero():
    table = match_beats(np.array([], dtype=np.int64), np.array([], dtype=np.int64), config=pair_config())
    assert table.empty


def test_no_ppg_means_all_misses():
    r_ns, _ = make_beats(count=10)
    table = match_beats(r_ns, np.array([], dtype=np.int64), config=pair_config())
    assert (table["status"] == "miss").all()
