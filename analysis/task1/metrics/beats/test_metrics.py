"""Проверки метрик ударов на данных с известным ответом."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.task1.metrics.beats.metrics import (
    beat_metrics,
    beats_in_mask,
    f1_score,
    interval_errors_ms,
    jitter_sigma_ms,
    p20_share,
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


def test_interval_errors_skip_recording_gaps():
    """Интервал через разрыв записи не должен попадать в MAE.

    Баг: без фильтра пара ударов через 10 часов давала ошибку в секунды,
    и MAE завышалась на 0.3-1.1 % в зависимости от ночи.
    """
    r = regular(10)
    offsets = np.full(10, 250.0)
    # Разрываем запись: последние три удара уезжают на 10 часов вперёд.
    r = r.copy()
    r[7:] += 10 * 3600 * NS
    table = pairs_table(r, offsets_ms=offsets)

    errors = interval_errors_ms(table)
    # Получаем 6 нормальных интервалов вместо 9: три меж ударами 0..6,
    # один между 6 и 7 (нормальный), разрыв между 7 и 8 отброшен,
    # и два нормальных после него.
    assert np.all(np.abs(errors) < 1.0)
    assert errors.size < 9


def test_interval_errors_keep_normal_rhythm():
    """Фильтр не должен выбрасывать обычные интервалы."""
    r = regular(20)
    table = pairs_table(r)
    errors = interval_errors_ms(table)
    assert errors.size == 19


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


def test_jitter_sigma_zero_for_constant_pat():
    """При идеальной отметке дрожание нулевое."""
    r = regular(50)
    table = pairs_table(r, offsets_ms=np.full(50, 250.0))
    assert jitter_sigma_ms(table) == pytest.approx(0.0, abs=1e-9)


def test_jitter_sigma_ignores_slow_pat_drift():
    """Медленный уход PAT (дыхание, тонус) не считается дрожанием.

    Проверяем на фоне того же шума: при дрейфе σ должна остаться маленькой
    по сравнению с шумом отметки.
    """
    r = regular(600)
    # Дрейф 60 мс за 10 минут — медленнее, чем шаг дыхания.
    drift = 250.0 + 60.0 * np.linspace(0, 1, 600)
    rng = np.random.default_rng(0)
    noisy = drift + rng.normal(0, 1.0, 600)
    table = pairs_table(r, offsets_ms=noisy)
    # Шум 1 мс даёт σ около 1; дрейф добавляет немного к соседним разностям.
    assert jitter_sigma_ms(table) < 3.0


def test_jitter_sigma_grows_with_noise():
    """Случайный шум отметки виден как σ по формуле 1.4826·MAD/√2."""
    r = regular(2000)
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 5.0, len(r))
    table = pairs_table(r, offsets_ms=250.0 + noise)
    sigma = jitter_sigma_ms(table)
    # Шум 5 мс на удар даёт разность соседних задержек с σ = 5·√2.
    assert 4.0 < sigma < 6.0


def test_jitter_sigma_skips_misses():
    """Разность через пропуск не должна попадать в оценку дрожания."""
    r = regular(20)
    table = pairs_table(r, offsets_ms=np.full(20, 250.0))
    table.loc[5:15, "status"] = "miss"
    table.loc[5:15, "ppg_peak_ns"] = pd.NA
    # Остаются два куска по 5 пар: внутри них дрожание нулевое.
    assert jitter_sigma_ms(table) == pytest.approx(0.0, abs=1e-9)


def test_p20_share():
    r = regular(10)
    # Каждый второй удар сдвинут на 10 мс: ошибка интервала ±10 — точнее порога.
    offsets = np.full(10, 250.0)
    offsets[1::2] -= 10
    table = pairs_table(r, offsets_ms=offsets)
    assert p20_share(table) == pytest.approx(1.0)

    # Сдвиг 40 мс между соседями даёт ошибку интервала 40 — грубее порога 20.
    offsets[1::2] += 40
    table = pairs_table(r, offsets_ms=offsets)
    assert p20_share(table) == pytest.approx(0.0)


def test_f1_perfect_pairs():
    r = regular(10)
    stats = f1_score(pairs_table(r))
    assert stats["sensitivity"] == pytest.approx(1.0)
    assert stats["precision"] == pytest.approx(1.0)
    assert stats["f1"] == pytest.approx(1.0)


def test_f1_with_misses_and_extras():
    r = regular(10)
    table = pairs_table(r, statuses=["pair"] * 8 + ["miss"] * 2)
    # Лишние удары — отдельные строки с заполненными моментами ФПГ,
    # без полностью пустых столбцов (pandas ругается на такое слияние).
    extras = pd.DataFrame(
        {
            "r_peak_ns": pd.array([pd.NA] * 2, dtype="Int64"),
            "ppg_peak_ns": pd.array([10 * MS, 11 * MS], dtype="Int64"),
            "pat_ms": [np.nan, np.nan],
            "status": ["extra", "extra"],
            "pat_median_ms": [250.0, 250.0],
            "error_ms": [np.nan, np.nan],
        }
    )
    merged = pd.concat([table, extras], ignore_index=True)
    stats = f1_score(merged)
    assert stats["sensitivity"] == pytest.approx(0.8)
    assert stats["precision"] == pytest.approx(0.8)
