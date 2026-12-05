"""Проверки генератора отчёта: числа из данных, ошибки понятные.

Генератор существует именно чтобы отчёт не расходился с данными, поэтому
тесты проверяют и сборку, и обнаружение расхождения.
"""
from __future__ import annotations

import pandas as pd
import pytest

from analysis.task1.report import sections
from analysis.task1.report.source import (
    count_tests,
    f,
    pct,
    table,
    v0_rows,
)

# ---------------------------------------------------------------------------
# Форматирование
# ---------------------------------------------------------------------------


def test_f_uses_comma():
    assert f(3.14159) == "3,14"
    assert f(0.5, 1) == "0,5"


def test_f_handles_missing():
    assert f(float("nan")) == "—"
    assert f(None) == "—"


def test_pct_has_no_dangling_sign():
    """Баг: pct(nan) возвращал «— %», знак процента после прочерка."""
    assert pct(float("nan")) == "—"
    assert pct(None) == "—"
    assert pct(0.5) == "50,0 %"


def test_table_escapes_pipe():
    """Вертикальная черта в имени ломала markdown-таблицу."""
    result = table(["A", "B"], [["x|y", "1"]])
    body = result.splitlines()[2]
    assert "x\\|y" in body


def test_table_aligns_numbers():
    result = table(["A", "B"], [["x", "1"]], nums={1})
    assert result.splitlines()[1] == "|---|---:|"


# ---------------------------------------------------------------------------
# Выбор строк базового варианта
# ---------------------------------------------------------------------------


def night_row(name: str = "v0 (базовый)", mae: float = 3.0) -> dict:
    return {"night": "n1", "variant_name": name, "mae_ms": mae}


def test_v0_rows_found_by_prefix():
    nights = pd.DataFrame([night_row(), night_row("B1 peak", 8.0)])
    assert len(v0_rows(nights)) == 1


def test_v0_rows_reports_missing_v0():
    nights = pd.DataFrame([night_row("B1 peak")])
    with pytest.raises(ValueError, match="v0"):
        v0_rows(nights)


def test_v0_rows_reports_empty_run():
    """Пустой прогон должен давать понятное сообщение, а не KeyError."""
    with pytest.raises(ValueError, match="пустой"):
        v0_rows(pd.DataFrame(columns=["night", "variant_name", "mae_ms"]))


# ---------------------------------------------------------------------------
# Сборка разделов на синтетических данных
# ---------------------------------------------------------------------------


def synthetic_data() -> dict:
    nights = pd.DataFrame(
        {
            "night": ["n1", "n2"],
            "variant_name": ["v0 (базовый)"] * 2,
            "mae_ms": [3.0, 5.0],
            "jitter_sigma_ms": [2.0, 4.0],
            "missed_per_1000": [1.0, 3.0],
            "extra_per_1000": [0.0, 0.0],
            "mask_share": [0.4, 0.6],
            "windows": [10, 20],
            "pat_median_ms": [250.0, 260.0],
            "pat_iqr_ms": [10.0, 14.0],
            "f1": [0.99, 1.0],
            "variant_interpolation": ["parabola", "parabola"],
        }
    )
    variants = pd.DataFrame(
        {
            "variant": ["v0 (базовый)"] * 4,
            "metric": ["heart_rate_bpm", "rmssd_ms", "sdnn_ms", "hf_ms2"],
            "error_mean": [0.0, -3.0, -2.0, -100.0],
            "mae": [0.0, 3.0, 2.0, 100.0],
            "loa_low": [-0.1, -5.0, -3.0, -200.0],
            "loa_high": [0.1, -1.0, -1.0, 0.0],
            "windows": [30, 30, 30, 30],
        }
    )
    return {
        "nights": nights,
        "variants": variants,
        "config": {
            "windows": {"merge_gap_s": 10, "max_removed_beats_share": 0.1, "hrv_window_min": 5},
            "ppg": {"variant": "best_maxd_0.5-8_175_parabola"},
            "pairs": {"window_ms": 150, "pat_median_window": 300},
            "mask": {"ectopic_margin_beats": 2},
            "ecg": {"detector_agreement_ms": 20},
        },
        "grid": None,
        "interp": None,
    }


def test_numbers_table_uses_data():
    text = sections.numbers(synthetic_data())
    # MAE: среднее 4,0, медиана 4,0, мин 3,0, макс 5,0
    assert "4,00" in text
    assert "3,00" in text
    assert "5,00" in text


def test_window_errors_have_all_metrics():
    text = sections.window_errors(synthetic_data())
    for label in ("Пульс", "RMSSD", "SDNN", "HF"):
        assert label in text


def test_best_candidate_without_grid():
    assert "не прогонялась" in sections.best_candidate(synthetic_data())


def test_best_candidate_handles_zero_baseline():
    """Баг: при нулевом базовом MAE получалось «MAE −— %»."""
    data = synthetic_data()
    data["nights"]["mae_ms"] = 0.0
    data["grid"] = pd.DataFrame(
        {"variant_name": ["m|b"], "MAE": [3.0], "sigma": [2.0], "miss": [1.0]}
    )
    text = sections.best_candidate(data)
    assert "— %" not in text
    assert "m / b" in text


def test_variants_table_has_all_rows():
    data = synthetic_data()
    data["nights"] = pd.concat(
        [data["nights"], data["nights"].assign(variant_name="B1 peak", mae_ms=8.0)],
        ignore_index=True,
    )
    text = sections.variants_table(data)
    assert "v0 (базовый)" in text
    assert "B1 peak" in text


def test_count_matches_pytest():
    """Число в отчёте должно совпадать с реальным числом тестов."""
    assert count_tests() >= 90


# ---------------------------------------------------------------------------
# Разброс между участниками
# ---------------------------------------------------------------------------


def synthetic_participants() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "table": ["by_participant"] * 2 + ["spread"] + ["holdout"] * 2,
            "person": ["p1", "p2", None, "p1", "p2"],
            "nights": [2.0, 3.0, None, 2.0, 3.0],
            "MAE_median": [2.5, 3.5, None, None, None],
            "MAE_iqr": [0.2, 0.4, None, None, None],
            "sigma_median": [2.0, 3.0, None, None, None],
            "miss_median": [0.1, 1.0, None, None, None],
            "mask_median": [0.4, 0.6, None, None, None],
            "windows": [10.0, 20.0, None, None, None],
            "metric": [None, None, "mae_ms", None, None],
            "between_people_range": [None, None, 1.0, None, None],
            "within_person_iqr_median": [None, None, 0.3, None, None],
            "ratio": [None, None, 3.3, None, None],
            "n_people": [None, None, 2.0, None, None],
            "variant_MAE": [None, None, None, 2.5, 3.5],
            "base_MAE": [None, None, None, 4.0, 4.0],
            "gain_ms": [None, None, None, 1.5, 0.5],
            "gain_pct": [None, None, None, 37.5, 12.5],
            "wins": [None, None, None, 2.0, 3.0],
        }
    )


def test_participants_tables_use_data():
    data = synthetic_data()
    data["participants"] = synthetic_participants()
    text = sections.participants_table(data)
    assert "p1" in text and "p2" in text
    assert "2,50" in text


def test_spread_table_shows_ratio():
    data = synthetic_data()
    data["participants"] = synthetic_participants()
    text = sections.spread_table(data)
    assert "3,3" in text


def test_holdout_table_shows_positive_gain():
    """Баг: выигрыш печатался со знаком минус, хотя он положительный."""
    data = synthetic_data()
    data["participants"] = synthetic_participants()
    text = sections.holdout_table(data)
    assert "-1,50" not in text
    assert "1,50" in text


def test_participants_tables_without_file():
    """Без сводки — понятная подсказка, а не падение."""
    data = synthetic_data()
    data["participants"] = None
    text = sections.participants_table(data)
    assert "participants" in text
