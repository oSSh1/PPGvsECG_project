"""Проверки таблиц для слайдов: числа берутся из CSV, формат русский."""
from __future__ import annotations

import pandas as pd
import pytest

from analysis.task1 import slides_tables as tables


def nights_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "night": ["n1", "n1", "n2", "n2"],
        "variant_name": ["v0 (базовый из v0.yaml)"] * 2 + ["B1 midpoint"] * 2,
        "mae_ms": [4.0, 4.2, 3.0, 3.2],
        "jitter_sigma_ms": [3.0, 3.2, 2.0, 2.2],
        "missed_per_1000": [1.0, 2.0, 0.5, 0.7],
        "f1": [0.99, 0.99, 1.0, 1.0],
        "windows": [10, 11, 10, 11],
    })


def variants_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "variant": ["v0 (базовый из v0.yaml)"] * 4,
        "metric": ["heart_rate_bpm", "rmssd_ms", "sdnn_ms", "hf_ms2"],
        "windows": [10, 10, 10, 10],
        "error_mean": [0.0, -4.5, -2.5, -120.0],
        "sd": [0.001, 3.0, 1.5, 90.0],
        "loa_low": [-0.002, -10.4, -5.4, -296.0],
        "loa_high": [0.002, 1.4, 0.4, 56.0],
        "mae": [0.001, 4.6, 2.5, 120.0],
    })


def test_f_uses_comma_and_dash():
    assert tables.f(3.14159) == "3,14"
    assert tables.f(float("nan")) == "—"
    assert tables.f(None) == "—"


def test_variants_table_is_sorted_by_mae():
    rows = tables.variants_table(nights_frame())
    # Первая строка — лучший вариант, у него меньше MAE.
    assert rows[0][0] == "B1 midpoint"
    assert rows[0][1] == "3,10"


def test_variants_table_has_all_columns():
    rows = tables.variants_table(nights_frame())
    assert len(rows[0]) == 6
    assert rows[0][5] == "21"  # окна суммируются


def test_window_metrics_table_has_all_metrics():
    rows = tables.window_metrics_table(variants_frame())
    assert [row[0] for row in rows] == ["ЧСС", "RMSSD", "SDNN", "HF"]
    # Минус типографский, а не дефис из format.
    assert rows[1][2] == "−4,50"


def test_window_metrics_table_missing_variant():
    """Неизвестный вариант — пустая таблица, а не падение."""
    assert tables.window_metrics_table(variants_frame(), variant="нет такого") == []


def test_step_table_shows_base_and_gain():
    rows = tables.step_table(nights_frame())
    base = [row for row in rows if row[0] == "v0 базовый"]
    assert base and base[0][3] == "—"
    mid = [row for row in rows if row[1] == "midpoint"]
    assert mid and mid[0][3].startswith("−")


def test_holdout_rows_without_file(tmp_path, monkeypatch):
    """Без сводки участников — пустой список, а не исключение."""
    monkeypatch.setattr(tables, "RESULTS", tmp_path)
    assert tables.holdout_rows() == []


@pytest.mark.parametrize("name", ["B1 midpoint", "v0 (базовый из v0.yaml)"])
def test_variant_order_contains_known_names(name):
    assert name in tables.VARIANT_ORDER
