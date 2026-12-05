"""Таблицы для слайдов: числа берутся из CSV, ничего не набирается руками.

Зачем отдельный модуль: слайды и отчёт должны показывать одни и те же числа.
Если таблица на слайде собирается этим кодом из `results/task1/`, разойтись
с отчётом она не может.

Запуск (печатает таблицы в консоль, для проверки):

    python -m analysis.task1.slides_tables
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "results/task1"

#: Порядок вариантов на слайде: от лучшего к худшему по MAE интервалов.
VARIANT_ORDER = (
    "B1 midpoint",
    "B2 0.5-4",
    "B2 0.3-4",
    "B3 25 parabola",
    "B4 snr",
    "B4 mean",
    "B3 44 parabola",
    "B4 median",
    "v0 (базовый из v0.yaml)",
    "B2 0.3-8",
    "B1 onset",
    "B1 peak",
    "B3 44 none",
)

METRIC_LABELS = {
    "heart_rate_bpm": "ЧСС",
    "rmssd_ms": "RMSSD",
    "sdnn_ms": "SDNN",
    "hf_ms2": "HF",
}

METRIC_UNITS = {
    "heart_rate_bpm": "уд/мин",
    "rmssd_ms": "мс",
    "sdnn_ms": "мс",
    "hf_ms2": "мс²",
}


def f(value, digits: int = 2) -> str:
    """Число по-русски: запятая вместо точки, типографский минус."""
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(number):
        return "—"
    text = f"{number:.{digits}f}".replace(".", ",")
    # Минус из Python — дефис; в презентации он выглядит как чужой символ.
    return text.replace("-", "−")


def load_nights() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "nights_summary.csv")


def load_variants() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "variants_summary.csv")


def variants_table(nights: pd.DataFrame | None = None) -> list[list[str]]:
    """Строки таблицы «все 13 вариантов»: MAE, σ, пропуски, F1, окна."""
    nights = nights if nights is not None else load_nights()
    grouped = nights.groupby("variant_name").agg(
        MAE=("mae_ms", "mean"),
        sigma=("jitter_sigma_ms", "mean"),
        miss=("missed_per_1000", "mean"),
        f1=("f1", "mean"),
        windows=("windows", "sum"),
    )
    order = [name for name in VARIANT_ORDER if name in grouped.index]
    order += [name for name in grouped.index if name not in order]
    rows = []
    for name in order:
        row = grouped.loc[name]
        rows.append([
            name,
            f(row["MAE"]),
            f(row["sigma"]),
            f(row["miss"], 1),
            f(row["f1"], 3),
            str(int(row["windows"])),
        ])
    return rows


def window_metrics_table(
    variants: pd.DataFrame | None = None,
    *,
    variant: str = "v0 (базовый из v0.yaml)",
    digits: dict[str, int] | None = None,
) -> list[list[str]]:
    """Ошибки окон для одного варианта: смещение, границы согласия, MAE."""
    variants = variants if variants is not None else load_variants()
    digits = digits or {"heart_rate_bpm": 2, "rmssd_ms": 2, "sdnn_ms": 2, "hf_ms2": 1}
    part = variants.loc[variants["variant"] == variant]
    rows = []
    for metric in ("heart_rate_bpm", "rmssd_ms", "sdnn_ms", "hf_ms2"):
        hit = part.loc[part["metric"] == metric]
        if not len(hit):
            continue
        row = hit.iloc[0]
        d = digits[metric]
        rows.append([
            METRIC_LABELS[metric],
            METRIC_UNITS[metric],
            f(row["error_mean"], d),
            f(row["loa_low"], d),
            f(row["loa_high"], d),
            f(row["mae"], d),
            str(int(row["windows"])),
        ])
    return rows


def step_table(nights: pd.DataFrame | None = None) -> list[list[str]]:
    """Вклад шагов В1–В4: каждый шаг против базового v0."""
    nights = nights if nights is not None else load_nights()
    grouped = nights.groupby("variant_name").agg(
        MAE=("mae_ms", "mean"),
        sigma=("jitter_sigma_ms", "mean"),
        miss=("missed_per_1000", "mean"),
        windows=("windows", "sum"),
    )
    base = grouped.loc["v0 (базовый из v0.yaml)"]
    steps = [
        ("v0 базовый", "—", "v0 (базовый из v0.yaml)"),
        ("В1 точка", "midpoint", "B1 midpoint"),
        ("В1 точка", "peak", "B1 peak"),
        ("В1 точка", "onset", "B1 onset"),
        ("В2 полоса", "0,5–4 Гц", "B2 0.5-4"),
        ("В2 полоса", "0,3–4 Гц", "B2 0.3-4"),
        ("В2 полоса", "0,3–8 Гц", "B2 0.3-8"),
        ("В3 частота", "25 Гц + парабола", "B3 25 parabola"),
        ("В3 частота", "44 Гц + парабола", "B3 44 parabola"),
        ("В3 частота", "44 Гц без параболы", "B3 44 none"),
        ("В4 каналы", "среднее", "B4 mean"),
        ("В4 каналы", "медиана", "B4 median"),
        ("В4 каналы", "по SNR", "B4 snr"),
    ]
    rows = []
    for step, what, name in steps:
        if name not in grouped.index:
            continue
        row = grouped.loc[name]
        # Изменение MAE к базовому в процентах: минус — стало лучше.
        delta = (row["MAE"] - base["MAE"]) / base["MAE"] * 100
        if name == "v0 (базовый из v0.yaml)":
            change = "—"
        elif abs(delta) < 0.5:
            change = "0 %"
        elif delta < 0:
            change = f"−{abs(delta):.0f} %"
        else:
            change = f"+{delta:.0f} %"
        rows.append([
            step,
            what,
            f(row["MAE"]),
            change,
            f(row["sigma"]),
            f(row["miss"], 1),
            str(int(row["windows"])),
        ])
    return rows


def holdout_rows() -> list[list[str]]:
    """Перенос выигрыша на каждого участника."""
    path = RESULTS / "participants_summary.csv"
    if not path.is_file():
        return []
    table = pd.read_csv(path)
    hold = table.loc[table["table"] == "holdout"]
    rows = []
    for _, row in hold.iterrows():
        rows.append([
            str(row["person"]),
            str(int(row["nights"])),
            f(row["variant_MAE"]),
            f(row["base_MAE"]),
            f(row["gain_pct"], 1) + " %",
            f"{int(row['wins'])} из {int(row['nights'])}",
        ])
    return rows


if __name__ == "__main__":
    nights = load_nights()
    variants = load_variants()
    print("=== 13 вариантов ===")
    for row in variants_table(nights):
        print(" | ".join(row))
    print("\n=== окна, базовый ===")
    for row in window_metrics_table(variants):
        print(" | ".join(row))
    print("\n=== шаги ===")
    for row in step_table(nights):
        print(" | ".join(row))
    print("\n=== отложенный участник ===")
    for row in holdout_rows():
        print(" | ".join(row))
