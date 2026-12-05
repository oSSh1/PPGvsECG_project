"""Разброс между участниками: то, чего не было при двух людях.

План проекта: выбор конвейера на людях 1-3, подтверждение на 4-5.
Здесь считаются две вещи:

1. насколько метрики различаются **между участниками** (а не между ночами);
2. сохраняется ли преимущество выбранного конвейера на отложенном участнике.

Запуск:

    python -m analysis.task1.participants
    python -m analysis.task1.participants --check
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from analysis.task1.report.source import RESULTS, ROOT

OUT = ROOT / "results/task1/participants_summary.csv"
NIGHTS = ROOT / "analysis/config/nights.yaml"


def load() -> tuple[pd.DataFrame, dict[str, str]]:
    nights = pd.read_csv(RESULTS / "nights_summary.csv")
    import yaml
    config = yaml.safe_load(NIGHTS.read_text(encoding="utf-8"))
    person = {row["night"]: row["person"] for row in config["nights"]}
    nights["person"] = nights["night"].map(person)
    if nights["person"].isna().any():
        missing = nights.loc[nights["person"].isna(), "night"].unique()
        raise ValueError(f"Ночи без участника в nights.yaml: {missing}")
    return nights, person


def by_participant(nights: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Метрики варианта по каждому участнику: медиана и разброс между ночами."""
    subset = nights.loc[nights["variant_name"] == variant]
    rows = []
    for person, group in subset.groupby("person"):
        rows.append({
            "person": person,
            "nights": len(group),
            "MAE_median": group["mae_ms"].median(),
            "MAE_iqr": group["mae_ms"].quantile(0.75) - group["mae_ms"].quantile(0.25),
            "sigma_median": group["jitter_sigma_ms"].median(),
            "miss_median": group["missed_per_1000"].median(),
            "mask_median": group["mask_share"].median(),
            "windows": int(group["windows"].sum()),
        })
    return pd.DataFrame(rows)


def spread_between_people(nights: pd.DataFrame) -> pd.DataFrame:
    """Насколько метрики различаются между людьми против разброса внутри человека.

    Если разброс между людьми больше, чем внутри одного человека, то
    сравнивать варианты по среднему опасно: разница между людьми перевесит.
    """
    base = nights.loc[nights["variant_name"].str.startswith("v0")]
    rows = []
    for metric in ("mae_ms", "jitter_sigma_ms", "missed_per_1000"):
        per_person = base.groupby("person")[metric].median()
        within = base.groupby("person")[metric].apply(
            lambda s: s.quantile(0.75) - s.quantile(0.25)
        )
        between = per_person.max() - per_person.min()
        rows.append({
            "metric": metric,
            "between_people_range": between,
            "within_person_iqr_median": within.median(),
            "ratio": between / within.median() if within.median() else np.nan,
            "n_people": per_person.size,
        })
    return pd.DataFrame(rows)


def chosen_variant(nights: pd.DataFrame) -> str:
    """Имя варианта с лучшим средним MAE."""
    means = nights.groupby("variant_name")["mae_ms"].mean()
    return str(means.idxmin())


def holdout_check(nights: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Сравнение варианта с базовым на каждом участнике отдельно.

    Показывает, переносится ли выигрыш на человека, которого не видели при выборе.
    """
    base_name = next(
        (n for n in nights["variant_name"].unique() if str(n).startswith("v0")), None
    )
    if base_name is None:
        raise ValueError("в nights_summary нет базового варианта")
    rows = []
    for person in sorted(nights["person"].unique()):
        best = nights.loc[(nights["person"] == person) & (nights["variant_name"] == variant)]
        base = nights.loc[(nights["person"] == person) & (nights["variant_name"] == base_name)]
        if best.empty or base.empty:
            continue
        gain = base["mae_ms"].median() - best["mae_ms"].median()
        rows.append({
            "person": person,
            "nights": len(best),
            "variant_MAE": best["mae_ms"].median(),
            "base_MAE": base["mae_ms"].median(),
            "gain_ms": gain,
            "gain_pct": gain / base["mae_ms"].median() * 100 if base["mae_ms"].median() else np.nan,
            "wins": int((best["mae_ms"].to_numpy() < base["mae_ms"].to_numpy()).sum()),
        })
    return pd.DataFrame(rows)


def build(save: bool = True) -> pd.DataFrame:
    nights, _ = load()
    variant = chosen_variant(nights)
    parts = []
    per = by_participant(nights, variant)
    per.insert(0, "table", "by_participant")
    parts.append(per)
    spread = spread_between_people(nights)
    spread.insert(0, "table", "spread")
    parts.append(spread)
    hold = holdout_check(nights, variant)
    hold.insert(0, "table", "holdout")
    parts.append(hold)

    result = pd.concat(parts, ignore_index=True, sort=False)
    if save:
        RESULTS.mkdir(parents=True, exist_ok=True)
        result.to_csv(OUT, index=False)
    return result, variant, per, spread, hold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="только показать, не записывать")
    args = parser.parse_args()

    _, variant, per, spread, hold = build(save=not args.check)
    pd.set_option("display.width", 200)

    people = sorted(per["person"])
    print(f"Участников: {len(people)} ({', '.join(people)}), ночей: {per['nights'].sum()}")
    print(f"Выбранный вариант (лучший средний MAE): {variant}\n")

    print("=== По участникам ===")
    print(per.drop(columns=["table"]).round(3).to_string(index=False))

    print("\n=== Разброс между людьми против разброса внутри человека ===")
    print(spread.drop(columns=["table"]).round(3).to_string(index=False))
    print("\nratio > 1 значит: различия между людьми больше, чем ночь к ночи у одного.")

    print("\n=== Переносится ли выигрыш на отложенного участника ===")
    print(hold.drop(columns=["table"]).round(3).to_string(index=False))
    if not args.check:
        print(f"\nСохранено: {OUT}")


if __name__ == "__main__":
    main()
