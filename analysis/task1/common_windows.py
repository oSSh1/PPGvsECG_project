"""Сравнение вариантов на ОДНИХ И ТЕХ ЖЕ окнах.

Зачем: окно попадает в сводку, только если внутри него не слишком много
потерянных ударов. Вариант, который теряет больше ударов, теряет и окна —
и его ошибка считается по более лёгкому набору окон. Сравнивать такие
средние напрямую нельзя: разница может объясняться не качеством, а тем,
что варианты оценены на разных окнах.

Модуль сохраняет ошибки по каждому окну для каждого варианта, затем считает
сводку на пересечении: только окна, которые прошли у ВСЕХ сравниваемых
вариантов.

Запуск:

    python -m analysis.task1.common_windows
    python -m analysis.task1.common_windows --variants "B1 midpoint" "B1 peak"
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from analysis.task1.cache import prepare_night, run_variant
from analysis.task1.night import load_config
from analysis.task1.save import RESULTS
from analysis.task1.sweep import VARIANTS, all_nights

DETAIL = RESULTS / "windows_per_variant.csv"
SUMMARY = RESULTS / "windows_common_summary.csv"

METRICS = ("heart_rate_bpm", "rmssd_ms", "sdnn_ms", "hf_ms2")


def collect(nights: list[str] | None = None, *, save: bool = True) -> pd.DataFrame:
    """Ошибки по каждому окну для каждого варианта и ночи."""
    cfg = load_config()
    nights = nights or all_nights()
    frames: list[pd.DataFrame] = []

    for night in nights:
        data = prepare_night(night, cfg)
        print(f"ночь {night} подготовлена", flush=True)
        for name, kwargs in VARIANTS.items():
            result = run_variant(data, **kwargs)
            table = result["windows"]
            if table is None or table.empty:
                continue
            frame = table[
                ["start_ns", "end_ns", "in_mask"]
                + [f"error_{metric}" for metric in METRICS]
            ].copy()
            frame.insert(0, "variant", name)
            frame.insert(0, "night", night)
            frames.append(frame)
            print(
                f"  {name}: окон {len(frame)}, в маске {int(frame['in_mask'].sum())}",
                flush=True,
            )

    table = pd.concat(frames, ignore_index=True)
    if save:
        RESULTS.mkdir(parents=True, exist_ok=True)
        table.to_csv(DETAIL, index=False)
    return table


def common_summary(
    table: pd.DataFrame,
    variants: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Сводка на общих окнах.

    Возвращает две таблицы: по варианту и метрике (на общих окнах) и
    «сколько окон потерял каждый вариант» — это и есть цена охвата.
    """
    variants = variants or sorted(table["variant"].unique())
    subset = table.loc[table["variant"].isin(variants)]

    # Ключ окна — ночь и начало: границы окон одинаковы для всех вариантов,
    # их задаёт маска ночи, а не вариант обработки ФПГ.
    key = ["night", "start_ns"]
    passed = (
        subset.loc[subset["in_mask"]]
        .groupby(key)["variant"]
        .nunique()
        .rename("variants_passed")
        .reset_index()
    )
    common_keys = passed.loc[passed["variants_passed"] == len(variants), key]

    inside = subset.merge(common_keys, on=key, how="inner")
    inside = inside.loc[inside["in_mask"]]

    rows = []
    for name in variants:
        part = inside.loc[inside["variant"] == name]
        if part.empty:
            continue
        for metric in METRICS:
            error = part[f"error_{metric}"].to_numpy(float)
            error = error[np.isfinite(error)]
            if not error.size:
                continue
            sd = float(np.std(error, ddof=1)) if error.size > 1 else np.nan
            rows.append({
                "variant": name,
                "metric": metric,
                "windows": int(error.size),
                "error_mean": float(np.mean(error)),
                "loa_low": float(np.mean(error) - 1.96 * sd) if np.isfinite(sd) else np.nan,
                "loa_high": float(np.mean(error) + 1.96 * sd) if np.isfinite(sd) else np.nan,
                "mae": float(np.mean(np.abs(error))),
            })
    summary = pd.DataFrame(rows)

    # Охват: сколько окон прошло у варианта против общего набора.
    total_common = len(common_keys)
    coverage = []
    for name in variants:
        part = subset.loc[subset["variant"] == name]
        coverage.append({
            "variant": name,
            "windows_all": len(part),
            "windows_in_mask": int(part["in_mask"].sum()),
            "windows_common": total_common,
            "share_in_mask": float(part["in_mask"].mean()) if len(part) else np.nan,
        })
    return summary, pd.DataFrame(coverage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nights", nargs="+", default=None)
    parser.add_argument("--variants", nargs="+", default=None)
    parser.add_argument(
        "--from-detail", action="store_true",
        help="не считать заново, а прочитать готовые окна",
    )
    args = parser.parse_args()

    if args.from_detail and DETAIL.is_file():
        table = pd.read_csv(DETAIL)
    else:
        table = collect(args.nights)

    summary, coverage = common_summary(table, args.variants)
    pd.set_option("display.width", 220)
    print("\n=== ошибки окон на общих окнах ===")
    pivot = summary.pivot(index="variant", columns="metric", values="error_mean")
    print(pivot.round(3).to_string())
    print("\n=== MAE на общих окнах ===")
    mae = summary.pivot(index="variant", columns="metric", values="mae")
    print(mae.round(3).to_string())
    print("\n=== охват окон ===")
    print(coverage.round(3).to_string(index=False))

    if not table.empty:
        summary.to_csv(SUMMARY, index=False)
        print(f"\nСохранено: {SUMMARY}")


if __name__ == "__main__":
    main()
