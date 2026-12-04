"""Сетка В1 × В2 и проверка интерполяции при 175 Гц.

Зачем отдельный режим: план проекта разрешает менять В1 и В2 (точку отметки и
полосу) только вместе, потому что они влияют друг на друга. Проверка по одному
шагу этого взаимодействия не видит.

Запуск:

    python -m analysis.task1.grid --b1-b2
    python -m analysis.task1.grid --interp

Результаты пишутся в `results/task1/`. Ночь считается один раз, все сочетания
переиспользуют подготовленные ЭКГ и маски (`task1.cache`).
"""
from __future__ import annotations

import argparse
import itertools

import pandas as pd

from analysis.task1.cache import prepare_night, run_variant
from analysis.task1.metrics.beats.metrics import (
    f1_score,
    jitter_sigma_ms,
    p20_share,
)
from analysis.task1.night import load_config
from analysis.task1.save import RESULTS, night_row
from analysis.task1.sweep import all_nights

#: Точки отметки удара (В1).
FIDUCIALS = ("maxd", "midpoint", "onset", "peak")

#: Полосы фильтра (В2).
BANDS = ((0.5, 8), (0.5, 4), (0.3, 8), (0.3, 4))

#: Способы уточнения момента (В3).
INTERPOLATIONS = ("none", "parabola", "spline", "upsample")


def _run(data, *, fiducial: str, band: tuple[float, float],
         interpolation: str, rate_hz: int = 175) -> dict:
    """Один вариант на подготовленной ночи плюс метрики, которых нет в кеше."""
    result = run_variant(
        data,
        channel="best",
        rate_hz=rate_hz,
        interpolation=interpolation,
        band_hz=band,
        fiducial=fiducial,
    )
    masked = result["beat_metrics_masked"]
    masked["jitter_sigma_ms"] = jitter_sigma_ms(result["pairs_in_mask"])
    masked["p20_share"] = p20_share(result["pairs_in_mask"])
    masked.update(f1_score(result["pairs_in_mask"]))
    result["night"] = data.night
    return result


def _summarize(rows: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    summary = (
        table.groupby("variant_name")
        .agg(
            MAE=("mae_ms", "mean"),
            sigma=("jitter_sigma_ms", "mean"),
            miss=("missed_per_1000", "mean"),
            f1=("f1", "mean"),
            okon=("windows", "sum"),
        )
        .round(3)
        .sort_values("MAE")
    )
    return summary


def b1_b2(nights: list[str], *, save: bool = True) -> pd.DataFrame:
    """Сетка «точка отметки × полоса»: 16 сочетаний."""
    cfg = load_config()
    rows = []
    for night in nights:
        data = prepare_night(night, cfg)
        for fiducial, band in itertools.product(FIDUCIALS, BANDS):
            # В сетке В1 × В2 интерполяция намеренно выключена: изолируем
            # эффект точки и полосы. Влияние интерполяции меряется отдельно
            # в `interp()`. Это не расхождение с конфигом, а условие опыта.
            result = _run(
                data, fiducial=fiducial, band=band, interpolation="none"
            )
            row = night_row(result)
            row["variant_name"] = f"{fiducial}|{band[0]}-{band[1]}"
            rows.append(row)
            print(
                f"{night} {row['variant_name']}: "
                f"MAE {row['mae_ms']:.2f} сигма {row['jitter_sigma_ms']:.2f} "
                f"пропуски {row['missed_per_1000']:.1f}",
                flush=True,
            )
    summary = _summarize(rows)
    if save:
        RESULTS.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(RESULTS / "grid_b1_b2_nights.csv", index=False)
        summary.to_csv(RESULTS / "grid_b1_b2_summary.csv")
    return summary


def interp(nights: list[str], *, save: bool = True) -> pd.DataFrame:
    """Влияние интерполяции при 175 Гц на двух точках отметки."""
    cfg = load_config()
    rows = []
    for night in nights:
        data = prepare_night(night, cfg)
        for fiducial, interpolation in itertools.product(
            ("maxd", "midpoint"), INTERPOLATIONS
        ):
            result = _run(
                data,
                fiducial=fiducial,
                band=(0.5, 4),
                interpolation=interpolation,
            )
            row = night_row(result)
            row["variant_name"] = f"{fiducial}|{interpolation}"
            rows.append(row)
            print(
                f"{night} {row['variant_name']}: "
                f"MAE {row['mae_ms']:.2f} сигма {row['jitter_sigma_ms']:.2f}",
                flush=True,
            )
    summary = _summarize(rows)
    if save:
        RESULTS.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(RESULTS / "interp_nights.csv", index=False)
        summary.to_csv(RESULTS / "interp_summary.csv")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b1-b2", action="store_true", help="сетка точка × полоса")
    parser.add_argument("--interp", action="store_true", help="интерполяция при 175 Гц")
    parser.add_argument("--nights", nargs="+", default=None)
    args = parser.parse_args()

    nights = args.nights or all_nights()
    pd.set_option("display.width", 200)

    if args.b1_b2:
        print("=== В1 × В2: точка отметки × полоса ===")
        print(b1_b2(nights).to_string())
        return
    if args.interp:
        print("=== интерполяция при 175 Гц, полоса 0,5–4 ===")
        print(interp(nights).to_string())
        return
    parser.error("укажите --b1-b2 или --interp")


if __name__ == "__main__":
    main()
