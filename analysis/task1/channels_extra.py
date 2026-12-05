"""Прогон недостающих режимов канала (В4).

Зачем: в основном сравнении проверены четыре правила объединения каналов
(`best`, `mean`, `median`, `snr`), но не проверены отдельные каналы
(`ch0`, `ch1`, `ch2`) и выбор лучшего канала в каждом окне (`best_window`).
Из-за этого на вопрос «почему проверены не все варианты» нечего ответить.

Модуль считает эти четыре режима на базовых настройках и складывает
результат в отдельный файл, не меняя `nights_summary.csv`: сначала надо
посмотреть, обгоняют ли они текущего победителя.

Запуск:

    python -m analysis.task1.channels_extra
    python -m analysis.task1.channels_extra --modes ch0 ch1
"""
from __future__ import annotations

import argparse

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

OUT = RESULTS / "channels_extra.csv"

#: Режимы канала, которых нет в основном сравнении.
EXTRA_MODES = ("ch0", "ch1", "ch2", "best_window")


def run(modes: tuple[str, ...] = EXTRA_MODES,
        nights: list[str] | None = None, *, save: bool = True) -> pd.DataFrame:
    """Считает указанные режимы канала на базовых настройках.

    Все остальные параметры — из `v0.yaml`, чтобы отличие было ровно
    в одном столбце: как и в основном прогоне.
    """
    cfg = load_config()
    ppg = cfg["ppg"]
    nights = nights or all_nights()
    rows = []

    for night in nights:
        data = prepare_night(night, cfg)
        print(f"ночь {night} подготовлена", flush=True)
        for mode in modes:
            result = run_variant(
                data,
                channel=mode,
                rate_hz=ppg["rate_hz"],
                interpolation=ppg["interpolation"],
                band_hz=tuple(ppg["band_hz"]),
                fiducial=ppg["fiducial"],
            )
            masked = result["beat_metrics_masked"]
            masked["jitter_sigma_ms"] = jitter_sigma_ms(result["pairs_in_mask"])
            masked["p20_share"] = p20_share(result["pairs_in_mask"])
            masked.update(f1_score(result["pairs_in_mask"]))
            result["night"] = night
            name = f"C {mode}"
            result["variant_name"] = name
            row = night_row(result)
            row["variant_name"] = name
            rows.append(row)
            print(
                f"  {name}: MAE {row['mae_ms']:.2f}, "
                f"σ {row['jitter_sigma_ms']:.2f}, окон {row['windows']}",
                flush=True,
            )

    table = pd.DataFrame(rows)
    if save and len(table):
        RESULTS.mkdir(parents=True, exist_ok=True)
        table.to_csv(OUT, index=False)
    return table


def summary(table: pd.DataFrame, baseline: pd.DataFrame | None = None) -> pd.DataFrame:
    """Сводка по режимам плюс сравнение с текущим победителем."""
    g = table.groupby("variant_name").agg(
        MAE=("mae_ms", "mean"),
        sigma=("jitter_sigma_ms", "mean"),
        miss=("missed_per_1000", "mean"),
        windows=("windows", "sum"),
        nights=("night", "nunique"),
    )
    if baseline is not None and not baseline.empty:
        base = baseline.groupby("variant_name").agg(
            MAE=("mae_ms", "mean"),
        )["MAE"]
        if "B1 midpoint" in base.index:
            g["vs_midpoint"] = (
                (g["MAE"] - base["B1 midpoint"]) / base["B1 midpoint"] * 100
            )
        if "v0 (базовый из v0.yaml)" in base.index:
            g["vs_base"] = (
                (g["MAE"] - base.loc["v0 (базовый из v0.yaml)"])
                / base.loc["v0 (базовый из v0.yaml)"] * 100
            )
    return g.sort_values("MAE")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", default=list(EXTRA_MODES))
    parser.add_argument("--nights", nargs="+", default=None)
    args = parser.parse_args()

    table = run(tuple(args.modes), args.nights)
    baseline = pd.read_csv(RESULTS / "nights_summary.csv")
    pd.set_option("display.width", 200)
    print("\n=== режимы канала, которых не было в основном прогоне ===")
    print(summary(table, baseline).round(2).to_string())
    print(f"\nСохранено: {OUT}")


if __name__ == "__main__":
    main()
