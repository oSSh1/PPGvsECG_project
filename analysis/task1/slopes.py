"""Крутизна сигнала в каждой опорной точке В1: объяснение, почему midpoint.

Гипотеза: ошибка момента отметки примерно равна отношению шума к наклону
сигнала в выбранной точке. Значит победа `midpoint` должна быть видна не
только в MAE, но и в самом наклоне — иначе объяснение повисает.

Модуль считает наклон по всем четырём точкам на одних и тех же волнах:
одна и та же ночь, один канал, одна полоса. Так число «в 250 раз круче»
воспроизводимо, а не взято из прошлой версии отчёта.

Запуск:

    python -m analysis.task1.slopes
    python -m analysis.task1.slopes --nights p1_n01 p4_n01
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from analysis.common.ppg.channels import channel_quality
from analysis.common.ppg.reference_core import (
    FIDUCIALS,
    locate_points,
    prepare_block,
)
from analysis.common.ppg.run import _stream_arrays
from analysis.common.sync.sync import load_stream
from analysis.task1.night import load_config
from analysis.task1.save import RESULTS
from analysis.task1.sweep import all_nights

OUT = RESULTS / "slopes_summary.csv"


def night_slopes(night: str, cfg: dict) -> pd.DataFrame:
    """Наклон в каждой точке отметки: медиана по всем волнам ночи."""
    ppg_cfg = cfg["ppg"]
    stream = load_stream(night, "Verity", "ppg")
    _t, signals, fs_hz, blocks = _stream_arrays(stream)
    quality = channel_quality(signals, blocks, fs_hz)
    # Канал выбирается один раз на ночь — тот же принцип, что в варианте best.
    best = signals[int(np.argmax(quality.night))]

    rows: list[dict] = []
    for block in blocks:
        waves = prepare_block(
            _t[block], best[block], fs_hz,
            tuple(ppg_cfg["band_hz"]), ppg_cfg["detector_refractory_s"],
        )
        if not len(waves.tops):
            continue
        for fiducial in FIDUCIALS:
            points = locate_points(waves, fiducial)
            if not len(points.indices):
                continue
            # Наклон берём по модулю: точка может стоять на подъёме или спаде,
            # важна крутизна, а не направление.
            slope = np.abs(waves.derivative[points.indices])
            rows.append({
                "night": night,
                "fiducial": fiducial,
                "waves": len(points.indices),
                "slope_median": float(np.median(slope)),
            })

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    # Медиана по блокам, взвешенная числом волн: длинные блоки весомее.
    summary = (
        frame.groupby("fiducial")
        .apply(
            lambda g: pd.Series({
                "waves": g["waves"].sum(),
                "slope_median": np.average(g["slope_median"], weights=g["waves"]),
            }),
            include_groups=False,
        )
        .reset_index()
        .assign(night=night)
    )
    return summary[["night", "fiducial", "waves", "slope_median"]]


def run(nights: list[str] | None = None, *, save: bool = True) -> pd.DataFrame:
    """Наклоны по всем ночам и всем точкам отметки."""
    cfg = load_config()
    nights = nights or all_nights()
    frames = [night_slopes(night, cfg) for night in nights]
    table = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    if save and len(table):
        RESULTS.mkdir(parents=True, exist_ok=True)
        table.to_csv(OUT, index=False)
    return table


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """Сводка по точкам отметки: наклон, отношение к вершине, MAE."""
    result = (
        table.groupby("fiducial")
        .apply(
            lambda g: pd.Series({
                "waves": g["waves"].sum(),
                "slope_median": np.average(g["slope_median"], weights=g["waves"]),
                "nights": g["night"].nunique(),
            }),
            include_groups=False,
        )
        .reset_index()
    )
    peak = result.loc[result["fiducial"] == "peak", "slope_median"]
    if len(peak) and float(peak.iloc[0]) > 0:
        result["vs_peak"] = result["slope_median"] / float(peak.iloc[0])
    else:
        result["vs_peak"] = np.nan
    return result.sort_values("slope_median", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nights", nargs="+", default=None)
    args = parser.parse_args()

    table = run(args.nights)
    pd.set_option("display.width", 200)
    print("=== наклон сигнала в точке отметки, медиана по волнам ===")
    print(summary(table).round(1).to_string(index=False))
    print(f"\nСохранено: {OUT}")


if __name__ == "__main__":
    main()
