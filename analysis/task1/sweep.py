"""Прогон всех ночей и проверка чувствительности порогов.

Отвечает на два вопроса документа v0:

1. Какие цифры даёт v0 на всех ночах (таблица «вариант × ночь»).
2. Меняется ли вывод, если порог уменьшить или увеличить вдвое. Если почти
   не меняется — порог выбран спокойно; если сильно — это надо написать.

Запуск:

    .tools/uv run python -m analysis.task1.sweep --nights p1_n01 p1_n02
    .tools/uv run python -m analysis.task1.sweep --thresholds

Файлы не сохраняются: таблицы печатаются и остаются в памяти.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from analysis.task1.night import load_config, run_night

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "analysis/config/v0.yaml"


def night_row(result: dict) -> dict:
    """Одна строка таблицы результатов: вариант × ночь."""
    masked = result["beat_metrics_masked"]
    pat = result["pat"]
    summary = result["window_summary"]
    row = {
        "night": result["night"],
        "channel": result["variant"]["channel"],
        "rate_hz": result["variant"]["rate_hz"],
        "interpolation": result["variant"]["interpolation"],
        "fiducial": result["variant"]["fiducial"],
        "mask_share": result["mask_stats"]["candidate_share"],
        "ecg_beats": result["ecg_beats"],
        "ppg_beats": result["ppg_beats"],
        "pairs": masked["pairs"],
        "mae_ms": masked["mae_ms"],
        "bias_ms": masked["bias_ms"],
        "missed_per_1000": masked["missed_per_1000"],
        "extra_per_1000": masked["extra_per_1000"],
        "pat_median_ms": pat["pat_median_ms"],
        "pat_iqr_ms": pat["pat_iqr_ms"],
    }
    for metric in ("heart_rate_bpm", "rmssd_ms", "sdnn_ms", "hf_ms2"):
        if len(summary):
            hit = summary.loc[summary["metric"] == metric]
            row[f"windows_{metric}"] = float(hit["bias"].iloc[0]) if len(hit) else np.nan
        else:
            row[f"windows_{metric}"] = np.nan
    row["windows"] = int(result["windows"]["in_mask"].sum()) if len(result["windows"]) else 0
    return row


def run_nights(
    nights: list[str],
    *,
    channel: str = "best",
    rate_hz: int = 175,
    interpolation: str = "none",
    band_hz: tuple[float, float] = (0.5, 8),
    fiducial: str = "maxd",
) -> pd.DataFrame:
    """Таблица результатов по списку ночей."""
    rows = []
    for night in nights:
        try:
            result = run_night(
                night,
                channel=channel,
                rate_hz=rate_hz,
                interpolation=interpolation,
                band_hz=band_hz,
                fiducial=fiducial,
            )
        # Одна плохая ночь не должна ронять прогон по всем остальным:
        # причина попадает в таблицу, а не выбрасывается молча.
        except Exception as error:  # noqa: BLE001
            rows.append({"night": night, "error": f"{type(error).__name__}: {error}"})
            continue
        rows.append(night_row(result))
    return pd.DataFrame(rows)


def threshold_sensitivity(
    night: str,
    *,
    factors: tuple[float, ...] = (0.5, 1.0, 2.0),
) -> pd.DataFrame:
    """Как меняются метрики при изменении порогов в `factors` раз.

    Проверяются два порога, которые мы обосновываем:
    `pairs.pat_median_window` и `windows.max_removed_beats_share`.
    """
    base = load_config()
    rows = []
    for factor in factors:
        cfg = yaml.safe_load(yaml.safe_dump(base))
        pat_window = cfg["pairs"].get("pat_median_window") or 300.0
        share = cfg["windows"].get("max_removed_beats_share")
        share = 0.1 if share is None else float(share)
        cfg["pairs"]["pat_median_window"] = float(pat_window) * factor
        cfg["windows"]["max_removed_beats_share"] = min(1.0, share * factor)

        result = run_night(night, cfg=cfg)
        masked = result["beat_metrics_masked"]
        summary = result["window_summary"]
        rows.append(
            {
                "pat_window_s": cfg["pairs"]["pat_median_window"],
                "max_removed_share": cfg["windows"]["max_removed_beats_share"],
                "pairs": masked["pairs"],
                "mae_ms": masked["mae_ms"],
                "missed_per_1000": masked["missed_per_1000"],
                "windows": int(result["windows"]["in_mask"].sum()) if len(result["windows"]) else 0,
                "rmssd_bias": _bias(summary, "rmssd_ms"),
                "sdnn_bias": _bias(summary, "sdnn_ms"),
                "hf_bias": _bias(summary, "hf_ms2"),
            }
        )
    return pd.DataFrame(rows)


def _bias(summary: pd.DataFrame, metric: str) -> float:
    if summary is None or len(summary) == 0:
        return np.nan
    hit = summary.loc[summary["metric"] == metric]
    return float(hit["bias"].iloc[0]) if len(hit) else np.nan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nights", nargs="+", default=None)
    parser.add_argument("--channel", default="best")
    parser.add_argument("--rate-hz", type=int, default=175)
    parser.add_argument(
        "--interpolation",
        default="none",
        choices=("none", "parabola", "spline", "upsample"),
    )
    parser.add_argument("--band-hz", nargs=2, type=float, default=[0.5, 8.0])
    parser.add_argument("--fiducial", default="maxd")
    parser.add_argument(
        "--thresholds",
        action="store_true",
        help="проверить чувствительность порогов вместо прогона всех ночей",
    )
    args = parser.parse_args()

    load_config()
    nights = args.nights or [
        row["night"]
        for row in yaml.safe_load(
            (ROOT / "analysis/config/nights.yaml").read_text(encoding="utf-8")
        )["nights"]
    ]

    if args.thresholds:
        for night in nights:
            print(f"=== {night}: чувствительность порогов ===")
            try:
                table = threshold_sensitivity(night)
            except Exception as error:  # noqa: BLE001
                print(f"  ошибка: {type(error).__name__}: {error}")
                continue
            print(table.to_string(index=False))
        return

    table = run_nights(
        nights,
        channel=args.channel,
        rate_hz=args.rate_hz,
        interpolation=args.interpolation,
        band_hz=tuple(args.band_hz),
        fiducial=args.fiducial,
    )
    pd.set_option("display.width", 200)
    print(table.to_string(index=False))
    if "mae_ms" in table:
        ok = table.dropna(subset=["mae_ms"])
        if len(ok):
            print()
            print(
                "по всем ночам: MAE {:.2f} мс, пропусков {:.1f}/1000, лишних {:.1f}/1000".format(ok["mae_ms"].mean(), ok["missed_per_1000"].mean(), ok["extra_per_1000"].mean())
            )


if __name__ == "__main__":
    main()
