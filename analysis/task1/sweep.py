"""Прогон всех ночей и сравнение вариантов обработки ФПГ.

Три режима:

    python -m analysis.task1.sweep                  # v0 по всем ночам
    python -m analysis.task1.sweep --variants       # сравнить варианты (В1–В4)
    python -m analysis.task1.sweep --thresholds     # чувствительность порогов

Все результаты пишутся в `results/task1/`. ЭКГ, маски и качество ФПГ
считаются один раз на ночь и переиспользуются всеми вариантами (`task1.cache`),
поэтому сравнение 16 сочетаний занимает минуты, а не часы.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from analysis.task1.cache import NightData, prepare_night, run_variant
from analysis.task1.metrics.windows.metrics import variant_summary
from analysis.task1.night import load_config, run_night
from analysis.task1.save import RESULTS, night_row, save_night, save_summaries

ROOT = Path(__file__).resolve().parents[2]

#: Варианты для сравнения шагов В1–В4. Меняется один шаг за раз от v0.
VARIANTS: dict[str, dict] = {
    # Базовый вариант читается из v0.yaml. ВАЖНО: все остальные варианты
    # отличаются от него ОДНИМ шагом, включая интерполяцию. Иначе сравнение
    # нечестное: v0 на параболе, а В2 и В4 на none — и выигрыш В2 частично
    # объясняется не полосой, а тем, что там нет параболы.
    "v0 (базовый из v0.yaml)": {
        "channel": "best", "rate_hz": 175, "interpolation": "parabola",
        "band_hz": (0.5, 8), "fiducial": "maxd",
    },
    # В1: опорная точка
    "B1 peak": {
        "channel": "best", "rate_hz": 175, "interpolation": "parabola",
        "band_hz": (0.5, 8), "fiducial": "peak",
    },
    "B1 onset": {
        "channel": "best", "rate_hz": 175, "interpolation": "parabola",
        "band_hz": (0.5, 8), "fiducial": "onset",
    },
    "B1 midpoint": {
        "channel": "best", "rate_hz": 175, "interpolation": "parabola",
        "band_hz": (0.5, 8), "fiducial": "midpoint",
    },
    # В2: полоса фильтра
    "B2 0.5-4": {
        "channel": "best", "rate_hz": 175, "interpolation": "parabola",
        "band_hz": (0.5, 4), "fiducial": "maxd",
    },
    "B2 0.3-8": {
        "channel": "best", "rate_hz": 175, "interpolation": "parabola",
        "band_hz": (0.3, 8), "fiducial": "maxd",
    },
    "B2 0.3-4": {
        "channel": "best", "rate_hz": 175, "interpolation": "parabola",
        "band_hz": (0.3, 4), "fiducial": "maxd",
    },
    # В3: частота и интерполяция
    "B3 44 parabola": {
        "channel": "best", "rate_hz": 44, "interpolation": "parabola",
        "band_hz": (0.5, 8), "fiducial": "maxd",
    },
    "B3 44 none": {
        "channel": "best", "rate_hz": 44, "interpolation": "none",
        "band_hz": (0.5, 8), "fiducial": "maxd",
    },
    "B3 25 parabola": {
        "channel": "best", "rate_hz": 25, "interpolation": "parabola",
        "band_hz": (0.5, 8), "fiducial": "maxd",
    },
    # В4: каналы
    "B4 mean": {
        "channel": "mean", "rate_hz": 175, "interpolation": "parabola",
        "band_hz": (0.5, 8), "fiducial": "maxd",
    },
    "B4 median": {
        "channel": "median", "rate_hz": 175, "interpolation": "parabola",
        "band_hz": (0.5, 8), "fiducial": "maxd",
    },
    "B4 snr": {
        "channel": "snr", "rate_hz": 175, "interpolation": "parabola",
        "band_hz": (0.5, 8), "fiducial": "maxd",
    },
}


def all_nights() -> list[str]:
    config = yaml.safe_load(
        (ROOT / "analysis/config/nights.yaml").read_text(encoding="utf-8")
    )
    return [row["night"] for row in config["nights"]]


def run_nights(
    nights: list[str],
    *,
    channel: str = "best",
    rate_hz: int = 175,
    interpolation: str = "parabola",
    band_hz: tuple[float, float] = (0.5, 8),
    fiducial: str = "maxd",
    save: bool = True,
) -> pd.DataFrame:
    """v0 (или заданный вариант) по всем ночам. Таблица «ночь × метрики»."""
    cfg = load_config()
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
                cfg=cfg,
            )
        except Exception as error:  # noqa: BLE001
            # Одна плохая ночь не должна ронять прогон по остальным.
            print(f"  {night}: {type(error).__name__}: {error}")
            rows.append({"night": night, "error": f"{type(error).__name__}: {error}"})
            continue
        if save:
            save_night(result)
        rows.append(night_row(result))
    return pd.DataFrame(rows)


def compare_variants(
    nights: list[str],
    variants: dict[str, dict] | None = None,
    *,
    save: bool = True,
    save_details: bool = False,
    detail_nights: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Сравнивает варианты по всем ночам.

    Возвращает две таблицы: «вариант × метрика» (усреднение по всем окнам) и
    «вариант × ночь». Ночь считается один раз, варианты переиспользуют
    подготовленные данные.

    `save_details=True` пишет полные файлы (пары, метрики, окна, PAT) для
    каждой ночи и варианта; `detail_nights` ограничивает список ночей, чтобы
    не получить сотни мегабайт на диске.
    """
    variants = variants or VARIANTS
    cfg = load_config()
    night_rows: list[dict] = []
    pooled: dict[str, dict] = {}
    detail = set(detail_nights) if detail_nights else None

    for night in nights:
        try:
            data: NightData = prepare_night(night, cfg)
        except Exception as error:  # noqa: BLE001
            print(f"  {night}: {type(error).__name__}: {error}")
            continue
        print(f"ночь {night} подготовлена")
        for name, kwargs in variants.items():
            try:
                result = run_variant(data, **kwargs)
            except Exception as error:  # noqa: BLE001
                print(f"  {night}/{name}: {type(error).__name__}: {error}")
                continue
            from analysis.task1.metrics.beats.metrics import (
                f1_score,
                jitter_sigma_ms,
                p20_share,
            )

            masked = result["beat_metrics_masked"]
            masked["jitter_sigma_ms"] = jitter_sigma_ms(result["pairs_in_mask"])
            masked["p20_share"] = p20_share(result["pairs_in_mask"])
            masked.update(f1_score(result["pairs_in_mask"]))
            result["night"] = night
            result["variant_name"] = name
            row = night_row(result)
            row["variant_name"] = name
            night_rows.append(row)
            pooled.setdefault(name, {"windows": []})
            if len(result["windows"]):
                pooled[name]["windows"].append(result["windows"])
            if save_details and (detail is None or night in detail):
                save_night(result)
            print(
                f"  {name}: MAE {row['mae_ms']:.2f} мс, "
                f"σ {row['jitter_sigma_ms']:.2f} мс, F1 {row['f1']:.3f}, "
                f"окон {row['windows']}"
            )

    summary_input = {}
    for name, bucket in pooled.items():
        frames = bucket["windows"]
        if len(frames):
            summary_input[name] = {"windows": pd.concat(frames, ignore_index=True)}
        else:
            summary_input[name] = {"windows": pd.DataFrame()}
    variants_table = variant_summary(summary_input)

    nights_table = pd.DataFrame(night_rows)
    if save and len(nights_table):
        save_summaries(night_rows, variants_table)
    return variants_table, nights_table


def threshold_sensitivity(
    night: str,
    *,
    factors: tuple[float, ...] = (0.5, 1.0, 2.0),
) -> pd.DataFrame:
    """Как меняются метрики при изменении наших порогов в `factors` раз."""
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
        rows.append(
            {
                "pat_window_s": cfg["pairs"]["pat_median_window"],
                "max_removed_share": cfg["windows"]["max_removed_beats_share"],
                "pairs": masked["pairs"],
                "mae_ms": masked["mae_ms"],
                "sigma_ms": masked.get("jitter_sigma_ms", np.nan),
                "missed_per_1000": masked["missed_per_1000"],
                "windows": int(result["windows"]["in_mask"].sum())
                if len(result["windows"])
                else 0,
                "rmssd_error": _error(result["window_summary"], "rmssd_ms"),
                "sdnn_error": _error(result["window_summary"], "sdnn_ms"),
                "hf_error": _error(result["window_summary"], "hf_ms2"),
            }
        )
    return pd.DataFrame(rows)


def _error(summary: pd.DataFrame, metric: str) -> float:
    if summary is None or len(summary) == 0:
        return np.nan
    hit = summary.loc[summary["metric"] == metric]
    return float(hit["error_mean"].iloc[0]) if len(hit) else np.nan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nights", nargs="+", default=None)
    # Дефолты берутся из v0.yaml: конфиг должен быть единственным источником
    # истины, иначе CLI молча считает не тот вариант, что записан в конфиге.
    base = load_config()["ppg"]
    parser.add_argument("--channel", default=base["channels"])
    parser.add_argument("--rate-hz", type=int, default=base["rate_hz"])
    parser.add_argument(
        "--interpolation",
        default=base["interpolation"],
        choices=("none", "parabola", "spline", "upsample"),
    )
    parser.add_argument("--band-hz", nargs=2, type=float, default=base["band_hz"])
    parser.add_argument("--fiducial", default=base["fiducial"])
    parser.add_argument(
        "--variants", action="store_true", help="сравнить варианты В1–В4"
    )
    parser.add_argument(
        "--save-details",
        action="store_true",
        help="сохранить пары, метрики, окна и PAT по каждой ночи и варианту",
    )
    parser.add_argument(
        "--detail-nights",
        nargs="+",
        default=None,
        help="ограничить сохранение деталей этими ночами",
    )
    parser.add_argument(
        "--thresholds", action="store_true", help="проверить чувствительность порогов"
    )
    args = parser.parse_args()

    nights = args.nights or all_nights()
    pd.set_option("display.width", 220)

    if args.variants:
        table, per_night = compare_variants(
            nights,
            save_details=args.save_details,
            detail_nights=args.detail_nights,
        )
        print()
        print("=== вариант × метрика (ошибка = ЭКГ − ФПГ, все окна) ===")
        print(table.to_string(index=False))
        print()
        print("=== главные метрики по ночам ===")
        columns = [
            c
            for c in (
                "variant_name", "night", "mae_ms", "jitter_sigma_ms",
                "f1", "missed_per_1000", "extra_per_1000", "windows",
            )
            if c in per_night.columns
        ]
        print(per_night[columns].to_string(index=False))
        print()
        print(f"Сохранено в {RESULTS}")
        return

    if args.thresholds:
        for night in nights:
            print(f"=== {night}: чувствительность порогов ===")
            try:
                print(threshold_sensitivity(night).to_string(index=False))
            except Exception as error:  # noqa: BLE001
                print(f"  ошибка: {type(error).__name__}: {error}")
        return

    table = run_nights(
        nights,
        channel=args.channel,
        rate_hz=args.rate_hz,
        interpolation=args.interpolation,
        band_hz=tuple(args.band_hz),
        fiducial=args.fiducial,
    )
    print(table.to_string(index=False))
    ok = table.dropna(subset=["mae_ms"]) if "mae_ms" in table else table
    if len(ok):
        print()
        print(
            "по всем ночам: MAE {:.2f} мс, σ {:.2f} мс, "
            "пропусков {:.1f}/1000, лишних {:.1f}/1000, окон {}".format(
                ok["mae_ms"].mean(),
                ok["jitter_sigma_ms"].mean(),
                ok["missed_per_1000"].mean(),
                ok["extra_per_1000"].mean(),
                int(ok["windows"].sum()),
            )
        )
    print(f"\nСохранено в {RESULTS}")


if __name__ == "__main__":
    main()
