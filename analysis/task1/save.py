"""Сохранение результатов в `results/task1/`.

Задание и схема проекта требуют, чтобы у каждого результата было видно, каким
кодом и с какими настройками он получен. Без файлов вся работа существует
только в консоли, и следующий человек её не увидит.

Структура:

    results/task1/<ночь>_<вариант>_pairs.csv       таблица пар
    results/task1/<ночь>_<вариант>_beats.csv       метрики ударов
    results/task1/<ночь>_<вариант>_windows.csv     метрики окон
    results/task1/<ночь>_<вариант>_pat.csv         сводка PAT
    results/task1/variants_summary.csv             итог «вариант × метрика»
    results/task1/nights_summary.csv               итог «вариант × ночь»

Папка `results/` в git не попадает: это результаты прогона, а не код.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "results/task1"


def variant_slug(result: dict) -> str:
    """Короткое имя варианта для имени файла."""
    v = result["variant"]
    band = "-".join(str(x) for x in v["band_hz"])
    return f"{v['channel']}_{v['rate_hz']}_{v['interpolation']}_{v['fiducial']}_{band}"


def _frame_ns(frame: pd.DataFrame) -> pd.DataFrame:
    """Пишет моменты в наносекундах целыми, а не в научной записи."""
    out = frame.copy()
    for column in ("r_peak_ns", "ppg_peak_ns", "start_ns", "end_ns"):
        if column in out.columns:
            out[column] = out[column].astype("Int64")
    return out


def save_night(result: dict, *, directory: Path | None = None) -> dict[str, Path]:
    """Сохраняет все таблицы одной ночи и одного варианта."""
    directory = Path(directory) if directory else RESULTS
    directory.mkdir(parents=True, exist_ok=True)
    prefix = directory / f"{result['night']}_{variant_slug(result)}"

    paths: dict[str, Path] = {}

    pairs = _frame_ns(result["pairs"])
    pairs_path = prefix.with_name(prefix.name + "_pairs.csv")
    pairs.to_csv(pairs_path, index=False)
    paths["пары"] = pairs_path

    beats_rows = []
    for name in ("beat_metrics_all", "beat_metrics_masked"):
        row = {"group": name.replace("beat_metrics_", "")}
        row.update({k: v for k, v in result[name].items()})
        beats_rows.append(row)
    beats_path = prefix.with_name(prefix.name + "_beats.csv")
    pd.DataFrame(beats_rows).to_csv(beats_path, index=False)
    paths["метрики ударов"] = beats_path

    windows_path = prefix.with_name(prefix.name + "_windows.csv")
    _frame_ns(result["windows"]).to_csv(windows_path, index=False)
    paths["окна"] = windows_path

    pat_path = prefix.with_name(prefix.name + "_pat.csv")
    pd.DataFrame(
        [
            {
                "night": result["night"],
                **result["variant"],
                **result["pat"],
                "mask_share": result["mask_stats"]["candidate_share"],
            }
        ]
    ).to_csv(pat_path, index=False)
    paths["PAT"] = pat_path
    return paths


def night_row(result: dict) -> dict:
    """Одна строка таблицы «вариант × ночь»."""
    masked = result["beat_metrics_masked"]
    pat = result["pat"]
    summary = result["window_summary"]
    row = {
        "night": result["night"],
        **{f"variant_{k}": v for k, v in result["variant"].items()},
        "mask_share": result["mask_stats"]["candidate_share"],
        "ecg_beats": result["ecg_beats"],
        "ppg_beats": result["ppg_beats"],
        "pairs": masked["pairs"],
        "mae_ms": masked["mae_ms"],
        "bias_ms": masked["bias_ms"],
        "jitter_sigma_ms": masked.get("jitter_sigma_ms", np.nan),
        "p20_share": masked.get("p20_share", np.nan),
        "f1": masked.get("f1", np.nan),
        "missed_per_1000": masked["missed_per_1000"],
        "extra_per_1000": masked["extra_per_1000"],
        "pat_median_ms": pat["pat_median_ms"],
        "pat_iqr_ms": pat["pat_iqr_ms"],
        "ecg_reliable_share": result["ecg_reliable"]["share_reliable"],
        "windows": int(result["windows"]["in_mask"].sum()) if len(result["windows"]) else 0,
    }
    for metric in ("heart_rate_bpm", "rmssd_ms", "sdnn_ms", "hf_ms2"):
        if len(summary):
            hit = summary.loc[summary["metric"] == metric]
            row[f"windows_{metric}"] = float(hit["error_mean"].iloc[0]) if len(hit) else np.nan
        else:
            row[f"windows_{metric}"] = np.nan
    return row


def save_summaries(
    night_rows: list[dict],
    variants_table: pd.DataFrame,
    *,
    directory: Path | None = None,
) -> dict[str, Path]:
    """Сохраняет два итога: «вариант × ночь» и «вариант × метрика»."""
    directory = Path(directory) if directory else RESULTS
    directory.mkdir(parents=True, exist_ok=True)

    nights_path = directory / "nights_summary.csv"
    pd.DataFrame(night_rows).to_csv(nights_path, index=False)

    variants_path = directory / "variants_summary.csv"
    variants_table.to_csv(variants_path, index=False)
    return {"ночи": nights_path, "варианты": variants_path}
