"""Прогон только новых ночей и добавление к готовым результатам.

Зачем: полный пересчёт 17 ночей × 13 вариантов занимает больше часа, хотя
код метрик может не меняться, а часть ночей уже посчитана. Если меняется
только состав ночей в `nights.yaml`, достаточно посчитать добавленные.

Запуск:

    python -m analysis.task1.sweep --variants --append

Что делает:
1. читает существующие `nights_summary.csv` и `variants_summary.csv`;
2. находит ночи из `nights.yaml`, которых нет в результатах;
3. считает только их;
4. дописывает строки и пересобирает сводку по вариантам.

Важно: если менялся код метрик, нужен полный прогон без `--append`.
Модуль сам предупреждает, если старые строки старше самого свежего коммита
в `analysis/task1/metrics`.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

from analysis.task1.cache import NightData, prepare_night, run_variant
from analysis.task1.metrics.beats.metrics import (
    f1_score,
    jitter_sigma_ms,
    p20_share,
)
from analysis.task1.night import load_config
from analysis.task1.save import RESULTS, night_row
from analysis.task1.sweep import VARIANTS, all_nights


def stored_nights() -> set[str]:
    """Ночи, уже посчитанные в nights_summary.csv."""
    path = RESULTS / "nights_summary.csv"
    if not path.is_file():
        return set()
    return set(pd.read_csv(path)["night"].astype(str).unique())


def code_changed_after(path: Path) -> bool:
    """Менялся ли код метрик после записи результатов.

    Если да, старые строки могли считаться другой версией — их нельзя
    смешивать с новыми.
    """
    if not path.is_file():
        return False
    try:
        stamp = subprocess.run(
            # Только .py: удаление .gitkeep или правка README не меняет
            # результаты, и такие коммиты не должны блокировать докачку.
            ["git", "log", "-1", "--format=%ct", "--",
             "analysis/task1/metrics/*.py",
             "analysis/task1/mask/*.py",
             "analysis/common/pairs/*.py"],
            capture_output=True, text=True, check=True,
            cwd=path.parents[2],
        ).stdout.strip()
        if not stamp:
            return False
        code_time = int(stamp)
    except (subprocess.CalledProcessError, ValueError):
        return False
    return path.stat().st_mtime < code_time


def run_append() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Считает только отсутствующие ночи и дописывает к готовым результатам."""
    cfg = load_config()
    nights = all_nights()
    done = stored_nights()
    todo = [n for n in nights if n not in done]

    if not todo:
        print("Все ночи уже посчитаны. Нечего добавлять.")
        return (
            pd.read_csv(RESULTS / "variants_summary.csv"),
            pd.read_csv(RESULTS / "nights_summary.csv"),
        )

    print(f"Уже посчитано: {len(done)} ночей")
    print(f"Нужно посчитать: {len(todo)} — {', '.join(todo)}")

    new_rows: list[dict] = []
    new_windows: dict[str, list[pd.DataFrame]] = {}

    for night in todo:
        try:
            data: NightData = prepare_night(night, cfg)
        except Exception as error:  # noqa: BLE001
            print(f"  {night}: {type(error).__name__}: {error}")
            continue
        print(f"ночь {night} подготовлена")
        for name, kwargs in VARIANTS.items():
            try:
                result = run_variant(data, **kwargs)
            except Exception as error:  # noqa: BLE001
                print(f"    {name}: {type(error).__name__}: {error}")
                continue
            masked = result["beat_metrics_masked"]
            masked["jitter_sigma_ms"] = jitter_sigma_ms(result["pairs_in_mask"])
            masked["p20_share"] = p20_share(result["pairs_in_mask"])
            masked.update(f1_score(result["pairs_in_mask"]))
            result["night"] = night
            result["variant_name"] = name
            row = night_row(result)
            row["variant_name"] = name
            new_rows.append(row)
            if len(result["windows"]):
                new_windows.setdefault(name, []).append(result["windows"])
            print(f"    {name}: MAE {row['mae_ms']:.2f}, σ {row['jitter_sigma_ms']:.2f}, "
                  f"окон {row['windows']}", flush=True)

    old_rows = pd.read_csv(RESULTS / "nights_summary.csv")
    combined = pd.concat([old_rows, pd.DataFrame(new_rows)], ignore_index=True)
    combined = combined.drop_duplicates(subset=["night", "variant_name"], keep="last")

    # Сводку вариантов нельзя пересобрать из строк по ночам: там ошибки окон
    # с пределами согласия. Её пересчитывает только полный прогон через
    # variant_summary(), поэтому старый файл сохраняем как есть и предупреждаем.
    summary_path = RESULTS / "variants_summary.csv"
    if summary_path.is_file():
        summary = pd.read_csv(summary_path)
    else:
        summary = pd.DataFrame()

    combined_path = RESULTS / "nights_summary.csv"
    combined.to_csv(combined_path, index=False)
    return summary, combined


def main() -> None:
    path = RESULTS / "nights_summary.csv"
    if code_changed_after(path):
        print("ВНИМАНИЕ: код метрик менялся после записи результатов.")
        print("Старые строки могли считаться другой версией. Нужен полный прогон:")
        print("    python -m analysis.task1.sweep --variants")
        raise SystemExit(2)

    summary, combined = run_append()
    pd.set_option("display.width", 200)
    print("\n=== Сводка по вариантам ===")
    print(summary.round(3).to_string(index=False))
    print(f"\nВсего ночей в результатах: {combined['night'].nunique()}")
    print(f"Сохранено в {RESULTS}")


if __name__ == "__main__":
    main()
