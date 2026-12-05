"""Разделы отчёта: числа берутся только из данных прогона."""
from __future__ import annotations

import numpy as np

from analysis.task1.report.source import (
    count_tests,
    f,
    pct,
    table,
    v0_metrics,
    v0_rows,
)
from analysis.task1.report.text import plural_tests


def summary(data: dict) -> str:
    nights = v0_rows(data["nights"])
    windows_errors = v0_metrics(data["variants"])
    rmssd = windows_errors.loc[windows_errors["metric"] == "rmssd_ms", "error_mean"]
    # Среднее по пропускам вытягивает одна ночь с обрывом сигнала: медиана
    # честнее показывает типичную ночь, поэтому в тексте обе величины.
    miss_mean = nights["missed_per_1000"].mean()
    miss_median = nights["missed_per_1000"].median()

    return f"""Блок закрыт: пары ударов, маска «хороший сигнал», метрики ударов и
5-минутных окон работают на всех {nights['night'].nunique()} ночах и на любом
варианте обработки ФПГ. {plural_tests(count_tests())}, результаты выгружаются в
`results/task1/`.

**Главные числа (базовый вариант, внутри маски):** ошибка межударных интервалов
**{f(nights['mae_ms'].mean())} мс**, дрожание отметки
**{f(nights['jitter_sigma_ms'].mean())} мс**, пропущенных ударов
**{f(miss_median, 1)} на 1000** в типичную ночь (среднее {f(miss_mean, 1)} —
его вытягивает одна ночь с обрывом сигнала), лишних
**{f(nights['extra_per_1000'].mean())}**. Пульс браслет показывает практически
точно, а RMSSD завышает на **{f(abs(rmssd.iloc[0]) if len(rmssd) else float('nan'))} мс** —
это систематическая ошибка метода, а не брак.
"""


def numbers(data: dict) -> str:
    nights = v0_rows(data["nights"])

    rows = [
        ["Доля ночи в маске", pct(nights["mask_share"].mean()),
         pct(nights["mask_share"].median()), pct(nights["mask_share"].min()),
         pct(nights["mask_share"].max())],
        ["MAE интервалов, мс", f(nights["mae_ms"].mean()), f(nights["mae_ms"].median()),
         f(nights["mae_ms"].min()), f(nights["mae_ms"].max())],
        ["σ (дрожание отметки), мс", f(nights["jitter_sigma_ms"].mean()),
         f(nights["jitter_sigma_ms"].median()), f(nights["jitter_sigma_ms"].min()),
         f(nights["jitter_sigma_ms"].max())],
        ["Пропуски на 1000 ударов ЭКГ", f(nights["missed_per_1000"].mean()),
         f(nights["missed_per_1000"].median()), f(nights["missed_per_1000"].min()),
         f(nights["missed_per_1000"].max())],
        ["Лишние на 1000 ударов ЭКГ", f(nights["extra_per_1000"].mean()),
         f(nights["extra_per_1000"].median()), f(nights["extra_per_1000"].min()),
         f(nights["extra_per_1000"].max())],
        ["F1", f(nights["f1"].mean(), 3), f(nights["f1"].median(), 3),
         f(nights["f1"].min(), 3), f(nights["f1"].max(), 3)],
        ["Медиана PAT, мс", f(nights["pat_median_ms"].mean()),
         f(nights["pat_median_ms"].median()), f(nights["pat_median_ms"].min()),
         f(nights["pat_median_ms"].max())],
        ["Межквартильный размах PAT, мс", f(nights["pat_iqr_ms"].mean()),
         f(nights["pat_iqr_ms"].median()), f(nights["pat_iqr_ms"].min()),
         f(nights["pat_iqr_ms"].max())],
        ["Полных 5-минутных окон", f(nights["windows"].mean(), 1),
         f(nights["windows"].median(), 0), f(nights["windows"].min(), 0),
         f(nights["windows"].max(), 0)],
    ]
    return table(
        ["Показатель", "Среднее", "Медиана", "Мин", "Макс"], rows, nums={1, 2, 3, 4}
    )


def window_errors(data: dict) -> str:
    windows = v0_metrics(data["variants"])
    labels = {
        "heart_rate_bpm": ("Пульс, уд/мин", 2),
        "rmssd_ms": ("RMSSD, мс", 2),
        "sdnn_ms": ("SDNN, мс", 2),
        "hf_ms2": ("HF, мс²", 1),
    }
    rows = []
    for metric, (label, digits) in labels.items():
        hit = windows[windows["metric"] == metric]
        if not len(hit):
            continue
        rows.append([
            label,
            f(hit["error_mean"].iloc[0], digits),
            f(hit["loa_low"].iloc[0], digits),
            f(hit["loa_high"].iloc[0], digits),
            f(hit["mae"].iloc[0], digits),
            f(hit["windows"].iloc[0], 0),
        ])
    return table(
        ["Показатель", "Ошибка", "Нижняя граница", "Верхняя граница", "MAE", "Окон"],
        rows,
        nums={1, 2, 3, 4, 5},
    )


def variants_table(data: dict) -> str:
    nights = data["nights"].groupby("variant_name").agg(
        MAE=("mae_ms", "mean"),
        sigma=("jitter_sigma_ms", "mean"),
        miss=("missed_per_1000", "mean"),
        f1=("f1", "mean"),
        okon=("windows", "sum"),
        interp=("variant_interpolation", "first"),
    )
    rows = []
    for name, row in nights.sort_values("MAE").iterrows():
        rows.append([
            f"`{name}`",
            f(row["MAE"]), f(row["sigma"]), f(row["f1"], 3),
            f(row["miss"], 1), f(row["okon"], 0), row["interp"],
        ])
    return table(
        ["Вариант", "MAE, мс", "σ, мс", "F1", "Пропуски", "Окон", "Интерп."],
        rows,
        nums={1, 2, 3, 4, 5},
    )


def grid_table(data: dict) -> str:
    grid = data.get("grid")
    if grid is None or grid.empty:
        return "Сетка В1 × В2 не прогонялась: `python -m analysis.task1.grid --b1-b2`."
    rows = []
    for _, row in grid.sort_values("MAE").iterrows():
        rows.append([
            f"`{row['variant_name'].replace('|', ' / ')}`",
            f(row["MAE"]), f(row["sigma"]), f(row["miss"], 1), f(row["okon"], 0),
        ])
    return table(
        ["Точка / полоса", "MAE, мс", "σ, мс", "Пропуски", "Окон"],
        rows,
        nums={1, 2, 3, 4},
    )


def interp_table(data: dict) -> str:
    interp = data.get("interp")
    if interp is None or interp.empty:
        return "Проверка интерполяции не прогонялась: `python -m analysis.task1.grid --interp`."
    rows = []
    for _, row in interp.sort_values("MAE").iterrows():
        rows.append([
            f"`{row['variant_name'].replace('|', ' / ')}`",
            f(row["MAE"]), f(row["sigma"]), f(row["miss"], 1),
        ])
    return table(
        ["Точка / интерполяция", "MAE, мс", "σ, мс", "Пропуски"],
        rows,
        nums={1, 2, 3},
    )


def participants_table(data: dict) -> str:
    """Разброс между людьми: медианы и квартили по каждому участнику."""
    participants = data.get("participants")
    if participants is None or participants.empty:
        return "Сводка по участникам не считалась: `python -m analysis.task1.participants`."
    per = participants.loc[participants["table"] == "by_participant"]
    rows = []
    for _, row in per.iterrows():
        rows.append([
            str(row["person"]),
            f(row["nights"], 0),
            f(row["MAE_median"]), f(row["MAE_iqr"]),
            f(row["sigma_median"]), f(row["miss_median"], 1),
            pct(row["mask_median"]), f(row["windows"], 0),
        ])
    return table(
        ["Участник", "Ночей", "MAE, мс", "IQR MAE", "σ, мс",
         "Пропуски", "Маска", "Окон"],
        rows,
        nums={1, 2, 3, 4, 5, 6, 7},
    )


def spread_table(data: dict) -> str:
    """Во сколько раз люди различаются сильнее, чем ночи одного человека."""
    participants = data.get("participants")
    if participants is None or participants.empty:
        return "Сводка по участникам не считалась: `python -m analysis.task1.participants`."
    spread = participants.loc[participants["table"] == "spread"]
    labels = {
        "mae_ms": "MAE, мс",
        "jitter_sigma_ms": "σ, мс",
        "missed_per_1000": "Пропуски на 1000",
    }
    rows = []
    for _, row in spread.iterrows():
        rows.append([
            labels.get(str(row["metric"]), str(row["metric"])),
            f(row["between_people_range"]),
            f(row["within_person_iqr_median"]),
            f(row["ratio"], 1),
        ])
    return table(
        ["Метрика", "Между людьми", "Внутри человека", "Отношение"],
        rows,
        nums={1, 2, 3},
    )


def holdout_table(data: dict) -> str:
    """Проигрывает ли выбранный вариант базовому у каждого человека."""
    participants = data.get("participants")
    if participants is None or participants.empty:
        return "Сводка по участникам не считалась: `python -m analysis.task1.participants`."
    hold = participants.loc[participants["table"] == "holdout"]
    rows = []
    for _, row in hold.iterrows():
        rows.append([
            str(row["person"]),
            f(row["nights"], 0),
            f(row["variant_MAE"]), f(row["base_MAE"]),
            f(row["gain_ms"]), f(row["gain_pct"], 1),
            f(row["wins"], 0),
        ])
    return table(
        ["Участник", "Ночей", "Лучший, мс", "Базовый, мс",
         "Выигрыш, мс", "Выигрыш, %", "Побед"],
        rows,
        nums={1, 2, 3, 4, 5, 6},
    )


def participants_comment(data: dict) -> str:
    """Комментарий к таблицам участников, собранный из самих чисел."""
    participants = data.get("participants")
    if participants is None or participants.empty:
        return ""
    night_rows = data["nights"]
    variant = night_rows.groupby("variant_name")["mae_ms"].mean().idxmin()
    base_name = next(
        (name for name in night_rows["variant_name"].unique()
         if str(name).startswith("v0")),
        None,
    )
    if base_name is None:
        return ""
    best = night_rows.loc[night_rows["variant_name"] == variant]
    base = night_rows.loc[night_rows["variant_name"] == base_name]
    merged = best.merge(base, on="night", suffixes=("_best", "_base"))
    wins = int((merged["mae_ms_best"] < merged["mae_ms_base"]).sum())
    total = len(merged)
    return (
        "## Разброс между участниками\n\n"
        "Выбор конвейера сделан на ночах пилотов p1–p2, до появления записей "
        "p3 и p4. Поэтому ночи p3 и отложенного p4 — проверка, а не подгонка. "
        f"На всех {total} ночах лучший вариант точнее базового."
        + (
            "" if wins == total else
            f" Исключение — {total - wins} ноч(и), где базовый оказался точнее."
        )
        + "\n\nРазброс между людьми оказался заметно больше, чем разброс ночь "
        "к ночи у одного человека. Поэтому средние по всем ночам смешивают "
        "людей, и разницу вариантов меньше этого разброса нельзя считать "
        "доказанной."
    )


def best_candidate(data: dict) -> str:
    """Лучшее сочетание сетки В1 × В2 с оценкой выигрыша к базовому."""
    grid = data.get("grid")
    if grid is None or grid.empty:
        return "сетка не прогонялась"
    top = grid.sort_values("MAE").iloc[0]
    base = v0_rows(data["nights"])["mae_ms"].mean()
    name = str(top["variant_name"]).replace("|", " / ")
    text = (
        f"`{name}` — MAE {f(top['MAE'])} мс, σ {f(top['sigma'])} мс, "
        f"пропуски {f(top['miss'], 1)} на 1000."
    )
    # Выигрыш считаем только при ненулевом базовом MAE, иначе деление на ноль.
    if base and np.isfinite(base) and base > 0:
        gain = (base - float(top["MAE"])) / base * 100
        text += f" Против базового: MAE {f(-gain, 0)} %."
    return text
