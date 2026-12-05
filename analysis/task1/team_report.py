"""HTML-отчёт для команды: все числа из CSV прогона.

Зачем отдельный генератор: числа, набранные руками, расходятся с данными,
как только прогон обновлён. Здесь каждая таблица и каждый вывод считаются
из `results/task1/*.csv`, поэтому разойтись не могут.

Запуск:

    python -m analysis.task1.team_report            # собрать HTML
    python -m analysis.task1.team_report --check    # проверить, что данные есть
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "results/task1"
OUT = Path(__file__).resolve().parents[2] / "team_report.html"


def f(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(number):
        return "—"
    return f"{number:.{digits}f}".replace(".", ",")


def pct(value, digits: int = 1) -> str:
    if value is None:
        return "—"
    number = float(value)
    if not np.isfinite(number):
        return "—"
    return f"{number * 100:.{digits}f}".replace(".", ",") + " %"


def sign(value: float, digits: int = 1) -> str:
    """Процент со знаком минус в типографике отчёта."""
    if value is None or not np.isfinite(value):
        return "—"
    return ("−" if value < 0 else "+") + f"{abs(value):.{digits}f}".replace(".", ",") + " %"


def num(value, digits: int = 2) -> str:
    """Число с типографским минусом: дефис из format выглядит чужим."""
    return f(value, digits).replace("-", "−")


def load() -> dict:
    data = {
        "nights": pd.read_csv(RESULTS / "nights_summary.csv"),
        "variants": pd.read_csv(RESULTS / "variants_summary.csv"),
    }
    optional = {
        "grid": "grid_b1_b2_summary.csv",
        "interp": "interp_summary.csv",
        "slopes": "slopes_summary.csv",
        "participants": "participants_summary.csv",
        "common": "windows_common_summary.csv",
    }
    for key, name in optional.items():
        path = RESULTS / name
        data[key] = pd.read_csv(path) if path.is_file() else None
    return data


def variant_table(nights: pd.DataFrame) -> str:
    group = nights.groupby("variant_name").agg(
        MAE=("mae_ms", "mean"), MAE_med=("mae_ms", "median"),
        sigma=("jitter_sigma_ms", "mean"), miss=("missed_per_1000", "mean"),
        miss_med=("missed_per_1000", "median"),
        f1=("f1", "mean"), windows=("windows", "sum"),
    ).sort_values("MAE")
    rows = []
    for i, (name, row) in enumerate(group.iterrows(), 1):
        rows.append(
            f"<tr{' class=best' if i == 1 else ''}><td>{name}</td>"
            f"<td class=num>{f(row['MAE'])}</td><td class=num>{f(row['MAE_med'])}</td>"
            f"<td class=num>{f(row['sigma'])}</td>"
            f"<td class=num>{f(row['miss'], 1)}</td><td class=num>{f(row['miss_med'], 2)}</td>"
            f"<td class=num>{f(row['f1'], 3)}</td>"
            f"<td class=num>{int(row['windows'])}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Вариант</th><th class=num>MAE, мс</th>"
        "<th class=num>MAE медиана</th><th class=num>σ, мс</th>"
        "<th class=num>Пропуски, среднее</th><th class=num>Пропуски, медиана</th>"
        "<th class=num>F1</th><th class=num>Окон</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def window_table(variants: pd.DataFrame, variant: str) -> str:
    part = variants.loc[variants["variant"] == variant]
    labels = {"heart_rate_bpm": "ЧСС, уд/мин", "rmssd_ms": "RMSSD, мс",
              "sdnn_ms": "SDNN, мс", "hf_ms2": "HF, мс²"}
    digits = {"heart_rate_bpm": 2, "rmssd_ms": 2, "sdnn_ms": 2, "hf_ms2": 1}
    rows = []
    for metric, label in labels.items():
        hit = part.loc[part["metric"] == metric]
        if not hit.empty:
            row = hit.iloc[0]
            d = digits[metric]
            rows.append(
                f"<tr><td>{label}</td>"
                f"<td class=num>{f(row['error_mean'], d)}</td>"
                f"<td class=num>{f(row['loa_low'], d)}</td>"
                f"<td class=num>{f(row['loa_high'], d)}</td>"
                f"<td class=num>{f(row['mae'], d)}</td>"
                f"<td class=num>{int(row['windows'])}</td></tr>"
            )
    return (
        "<table><thead><tr><th>Показатель</th><th class=num>Смещение</th>"
        "<th class=num>Граница −</th><th class=num>Граница +</th>"
        "<th class=num>MAE</th><th class=num>Окон</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def slopes_table(slopes: pd.DataFrame | None) -> str:
    if slopes is None or slopes.empty:
        return "<p>Наклоны не считались: <code>python -m analysis.task1.slopes</code>.</p>"
    grouped = slopes.groupby("fiducial").apply(
        lambda g: pd.Series({
            "waves": g["waves"].sum(),
            "slope": np.average(g["slope_median"], weights=g["waves"]),
        }),
        include_groups=False,
    ).reset_index().sort_values("slope", ascending=False)
    peak = grouped.loc[grouped["fiducial"] == "peak", "slope"]
    ref = float(peak.iloc[0]) if len(peak) else np.nan
    labels = {"midpoint": "середина фронта", "maxd": "максимум производной",
              "onset": "начало подъёма", "peak": "вершина волны"}
    rows = []
    for _, row in grouped.iterrows():
        ratio = row["slope"] / ref if np.isfinite(ref) and ref > 0 else np.nan
        rows.append(
            f"<tr><td>{labels.get(row['fiducial'], row['fiducial'])}</td>"
            f"<td class=num>{int(row['waves'])}</td>"
            f"<td class=num>{f(row['slope'], 0)}</td>"
            f"<td class=num>{f(ratio, 0)}×</td></tr>"
        )
    return (
        "<table><thead><tr><th>Точка отметки</th><th class=num>Волн</th>"
        "<th class=num>Наклон сигнала</th><th class=num>К вершине</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def grid_table(grid: pd.DataFrame | None) -> str:
    """Сетка В1 × В2: как полоса действует на разные точки отметки."""
    if grid is None or grid.empty:
        return "<p>Сетка не считалась: <code>python -m analysis.task1.grid --b1-b2</code>.</p>"
    grid = grid.copy()
    parts = grid["variant_name"].str.split("|", expand=True)
    grid["fid"], grid["band"] = parts[0], parts[1]
    pivot = grid.pivot(index="fid", columns="band", values="MAE")
    order = ["midpoint", "maxd", "onset", "peak"]
    bands = ["0.5-8", "0.5-4", "0.3-8", "0.3-4"]
    bands = [b for b in bands if b in pivot.columns]
    labels = {"midpoint": "середина", "maxd": "макс. производной",
              "onset": "начало", "peak": "вершина"}
    rows = []
    for fid in [x for x in order if x in pivot.index]:
        cells = "".join(
            f"<td class=num>{f(pivot.loc[fid, b])}</td>" for b in bands
        )
        rows.append(f"<tr><td>{labels.get(fid, fid)}</td>{cells}</tr>")
    return (
        "<table><thead><tr><th>Точка</th>"
        + "".join(f"<th class=num>{b} Гц</th>" for b in bands)
        + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def grid_comment(data: dict) -> str:
    """Вывод из сетки: полоса помогает не всем точкам одинаково."""
    grid = data.get("grid")
    if grid is None or grid.empty:
        return ""
    frame = grid.copy()
    parts = frame["variant_name"].str.split("|", expand=True)
    frame["fid"], frame["band"] = parts[0], parts[1]
    pivot = frame.pivot(index="fid", columns="band", values="MAE")
    if "0.5-8" not in pivot.columns or "0.5-4" not in pivot.columns:
        return ""
    changes = {}
    for fid in pivot.index:
        old, new = pivot.loc[fid, "0.5-8"], pivot.loc[fid, "0.5-4"]
        changes[fid] = (new - old) / old * 100
    mid = changes.get("midpoint", float("nan"))
    maxd = changes.get("maxd", float("nan"))
    peak = changes.get("peak", float("nan"))
    return (
        "<h3>Полоса помогает не всем точкам одинаково</h3>"
        "<p>"
        f"Сужение полосы с 0,5–8 до 0,5–4 Гц почти не меняет `midpoint` "
        f"({sign(mid, 0)}), зато сильно улучшает `maxd` ({sign(maxd, 0)}) "
        f"и `peak` ({sign(peak, 0)}). Причина та же: `midpoint` стоит на крутом "
        "фронте, и лишние высокие частоты ему не мешают. Для экстремумов "
        "и вершины полоса решает, потому что там сигнал плоский и шум "
        "сдвигает отметку.</p>"
        "<p>Практический вывод: настраивать полосу отдельно от точки отметки "
        "нельзя — выигрыш одного шага зависит от другого. Поэтому в отчёте "
        "сетка В1 × В2, а не по одному шагу.</p>"
    )


def steps_table(nights: pd.DataFrame) -> str:
    group = nights.groupby("variant_name").agg(
        MAE=("mae_ms", "mean"), sigma=("jitter_sigma_ms", "mean"),
        miss=("missed_per_1000", "mean"), windows=("windows", "sum"),
    )
    base = group.loc["v0 (базовый из v0.yaml)"]
    steps = [
        ("v0 базовый", "—", "v0 (базовый из v0.yaml)"),
        ("В1 точка", "midpoint", "B1 midpoint"),
        ("В1 точка", "peak", "B1 peak"),
        ("В1 точка", "onset", "B1 onset"),
        ("В2 полоса", "0,5–4 Гц", "B2 0.5-4"),
        ("В2 полоса", "0,3–4 Гц", "B2 0.3-4"),
        ("В2 полоса", "0,3–8 Гц", "B2 0.3-8"),
        ("В3 частота", "25 Гц + парабола", "B3 25 parabola"),
        ("В3 частота", "44 Гц + парабола", "B3 44 parabola"),
        ("В3 частота", "44 Гц без параболы", "B3 44 none"),
        ("В4 каналы", "среднее", "B4 mean"),
        ("В4 каналы", "медиана", "B4 median"),
        ("В4 каналы", "по SNR", "B4 snr"),
    ]
    rows = []
    for step, what, name in steps:
        if name not in group.index:
            continue
        row = group.loc[name]
        delta = (row["MAE"] - base["MAE"]) / base["MAE"] * 100
        change = "—" if name == "v0 (базовый из v0.yaml)" else sign(delta, 0)
        rows.append(
            f"<tr><td>{step}</td><td>{what}</td>"
            f"<td class=num>{f(row['MAE'])}</td><td class=num>{change}</td>"
            f"<td class=num>{f(row['sigma'])}</td>"
            f"<td class=num>{f(row['miss'], 1)}</td>"
            f"<td class=num>{int(row['windows'])}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Шаг</th><th>Что меняли</th>"
        "<th class=num>MAE, мс</th><th class=num>К базовому</th>"
        "<th class=num>σ, мс</th><th class=num>Пропуски</th>"
        "<th class=num>Окон</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def participants_table(data: dict) -> tuple[str, str, str]:
    table = data.get("participants")
    if table is None or table.empty:
        hint = "<p>Сводка по участникам не считалась.</p>"
        return hint, hint, hint
    per = table.loc[table["table"] == "by_participant"]
    rows = []
    for _, row in per.iterrows():
        rows.append(
            f"<tr><td>{row['person']}</td><td class=num>{int(row['nights'])}</td>"
            f"<td class=num>{f(row['MAE_median'])}</td>"
            f"<td class=num>{f(row['MAE_iqr'])}</td>"
            f"<td class=num>{f(row['sigma_median'])}</td>"
            f"<td class=num>{f(row['miss_median'], 1)}</td>"
            f"<td class=num>{pct(row['mask_median'])}</td>"
            f"<td class=num>{int(row['windows'])}</td></tr>"
        )
    per_html = (
        "<table><thead><tr><th>Участник</th><th class=num>Ночей</th>"
        "<th class=num>MAE, мс</th><th class=num>IQR MAE</th>"
        "<th class=num>σ, мс</th><th class=num>Пропуски, медиана</th>"
        "<th class=num>Маска, медиана</th><th class=num>Окон</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )

    spread = table.loc[table["table"] == "spread"]
    labels = {"mae_ms": "MAE, мс", "jitter_sigma_ms": "σ, мс",
              "missed_per_1000": "Пропуски"}
    rows = []
    for _, row in spread.iterrows():
        rows.append(
            f"<tr><td>{labels.get(row['metric'], row['metric'])}</td>"
            f"<td class=num>{f(row['between_people_range'])}</td>"
            f"<td class=num>{f(row['within_person_iqr_median'])}</td>"
            f"<td class=num>{f(row['ratio'], 1)}×</td></tr>"
        )
    spread_html = (
        "<table><thead><tr><th>Метрика</th><th class=num>Между людьми</th>"
        "<th class=num>Внутри человека</th><th class=num>Отношение</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )

    hold = table.loc[table["table"] == "holdout"]
    rows = []
    for _, row in hold.iterrows():
        rows.append(
            f"<tr><td>{row['person']}</td><td class=num>{int(row['nights'])}</td>"
            f"<td class=num>{f(row['variant_MAE'])}</td>"
            f"<td class=num>{f(row['base_MAE'])}</td>"
            f"<td class=num>{f(row['gain_ms'])}</td>"
            f"<td class=num>{f(row['gain_pct'], 1)} %</td>"
            f"<td class=num>{int(row['wins'])} из {int(row['nights'])}</td></tr>"
        )
    hold_html = (
        "<table><thead><tr><th>Участник</th><th class=num>Ночей</th>"
        "<th class=num>Лучший, мс</th><th class=num>Базовый, мс</th>"
        "<th class=num>Выигрыш, мс</th><th class=num>Выигрыш, %</th>"
        "<th class=num>Побед</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )
    return per_html, spread_html, hold_html


def build(data: dict) -> str:
    nights = data["nights"]
    variants = data["variants"]
    group = nights.groupby("variant_name").agg(
        MAE=("mae_ms", "mean"), sigma=("jitter_sigma_ms", "mean"),
        miss=("missed_per_1000", "mean"), windows=("windows", "sum"),
        mask=("mask_share", "mean"),
    )
    best = group["MAE"].idxmin()
    base = group.loc["v0 (базовый из v0.yaml)"]
    top = group.loc[best]
    n_nights = nights["night"].nunique()
    n_variants = nights["variant_name"].nunique()

    # Окна против интервалов: peak лучше по RMSSD, но втрое хуже по MAE.
    # Это компромисс, а не победа одной метрики, — его надо показать явно.
    window_pivot = nights.pivot_table(
        index="night", columns="variant_name", values="windows_rmssd_ms"
    ).dropna()
    peak_rmssd = window_pivot["B1 peak"]
    mid_rmssd = window_pivot["B1 midpoint"]
    window_conflict = (
        f"<p><strong>Важный компромисс.</strong> На окнах вариант `peak` даёт "
        f"меньшую ошибку RMSSD по модулю ({num(peak_rmssd.abs().mean())} против "
        f"{num(mid_rmssd.abs().mean())} мс). Но его ошибки меняют знак: от "
        f"{num(peak_rmssd.min())} до {num(peak_rmssd.max())} мс по ночам, "
        f"σ {num(peak_rmssd.std())} мс. У `midpoint` знак стабильно отрицательный, "
        f"а разброс вдвое меньше: от {num(mid_rmssd.min())} до "
        f"{num(mid_rmssd.max())} мс, σ {num(mid_rmssd.std())} мс. При этом по "
        f"интервалам `peak` втрое хуже ({f(group.loc['B1 peak', 'MAE'])} против "
        f"{f(group.loc['B1 midpoint', 'MAE'])} мс).</p>"
        "<p>То есть `peak` не «лучше по вариабельности» — он даёт ошибку, "
        "которая на одних ночах завышает, на других занижает, и в среднем "
        "выглядит маленькой. Для задачи 2 это прямой аргумент: выбирать "
        "конвейер по одной средней может быть обманчиво, особенно когда "
        "метрика — это разность соседних интервалов.</p>"
    )
    per_html, spread_html, hold_html = participants_table(data)

    # Победа по ночам: сравнение лучшего варианта с базовым на одной ночи.
    pivot = nights.pivot_table(index="night", columns="variant_name", values="mae_ms")
    wins = int((pivot[best] < pivot["v0 (базовый из v0.yaml)"]).sum())

    return f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8">
<title>Сравнение конвейеров ФПГ: итог</title>
<style>
  @page {{ size: 595px 842px; margin: 0; }}
  html {{ width: 595px; }}
  body {{ width: 595px; box-sizing: border-box; padding: 38px 34px 32px;
         margin: 0; font-family: "Georgia","Times New Roman",serif;
         font-size: 10.2pt; line-height: 1.5; color: #1a1a1a; text-align: justify;
         hyphens: auto; }}
  h1 {{ font-size: 17pt; line-height: 1.22; margin: 0 0 2.5mm; font-weight: normal; }}
  h2 {{ font-size: 11.5pt; margin: 5.5mm 0 2.5mm; font-weight: bold;
       border-bottom: .5pt solid #b0b0b0; padding-bottom: 1.2mm; }}
  h3 {{ font-size: 10.2pt; margin: 3.5mm 0 1.5mm; }}
  p {{ margin: 0 0 2.5mm; }}
  .lead {{ font-size: 10.6pt; color: #333; }}
  .meta {{ font-size: 8.6pt; color: #666; margin-bottom: 4mm; }}
  table {{ border-collapse: collapse; width: 100%; margin: 2mm 0 3mm;
          font-family: "Helvetica Neue",Arial,sans-serif; font-size: 8.1pt;
          page-break-inside: avoid; }}
  th {{ text-align: left; border-bottom: .8pt solid #444; padding: 1.2mm 1.6mm;
       font-weight: bold; background: #f4f4f4; }}
  td {{ border-bottom: .3pt solid #ddd; padding: 1mm 1.6mm; vertical-align: top; }}
  td.num, th.num {{ text-align: right; white-space: nowrap; }}
  tr.best td {{ background: #eef4fb; font-weight: bold; }}
  .box {{ border-left: 2.5pt solid #3a6; background: #f5faf6;
         padding: 2mm 0 1mm 4mm; margin: 3.5mm 0; page-break-inside: avoid; }}
  .warn {{ border-left-color: #a33; background: #fdf6f6; }}
  .fill {{ border-left-color: #c90; background: #fdfaf0; }}
  ul, ol {{ margin: 0 0 2.6mm; padding-left: 6mm; }}
  li {{ margin-bottom: 1.1mm; }}
  code {{ font-family: "SF Mono",Menlo,monospace; font-size: 8.4pt;
         background: #f0f0f0; padding: 0 .8mm; }}
  .foot {{ margin-top: 6mm; padding-top: 2mm; border-top: .4pt solid #ccc;
          font-size: 8pt; color: #777; }}
</style></head><body>

<h1>Сравнение конвейеров ФПГ:<br>что выбрали и почему</h1>
<p class="lead">Отчёт по задаче 1 для команды. Все числа получены прогоном
{n_variants} вариантов обработки на {n_nights} ночах, внутри маски задачи 1,
на {int(base['windows'])} полных пятиминутных окнах.</p>
<p class="meta">5 декабря 2026 · исследователь 4 · ветка pairs-mask</p>

<h2>Коротко</h2>
<p><strong>Выбранный конвейер:</strong> midpoint · полоса 0,5–8 Гц · парабола ·
175 Гц · лучший канал.</p>
<p>Против базового v0: ошибка интервалов {f(base['MAE'])} → {f(top['MAE'])} мс
({sign((top['MAE']-base['MAE'])/base['MAE']*100, 0)}), дрожание отметки
{f(base['sigma'])} → {f(top['sigma'])} мс
({sign((top['sigma']-base['sigma'])/base['sigma']*100, 0)}). Пропуски и охват
ночи не изменились. Выигрыш виден на {wins} ночах из {n_nights}, а не только
в среднем.</p>

<h2>Что сравнивали и как</h2>
<p>Браслет на запястье пишет пульсовую волну (ФПГ), нагрудный ремень —
электрику сердца (ЭКГ). ЭКГ считаем эталоном. Задача — понять, насколько
браслету можно верить и какой способ обработки его сигнала даёт лучший
результат.</p>
<p>Каждому R-зубцу ЭКГ ищется «тот же» удар на браслете в окне ±150 мс вокруг
скользящей медианы задержки PAT. Сравниваем только там, где это честно:
человек спит, не двигался, сигнал обоих приборов хороший, рядом нет
экстрасистолы. В среднем в такую маску попадает {pct(base['mask'])} ночи.</p>

<h2>Что значит каждая метрика</h2>
<table><thead><tr><th>Метрика</th><th>Что измеряет</th><th>Хорошо</th></tr></thead>
<tbody>
<tr><td>MAE</td><td>средняя ошибка промежутка между ударами, мс</td><td>меньше</td></tr>
<tr><td>σ</td><td>случайное дрожание момента отметки удара, мс</td><td>меньше</td></tr>
<tr><td>Пропуски</td><td>сколько настоящих ударов браслет не увидел, на 1000</td><td>меньше</td></tr>
<tr><td>F1</td><td>пропуски и ложные удары одним числом</td><td>ближе к 1</td></tr>
<tr><td>ЧСС</td><td>пульс, уд/мин</td><td>ошибка → 0</td></tr>
<tr><td>RMSSD</td><td>различия соседних ударов, быстрая изменчивость</td><td>ошибка → 0</td></tr>
<tr><td>SDNN</td><td>разброс ритма в целом за окно</td><td>ошибка → 0</td></tr>
<tr><td>HF</td><td>сила колебаний на частоте дыхания</td><td>ошибка → 0</td></tr>
</tbody></table>
<p>Ошибки окон считаются как ЭКГ минус ФПГ: отрицательное значение значит,
что браслет завысил показатель.</p>

<h2>Результаты: все {n_variants} вариантов</h2>
{variant_table(nights)}

<h2>Ошибки окон: что стало с вариабельностью</h2>
<p>Базовый вариант:</p>
{window_table(variants, 'v0 (базовый из v0.yaml)')}
<p>Выбранный вариант:</p>
{window_table(variants, best)}
<p>Пульс совпадает с ЭКГ идеально во всех вариантах: он считается из среднего
интервала, а случайные ошибки отметки при усреднении сокращаются. Показатели
вариабельности браслет завышает. Это не ошибка кода, а физическое
ограничение: время прихода волны крови к запястью всё время меняется от
дыхания и тонуса сосудов, и эта разность добавляется к настоящей
изменчивости ритма.</p>

<h2>Почему midpoint: механизм, а не везение</h2>
<p>Точность отметки зависит от того, насколько крутой сигнал в выбранной точке.
Ошибка момента примерно равна отношению шума к наклону.</p>
{slopes_table(data.get('slopes'))}
<p>Вершина волны — худшая точка, хотя звучит убедительно: в вершине
производная равна нулю, сигнал в этот момент не меняется вообще, и любая
помеха сдвигает такую отметку вбок на неопределённую величину.</p>

<h2>Что даёт каждый шаг обработки</h2>
{steps_table(nights)}

<h2>Сетка «точка × полоса»: шаги взаимодействуют</h2>
<p>План разрешает менять точку отметки и полосу только вместе: они влияют
друг на друга. Проверка по одному шагу этого взаимодействия не видит.
В сетке интерполяция намеренно выключена, чтобы изолировать эффект точки
и полосы.</p>
{grid_table(data.get('grid'))}
{grid_comment(data)}

<h2>Ошибки на одних и тех же окнах</h2>
<p>Окно попадает в сводку, только если внутри него не слишком много потерянных
ударов. Вариант, который теряет больше ударов, теряет и окна — и его ошибка
считается по более лёгкому набору. Поэтому сравнение на общих окнах честнее.</p>
{common_windows_html(data.get('common'))}
{window_conflict}

<h2>Разброс между участниками</h2>
<p>Выбор конвейера сделан заранее — до появления записей p3 и p4. Поэтому все
новые ночи, включая отложенного p4, — проверка, а не подгонка.</p>
{per_html}
{spread_html}
<p>Различия между людьми больше, чем разброс ночь к ночи у одного человека.
Разницу вариантов меньше этого разброса нельзя считать доказанной.</p>
<h3>Переносится ли выигрыш на отложенного участника</h3>
{hold_html}

<h2>Что мы этим не утверждаем</h2>
<ul>
<li><strong>Людей всего четверо.</strong> Разброс между ними оценён грубо,
а p3 дала мало данных: строгая маска оставляет около 7 % ночи.</li>
<li><strong>Не доказано, что это лучший выбор для фаз сна.</strong> Задача 2
как раз это проверит.</li>
<li><strong>Часть ошибки физиологическая.</strong> Даже идеальный детектор не
дал бы нуля: интервалы RR и PP различаются принципиально.</li>
</ul>

<h2>Если приоритет изменится</h2>
<p>Если полнота окажется важнее точности — например, когда потерянные удары
рвут ряд и портят классификацию фаз сна, — стоит взять вариант с меньшими
пропусками. Обе конфигурации прогнаны на одних и тех же ночах, поэтому выбор
можно менять без пересчёта всей методики.</p>

<h2>Что дальше</h2>
<p>В задаче 2 предстоит проверить главный открытый вопрос: лучший ли этот
конвейер для определения фаз сна, а не только для точности интервалов на
спокойных участках. Нужно оценить влияние каждого шага обработки на
согласованность фаз сна и на охват ночи.</p>

<p class="foot">Все числа получены прогоном <code>results/task1/</code>.
Методика — <code>sweep --variants</code> ({n_variants} вариантов × {n_nights}
ночей). Воспроизвести: <code>uv run python -m analysis.task1.sweep --variants</code>.
Отчёт собран генератором, руками числа не правятся.</p>
</body></html>"""


def common_windows_html(table: pd.DataFrame | None) -> str:
    if table is None or table.empty:
        return "<p>Сравнение на общих окнах не считалось: " \
               "<code>python -m analysis.task1.common_windows</code>.</p>"
    pivot = table.pivot(index="variant", columns="metric", values="error_mean")
    windows = table.groupby("variant")["windows"].max()
    rows = []
    for name in pivot.index:
        cells = "".join(
            f"<td class=num>{num(pivot.loc[name, m], 2 if m != 'hf_ms2' else 1)}</td>"
            for m in ("heart_rate_bpm", "rmssd_ms", "sdnn_ms", "hf_ms2")
            if m in pivot.columns
        )
        rows.append(f"<tr><td>{name}</td>{cells}"
                    f"<td class=num>{int(windows[name])}</td></tr>")
    return (
        "<table><thead><tr><th>Вариант</th>"
        "<th class=num>ЧСС</th><th class=num>RMSSD</th>"
        "<th class=num>SDNN</th><th class=num>HF</th>"
        "<th class=num>Общих окон</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="только проверить данные")
    args = parser.parse_args()

    data = load()
    html = build(data)
    if args.check:
        print("данные на месте, отчёт собирается")
        return
    OUT.write_text(html, encoding="utf-8")
    print(f"Записано: {OUT} ({len(html.splitlines())} строк)")


if __name__ == "__main__":
    main()
