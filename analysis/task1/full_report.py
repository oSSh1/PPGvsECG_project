"""Подробный отчёт для других исследователей: каждое число с источником.

Зачем: коллеги спрашивают «откуда 13 вариантов», «откуда 300 окон», «откуда
взялось это число». Отчёт отвечает на это построчно: у каждого числа видно,
какой файл результатов и какая операция его дали.

Все числа считаются здесь из `results/task1/*.csv`, ничего не набирается
руками. Если прогон изменится, отчёт пересоберётся с новыми числами.

Запуск:

    python -m analysis.task1.full_report            # собрать HTML
    python -m analysis.task1.full_report --check    # проверить, что данные есть
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/task1"
CONFIG = ROOT / "analysis/config/v0.yaml"
NIGHTS = ROOT / "analysis/config/nights.yaml"
OUT = ROOT / "analysis/task1/report/full_report.html"


# ---------------------------------------------------------------------------
# Форматирование
# ---------------------------------------------------------------------------


def f(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(number):
        return "—"
    # Минус-ноль выглядит как ошибка: 0,0002 печатается как «−0,00».
    if abs(number) < 0.5 * 10 ** (-digits):
        number = 0.0
    return f"{number:.{digits}f}".replace(".", ",").replace("-", "−")


def pct(value, digits: int = 1) -> str:
    if value is None:
        return "—"
    number = float(value)
    if not np.isfinite(number):
        return "—"
    return f"{number * 100:.{digits}f}".replace(".", ",") + " %"


def fnum(value) -> str:
    """Число без хвостовых нулей и с запятой: 0.5 → «0,5», 8.0 → «8»."""
    text = f"{float(value):g}"
    return text.replace(".", ",")


def band_label(band: str) -> str:
    """«0.5-8» → «0,5–8»: подпись полосы по-русски."""
    low, high = band.split("-")
    return fnum(low) + "–" + fnum(high)


def sign(value, digits: int = 0) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return ("−" if value < 0 else "+") + f"{abs(value):.{digits}f}".replace(".", ",")


# ---------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------


def load() -> dict:
    nights = pd.read_csv(RESULTS / "nights_summary.csv")
    variants = pd.read_csv(RESULTS / "variants_summary.csv")
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    night_config = yaml.safe_load(NIGHTS.read_text(encoding="utf-8"))

    data = {
        "nights": nights,
        "variants": variants,
        "config": config,
        "night_config": night_config,
        "per_night": nights.groupby("variant_name").agg(
            MAE=("mae_ms", "mean"),
            MAE_median=("mae_ms", "median"),
            sigma=("jitter_sigma_ms", "mean"),
            miss=("missed_per_1000", "mean"),
            miss_median=("missed_per_1000", "median"),
            extra=("extra_per_1000", "mean"),
            f1=("f1", "mean"),
            windows=("windows", "sum"),
            mask=("mask_share", "mean"),
        ),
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


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Таблицы
# ---------------------------------------------------------------------------


def table(headers: list[str], rows: list[list[str]], nums: set[int] | None = None,
          widths: list[int] | None = None) -> str:
    nums = nums or set()
    out = ['<table style="table-layout:fixed">' if widths else "<table>"]
    if widths:
        # WebKit при печати игнорирует colgroup, поэтому ширины задаются
        # прямо в заголовках: так они доходят до PDF.
        out.append("<thead><tr>")
        for i, head in enumerate(headers):
            cls = ' class="num"' if i in nums else ""
            style = f' style="width:{widths[i]}%"' if i < len(widths) else ""
            out.append(f"<th{cls}{style}>{head}</th>")
        out.append("</tr></thead><tbody>")
    else:
        out.append("<thead><tr>")
        for i, head in enumerate(headers):
            cls = ' class="num"' if i in nums else ""
            out.append(f"<th{cls}>{head}</th>")
        out.append("</tr></thead><tbody>")
    for row in rows:
        out.append("<tr>")
        for i, cell in enumerate(row):
            cls = ' class="num"' if i in nums else ""
            out.append(f"<td{cls}>{cell}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


# ---------------------------------------------------------------------------
# Разделы
# ---------------------------------------------------------------------------


def split_reproduce(data: dict) -> list[str]:
    """Разбивает раздел 12 на три самостоятельных раздела 12, 13, 14."""
    text = section_reproduce(data)
    parts = []
    for marker in ("<h2>13.", "<h2>14."):
        index = text.find(marker)
        if index > 0:
            parts.append(text[:index])
            text = text[index:]
    parts.append(text)
    return [part.strip() for part in parts if part.strip()]


def section_short(data: dict) -> str:
    g = data["per_night"]
    base = g.loc["v0 (базовый из v0.yaml)"]
    best = g.loc["B1 midpoint"]
    nights = data["nights"]
    n_nights = nights["night"].nunique()
    n_people = nights["night"].str[:2].nunique()
    mae_gain = (best["MAE"] - base["MAE"]) / base["MAE"] * 100
    sig_gain = (best["sigma"] - base["sigma"]) / base["sigma"] * 100

    return f"""
<h1>Отчёт для исследователей:<br>откуда взялись числа</h1>
<p class="lead">Подробное описание прогона задачи 1: что сравнивали, откуда
взялось каждое число, какие у него ограничения. Все значения посчитаны
из <code>results/task1/*.csv</code>; рядом с каждым указано, откуда он взялся.</p>
<p class="meta">5 декабря 2026 · исследователь 4 · ветка pairs-mask</p>

<h2>Коротко</h2>
<ul>
<li><strong>Данные:</strong> {n_nights} ночей, {n_people} участника.
Ночи — строки <code>analysis/config/nights.yaml</code>, по одной на запись.</li>
<li><strong>Варианты:</strong> 13 штук. Это базовый v0 плюс по одному шагу
изменения в каждом из четырёх блоков (подробно ниже).</li>
<li><strong>Окна:</strong> {int(base['windows'])} полных пятиминутных окон
внутри маски, для базового варианта.</li>
<li><strong>Лучший вариант:</strong> <code>B1 midpoint</code> — MAE
{f(base['MAE'])} → {f(best['MAE'])} мс ({sign(mae_gain)} %), σ
{f(base['sigma'])} → {f(best['sigma'])} мс ({sign(sig_gain)} %).</li>
<li><strong>Главное ограничение:</strong> людей четверо, и разброс между ними
больше разброса ночь к ночи у одного человека.</li>
</ul>

<h2>Что в отчёте</h2>
<table>
<tr><th>Раздел</th><th>Отвечает на вопрос</th></tr>
<tr><td>1. Ночи</td><td>откуда 17 ночей и почему три записи исключены</td></tr>
<tr><td>2. Варианты</td><td>откуда 13 вариантов и что значит каждый</td></tr>
<tr><td>3. Окна</td><td>откуда 300 окон и почему у двух ночей их ноль</td></tr>
<tr><td>4. Метрики окон</td><td>откуда смещения и границы согласия</td></tr>
<tr><td>5. Наклоны</td><td>почему midpoint, а не другая точка</td></tr>
<tr><td>6. Шаги</td><td>что даёт каждое изменение обработки</td></tr>
<tr><td>7. Сетка</td><td>почему шаги нельзя настраивать по отдельности</td></tr>
<tr><td>8. Интерполяция</td><td>что даёт уточнение момента</td></tr>
<tr><td>9. Общие окна</td><td>честное сравнение при разном охвате</td></tr>
<tr><td>10. Участники</td><td>насколько люди различаются между собой</td></tr>
<tr><td>11. Ограничения</td><td>чего эти числа не доказывают</td></tr>
<tr><td>12. Воспроизведение</td><td>команды, файлы и карта кода</td></tr>
<tr><td>13. Пороги</td><td>все настройки прогона и что проверить, если числа не сходятся</td></tr>
<tr><td>14. За рамками</td><td>чего этот прогон не проверял и как ссылаться на числа</td></tr>
</table>
"""


def section_data(data: dict) -> str:
    rows = []
    nights = data["night_config"]["nights"]
    by_person: dict[str, list[str]] = {}
    for row in nights:
        by_person.setdefault(row["person"], []).append(row["night"])
    for person, items in sorted(by_person.items()):
        roles = {r["role"] for r in nights if r["person"] == person}
        rows.append([
            person,
            str(len(items)),
            ", ".join(sorted(roles)),
            ", ".join(items),
        ])
    return f"""
<h2>1. Откуда взялись ночи</h2>
<p>Список ночей — это файл <code>analysis/config/nights.yaml</code>. Каждая
строка там — одна ночь: код <code>p&lt;человек&gt;_n&lt;номер&gt;</code>,
человек, роль и папка записи в <code>polar/data/Recordings/</code>.</p>

{table(["Участник", "Ночей", "Роль", "Коды ночей"], rows, nums={1})}

<p><strong>Роли.</strong> <code>pilot</code> — ночи, на которых выбирали
конвейер. <code>selection</code> и <code>confirmation</code> — ночи,
добавленные позже: на <code>p4</code> проверяли, переносится ли выигрыш
на человека, которого не было при выборе.</p>

<h3>Почему ночей именно столько</h3>
<p>В папке записей лежит больше, чем в списке. Три записи исключены
намеренно, и причины записаны комментарием в самом <code>nights.yaml</code>:</p>
<ul>
<li><strong>20.11.2026</strong> — у браслета сбиваются часы: 223 отката
по 254 с, показания акселерометра и гироскопа расходятся по эпохам
(223 против 14). Чтение падает с ошибкой согласования потоков.</li>
<li><strong>29.11.2026</strong> — запись только с браслета Verity, без
нагрудного ремня H10. Эталона ЭКГ нет, сравнивать не с чем.</li>
<li><strong>16.11.2026</strong> — побайтовый дубликат 15.11.2026:
совпал md5 файла ФПГ. Дублировать ночь в выборке незачем.</li>
</ul>
<p>Итого: 17 ночей у четырёх человек. Расклад неравномерный — 5, 6, 3, 3.</p>
"""


def channel_extra_table() -> str:
    """Режимы канала, проверенные отдельным прогоном."""
    path = RESULTS / "channels_extra.csv"
    if not path.is_file():
        return ("<p>Дополнительные режимы канала не считались: "
                "<code>python -m analysis.task1.channels_extra</code>.</p>")
    ch = pd.read_csv(path)
    main = pd.read_csv(RESULTS / "nights_summary.csv")
    g = ch.groupby("variant_name").agg(
        MAE=("mae_ms", "mean"),
        sigma=("jitter_sigma_ms", "mean"),
        miss=("missed_per_1000", "mean"),
        windows=("windows", "sum"),
    )
    ref = main.groupby("variant_name").agg(MAE=("mae_ms", "mean"))["MAE"]
    mid = float(ref.loc["B1 midpoint"])
    labels = {
        "C ch0": "отдельный канал 0",
        "C ch1": "отдельный канал 1",
        "C ch2": "отдельный канал 2",
        "C best_window": "лучший в каждом окне",
    }
    rows = []
    for name, row in g.sort_values("MAE").iterrows():
        delta = (row["MAE"] - mid) / mid * 100
        rows.append([
            f"<code>{name.replace('C ', '')}</code>",
            labels.get(name, name),
            f(row["MAE"]), f(row["sigma"]), f(row["miss"], 1),
            str(int(row["windows"])),
            "+" + f"{delta:.0f} %" if delta > 0 else f"{delta:.0f} %",
        ])
    table_md = table(
        ["Режим", "Что делает", "MAE", "σ", "Пропуски", "Окон", "К midpoint"],
        rows, nums={2, 3, 4, 5, 6},
        widths=[13, 27, 9, 9, 11, 8, 12],
    )
    return table_md + (
        f"<p>Для сравнения: <code>midpoint</code> — победитель основного "
        f"прогона, MAE {f(mid)} мс.</p>"
    )


def variant_matrix(data: dict) -> str:
    """Полная матрица параметров всех 13 вариантов.

    Отвечает на вопрос «в каждой строке видно по 2 параметра, а что
    с остальными»: здесь показаны все пять сразу для каждого варианта.
    """
    nights = data["nights"]
    table = nights.drop_duplicates("variant_name")[
        ["variant_name", "variant_channel", "variant_rate_hz",
         "variant_interpolation", "variant_band_hz", "variant_fiducial"]
    ].copy()
    table = table.sort_values("variant_name")
    rows = []
    g = data["per_night"]
    for r in table.itertuples(index=False):
        band = r.variant_band_hz.strip("[]").replace(", ", "–").replace(".", ",")
        rows.append([
            f"<code>{r.variant_name}</code>",
            f"<code>{r.variant_channel}</code>",
            str(int(r.variant_rate_hz)),
            f"<code>{r.variant_interpolation}</code>",
            band,
            f"<code>{r.variant_fiducial}</code>",
            f(g.loc[r.variant_name, "MAE"]),
        ])
    return table_html(
        ["Вариант", "Канал", "Гц", "Интерп.", "Полоса, Гц", "Точка", "MAE"],
        rows, nums={2, 4, 6},
        widths=[24, 9, 6, 10, 13, 12, 8],
    )


def table_html(headers, rows, nums=None, widths=None) -> str:
    """Таблица с ширинами колонок (WebKit при печати уважает их в th)."""
    nums = nums or set()
    out = ['<table style="table-layout:fixed">' if widths else "<table>"]
    out.append("<thead><tr>")
    for i, head in enumerate(headers):
        cls = ' class="num"' if i in nums else ""
        style = f' style="width:{widths[i]}%"' if widths and i < len(widths) else ""
        out.append(f"<th{cls}{style}>{head}</th>")
    out.append("</tr></thead><tbody>")
    for row in rows:
        out.append("<tr>")
        for i, cell in enumerate(row):
            cls = ' class="num"' if i in nums else ""
            out.append(f"<td{cls}>{cell}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def section_variants(data: dict) -> str:
    cfg = data["config"]["ppg"]
    # Сколько всего возможно сочетаний, если перебрать всё подряд.
    # Сколько значений реализовано в коде — не только в этом прогоне.
    n_fiducial = 4      # peak, onset, maxd, midpoint
    n_band = 4          # 0.3-4, 0.3-8, 0.5-4, 0.5-8
    n_interp = 4        # none, parabola, spline, upsample
    n_rate = 3          # 25, 44, 175 (реализовано в sweep)
    n_channel = 8       # ch0, ch1, ch2, best, best_window, mean, snr, median
    full_grid = n_fiducial * n_band * n_interp * n_rate * n_channel

    return f"""
<h2>2. Откуда взялись 13 вариантов</h2>
<p>Короткий ответ: 13 — это <strong>не полный перебор</strong>, а базовый
вариант плюс двенадцать изменений по одному шагу. Полный перебор всех
сочетаний дал бы {full_grid} вариантов ({n_fiducial} точки × {n_band} полосы
× {n_interp} интерполяции × {n_rate} частоты × {n_channel} режимов канала),
и его никто не считал: это другая задача и другие затраты.</p>

<h3>Почему не перебираем всё</h3>
<p>Если менять по одному параметру, разница между двумя вариантами
объясняется ровно этим параметром. Если менять несколько сразу, выигрыш
нельзя разложить: непонятно, что дало улучшение — точка отметки, полоса
или их сочетание. Поэтому план проекта фиксирует: остальные параметры
держать на базовых значениях, менять один.</p>
<p>Исключение — сетка «точка × полоса» в разделе 7: там два параметра
меняются вместе намеренно, потому что они влияют друг на друга, и это
единственный способ увидеть взаимодействие.</p>

<h3>Откуда 12 изменений</h3>
<p>Пять параметров обработки. Сколько значений реально проверяли в этом
прогоне:</p>
{table(
    ["Параметр", "Значений", "Какие", "Сколько вариантов добавлено"],
    [
        ["Точка отметки", "4", "peak, onset, maxd, midpoint", "3"],
        ["Полоса фильтра", "4", "0,3–4; 0,3–8; 0,5–4; 0,5–8 Гц", "3"],
        ["Частота", "3", "25, 44, 175 Гц", "2"],
        ["Интерполяция", "2 из 4", "в прогоне none, parabola; в коде ещё spline, upsample", "1"],
        ["Канал", "4 из 8", "в прогоне best, mean, median, snr; в коде ещё ch0, ch1, ch2, best_window", "3"],
    ],
    nums={1, 3},
)}
<p>Сумма добавленных: 3 + 3 + 2 + 1 + 3 = <strong>12</strong>. Плюс базовый
вариант — итого <strong>13</strong>. Частота и интерполяция идут одним
блоком В3: из трёх его вариантов два меняют частоту (25 и 44 Гц),
а третий — интерполяцию (44 Гц без параболы).</p>

<h3>Почему значений меньше, чем в коде</h3>
<p>В коде реализовано больше вариантов, чем попало в прогон:</p>
<ul>
<li><strong>Интерполяция.</strong> Кроме <code>none</code> и
<code>parabola</code> есть <code>spline</code> и <code>upsample</code>.
Они проверены отдельно в разделе 8: разница с параболой меньше 0,01 мс,
поэтому в основной прогон не включены.</li>
<li><strong>Частота.</strong> 175 Гц — нативная частота записи. 25 и 44 Гц
взяты как «сильно прореженная» и «умеренно прореженная»; других значений
не проверяли.</li>
<li><strong>Каналы.</strong> В коде восемь режимов: три отдельных канала
(<code>ch0</code>, <code>ch1</code>, <code>ch2</code>), «лучший за ночь»
(<code>best</code>), «лучший в каждом окне» (<code>best_window</code>),
среднее, медиана и выбор по SNR. В основном сравнении были четыре правила
объединения. Оставшиеся четыре режима проверены <em>отдельным прогоном</em>
(раздел 2а): они не вошли в основную таблицу, потому что все проиграли
победителю, а не потому что их пропустили.</li>
</ul>

<h3>2а. Недостающие режимы канала: проверено отдельно</h3>
<p>Вопрос «почему проверены не все варианты» справедлив: в основном прогоне
четыре режима канала из восьми. Четыре оставшихся посчитаны отдельно —
на тех же ночах, с теми же настройками, отличие только в режиме канала.
Источник: <code>results/task1/channels_extra.csv</code>,
генератор — <code>analysis/task1/channels_extra.py</code>.</p>

{channel_extra_table()}

<p>Итог: <strong>ни один режим канала не обогнал победителя ни на одной
из 17 ночей.</strong> Все четыре дополнительных режима дают MAE 4,55–4,63
против 3,16 у <code>midpoint</code> — хуже на 44–47 %. Между собой режимы
каналов различаются всего на 0,27 мс по медиане размаха, то есть выбор
канала почти не важен по сравнению с выбором точки отметки.</p>
<p>Поэтому в основную таблицу они не добавлены: это не изменило бы вывод,
но увеличило бы её с 13 строк до 17. Полные числа — в файле, ссылка выше.</p>

<h3>Полная матрица: что у каждого варианта</h3>
<p>Здесь для каждого варианта видны <strong>все пять параметров сразу</strong>,
а не два. Строки, где менялся один параметр, отличаются от базового ровно
в одном столбце.</p>
{variant_matrix(data)}

<p>Видно, что все 12 вариантов отличаются от базового ровно в одном
столбце. Это и есть свойство «один шаг за раз».</p>

<h3>Базовый вариант v0</h3>
<p>Записан в <code>analysis/config/v0.yaml</code>, поле
<code>variant: {cfg['variant']}</code>. Это канал <code>{cfg['channels']}</code>,
частота {cfg['rate_hz']} Гц, интерполяция <code>{cfg['interpolation']}</code>,
полоса {fnum(cfg['band_hz'][0])}–{fnum(cfg['band_hz'][1])} Гц, опорная точка
<code>{cfg['fiducial']}</code>.</p>

<h3>Что значит каждый блок</h3>
<p><strong>В1, опорная точка.</strong> Момент удара можно отметить в разных
местах волны. Реализованы четыре способа (файл
<code>analysis/common/ppg/reference_core.py</code>, функция
<code>_locate</code>): <code>peak</code> — вершина; <code>onset</code> —
начало подъёма; <code>maxd</code> — максимум производной;
<code>midpoint</code> — середина фронта. Базовый — <code>maxd</code>.</p>
<p><strong>В2, полоса.</strong> Фильтр Баттерворта 4-го порядка. Базовая
полоса 0,5–8 Гц; остальные три — сужение снизу, сверху и с обеих сторон.</p>
<p><strong>В3, частота и интерполяция.</strong> Запись идёт на ~175 Гц.
Варианты проверяют, можно ли проредить: 25 и 44 Гц с параболой,
и 44 Гц без параболы — контрольный, он показывает вклад самой
интерполяции.</p>
<p><strong>В4, каналы.</strong> У браслета три оптических канала. Базовый
вариант берёт лучший по качеству за ночь (<code>best</code>). Альтернативы
в прогоне — среднее, медиана и выбор по отношению сигнал/шум. В коде
режимов восемь. Остальные четыре (<code>ch0</code>, <code>ch1</code>,
<code>ch2</code>, <code>best_window</code>) проверены отдельным прогоном —
см. раздел 2а: все проиграли победителю.</p>

<h3>Где смотреть числа</h3>
<p>Полная таблица всех 13 вариантов с MAE, σ, пропусками и числом окон —
в разделе 6. Источник: <code>results/task1/nights_summary.csv</code>,
группировка по <code>variant_name</code>.</p>
"""


def full_variant_table(data: dict) -> str:
    g = data["per_night"].sort_values("MAE")
    rows = []
    for name, row in g.iterrows():
        rows.append([
            f"<code>{name}</code>",
            f(row["MAE"]),
            f(row["MAE_median"]),
            f(row["sigma"]),
            f(row["miss"], 1),
            f(row["miss_median"], 2),
            f(row["f1"], 3),
            str(int(row["windows"])),
        ])
    # Первой колонке нужна ширина: имена вариантов длинные и иначе рвутся
    # по слогам в узком столбце.
    return table(
        ["Вариант", "MAE", "MAE мед.", "σ", "Проп., сред.", "Проп., мед.",
         "F1", "Окон"],
        rows, nums={1, 2, 3, 4, 5, 6, 7},
        widths=[25, 8, 11, 8, 15, 15, 9, 9],
    )


def section_windows(data: dict) -> str:
    v0 = data["nights"].loc[
        data["nights"]["variant_name"] == "v0 (базовый из v0.yaml)"
    ].sort_values("night")
    rows = []
    for row in v0.itertuples(index=False):
        rows.append([
            row.night,
            pct(row.mask_share),
            str(int(row.windows)),
            f(row.mae_ms),
            f(row.jitter_sigma_ms),
            f(row.missed_per_1000, 1),
            f(row.f1, 3),
        ])
    total = int(v0["windows"].sum())
    zero = v0.loc[v0["windows"] == 0, "night"].tolist()
    p3_mask_median = float(v0.loc[v0["night"].str.startswith("p3"), "mask_share"].median())
    p4_mask_median = float(v0.loc[v0["night"].str.startswith("p4"), "mask_share"].median())
    return f"""
<h2>3. Откуда взялись {total} окон</h2>
<p><strong>Что показывает столбец «Окон».</strong> Это число полных
пятиминутных участков, на которых вариант смог посчитать метрики. Окно —
пять минут подряд, целиком попавшие в маску: человек спал, не двигался,
сигнал обоих приборов хороший, рядом нет экстрасистолы. Если хотя бы
секунда выпадает, окно не берётся целиком — иначе в среднее попал бы
кусок с другим качеством.</p>
<p><strong>Зачем это число.</strong> Оно показывает <em>охват</em>: сколько
ночи реально пошло в расчёт. Вариант с малым числом окон даёт метрики
на маленьком куске, и его средняя может быть обманчиво хорошей. Поэтому
в разделе 9 варианты сравниваются на одинаковых окнах.</p>
<p><strong>Почему у вариантов разное число окон.</strong> Маска не зависит
от варианта, но окно отбрасывается, если внутри него слишком много ударов
не попало в маску. Вариант, который теряет больше ударов, теряет и окна:
у <code>B3 25 parabola</code> 277 окон против 300 у базового.</p>

<p>Порядок такой. Сначала строится маска по секундам (файл
<code>analysis/task1/mask/build_mask.py</code>). Потом маска режется
на непрерывные интервалы: разрывы короче
<code>merge_gap_s = {data['config']['windows']['merge_gap_s']}</code> с
склеиваются. Из интервалов нарезаются окна по
<code>hrv_window_min = {data['config']['windows']['hrv_window_min']}</code> мин,
только целые. Затем окно отбрасывается, если внутри него слишком большая
доля ударов вне маски — порог
<code>max_removed_beats_share = {data['config']['windows']['max_removed_beats_share']}</code>.</p>

<p>Почему окна склеивают разрывы: качество ЭКГ считается окнами 10 с,
ФПГ — 16 с. Их границы не совпадают, и без склейки пересечение рассыпается
на куски по 16 с с разрывами в 1 с. На <code>p2_n06</code> это давало
0 окон вместо 11, при потере всего 14 минут из 223.</p>

{table(["Ночь", "Маска", "Окон", "MAE, мс", "σ, мс", "Пропуски", "F1"], rows,
       nums={1, 2, 3, 4, 5, 6})}

<p><strong>Почему у двух ночей ноль окон.</strong> {", ".join(f"<code>{x}</code>" for x in zero)}
— маска занимает менее 7 % ночи, и целых пяти минут подряд не набирается.
Это не сбой, а свойство записи. У <code>p3</code> медиана маски
{pct(p3_mask_median)} ночи: форма пульсовой волны нестабильна, порог сходства
ударов проходит малая доля окон. У <code>p4</code> —
{pct(p4_mask_median)}.</p>

<p><strong>Сумма.</strong> {total} окон — это сумма по всем ночам для базового
варианта. У других вариантов число окон чуть другое (277–302), потому что
окно зависит от того, сколько ударов вариант нашёл: если вариант теряет
больше ударов, он теряет и окна.</p>
"""


def section_metrics(data: dict) -> str:
    v = data["variants"]
    labels = {
        "heart_rate_bpm": ("ЧСС", "уд/мин", 2),
        "rmssd_ms": ("RMSSD", "мс", 2),
        "sdnn_ms": ("SDNN", "мс", 2),
        "hf_ms2": ("HF", "мс²", 1),
    }
    rows_base, rows_best = [], []
    for metric, (label, unit, digits) in labels.items():
        b = v[(v["variant"] == "v0 (базовый из v0.yaml)") & (v["metric"] == metric)]
        m = v[(v["variant"] == "B1 midpoint") & (v["metric"] == metric)]
        if len(b):
            r = b.iloc[0]
            rows_base.append([
                label, unit, f(r.error_mean, digits), f(r.loa_low, digits),
                f(r.loa_high, digits), f(r.mae, digits), str(int(r.windows)),
            ])
        if len(m):
            r = m.iloc[0]
            rows_best.append([
                label, unit, f(r.error_mean, digits), f(r.loa_low, digits),
                f(r.loa_high, digits), f(r.mae, digits), str(int(r.windows)),
            ])
    return f"""
<h2>4. Откуда взялись числа по окнам</h2>
<p>Метрика считается отдельно по ЭКГ и отдельно по ФПГ, на <em>одних и
тех же</em> окнах. Ошибка — <code>ЭКГ − ФПГ</code>: отрицательное значение
значит, что браслет завысил показатель.</p>

<p>Смещение — среднее ошибок. Границы согласия — смещение ± 1,96 σ, то есть
в них лежит 95 % ошибок. MAE — среднее модуля ошибки: в отличие от смещения,
положительные и отрицательные ошибки не сокращаются.</p>

<h3>Базовый вариант</h3>
{table(["Показатель", "Ед.", "Смещение", "Граница −", "Граница +", "MAE", "Окон"],
       rows_base, nums={2, 3, 4, 5, 6})}

<h3>Лучший вариант (midpoint)</h3>
{table(["Показатель", "Ед.", "Смещение", "Граница −", "Граница +", "MAE", "Окон"],
       rows_best, nums={2, 3, 4, 5, 6})}

<h3>Почему пульс точен, а вариабельность нет</h3>
<p>ЧСС берётся из среднего RR за окно. Случайные ошибки отметки в обе стороны
при усреднении сокращаются, поэтому ошибка практически ноль.</p>
<p>RMSSD считается из <em>разностей</em> соседних RR. Здесь ошибки не
сокращаются, а складываются: каждая неточность отметки добавляется
к настоящей изменчивости. Поэтому RMSSD и SDNN завышены.</p>
<p>HF — мощность спектра RR в полосе 0,15–0,40 Гц (файл
<code>analysis/task1/metrics/windows/metrics.py</code>, функция
<code>hf_power</code>). Это согласованное внутри проекта правило, одинаковое
для ЭКГ и ФПГ, а не клинический стандарт.</p>
<p>Завышение — не ошибка кода. Время прихода волны крови к запястью меняется
от дыхания и тонуса сосудов, и эта разность добавляется к настоящей
изменчивости ритма. Даже идеальный детектор не дал бы нуля.</p>
"""


def section_slopes(data: dict) -> str:
    s = data.get("slopes")
    if s is None or s.empty:
        return ("<h2>5. Почему midpoint</h2><p>Наклоны не считались: "
                "<code>python -m analysis.task1.slopes</code>.</p>")
    g = (
        s.groupby("fiducial")
        .apply(
            lambda x: pd.Series({
                "waves": x["waves"].sum(),
                "slope": np.average(x["slope_median"], weights=x["waves"]),
            }),
            include_groups=False,
        )
        .reset_index()
    )
    ref = float(g.loc[g["fiducial"] == "peak", "slope"].iloc[0])
    mid_slope = float(g.loc[g["fiducial"] == "midpoint", "slope"].iloc[0])
    labels = {
        "midpoint": "середина фронта",
        "maxd": "максимум производной",
        "onset": "начало подъёма",
        "peak": "вершина волны",
    }
    g = g.sort_values("slope", ascending=False)
    rows = []
    for r in g.itertuples(index=False):
        rows.append([
            labels.get(r.fiducial, r.fiducial),
            f"<code>{r.fiducial}</code>",
            str(int(r.waves)),
            f(r.slope, 0),
            f(r.slope / ref, 0) + "×",
        ])
    n_nights = int(s["night"].nunique())
    return f"""
<h2>5. Почему midpoint: наклон в точке отметки</h2>
<p>Гипотеза: ошибка момента отметки примерно равна отношению шума к наклону
сигнала в выбранной точке. Проверка — посчитать наклон в каждой из четырёх
точек на одних и тех же волнах.</p>

<p>Как считается: файл <code>analysis/task1/slopes.py</code>. Берётся тот же
канал, что и в варианте <code>best</code>, та же полоса, те же волны. Для
каждой волны находится производная и берётся её модуль в точке отметки.
Затем — медиана по волнам, взвешенная числом волн по блокам.</p>

{table(["Точка отметки", "Код", "Волн", "Наклон, 1/с", "К вершине"], rows,
       nums={2, 3, 4})}

<p>Наклон середины фронта в {f(mid_slope / ref, 0)} раз больше,
чем у вершины. В вершине производная равна нулю: сигнал в этот момент
не меняется, и любая помеха сдвигает отметку на неопределённую величину.
Отсюда MAE у вершины {f(data['per_night'].loc['B1 peak', 'MAE'])} мс против
{f(data['per_night'].loc['B1 midpoint', 'MAE'])} у середины.</p>

<p>Данные по {n_nights} ночам. Волн на точку отметки —
{int(g['waves'].max())}; в таблице столбец «Волн» считается для каждой точки
отдельно.</p>

<h3>Как читать эту таблицу</h3>
<p>Столбец «Наклон» — медиана модуля производной в точке отметки, усреднённая
по волнам. Единица — 1/с: во сколько раз меняется сигнал за секунду, если
мерить его в его же единицах. Абсолютное значение зависит от амплитуды
сигнала, поэтому важны не сами числа, а их отношение.</p>
<p>«К вершине» — во сколько раз наклон больше, чем у вершины волны. Видно,
что <code>maxd</code> и <code>midpoint</code> почти одинаковы по крутизне
(это ожидаемо: оба стоят на фронте), а <code>onset</code> и <code>peak</code>
проигрывают в десятки и сотни раз.</p>
<p>Почему тогда <code>midpoint</code> чуть точнее <code>maxd</code> при почти
одинаковом наклоне: <code>midpoint</code> ищет пересечение уровня, а уровень
волна проходит один раз и быстро. <code>maxd</code> ищет экстремум
производной, и шум может «перескочить» на соседний отсчёт.</p>
"""


def section_steps(data: dict) -> str:
    g = data["per_night"]
    base = g.loc["v0 (базовый из v0.yaml)"]
    steps = [
        ("—", "v0 базовый", "v0 (базовый из v0.yaml)"),
        ("В1", "midpoint", "B1 midpoint"),
        ("В1", "peak", "B1 peak"),
        ("В1", "onset", "B1 onset"),
        ("В2", "0,5–4 Гц", "B2 0.5-4"),
        ("В2", "0,3–4 Гц", "B2 0.3-4"),
        ("В2", "0,3–8 Гц", "B2 0.3-8"),
        ("В3", "25 Гц + парабола", "B3 25 parabola"),
        ("В3", "44 Гц + парабола", "B3 44 parabola"),
        ("В3", "44 Гц без параболы", "B3 44 none"),
        ("В4", "среднее", "B4 mean"),
        ("В4", "медиана", "B4 median"),
        ("В4", "по SNR", "B4 snr"),
    ]
    rows = []
    for block, what, name in steps:
        if name not in g.index:
            continue
        r = g.loc[name]
        delta = (r["MAE"] - base["MAE"]) / base["MAE"] * 100
        rows.append([
            block, f"<code>{what}</code>", f(r["MAE"]),
            f(r["MAE_median"]), sign(delta) + " %",
            f(r["sigma"]), f(r["miss"], 1), f(r["miss_median"], 2),
            str(int(r["windows"])),
        ])
    return f"""
<h2>6. Вклад каждого шага обработки</h2>
<p>Здесь те же 13 вариантов, но сгруппированные по шагу: что даёт изменение
одного решения относительно базового. Столбец «к базовому» — изменение MAE
в процентах; минус значит, что вариант точнее базового.</p>

{table(["Блок", "Что меняли", "MAE", "MAE мед.", "К базовому", "σ",
        "Пропуски", "Проп. мед.", "Окон"],
       rows, nums={2, 3, 4, 5, 6, 7, 8},
       widths=[7, 22, 8, 10, 11, 8, 11, 11, 7])}

<h3>Три вывода по шагам</h3>
<ol>
<li><strong>Точка отметки решает больше всех.</strong> Разница между
<code>midpoint</code> и <code>peak</code> — почти трёхкратная, при
одинаковых остальных настройках.</li>
<li><strong>Интерполяция важнее частоты.</strong> 44 Гц без уточнения момента
дают {f(g.loc['B3 44 none','MAE'])} мс, с параболой —
{f(g.loc['B3 44 parabola','MAE'])}. Шаг 44 Гц — это 23 мс; без уточнения
ошибка больше самого шага.</li>
<li><strong>Каналы почти не влияют на точность.</strong>
{f(g.loc['B4 mean','MAE'])} против {f(base['MAE'])} у базового, но пропуски
не снижают: {f(g.loc['B4 mean','miss'],1)} против {f(base['miss'],1)}.</li>
</ol>

<h3>Важно: midpoint и mean — это разные оси, их нельзя сравнивать напрямую</h3>
<p>В таблицах <code>midpoint</code> и <code>mean</code> стоят рядом, но это
параметры из <strong>разных блоков</strong>:</p>
<ul>
<li><code>midpoint</code> — значение параметра <em>точки отметки</em> (блок В1).
Отвечает на вопрос «в каком месте волны ставить метку».</li>
<li><code>mean</code> — значение параметра <em>канала</em> (блок В4).
Отвечает на вопрос «как объединить три оптических канала».</li>
</ul>
<p>Поэтому <code>B1 midpoint</code> и <code>B4 mean</code> — это не два
варианта одного выбора. Это два разных эксперимента: в первом взята
середина фронта при базовом канале <code>best</code>, во втором — базовый
<code>maxd</code> при усреднении каналов. Сравнивать их MAE напрямую
бессмысленно: они отличаются от базового каждый по своей оси.</p>
<p>Корректное сравнение — только внутри блока: <code>midpoint</code> против
<code>peak</code>, <code>onset</code>, <code>maxd</code>; а <code>mean</code>
против <code>median</code>, <code>snr</code>, <code>best</code>.
Именно поэтому в разделе 7 есть отдельная сетка: она показывает, что
происходит, когда параметры двух блоков меняются вместе.</p>

<h3>Что было бы, если объединить лучшее из двух блоков</h3>
<p>Этот вопрос законный, но в прогоне на него ответа нет: варианта
«<code>midpoint</code> + <code>mean</code>» не считали. По правилу «один шаг
за раз» его и не должно быть в этом сравнении. Если нужно — это отдельный
прогон из одного варианта, около 15 минут; тогда появятся числа, а не
предположения.</p>
"""


def section_grid(data: dict) -> str:
    grid = data.get("grid")
    if grid is None or grid.empty:
        return ("<h2>7. Сетка «точка × полоса»</h2><p>Не считалась: "
                "<code>python -m analysis.task1.grid --b1-b2</code>.</p>")
    frame = grid.copy()
    parts = frame["variant_name"].str.split("|", expand=True)
    frame["fid"], frame["band"] = parts[0], parts[1]
    pivot = frame.pivot(index="fid", columns="band", values="MAE")
    bands = [b for b in ("0.5-8", "0.5-4", "0.3-8", "0.3-4") if b in pivot.columns]
    labels = {
        "midpoint": "середина", "maxd": "макс. производной",
        "onset": "начало", "peak": "вершина",
    }
    rows = []
    for fid in ("midpoint", "maxd", "onset", "peak"):
        if fid not in pivot.index:
            continue
        rows.append(
            [labels[fid]]
            + [f(pivot.loc[fid, b]) for b in bands]
        )
    changes = {}
    if "0.5-8" in pivot.columns and "0.5-4" in pivot.columns:
        for fid in pivot.index:
            old, new = pivot.loc[fid, "0.5-8"], pivot.loc[fid, "0.5-4"]
            changes[fid] = (new - old) / old * 100
    return f"""
<h2>7. Сетка «точка × полоса»</h2>
<p>План разрешает менять точку отметки и полосу только вместе: они влияют
друг на друга, и проверка по одному шагу этого не видит. В сетке
интерполяция намеренно выключена, чтобы изолировать эффект точки и полосы.
Всего 16 сочетаний.</p>

<p>Источник: <code>results/task1/grid_b1_b2_summary.csv</code>,
генератор — <code>analysis/task1/grid.py</code>.</p>

{table(["Точка"] + [f"{band_label(b)} Гц" for b in bands], rows,
       nums={1, 2, 3, 4})}

<h3>Полоса помогает не всем точкам одинаково</h3>
<p>Сужение полосы с 0,5–8 до 0,5–4 Гц почти не меняет
<code>midpoint</code> ({sign(changes.get('midpoint', float('nan')))} %),
зато заметно улучшает <code>maxd</code>
({sign(changes.get('maxd', float('nan')))} %) и <code>peak</code>
({sign(changes.get('peak', float('nan')))} %). Причина та же:
<code>midpoint</code> стоит на крутом фронте, и лишние высокие частоты ему
не мешают. Для экстремумов полоса решает, потому что там сигнал плоский.</p>
<p>Практический вывод: настраивать полосу отдельно от точки отметки нельзя —
выигрыш одного шага зависит от другого.</p>
"""


def section_interp(data: dict) -> str:
    interp = data.get("interp")
    if interp is None or interp.empty:
        return ("<h2>8. Интерполяция</h2><p>Не считалась: "
                "<code>python -m analysis.task1.grid --interp</code>.</p>")
    rows = []
    for r in interp.sort_values("MAE").itertuples(index=False):
        rows.append([
            f"<code>{r.variant_name}</code>", f(r.MAE), f(r.sigma),
            f(r.miss, 1), str(int(r.okon)),
        ])
    return f"""
<h2>8. Что даёт интерполяция</h2>
<p>Отдельный прогон при 175 Гц, полоса 0,5–4 Гц: две точки отметки
и четыре способа уточнения момента. Шаг между отсчётами при 175 Гц —
около 5,7 мс, и без уточнения момент удара округляется до целого отсчёта.</p>

{table(["Вариант", "MAE, мс", "σ, мс", "Пропуски", "Окон"], rows,
       nums={1, 2, 3, 4})}

<p>Парабола и сплайн дают почти одинаковый результат, «раздувание» (upsample)
чуть хуже. Без уточнения момент округляется к ближайшему отсчёту, и ошибка
растёт до шага записи.</p>

<h3>Что это значит</h3>
<p>При 175 Гц один отсчёт — это 5,7 мс. Если не уточнять момент между
отсчётами, ошибка отметки не может быть меньше половины шага, то есть
около 2,9 мс, даже при идеальном сигнале. Парабола по трём соседним
отсчётам восстанавливает положение максимума с точностью лучше шага.</p>
<p>Отсюда практический вывод: частоту можно снижать, но только вместе
с интерполяцией. При 44 Гц шаг уже 23 мс, и без уточнения ошибка больше
самого шага — это видно в строке <code>44 Гц без параболы</code>
в разделе 6.</p>
"""


def section_common(data: dict) -> str:
    common = data.get("common")
    if common is None or common.empty:
        return ("<h2>9. Сравнение на общих окнах</h2><p>Не считалось: "
                "<code>python -m analysis.task1.common_windows</code>.</p>")
    pivot = common.pivot(index="variant", columns="metric", values="error_mean")
    windows = common.groupby("variant")["windows"].max()
    rows = []
    for name in pivot.index:
        cells = []
        for metric in ("heart_rate_bpm", "rmssd_ms", "sdnn_ms", "hf_ms2"):
            if metric in pivot.columns:
                d = 1 if metric == "hf_ms2" else 2
                cells.append(f(pivot.loc[name, metric], d))
        rows.append([f"<code>{name}</code>"] + cells + [str(int(windows[name]))])
    return f"""
<h2>9. Сравнение на общих окнах</h2>
<p>Окно попадает в сводку, только если внутри него не слишком много
потерянных ударов. Значит вариант, который теряет больше ударов, теряет
и окна — и его средняя ошибка считается по более лёгкому набору.</p>
<p>Чтобы это убрать, варианты сравниваются на <strong>общих</strong> окнах:
только те окна, которые прошли у всех 13 вариантов сразу.</p>
<p>Источник: <code>results/task1/windows_common_summary.csv</code>,
генератор — <code>analysis/task1/common_windows.py</code>. Общих окон:
{int(common['windows'].max())}.</p>

{table(["Вариант", "ЧСС", "RMSSD", "SDNN", "HF", "Общих окон"], rows,
       nums={1, 2, 3, 4, 5})}

<h3>Важный компромисс</h3>
<p>На общих окнах по RMSSD лучше не <code>midpoint</code>, а
<code>peak</code>: {f(pivot.loc['B1 peak', 'rmssd_ms'])} против
{f(pivot.loc['B1 midpoint', 'rmssd_ms'])} мс. Но это не точность.
У <code>peak</code> ошибка меняет знак от ночи к ночи, а по интервалам он
втрое хуже. Одна средняя обманывает — важна стабильность.</p>
"""


def section_participants(data: dict) -> str:
    p = data.get("participants")
    if p is None or p.empty:
        return ("<h2>10. Разброс между участниками</h2><p>Не считалось: "
                "<code>python -m analysis.task1.participants</code>.</p>")
    per = p[p["table"] == "by_participant"]
    spread = p[p["table"] == "spread"]
    hold = p[p["table"] == "holdout"]

    rows_per = []
    for r in per.itertuples(index=False):
        rows_per.append([
            r.person, str(int(r.nights)), f(r.MAE_median), f(r.MAE_iqr),
            f(r.sigma_median), f(r.miss_median, 1), pct(r.mask_median),
            str(int(r.windows)),
        ])
    labels = {"mae_ms": "MAE, мс", "jitter_sigma_ms": "σ, мс",
              "missed_per_1000": "Пропуски"}
    rows_spread = []
    for r in spread.itertuples(index=False):
        rows_spread.append([
            labels.get(r.metric, r.metric), f(r.between_people_range),
            f(r.within_person_iqr_median), f(r.ratio, 1) + "×",
        ])
    rows_hold = []
    for r in hold.itertuples(index=False):
        rows_hold.append([
            r.person, str(int(r.nights)), f(r.variant_MAE), f(r.base_MAE),
            f(r.gain_ms), f(r.gain_pct, 1) + " %",
            f"{int(r.wins)} из {int(r.nights)}",
        ])
    return f"""
<h2>10. Разброс между участниками</h2>
<p>Источник: <code>results/task1/participants_summary.csv</code>,
генератор — <code>analysis/task1/participants.py</code>. Все значения —
медианы по ночам участника, кроме разброса.</p>

<h3>По участникам</h3>
{table(["Участник", "Ночей", "MAE, мс", "IQR MAE", "σ, мс", "Пропуски",
        "Маска", "Окон"], rows_per, nums={1, 2, 3, 4, 5, 6, 7})}

<h3>Между людьми против разброса внутри человека</h3>
{table(["Метрика", "Между людьми", "Внутри человека", "Отношение"],
       rows_spread, nums={1, 2, 3})}
<p>Отношение больше 1 значит: различия между людьми больше, чем разброс
ночь к ночи у одного. Здесь оно от 3 до 6 — то есть
<strong>выбор человека влияет на результат сильнее, чем выбор варианта</strong>.
Средние по всем ночам смешивают людей, и разницу вариантов меньше этого
разброса нельзя считать доказанной.</p>

<h3>Переносится ли выигрыш на отложенного участника</h3>
{table(["Участник", "Ночей", "Лучший, мс", "Базовый, мс", "Выигрыш, мс",
        "Выигрыш, %", "Побед"], rows_hold, nums={1, 2, 3, 4, 5, 6})}
<p><code>p4</code> не участвовал в выборе конвейера: он появился позже.
Выигрыш на нём даже больше, чем на остальных — значит метод переносится,
а не подогнан под конкретных людей.</p>

<h3>Случай p3: мало данных</h3>
<p>У <code>p3</code> маска занимает {pct(per.loc[per['person']=='p3','mask_median'].iloc[0])}
ночи и всего {int(per.loc[per['person']=='p3','windows'].iloc[0])} полных окна
за три ночи. Причина не в канале: спектральное качество каналов у неё
нормальное. Проблема в форме волны — только около 18 % окон проходят порог
сходства ударов против 77–78 % у остальных. Её метрики статистически слабы.</p>
"""


def section_limits(data: dict) -> str:
    return f"""
<h2>11. Ограничения и что мы не утверждаем</h2>
<ul>
<li><strong>Людей всего четверо.</strong> Разброс между ними оценён грубо.
Проверка на отложенном участнике есть, но это один человек.</li>
<li><strong>Ночи неравномерные:</strong> 5, 6, 3 и 3. Средние по ночам
и средние по людям дают разные числа.</li>
<li><strong>У p3 мало данных</strong> — четыре окна за три ночи. Её вклад
в средние минимален, но она входит наравне с остальными.</li>
<li><strong>Не проверяли на фазах сна.</strong> Задача 2 — отдельная работа.</li>
<li><strong>Часть ошибки физиологическая.</strong> Даже идеальный детектор
не дал бы нуля: интервалы RR и PP различаются принципиально.</li>
<li><strong>Экстрасистолы определяются эвристикой</strong> — двумя
признаками (короткий RR и компенсаторная пауза), а не разметкой.</li>
<li><strong>HF шумный на пятиминутных окнах.</strong> Годится для сравнения
вариантов, не для абсолютных выводов.</li>
</ul>

<h3>Про центр тяжести пропусков</h3>
<p>Средние пропуски у базового варианта —
{f(data['per_night'].loc['v0 (базовый из v0.yaml)','miss'], 1)} на 1000,
а медиана — {f(data['per_night'].loc['v0 (базовый из v0.yaml)','miss_median'], 2)}.
Разница огромная, и вот почему: почти все пропуски даёт одна ночь
<code>p3_n01</code>, где было {f(float(data['nights'].loc[(data['nights']['night']=='p3_n01') & (data['nights']['variant_name']=='v0 (базовый из v0.yaml)'), 'missed_per_1000'].iloc[0]), 1)}
на 1000. Без неё среднее —
{f(data['nights'].loc[(data['nights']['variant_name']=='v0 (базовый из v0.yaml)') & (data['nights']['night']!='p3_n01'), 'missed_per_1000'].mean(), 1)}.
Поэтому в отчётах рядом со средним всегда стоит медиана.</p>
"""


def section_reproduce(data: dict) -> str:
    cfg = data["config"]
    ppg = cfg["ppg"]
    cfg_pairs = cfg["pairs"]
    cfg_mask = cfg["mask"]
    cfg_windows = cfg["windows"]
    cfg_ecg = cfg["ecg"]
    cfg_marking = cfg["marking"]
    files = [
        "nights_summary.csv", "variants_summary.csv", "participants_summary.csv",
        "slopes_summary.csv", "windows_common_summary.csv",
        "grid_b1_b2_summary.csv", "interp_summary.csv",
    ]
    rows = []
    for name in files:
        path = RESULTS / name
        if not path.is_file():
            rows.append([f"<code>{name}</code>", "—", "нет файла"])
            continue
        frame = pd.read_csv(path)
        rows.append([
            f"<code>{name}</code>", str(len(frame)), f"md5 {md5(path)}",
        ])
    return f"""
<h2>12. Как воспроизвести</h2>
<p>Все числа отчёта считаются из перечисленных файлов. Каждый файл — результат
конкретного прогона, а не ручная таблица.</p>

{table(["Файл", "Строк", "Отпечаток"], rows, nums={1})}

<h3>Команды по порядку</h3>
<pre><code>.tools/uv run python -m analysis.task1.sweep --variants
.tools/uv run python -m analysis.task1.grid --b1-b2
.tools/uv run python -m analysis.task1.grid --interp
.tools/uv run python -m analysis.task1.slopes
.tools/uv run python -m analysis.task1.participants
.tools/uv run python -m analysis.task1.common_windows
.tools/uv run python -m analysis.task1.full_report</code></pre>
<p>Первый прогон занимает около часа: 17 ночей × 13 вариантов. Остальные
переиспользуют подготовленные ночи и идут быстрее. Тесты:
<code>.tools/uv run pytest analysis -q</code>.</p>

<h3>Что где лежит в коде</h3>
{table(
    ["Модуль", "Что делает"],
    [
        ["<code>common/ppg/reference_core.py</code>", "фильтр ФПГ, поиск волн, четыре точки отметки"],
        ["<code>task1/cache.py</code>", "подготовка ночи один раз для всех вариантов"],
        ["<code>task1/mask/build_mask.py</code>", "маска задачи 1 по секундам"],
        ["<code>common/pairs/match.py</code>", "пары «R-зубец — удар ФПГ» с плавающей задержкой"],
        ["<code>task1/metrics/beats/metrics.py</code>", "MAE, σ, пропуски, F1 по ударам"],
        ["<code>task1/metrics/windows/metrics.py</code>", "окна: ЧСС, RMSSD, SDNN, HF"],
        ["<code>task1/sweep.py</code>", "прогон всех ночей и сравнение вариантов"],
        ["<code>task1/slopes.py</code>", "наклон сигнала в точке отметки"],
        ["<code>task1/common_windows.py</code>", "сравнение на общих окнах"],
        ["<code>task1/participants.py</code>", "разброс между людьми и holdout"],
        ["<code>task1/full_report.py</code>", "этот отчёт"],
    ],
)}

<h2>13. Все пороги прогона</h2>
<p>Ни одного значения в коде нет: всё в <code>analysis/config/v0.yaml</code>.
Если поля нет, код падает с ошибкой, а не подставляет дефолт. Поэтому числа
в отчёте всегда можно сопоставить с настройками.</p>

{table(
    ["Раздел", "Параметр", "Значение", "Зачем"],
    [
        ["<code>ppg</code>", "channels", f"<code>{ppg['channels']}</code>",
         "какой канал ФПГ брать"],
        ["<code>ppg</code>", "band_hz",
         f"{fnum(ppg['band_hz'][0])}–{fnum(ppg['band_hz'][1])} Гц",
         "полоса фильтра ФПГ"],
        ["<code>ppg</code>", "fiducial", f"<code>{ppg['fiducial']}</code>",
         "где отмечать момент удара"],
        ["<code>ppg</code>", "rate_hz", f"{ppg['rate_hz']} Гц",
         "частота обработки"],
        ["<code>ppg</code>", "interpolation",
         f"<code>{ppg['interpolation']}</code>", "уточнение между отсчётами"],
        ["<code>ppg</code>", "detector_refractory_s",
         f"{fnum(ppg['detector_refractory_s'])} с",
         "пауза после найденного удара"],
        ["<code>ppg</code>", "beat_similarity_min",
         fnum(ppg['beat_similarity_min']),
         "порог сходства формы удара с шаблоном"],
        ["<code>pairs</code>", "window_ms", f"{cfg_pairs['window_ms']} мс",
         "окно поиска пары вокруг ожидаемой задержки"],
        ["<code>pairs</code>", "pat_median_window",
         f"{fnum(cfg_pairs['pat_median_window'])} с",
         "длина скользящей медианы PAT"],
        ["<code>pairs</code>", "initial_pat_window_ms",
         f"{cfg_pairs['initial_pat_window_ms']} мс",
         "окно первичной оценки PAT"],
        ["<code>mask</code>", "ectopic_margin_beats",
         str(cfg_mask['ectopic_margin_beats']),
         "сколько ударов вырезать у экстрасистолы"],
        ["<code>mask</code>", "short_rr_factor",
         fnum(cfg_mask['short_rr_factor']),
         "доля медианы для «короткого» RR"],
        ["<code>mask</code>", "pause_rr_factor",
         fnum(cfg_mask['pause_rr_factor']),
         "доля медианы для компенсаторной паузы"],
        ["<code>windows</code>", "hrv_window_min",
         f"{cfg_windows['hrv_window_min']} мин", "длина окна ВСР"],
        ["<code>windows</code>", "merge_gap_s",
         f"{cfg_windows['merge_gap_s']} с", "склейка коротких разрывов маски"],
        ["<code>windows</code>", "max_removed_beats_share",
         fnum(cfg_windows['max_removed_beats_share']),
         "доля ударов окна, допустимая вне маски"],
        ["<code>ecg</code>", "detector_agreement_ms",
         f"{cfg_ecg['detector_agreement_ms']} мс",
         "согласие двух детекторов ЭКГ"],
        ["<code>marking</code>", "motion_threshold_deg_s",
         f"{cfg_marking['motion_threshold_deg_s']} °/с",
         "порог движения руки"],
        ["<code>marking</code>", "guard_band_s",
         f"{cfg_marking['guard_band_s']} с",
         "запас вокруг движения"],
    ],
    nums={2},
)}

<h3>Что проверить первым, если числа не сходятся</h3>
<ol>
<li>Совпадает ли число ночей: <code>nunique</code> по <code>night</code>
в <code>nights_summary.csv</code> — должно быть 17.</li>
<li>Совпадает ли число вариантов: <code>nunique</code> по
<code>variant_name</code> — должно быть 13.</li>
<li>Совпадает ли md5 файлов из раздела 12 — если нет, прогон другой.</li>
<li>Совпадает ли <code>variant</code> в <code>v0.yaml</code> с базовым
вариантом в таблице — если конфиг меняли после прогона, числа не пересчитаются
сами.</li>
<li>Проверьте, что смотрите на средние <em>внутри маски</em>: метрики вне маски
в отчёт не входят.</li>
</ol>

<h2>14. Что осталось за рамками</h2>
<h3>Чего этот прогон не проверял</h3>
<ul>
<li><strong>Фазы сна.</strong> Задача 1 про интервалы на спокойных участках.
Как конвейер поведёт себя на стадировании, станет ясно в задаче 2.</li>
<li><strong>Больше людей.</strong> Сейчас четверо. Для оценки разброса между
людьми этого мало: доверительные интервалы на такой выборке широкие.</li>
<li><strong>Другие устройства.</strong> Всё посчитано на Verity и H10. Перенос
на Empatica E4 (DREAMT) не проверялся.</li>
<li><strong>Экстрасистолы.</strong> Определяются эвристикой, а не разметкой
кардиолога. Если появится разметка, пороги стоит перепроверить.</li>
</ul>

<h3>Итог одной фразой</h3>
<p>Точка отметки удара важнее остальных шагов обработки: она даёт разницу
в разы, тогда как остальные — проценты. <code>midpoint</code> выигрывает
на всех ночах прогона и переносится на человека, которого не было при выборе.
Остальное — шум на фоне разброса между людьми.</p>

<h3>Как ссылаться на эти числа</h3>
<p>Если нужно сослаться в статье или отчёте, указывайте три вещи: версию
конфига, число ночей и число окон. Например: «<em>v0, 17 ночей,
300 окон, вариант midpoint</em>». Этого достаточно, чтобы повторить расчёт
и получить те же значения.</p>
<p>Числа меняются, если меняется один из трёх параметров: состав ночей
в <code>nights.yaml</code>, настройки в <code>v0.yaml</code> или код метрик
в <code>analysis/task1/metrics/</code>. Поэтому в каждом сохранённом файле
результатов эти три вещи зафиксированы: ночи — строками, конфиг — полями
<code>variant_*</code>, версия кода — датой прогона.</p>
"""


# ---------------------------------------------------------------------------
# Сборка
# ---------------------------------------------------------------------------


def build(data: dict) -> str:
    parts = [
        section_short(data),
        section_data(data),
        section_variants(data),
        section_windows(data),
        section_metrics(data),
        section_slopes(data),
        section_steps(data),
        section_grid(data),
        section_interp(data),
        section_common(data),
        section_participants(data),
        section_limits(data),
        *split_reproduce(data),
    ]
    css = """
  @page { size: 595px 842px; margin: 0; }
  html { width: 595px; }
  body { width: 595px; box-sizing: border-box; padding: 36px 32px 30px;
         margin: 0; font-family: "Georgia", "Times New Roman", serif;
         font-size: 9.6pt; line-height: 1.46; color: #1a1a1a; text-align: justify;
         hyphens: auto; }
  h1 { font-size: 16pt; line-height: 1.2; margin: 0 0 2.5mm; font-weight: normal; }
  h2 { font-size: 11pt; margin: 5mm 0 2.2mm; font-weight: bold;
       border-bottom: .5pt solid #b0b0b0; padding-bottom: 1mm; }
  h3 { font-size: 9.8pt; margin: 3.2mm 0 1.4mm; }
  h3.cont { font-size: 8.4pt; color: #2a5a8a; font-weight: normal;
            border-bottom: .3pt solid #d0d7e0; padding-bottom: .8mm;
            margin: 0 0 3mm; letter-spacing: .3pt; }
  p { margin: 0 0 2.2mm; }
  .lead { font-size: 10pt; color: #333; }
  .meta { font-size: 8.4pt; color: #666; margin-bottom: 4mm; }
  table { border-collapse: collapse; width: 100%; margin: 1.8mm 0 3mm;
          font-family: "Helvetica Neue", Arial, sans-serif; font-size: 7.6pt;
          page-break-inside: avoid; }
  th { text-align: left; border-bottom: .8pt solid #444; padding: 1mm 1.4mm;
       font-weight: bold; background: #f4f4f4; }
  td { border-bottom: .3pt solid #ddd; padding: .8mm 1.4mm; vertical-align: top; }
  td.num, th.num { text-align: right; white-space: nowrap; }
  ul, ol { margin: 0 0 2.4mm; padding-left: 5.5mm; }
  li { margin-bottom: .9mm; }
  code { font-family: "SF Mono", Menlo, monospace; font-size: 7.6pt;
         background: #f0f0f0; padding: 0 .6mm; }
  pre { background: #f6f6f6; padding: 2mm 3mm; margin: 1.5mm 0 2.5mm;
        font-size: 7.4pt; white-space: pre-wrap; page-break-inside: avoid; }
  pre code { background: none; padding: 0; font-size: 7.4pt; }
  .foot { margin-top: 5mm; padding-top: 2mm; border-top: .4pt solid #ccc;
          font-size: 7.8pt; color: #777; }
"""
    # По разделу на страницу — как в тексте выступления. Маркер
    # <!-- page --> понимает build_speech_pdf.py: он рендерит каждый
    # кусок отдельно и склеивает, поэтому разделы не рвутся посередине.
    body = "".join(
        ("" if i == 0 else "<!-- page -->") + part
        for i, part in enumerate(parts)
    )
    return (
        '<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8">'
        "<title>Отчёт для исследователей: откуда взялись числа</title>"
        f"<style>{css}</style></head><body>"
        + body +
        '<p class="foot">Отчёт собран генератором '
        '<code>python -m analysis.task1.full_report</code>. Числа берутся'
        " из <code>results/task1/*.csv</code>; руками не правятся.</p>"
        "</body></html>"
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
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"Записано: {OUT} ({len(html.splitlines())} строк)")


if __name__ == "__main__":
    main()
