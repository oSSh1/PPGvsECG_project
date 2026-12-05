"""Чтение данных прогона для генератора отчёта."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# Корень проекта ищем по pyproject.toml: глубина вложенности не должна
# ломать пути, а тесты и модули лежат на разном уровне.
def _project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("не найден корень проекта: рядом нет pyproject.toml")


ROOT = _project_root()
RESULTS = ROOT / "results/task1"
CONFIG = ROOT / "analysis/config/v0.yaml"


#: Колонки, без которых отчёт собрать нельзя. Проверяются сразу, чтобы
#: падение было с понятным сообщением, а не KeyError в середине сборки.
REQUIRED_NIGHTS = (
    "night", "variant_name", "mae_ms", "jitter_sigma_ms", "missed_per_1000",
    "extra_per_1000", "mask_share", "windows", "pat_median_ms", "pat_iqr_ms",
    "f1", "variant_interpolation",
)
REQUIRED_VARIANTS = (
    "variant", "metric", "error_mean", "mae", "loa_low", "loa_high", "windows",
)


def _check_columns(frame: pd.DataFrame, required: tuple[str, ...], name: str) -> None:
    """Проверяет, что в таблице есть все нужные колонки."""
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            f"В {name} нет колонок: {missing}. "
            "Похоже, прогон сделан другой версией sweep.py."
        )


def load_results() -> dict:
    """Читает CSV прогона. Отсутствие файла или колонки — ошибка."""
    need = ("nights_summary.csv", "variants_summary.csv")
    missing = [name for name in need if not (RESULTS / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Нет файлов прогона: {missing}. Сначала: "
            "python -m analysis.task1.sweep --variants"
        )
    nights = pd.read_csv(RESULTS / "nights_summary.csv")
    variants = pd.read_csv(RESULTS / "variants_summary.csv")
    _check_columns(nights, REQUIRED_NIGHTS, "nights_summary.csv")
    _check_columns(variants, REQUIRED_VARIANTS, "variants_summary.csv")
    data = {
        "nights": nights,
        "variants": variants,
        "config": yaml.safe_load(CONFIG.read_text(encoding="utf-8")),
    }
    for key, name in (
        ("grid", "grid_b1_b2_summary.csv"),
        ("interp", "interp_summary.csv"),
        ("participants", "participants_summary.csv"),
    ):
        path = RESULTS / name
        data[key] = pd.read_csv(path) if path.is_file() else None
    return data


def v0_rows(nights: pd.DataFrame) -> pd.DataFrame:
    """Строки базового варианта. По префиксу, а не по точному имени."""
    if nights.empty:
        raise ValueError(
            "nights_summary.csv пустой: прогон не дал ни одной строки. "
            "Пересчитайте: python -m analysis.task1.sweep --variants"
        )
    mask = nights["variant_name"].astype(str).str.startswith("v0")
    if not mask.any():
        raise ValueError(
            "В nights_summary нет варианта с именем на 'v0'. "
            f"Есть: {sorted(nights['variant_name'].unique())[:5]}"
        )
    return nights.loc[mask]


def v0_metrics(variants: pd.DataFrame) -> pd.DataFrame:
    """Строки ошибок окон для базового варианта."""
    return variants[variants["variant"].astype(str).str.startswith("v0")]


def f(value, digits: int = 2) -> str:
    """Число по-русски: запятая вместо точки. NaN → «—»."""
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
    """Доля (0…1) в проценты с запятой. NaN → «—», без висячего знака %."""
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(number):
        return "—"
    return f"{number * 100:.{digits}f}".replace(".", ",") + " %"


def _cell(value: str) -> str:
    """Экранирует вертикальную черту: внутри ячейки markdown она ломает строку."""
    return str(value).replace("|", "\\|")


def table(headers: list[str], rows: list[list[str]], nums: set[int] | None = None) -> str:
    """Markdown-таблица. `nums` — индексы числовых столбцов."""
    nums = nums or set()
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append(
        "|" + "|".join("---:" if i in nums else "---" for i in range(len(headers))) + "|"
    )
    for row in rows:
        lines.append("| " + " | ".join(_cell(c) for c in row) + " |")
    return "\n".join(lines)


def count_tests() -> int:
    """Число тестов считаем из файлов, чтобы не расходилось с реальностью.

Имя не начинается с `test_`: иначе pytest принял бы функцию за тест.
"""
    total = 0
    for path in (ROOT / "analysis").rglob("test_*.py"):
        text = path.read_text(encoding="utf-8")
        total += sum(1 for line in text.splitlines() if line.startswith("def test_"))
    return total
