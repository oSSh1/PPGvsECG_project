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


def load_results() -> dict:
    """Читает CSV прогона. Отсутствие файла — ошибка, а не пустая таблица."""
    need = ("nights_summary.csv", "variants_summary.csv")
    missing = [name for name in need if not (RESULTS / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Нет файлов прогона: {missing}. Сначала: "
            "python -m analysis.task1.sweep --variants"
        )
    data = {
        "nights": pd.read_csv(RESULTS / "nights_summary.csv"),
        "variants": pd.read_csv(RESULTS / "variants_summary.csv"),
        "config": yaml.safe_load(CONFIG.read_text(encoding="utf-8")),
    }
    for key, name in (
        ("grid", "grid_b1_b2_summary.csv"),
        ("interp", "interp_summary.csv"),
    ):
        path = RESULTS / name
        data[key] = pd.read_csv(path) if path.is_file() else None
    return data


def v0_rows(nights: pd.DataFrame) -> pd.DataFrame:
    """Строки базового варианта. По префиксу, а не по точному имени."""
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
    """Доля (0…1) в проценты с запятой."""
    return f(value * 100, digits) + " %"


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


def test_count() -> int:
    """Число тестов считаем из файлов, чтобы не расходилось с реальностью."""
    total = 0
    for path in (ROOT / "analysis").rglob("test_*.py"):
        text = path.read_text(encoding="utf-8")
        total += sum(1 for line in text.splitlines() if line.startswith("def test_"))
    return total
