"""Совместимость со старым интерфейсом поиска пар.

Раньше здесь был черновик с постоянной задержкой PAT на всю ночь. Правило
пары из постановки — окно вокруг **скользящей** медианы PAT — живёт в
`analysis.common.pairs.match`. Этот модуль оставлен как тонкая обёртка, чтобы
старые вызовы `find_pairs(...)` продолжали работать и получали корректный
алгоритм: один удар ФПГ не может быть парой двум R-зубцам, пары не
перекрещиваются, поиск векторизован.

Новый код должен использовать `match_beats` напрямую.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.common.pairs.match import PairConfig, match_beats


def find_pairs(
    ecg_peaks,
    ppg_peaks,
    expected_pat: float = 250,
    window: int = 150,
) -> pd.DataFrame:
    """Пары ударов со старыми именами столбцов.

    `expected_pat` — ожидаемая задержка PAT, мс: задаёт центр окна поиска.
    `window` — половина ширины окна, мс.

    Возвращает таблицу со столбцами `r_peak`, `ppg_peak`, `status`
    (`pair` / `miss` / `extra`), как раньше.
    """
    r_ns = np.asarray(ecg_peaks, dtype=np.int64)
    p_ns = np.asarray(ppg_peaks, dtype=np.int64)
    pat_ms = np.full(len(r_ns), float(expected_pat))

    # Старый интерфейс: дефолтов в коде нет, поэтому собираем PairConfig
    # явно. Значения вне аргументов функции берутся из v0.yaml.
    from pathlib import Path as _Path

    import yaml as _yaml

    root = _Path(__file__).resolve().parents[3]
    pairs_cfg = _yaml.safe_load(
        (root / "analysis/config/v0.yaml").read_text(encoding="utf-8")
    )["pairs"]
    config = PairConfig.from_config({**pairs_cfg, "window_ms": int(window)})
    table = match_beats(r_ns, p_ns, config=config, pat_ms=pat_ms)
    return pd.DataFrame(
        {
            "r_peak": table["r_peak_ns"],
            "ppg_peak": table["ppg_peak_ns"],
            "status": table["status"],
        }
    )
