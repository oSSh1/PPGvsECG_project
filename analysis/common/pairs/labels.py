"""Пометки участков в таблице пар.

По постановке в таблице пар у каждого удара должны быть метки: участок
(покой / движение / вне сна) и «ЭКГ надёжна». Модуль добавляет их к готовой
таблице `match_beats`, ничего в ней не меняя.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NS = 1_000_000_000


def _points(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Моменты в `int64` и признак «значение есть»."""
    ints = values.astype("Int64").to_numpy(dtype=np.int64, na_value=0)
    return ints, values.notna().to_numpy()


def label_segments(
    pairs: pd.DataFrame,
    common_mask: pd.DataFrame,
) -> pd.Series:
    """Метка участка для каждого удара: `rest`, `motion`, `outside_sleep`.

    Для пары берётся момент R-зубца, для лишнего удара — момент удара ФПГ:
    у него нет R-зубца, и другого времени у нас нет.
    """
    labels = pd.Series(["unknown"] * len(pairs), index=pairs.index, dtype=object)
    if pairs is None or pairs.empty or common_mask is None or len(common_mask) == 0:
        return labels

    starts = common_mask["start_ns"].to_numpy(np.int64)
    sleep = common_mask["sleep_window"].to_numpy(bool)
    rest = common_mask["motion_rest_final"].to_numpy(bool)

    r_ns, r_known = _points(pairs["r_peak_ns"])
    p_ns, p_known = _points(pairs["ppg_peak_ns"])
    # У пары есть оба момента, у пропуска — только R, у лишнего — только ФПГ.
    points = np.where(r_known, r_ns, p_ns)
    known = r_known | p_known
    if not known.any():
        return labels

    index = np.searchsorted(starts, points, side="right") - 1
    inside = known & (index >= 0) & (index < len(starts))
    # Проверить, что секунда действительно накрывает момент (нет дыр в сетке).
    end = common_mask["end_ns"].to_numpy(np.int64)
    inside &= points < end[np.clip(index, 0, len(starts) - 1)]

    result = np.full(len(pairs), "outside_sleep", dtype=object)
    good = inside & sleep[np.clip(index, 0, len(starts) - 1)]
    result[good] = np.where(rest[np.clip(index[good], 0, len(starts) - 1)], "rest", "motion")
    result[~known] = "unknown"
    labels.iloc[:] = result
    return labels


def label_reliable(
    pairs: pd.DataFrame,
    reliable: np.ndarray,
    r_peaks_ns: np.ndarray,
    *,
    tolerance_ns: int = 1000,
) -> pd.Series:
    """Пометка «ЭКГ надёжна» для каждой строки таблицы пар.

    `reliable` — массив по ударам основного детектора ЭКГ. Для пары и пропуска
    берётся пометка её R-зубца, для лишнего удара ФПГ — False: подтвердить его
    нечем, у него нет R-зубца.

    Поиск идёт по ближайшему удару с допуском `tolerance_ns`: моменты проходят
    через разные представления (float/int/Int64), и точное равенство на 1,7·10¹⁸
    нс не срабатывает даже для одного и того же удара.
    """
    labels = pd.Series(False, index=pairs.index, dtype=bool)
    if pairs.empty:
        return labels
    peaks = np.asarray(r_peaks_ns, dtype=np.int64)
    flags = np.asarray(reliable, dtype=bool)
    if peaks.size == 0 or flags.size != peaks.size:
        return labels

    r_ns, r_known = _points(pairs["r_peak_ns"])
    if not r_known.any():
        return labels

    index = np.searchsorted(peaks, r_ns, side="left")
    index = np.clip(index, 0, peaks.size - 1)
    left = np.maximum(index - 1, 0)
    right = index
    # Ближайший из двух соседей, а не «первый не меньший».
    use_left = np.abs(peaks[left] - r_ns) <= np.abs(peaks[right] - r_ns)
    nearest = np.where(use_left, left, right)
    close = r_known & (np.abs(peaks[nearest] - r_ns) <= tolerance_ns)
    values = np.zeros(len(pairs), dtype=bool)
    values[close] = flags[nearest[close]]
    labels.iloc[:] = values
    return labels


def annotate_pairs(
    pairs: pd.DataFrame,
    *,
    common_mask: pd.DataFrame,
    reliable: np.ndarray | None = None,
    r_peaks_ns: np.ndarray | None = None,
) -> pd.DataFrame:
    """Добавляет к таблице пар метки участка и надёжности ЭКГ.

    Столбцы: `segment` (`rest` / `motion` / `outside_sleep` / `unknown`) и
    `ecg_reliable` (bool). Исходные столбцы не меняются.

    `ecg_reliable` по умолчанию True, если проверка не передана: тогда метрики
    считаются по всем ударам, а не молча по пустому множеству.
    """
    result = pairs.copy()
    result["segment"] = label_segments(pairs, common_mask).to_numpy()
    if reliable is not None and r_peaks_ns is not None:
        result["ecg_reliable"] = label_reliable(
            pairs, reliable, r_peaks_ns
        ).to_numpy()
    else:
        result["ecg_reliable"] = True
    return result
