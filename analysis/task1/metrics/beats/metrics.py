"""Метрики точности ударов: MAE интервалов, пропуски и лишние.

Считаются только внутри маски задачи 1 — на одних и тех же участках для всех
вариантов обработки ФПГ.

Единицы: интервалы и ошибки — миллисекунды, пропуски и лишние — на 1000
ударов ЭКГ.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NS_PER_MS = 1_000_000


def beats_in_mask(
    pairs: pd.DataFrame,
    mask_intervals: pd.DataFrame,
) -> pd.DataFrame:
    """Оставляет строки таблицы пар, попавшие в маску.

    Для пропуска смотрим на момент R-зубца, для лишнего — на момент удара ФПГ,
    для пары — на оба: удар должен быть внутри маски, иначе ошибку интервала
    считать нельзя.
    """
    if pairs is None or pairs.empty:
        return pairs if pairs is not None else pd.DataFrame()
    inside = _inside_any(pairs, mask_intervals)
    return pairs.loc[inside].reset_index(drop=True)


def _to_int_ns(values: pd.Series) -> np.ndarray:
    """Приводит столбец моментов в наносекундах к `int64` без потери точности.

    Пропуски (`NaN`) остаются, для них возвращается признак `known`.
    """
    ints = values.astype("Int64").to_numpy(dtype=np.int64, na_value=0)
    known = values.notna().to_numpy()
    return ints, known


def _inside_any(pairs: pd.DataFrame, intervals: pd.DataFrame) -> np.ndarray:
    if intervals is None or len(intervals) == 0:
        return np.zeros(len(pairs), dtype=bool)
    starts = np.asarray(intervals["start_ns"], dtype=np.int64)
    ends = np.asarray(intervals["end_ns"], dtype=np.int64)

    def point_in(values: pd.Series) -> np.ndarray:
        points, known = _to_int_ns(values)
        result = np.zeros(len(points), dtype=bool)
        if not known.any():
            return result
        idx = np.searchsorted(starts, points[known], side="right") - 1
        valid = (idx >= 0) & (idx < len(starts))
        hit = np.zeros(idx.size, dtype=bool)
        hit[valid] = points[known][valid] < ends[idx[valid]]
        result[known] = hit
        return result

    r_ok = point_in(pairs["r_peak_ns"])
    p_ok = point_in(pairs["ppg_peak_ns"])

    status = pairs["status"].to_numpy()
    keep = np.where(status == "pair", r_ok & p_ok, r_ok | p_ok)
    return keep


def interval_errors_ms(pairs: pd.DataFrame) -> np.ndarray:
    """Ошибки межударных интервалов `IBI - RR` для соседних найденных пар.

    Берутся только подряд идущие пары: если между ними был пропуск или лишний
    удар, интервал по ФПГ относится к другому промежутку, и ошибка была бы
    фиктивной.
    """
    if pairs is None or pairs.empty:
        return np.empty(0)
    ordered = pairs.sort_values("r_peak_ns", kind="mergesort").reset_index(drop=True)
    status = ordered["status"].to_numpy()
    ok = status == "pair"
    if ok.sum() < 2:
        return np.empty(0)

    r, r_known = _to_int_ns(ordered["r_peak_ns"])
    p, p_known = _to_int_ns(ordered["ppg_peak_ns"])
    consecutive = ok[:-1] & ok[1:] & r_known[:-1] & r_known[1:] & p_known[:-1] & p_known[1:]
    if not consecutive.any():
        return np.empty(0)
    rr = np.diff(r) / NS_PER_MS
    ibi = np.diff(p) / NS_PER_MS
    return (ibi - rr)[consecutive]


def beat_metrics(pairs: pd.DataFrame, *, ecg_beats: int | None = None) -> dict:
    """Сводка точности ударов по одной таблице пар.

    ``mae_ms``             средняя абсолютная ошибка межударных интервалов;
    ``bias_ms``            средняя ошибка со знаком;
    ``sd_ms``              разброс ошибок;
    ``missed_per_1000``    пропущенные удары ФПГ на 1000 ударов ЭКГ;
    ``extra_per_1000``     лишние удары ФПГ на 1000 ударов ЭКГ;
    ``pairs``              число найденных пар;
    ``ecg_beats``          число ударов ЭКГ, по которым считали.
    """
    if pairs is None or pairs.empty:
        return {
            "pairs": 0,
            "ecg_beats": 0,
            "mae_ms": np.nan,
            "bias_ms": np.nan,
            "sd_ms": np.nan,
            "missed_per_1000": np.nan,
            "extra_per_1000": np.nan,
        }

    status = pairs["status"].to_numpy()
    found = int((status == "pair").sum())
    missed = int((status == "miss").sum())
    extra = int((status == "extra").sum())
    total_ecg = int(ecg_beats) if ecg_beats is not None else found + missed

    errors = interval_errors_ms(pairs)
    mae = float(np.mean(np.abs(errors))) if errors.size else np.nan
    bias = float(np.mean(errors)) if errors.size else np.nan
    sd = float(np.std(errors, ddof=1)) if errors.size > 1 else np.nan

    per_1000 = 1000.0 / total_ecg if total_ecg else np.nan
    return {
        "pairs": found,
        "ecg_beats": total_ecg,
        "mae_ms": mae,
        "bias_ms": bias,
        "sd_ms": sd,
        "missed_per_1000": missed * per_1000,
        "extra_per_1000": extra * per_1000,
    }


def pat_summary(pairs: pd.DataFrame) -> dict:
    """Сводка задержки PAT по ночи: медиана и разброс."""
    if pairs is None or pairs.empty:
        return {"pat_median_ms": np.nan, "pat_iqr_ms": np.nan, "pat_count": 0}
    values = pairs.loc[pairs["status"] == "pair", "pat_ms"].to_numpy(float)
    values = values[np.isfinite(values)]
    if not values.size:
        return {"pat_median_ms": np.nan, "pat_iqr_ms": np.nan, "pat_count": 0}
    q25, q75 = np.percentile(values, [25, 75])
    return {
        "pat_median_ms": float(np.median(values)),
        "pat_iqr_ms": float(q75 - q25),
        "pat_count": int(values.size),
    }
