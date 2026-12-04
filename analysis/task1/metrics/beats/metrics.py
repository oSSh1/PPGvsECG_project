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


#: Наибольший правдоподобный RR, мс. Всё, что длиннее, — разрыв записи,
#: а не интервал между соседними ударами. 3 с соответствует пульсу 20 уд/мин.
MAX_PLAUSIBLE_RR_MS = 3000.0


def interval_errors_ms(
    pairs: pd.DataFrame,
    *,
    max_rr_ms: float = MAX_PLAUSIBLE_RR_MS,
) -> np.ndarray:
    """Ошибки межударных интервалов `IBI - RR` для соседних найденных пар.

    Отбрасываются два вида фиктивных интервалов:

    1. **через пропуск или лишний удар** — тогда интервал по ФПГ относится
       к другому промежутку;
    2. **через разрыв записи** — если RR длиннее `max_rr_ms`, соседние пары
       на самом деле не соседние. Такие интервалы давали ошибки до 40 мс
       и завышали MAE на 0,3–1,1 % (зависит от ночи): на `p2_n06` отбрасывается
       104 интервала из 13 тысяч.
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
    # Интервал правдоподобен, только если оба RR разумной длины.
    plausible = consecutive & (rr <= max_rr_ms) & (ibi <= max_rr_ms)
    return (ibi - rr)[plausible]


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


def jitter_sigma_ms(pairs: pd.DataFrame) -> float:
    """Дрожание отметки удара σ, мс — главная метрика выбора варианта.

    Формула из `papers/Основные метрики.pdf`:

        e_i = PAT_i − PAT_{i−1}
        σ ≈ 1,4826 · MAD(e) / √2

    Ошибка интервала — разность соседних задержек, поэтому именно она
    показывает случайную неточность самой отметки: медленные изменения PAT
    (дыхание, тонус сосудов) при вычитании соседних значений сокращаются.

    Берутся только подряд идущие пары: через пропуск или лишний удар разность
    задержек относится уже к другому промежутку и к дрожанию не относится.
    """
    if pairs is None or pairs.empty:
        return np.nan
    ordered = pairs.sort_values("r_peak_ns", kind="mergesort").reset_index(drop=True)
    values = ordered["pat_ms"].to_numpy(float)
    ok = ordered["status"].to_numpy() == "pair"
    if ok.sum() < 3:
        return np.nan

    # Соседние строки должны быть соседними ударами, оба — парами.
    consecutive = ok[:-1] & ok[1:]
    diffs = np.diff(values)[consecutive]
    diffs = diffs[np.isfinite(diffs)]
    if diffs.size < 2:
        return np.nan
    mad = float(np.median(np.abs(diffs - np.median(diffs))))
    # 1.4826 переводит MAD в оценку стандартного отклонения для нормального шума.
    return float(1.4826 * mad / np.sqrt(2))


def p20_share(pairs: pd.DataFrame, *, threshold_ms: float = 20.0) -> float:
    """Доля интервалов с ошибкой меньше `threshold_ms` (метрика P20).

    Порог по умолчанию совпадает с `ecg.exact_interval_ms` из `v0.yaml`.
    """
    errors = interval_errors_ms(pairs)
    if errors.size == 0:
        return np.nan
    return float(np.mean(np.abs(errors) < threshold_ms))


def f1_score(pairs: pd.DataFrame) -> dict:
    """Чувствительность, точность и F1 по таблице пар."""
    if pairs is None or pairs.empty:
        return {"sensitivity": np.nan, "precision": np.nan, "f1": np.nan}
    status = pairs["status"].to_numpy()
    tp = int((status == "pair").sum())
    fn = int((status == "miss").sum())
    fp = int((status == "extra").sum())
    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    if sensitivity and precision and np.isfinite(sensitivity) and np.isfinite(precision):
        f1 = 2 * sensitivity * precision / (sensitivity + precision)
    else:
        f1 = np.nan
    return {
        "sensitivity": float(sensitivity),
        "precision": float(precision),
        "f1": float(f1),
    }
