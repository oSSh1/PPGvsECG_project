"""Метрики 5-минутных окон: ЧСС, RMSSD, SDNN, HF.

Одни и те же формулы применяются к ЭКГ и к ФПГ. Окно берётся, только если оно
**целиком** лежит в маске задачи 1: частичное окно смешивает хорошие участки с
вырезанными и портит сравнение.

HF считается по спектру RR-интервалов в полосе 0,15–0,40 Гц (как в
`papers/Основные метрики.pdf`), с интерполяцией на ровную сетку и оценкой
Уэлча. Это не медицинский стандарт, а согласованное внутри проекта правило —
одинаковое для ЭКГ и ФПГ.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NS = 1_000_000_000

#: Полоса HF, Гц.
HF_BAND_HZ = (0.15, 0.40)
#: Частота интерполяции RR при расчёте спектра, Гц.
SPECTRUM_RATE_HZ = 4.0

#: Доля ударов, которую допустимо выбросить из окна (при `null` в `v0.yaml`).
DEFAULT_REMOVED_SHARE = 0.1

#: Склейка коротких разрывов маски, с (при отсутствии в `v0.yaml`).
DEFAULT_MERGE_GAP_S = 10.0


@dataclass(frozen=True)
class WindowConfig:
    """Настройки окон. По умолчанию — значения из `v0.yaml`."""

    window_min: float = 5.0
    max_removed_beats_share: float = 0.1
    merge_gap_s: float = DEFAULT_MERGE_GAP_S

    @classmethod
    def from_config(cls, cfg: dict | None = None) -> WindowConfig:
        """Собирает настройки из раздела `windows` файла `v0.yaml`.

        `max_removed_beats_share` пока `null`: тогда берётся 0.1. После проверки
        чувствительности значение фиксируется в YAML.
        """
        cfg = cfg or {}
        share = cfg.get("max_removed_beats_share")
        return cls(
            window_min=float(cfg.get("hrv_window_min", 5.0)),
            max_removed_beats_share=(
                DEFAULT_REMOVED_SHARE if share is None else float(share)
            ),
            merge_gap_s=float(cfg.get("merge_gap_s", DEFAULT_MERGE_GAP_S)),
        )


def build_windows(
    mask_intervals: pd.DataFrame,
    *,
    cfg: WindowConfig | None = None,
) -> pd.DataFrame:
    """Режет интервалы маски на окна ровно по `window_min` минут.

    Окна идут от начала интервала; хвост короче полного окна отбрасывается.
    Это гарантирует, что все окна одинаковой длины и целиком в маске.
    """
    cfg = cfg or WindowConfig()
    length_ns = round(cfg.window_min * 60 * NS)
    rows = []
    if mask_intervals is None or len(mask_intervals) == 0:
        return pd.DataFrame(columns=["start_ns", "end_ns", "duration_s"])
    for row in mask_intervals.itertuples(index=False):
        start = int(row.start_ns)
        end = int(row.end_ns)
        while end - start >= length_ns:
            rows.append({"start_ns": start, "end_ns": start + length_ns})
            start += length_ns
    table = pd.DataFrame(rows, columns=["start_ns", "end_ns"])
    table["duration_s"] = (table["end_ns"] - table["start_ns"]) / NS
    return table


def beats_in_windows(
    beat_ns: np.ndarray,
    windows: pd.DataFrame,
    *,
    column: str = "beats",
) -> pd.DataFrame:
    """Раскладывает моменты ударов по окнам.

    Возвращает таблицу `start_ns`, `end_ns` и список моментов в каждом окне
    (объектный столбец). Пустые окна сохраняются: это «нет данных», а не ноль.
    """
    if windows is None or len(windows) == 0:
        return pd.DataFrame(columns=["start_ns", "end_ns", column])
    beats = np.asarray(beat_ns, dtype=np.int64)
    rows = []
    for row in windows.itertuples(index=False):
        start, end = int(row.start_ns), int(row.end_ns)
        lo = np.searchsorted(beats, start, side="left")
        hi = np.searchsorted(beats, end, side="left")
        rows.append(
            {
                "start_ns": start,
                "end_ns": end,
                column: beats[lo:hi],
            }
        )
    return pd.DataFrame(rows, columns=["start_ns", "end_ns", column])


def removed_share_per_window(
    pairs: pd.DataFrame,
    windows: pd.DataFrame,
    *,
    mask: pd.DataFrame | None = None,
) -> pd.Series:
    """Доля ударов ЭКГ в окне, для которых нет пары на ФПГ.

    Это и есть «выброшенные» удары: если браслет потерял больше допустимого,
    окно не сравнивается — иначе метрики ВСР посчитаются по рваному ряду.

    Если передан `mask`, учитываются ещё и удары на секундах, которые склейка
    коротких разрывов включила внутрь окна: они помечены плохими, и делать вид,
    что их нет, нельзя.
    """
    if windows is None or len(windows) == 0:
        return pd.Series(dtype=float)
    if pairs is None or pairs.empty:
        return pd.Series(np.ones(len(windows)), index=windows.index)

    frame = pairs.loc[pairs["status"] != "extra"].copy()
    r = frame["r_peak_ns"].astype("Int64").to_numpy(dtype=np.int64, na_value=0)
    has_pair = (frame["status"] == "pair").to_numpy()

    outside = np.zeros(len(frame), dtype=bool)
    if mask is not None and len(mask):
        starts = mask["start_ns"].to_numpy(np.int64)
        good = mask["candidate"].to_numpy(bool)
        index = np.searchsorted(starts, r, side="right") - 1
        valid = (index >= 0) & (index < len(starts))
        outside = ~valid | ~good[np.clip(index, 0, len(starts) - 1)]

    shares = []
    for row in windows.itertuples(index=False):
        lo = np.searchsorted(r, int(row.start_ns), side="left")
        hi = np.searchsorted(r, int(row.end_ns), side="left")
        total = hi - lo
        if not total:
            shares.append(1.0)
            continue
        bad = int((~has_pair[lo:hi]).sum() + outside[lo:hi].sum())
        shares.append(min(1.0, bad / total))
    return pd.Series(shares, index=windows.index)


def segments_from_pairs(
    pairs: pd.DataFrame,
    start_ns: int,
    end_ns: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Непрерывные участки пар внутри окна: `(удары ЭКГ, удары ФПГ)`.

    Участок рвётся там, где удар не спарен или где в ЭКГ пропущен удар.
    Это защита от главной ловушки: один потерянный браслетом удар даёт
    интервал в несколько секунд и раздувает RMSSD в разы. Метрики считаются
    только внутри участков, поэтому одна и та же ошибка не «переезжает»
    через границу пропуска.
    """
    if pairs is None or pairs.empty:
        return []
    # Разрыв — если между соседними парами в исходной таблице был пропуск
    # или лишний удар: тогда интервал через них не настоящий.
    frame = pairs.reset_index(drop=True)
    positions = np.flatnonzero((frame["status"] == "pair").to_numpy())
    if positions.size == 0:
        return []
    sub = frame.loc[positions]
    r = sub["r_peak_ns"].astype("Int64").to_numpy(dtype=np.int64, na_value=0)
    p = sub["ppg_peak_ns"].astype("Int64").to_numpy(dtype=np.int64, na_value=0)
    order = np.argsort(r, kind="mergesort")
    r, p, positions = r[order], p[order], positions[order]

    inside = (r >= start_ns) & (r < end_ns)
    if not inside.any():
        return []
    rr = np.diff(r)
    median_rr = float(np.median(rr)) if len(rr) else 1.0
    # Новый участок — после разрыва RR, пропуска в таблице пар или смены окна.
    gap = np.r_[True, (rr > 2 * median_rr) | (np.diff(positions) > 1)] if len(rr) else np.array([True])
    segments: list[tuple[np.ndarray, np.ndarray]] = []
    current_r: list[int] = []
    current_p: list[int] = []
    for i in range(len(r)):
        if not inside[i]:
            if current_r:
                segments.append((np.array(current_r, dtype=np.int64), np.array(current_p, dtype=np.int64)))
                current_r, current_p = [], []
            continue
        if gap[i] and current_r:
            segments.append((np.array(current_r, dtype=np.int64), np.array(current_p, dtype=np.int64)))
            current_r, current_p = [], []
        current_r.append(int(r[i]))
        current_p.append(int(p[i]))
    if current_r:
        segments.append((np.array(current_r, dtype=np.int64), np.array(current_p, dtype=np.int64)))
    return [s for s in segments if len(s[0]) >= 3]


def segments_metrics(segments: list[tuple[np.ndarray, np.ndarray]], index: int) -> dict:
    """Метрики по набору непрерывных участков.

    `index=0` — ЭКГ, `1` — ФПГ. Показатели объединяются по участкам:

    - пульс, SDNN — по всем RR участков вместе;
    - RMSSD — по разностям внутри участков (без перехода через пропуск);
    - HF — среднее по участкам, взвешенное длительностью.
    """
    rr_all: list[np.ndarray] = []
    sq_diffs: list[np.ndarray] = []
    hf_values: list[float] = []
    hf_weights: list[float] = []
    beats_total = 0
    for segment in segments:
        beats = segment[index]
        beats_total += len(beats)
        rr = _rr_ms(beats)
        if rr.size == 0:
            continue
        rr_all.append(rr)
        if rr.size > 1:
            sq_diffs.append(np.diff(rr) ** 2)
        power = hf_power(beats)
        if np.isfinite(power):
            hf_values.append(power)
            hf_weights.append(float(np.sum(rr)))

    result = {
        "beats": beats_total,
        "heart_rate_bpm": np.nan,
        "rmssd_ms": np.nan,
        "sdnn_ms": np.nan,
        "hf_ms2": np.nan,
    }
    if not rr_all:
        return result
    rr = np.concatenate(rr_all)
    mean = float(np.mean(rr))
    result["heart_rate_bpm"] = 60_000.0 / mean if mean > 0 else np.nan
    if rr.size > 1:
        result["sdnn_ms"] = float(np.std(rr, ddof=1))
    if sq_diffs:
        pooled = np.concatenate(sq_diffs)
        result["rmssd_ms"] = float(np.sqrt(np.mean(pooled)))
    if hf_values:
        weights = np.asarray(hf_weights)
        result["hf_ms2"] = float(np.average(hf_values, weights=weights))
    return result


def compare_segments(
    window_segments: list[list[tuple[np.ndarray, np.ndarray]]],
    windows: pd.DataFrame,
    *,
    removed_share: pd.Series | None = None,
    cfg: WindowConfig | None = None,
) -> pd.DataFrame:
    """Метрики ЭКГ и ФПГ по окнам с учётом непрерывных участков."""
    cfg = cfg or WindowConfig()
    rows = []
    for i, segments in enumerate(window_segments):
        share = float(removed_share.iloc[i]) if removed_share is not None else 0.0
        row = {
            "start_ns": int(windows["start_ns"].iloc[i]),
            "end_ns": int(windows["end_ns"].iloc[i]),
            "removed_share": share,
            "in_mask": bool(share <= cfg.max_removed_beats_share),
            "segments": len(segments),
        }
        for prefix, index in (("ecg", 0), ("ppg", 1)):
            metrics = segments_metrics(segments, index)
            for key, value in metrics.items():
                row[f"{prefix}_{key}"] = value
        for key in ("heart_rate_bpm", "rmssd_ms", "sdnn_ms", "hf_ms2"):
            ecg_value = row[f"ecg_{key}"]
            ppg_value = row[f"ppg_{key}"]
            row[f"diff_{key}"] = ppg_value - ecg_value
            row[f"rel_{key}"] = (
                (ppg_value - ecg_value) / ecg_value * 100 if ecg_value else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _rr_ms(beats_ns: np.ndarray) -> np.ndarray:
    """RR-интервалы в миллисекундах."""
    beats = np.asarray(beats_ns, dtype=np.int64)
    if beats.size < 2:
        return np.empty(0)
    return np.diff(beats) / 1_000_000.0


def heart_rate_bpm(beats_ns: np.ndarray) -> float:
    """Средний пульс по окну: 60 / средний RR."""
    rr = _rr_ms(beats_ns)
    if rr.size == 0:
        return np.nan
    mean = float(np.mean(rr))
    return 60_000.0 / mean if mean > 0 else np.nan


def sdnn_ms(beats_ns: np.ndarray) -> float:
    """SDNN — стандартное отклонение RR-интервалов, мс."""
    rr = _rr_ms(beats_ns)
    if rr.size < 2:
        return np.nan
    return float(np.std(rr, ddof=1))


def rmssd_ms(beats_ns: np.ndarray) -> float:
    """RMSSD — корень из среднего квадрата разностей соседних RR, мс."""
    rr = _rr_ms(beats_ns)
    if rr.size < 2:
        return np.nan
    return float(np.sqrt(np.mean(np.diff(rr) ** 2)))


def hf_power(beats_ns: np.ndarray, *, rate_hz: float = SPECTRUM_RATE_HZ) -> float:
    """Мощность HF по спектру RR-интервалов, мс².

    RR интерполируется на ровную сетку `rate_hz`, затем оценивается спектр
    Уэлчем и интегрируется в полосе 0,15–0,40 Гц.
    """
    rr = _rr_ms(beats_ns)
    if rr.size < 4:
        return np.nan
    # Время каждого RR — его середина относительно первого удара.
    beats = np.asarray(beats_ns, dtype=np.int64)
    t = (beats[:-1] + np.diff(beats) // 2 - beats[0]) / 1e9
    duration = float(t[-1] - t[0])
    if duration <= 0:
        return np.nan

    grid = np.arange(0, duration, 1.0 / rate_hz)
    if grid.size < 8:
        return np.nan
    values = np.interp(grid, t, rr)
    values = values - np.mean(values)

    from scipy.signal import welch

    nperseg = min(grid.size, int(rate_hz * 60))
    freqs, power = welch(values, fs=rate_hz, nperseg=nperseg)
    band = (freqs >= HF_BAND_HZ[0]) & (freqs <= HF_BAND_HZ[1])
    if not band.any():
        return np.nan
    # power — плотность мс²/Гц; интеграл по полосе даёт мс².
    return float(np.trapezoid(power[band], freqs[band]))


def window_metrics(beats_ns: np.ndarray) -> dict:
    """Все метрики одного окна по одному ряду ударов."""
    return {
        "beats": int(np.asarray(beats_ns).size),
        "heart_rate_bpm": heart_rate_bpm(beats_ns),
        "rmssd_ms": rmssd_ms(beats_ns),
        "sdnn_ms": sdnn_ms(beats_ns),
        "hf_ms2": hf_power(beats_ns),
    }


def compare_windows(
    ecg_windows: pd.DataFrame,
    ppg_windows: pd.DataFrame,
    *,
    removed_share: pd.Series | None = None,
    cfg: WindowConfig | None = None,
) -> pd.DataFrame:
    """Считает метрики по ЭКГ и ФПГ на одних и тех же окнах и их разницу.

    `ecg_windows` и `ppg_windows` — результат `beats_in_windows` с одинаковыми
    окнами. `removed_share` — доля ударов ЭКГ, выброшенных из окна маской:
    окна с долей выше `max_removed_beats_share` не сравниваются.
    """
    cfg = cfg or WindowConfig()
    if ecg_windows is None or len(ecg_windows) == 0:
        return pd.DataFrame()

    ecg = ecg_windows.reset_index(drop=True)
    ppg = ppg_windows.reset_index(drop=True) if ppg_windows is not None else ecg.copy()
    if len(ecg) != len(ppg):
        raise ValueError("Окна ЭКГ и ФПГ должны совпадать по числу и границам")
    if not np.array_equal(ecg["start_ns"].to_numpy(), ppg["start_ns"].to_numpy()):
        raise ValueError("Окна ЭКГ и ФПГ должны совпадать по границам")

    rows = []
    for i in range(len(ecg)):
        share = float(removed_share.iloc[i]) if removed_share is not None else 0.0
        inside = share <= cfg.max_removed_beats_share
        row = {
            "start_ns": int(ecg["start_ns"].iloc[i]),
            "end_ns": int(ecg["end_ns"].iloc[i]),
            "removed_share": share,
            "in_mask": bool(inside),
        }
        for prefix, frame in (("ecg", ecg), ("ppg", ppg)):
            metrics = window_metrics(frame["beats"].iloc[i])
            for key, value in metrics.items():
                row[f"{prefix}_{key}"] = value
        for key in ("heart_rate_bpm", "rmssd_ms", "sdnn_ms", "hf_ms2"):
            ecg_value = row[f"ecg_{key}"]
            ppg_value = row[f"ppg_{key}"]
            row[f"diff_{key}"] = ppg_value - ecg_value
            row[f"rel_{key}"] = (
                (ppg_value - ecg_value) / ecg_value * 100 if ecg_value else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_windows(table: pd.DataFrame) -> pd.DataFrame:
    """Средние ошибки по всем окнам: смещение и разброс по каждому показателю."""
    if table is None or table.empty:
        return pd.DataFrame()
    subset = table.loc[table["in_mask"]] if "in_mask" in table else table
    rows = []
    for key in ("heart_rate_bpm", "rmssd_ms", "sdnn_ms", "hf_ms2"):
        diff = subset[f"diff_{key}"].to_numpy(float)
        diff = diff[np.isfinite(diff)]
        if not diff.size:
            continue
        sd = float(np.std(diff, ddof=1)) if diff.size > 1 else np.nan
        rows.append(
            {
                "metric": key,
                "windows": int(diff.size),
                "bias": float(np.mean(diff)),
                "sd": sd,
                "loa_low": float(np.mean(diff) - 1.96 * sd) if np.isfinite(sd) else np.nan,
                "loa_high": float(np.mean(diff) + 1.96 * sd) if np.isfinite(sd) else np.nan,
                "mae": float(np.mean(np.abs(diff))),
            }
        )
    return pd.DataFrame(rows)
