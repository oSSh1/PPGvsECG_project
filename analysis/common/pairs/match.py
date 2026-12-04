"""Пары «R-зубец ЭКГ — удар ФПГ» с плавающей задержкой PAT.

Модуль исследователя 4. Чужой код не меняет: получает на вход моменты ударов
из `analysis/common/ecg/detector.py` и `analysis/common/ppg/run.py`.

Правило пары (см. `papers/Основные метрики.pdf`):

    |t_ppg - t_ecg - PAT(t)| <= window

где `PAT(t)` — скользящая медиана задержки, а не одно число на всю ночь:
за ночь задержка меняется из-за тонуса сосудов и положения руки.

Все времена — `int64` в наносекундах общей шкалы.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NS_PER_MS = 1_000_000

@dataclass(frozen=True)
class PairConfig:
    """Настройки поиска пар. Значения берутся только из `v0.yaml`.

    Дефолтов нет намеренно: правило проекта — все пороги в одном файле
    настроек, а не в коде. Если поля нет в YAML, это ошибка, а не повод
    подставить значение по умолчанию.
    """

    window_ms: int
    pat_median_window_s: float
    min_pat_ms: int
    max_pat_ms: int
    initial_window_ms: int
    min_pat_samples: int

    @classmethod
    def from_config(cls, pairs: dict) -> PairConfig:
        """Собирает настройки из раздела `pairs` файла `v0.yaml`.

        Отсутствие обязательного поля — ошибка: молчаливая подстановка
        скрыла бы, что конфиг неполный.
        """
        required = (
            "window_ms",
            "pat_median_window",
            "min_pat_ms",
            "max_pat_ms",
            "initial_pat_window_ms",
            "min_pat_samples",
        )
        missing = [key for key in required if pairs.get(key) is None]
        if missing:
            raise KeyError(
                f"В разделе pairs нет обязательных полей: {missing}"
            )
        return cls(
            window_ms=int(pairs["window_ms"]),
            pat_median_window_s=float(pairs["pat_median_window"]),
            min_pat_ms=int(pairs["min_pat_ms"]),
            max_pat_ms=int(pairs["max_pat_ms"]),
            initial_window_ms=int(pairs["initial_pat_window_ms"]),
            min_pat_samples=int(pairs["min_pat_samples"]),
        )


def _as_ns(values) -> np.ndarray:
    """Приводит вход к отсортированному `int64`-массиву наносекунд."""
    array = np.asarray(values, dtype=np.int64).ravel()
    if array.size and np.any(np.diff(array) < 0):
        array = np.sort(array)
    return array


def _nearest_delay_ms(r_ns: np.ndarray, p_ns: np.ndarray, window_ms: int) -> np.ndarray:
    """Задержка до ближайшего по времени удара ФПГ в окне ±`window_ms`."""
    if not len(r_ns) or not len(p_ns):
        return np.full(len(r_ns), np.nan)
    left = np.searchsorted(p_ns, r_ns - window_ms * NS_PER_MS, side="left")
    right = np.searchsorted(p_ns, r_ns + window_ms * NS_PER_MS, side="right")
    delay = np.full(len(r_ns), np.nan)
    for i in np.flatnonzero(right > left):
        near = p_ns[left[i]:right[i]]
        # Ближайший по абсолютной задержке; знак сохраняется.
        delay[i] = (near[np.abs(near - r_ns[i]).argmin()] - r_ns[i]) / NS_PER_MS
    return delay


def sliding_pat_ms(
    r_ns: np.ndarray,
    p_ns: np.ndarray,
    *,
    window_s: float,
    initial_window_ms: int,
    min_pat_ms: int,
    max_pat_ms: int,
    min_pat_samples: int,
) -> np.ndarray:
    """Скользящая медиана PAT для каждого R-зубца.

    Первая оценка — задержка до ближайшего удара ФПГ в широком окне. Затем она
    сглаживается медианой по времени (`window_s`), устойчивой к промахам.
    Для краёв записи окно усекается.
    """
    delay = _nearest_delay_ms(r_ns, p_ns, initial_window_ms)
    ok = np.isfinite(delay) & (delay >= min_pat_ms) & (delay <= max_pat_ms)
    if not ok.any():
        return np.full(len(r_ns), np.nan)

    half_ns = window_s * 1e9 / 2
    pat = np.full(len(r_ns), np.nan)
    for i, t in enumerate(r_ns):
        lo = np.searchsorted(r_ns, t - half_ns, side="left")
        hi = np.searchsorted(r_ns, t + half_ns, side="right")
        local = delay[lo:hi][ok[lo:hi]]
        if local.size >= min_pat_samples:
            pat[i] = float(np.median(local))
        elif ok[i]:
            # Слишком короткий участок: берём собственную оценку.
            pat[i] = delay[i]
    return _fill_pat(pat, ok, delay)


def _fill_pat(pat: np.ndarray, ok: np.ndarray, delay: np.ndarray) -> np.ndarray:
    """Заполняет пропуски в оценке PAT ближайшим известным значением."""
    if not ok.any():
        return pat
    index = np.arange(len(pat))
    known = np.flatnonzero(np.isfinite(pat))
    if not known.size:
        return pat
    nearest = known[np.abs(index[:, None] - known[None, :]).argmin(axis=1)]
    filled = pat[nearest]
    # Там, где собственной оценки нет вовсе, ближайшая чужая — разумная замена.
    return filled


def _candidates(
    r_ns: np.ndarray, p_ns: np.ndarray, pat_ms: np.ndarray, window_ms: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Все кандидаты в пары: индексы R, индексы ФПГ и ошибка |PAT - PAT(t)|, мс."""
    r_idx: list[np.ndarray] = []
    p_idx: list[np.ndarray] = []
    err: list[np.ndarray] = []
    for i, (r, pat) in enumerate(zip(r_ns, pat_ms)):
        if not np.isfinite(pat):
            continue
        lo = np.searchsorted(p_ns, r + (pat - window_ms) * NS_PER_MS, side="left")
        hi = np.searchsorted(p_ns, r + (pat + window_ms) * NS_PER_MS, side="right")
        if hi <= lo:
            continue
        idx = np.arange(lo, hi)
        delay = (p_ns[idx] - r) / NS_PER_MS
        r_idx.append(np.full(idx.size, i))
        p_idx.append(idx)
        err.append(np.abs(delay - pat))
    if not r_idx:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0)
    return (
        np.concatenate(r_idx).astype(np.int64),
        np.concatenate(p_idx).astype(np.int64),
        np.concatenate(err),
    )


def _assign(r_ns, p_ns, pat_ms, window_ms):
    """Жадно разбирает кандидатов: один R и один удар ФПГ — не больше одной пары."""
    r_idx, p_idx, err = _candidates(r_ns, p_ns, pat_ms, window_ms)
    r_match = np.full(len(r_ns), -1, dtype=np.int64)
    p_match = np.full(len(p_ns), -1, dtype=np.int64)
    if r_idx.size:
        order = np.lexsort((err, p_idx, r_idx))
        # Сначала самые точные пары; конфликтующие остаются без пары.
        for k in order:
            i, j = r_idx[k], p_idx[k]
            if r_match[i] == -1 and p_match[j] == -1:
                r_match[i] = j
                p_match[j] = i
        _drop_crossings(r_match, p_match)
    return r_match, p_match


def _drop_crossings(r_match: np.ndarray, p_match: np.ndarray) -> None:
    """Убирает пересечения: порядок пар должен совпадать с порядком ударов."""
    last = -1
    for i in np.flatnonzero(r_match >= 0):
        j = r_match[i]
        if j <= last:
            r_match[i] = -1
            p_match[j] = -1
        else:
            last = j


def match_beats(
    ecg_ns,
    ppg_ns,
    *,
    config: PairConfig | None = None,
    pat_ms: np.ndarray | None = None,
) -> pd.DataFrame:
    """Сопоставляет удары ЭКГ и ФПГ.

    Возвращает таблицу: одна строка на каждый R-зубец и на каждый лишний удар
    ФПГ. Столбцы:

    ``r_peak_ns``   момент R-зубца, нс (NaN у лишнего удара);
    ``ppg_peak_ns`` момент удара ФПГ, нс (NaN у пропуска);
    ``pat_ms``      задержка ``ppg - r``, мс (NaN у пропуска и лишнего);
    ``status``      ``pair`` | ``miss`` | ``extra``;
    ``pat_median_ms`` обычная для этого времени задержка, мс;
    ``error_ms``    ``pat_ms - pat_median_ms``.

    Порядок строк — по времени. ``miss`` — браслет потерял удар,
    ``extra`` — браслет нашёл удар, которому нет пары на ЭКГ.
    """
    if config is None:
        raise ValueError(
            "Нужен PairConfig из v0.yaml: дефолтов в коде нет"
        )
    cfg = config
    r_ns = _as_ns(ecg_ns)
    p_ns = _as_ns(ppg_ns)

    if not len(r_ns):
        return _extra_only(p_ns, cfg)

    if pat_ms is None:
        pat_ms = sliding_pat_ms(
            r_ns,
            p_ns,
            window_s=cfg.pat_median_window_s,
            initial_window_ms=cfg.initial_window_ms,
            min_pat_ms=cfg.min_pat_ms,
            max_pat_ms=cfg.max_pat_ms,
            min_pat_samples=cfg.min_pat_samples,
        )
    else:
        pat_ms = np.asarray(pat_ms, dtype=float)
        if pat_ms.size != r_ns.size:
            raise ValueError("pat_ms должен совпадать по длине с ecg_ns")

    r_match, p_match = _assign(r_ns, p_ns, pat_ms, cfg.window_ms)

    rows = []
    for i, (r, pat) in enumerate(zip(r_ns, pat_ms)):
        j = r_match[i]
        if j >= 0:
            delay = (p_ns[j] - r) / NS_PER_MS
            rows.append(
                {
                    "r_peak_ns": int(r),
                    "ppg_peak_ns": int(p_ns[j]),
                    "pat_ms": float(delay),
                    "status": "pair",
                    "pat_median_ms": float(pat),
                    "error_ms": float(delay - pat),
                }
            )
        else:
            rows.append(
                {
                    "r_peak_ns": int(r),
                    "ppg_peak_ns": np.nan,
                    "pat_ms": np.nan,
                    "status": "miss",
                    "pat_median_ms": float(pat),
                    "error_ms": np.nan,
                }
            )
    for j, p in enumerate(p_ns):
        if p_match[j] < 0:
            rows.append(
                {
                    "r_peak_ns": np.nan,
                    "ppg_peak_ns": int(p),
                    "pat_ms": np.nan,
                    "status": "extra",
                    "pat_median_ms": np.nan,
                    "error_ms": np.nan,
                }
            )

    table = pd.DataFrame(rows)
    table = table.sort_values(
        ["r_peak_ns", "ppg_peak_ns"], na_position="last", kind="mergesort"
    ).reset_index(drop=True)
    # Наносекунды 1.7e18 в float64 теряют микросекунды: держим их целыми.
    for column in ("r_peak_ns", "ppg_peak_ns"):
        table[column] = table[column].astype("Int64")
    return table


def _extra_only(p_ns: np.ndarray, cfg: PairConfig) -> pd.DataFrame:
    """Все удары ФПГ — лишние, если ударов ЭКГ нет."""
    return pd.DataFrame(
        {
            "r_peak_ns": np.nan,
            "ppg_peak_ns": p_ns.astype(np.int64),
            "pat_ms": np.nan,
            "status": "extra",
            "pat_median_ms": np.nan,
            "error_ms": np.nan,
        }
    )
