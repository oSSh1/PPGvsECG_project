"""Маска задачи 1: где сравнение ФПГ с ЭКГ честно.

Маска одна для всех вариантов обработки ФПГ. Участок годится, только если
одновременно выполнено:

1. отмечен сон (дневник из `events.csv`);
2. нет движений (гироскоп и два акселерометра);
3. сигнал ФПГ хороший (общая маска качества, не зависящая от варианта);
4. сигнал ЭКГ хороший (качество `Excellent`);
5. рядом нет экстрасистолы: удары слева и справа от неё вырезаются.

Чужой код не меняется: маска собирается из результатов
`analysis.common.marking.common_mask.mark_common`,
`analysis.common.ecg.detector.ecg_detector` и
`analysis.common.ppg.run.ppg_quality_intervals`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NS = 1_000_000_000


@dataclass(frozen=True)
class MaskConfig:
    """Настройки маски. Значения берутся только из `v0.yaml`.

    Дефолтов нет: правило проекта — все пороги в одном файле настроек.
    """

    #: Сколько ударов до и после экстрасистолы вырезать.
    ectopic_margin_beats: int
    #: Короткий RR: короче этой доли медианы.
    short_rr_factor: float
    #: Компенсаторная пауза: длиннее этой доли медианы.
    pause_rr_factor: float
    #: Во сколько раз RR должен превысить медиану, чтобы считаться разрывом.
    max_rr_factor: float

    @classmethod
    def from_config(cls, cfg: dict | None = None) -> MaskConfig:
        """Собирает настройки из раздела `mask` файла `v0.yaml`."""
        if not cfg:
            raise KeyError(
                "В v0.yaml нет раздела mask: пороги экстрасистол обязательны"
            )
        required = (
            "ectopic_margin_beats",
            "short_rr_factor",
            "pause_rr_factor",
            "max_rr_factor",
        )
        missing = [key for key in required if cfg.get(key) is None]
        if missing:
            raise KeyError(f"В разделе mask нет полей: {missing}")
        return cls(
            ectopic_margin_beats=int(cfg["ectopic_margin_beats"]),
            short_rr_factor=float(cfg["short_rr_factor"]),
            pause_rr_factor=float(cfg["pause_rr_factor"]),
            max_rr_factor=float(cfg["max_rr_factor"]),
        )


def intervals_to_seconds_mask(
    intervals: pd.DataFrame,
    start_ns: int,
    end_ns: int,
) -> np.ndarray:
    """Посекундная маска `[start_ns, end_ns)` по таблице интервалов.

    `True` — секунда попала хотя бы в один интервал. Пустая таблица даёт все
    `False`: «нет данных» не превращается в «всё хорошо».
    """
    count = max(0, int(np.ceil((end_ns - start_ns) / NS)))
    mask = np.zeros(count, dtype=bool)
    if intervals is None or len(intervals) == 0 or count == 0:
        return mask
    starts = np.asarray(intervals["start_ns"], dtype=np.int64)
    ends = np.asarray(intervals["end_ns"], dtype=np.int64)
    base = start_ns
    lo = np.clip((starts - base) // NS, 0, count).astype(np.int64)
    hi = np.clip(-((base - ends) // NS), 0, count).astype(np.int64)
    # hi — номер секунды после последней; полуоткрытый интервал.
    for a, b in zip(lo, hi):
        if b > a:
            mask[a:b] = True
    return mask


def ectopic_beat_indices(
    r_peaks_ns: np.ndarray,
    normality_rr: np.ndarray,
    *,
    tolerance: float = 0.3,
    min_rr: int = 1,
    short_factor: float,
    pause_factor: float,
) -> np.ndarray:
    """Индексы ударов, которые являются экстрасистолами.

    Используются два независимых признака:

    1. **Метка ЭКГ.** `normality_RR` из `detector.py` помечает RR-интервал,
       заканчивающийся на ударе `i`, как подозрительный (Kubios `ectopic` или
       `longshort`). Такой удар вырезается.
    2. **Форма RR.** Классическая пара «короткий интервал + компенсаторная
       пауза»: `RR[i] < short_factor·медиана` и `RR[i+1] > pause_factor·медиана`.
       Тогда преждевременным является удар `i+1`.

    Второй признак нужен потому, что Kubios помечает и артефакты, а не только
    экстрасистолы; обратное тоже верно — часть настоящих экстрасистол он
    пропускает. Объединение двух признаков никого не «лечит», только расширяет
    вырезаемые окна.

    `min_rr` сохранён для совместимости и не используется.
    """
    r = np.asarray(r_peaks_ns, dtype=np.int64)
    flags = np.asarray(normality_rr, dtype=int)
    if r.size < 3 or flags.size != r.size:
        return np.empty(0, dtype=np.int64)

    marked = set(np.flatnonzero(flags == 0).tolist())

    rr = np.diff(r) / 1e6
    median = float(np.median(rr))
    if median > 0:
        # Границы включаются: ровно на 20 % короче — уже повод вырезать.
        short = rr[:-1] <= short_factor * median
        pause = rr[1:] >= pause_factor * median
        marked.update((np.flatnonzero(short & pause) + 1).tolist())

    return np.array(sorted(marked), dtype=np.int64)


def ectopic_intervals(
    r_peaks_ns: np.ndarray,
    ectopic: np.ndarray,
    margin_beats: int,
    *,
    max_rr_factor: float,
) -> pd.DataFrame:
    """Временные окна ударов, которые надо вырезать вокруг экстрасистол.

    Окно накрывает саму экстрасистолу и `margin_beats` ударов слева и справа.
    Расширение останавливается на разрыве детекции: если соседний RR больше
    `max_rr_factor` медианного, это пропуск сигнала, а не соседний удар.
    Иначе окно вокруг одной экстрасистолы накрыло бы весь разрыв.
    """
    r = np.asarray(r_peaks_ns, dtype=np.int64)
    if r.size < 3:
        return pd.DataFrame(columns=["start_ns", "end_ns"], dtype=np.int64)
    rr = np.diff(r)
    median_rr = float(np.median(rr))
    limit = max_rr_factor * median_rr if median_rr > 0 else np.inf

    rows = []
    for i in np.asarray(ectopic, dtype=np.int64):
        if i < 0 or i >= len(r):
            continue
        lo = i
        steps = 0
        while lo > 0 and steps < margin_beats and rr[lo - 1] <= limit:
            lo -= 1
            steps += 1
        hi = i
        steps = 0
        while hi < len(r) - 1 and steps < margin_beats and rr[hi] <= limit:
            hi += 1
            steps += 1
        rows.append({"start_ns": int(r[lo]), "end_ns": int(r[hi])})
    if not rows:
        return pd.DataFrame(columns=["start_ns", "end_ns"], dtype=np.int64)
    return pd.DataFrame(rows).sort_values("start_ns").reset_index(drop=True)


def build_mask(
    *,
    common_mask: pd.DataFrame,
    ecg_quality_gaps: pd.DataFrame,
    ppg_quality_gaps: pd.DataFrame,
    r_peaks_ns: np.ndarray,
    normality_rr: np.ndarray,
    cfg: MaskConfig | None = None,
) -> pd.DataFrame:
    """Посекундная маска задачи 1 по результатам чужих модулей.

    Возвращает таблицу со столбцами `start_ns`, `end_ns` и булевыми масками:
    `sleep`, `rest`, `ecg_ok`, `ppg_ok`, `no_ectopic`, `candidate`.

    `candidate` — итог: пересечение всех условий. `False` у секунды означает
    «сравнивать нельзя», а не «плохо».
    """
    if cfg is None:
        raise ValueError("Нужен MaskConfig из v0.yaml: дефолтов в коде нет")
    if common_mask is None or len(common_mask) == 0:
        raise ValueError("Нужна посекундная общая маска: пустая таблица")
    required = {"start_ns", "end_ns", "sleep_window", "motion_rest_final"}
    missing = required - set(common_mask.columns)
    if missing:
        raise KeyError(f"В общей маске нет столбцов: {sorted(missing)}")

    frame = common_mask[["start_ns", "end_ns"]].copy()
    start_ns = int(frame["start_ns"].iloc[0])
    end_ns = int(frame["end_ns"].iloc[-1])

    sleep = frame["start_ns"].gt(0).to_numpy() & common_mask["sleep_window"].to_numpy(bool)
    rest = common_mask["motion_rest_final"].to_numpy(bool)

    bad_ecg = intervals_to_seconds_mask(ecg_quality_gaps, start_ns, end_ns)
    bad_ppg = intervals_to_seconds_mask(ppg_quality_gaps, start_ns, end_ns)
    if bad_ecg.size != len(frame) or bad_ppg.size != len(frame):
        raise ValueError("Общая маска и интервалы качества не совпадают по длине")

    ectopic = ectopic_beat_indices(
        r_peaks_ns,
        normality_rr,
        short_factor=cfg.short_rr_factor,
        pause_factor=cfg.pause_rr_factor,
    )
    ectopic_ns = ectopic_intervals(
        r_peaks_ns,
        ectopic,
        cfg.ectopic_margin_beats,
        max_rr_factor=cfg.max_rr_factor,
    )
    bad_ectopic = intervals_to_seconds_mask(ectopic_ns, start_ns, end_ns)

    result = pd.DataFrame(
        {
            "start_ns": frame["start_ns"].to_numpy(np.int64),
            "end_ns": frame["end_ns"].to_numpy(np.int64),
            "sleep": sleep,
            "rest": rest,
            "ecg_ok": ~bad_ecg,
            "ppg_ok": ~bad_ppg,
            "no_ectopic": ~bad_ectopic,
        }
    )
    result["candidate"] = result[
        ["sleep", "rest", "ecg_ok", "ppg_ok", "no_ectopic"]
    ].all(axis=1)
    return result


def mask_to_intervals(
    mask: pd.DataFrame,
    column: str = "candidate",
    *,
    merge_gap_s: float = 0.0,
) -> pd.DataFrame:
    """Сжимает посекундную маску в полуоткрытые интервалы `[start, end)`.

    `merge_gap_s` склеивает интервалы, между которыми не больше стольких секунд
    «плохого» сигнала. Это важно для окон: качество ЭКГ считается окнами 10 с,
    качество ФПГ — 16 с, их границы не совпадают, и пересечение рассыпается на
    куски по 16 с с разрывами в 1 с. Пять минут из таких кусков не собрать,
    хотя сигнал на самом деле хороший.
    """
    if mask is None or len(mask) == 0:
        return pd.DataFrame(columns=["start_ns", "end_ns", "duration_s"])
    values = mask[column].to_numpy(bool)
    starts = mask["start_ns"].to_numpy(np.int64)
    ends = mask["end_ns"].to_numpy(np.int64)
    if len(values) == 0:
        return pd.DataFrame(columns=["start_ns", "end_ns", "duration_s"])

    # Границы — смена значения или разрыв в секундной сетке.
    breaks = np.flatnonzero(
        (values[1:] != values[:-1]) | (starts[1:] != ends[:-1])
    ) + 1
    seg_starts = np.r_[0, breaks]
    seg_stops = np.r_[breaks, len(values)]
    rows = [
        {
            "start_ns": int(starts[a]),
            "end_ns": int(ends[b - 1]),
            "duration_s": (int(ends[b - 1]) - int(starts[a])) / NS,
            "value": bool(values[a]),
        }
        for a, b in zip(seg_starts, seg_stops)
    ]
    table = pd.DataFrame(rows)
    good = table.loc[table["value"], ["start_ns", "end_ns"]].reset_index(drop=True)
    if merge_gap_s > 0 and len(good) > 1:
        good = _merge_close(good, merge_gap_s)
    good["duration_s"] = (good["end_ns"] - good["start_ns"]) / NS
    return good[["start_ns", "end_ns", "duration_s"]]


def _merge_close(intervals: pd.DataFrame, merge_gap_s: float) -> pd.DataFrame:
    """Склеивает интервалы с промежутком не больше `merge_gap_s`."""
    gap_ns = round(merge_gap_s * NS)
    starts = intervals["start_ns"].to_numpy(np.int64)
    ends = intervals["end_ns"].to_numpy(np.int64)
    out_start = [int(starts[0])]
    out_end = [int(ends[0])]
    for start, end in zip(starts[1:], ends[1:]):
        if int(start) - out_end[-1] <= gap_ns:
            out_end[-1] = max(out_end[-1], int(end))
        else:
            out_start.append(int(start))
            out_end.append(int(end))
    return pd.DataFrame({"start_ns": out_start, "end_ns": out_end})


def summarize(mask: pd.DataFrame, r_peaks_ns: np.ndarray) -> dict:
    """Короткая сводка: сколько секунд и какая доля попала в маску."""
    if mask is None or len(mask) == 0:
        return {"seconds": 0, "candidate_seconds": 0, "candidate_share": 0.0, "beats": 0}
    r = np.asarray(r_peaks_ns, dtype=np.int64)
    inside = 0
    if r.size:
        starts = mask["start_ns"].to_numpy(np.int64)
        keep = mask["candidate"].to_numpy(bool)
        # Двоичный поиск: секунда для каждого удара.
        index = np.searchsorted(starts, r, side="right") - 1
        valid = (index >= 0) & (index < len(starts))
        inside = int(keep[index[valid]].sum())
    return {
        "seconds": len(mask),
        "candidate_seconds": int(mask["candidate"].sum()),
        "candidate_share": float(mask["candidate"].mean()),
        "beats": int(r.size),
        "beats_inside": inside,
    }
