"""Второе мнение по ударам ЭКГ: детектор `sleepecg`.

Модуль исследователя 4, временная мера. По постановке второй детектор должен
жить в `analysis/common/ecg/detector.py` (зона исследователя 2) и отдавать
пометку «удару можно верить». Пока этого поля нет, мы считаем независимую
проверку сами, не меняя чужой модуль: удары основного детектора сравниваются с
ударами `sleepecg`, и удар считается надёжным, если оба нашли его в пределах
`tolerance_ms`.

Когда исследователь 2 добавит `sleepecg` в `detector.py`, этот модуль можно
удалить и брать флаг оттуда.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from analysis.common.ecg.detector import ecg_to_chunks

NS_PER_MS = 1_000_000

@dataclass(frozen=True)
class ReliabilityConfig:
    """Настройки второго детектора ЭКГ. Только из `v0.yaml`.

    Дефолтов нет: правило проекта — все пороги в одном файле настроек.
    """

    tolerance_ms: int
    min_rr_ms: int
    max_rr_ms: int
    min_beats: int
    min_pairs: int
    max_shift_ms: int
    shift_block_s: float

    @classmethod
    def from_config(cls, ecg: dict) -> ReliabilityConfig:
        """Собирает настройки из раздела `ecg` файла `v0.yaml`."""
        if not ecg:
            raise KeyError("В v0.yaml нет раздела ecg")
        required = (
            "detector_agreement_ms",
            "second_detector_min_rr_ms",
            "second_detector_max_rr_ms",
            "second_detector_min_beats",
            "second_detector_min_pairs",
            "second_detector_max_shift_ms",
            "second_detector_shift_block_s",
        )
        missing = [key for key in required if ecg.get(key) is None]
        if missing:
            raise KeyError(f"В разделе ecg нет полей: {missing}")
        return cls(
            tolerance_ms=int(ecg["detector_agreement_ms"]),
            min_rr_ms=int(ecg["second_detector_min_rr_ms"]),
            max_rr_ms=int(ecg["second_detector_max_rr_ms"]),
            min_beats=int(ecg["second_detector_min_beats"]),
            min_pairs=int(ecg["second_detector_min_pairs"]),
            max_shift_ms=int(ecg["second_detector_max_shift_ms"]),
            shift_block_s=float(ecg["second_detector_shift_block_s"]),
        )


def plausible_rhythm(peaks_ns, *, min_rr_ms: int, max_rr_ms: int, min_beats: int) -> bool:
    """Похож ли ряд ударов на настоящий ритм.

    На шумном участке `sleepecg` может выдать вдвое больше ударов с медианой RR
    около 240 мс. Такому результату нельзя верить, и его мнение нельзя
    смешивать с основным детектором: иначе «надёжными» окажутся случайные удары.
    """
    peaks = np.asarray(peaks_ns, dtype=np.int64)
    if peaks.size < min_beats:
        return False
    rr = np.diff(peaks) / NS_PER_MS
    if rr.size == 0:
        return False
    median = float(np.median(rr))
    return min_rr_ms <= median <= max_rr_ms


def sleepecg_peaks_ns(
    ecg_data: pd.DataFrame,
    gaps: pd.DataFrame,
    fs_hz: float,
    cfg: ReliabilityConfig,
    *,
    check_rhythm: bool = True,
) -> np.ndarray:
    """Удары по `sleepecg` на общей шкале времени, нс.

    Сигнал режется по разрывам `load_stream` так же, как в основном детекторе:
    детектор не должен видеть соседние отсчёты через участок без данных.
    Участки с неправдоподобным ритмом по умолчанию отбрасываются: на шуме
    `sleepecg` срывается и выдаёт удары с медианой RR около 240 мс.
    """
    import sleepecg

    chunks = ecg_to_chunks(ecg_data, gaps)
    result = []
    dropped = 0
    for values, t_ns in zip(chunks["values"], chunks["t_ns"]):
        if len(values) < 2:
            continue
        indices = sleepecg.detect_heartbeats(
            np.asarray(values, dtype=float), fs=fs_hz
        )
        indices = np.asarray(indices, dtype=np.int64)
        indices = indices[(indices >= 0) & (indices < len(t_ns))]
        peaks = np.asarray(t_ns, dtype=np.int64)[indices]
        if check_rhythm and not plausible_rhythm(
            peaks,
            min_rr_ms=cfg.min_rr_ms,
            max_rr_ms=cfg.max_rr_ms,
            min_beats=cfg.min_beats,
        ):
            dropped += 1
            continue
        result.append(peaks)
    if not result:
        return np.empty(0, dtype=np.int64)
    return np.sort(np.concatenate(result))


def nearest_offsets_ms(first_ns, second_ns, *, max_ms: int) -> np.ndarray:
    """Для каждого удара `first_ns` — смещение до ближайшего удара `second_ns`, мс.

    Только пары в пределах `max_ms`: остальное — не «сдвиг точки», а промах.
    """
    first = np.asarray(first_ns, dtype=np.int64)
    second = np.asarray(second_ns, dtype=np.int64)
    if first.size == 0 or second.size == 0:
        return np.empty(0)
    pos = np.searchsorted(second, first)
    pos = np.clip(pos, 0, second.size - 1)
    left = second[np.maximum(pos - 1, 0)]
    right = second[pos]
    near = np.where(np.abs(first - left) <= np.abs(right - first), left, right)
    offset = (near - first) / NS_PER_MS
    return offset[np.abs(offset) <= max_ms]


def estimate_shift_ms(first_ns, second_ns, *, max_ms: int, min_pairs: int) -> float:
    """Систематический сдвиг между детекторами, мс.

    Детекторы отмечают разные точки одного комплекса: основной ставит удар на
    вершину R, `sleepecg` — на начало QRS. На `p1_n05` сдвиг был −55 мс при
    точном совпадении числа ударов. Без выравнивания по этому сдвигу
    «подтверждёнными» оказывались бы 0–18 % вместо 100 %.
    """
    offsets = nearest_offsets_ms(first_ns, second_ns, max_ms=max_ms)
    if offsets.size < min_pairs:
        return np.nan
    return float(np.median(offsets))


def local_shift_ms(
    first_ns,
    second_ns,
    cfg: ReliabilityConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Локальный сдвиг по блокам времени: `(начало блока, сдвиг)`.

    Блок без достаточного числа пар наследует сдвиг соседнего блока: взять ноль
    там, где данных нет, означало бы объявить удары совпавшими без проверки.
    """
    first = np.asarray(first_ns, dtype=np.int64)
    second = np.asarray(second_ns, dtype=np.int64)
    if first.size == 0 or second.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0)

    block_ns = int(cfg.shift_block_s * 1e9)
    start = int(first[0])
    stop = int(first[-1]) + 1
    starts = np.arange(start, stop, block_ns, dtype=np.int64)
    shifts = np.full(len(starts), np.nan)

    for k, lo in enumerate(starts):
        hi = lo + block_ns
        left = np.searchsorted(first, lo, side="left")
        right = np.searchsorted(first, hi, side="left")
        if right - left < cfg.min_pairs:
            continue
        shifts[k] = estimate_shift_ms(
            first[left:right], second, max_ms=cfg.max_shift_ms, min_pairs=cfg.min_pairs
        )

    # Пропуски заполняются ближайшим известным сдвигом.
    known = np.flatnonzero(np.isfinite(shifts))
    if not known.size:
        return starts, np.zeros(len(starts))
    position = np.arange(len(starts))
    nearest = known[np.abs(position[:, None] - known[None, :]).argmin(axis=1)]
    return starts, shifts[nearest]


def agree(
    first_ns,
    second_ns,
    cfg: ReliabilityConfig,
    *,
    shift_ms: float | None = None,
) -> np.ndarray:
    """Для каждого удара `first_ns`: нашёл ли его `second_ns` в пределах допуска.

    Если `shift_ms` задан, используется один сдвиг на все удары. Если нет —
    сдвиг оценивается локально по блокам времени: детектор может перещёлкнуться
    с одной точки комплекса на другую посреди ночи.
    """
    first = np.asarray(first_ns, dtype=np.int64)
    second = np.asarray(second_ns, dtype=np.int64)
    if first.size == 0:
        return np.zeros(0, dtype=bool)
    if second.size == 0:
        return np.zeros(first.size, dtype=bool)

    tolerance = cfg.tolerance_ms * NS_PER_MS
    if shift_ms is not None and np.isfinite(shift_ms):
        offsets = np.full(first.size, round(shift_ms * NS_PER_MS), dtype=np.int64)
    else:
        starts, shifts = local_shift_ms(first, second, cfg)
        if not len(starts):
            offsets = np.zeros(first.size, dtype=np.int64)
        else:
            index = np.searchsorted(starts, first, side="right") - 1
            index = np.clip(index, 0, len(starts) - 1)
            offsets = np.rint(shifts[index] * NS_PER_MS).astype(np.int64)

    expected = first + offsets
    right = np.searchsorted(second, expected + tolerance, side="right")
    left = np.searchsorted(second, expected - tolerance, side="left")
    return right > left


def reliable_beats(
    ecg_data: pd.DataFrame,
    gaps: pd.DataFrame,
    fs_hz: float,
    r_peaks_ns,
    cfg: ReliabilityConfig,
) -> np.ndarray:
    """Пометка «удару можно верить» для каждого удара основного детектора.

    Внимание: удары на участках, где второй детектор сорвался, считаются
    **неподтверждёнными**. Это честнее, чем считать их надёжными по молчанию:
    «нет данных» не превращается в «всё хорошо».
    """
    second = sleepecg_peaks_ns(ecg_data, gaps, fs_hz, cfg)
    return agree(r_peaks_ns, second, cfg)


def agreement_summary(first_ns, second_ns, cfg: ReliabilityConfig) -> dict:
    """Доля надёжных ударов и согласие двух детекторов.

    `share_reliable` — какая часть ударов основного детектора подтверждена.
    `coverage` — какая часть ударов второго детектора подтверждена обратно.
    `agreement` — A = 2·N_оба / (N1 + N2), как в документе метрик.
    `shift_ms` — систематический сдвиг между детекторами, который вычтен.
    """
    first = np.asarray(first_ns, dtype=np.int64)
    second = np.asarray(second_ns, dtype=np.int64)
    shift = estimate_shift_ms(first, second, max_ms=cfg.max_shift_ms, min_pairs=cfg.min_pairs)
    confirmed = int(agree(first, second, cfg, shift_ms=shift).sum())
    back = int(
        agree(second, first, cfg, shift_ms=-shift if np.isfinite(shift) else None).sum()
    )
    return {
        "first": int(first.size),
        "second": int(second.size),
        "confirmed": confirmed,
        "share_reliable": confirmed / first.size if first.size else np.nan,
        "coverage": back / second.size if second.size else np.nan,
        "agreement": 2 * confirmed / (len(first) + len(second))
        if (len(first) + len(second))
        else np.nan,
        "shift_ms": shift,
    }
