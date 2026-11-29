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

import numpy as np
import pandas as pd

from analysis.common.ecg.detector import ecg_to_chunks

NS_PER_MS = 1_000_000

#: Согласие детекторов: удар надёжен, если оба нашли его в пределах ± мс.
DEFAULT_TOLERANCE_MS = 20

#: Правдоподобные границы RR для второго детектора, мс. Во сне пульс обычно
#: 40–100 уд/мин, то есть RR 600–1500 мс; границы взяты с запасом. Если медиана
#: RR участка вне них, детектор сорвался, и его мнение не используется.
#: Слишком широкие границы опасны: на шумном участке `p1_n03` `sleepecg` дал
#: 34 тыс. ударов с медианой 353 мс — формально правдоподобно, фактически мусор.
MIN_RR_MS = 450
MAX_RR_MS = 2000

#: На каком числе ударов проверяется правдоподобность ритма.
MIN_BEATS_FOR_CHECK = 20

#: Сколько пар нужно, чтобы оценить систематический сдвиг между детекторами.
MIN_PAIRS_FOR_SHIFT = 30

#: Ограничение на оцениваемый сдвиг, мс: больше — это уже не сдвиг точки, а сбой.
MAX_SHIFT_MS = 150

#: Шаг локальной оценки сдвига, с. Детектор может «перещёлкнуться» с вершины R на
#: начало QRS посреди ночи (`p1_n05`: 15193 удара со сдвигом −55 мс и 14152 со
#: сдвигом 0 мс). Одна медиана на ночь садится между двумя пиками и не описывает
#: ни один из них.
SHIFT_BLOCK_S = 300


def plausible_rhythm(peaks_ns, *, min_rr_ms=MIN_RR_MS, max_rr_ms=MAX_RR_MS) -> bool:
    """Похож ли ряд ударов на настоящий ритм.

    На шумном участке `sleepecg` может выдать вдвое больше ударов с медианой RR
    около 240 мс. Такому результату нельзя верить, и его мнение нельзя
    смешивать с основным детектором: иначе «надёжными» окажутся случайные удары.
    """
    peaks = np.asarray(peaks_ns, dtype=np.int64)
    if peaks.size < MIN_BEATS_FOR_CHECK:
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
        if check_rhythm and not plausible_rhythm(peaks):
            dropped += 1
            continue
        result.append(peaks)
    if not result:
        return np.empty(0, dtype=np.int64)
    return np.sort(np.concatenate(result))


def nearest_offsets_ms(first_ns, second_ns, *, max_ms: int = MAX_SHIFT_MS) -> np.ndarray:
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


def estimate_shift_ms(first_ns, second_ns, *, max_ms: int = MAX_SHIFT_MS) -> float:
    """Систематический сдвиг между детекторами, мс.

    Детекторы отмечают разные точки одного комплекса: основной ставит удар на
    вершину R, `sleepecg` — на начало QRS. На `p1_n05` сдвиг был −55 мс при
    точном совпадении числа ударов. Без выравнивания по этому сдвигу
    «подтверждёнными» оказывались бы 0–18 % вместо 100 %.
    """
    offsets = nearest_offsets_ms(first_ns, second_ns, max_ms=max_ms)
    if offsets.size < MIN_PAIRS_FOR_SHIFT:
        return np.nan
    return float(np.median(offsets))


def local_shift_ms(
    first_ns,
    second_ns,
    *,
    block_s: float = SHIFT_BLOCK_S,
    max_ms: int = MAX_SHIFT_MS,
) -> tuple[np.ndarray, np.ndarray]:
    """Локальный сдвиг по блокам времени: `(начало блока, сдвиг)`.

    Блок без достаточного числа пар наследует сдвиг соседнего блока: взять ноль
    там, где данных нет, означало бы объявить удары совпавшими без проверки.
    """
    first = np.asarray(first_ns, dtype=np.int64)
    second = np.asarray(second_ns, dtype=np.int64)
    if first.size == 0 or second.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0)

    block_ns = int(block_s * 1e9)
    start = int(first[0])
    stop = int(first[-1]) + 1
    starts = np.arange(start, stop, block_ns, dtype=np.int64)
    shifts = np.full(len(starts), np.nan)

    for k, lo in enumerate(starts):
        hi = lo + block_ns
        left = np.searchsorted(first, lo, side="left")
        right = np.searchsorted(first, hi, side="left")
        if right - left < MIN_PAIRS_FOR_SHIFT:
            continue
        shifts[k] = estimate_shift_ms(first[left:right], second, max_ms=max_ms)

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
    *,
    tolerance_ms: int = DEFAULT_TOLERANCE_MS,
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

    tolerance = tolerance_ms * NS_PER_MS
    if shift_ms is not None and np.isfinite(shift_ms):
        offsets = np.full(first.size, round(shift_ms * NS_PER_MS), dtype=np.int64)
    else:
        starts, shifts = local_shift_ms(first, second)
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
    *,
    tolerance_ms: int = DEFAULT_TOLERANCE_MS,
) -> np.ndarray:
    """Пометка «удару можно верить» для каждого удара основного детектора.

    Внимание: удары на участках, где второй детектор сорвался, считаются
    **неподтверждёнными**. Это честнее, чем считать их надёжными по молчанию:
    «нет данных» не превращается в «всё хорошо».
    """
    second = sleepecg_peaks_ns(ecg_data, gaps, fs_hz)
    return agree(r_peaks_ns, second, tolerance_ms=tolerance_ms)


def agreement_summary(first_ns, second_ns, *, tolerance_ms: int = DEFAULT_TOLERANCE_MS) -> dict:
    """Доля надёжных ударов и согласие двух детекторов.

    `share_reliable` — какая часть ударов основного детектора подтверждена.
    `coverage` — какая часть ударов второго детектора подтверждена обратно.
    `agreement` — A = 2·N_оба / (N1 + N2), как в документе метрик.
    `shift_ms` — систематический сдвиг между детекторами, который вычтен.
    """
    first = np.asarray(first_ns, dtype=np.int64)
    second = np.asarray(second_ns, dtype=np.int64)
    shift = estimate_shift_ms(first, second)
    confirmed = int(agree(first, second, tolerance_ms=tolerance_ms, shift_ms=shift).sum())
    back = int(agree(second, first, tolerance_ms=tolerance_ms, shift_ms=-shift if np.isfinite(shift) else None).sum())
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
