"""Предварительная общая маска: ECG присутствует AND PPG присутствует AND покой.

Не является оценкой качества формы ECG/PPG или точности синхронизации.
Временная сетка: целые секунды UTC; каждая строка описывает [start_ns, end_ns).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

NS = 1_000_000_000


def _seconds_bounds(*streams: dict) -> np.ndarray:
    """Полные секундные окна внутри перекрытия начала и конца потоков."""
    if any(len(s['t_ns']) == 0 for s in streams):
        return np.empty(0, dtype=np.int64)
    start = max(int(s['t_ns'][0]) for s in streams)
    end = min(int(s['t_ns'][-1]) for s in streams)
    first = (start + NS - 1) // NS  # следующая полная секунда
    last_exclusive = end // NS      # не включать незавершённую секунду
    return np.arange(first, last_exclusive, dtype=np.int64)


def signal_available(stream: dict, seconds: np.ndarray, min_coverage: float = 0.9) -> np.ndarray:
    """Оценка наличия отсчётов в КАЖДОЙ секунде (включая внутренние пропуски).

    Требуем минимум ceil(min_coverage * fs_hz) реальных отсчётов в секунду
    и отсутствие разрыва длиннее (1-min_coverage) секунды.
    Это не проверка формы сигнала и не восстановление пропусков.
    """
    if not 0 < min_coverage <= 1:
        raise ValueError('min_coverage должно быть в (0,1]')
    t = np.asarray(stream['t_ns'], dtype=np.int64)
    fs = float(stream['fs_hz'])
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError('fs_hz должно быть положительным')
    if len(t) > 1 and np.any(np.diff(t) <= 0):
        raise ValueError('t_ns должны строго возрастать')
    a = seconds * NS
    b = a + NS
    counts = np.searchsorted(t, b, side='left') - np.searchsorted(t, a, side='left')
    present = counts >= int(np.ceil(min_coverage * fs - 1e-10))

    # `gaps`: пары соседних существующих отсчётов, между которыми потеряны данные.
    # Отсекаем только внутренность пропуска, исключая номинальный шаг дискретизации.
    nominal_step_ns = NS / fs
    gap_max_ns = (1 - min_coverage) * NS
    gaps = stream.get('gaps')
    if gaps is not None and len(gaps):
        for row in gaps.itertuples(index=False):
            lo = int(row.start_ns + nominal_step_ns / 2)
            hi = int(row.end_ns - nominal_step_ns / 2)
            if hi <= lo:
                continue
            # Важна максимальная длительность перекрытия с конкретной секундой.
            i0 = max(0, int((lo // NS) - seconds[0])) if len(seconds) else 0
            i1 = min(len(seconds), int(((hi - 1) // NS) - seconds[0] + 1)) if len(seconds) else 0
            if i1 > i0:
                overlap = np.minimum(b[i0:i1], hi) - np.maximum(a[i0:i1], lo)
                present[i0:i1] &= overlap <= gap_max_ns
    return present


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.r_[False, np.asarray(mask, dtype=bool), False].astype(np.int8)
    dx = np.diff(x)
    return np.flatnonzero(dx == 1), np.flatnonzero(dx == -1)


def _merge_motion(mask: np.ndarray, merge_gap_s: int) -> np.ndarray:
    out = mask.copy()
    starts, ends = _runs(out)
    for left, right in zip(ends[:-1], starts[1:]):
        if right - left < merge_gap_s:  # строго короче порога
            out[left:right] = True
    return out


def _dilate(mask: np.ndarray, band_s: int) -> np.ndarray:
    out = np.zeros(len(mask), dtype=bool)
    starts, ends = _runs(mask)
    for left, right in zip(starts, ends):
        out[max(0, left - band_s):min(len(out), right + band_s)] = True
    return out


def gyro_motion(gyro: dict, seconds: np.ndarray, threshold_deg_s: float = 15.0,
                smoothing_s: float = 0.5, merge_gap_s: int = 2,
                guard_band_s: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Резервный расчёт по gyro Verity, если локальная разметка не передана.

    Не утверждается, что этот алгоритм тождественен локальной версии от 7 ноября.
    Возвращает (raw_motion, exclusion_with_guard) на секундной сетке.
    """
    cols = gyro['columns']
    xyz = np.asarray(gyro['values'][:, [cols.index(x) for x in ('x_mdps','y_mdps','z_mdps')]], dtype=np.float64) / 1000.0
    t = np.asarray(gyro['t_ns'], dtype=np.int64)
    if len(t) == 0:
        raise ValueError('Пустой поток гироскопа')
    if smoothing_s <= 0 or threshold_deg_s <= 0:
        raise ValueError('Порог и сглаживание должны быть положительными')
    # Оценка смещения нуля по относительно тихим 20% отсчётов (по расстоянию
    # до предварительной медианы). Это эвристика и требует валидации.
    center = np.median(xyz, axis=0)
    distances = np.linalg.norm(xyz - center, axis=1)
    quiet = distances <= np.quantile(distances, 0.2)
    bias = np.median(xyz[quiet], axis=0) if np.any(quiet) else center
    magnitude = np.linalg.norm(xyz - bias, axis=1)
    fs = float(gyro['fs_hz'])
    width = max(1, int(round(smoothing_s * fs)))
    # Одномерная скользящая средняя; на границах не добавляем фиктивные нули.
    from scipy.ndimage import uniform_filter1d
    smooth = uniform_filter1d(magnitude, size=width, mode='nearest')
    # Не сглаживаем *через* крупные пропуски (иначе соседние записи смешиваются).
    # Пометки пересечений пропусков в итоговой маске обрабатываются отдельно.
    sample_sec = t // NS
    is_hit = smooth >= threshold_deg_s
    out = np.zeros(len(seconds), dtype=bool)
    if len(seconds) and np.any(is_hit):
        idx = sample_sec[is_hit] - seconds[0]
        idx = idx[(idx >= 0) & (idx < len(seconds))]
        out[idx] = True
    out = _merge_motion(out, merge_gap_s)
    return out, _dilate(out, guard_band_s)


def load_motion_csv(path: str | Path, seconds: np.ndarray, guard_band_s: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Импорт локальных интервалов движения; CSV: start_ns,end_ns (UTC, полуинтервал).

    Интервалы считаются *сырыми* эпизодами, охранная зона строится здесь.
    """
    rows = pd.read_csv(path)
    if not {'start_ns', 'end_ns'}.issubset(rows.columns):
        raise ValueError('Нужны столбцы start_ns,end_ns в CSV')
    raw = np.zeros(len(seconds), dtype=bool)
    a, b = seconds * NS, (seconds + 1) * NS
    for row in rows.itertuples(index=False):
        lo, hi = int(row.start_ns), int(row.end_ns)
        if hi <= lo:
            raise ValueError('end_ns должен быть больше start_ns')
        raw |= (a < hi) & (b > lo)
    return raw, _dilate(raw, guard_band_s)


def mark_common(ecg: dict, ppg: dict, gyro: dict, *,
                motion_intervals_csv: str | Path | None = None,
                min_coverage: float = 0.9, min_rest_s: int = 0,
                threshold_deg_s: float = 15.0, smoothing_s: float = 0.5,
                merge_gap_s: int = 2, guard_band_s: int = 10) -> pd.DataFrame:
    """Создаёт маску без оценки качества ЭКГ/ФПГ и без определения окна сна."""
    if min_rest_s < 0:
        raise ValueError('min_rest_s не может быть отрицательным')
    seconds = _seconds_bounds(ecg, ppg, gyro)
    fields = ['start_ns','end_ns','ecg_present','ppg_present','gyro_present',
              'motion_raw','motion_or_guard','rest','both_present','candidate']
    if not len(seconds):
        return pd.DataFrame(columns=fields)
    ecg_ok = signal_available(ecg, seconds, min_coverage)
    ppg_ok = signal_available(ppg, seconds, min_coverage)
    gyro_ok = signal_available(gyro, seconds, min_coverage)
    if motion_intervals_csv is None:
        raw, blocked = gyro_motion(gyro, seconds, threshold_deg_s, smoothing_s, merge_gap_s, guard_band_s)
    else:
        raw, blocked = load_motion_csv(motion_intervals_csv, seconds, guard_band_s)
    # Неизвестность из-за отсутствия gyro запрещает делать вывод о покое.
    rest = (~blocked) & gyro_ok
    both = ecg_ok & ppg_ok
    candidate = both & rest
    if min_rest_s:
        for start, end in zip(*_runs(candidate)):
            if end - start < min_rest_s:
                candidate[start:end] = False
    return pd.DataFrame(dict(start_ns=seconds * NS, end_ns=(seconds + 1) * NS,
                             ecg_present=ecg_ok, ppg_present=ppg_ok, gyro_present=gyro_ok,
                             motion_raw=raw, motion_or_guard=blocked, rest=rest,
                             both_present=both, candidate=candidate))[fields]


def summarize(df: pd.DataFrame) -> dict:
    if df.empty:
        return {'seconds': 0, 'candidate_seconds': 0}
    return {'seconds': len(df), 'ecg_present_seconds': int(df.ecg_present.sum()),
            'ppg_present_seconds': int(df.ppg_present.sum()),
            'both_present_seconds': int(df.both_present.sum()),
            'rest_seconds': int(df.rest.sum()),
            'candidate_seconds': int(df.candidate.sum()),
            'candidate_share': float(df.candidate.mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description='Общая маска наличия ECG+PPG и покоя по Verity')
    parser.add_argument('--night', required=True, help='например, p1_n01')
    parser.add_argument('--out', required=True, help='CSV с пометками по секундам')
    parser.add_argument('--motion-csv', help='Сырые интервалы движения из вчерашнего локального кода')
    parser.add_argument('--min-rest-s', type=int, default=0,
                        help='0: не удалять короткие интервалы; 60: экспериментальная гипотеза')
    parser.add_argument('--min-coverage', type=float, default=0.9)
    args = parser.parse_args()
    from analysis.common.sync.sync import load_stream
    ecg = load_stream(args.night, 'H10', 'ecg')
    ppg = load_stream(args.night, 'Verity', 'ppg')
    gyro = load_stream(args.night, 'Verity', 'gyro')
    df = mark_common(ecg, ppg, gyro, motion_intervals_csv=args.motion_csv,
                     min_rest_s=args.min_rest_s, min_coverage=args.min_coverage)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print('Итог:', summarize(df))
    print('Сохранено:', output)


if __name__ == '__main__':
    main()
