"""Предварительная общая маска: ECG присутствует AND PPG присутствует AND покой.

Не является оценкой качества формы ECG/PPG или точности синхронизации.
Временная сетка: целые секунды UTC; каждая строка описывает [start_ns, end_ns).
"""
from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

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



def movement_debug_stages(raw_motion: np.ndarray, *, merge_gap_s: int = 10,
                          isolated_max_s: int = 3, isolated_pad_s: int = 5
                          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Три отдельные стадии обработки общей посекундной маски движения.

    3: заполнить зелёные разрывы строго короче 10 с.
    4: расширить на ±5 с красные серии строго короче 3 с,
       которые ОСТАЛИСЬ после первой склейки.
    5: ещё раз заполнить зелёные разрывы строго короче 10 с.
    Вход НЕ должен содержать старую защитную область ±10 с.
    """
    if merge_gap_s < 0 or isolated_max_s <= 0 or isolated_pad_s < 0:
        raise ValueError('Неверные параметры обработки движения')
    raw = np.asarray(raw_motion, dtype=bool)
    step3 = _merge_motion(raw, merge_gap_s)
    step4 = step3.copy()
    starts, ends = _runs(step3)
    for start, end in zip(starts, ends):
        if end - start < isolated_max_s:
            step4[max(0, start-isolated_pad_s):min(len(raw), end+isolated_pad_s)] = True
    step5 = _merge_motion(step4, merge_gap_s)
    return step3, step4, step5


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


def accelerometer_motion(acc: dict, seconds: np.ndarray, *,
                         dynamic_threshold_mg: float = 120.0,
                         tilt_threshold_deg: float = 12.0,
                         baseline_s: float = 2.0,
                         merge_gap_s: int = 2,
                         guard_band_s: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Движение по акселерометру (Verity либо H10), без использования ECG/PPG.

    Изменение ускорения относительно локального среднего (динамика, mg) и
    изменение направления локального среднего за соседние секунды (градусы).
    Возвращает сырую посекундную маску, защищённую маску, RMS mg, угол deg.
    Пороги — стартовые гипотезы, а НЕ валидированные границы артефактов.
    """
    from scipy.ndimage import uniform_filter1d
    if dynamic_threshold_mg <= 0 or tilt_threshold_deg <= 0 or baseline_s <= 0:
        raise ValueError('Пороги и окно акселерометра должны быть положительны')
    t = np.asarray(acc['t_ns'], dtype=np.int64)
    if len(t) > 1 and np.any(np.diff(t) <= 0):
        raise ValueError('У акселерометра t_ns должны строго возрастать')
    n = len(seconds)
    empty = np.zeros(n, dtype=bool)
    nan = np.full(n, np.nan, dtype=float)
    if n == 0 or len(t) == 0:
        return empty, empty.copy(), nan, nan.copy()
    cols = list(acc['columns'])
    xyz = np.asarray(acc['values'][:, [cols.index(c) for c in ('x_mg','y_mg','z_mg')]], dtype=np.float64)
    fs = float(acc['fs_hz'])
    width = max(1, round(baseline_s * fs))
    # Фильтруем фрагменты отдельно: через разрыв во времени нельзя
    # протягивать гравитационный фон с одного края записи на другой.
    slow = np.empty_like(xyz)
    breaks = np.flatnonzero(np.diff(t) > 2.5 * NS / fs) + 1
    edges = np.r_[0, breaks, len(t)]
    for lo, hi in zip(edges[:-1], edges[1:]):
        slow[lo:hi] = uniform_filter1d(xyz[lo:hi], size=width, axis=0, mode='nearest')
    dynamic_sq = np.sum((xyz - slow)**2, axis=1)
    idx = t // NS - seconds[0]
    inside = (idx >= 0) & (idx < n)
    counts = np.bincount(idx[inside], minlength=n)
    sum_sq = np.bincount(idx[inside], weights=dynamic_sq[inside], minlength=n)
    rms = np.full(n, np.nan)
    np.divide(sum_sq, counts, out=rms, where=counts > 0)
    np.sqrt(rms, out=rms)
    # Низкочастотная ориентация оценивается по средним XYZ внутри секунды.
    means = np.full((n,3), np.nan)
    for axis in range(3):
        sums = np.bincount(idx[inside], weights=slow[inside, axis], minlength=n)
        np.divide(sums, counts, out=means[:,axis], where=counts > 0)
    norm = np.linalg.norm(means, axis=1)
    unit = np.full_like(means, np.nan)
    np.divide(means, norm[:,None], out=unit, where=(norm[:,None] > 1))
    angle = np.full(n, np.nan)
    if n > 1:
        dots = np.sum(unit[1:] * unit[:-1], axis=1)
        good = np.isfinite(dots)
        angle[1:] = np.where(good, np.degrees(np.arccos(np.clip(dots, -1, 1))), np.nan)
    hit = ((rms >= dynamic_threshold_mg) | (angle >= tilt_threshold_deg))
    hit &= np.isfinite(rms)
    raw = _merge_motion(hit, merge_gap_s)
    return raw, _dilate(raw, guard_band_s), rms, angle


def load_motion_csv(path: str | Path, seconds: np.ndarray, guard_band_s: int = 10,
                    already_guarded: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Читает интервалы Полины или CSV с одними интервалами движения.

    Формат Полины: night,start_ns,end_ns,label,... с метками
    «движение» и «спокойствие»; интервалы должны быть смежными.
    Если столбца label нет, все строки считаются движением, а
    отсутствие строк за пределами размеченной области — неизвестным.
    Возвращает (motion, excluded, labels_known).

    По умолчанию считаем, что защитная зона уже включена во входные
    метки (как в визуализации Полины). Не расширяем их второй раз.
    """
    rows = pd.read_csv(path)
    if not {'start_ns', 'end_ns'}.issubset(rows.columns):
        raise ValueError('В CSV нужны столбцы start_ns,end_ns')
    if rows.empty:
        raise ValueError('Пустая таблица интервалов')
    rows = rows.sort_values('start_ns', kind='stable').reset_index(drop=True)
    starts = pd.to_numeric(rows.start_ns, errors='raise').to_numpy(dtype=np.int64)
    ends = pd.to_numeric(rows.end_ns, errors='raise').to_numpy(dtype=np.int64)
    if np.any(ends <= starts) or np.any(starts[1:] < ends[:-1]):
        raise ValueError('Интервалы пересекаются либо имеют неверные границы')
    labeled = 'label' in rows.columns
    if labeled:
        labels = rows.label.astype(str).str.strip().str.casefold()
        valid = {'движение', 'спокойствие'}
        if not set(labels).issubset(valid):
            raise ValueError(f'Неизвестные метки: {set(labels)-valid}')
        is_motion = (labels == 'движение').to_numpy()
    else:
        is_motion = np.ones(len(rows), dtype=bool)

    a = seconds * NS
    b = a + NS
    raw = np.zeros(len(seconds), dtype=bool)
    known = np.zeros(len(seconds), dtype=bool)
    if not len(seconds):
        return raw, raw.copy(), known

    # Полное секундное окно должно быть покрыто метками. Соседние интервалы
    # с разными метками могут делить секунду: это не «неизвестный» участок.
    if labeled:
        # Валидация покрытия: точки на концах размеченной цепочки,
        # внутренние разрывы тоже обрабатываются как неизвестные.
        chain_starts = [starts[0]]
        chain_ends = []
        for i in range(1, len(starts)):
            if starts[i] != ends[i-1]:
                chain_ends.append(ends[i-1])
                chain_starts.append(starts[i])
        chain_ends.append(ends[-1])
        for lo, hi in zip(chain_starts, chain_ends):
            known |= (a >= lo) & (b <= hi)
    else:
        # Без меток покоя нельзя утверждать, что все другие времена спокойны.
        # Поэтому «motion-only» требует полной области наблюдения отдельно.
        raise ValueError('Для общей маски нужен CSV с label=движение/спокойствие')

    for lo, hi, motion in zip(starts, ends, is_motion):
        if motion:
            raw |= (a < hi) & (b > lo)
    blocked = raw.copy() if already_guarded else _dilate(raw, guard_band_s)
    return raw, blocked, known


def load_motion_points_csv(path: str | Path, seconds: np.ndarray, gyro: dict, *,
                           guard_band_s: int = 0, already_guarded: bool = True
                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Метки по каждому отсчёту: t_ns (Unix ns), motion (0/1).

    Returns (raw_motion, excluded, labels_known) on the common one-second grid.
    Missing labels stay unknown, NOT assumed to be rest.
    `already_guarded=True` means `motion` already includes the ±10s margin.
    """
    rows = pd.read_csv(path)
    if not {'t_ns', 'motion'}.issubset(rows.columns):
        raise ValueError('Для поточечной разметки нужны t_ns (Unix ns), motion (0/1)')
    if rows.empty:
        raise ValueError('CSV разметки пуст')
    t = pd.to_numeric(rows['t_ns'], errors='raise').to_numpy(dtype=np.int64)
    m = pd.to_numeric(rows['motion'], errors='raise').to_numpy()
    if not np.all(np.isin(m, [0, 1])):
        raise ValueError('motion должен содержать только 0 или 1')
    if len(t)>1 and np.any(np.diff(t)<=0):
        raise ValueError('t_ns должен строго возрастать без дубликатов')
    secs = t // NS
    indices = secs - seconds[0] if len(seconds) else np.empty(0, dtype=np.int64)
    valid = (indices >= 0) & (indices < len(seconds))
    counts = np.bincount(indices[valid], minlength=len(seconds))
    expected = np.searchsorted(gyro['t_ns'], (seconds + 1)*NS) - np.searchsorted(gyro['t_ns'], seconds*NS)
    # At least 90% of gyro samples have a corresponding motion label.
    known = (counts >= np.ceil(0.9 * expected)) & (expected > 0)
    raw = np.zeros(len(seconds), dtype=bool)
    hit = valid & (m.astype(bool))
    if np.any(hit):
        raw[np.unique(indices[hit])] = True
    excluded = raw.copy() if already_guarded else _dilate(raw, guard_band_s)
    return raw, excluded, known



def load_sleep_window_csv(path: str | Path | pd.DataFrame, seconds: np.ndarray) -> np.ndarray:
    """Маска периодов сна по отметкам «Сон» и «Подъём» из events.csv.

    Метки по времени переключают состояние: «Сон» включает окно, «Подъём»
    выключает. Повторная одинаковая метка состояние не меняет. Если первая
    метка — «Подъём», запись до неё считается сном; если «Сон» — не считается.
    Одиночная отметка «Сон» открывает окно до конца записи, а одиночная
    отметка «Подъём» закрывает окно, открытое с начала записи.
    При отсутствии обеих отметок окно не ограничено.
    Наличие других записей в дневнике не меняет границ сна.
    True означает только попадание в дневниковое окно, не доказанный сон.
    """
    events = (path.copy() if isinstance(path, pd.DataFrame) else
              pd.read_csv(path, dtype={'phone_unix_ns': 'string'}))
    required = {'phone_unix_ns', 'label', 'details'}
    if not required.issubset(events.columns):
        raise ValueError(f'В events.csv отсутствуют столбцы: {required - set(events.columns)}')
    marks = events.loc[events['label'].astype(str).str.strip().str.casefold() == 'mark'].copy()
    marks['detail_norm'] = marks['details'].fillna('').astype(str).str.strip().str.casefold()
    marks = marks.loc[marks['detail_norm'].isin({'сон', 'подъём'}),
                      ['phone_unix_ns', 'detail_norm']].copy()
    if marks.empty:
        return np.ones(len(seconds), dtype=bool)
    marks['phone_unix_ns'] = pd.to_numeric(marks['phone_unix_ns'], errors='raise')
    marks = marks.sort_values('phone_unix_ns', kind='stable').reset_index(drop=True)
    if marks['phone_unix_ns'].duplicated().any():
        conflicts = marks.groupby('phone_unix_ns')['detail_norm'].nunique()
        if (conflicts > 1).any():
            raise ValueError('В один момент указаны одновременно «Сон» и «Подъём»')
    marks = marks.loc[marks['detail_norm'].ne(marks['detail_norm'].shift())]

    a = seconds * NS
    b = a + NS
    mask = np.zeros(len(seconds), dtype=bool)
    # До первой отметки считаем окно открытым только когда первая отметка —
    # «Подъём». Затем каждая точная метка задаёт состояние до следующей.
    first_detail = str(marks.iloc[0]['detail_norm'])
    asleep = first_detail == 'подъём'
    boundary = None
    for row in marks.itertuples(index=False):
        event_ns = int(row.phone_unix_ns)
        if asleep:
            complete = b <= event_ns
            if boundary is not None:
                complete &= a >= boundary
            mask |= complete
        asleep = row.detail_norm == 'сон'
        boundary = event_ns
    if asleep:
        mask |= a >= int(boundary)
    return mask



def discover_events(night: str, *, recordings_dir: str | Path = 'polar/data/Recordings',
                    nights_yaml: str | Path = 'analysis/config/nights.yaml') -> pd.DataFrame | None:
    """Автоматически находит дневники записей, связанных с ночью в nights.yaml.

    Для каждой записи выбирается Verity/events.csv, если существует; иначе H10.
    Поддерживаются распакованные папки и ZIP внутри Recordings. Сырые
    физиологические потоки по-прежнему загружает отдельный load_stream().
    """
    import yaml

    config_path = Path(nights_yaml)
    if not config_path.is_file():
        raise FileNotFoundError(f'Не найден конфиг ночей: {config_path}')
    config = yaml.safe_load(config_path.read_text(encoding='utf-8')) or {}
    nights = config.get('nights', [])
    matches = [item for item in nights if str(item.get('night')) == night]
    if len(matches) != 1:
        raise ValueError(f'В {config_path} ожидается ровно одна ночь {night!r}, найдено {len(matches)}')
    recording_names = matches[0].get('recordings') or []
    if isinstance(recording_names, str):
        recording_names = [recording_names]
    if not recording_names:
        raise ValueError(f'Для ночи {night!r} не заданы recordings')

    root = Path(recordings_dir)
    frames = []
    for recording in recording_names:
        name = Path(str(recording)).name
        folder = root / name
        found = False
        for device in ('Verity', 'H10'):
            event_path = folder / device / 'events.csv'
            if event_path.is_file():
                frames.append(pd.read_csv(event_path, dtype={'phone_unix_ns': 'string'}))
                print(f'Дневник событий: {event_path}')
                found = True
                break
        if found:
            continue
        # ZIP может лежать прямо в polar/data/Recordings; допускается суффикс (1).
        zips = sorted(root.glob(name + '*.zip'))
        if len(zips) > 1:
            raise ValueError(f'Несколько ZIP для {name}: {zips}; неоднозначный выбор')
        if zips:
            with ZipFile(zips[0]) as archive:
                paths = set(archive.namelist())
                for device in ('Verity', 'H10'):
                    member = f'{name}/{device}/events.csv'
                    if member in paths:
                        frames.append(pd.read_csv(BytesIO(archive.read(member)),
                                                  dtype={'phone_unix_ns': 'string'}))
                        print(f'Дневник событий: {zips[0]}::{member}')
                        found = True
                        break
        if not found:
            print(f'ПРЕДУПРЕЖДЕНИЕ: events.csv для {name} не найден; '
                  'для этой записи нет дневниковых ограничений')
    if not frames:
        print('Дневников событий нет: sleep_window=True на всей записи')
        return None
    return pd.concat(frames, ignore_index=True)


def mark_common(ecg: dict, ppg: dict, gyro: dict, *,
                verity_acc: dict | None = None, h10_acc: dict | None = None,
                motion_intervals_csv: str | Path | None = None,
                motion_points_csv: str | Path | None = None,
                events_csv: str | Path | None = None,
                motion_points_already_guarded: bool = True,
                motion_intervals_already_guarded: bool = True,
                min_coverage: float = 0.9, min_rest_s: int = 0,
                threshold_deg_s: float = 15.0, smoothing_s: float = 0.5,
                merge_gap_s: int = 10, guard_band_s: int = 0,
                isolated_max_s: int = 3, isolated_pad_s: int = 5,
                acc_dynamic_threshold_mg: float = 120.0,
                acc_tilt_threshold_deg: float = 12.0,
                acc_baseline_s: float = 2.0,
                require_acc: bool = True) -> pd.DataFrame:
    """Общая маска: ECG+PPG присутствуют, движения нет, время внутри окна сна.

    При require_acc=True ОБА акселерометра обязательны. В отсутствие потоков
    явно сообщаем об ошибке, чтобы нельзя было принять старую маску за новую.
    """
    if guard_band_s != 0:
        raise ValueError('В новой версии старая окрестность ±10 с отключена: guard_band_s=0')
    if (motion_intervals_csv is not None and motion_intervals_already_guarded) or (motion_points_csv is not None and motion_points_already_guarded):
        raise ValueError('Для новых правил нужны исходные метки без старого расширения. '
                         'Укажи --motion-intervals-raw/--motion-points-raw или не передавай CSV.')
    if min_rest_s < 0:
        raise ValueError('min_rest_s не может быть отрицательным')
    if require_acc and (verity_acc is None or h10_acc is None):
        raise ValueError('Для полной маски передай verity_acc и h10_acc; '
                         'для старого режима укажи require_acc=False')
    # Границы задаются только физиологическими потоками. Если акселерометр
    # перестал писать раньше, секунды останутся в таблице, но будут исключены.
    seconds = _seconds_bounds(ecg, ppg)
    # Все экспортируемые булевы маски: True = условие пригодности выполнено.
    fields = ['start_ns', 'end_ns', 'gyro_rest', 'verity_acc_rest',
              'h10_acc_rest', 'motion_rest_final', 'ecg_present',
              'ppg_present', 'sleep_window', 'candidate']
    if not len(seconds):
        return pd.DataFrame(columns=fields)
    ecg_ok = signal_available(ecg, seconds, min_coverage)
    ppg_ok = signal_available(ppg, seconds, min_coverage)
    gyro_ok = signal_available(gyro, seconds, min_coverage)
    if motion_intervals_csv is not None and motion_points_csv is not None:
        raise ValueError('Укажи только один вид CSV разметки')
    if motion_points_csv is not None:
        gyro_raw, gyro_guard, labels_known = load_motion_points_csv(
            motion_points_csv, seconds, gyro, guard_band_s=0,
            already_guarded=True)
    elif motion_intervals_csv is None:
        gyro_raw, gyro_guard = gyro_motion(gyro, seconds, threshold_deg_s,
                                          smoothing_s, 0, 0)
        labels_known = np.ones(len(seconds), dtype=bool)
    else:
        gyro_raw, gyro_guard, labels_known = load_motion_csv(
            motion_intervals_csv, seconds, 0,
            already_guarded=True)

    def acc_mask(acc):
        if acc is None:
            return (np.ones(len(seconds), dtype=bool),
                    np.zeros(len(seconds), dtype=bool), np.zeros(len(seconds), dtype=bool),
                    np.full(len(seconds), np.nan), np.full(len(seconds), np.nan))
        present = signal_available(acc, seconds, min_coverage)
        raw, guarded, rms, tilt = accelerometer_motion(
            acc, seconds, dynamic_threshold_mg=acc_dynamic_threshold_mg,
            tilt_threshold_deg=acc_tilt_threshold_deg,
            baseline_s=acc_baseline_s, merge_gap_s=0,
            guard_band_s=0)
        # Запрещаем события, рассчитанные внутри секунд с неполными данными.
        # Защитные зоны исходят только от известных движений.
        raw &= present
        guarded = raw.copy()
        return present, raw, guarded, rms, tilt

    v_ok, v_raw, v_guard, v_rms, v_tilt = acc_mask(verity_acc)
    h_ok, h_raw, h_guard, h_rms, h_tilt = acc_mask(h10_acc)
    all_raw = gyro_raw | v_raw | h_raw
    # Новые правила применяются один раз к объединению СЫРЫХ меток,
    # а не независимо к каждому датчику. Старые ±10 с не применяются.
    _step3, _step4, step5 = movement_debug_stages(
        all_raw, merge_gap_s=merge_gap_s,
        isolated_max_s=isolated_max_s, isolated_pad_s=isolated_pad_s)
    # Этапы 3–5 используются внутри алгоритма, но не экспортируются.
    # Отсутствие измерений любого датчика движения = покой не подтверждён.
    gyro_rest = (~gyro_raw) & gyro_ok & labels_known
    verity_acc_rest = (~v_raw) & v_ok
    h10_acc_rest = (~h_raw) & h_ok
    motion_rest_final = (~step5) & gyro_ok & labels_known & v_ok & h_ok
    sleep_window = (load_sleep_window_csv(events_csv, seconds) if events_csv is not None
                    else np.ones(len(seconds), dtype=bool))
    candidate = ecg_ok & ppg_ok & motion_rest_final & sleep_window
    if min_rest_s:
        for start, end in zip(*_runs(candidate)):
            if end - start < min_rest_s:
                candidate[start:end] = False
    return pd.DataFrame({
        'start_ns': seconds * NS,
        'end_ns': (seconds + 1) * NS,
        'gyro_rest': gyro_rest,
        'verity_acc_rest': verity_acc_rest,
        'h10_acc_rest': h10_acc_rest,
        'motion_rest_final': motion_rest_final,
        'ecg_present': ecg_ok,
        'ppg_present': ppg_ok,
        'sleep_window': sleep_window,
        'candidate': candidate,
    }, columns=fields)


def mask_to_intervals(df: pd.DataFrame) -> pd.DataFrame:
    """Сжимает посекундную candidate в полуоткрытые интервалы [start, end)."""
    fields = ['start_ns','end_ns','candidate','duration_s']
    if df.empty:
        return pd.DataFrame(columns=fields)
    mask = df.candidate.to_numpy(dtype=bool)
    times = df.start_ns.to_numpy(dtype=np.int64)
    ends = df.end_ns.to_numpy(dtype=np.int64)
    splits = np.flatnonzero((mask[1:] != mask[:-1]) | (times[1:] != ends[:-1])) + 1
    starts = np.r_[0,splits]
    stops = np.r_[splits,len(df)]
    result = pd.DataFrame({'start_ns': times[starts], 'end_ns': ends[stops-1],
                           'candidate': mask[starts]})
    result['duration_s'] = (result.end_ns - result.start_ns)/NS
    return result[fields]


def mask_column_to_intervals(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Интервалы указанной булевой маски (True = условие выполнено)."""
    if column not in df.columns:
        raise KeyError(column)
    tmp = df[['start_ns', 'end_ns', column]].rename(columns={column: 'candidate'})
    result = mask_to_intervals(tmp)
    return result.rename(columns={'candidate': column})


def summarize(df: pd.DataFrame) -> dict:
    if df.empty:
        return {'seconds': 0, 'candidate_seconds': 0}
    return {'seconds': len(df), 'ecg_present_seconds': int(df.ecg_present.sum()),
            'ppg_present_seconds': int(df.ppg_present.sum()),
            'both_present_seconds': int((df.ecg_present & df.ppg_present).sum()),
            'rest_seconds': int(df.motion_rest_final.sum()),
            'candidate_seconds': int(df.candidate.sum()),
            'candidate_share': float(df.candidate.mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description='Общая маска ECG+PPG: Verity gyro+acc и H10 acc')
    parser.add_argument('--night', required=True)
    parser.add_argument('--events-csv',
                        help='Явный CSV событий (переопределяет автоматический поиск по nights.yaml)')
    parser.add_argument('--out', help='Имя посекундного CSV (по умолчанию <night>_common_mask.csv)')
    parser.add_argument('--intervals-out', help='Имя CSV с итоговыми интервалами')
    parser.add_argument('--motion-csv', help='CSV интервалов гироскопа из локального алгоритма')
    parser.add_argument('--motion-intervals-raw', action='store_true', help='Совместимость: CSV должен содержать исходные, не расширенные метки')
    parser.add_argument('--motion-points-csv', help='CSV поточечной разметки gyro')
    parser.add_argument('--motion-points-raw', action='store_true')
    parser.add_argument('--min-rest-s', type=int, default=0)
    parser.add_argument('--merge-gap-s', type=int, default=10)
    parser.add_argument('--isolated-max-s', type=int, default=3)
    parser.add_argument('--isolated-pad-s', type=int, default=5)
    parser.add_argument('--min-coverage', type=float, default=0.9)
    parser.add_argument('--acc-dynamic-threshold-mg', type=float, default=120.0)
    parser.add_argument('--acc-tilt-threshold-deg', type=float, default=12.0)
    parser.add_argument('--acc-baseline-s', type=float, default=2.0)
    args = parser.parse_args()
    from analysis.common.sync.sync import load_stream
    ecg = load_stream(args.night, 'H10', 'ecg')
    ppg = load_stream(args.night, 'Verity', 'ppg')
    gyro = load_stream(args.night, 'Verity', 'gyro')
    verity_acc = load_stream(args.night, 'Verity', 'acc')
    h10_acc = load_stream(args.night, 'H10', 'acc')
    if args.motion_csv or args.motion_points_csv:
        print('ПРЕДУПРЕЖДЕНИЕ: CSV должен содержать исходное движение БЕЗ старой окрестности ±10 с. '
              'Если окрестность уже включена, её нельзя восстановить из CSV; '
              'для честного расчёта запускай без --motion-csv/--motion-points-csv.')
    events_source = (args.events_csv if args.events_csv is not None
                     else discover_events(args.night))
    df = mark_common(ecg, ppg, gyro, verity_acc=verity_acc, h10_acc=h10_acc,
                     events_csv=events_source,
                     motion_intervals_csv=args.motion_csv, motion_points_csv=args.motion_points_csv,
                     motion_points_already_guarded=not args.motion_points_raw,
                     motion_intervals_already_guarded=not args.motion_intervals_raw,
                     min_rest_s=args.min_rest_s, min_coverage=args.min_coverage,
                     acc_dynamic_threshold_mg=args.acc_dynamic_threshold_mg,
                     acc_tilt_threshold_deg=args.acc_tilt_threshold_deg,
                     acc_baseline_s=args.acc_baseline_s,
                     merge_gap_s=args.merge_gap_s,
                     isolated_max_s=args.isolated_max_s,
                     isolated_pad_s=args.isolated_pad_s)
    # Единая папка результатов, даже если в --out передан старый путь.
    results_dir = Path('results/marking')
    results_dir.mkdir(parents=True, exist_ok=True)
    output = results_dir / Path(args.out or f'{args.night}_common_mask.csv').name
    df.to_csv(output, index=False)
    ipath = results_dir / (Path(args.intervals_out).name if args.intervals_out else output.stem + '_intervals.csv')
    mask_to_intervals(df).to_csv(ipath, index=False)
    print('Итог:', summarize(df))
    print('Посекундная маска:', output)
    print('Интервалы:', ipath)


if __name__ == '__main__':
    main()
