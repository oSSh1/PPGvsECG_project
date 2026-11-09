"""
1. Чтение. Каждый .bin — пачки отсчётов. У пачки есть время прихода на телефон (phone_ns),
   у каждого отсчёта — время по часам датчика. Настоящая метка датчика только у последнего
   отсчёта пачки (last_ns), остальные SDK раскладывает сам.
2. Пачки. Растянутые SDK пачки (после потерянного кадра) и первая пачка каждого запуска потока
   раскладываются заново: от last_ns назад с настоящим шагом.
3. Часы телефона. В разности phone_ns − last_ns ищутся ступени у обоих приборов. Подводки часов
   телефона собираются в один список, и время прихода у обоих приборов переводится на часы телефона
   в конце ночи — одними и теми же подводками.
4. Часы прибора. Оставшиеся ступени — часы датчика: остановки, откаты при перезагрузке, уход за
   разрыв. Они вычитаются, по нижней огибающей строится прямая phone = c + w·last, затем ступени
   возвращаются сдвигом своего куска записи.
5. Шкала. Время отсчёта: c + w·ts + сдвиг его куска; по этой шкале — частота и разрывы.
"""
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# ---------------------------------------------------------------------------
# Настройки
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]           # корень проекта (папка с pyproject.toml)
RECORDINGS = ROOT / "polar/data/Recordings"          # где лежат записи
NIGHTS_FILE = ROOT / "analysis/config/nights.yaml"   # код ночи → папки записей

REFERENCE = {"Verity": "ppg", "H10": "ecg"}   # по какому потоку прибора считаются его часы
STREAMS = ("ppg", "acc", "gyro", "ecg")

WINDOW_S = 20       # окно для минимума разности при поиске ступеней, с
SIDE = 4            # уровень до и после ступени — медиана по стольким окнам
MIN_STEP_MS = 20    # меньшие изменения уровня ступенью не считаются, мс
LINE_PARTS = 20     # на сколько окон делится поток, когда строится прямая
GAP_S = 5           # пауза между пачками длиннее этого — разрыв связи, с
NEAR_S = SIDE * WINDOW_S   # ступень не дальше этого от разрыва — ступень разрыва, с
MATCH_MS = 10       # ступени двух приборов — одна подводка телефона, если высоты отличаются меньше этого
                    # (или меньше 10 % высоты), мс
STRETCH = 0.1       # шаг пачки отличается от настоящего больше этой доли — пачка растянута SDK
START_TOL = 0.0005  # первая пачка запуска: шаг отличается больше этой доли — SDK разложил её по номиналу


# ---------------------------------------------------------------------------
# 1. Чтение .bin
# ---------------------------------------------------------------------------
#
# Файл: заголовок 20 байт, затем пачки подряд.
# Пачка: заголовок 14 байт, затем n отсчётов; отсчёт — время датчика u64 и channels чисел i32.

FILE_HEADER = struct.Struct("<4sBBBBHhq")   # "VLOG", версия, поток, каналы, прибор, номинал Гц, пояс, создан
BATCH_HEADER = struct.Struct("<HHBBq")      # метка 0xB47C, n, каналы, флаги, время прихода на телефон
BATCH_MAGIC = 0xB47C

DEVICES = {0: "Verity Sense", 1: "Polar H10"}
COLUMNS = {
    ("ppg", 4): ["ppg0", "ppg1", "ppg2", "ambient"],
    ("acc", 3): ["x_mg", "y_mg", "z_mg"],
    ("gyro", 3): ["x_mdps", "y_mdps", "z_mdps"],
    ("ecg", 1): ["ecg_uv"],
}


def scan_bin(path):
    """Читает заголовок файла и находит в нём все целые пачки (сами отсчёты не читает)."""
    data = path.read_bytes()
    _magic, _version, _kind, _channels, device, nominal_fs, _tz, created = FILE_HEADER.unpack_from(data, 0)

    batches = []          # (смещение отсчётов, n, каналы, флаги, phone_ns, last_ns)
    pos = FILE_HEADER.size
    while pos + BATCH_HEADER.size <= len(data):
        magic, n, channels, flags, phone_ns = BATCH_HEADER.unpack_from(data, pos)
        sample_size = 8 + 4 * channels
        end = pos + BATCH_HEADER.size + n * sample_size

        looks_ok = (magic == BATCH_MAGIC and n > 0 and 0 < channels <= 64
                    and abs(phone_ns - created) < 30 * 86400e9)            # пришла в пределах месяца от создания файла
        if looks_ok and end > len(data):
            break                                                          # недописанный хвост файла
        if looks_ok:
            first_ns = struct.unpack_from("<Q", data, pos + BATCH_HEADER.size)[0]
            last_ns = struct.unpack_from("<Q", data, end - sample_size)[0]
            looks_ok = -60e9 <= last_ns - first_ns <= n * 1e9 + 600e9   # пачка не оборвана посередине

        if not looks_ok:
            # Испорченное место или недописанный хвост: ищем следующую пачку по её метке
            pos = data.find(BATCH_MAGIC.to_bytes(2, "little"), pos + 1)
            if pos < 0:
                break
            continue

        batches.append((pos + BATCH_HEADER.size, n, channels, flags, phone_ns, last_ns))
        pos = end

    return {"device": DEVICES.get(device, f"прибор {device}"), "nominal_fs": nominal_fs,
            "created": created, "batches": batches}


def read_stream(folder, name):
    """Один поток прибора (например ppg) из всех его почасовых файлов. Нет файлов — None."""
    paths = list(Path(folder).glob(f"{name}_*.bin"))
    if not paths:
        return None

    # Файлы по порядку создания (из заголовка): имена по местному часу могут повторяться
    files = sorted(((scan_bin(p), p) for p in paths), key=lambda f: (f[0]["created"], f[1].name))

    # Все пачки всех файлов: (номер файла, смещение, n, каналы, флаги, phone_ns, last_ns)
    rows = np.array([(i, *b) for i, (info, _) in enumerate(files) for b in info["batches"]],
                    dtype=np.int64).reshape(-1, 7)
    if len(rows) == 0:
        return None
    file_idx, offset, n, channels, flags, phone_ns, last_ns = rows.T

    # Изредка попадаются кадры с другим числом каналов — берём только основное
    main_channels = int(np.argmax(np.bincount(channels, weights=n)))
    keep = channels == main_channels
    file_idx, offset, n, flags, phone_ns, last_ns = (a[keep] for a in (file_idx, offset, n, flags, phone_ns, last_ns))

    # Отсчёты: время датчика и значения
    sample = np.dtype([("ts", "<u8"), ("v", "<i4", (main_channels,))])
    ts_parts, value_parts = [], []
    for i, (_, path) in enumerate(files):
        data = path.read_bytes()
        for j in np.flatnonzero(file_idx == i):
            s = np.frombuffer(data, dtype=sample, count=int(n[j]), offset=int(offset[j]))
            ts_parts.append(s["ts"])
            value_parts.append(s["v"])

    info = files[0][0]
    return {
        "device": info["device"],
        "nominal_fs": info["nominal_fs"],
        "columns": COLUMNS.get((name, main_channels), [f"ch{k}" for k in range(main_channels)]),
        "ts_device_ns": np.concatenate(ts_parts).astype(np.int64),   # время датчика каждого отсчёта
        "values": np.concatenate(value_parts),                       # N × каналы, int32
        "batches": {"n": n, "flags": flags, "phone_ns": phone_ns, "last_ns": last_ns},
    }


def read_recording(path, streams=STREAMS):
    """Вся запись: {"Verity": {"ppg": …, …}, "H10": {"ecg": …, …}}.
    Старая запись одного прибора (без подпапок Verity/H10) — под ключом этого прибора."""
    path = Path(path)
    device_dirs = [path / d for d in ("Verity", "H10") if (path / d).is_dir()]
    if device_dirs:
        return {d.name: {s: read_stream(d, s) for s in streams} for d in device_dirs}

    found = {s: read_stream(path, s) for s in streams}
    first = next((f for f in found.values() if f is not None), None)
    device = "H10" if first and first["device"] == "Polar H10" else "Verity"
    return {device: found}


# ---------------------------------------------------------------------------
# 2. Пачки: частота и растянутые пачки
# ---------------------------------------------------------------------------

def restarts(b):
    """Для каждой пачки, кроме первой: поток запущен заново — флаг запуска или откат часов датчика назад."""
    return ((b["flags"][1:] & 1) == 1) | (np.diff(b["last_ns"]) < 0)


def real_rate(b, nominal_fs):
    """Настоящая частота по часам датчика, Гц: отсчёты между соседними пачками / время между ними.
    b — таблица пачек потока или её часть."""
    n = b["n"][1:].astype(float)                    # отсчётов от последнего отсчёта прошлой пачки до последнего этой
    dt = np.diff(b["last_ns"]) / 1e9                # с между ними
    usable = ~restarts(b) & (dt > 0)
    n, dt = n[usable], dt[usable]
    normal = np.abs(n / dt / nominal_fs - 1) < 0.2  # без пачек после потерь и остановок часов
    if not normal.any():
        return float(nominal_fs)                     # слишком короткий кусок
    return n[normal].sum() / dt[normal].sum()


def even_out(stream):
    """Время датчика каждого отсчёта, нс, с исправленными пачками.
    Метка датчика точная только у последнего отсчёта пачки, остальные SDK раскладывает сам:
    - после потерянного кадра растягивает отсчёты следующей пачки на всю дыру;
    - первую пачку после запуска потока раскладывает по номинальной частоте, а настоящая другая.
    Такие пачки раскладываются заново: от последнего отсчёта назад с настоящим шагом своего запуска.
    Дыра остаётся перед пачкой, где она и была."""
    b = stream["batches"]
    n, last = b["n"], b["last_ns"]
    begin = np.cumsum(n) - n                        # номер первого отсчёта каждой пачки
    ts = stream["ts_device_ns"].copy()
    spacing = (last - ts[begin]) / np.maximum(n - 1, 1)   # шаг внутри пачки, как его разложил SDK

    # Настоящий шаг — свой у каждого запуска потока (у ACC H10 частота меняется от запуска к запуску)
    run = np.r_[0, np.cumsum(restarts(b))]
    step = np.empty(len(n))
    for r in range(run[-1] + 1):
        mine = run == r
        step[mine] = 1e9 / real_rate({k: v[mine] for k, v in b.items()}, stream["nominal_fs"])

    off = np.abs(spacing / step - 1)
    first_of_run = np.r_[True, restarts(b)]
    fix = (n > 1) & ((off > STRETCH) | (first_of_run & (off > START_TOL)))

    # Отсчёт k из n исправляемой пачки: last − (n − 1 − k)·step
    m = np.repeat(fix, n)
    k = np.arange(len(ts)) - np.repeat(begin, n)
    back = (np.repeat(n, n) - 1 - k)[m] * np.repeat(step, n)[m]
    ts[m] = np.repeat(last, n)[m] - np.round(back).astype(np.int64)
    return ts


# ---------------------------------------------------------------------------
# 3. Ступени разности phone − last
# ---------------------------------------------------------------------------

def window_minima(diff, phone_ns):
    """В каждом окне WINDOW_S секунд — номер пачки с наименьшей разностью (наименьшей задержкой Bluetooth)."""
    window = (phone_ns - phone_ns[0]) // int(WINDOW_S * 1e9)
    starts = np.r_[0, np.flatnonzero(np.diff(window)) + 1]
    stops = np.r_[starts[1:], len(diff)]
    return np.array([a + np.argmin(diff[a:z]) for a, z in zip(starts, stops) if z - a >= 3])  # окна из 1–2 пачек пропускаются


def find_steps(level):
    """Номера окон, где уровень устойчиво меняется больше чем на MIN_STEP_MS.
    Изменение = медиана SIDE окон после границы − медиана SIDE окон до неё."""
    def jump(k):
        return np.median(level[k:k + SIDE]) - np.median(level[k - SIDE:k])

    steps = []
    k = SIDE
    while k <= len(level) - SIDE:
        if abs(jump(k)) <= MIN_STEP_MS * 1e6:
            k += 1
            continue
        # Ступень рядом: точная граница — где изменение самое большое
        candidates = range(k, min(len(level) - SIDE + 1, k + 2 * SIDE))
        k = max(candidates, key=lambda j: abs(jump(j)))
        steps.append(k)
        k += SIDE
    return steps


def stepless_offset(phone, last):
    """phone − last каждой пачки, нс, с вычтенными ступенями."""
    diff = phone - last
    out = diff.copy()

    lo = window_minima(diff, phone)
    if len(lo) < 2 * SIDE + 1:
        return out
    mins = diff[lo].astype(float)    # нижняя огибающая
    t = phone[lo].astype(float)

    # 1) где ступени
    steps = find_steps(mins)

    # 2) наклон огибающей без ступеней — уход кварца, чтобы не путать его с высотой ступени.
    # Окна рядом со ступенью в наклон не берутся: граница ступени может быть найдена на окно
    # раньше или позже, и одно такое окно с огромной ступенью (откат часов) испортило бы наклон
    flat = mins.copy()
    use = np.ones(len(mins), dtype=bool)
    for k in steps:
        flat[k:] -= np.median(mins[k:k + SIDE]) - np.median(mins[k - SIDE:k])
        use[k - SIDE:k + SIDE] = False
    if use.sum() < 2:                # короткая запись: окон без ступеней не осталось
        use[:] = True
    slope = np.polyfit((t[use] - t[0]) / 1e9, flat[use] / 1e9, 1)[0]

    # 3) высота каждой ступени и её точное место, затем вычитание.
    # Уход кварца здесь вычитается по часам датчика: если они откатились назад, время датчика
    # прыгает, а время телефона нет, и по телефону к высоте ступени добавилась бы ошибка slope·прыжок
    L = last[lo].astype(float)
    for k in steps:
        before = np.median(mins[k - SIDE:k] - slope * L[k - SIDE:k])
        after = np.median(mins[k:k + SIDE] - slope * L[k:k + SIDE])
        height = after - before

        # Ступень может лежать внутри окна: смотрим все пачки окон, по которым считались уровни,
        # и ищем, где разность пересекает середину между уровнями
        a, z = lo[k - SIDE], lo[min(k + SIDE - 1, len(lo) - 1)]
        seg = diff[a:z + 1].astype(float) - slope * last[a:z + 1].astype(float)
        if height < 0:
            below = np.flatnonzero(seg < before - abs(height) / 2)   # первая пачка нового, нижнего уровня
            at = a + below[0] if len(below) else lo[k]
        else:
            below = np.flatnonzero(seg < after - height / 2)         # последняя пачка старого, нижнего уровня
            at = a + below[-1] + 1 if len(below) else lo[k]

        out[at:] -= round(height)
    return out


def found_steps(phone, last):
    """Ступени разности phone − last: номера первых пачек после ступеней, их высоты (нс)
    и сама разность без ступеней."""
    clear = stepless_offset(phone, last)
    removed = (phone - last) - clear                 # сколько вычтено из каждой пачки
    at = np.flatnonzero(np.diff(removed)) + 1
    return at, removed[at] - removed[at - 1], clear


def piece_starts(b):
    """Первая пачка каждого куска записи, кроме первого: перед ней разрыв связи дольше GAP_S
    или поток запущен заново."""
    new_piece = (np.diff(b["phone_ns"]) > GAP_S * 1e9) | restarts(b)
    return np.flatnonzero(new_piece) + 1


def near_piece_start(phone, starts, e):
    """Начало куска, разрыв перед которым не дальше NEAR_S от пачки e; нет такого — None.
    Расстояние считается до конца разрыва, если пачка после него, и до начала — если до."""
    if len(starts) == 0:
        return None
    dist = np.where(e >= starts, phone[e] - phone[starts], phone[starts - 1] - phone[e])
    j = np.argmin(np.abs(dist))
    return starts[j] if abs(dist[j]) <= NEAR_S * 1e9 else None


# ---------------------------------------------------------------------------
# 4. Часы телефона: подводки, общие для обоих приборов
# ---------------------------------------------------------------------------

def same_step(t1, h1, t2, h2):
    """Две ступени разных приборов — одна подводка телефона: в одно время и одной высоты."""
    return abs(t1 - t2) <= NEAR_S * 1e9 and abs(h1 - h2) <= max(MATCH_MS * 1e6, 0.1 * abs(h1))


def phone_corrections(refs):
    """Подводки часов телефона за запись по опорным потокам приборов refs = {прибор: поток}.
    Возвращает {прибор: [(номер опорной пачки, с которой подводка действует; высота, нс)]}
    и сумму всех подводок записи, нс.

    Ступень прибора — подводка телефона, если она далеко от разрывов связи этого прибора или у другого
    прибора в то же время есть ступень той же высоты: часы двух датчиков одновременно на одно и то же
    не прыгают. Подводка, видная обоим приборам, берётся один раз, со средней высотой."""
    found = {}      # прибор → [(номер пачки, высота, время телефона, у разрыва ли)]
    for dev, ref in refs.items():
        b = ref["batches"]
        at, height, _ = found_steps(b["phone_ns"], b["last_ns"])
        starts = piece_starts(b)
        found[dev] = [(e, h, b["phone_ns"][e], near_piece_start(b["phone_ns"], starts, e) is not None)
                      for e, h in zip(at, height)]

    events = []     # подводки: ({прибор: номер пачки}, высота, время)
    taken = set()   # (прибор, номер ступени), уже вошедшие в подводку
    for dev, steps in found.items():
        for i, (e, h, t, at_gap) in enumerate(steps):
            if (dev, i) in taken:
                continue
            where, heights = {dev: e}, [h]
            for other, other_steps in found.items():
                if other == dev:
                    continue
                for j, (e2, h2, t2, _) in enumerate(other_steps):
                    if (other, j) not in taken and same_step(t, h, t2, h2):
                        taken.add((other, j))
                        where[other] = e2
                        heights.append(h2)
                        t = min(t, t2)
                        break
            if not at_gap or len(heights) > 1:
                events.append((where, round(np.mean(heights)), t))

    # Прибор, который в это время не писал (ещё не начал, уже закончил или был разрыв связи),
    # получает подводку другого прибора по времени: с первой пачки, после которой все пачки пришли
    # не раньше подводки. Если прибор писал, но ступени не увидел, подводка ему не переносится:
    # значит, ступень у другого прибора — скорее всего, не от телефона
    out = {}
    for dev, ref in refs.items():
        phone = ref["batches"]["phone_ns"]
        later_min = np.minimum.accumulate(phone[::-1])[::-1]
        out[dev] = []
        for where, h, t in events:
            if dev in where:
                out[dev].append((where[dev], h))
                continue
            j = int(np.searchsorted(later_min, t))
            recording = 0 < j < len(phone) and phone[j] - phone[j - 1] <= GAP_S * 1e9
            if not recording:
                out[dev].append((j, h))
    return out, sum(h for _, h, _ in events)


def phone_at_end(phone, corrections):
    """Время прихода пачек на часах телефона в конце записи: к пачке прибавляются все подводки после неё."""
    phone = phone.copy()
    for start, height in corrections:
        phone[:start] += height
    return phone


# ---------------------------------------------------------------------------
# 5. Часы прибора и общая шкала
# ---------------------------------------------------------------------------

def envelope_line(clear_diff, last_ns):
    """Прямая по нижней огибающей разности без ступеней: phone = c + w·last"""
    x = (last_ns - last_ns[0]) / 1e9         # с от первой пачки
    y = (clear_diff - clear_diff[0]) / 1e9   # с от первой разности

    windows = np.array_split(np.arange(len(y)), LINE_PARTS)
    lo = np.array([win[np.argmin(y[win])] for win in windows if len(win)])
    b, a = np.polyfit(x[lo], y[lo], 1)       # y = a + b·x

    # phone − last = A + b·last  →  phone = A + (1 + b)·last
    c = clear_diff[0] + a * 1e9 - b * last_ns[0]
    w = 1 + b
    return c, w


def device_clock(ref, corrections):
    """Часы прибора по опорному потоку: время = c + w·ts + shift[пачки], на часах телефона в конце записи.
    Возвращает c, w, last_ns опорных пачек и shift для каждой из них, нс."""
    b = ref["batches"]
    phone = phone_at_end(b["phone_ns"], corrections)   # подводок телефона больше нет
    last = b["last_ns"]

    # Оставшиеся ступени — часы датчика. Они вычитаются, чтобы построить прямую, и возвращаются сдвигом:
    # ступень у разрыва — всему куску после этого разрыва, остальные — с места ступени
    at, height, clear = found_steps(phone, last)
    c, w = envelope_line(clear, last)
    starts = piece_starts(b)
    shift = np.zeros(len(phone), dtype=np.int64)
    for e, h in zip(at, height):
        start = near_piece_start(phone, starts, e)
        shift[e if start is None else start:] += h
    return c, w, last, shift


def clock_epochs(last_ns):
    """Номер эпохи часов датчика для каждой пачки. При перезагрузке прибора (например, от просадки
    батарейки) часы откатываются назад — с этой пачки начинается новая эпоха."""
    return np.r_[0, np.cumsum(np.diff(last_ns) < -1e9)]


def common_times(s, ref, corrections):
    """Время каждого отсчёта потока s в общей шкале, нс, и частота потока в этой шкале, Гц."""
    c, w, ref_last, ref_shift = device_clock(ref, corrections)
    ts = even_out(s)

    # Опорная пачка отсчёта ищется по времени датчика внутри той же эпохи часов: после отката
    # одно и то же время датчика встречается в записи дважды
    epoch = np.repeat(clock_epochs(s["batches"]["last_ns"]), s["batches"]["n"])
    ref_epoch = clock_epochs(ref_last)
    if epoch[-1] != ref_epoch[-1]:
        raise ValueError(f"откатов часов у потока {epoch[-1]}, а у опорного потока — {ref_epoch[-1]}")
    k = np.empty(len(ts), dtype=np.int64)
    for e in range(ref_epoch[-1] + 1):
        ref_idx = np.flatnonzero(ref_epoch == e)
        mine = epoch == e
        j = np.searchsorted(ref_last[ref_idx], ts[mine])
        k[mine] = ref_idx[np.clip(j, 0, len(ref_idx) - 1)]

    # Отсчёт раньше первого отсчёта опорной пачки, с которой начинается кусок (в той же эпохе), —
    # хвост прошлого куска: опорный поток там закончился чуть раньше
    ref_ts = even_out(ref)
    ref_first = ref_ts[np.cumsum(ref["batches"]["n"]) - ref["batches"]["n"]]
    starts = piece_starts(ref["batches"])
    tail = np.isin(k, starts) & (ts < ref_first[k])
    tail[tail] &= ref_epoch[k[tail] - 1] == ref_epoch[k[tail]]
    k[tail] -= 1

    # c + w·ts + сдвиг; считается от первого отсчёта, чтобы не терять точность float на числах ~10¹⁸
    t0 = round(c + w * ts[0])
    t_ns = t0 + np.round(w * (ts - ts[0])).astype(np.int64) + ref_shift[k]
    return t_ns, real_rate(s["batches"], s["nominal_fs"]) / w


def recording_dirs(night):
    """Папки записей ночи из nights.yaml (путь там может быть и полным)."""
    nights = yaml.safe_load(NIGHTS_FILE.read_text())["nights"]
    row = next((r for r in nights if r["night"] == night), None)
    if row is None:
        raise ValueError(f"ночи {night} нет в {NIGHTS_FILE}")
    folders = [RECORDINGS / str(name) for name in row["recordings"]]
    for folder in folders:
        if not folder.is_dir():
            raise FileNotFoundError(f"{night}: нет папки записи {folder} (имя папки в nights.yaml — в кавычках)")
    return folders


def load_stream(night, device, stream):
    """Отсчёты одного потока ночи в общей шкале.
    t_ns — время каждого отсчёта, нс; values — значения; columns — их названия;
    fs_hz — частота в секундах общей шкалы; gaps — разрывы (start_ns, end_ns)."""
    # Записи ночи по порядку; у каждой — нужный поток и опорные потоки всех приборов
    recordings = []
    for folder in recording_dirs(night):
        rec = read_recording(folder, streams={stream, *REFERENCE.values()})
        if device not in rec:
            continue
        refs = {d: rec[d][REFERENCE[d]] for d in rec if rec[d][REFERENCE[d]] is not None}
        if rec[device][stream] is None or device not in refs:
            raise ValueError(f"{night}: у {device} в {folder.name} нет файлов потока {stream} или {REFERENCE[device]}")
        recordings.append((rec[device][stream], refs))
    if not recordings:
        raise ValueError(f"{night}: ни в одной записи нет прибора {device}")
    recordings.sort(key=lambda r: r[1][device]["batches"]["phone_ns"][0])

    # Каждая запись — на часах телефона в своём конце. Более ранние записи ещё сдвигаются на подводки
    # телефона в более поздних, чтобы шкала была одна на всю ночь
    corrections = [phone_corrections(refs) for _, refs in recordings]
    total = [t for _, t in corrections]
    later = [sum(total[i + 1:]) for i in range(len(total))]

    times, values, weighted_fs = [], [], 0.0
    for (s, refs), (corr, _), add in zip(recordings, corrections, later):
        t_ns, fs_hz = common_times(s, refs[device], corr[device])
        times.append(t_ns + add)
        values.append(s["values"])
        weighted_fs += fs_hz * len(t_ns)
    t_ns = np.concatenate(times)
    fs_hz = weighted_fs / len(t_ns)

    # Разрыв — шаг больше 1,5 обычного; несколько таких шагов подряд — один разрыв
    long = np.diff(t_ns) > 1.5 * 1e9 / fs_hz
    gap_first = np.flatnonzero(long & ~np.r_[False, long[:-1]])   # первый длинный шаг разрыва
    gap_last = np.flatnonzero(long & ~np.r_[long[1:], False])     # последний
    gaps = pd.DataFrame({"start_ns": t_ns[gap_first], "end_ns": t_ns[gap_last + 1]})

    return {"t_ns": t_ns, "values": np.concatenate(values), "columns": recordings[0][0]["columns"],
            "fs_hz": fs_hz, "gaps": gaps}
