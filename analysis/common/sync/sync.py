"""Синхронизация, начальная версия: записи .bin → отсчёты каждого потока в общей шкале времени.
Содержание:
1. Чтение. Каждый .bin — пачки отсчётов. У пачки есть время прихода на телефон (phone_ns),
   у каждого отсчёта — время по часам датчика. Настоящая метка датчика только у последнего
   отсчёта пачки (last_ns), остальные SDK раскладывает сам; здесь они берутся как есть.
2. Ступени. В разности phone_ns − last_ns есть ступени: подводки часов телефона и остановки
   часов датчика на разрывах связи. Они вычитаются.
3. Прямая. По нижней огибающей разности без ступеней строится прямая phone = c + w·last.
4. Шкала. Время каждого отсчёта: c + w·ts_device_ns + сдвиг его куска записи.
"""
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
from datetime import datetime


# ---------------------------------------------------------------------------
# Настройки
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]           # корень проекта (папка с pyproject.toml)
RECORDINGS = ROOT / "polar/data/Recordings"          # где лежат записи
NIGHTS_FILE = ROOT / "analysis/config/nights.yaml"   # код ночи → папка записи

REFERENCE = {"Verity": "ppg", "H10": "ecg"}   # по какому потоку прибора считаются c и w
STREAMS = ("ppg", "acc", "gyro", "ecg")

WINDOW_S = 20       # окно для минимума разности при поиске ступеней, с
SIDE = 4            # уровень до и после ступени — медиана по стольким окнам
MIN_STEP_MS = 20    # меньшие изменения уровня ступенью не считаются, мс
LINE_PARTS = 20     # на сколько окон делится поток, когда строится прямая
GAP_S = 5           # пауза между пачками длиннее этого — разрыв связи, с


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
# 2, 3. Ступени и прямая phone = c + w·last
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


def stepless_offset(stream):
    """phone_ns − last_ns каждой пачки, нс, с вычтенными ступенями."""
    b = stream["batches"]
    phone = b["phone_ns"].astype(np.int64)
    diff = phone - b["last_ns"].astype(np.int64)
    out = diff.copy()

    lo = window_minima(diff, phone)
    if len(lo) < 2 * SIDE + 1:
        return out
    mins = diff[lo].astype(float)    # нижняя огибающая
    t = phone[lo].astype(float)

    # 1) где ступени
    steps = find_steps(mins)

    # 2) наклон огибающей без ступеней — уход кварца, чтобы не путать его с высотой ступени
    flat = mins.copy()
    for k in steps:
        flat[k:] -= np.median(mins[k:k + SIDE]) - np.median(mins[k - SIDE:k])
    slope = np.polyfit((t - t[0]) / 1e9, flat / 1e9, 1)[0]

    # 3) высота каждой ступени и её точное место, затем вычитание
    for k in steps:
        before = np.median(mins[k - SIDE:k] - slope * t[k - SIDE:k])
        after = np.median(mins[k:k + SIDE] - slope * t[k:k + SIDE])
        height = after - before

        # Ступень может лежать внутри окна: смотрим все пачки окон, по которым считались уровни,
        # и ищем, где разность пересекает середину между уровнями
        a, z = lo[k - SIDE], lo[min(k + SIDE - 1, len(lo) - 1)]
        seg = diff[a:z + 1].astype(float) - slope * phone[a:z + 1].astype(float)
        if height < 0:
            below = np.flatnonzero(seg < before - abs(height) / 2)   # первая пачка нового, нижнего уровня
            at = a + below[0] if len(below) else lo[k]
        else:
            below = np.flatnonzero(seg < after - height / 2)         # последняя пачка старого, нижнего уровня
            at = a + below[-1] + 1 if len(below) else lo[k]

        out[at:] -= int(round(height))
    return out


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


def real_rate(stream):
    """Настоящая частота потока по часам датчика, Гц: отсчёты между соседними пачками / время между ними."""
    b = stream["batches"]
    n = b["n"][1:].astype(float)                    # отсчётов от последнего отсчёта прошлой пачки до последнего этой
    dt = np.diff(b["last_ns"]) / 1e9                # с между ними
    restart = (b["flags"][1:] & 1) == 1             # первая пачка после запуска потока

    usable = ~restart & (dt > 0)
    n, dt = n[usable], dt[usable]
    normal = np.abs(n / dt / stream["nominal_fs"] - 1) < 0.2   # без пачек после потерь и остановок часов
    return n[normal].sum() / dt[normal].sum()


# ---------------------------------------------------------------------------
# 4. Общая шкала
# ---------------------------------------------------------------------------

def device_clock(ref):
    """Часы прибора по опорному потоку: время = c + w·ts + shift[пачки].
    Возвращает c, w, last_ns опорных пачек и shift для каждой из них, нс."""
    b = ref["batches"]
    phone = b["phone_ns"].astype(np.int64)
    last = b["last_ns"].astype(np.int64)

    clear = stepless_offset(ref)
    c, w = envelope_line(clear, last)
    removed = (phone - last) - clear     # сколько вычтено из каждой пачки, нс

    # Куски записи без разрывов связи. Ступени внутри куска — подводки часов телефона, они так и остаются вычтенными.
    # Ступень на границе кусков — остановка часов датчика и уход за разрыв: её возвращаем через shift.
    # Каждая вычтенная ступень относится к одному, ближайшему разрыву, если лежит от него не дальше
    # SIDE · WINDOW_S: расстояние считается до конца разрыва, если ступень после него, и до начала — если до.
    new_piece = (np.diff(phone) > GAP_S * 1e9) | ((b["flags"][1:] & 1) == 1)
    starts = np.flatnonzero(new_piece) + 1                          # первая пачка каждого нового куска
    shift = np.zeros(len(phone), dtype=np.int64)
    near = SIDE * WINDOW_S * 1e9
    for e in np.flatnonzero(np.diff(removed)) + 1:                  # пачка, с которой вычтена ступень
        if len(starts) == 0:
            break
        dist = np.where(e >= starts, phone[e] - phone[starts], phone[starts - 1] - phone[e]).astype(float)
        j = np.argmin(np.abs(dist))
        if abs(dist[j]) <= near:                                     # ступень у разрыва — часы датчика
            shift[starts[j]:] += removed[e] - removed[e - 1]

    # Шкала — часы телефона в конце записи, после последней подводки: приборы заканчивают запись вместе,
    # поэтому у обоих она одна и та же
    phone_corrections = removed[-1] - removed[0] - shift[-1]
    shift += phone_corrections
    return c, w, last, shift


def recording_dir(night):
    """Папка записи по коду ночи из nights.yaml (путь там может быть и полным)."""
    nights = yaml.safe_load(NIGHTS_FILE.read_text())["nights"]
    row = next(r for r in nights if r["night"] == night)
    return RECORDINGS / row["recordings"][0]


def load_stream(night, device, stream):
    """Отсчёты одного потока ночи в общей шкале.
    t_ns — время каждого отсчёта, нс; values — значения; columns — их названия;
    fs_hz — частота в секундах общей шкалы; gaps — разрывы (start_ns, end_ns)."""
    rec = read_recording(recording_dir(night), streams={stream, REFERENCE[device]})[device]
    s = rec[stream]
    c, w, ref_last, ref_shift = device_clock(rec[REFERENCE[device]])

    # Время: c + w·ts + сдвиг той опорной пачки, в которую попадает отсчёт.
    # Считается от первого отсчёта, чтобы не терять точность float на числах ~10¹⁸.
    ts = s["ts_device_ns"]
    k = np.clip(np.searchsorted(ref_last, ts), 0, len(ref_last) - 1)
    t0 = int(round(c + w * ts[0]))
    t_ns = t0 + np.round(w * (ts - ts[0])).astype(np.int64) + ref_shift[k]

    fs_hz = real_rate(s) / w
    i = np.flatnonzero(np.diff(t_ns) > 1.5 * 1e9 / fs_hz)   # шаг больше 1,5 обычного — разрыв
    gaps = pd.DataFrame({"start_ns": t_ns[i], "end_ns": t_ns[i + 1]})

    return {"t_ns": t_ns, "values": s["values"], "columns": s["columns"], "fs_hz": fs_hz, "gaps": gaps}



