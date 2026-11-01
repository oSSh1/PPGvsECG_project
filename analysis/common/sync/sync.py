import struct
from pathlib import Path

import numpy as np

HDR = struct.Struct("<4sBBBBHhq")   # 20 байт заголовка файла (h — пояс имени файла, минуты от UTC)
BATCH = struct.Struct("<HHBBq")     # 14 байт заголовка пачки
BATCH_MAGIC = 0xB47C
KINDS = {1: "ppg", 2: "acc", 3: "gyro", 4: "ecg", 5: "hr"}
DEVICES = {0: "Verity Sense", 1: "Polar H10"}   # байт 7 заголовка файла (до 29.10.2026 там всегда 0)
STREAMS = ("ppg", "acc", "gyro", "ecg")
COLUMNS = {("ppg", 4): ["ppg0", "ppg1", "ppg2", "ambient"], ("acc", 3): ["x_mg", "y_mg", "z_mg"],
           ("gyro", 3): ["x_mdps", "y_mdps", "z_mdps"], ("ecg", 1): ["ecg_uv"]}
DEVICE_DIRS = ("Verity", "H10")
FIELDS = ["file", "off", "n", "c", "flags", "phone", "first", "last"]


def scan_bin(path: Path) -> dict:
    data = path.read_bytes()
    if len(data) < HDR.size:
        raise ValueError(f"{path.name}: файл короче заголовка")
    magic, _ver, kind, ch, device, fs, tz_min, created = HDR.unpack_from(data, 0)
    if magic != b"VLOG":
        raise ValueError(f"{path.name}: не файл Verity Logger")
    rows, resyncs, truncated, damaged = [], 0, False, False
    off = HDR.size
    while off + BATCH.size <= len(data):
        bm, n, c, flags, ph = BATCH.unpack_from(data, off)
        rec = 8 + 4 * c
        end = off + BATCH.size + n * rec
        ok = bm == BATCH_MAGIC and n > 0 and 0 < c <= 64 and abs(ph - created) < 30 * 86400 * 10**9
        if ok and end > len(data):
            if not damaged:
                truncated = True                    # недописанный хвост (приложение выгрузили)
                break
            ok = False
        if ok:
            first = struct.unpack_from("<Q", data, off + BATCH.size)[0]
            last = struct.unpack_from("<Q", data, end - rec)[0]
            # оборванная пачка посреди файла: последний отсчёт читается из чужих байтов
            ok = -60 * 10**9 <= last - first <= n * 10**9 + 600 * 10**9
        if not ok:                                  # повреждение: ищем следующую пачку
            if not damaged:
                resyncs += 1
                damaged = True
            nxt = data.find(BATCH_MAGIC.to_bytes(2, "little"), off + 1)
            if nxt < 0:
                break
            off = nxt
            continue
        damaged = False
        rows.append((off + BATCH.size, n, c, flags, ph, first, last))
        off = end
    return {"kind": KINDS.get(kind, f"kind{kind}"), "channels": ch, "nominal_fs": fs, "created": created,
            "device": DEVICES.get(device, f"датчик {device}"),
            "tz_minutes": tz_min, "rows": rows, "resyncs": resyncs, "truncated": truncated}


def read_stream(session: Path, prefix: str) -> dict | None:
    files = list(session.glob(f"{prefix}_*.bin"))
    if not files:
        return None
    # порядок — по времени создания из заголовка, а не по имени: имена по местному часу,
    # а он может повторяться (перевод часов) или прыгать (смена пояса)
    parts = [scan_bin(f) for f in files]
    order = sorted(range(len(files)), key=lambda i: (parts[i]["created"], files[i].name))
    files, parts = [files[i] for i in order], [parts[i] for i in order]
    rows = [(i, *r) for i, p in enumerate(parts) for r in p["rows"]]
    channels = parts[0]["channels"]
    other = {}
    a = np.array(rows, dtype=np.int64).reshape(-1, len(FIELDS))
    m = {k: a[:, j] for j, k in enumerate(FIELDS)}
    if rows:
        # каналов в пачке может быть разное число (у PPG бывают кадры другого типа) — берём основное
        weight = np.bincount(m["c"], weights=m["n"])
        channels = int(np.argmax(weight))
        other = {int(c): int(w) for c, w in enumerate(weight) if w and c != channels}
    b = {k: v[m["c"] == channels] for k, v in m.items()}

    dt = np.dtype([("ts", "<u8"), ("v", "<i4", (channels,))])
    ts_parts, v_parts = [], []
    for fi in np.unique(b["file"]):
        data = files[fi].read_bytes()
        for j in np.flatnonzero(b["file"] == fi):
            r = np.frombuffer(data, dtype=dt, count=int(b["n"][j]), offset=int(b["off"][j]))
            ts_parts.append(r["ts"])
            v_parts.append(r["v"])
    return {
        "name": prefix, "device": parts[0]["device"], "nominal_fs": parts[0]["nominal_fs"],
        "tz_minutes": sorted({p["tz_minutes"] for p in parts}),
        "columns": COLUMNS.get((prefix, channels), [f"ch{i}" for i in range(channels)]),
        "ts_device_ns": np.concatenate(ts_parts).astype(np.int64) if ts_parts else np.zeros(0, np.int64),
        "values": np.concatenate(v_parts) if v_parts else np.zeros((0, channels), np.int32),
        "batches": {"n": b["n"], "start": np.r_[0, np.cumsum(b["n"])[:-1]] if len(b["n"]) else b["n"], "flags": b["flags"],
                    "phone_ns": b["phone"], "first_ns": b["first"], "last_ns": b["last"]},
        "resyncs": sum(p["resyncs"] for p in parts),
        "truncated_files": [f.name for f, p in zip(files, parts) if p["truncated"]],
        "other_channels": other,
    }


def read_session(path, streams=STREAMS) -> dict:
    """Папка одного датчика: {"ppg": …, "acc": …, "gyro": …, "ecg": …}; потока нет — значение None."""
    return {prefix: read_stream(Path(path), prefix) for prefix in streams}


def read_recording(path, streams=STREAMS) -> dict:
    """Вся запись: {"Verity": read_session(…/Verity), "H10": read_session(…/H10)} — какие датчики писали.
    Старую сессию одного датчика (rec_… или h10_… до 30.10.2026) возвращает под ключом её датчика."""
    p = Path(path)
    subs = [p / d for d in DEVICE_DIRS if (p / d).is_dir()]
    if subs:
        return {d.name: read_session(d, streams) for d in subs}
    s = read_session(p, streams)
    present = [st for st in s.values() if st is not None]
    name = "H10" if present and present[0]["device"] == "Polar H10" else "Verity"
    return {name: s}


rec = read_recording('/Users/osh1/Desktop/30.10.2026')
print(list(rec["Verity"]["ppg"]))
