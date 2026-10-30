#!/usr/bin/env python3
"""
Минимальное чтение одного файла Verity Logger: байты → числа. Больше ничего —
ни склейки файлов, ни учёта дрейфа, ни перевода времени в реальное (это делаешь сам;
полная версия с этой логикой — vlog_read_full.py).

  python vlog_read.py <файл.bin>       — показать заголовок и первую пачку

Из Python:
  from vlog_read import read_file
  header, batches = read_file("ppg_20261018_03.bin")
  batches[0]["t_device_ns"], batches[0]["values"], batches[0]["phone_ns"]

Как устроен файл (все числа little-endian — младший байт первым, как в ARM и x86):

  заголовок файла, 20 байт:
    "VLOG" (4 байта) | версия u8 | вид u8 (1 PPG, 2 ACC, 3 GYRO, 4 ECG, 5 HR) | каналов u8 |
    датчик u8 (0 Verity Sense, 1 Polar H10) |
    номинальная частота u16 | пояс i16 (минуты от UTC) | время создания i64 (нс Unix)

  дальше пачки подряд до конца файла; каждая:
    магия u16 = 0xB47C | отсчётов u16 | каналов u8 | флаги u8 | время телефона i64 (нс Unix)   ← 14 байт
    затем отсчёты: [время датчика u64 (нс от 2000-01-01)] [канал i32] × каналов                   ← 8 + 4·каналов байт каждый

  ECG (H10) — один канал, микровольты. HR (H10) — каналы пульс уд/мин | RR мс | контакт (1/0/−1),
  отсчёт — один RR-интервал; своего времени у пульса нет, в поле времени лежит время телефона (нс Unix).

Буквы в строках формата struct: < little-endian, s строка байт, B u8, H u16, h i16, q i64, Q u64, i i32.
"""
import struct
import sys
import numpy as np

FILE_HEADER = struct.Struct("<4sBBBBHhq")   # 4+1+1+1+1+2+2+8 = 20 байт
BATCH_HEADER = struct.Struct("<HHBBq")      # 2+2+1+1+8 = 14 байт
BATCH_MAGIC = 0xB47C


def read_file(path):
    data = open(path, "rb").read()          # весь файл — одна строка байт

    magic, version, kind, channels, device, nominal_hz, tz_minutes, created_ns = FILE_HEADER.unpack_from(data, 0)
    if magic != b"VLOG":
        raise ValueError(f"{path}: не файл Verity Logger")
    header = {"version": version, "kind": {1: "ppg", 2: "acc", 3: "gyro", 4: "ecg", 5: "hr"}.get(kind, kind),
              "device": {0: "Verity Sense", 1: "Polar H10"}.get(device, device),
              "channels": channels, "nominal_hz": nominal_hz, "tz_minutes": tz_minutes, "created_ns": created_ns}

    batches = []
    off = FILE_HEADER.size                  # указатель: сколько байт уже прочитали
    while off + BATCH_HEADER.size <= len(data):
        magic, n, ch, flags, phone_ns = BATCH_HEADER.unpack_from(data, off)
        if magic != BATCH_MAGIC:            # сюда попадаем только при повреждении файла
            raise ValueError(f"{path}: на байте {off} нет начала пачки")
        off += BATCH_HEADER.size

        # Один отсчёт = 8 байт времени + 4 байта на каждый канал. Описываем эту раскладку
        # «типом записи» numpy — и он разрежет байты на поля сам, без цикла по отсчётам.
        sample = np.dtype([("t_device_ns", "<u8"), ("values", "<i4", (ch,))])
        size = n * sample.itemsize
        if off + size > len(data):          # пачка не дописана (приложение закрыли посреди записи)
            break
        s = np.frombuffer(data, dtype=sample, count=n, offset=off)
        batches.append({
            "phone_ns": phone_ns,                  # время телефона при приёме пачки, нс Unix
            "flags": flags,                        # бит 0 = первая пачка после запуска потока
            "t_device_ns": s["t_device_ns"],       # (n,)   время датчика каждого отсчёта
            "values": s["values"],                 # (n, ch) значения каналов
        })
        off += size
    return header, batches


if __name__ == "__main__":
    header, batches = read_file(sys.argv[1])
    print("заголовок:", header)
    print("пачек:", len(batches), "| отсчётов:", sum(len(b["t_device_ns"]) for b in batches))
    b = batches[0]
    print("первая пачка: время телефона", b["phone_ns"], "| флаги", b["flags"], "| отсчётов", len(b["t_device_ns"]))
    for t, v in zip(b["t_device_ns"][:3], b["values"][:3]):
        print("   время датчика", int(t), "значения", list(map(int, v)))
