#!/usr/bin/env python3
"""
Переименование записей, сделанных до 18.10.2026, в нынешний вид.

Раньше часовые файлы назывались по UTC (ppg_20261016_23.bin — это 02:00–02:59 по Москве 17.10),
а время в events.csv было в UTC (…Z). Скрипт:
  * переименовывает файлы по местному часу, как пишет приложение сейчас;
  * вписывает пояс в заголовок файла (байты 10–11, минуты от UTC) — это же и отметка «уже готово»;
  * переводит iso_time в events.csv в местное время с поясом (+03:00).
Пояс берётся из самой сессии: имя папки rec_ГГГГММДД_ЧЧММСС — местное время старта,
а событие recording_start в events.csv хранит то же мгновение в UTC.

  python rename_utc_names.py <папка Recordings или папка сессии> [--dry-run]

Повторный запуск безопасен: уже переименованные файлы (пояс в заголовке не 0) пропускаются.
"""
from __future__ import annotations
import argparse, csv, io, os, re, struct, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

NAME = re.compile(r"^(ppg|acc|gyro)_(\d{8})_(\d{2})(_\d+)?\.bin$")
FOLDER = re.compile(r"^rec_(\d{8}_\d{6})$")
TMP = ".renaming"


def header(path: Path):
    with open(path, "rb") as fh:
        h = fh.read(20)
    if len(h) < 20 or h[:4] != b"VLOG":
        return None
    return struct.unpack("<h", h[10:12])[0]


def session_offset(session: Path) -> timedelta | None:
    """Смещение местного времени телефона от UTC в этой сессии, с точностью до 15 минут."""
    m = FOLDER.match(session.name)
    ev = session / "events.csv"
    if not m or not ev.exists():
        return None
    local_start = datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")
    rows = csv.DictReader(io.StringIO(ev.read_text(encoding="utf-8", errors="replace").replace("\x00", "")))
    for r in rows:
        if r["label"] == "recording_start":
            utc = datetime.fromtimestamp(int(r["phone_unix_ns"]) / 1e9, timezone.utc).replace(tzinfo=None)
            q = round((local_start - utc).total_seconds() / 900) * 900
            return timedelta(seconds=q)
    return None


def plan_session(session: Path, offset: timedelta):
    moves = []
    for f in sorted(session.glob("*.bin")):
        m = NAME.match(f.name)
        if not m or header(f) != 0:
            continue
        utc_hour = datetime.strptime(m.group(2) + m.group(3), "%Y%m%d%H")
        local = utc_hour + offset
        moves.append((f, f"{m.group(1)}_{local:%Y%m%d_%H}{m.group(4) or ''}.bin"))
    return moves


def apply_session(session: Path, offset: timedelta, moves):
    tz_min = int(offset.total_seconds() // 60)
    # 1) все — во временные имена (чтобы новое имя одного не наехало на старое имя другого)
    staged = []
    for f, new in moves:
        tmp = session / (new + TMP)
        os.rename(f, tmp)
        staged.append((tmp, new))
    # 2) пояс в заголовок, затем окончательное имя
    for tmp, new in staged:
        finalize(session, tmp, new, tz_min)


def finalize(session: Path, tmp: Path, new: str, tz_min: int):
    """Пояс в заголовок и окончательное имя; занято (файл новой версии того же часа) — суффикс _2, _3…"""
    with open(tmp, "r+b") as fh:
        fh.seek(10)
        fh.write(struct.pack("<h", tz_min))
    target, n = session / new, 1
    while target.exists():                   # os.rename молча затёр бы чужой файл
        n += 1
        target = session / re.sub(r"\.bin$", f"_{n}.bin", new)
    os.rename(tmp, target)


def fix_events(session: Path, offset: timedelta) -> int:
    ev = session / "events.csv"
    if not ev.exists():
        return 0
    tz = timezone(offset)
    lines = ev.read_text(encoding="utf-8", errors="replace").replace("\x00", "").splitlines(keepends=True)
    changed = 0
    for i, line in enumerate(lines[1:], 1):
        parts = line.split(",", 2)          # phone_unix_ns, iso_time, остальное (там могут быть запятые)
        if len(parts) == 3 and parts[1].endswith("Z") and parts[0].isdigit():
            t = datetime.fromtimestamp(int(parts[0]) / 1e9, tz).replace(microsecond=0)
            parts[1] = t.isoformat()
            lines[i] = ",".join(parts)
            changed += 1
    if changed:
        tmp = ev.with_suffix(".csv" + TMP)
        tmp.write_text("".join(lines), encoding="utf-8")
        os.replace(tmp, ev)
    return changed


def finish_interrupted(session: Path):
    """Если прошлый запуск оборвался между шагами — довести временные имена до конца."""
    for tmp in session.glob("*" + TMP):
        if tmp.name.endswith(".csv" + TMP):
            tmp.unlink()                     # events.csv ещё не заменён — просто убрать недописанное
    left = [(p, p.name[: -len(TMP)]) for p in session.glob("*.bin" + TMP)]
    return left


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root = Path(a.path)
    sessions = [root] if FOLDER.match(root.name) else sorted(p for p in root.iterdir() if FOLDER.match(p.name))
    for s in sessions:
        offset = session_offset(s)
        if offset is None:
            print(f"{s.name}: не понять пояс (нет events.csv / recording_start) — пропускаю")
            continue
        left = finish_interrupted(s)
        moves = plan_session(s, offset)
        tz = f"UTC{int(offset.total_seconds() // 3600):+03d}:{int(offset.total_seconds() % 3600 // 60):02d}"
        if not moves and not left:
            print(f"{s.name}: уже в новом виде ({tz})")
        else:
            print(f"{s.name}: пояс {tz}, файлов к переименованию {len(moves) + len(left)}")
            for f, new in moves[:3] + moves[-1:] if len(moves) > 4 else moves:
                print(f"    {f.name} → {new}")
        if a.dry_run:
            continue
        for tmp, new in left:                    # временные с прошлого раза — довести
            finalize(s, tmp, new, int(offset.total_seconds() // 60))
        if moves:
            apply_session(s, offset, moves)
        n = fix_events(s, offset)
        if n:
            print(f"    events.csv: время переведено в местное в {n} строках")


if __name__ == "__main__":
    sys.exit(main())
