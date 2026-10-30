#!/usr/bin/env python3
"""
Слить свежую копию с телефона в архив на Mac так, чтобы ничего не удалить и не потерять.

  python merge_pull.py <свежая_копия> <архив>      — обе папки вида …/Recordings (или файл app_log.txt)

  новый файл                                        → копируется в архив;
  такой же файл                                     → пропускается;
  на телефоне длиннее, а начало совпадает с архивным → архивный заменяется (запись продолжалась);
  любое другое расхождение                          → архивный не трогается, телефонная версия
                                                      кладётся рядом: <имя>.phone_<дата_время>.
Файлы, которые есть только в архиве (например, session.npz), не трогаются никогда.
Код выхода 0 — всё слито, 2 — были расхождения (подробности напечатаны).
"""
import hashlib
import shutil
import sys
from datetime import datetime
from pathlib import Path


def same_prefix(a: Path, b: Path, n: int) -> bool:
    """Первые n байт файлов a и b совпадают."""
    with open(a, "rb") as fa, open(b, "rb") as fb:
        left = n
        while left > 0:
            k = min(left, 1 << 20)
            if fa.read(k) != fb.read(k):
                return False
            left -= k
    return True


def digest(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def merge_file(src: Path, dst: Path, stamp: str, counts: dict):
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        counts["new"] += 1
        return
    s, d = src.stat().st_size, dst.stat().st_size
    if s == d and digest(src) == digest(dst):
        counts["same"] += 1
        return
    if s > d and same_prefix(src, dst, d):
        tmp = dst.with_name(dst.name + ".tmp_merge")
        shutil.copy2(src, tmp)
        tmp.replace(dst)               # атомарная замена: архивный файл не пропадает и на полпути
        counts["grown"] += 1
        return
    side = dst.with_name(f"{dst.name}.phone_{stamp}")
    shutil.copy2(src, side)
    counts["conflict"] += 1
    print(f"  ! {dst} отличается от телефонного (архив {d} байт, телефон {s} байт) — телефонный сохранён рядом: {side.name}")


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    counts = {"new": 0, "same": 0, "grown": 0, "conflict": 0}
    files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.is_file())
    for f in files:
        merge_file(f, dst if src.is_file() else dst / f.relative_to(src), stamp, counts)
    print(f"  {dst.name}: новых {counts['new']}, без изменений {counts['same']}, "
          f"дописанных {counts['grown']}, расхождений {counts['conflict']}")
    return 2 if counts["conflict"] else 0


if __name__ == "__main__":
    sys.exit(main())
