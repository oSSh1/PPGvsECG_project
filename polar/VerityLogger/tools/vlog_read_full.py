#!/usr/bin/env python3
"""
Чтение записей Verity Logger. С 30.10.2026 одна запись — одна папка Recordings/rec_<время>/ с подпапками
Verity/ и H10/ (какие датчики писали); раньше — Recordings/rec_.../ (Verity) и Recordings/h10_.../ (H10) рядом.
Скрипту можно дать и папку записи, и подпапку датчика.

  python vlog_read_full.py <папка_сессии>                — сводка: охват, частота, разрывы, время, отметки
  python vlog_read_full.py <папка_сессии> --npz          — плюс session.npz (numpy, быстро и компактно)
  python vlog_read_full.py <папка_сессии> --csv          — плюс ppg.csv, acc.csv, gyro.csv (за неделю — десятки ГБ)
  python vlog_read_full.py <папка> --from 2026-10-17T22:00 --to 2026-10-18T08:00 --npz   — только кусок

Время в --from/--to без пояса считается местным временем этого компьютера.
Сводка читает только заголовки пачек и быстро работает даже на недельной записи.
Отсчёты целиком (неделя PPG 176 Гц — около 3.5 ГБ в памяти) загружаются только для --npz/--csv;
для длинных записей бери кусок через --from/--to.

Из Python:
  from vlog_read_full import read_session
  s = read_session("rec_20261016_230000", t_from="2026-10-17T22:00", t_to="2026-10-18T08:00")
  s["ppg"]["t_unix_ns"], s["ppg"]["values"]   # values: (N, 4) — ppg0, ppg1, ppg2, ambient
  s["ppg"]["ts_device_ns"]                     # время датчика — для интервалов (ВСР) внутри сегмента
  s["acc"]["values"]                           # (N, 3) — x, y, z в мили-g
  s["gyro"]["values"]                          # (N, 3) — x, y, z в милли-градусах/с (None, если не писался)

  r = read_recording("rec_20261030_230500")    # вся запись: r["Verity"], r["H10"] — как read_session
  h = read_session("rec_20261030_230500/H10")  # один датчик
  h["ecg"]["t_unix_ns"], h["ecg"]["values"]    # (N, 1) — ЭКГ в микровольтах, 130 Гц
  h["acc"]["values"]                           # (N, 3) — акселерометр H10 в мили-g
  h["hr"]["t_unix_ns"], h["hr"]["values"]      # (M, 3) — пульс уд/мин, RR мс (0 — в уведомлении RR нет),
                                               #          контакт (1/0/−1); время — время телефона при приёме

Откуда время. У каждого отсчёта есть время датчика (его кварц, нс от 2000-01-01): датчик ставит
метку последнему отсчёту кадра, остальные SDK раскладывает равномерно от метки прошлого кадра.
У каждой пачки есть время телефона при приёме (NTP). Разность «телефон − датчик» = сдвиг часов
плюс задержка BLE, а задержка бывает только положительной. Поэтому сдвиг берётся по нижней огибающей
(пачки с минимальной задержкой) в окнах по 2 минуты и линейно интерполируется: уход кварца
учитывается, всплески задержки на время не влияют.

Часы телефона. Между синхронизациями часы iPhone уходят на десятки ppm, а при синхронизации iOS
переставляет их скачком (за ночь — около десятка скачков до ±0.3 с). Кварц датчика так не прыгает,
поэтому устойчивый скачок нижней огибающей — это часы телефона: огибающая строится отдельно до и после
него, а сдвиг меняется ступенькой в месте скачка. Два датчика, записанные одним телефоном, видят скачок
в один момент и остаются сведены между собой (кроме одной пачки перед скачком); t_unix_ns же — это
время по часам iPhone, до ±0.3 с от настоящего UTC за ночь (для сведения с ПСГ — синхро-стук).

Что исправляется. Если кадр по BLE потерялся или поток перезапускался без обрыва связи, SDK
растягивает отсчёты следующего кадра на всю дыру. Такие пачки пересчитываются от метки
последнего отсчёта с обычным шагом — дыра остаётся перед ними, где она и была. Так же
пересчитывается первая пачка после каждого запуска потока: её SDK раскладывает по номинальной
частоте, а настоящая отличается (ACC H10 «50 Гц» = 53.8 Гц). За первой и последней опорной пачкой
сдвиг продолжается по наклону ухода кварца, а не держится постоянным.

HR (пульс и RR-интервалы H10 по стандартному сервису пульса) своего времени не имеет: RR-интервалы
точные (их меряет сам H10), а время уведомления — время телефона при приёме, и RR приходит через
2–3.5 с после удара. Сводить RR с ЭКГ — по последовательности интервалов, а не по времени.

Имена файлов: ppg_20261017_02.bin — PPG с 02:00 до 02:59 по местному времени телефона (пояс записан
в заголовке файла). Файлы, записанные до 18.10.2026, названы по UTC. Порядок читалка берёт из заголовков.

Формат файлов описан в Storage.swift (RecordingWriter).
"""
import argparse, csv, io, struct, sys
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np

HDR = struct.Struct("<4sBBBBHhq")   # 20 байт заголовка файла (h — пояс имени файла, минуты от UTC)
BATCH = struct.Struct("<HHBBq")     # 14 байт заголовка пачки
BATCH_MAGIC = 0xB47C
FLAG_STREAM_START = 1               # первая пачка после запуска потока
KINDS = {1: "ppg", 2: "acc", 3: "gyro", 4: "ecg", 5: "hr"}
DEVICES = {0: "Verity Sense", 1: "Polar H10"}   # байт 7 заголовка файла (до 29.10.2026 там всегда 0)
STREAMS = ("ppg", "acc", "gyro", "ecg", "hr")
COLUMNS = {("ppg", 4): ["ppg0", "ppg1", "ppg2", "ambient"], ("acc", 3): ["x_mg", "y_mg", "z_mg"],
           ("gyro", 3): ["x_mdps", "y_mdps", "z_mdps"], ("ecg", 1): ["ecg_uv"],
           ("hr", 3): ["hr_bpm", "rr_ms", "contact"]}
POLAR_EPOCH_NS = 946_684_800 * 10**9
RUN_GAP_S = 1.0     # дыра больше этого во времени датчика — поток перезапускался, новый кусок
WINDOW_S = 120      # окно нижней огибающей сдвига «телефон − датчик» (в окне сотни пачек даже у H10)
FINE_S = 20         # окно для поиска скачков часов телефона
STEP_MS = 20        # скачок нижней огибающей больше этого и устойчивый — iOS переставила часы телефона
JUMP_S = 2.0        # сдвиг между кусками изменился больше этого — часы датчика переставлены
FIELDS = ["file", "off", "n", "c", "flags", "phone", "first", "last"]


# ---------------- разбор файлов ----------------

def scan_bin(path: Path) -> dict:
    """Пачки файла без загрузки отсчётов: где лежат, сколько отсчётов и каналов, флаги, время."""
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


def scan_stream(session: Path, prefix: str) -> dict | None:
    files = list(session.glob(f"{prefix}_*.bin"))
    if not files:
        return None
    # порядок — по времени создания из заголовка, а не по имени: имена по местному часу,
    # а он может повторяться (перевод часов) или прыгать (смена пояса)
    parts = [scan_bin(f) for f in files]
    order = sorted(range(len(files)), key=lambda i: (parts[i]["created"], files[i].name))
    files, parts = [files[i] for i in order], [parts[i] for i in order]
    rows = [(i, *r) for i, p in enumerate(parts) for r in p["rows"]]
    st = {"name": prefix, "files": files, "nominal_fs": parts[0]["nominal_fs"],
          "device": parts[0]["device"],
          "tz_minutes": sorted({p["tz_minutes"] for p in parts}),
          "resyncs": sum(p["resyncs"] for p in parts),
          "truncated_files": [f.name for f, p in zip(files, parts) if p["truncated"]]}
    if not rows:
        st.update(channels=parts[0]["channels"], batches=None, timeline=None, other_channels={})
        return st
    a = np.array(rows, dtype=np.int64)
    m = {k: a[:, j] for j, k in enumerate(FIELDS)}
    # каналов в пачке может быть разное число (у PPG бывают кадры другого типа) — берём основное
    weight = np.bincount(m["c"], weights=m["n"])
    main = int(np.argmax(weight))
    st["channels"] = main
    st["other_channels"] = {int(c): int(w) for c, w in enumerate(weight) if w and c != main}
    sel = m["c"] == main
    st["batches"] = {k: v[sel] for k, v in m.items()}
    # у пульса H10 нет времени датчика (в поле времени — время телефона): шкалу не строим
    st["timeline"] = None if prefix == "hr" else timeline(st["batches"], st["nominal_fs"])
    return st


# ---------------- время ----------------

def sparse_ok(g: np.ndarray, lows: np.ndarray) -> np.ndarray:
    """Какие окна годятся в опоры: в окне не меньше четверти обычного числа пачек. Минимум задержки по
    горстке пачек (неполное окно на краю записи) завышен на миллисекунды — такое окно опорой не берётся,
    сдвиг там продолжается по наклону. Если годных нет (короткая запись) — берутся все."""
    cnt = np.bincount(g)
    ok = cnt[g[lows]] >= max(20, 0.25 * np.median(cnt[cnt > 0]))
    return ok if ok.any() else np.ones(len(lows), bool)


def phone_steps(Ls: np.ndarray, Rs: np.ndarray) -> list[tuple[int, int]]:
    """Скачки часов телефона в пачках, упорядоченных по времени датчика: [(номер первой пачки нового уровня,
    величина скачка в нс)]. Часы iPhone между синхронизациями уходят на десятки ppm, а при синхронизации
    iOS переставляет их скачком (за ночь — около десятка скачков до ±0.3 с). Кварц датчика так не прыгает,
    поэтому устойчивое изменение нижней огибающей «телефон − датчик» больше STEP_MS — это часы телефона."""
    if len(Ls) < 100:
        return []
    g = (Ls - Ls[0]) // int(FINE_S * 1e9)
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    rel = Rs - Rs.min()
    mins = np.minimum.reduceat(rel, starts).astype(float)
    cnt = np.diff(np.r_[starts, len(Rs)])
    keep = cnt >= 5                                    # окна с горсткой пачек минимум не показывают
    starts, mins = starts[keep], mins[keep]
    m, thr = 4, STEP_MS * 1e6
    if len(mins) < 2 * m + 1:
        return []
    jump = np.full(len(mins), 0.0)
    for b in range(m, len(mins) - m + 1):             # уровень после границы b минус уровень до неё
        jump[b] = np.median(mins[b:b + m]) - np.median(mins[b - m:b])
    steps = []
    b = m
    while b < len(mins) - m + 1:
        if abs(jump[b]) > thr:
            hi = min(len(mins) - m + 1, b + 2 * m)
            bb = b + int(np.argmax(np.abs(jump[b:hi])))    # самая резкая граница в окрестности
            old, new = np.median(mins[bb - m:bb]), np.median(mins[bb:bb + m])
            eps = max(3e6, 0.1 * abs(new - old))         # запас на погрешность уровней
            lo_i = starts[bb - 1]
            hi_i = starts[bb + 1] if bb + 1 < len(starts) else len(rel)
            seg = rel[lo_i:hi_i].astype(float)
            if new < old:      # вниз: первая пачка ниже старого уровня — точно уже после скачка
                hit = np.flatnonzero(seg < old - eps)
                at = lo_i + (int(hit[0]) if len(hit) else starts[bb] - lo_i)
            else:              # вверх: последняя пачка ниже нового уровня — точно ещё до скачка
                hit = np.flatnonzero(seg < new - eps)
                at = lo_i + (int(hit[-1]) + 1 if len(hit) else starts[bb] - lo_i)
            steps.append((int(at), int(round(new - old))))
            b = bb + m                                     # следующий скачок — не ближе m окон
        else:
            b += 1
    return steps


def offset_model(L: np.ndarray, R: np.ndarray, window: int):
    """Сдвиг «телефон − датчик» (нс) для каждой пачки: нижняя огибающая отдельно на каждом участке между
    скачками часов телефона, на скачке — ступенька, а не плавный переход на минуты. Тогда два датчика,
    записанные одним телефоном, остаются сведены между собой и через скачок: оба видят его в один момент.
    Возвращает сдвиги, опоры (L, R без скачков — для оценки ухода кварца) и скачки [(L, величина)]."""
    o = np.argsort(L, kind="stable")
    Ls, Rs = L[o], R[o]
    steps = phone_steps(Ls, Rs)
    bounds = [0] + [at for at, _ in steps] + [len(Ls)]
    off_s = np.empty(len(Ls), np.int64)
    aL, aR = [], []
    cum = 0
    for k in range(len(bounds) - 1):
        a, z = bounds[k], bounds[k + 1]
        if z <= a:
            continue
        Lg, Rg = Ls[a:z], Rs[a:z]
        lows = envelope_anchors(Lg, Rg, window)
        ref = Rg[lows[0]]
        x = (Lg[lows] - Lg[0]).astype(float)
        y = (Rg[lows] - ref).astype(float)
        off_s[a:z] = ref + np.round(interp_extrap((Lg - Lg[0]).astype(float), x, y)).astype(np.int64)
        if k > 0:
            cum += steps[k - 1][1]
        aL.append(Lg[lows])
        aR.append(Rg[lows] - cum)
    off = np.empty(len(L), np.int64)
    off[o] = off_s
    return off, (np.concatenate(aL), np.concatenate(aR)), [(int(Ls[at]), size) for at, size in steps]


def envelope_anchors(L: np.ndarray, R: np.ndarray, window: int) -> np.ndarray:
    """Опорные пачки нижней огибающей R(L) = «телефон − датчик»: в каждом окне — пачка с наименьшей
    задержкой BLE. Два прохода: во втором минимум ищется после вычитания огибающей первого. Иначе при уходе
    кварца R внутри окна наклонён, минимум R съезжает к краю окна и захватывает пачку с задержкой больше
    минимальной (у H10, где пачек меньше, — до 1–2 мс ошибки). Возвращает номера опор по возрастанию L."""
    x0 = L.min()
    g = (L - x0) // window
    xf = (L - x0).astype(float)

    def pick(score):
        order = np.lexsort((score, g))
        lows = order[np.r_[True, g[order][1:] != g[order][:-1]]]
        lows = lows[sparse_ok(g, lows)]
        return lows[np.argsort(L[lows])]

    rel = (R - R.min()).astype(float)                 # R — нс порядка 1e18: в float только относительные
    lows = pick(rel)
    if len(lows) >= 2:
        lows = pick(rel - interp_extrap(xf, xf[lows], rel[lows]))
    return lows


def interp_extrap(x: np.ndarray, ax: np.ndarray, ay: np.ndarray) -> np.ndarray:
    """Сдвиг «телефон − датчик» между опорными пачками — линейно; до первой и после последней опоры —
    продолжение по наклону у этого края (по двум крайним опорам: уход кварца бывает неравномерным),
    а не постоянное значение: иначе на краях записи ошибка растёт как уход × расстояние до опоры
    (до 9 мс при 30 ppm и опорах раз в 5 минут). Опоры ближе минуты друг к другу — наклон по всем опорам."""
    y = np.interp(x, ax, ay)
    if len(ax) < 2 or ax[-1] - ax[0] < 60e9:
        return y
    glob = np.polyfit((ax - ax[0]) / 1e9, ay, 1)[0] / 1e9

    def slope(i, j):
        dx = ax[j] - ax[i]
        return (ay[j] - ay[i]) / dx if dx >= 60e9 else glob

    lo, hi = x < ax[0], x > ax[-1]
    y[lo] = ay[0] + slope(0, 1) * (x[lo] - ax[0])
    y[hi] = ay[-1] + slope(-2, -1) * (x[hi] - ax[-1])
    return y


def timeline(b: dict, nominal_fs: int) -> dict:
    """Время по пачкам: куски потока, исправленный шаг, сдвиг датчик→Unix, сегменты часов."""
    n, flags, phone, first, last = b["n"], b["flags"], b["phone"], b["first"], b["last"]
    nb = len(n)
    # 1. куски непрерывного потока: запуск потока, дыра или время назад
    cut = np.ones(nb, bool)
    if nb > 1:
        gap = first[1:] - last[:-1]
        cut[1:] = (((flags[1:] & FLAG_STREAM_START) != 0) | (gap <= 0) | (gap > RUN_GAP_S * 1e9)
                   | (last[1:] <= last[:-1]))
    starts = np.flatnonzero(cut)
    stops = np.r_[starts[1:], nb]
    # 2. шаг отсчётов в куске; пачки с растянутым или сжатым шагом — пересчитать от последнего отсчёта
    spacing = np.full(nb, np.nan)
    multi = n > 1
    spacing[multi] = (last[multi] - first[multi]) / (n[multi] - 1)
    overall = np.nanmedian(spacing) if multi.any() else 1e9 / max(nominal_fs, 1)
    step = np.empty(nb)
    for a, z in zip(starts, stops):
        s = spacing[a:z][~np.isnan(spacing[a:z])]
        step[a:z] = np.median(s) if len(s) >= 3 else overall
    with np.errstate(invalid="ignore"):
        bad = multi & ((spacing < 0.5 * step) | (spacing > 1.5 * step))
        # первая пачка куска (запуск потока): SDK раскладывает её отсчёты по НОМИНАЛЬНОЙ частоте, а настоящая
        # другая (ACC «50 Гц» у H10 = 53.8 Гц) — у первых отсчётов пачки до 50 мс ошибки. Метка последнего
        # отсчёта точная — пересчитать от неё с настоящим шагом куска
        first_of_run = np.zeros(nb, bool)
        first_of_run[starts] = True
        bad |= multi & first_of_run & (np.abs(spacing / step - 1) > 0.0005)
    first_fix = np.where(bad, last - np.round((n - 1) * step).astype(np.int64), first)
    # 3. сдвиг «телефон − датчик» по нижней огибающей в окнах WINDOW_S, линейно между окнами
    raw = phone - last
    off = np.empty(nb, np.int64)
    anchors = []
    window = int(WINDOW_S * 1e9)
    steps = []
    for a, z in zip(starts, stops):
        off[a:z], anc, st = offset_model(last[a:z], raw[a:z], window)
        anchors.append(anc)
        steps += st
    # 4. сегменты: соседние куски с близким сдвигом идут по одним и тем же непрерывным часам
    seg = np.zeros(len(starts), int)
    for r in range(1, len(starts)):
        jump = abs(int(off[starts[r]]) - int(off[stops[r - 1] - 1])) > JUMP_S * 1e9
        seg[r] = seg[r - 1] + int(jump)
    return {"starts": starts, "stops": stops, "step": step, "bad": bad, "first_fix": first_fix,
            "stretched": bad & ~first_of_run, "phone_steps": steps,
            "off": off, "latency": raw - off, "run_segment": seg, "anchors": anchors}


def unify_clock(streams: list[dict]):
    """Один перевод «время датчика → Unix» на все потоки.

    PPG, ACC и гироскоп идут по одним часам датчика, а сдвиг до телефона по отдельности оценивается хуже
    у потоков с редкими длинными кадрами (ACC — 1.9 с, гироскоп — 2.8 с): ошибка до десятков мс, а на
    коротких кусках — до сотен. Поэтому нижняя огибающая строится по пачкам всех потоков сразу.
    """
    items = []                                   # (поток, номера пачек, типичный сдвиг) для каждого сегмента часов
    for st in streams:
        tl = st["timeline"]
        seg = np.repeat(tl["run_segment"], tl["stops"] - tl["starts"])
        for sg in np.unique(seg):
            idx = np.flatnonzero(seg == sg)
            items.append((st, idx, float(np.median(tl["off"][idx]))))
    groups = []                                  # сегменты разных потоков с одинаковым сдвигом — одни и те же часы
    for it in sorted(items, key=lambda x: x[2]):
        if groups and abs(it[2] - groups[-1][0][2]) < JUMP_S * 1e9:
            groups[-1].append(it)
        else:
            groups.append([it])
    window = int(WINDOW_S * 1e9)
    for group in groups:
        L = np.concatenate([st["batches"]["last"][idx] for st, idx, _ in group])
        R = np.concatenate([(st["batches"]["phone"] - st["batches"]["last"])[idx] for st, idx, _ in group])
        off, (AL, AR), steps = offset_model(L, R, window)
        pos = 0
        for st, idx, _ in group:
            tl, last = st["timeline"], st["batches"]["last"]
            tl["off"][idx] = off[pos:pos + len(idx)]
            pos += len(idx)
            tl["latency"][idx] = (st["batches"]["phone"] - last)[idx] - tl["off"][idx]
            tl["phone_steps"] = steps
            for r in np.unique(np.repeat(np.arange(len(tl["starts"])), tl["stops"] - tl["starts"])[idx]):
                a0, z0 = last[tl["starts"][r]], last[tl["stops"][r] - 1]
                keep = (AL >= a0) & (AL <= z0)
                if keep.sum() >= 1:
                    tl["anchors"][r] = (AL[keep], AR[keep])


def segments(st: dict) -> list[dict]:
    """Сегменты с непрерывными часами датчика: длина, сдвиг, уход кварца."""
    b, tl = st["batches"], st["timeline"]
    out = []
    for s in range(int(tl["run_segment"].max()) + 1):
        runs = np.flatnonzero(tl["run_segment"] == s)
        a, z = tl["starts"][runs[0]], tl["stops"][runs[-1]]
        L = np.concatenate([tl["anchors"][r][0] for r in runs])
        R = np.concatenate([tl["anchors"][r][1] for r in runs])
        span = (b["last"][z - 1] - tl["first_fix"][a]) / 1e9
        drift = float("nan")
        if len(L) >= 3 and (L[-1] - L[0]) > 600e9:
            slope = np.polyfit((L - L[0]) / 1e9, (R - R[0]) / 1e9, 1)[0]
            drift = -slope * 1e6        # сдвиг убывает — часы датчика спешат
        out.append({"batch_start": int(a), "batch_stop": int(z), "runs": len(runs), "span_s": span,
                    "t_start_ns": int(tl["first_fix"][a] + tl["off"][a]),
                    "offset_ns": int(tl["off"][a]), "drift_ppm": drift})
    return out


# ---------------- загрузка отсчётов ----------------

def load_samples(st: dict, t_from_ns: int | None = None, t_to_ns: int | None = None) -> dict:
    b, tl, ch = st["batches"], st["timeline"], st["channels"]
    t0 = tl["first_fix"] + tl["off"]
    t1 = b["last"] + tl["off"]
    pick = np.ones(len(t0), bool)
    if t_from_ns is not None:
        pick &= t1 >= t_from_ns
    if t_to_ns is not None:
        pick &= t0 <= t_to_ns
    idx = np.flatnonzero(pick)
    dt = np.dtype([("ts", "<u8"), ("v", "<i4", (ch,))])
    ts_parts, v_parts = [], []
    for fi in np.unique(b["file"][idx]):
        data = st["files"][fi].read_bytes()
        for j in idx[b["file"][idx] == fi]:
            r = np.frombuffer(data, dtype=dt, count=int(b["n"][j]), offset=int(b["off"][j]))
            ts_parts.append(r["ts"])
            v_parts.append(r["v"])
    if not ts_parts:
        return {"ts_device_ns": np.zeros(0, np.int64), "t_unix_ns": np.zeros(0, np.int64),
                "values": np.zeros((0, ch), np.int32)}
    ts = np.concatenate(ts_parts).astype(np.int64)
    vals = np.concatenate(v_parts)
    n_sel = b["n"][idx]
    rep = np.repeat(np.arange(len(idx)), n_sel)
    bad = tl["bad"][idx][rep]
    if bad.any():   # растянутые SDK пачки: от последнего отсчёта назад с обычным шагом
        k = np.arange(len(ts)) - np.repeat(np.cumsum(n_sel) - n_sel, n_sel)
        last, step, n_s = b["last"][idx][rep], tl["step"][idx][rep], n_sel[rep]
        ts[bad] = last[bad] - np.round((n_s[bad] - 1 - k[bad]) * step[bad]).astype(np.int64)
    t_unix = ts + tl["off"][idx][rep]
    keep = np.ones(len(ts), bool)
    if t_from_ns is not None:
        keep &= t_unix >= t_from_ns
    if t_to_ns is not None:
        keep &= t_unix <= t_to_ns
    return {"ts_device_ns": ts[keep], "t_unix_ns": t_unix[keep], "values": vals[keep]}


def load_phone_timed(st: dict, t_from_ns: int | None = None, t_to_ns: int | None = None) -> dict:
    """Пульс H10: отсчёт — один RR-интервал, время — время телефона при приёме уведомления."""
    b, ch = st["batches"], st["channels"]
    dt = np.dtype([("ts", "<u8"), ("v", "<i4", (ch,))])
    ts_parts, v_parts = [], []
    for fi in np.unique(b["file"]):
        data = st["files"][fi].read_bytes()
        for j in np.flatnonzero(b["file"] == fi):
            r = np.frombuffer(data, dtype=dt, count=int(b["n"][j]), offset=int(b["off"][j]))
            ts_parts.append(r["ts"])
            v_parts.append(r["v"])
    t = np.concatenate(ts_parts).astype(np.int64) if ts_parts else np.zeros(0, np.int64)
    v = np.concatenate(v_parts) if v_parts else np.zeros((0, ch), np.int32)
    keep = np.ones(len(t), bool)
    if t_from_ns is not None:
        keep &= t >= t_from_ns
    if t_to_ns is not None:
        keep &= t <= t_to_ns
    return {"t_unix_ns": t[keep], "values": v[keep]}


def parse_time(s: str | None) -> int | None:
    if s is None:
        return None
    t = datetime.fromisoformat(s)
    if t.tzinfo is None:
        t = t.astimezone()          # без пояса — местное время компьютера
    return int(t.timestamp() * 1e9)


def read_session(path, t_from=None, t_to=None, load=True) -> dict:
    session = Path(path)
    out = {"events": read_events(session)}
    for prefix in STREAMS:
        st = scan_stream(session, prefix)
        if st is not None:
            st["columns"] = COLUMNS.get((prefix, st["channels"]), [f"ch{i}" for i in range(st["channels"])])
        out[prefix] = st
    present = [out[k] for k in STREAMS if out[k] is not None and out[k]["batches"] is not None]
    clocked = [st for st in present if st["timeline"] is not None]
    if len(clocked) > 1:            # потоки одной сессии — один датчик и одни часы
        unify_clock(clocked)
    if load:
        for st in present:
            if st["timeline"] is None:
                st.update(load_phone_timed(st, parse_time(t_from), parse_time(t_to)))
            else:
                st.update(load_samples(st, parse_time(t_from), parse_time(t_to)))
    return out


DEVICE_DIRS = ("Verity", "H10")


def device_dirs(path) -> list[Path]:
    """Подпапки датчиков в папке записи (новый вид); пусто — это сама папка датчика (или старая сессия)."""
    p = Path(path)
    return [p / d for d in DEVICE_DIRS if (p / d).is_dir()]


def read_recording(path, t_from=None, t_to=None, load=True) -> dict:
    """Вся запись: {"Verity": read_session(…/Verity), "H10": read_session(…/H10)} — какие датчики писали.
    Старую сессию одного датчика (rec_… или h10_… до 30.10.2026) возвращает под ключом её датчика."""
    subs = device_dirs(path)
    if subs:
        return {d.name: read_session(d, t_from, t_to, load) for d in subs}
    s = read_session(path, t_from, t_to, load)
    present = [s[k] for k in STREAMS if s[k] is not None]
    name = "H10" if present and present[0].get("device") == "Polar H10" else "Verity"
    return {name: s}


def read_events(session: Path) -> list[dict]:
    f = session / "events.csv"
    if not f.exists():
        return []
    # ранние версии приложения могли оставить в строке нулевой байт из ответа датчика
    text = f.read_text(encoding="utf-8", errors="replace").replace("\x00", "")
    return list(csv.DictReader(io.StringIO(text)))


# ---------------- сводка ----------------

def fmt_dur(sec: float) -> str:
    sec = int(round(sec))
    d, r = divmod(sec, 86400); h, r = divmod(r, 3600); m, s = divmod(r, 60)
    return (f"{d} д " if d else "") + f"{h:02d}:{m:02d}:{s:02d}"


def fmt_t(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def num(x) -> str:
    return f"{int(x):,}".replace(",", " ")


def summarize_hr(st: dict, top: int = 5):
    """Пульс H10: сколько уведомлений и RR, контакт с кожей, разрывы по времени телефона."""
    b = st["batches"]
    t = b["phone"]
    vals = load_phone_timed(st)["values"]
    hr, rr, contact = vals[:, 0], vals[:, 1], vals[:, 2]
    print(f"\nHR ({st['device']}): файлов {len(st['files'])}, уведомлений {num(len(b['n']))}, "
          f"RR-интервалов {num(int(np.sum(rr > 0)))}")
    print(f"  {fmt_t(t[0])} — {fmt_t(t[-1])}, охват {fmt_dur((t[-1] - t[0]) / 1e9)} (время телефона при приёме)")
    ok = rr > 0
    if ok.any():
        print(f"  пульс: медиана {np.median(hr[hr > 0]):.0f} уд/мин; RR: медиана {np.median(rr[ok]):.0f} мс, "
              f"от {rr[ok].min()} до {rr[ok].max()} мс")
    known = contact >= 0
    if known.any():
        print(f"  контакт с кожей: есть в {100 * np.mean(contact[known] == 1):.1f}% уведомлений")
    gaps = np.diff(t) / 1e9
    big = np.flatnonzero(gaps > 5)
    print(f"  перерывов в уведомлениях дольше 5 с: {len(big)}" + (f", самый длинный {fmt_dur(gaps.max())}" if len(big) else ""))
    for i in sorted(big, key=lambda k: -gaps[k])[:top]:
        print(f"    перерыв {fmt_dur(gaps[i])} с {fmt_t(t[i])}")


def summarize(st: dict | None, gap_s: float = 1.0, top: int = 10):
    if st is None or st["batches"] is None:
        print(f"\n{(st or {}).get('name', '?').upper()}: данных нет")
        return
    if st["timeline"] is None:
        summarize_hr(st)
        return
    b, tl = st["batches"], st["timeline"]
    step = tl["step"]
    t0 = tl["first_fix"] + tl["off"]
    t1 = b["last"] + tl["off"]
    span = (t1[-1] - t0[0]) / 1e9
    covered = float(np.sum(t1 - t0 + step)) / 1e9
    between = (t0[1:] - t1[:-1] - step[1:]) / 1e9
    gaps = np.flatnonzero(between > gap_s)
    gap_total = between[gaps].sum() if len(gaps) else 0.0
    fs = 1e9 / np.median(step)
    print(f"\n{st['name'].upper()} ({st['device']}): файлов {len(st['files'])}, пачек {num(len(b['n']))}, "
          f"отсчётов {num(b['n'].sum())}, каналов {st['channels']} ({', '.join(st['columns'])})")
    print(f"  {fmt_t(t0[0])} — {fmt_t(t1[-1])}, охват {fmt_dur(span)}")
    zones = ["по UTC" if m == 0 else f"по местному часу UTC{m // 60:+03d}:{abs(m) % 60:02d}" for m in st["tz_minutes"]]
    print(f"  часовые файлы названы {', '.join(zones)}")
    print(f"  частота по меткам датчика {fs:.2f} Гц (номинал {st['nominal_fs']})")
    rates = sorted({round(1e9 / step[a]) for a in tl["starts"]})
    if len(rates) > 1:
        print(f"  ! частота менялась между перезапусками потока: {rates} Гц")
    print(f"  данные есть {100 * min(covered / span, 1) if span > 0 else 0:.1f}% времени; "
          f"разрывов длиннее {gap_s:g} с: {len(gaps)}, суммарно {fmt_dur(gap_total)}")
    for i in sorted(gaps, key=lambda k: -between[k])[:top]:
        print(f"    разрыв {fmt_dur(between[i])} с {fmt_t(t1[i])}")
    nbad = int(tl["stretched"].sum())
    if nbad:
        print(f"  пачек с растянутым SDK временем (потерянный кадр): {nbad} — время пересчитано")
    nfirst = int((tl["bad"] & ~tl["stretched"]).sum())
    if nfirst:
        print(f"  первых пачек после запуска потока, разложенных SDK по номинальной частоте: {nfirst} — время пересчитано")
    if np.any(between < -0.5):
        print(f"  ! время идёт назад в {int(np.sum(between < -0.5))} местах — проверь данные")
    segs = segments(st)
    print(f"  кусков потока (запусков и разрывов): {len(tl['starts'])}; сегментов непрерывных часов датчика: {len(segs)}")
    for k, g in enumerate(segs[:8], 1):
        drift = "" if np.isnan(g["drift_ppm"]) else f", кварц {'спешит' if g['drift_ppm'] > 0 else 'отстаёт'} на {abs(g['drift_ppm']):.1f} ppm"
        # часы датчика как «нс от 2000-01-01» минус настоящее UTC
        lead = (POLAR_EPOCH_NS - g["offset_ns"]) / 1e9
        zone = round(lead / 1800) * 0.5
        is_zone = zone and abs(zone) <= 14 and abs(lead - zone * 3600) < 120
        hint = f" (похоже на пояс UTC{zone:+g}: Polar Flow ставит датчику местное время)" if is_zone else ""
        if lead < -30 * 86400:
            hint = " (часы датчика сброшены — так бывает, когда батарея села полностью; на время в t_unix_ns не влияет)"
        print(f"    {k}: с {fmt_t(g['t_start_ns'])}, длина {fmt_dur(g['span_s'])}, кусков {g['runs']}{drift}; "
              f"часы датчика − UTC = {lead:+.1f} с{hint}")
    ps = tl.get("phone_steps", [])
    if ps:
        sizes = np.array([sz for _, sz in ps]) / 1e6
        print(f"  скачков часов телефона (iOS переставила время): {len(ps)}, от {sizes.min():+.0f} до {sizes.max():+.0f} мс — "
              f"учтены ступенькой")
    lat = tl["latency"] / 1e6
    print(f"  задержка BLE сверх минимальной: медиана {np.median(lat):.0f} мс, "
          f"99% пачек < {np.percentile(lat, 99):.0f} мс, максимум {lat.max() / 1000:.1f} с")
    if st["other_channels"]:
        other = ", ".join(f"{c} кан.: {num(w)} отсчётов" for c, w in st["other_channels"].items())
        print(f"  ! пачки с другим числом каналов отложены (у PPG так выглядят кадры другого типа): {other}")
    if st["resyncs"] or st["truncated_files"]:
        print(f"  ! повреждённых мест: {st['resyncs']}, недописанных файлов: {st['truncated_files']}")


def print_events(events: list[dict]):
    print(f"\nСобытий в events.csv: {len(events)} ({', '.join(f'{k} {v}' for k, v in Counter(e['label'] for e in events).most_common())})")
    marks = [e for e in events if e["label"] == "mark"]
    for e in marks[-30:]:
        print(f"  {fmt_t(int(e['phone_unix_ns']))}  {e['details']}")


def write_csv(path: Path, st: dict):
    t, v = st["t_unix_ns"], st["values"]
    with open(path, "w") as fh:
        fh.write(",".join(["t_unix_ns", *st["columns"]]) + "\n")
        for i in range(0, len(t), 1_000_000):
            np.savetxt(fh, np.column_stack([t[i:i + 1_000_000], v[i:i + 1_000_000]]), fmt="%d", delimiter=",")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--csv", action="store_true")
    ap.add_argument("--npz", action="store_true")
    ap.add_argument("--from", dest="t_from", help="начало куска, например 2026-10-17T22:00")
    ap.add_argument("--to", dest="t_to", help="конец куска")
    ap.add_argument("--gap", type=float, default=1.0, help="порог разрыва, с (по умолчанию 1)")
    a = ap.parse_args()
    subs = device_dirs(a.session)
    if subs:                                   # папка записи: по каждому датчику отдельно
        for d in subs:
            print(f"\n========== {Path(a.session).name}/{d.name} ==========")
            report(d, a)
        return
    report(Path(a.session), a)


def report(out: Path, a):
    s = read_session(out, a.t_from, a.t_to, load=a.csv or a.npz)
    found = [k for k in STREAMS if s[k] is not None]
    if not found:
        print("В папке нет файлов Verity Logger")
    for k in found:                            # у Verity — ppg/acc/gyro, у H10 — ecg/acc/hr
        summarize(s[k], a.gap)
    print_events(s["events"])
    streams = [k for k in STREAMS if s[k] and "t_unix_ns" in s[k]]
    if a.csv:
        for k in streams:
            write_csv(out / f"{k}.csv", s[k])
        print("CSV записаны в", out)
    if a.npz:
        arrays = {}
        for k in streams:
            arrays[f"{k}_t_unix_ns"] = s[k]["t_unix_ns"]
            if "ts_device_ns" in s[k]:                 # у пульса H10 времени датчика нет
                arrays[f"{k}_ts_device_ns"] = s[k]["ts_device_ns"]
            arrays[f"{k}_values"] = s[k]["values"]
            arrays[f"{k}_columns"] = np.array(s[k]["columns"])
        np.savez_compressed(out / "session.npz", **arrays)
        print("session.npz записан в", out)


if __name__ == "__main__":
    sys.exit(main())
