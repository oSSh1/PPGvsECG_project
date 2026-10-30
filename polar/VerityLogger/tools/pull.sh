#!/bin/bash
# Забрать с iPhone по кабелю записи и журнал Verity Logger и показать сводку последней записи
# (Recordings/rec_<время>/Verity и …/H10).
#
#   ./tools/pull.sh            # все сессии → ~/projects/lab/research/polar/data/Recordings/
#   DEST=/путь ./tools/pull.sh  # в другую папку
#   DEVICE=<часть имени или UDID> ./tools/pull.sh   # если подключено несколько iPhone
#   С чужого телефона (не OWN_UDID из common.sh) записи по умолчанию идут в data/phones/<имя телефона>/.
#
# Можно прямо во время записи: копируется то, что уже лежит на диске телефона
# (последние секунды данных ещё в памяти приложения). Запись при этом не прерывается.
set -euo pipefail
cd "$(dirname "$0")/.."
source tools/common.sh
DEST_SET="${DEST:-}"
DEST="${DEST:-$(cd .. && pwd)/data}"
PY="$(cd .. && pwd)/venv/bin/python"
[ -x "$PY" ] || PY=python3

find_iphone
if [ "$UDID" != "$OWN_UDID" ] && [ -z "${DEST_SET:-}" ]; then
    # чужой телефон: его записи — отдельно, чтобы не смешать с основным архивом
    DEST="$(cd .. && pwd)/data/phones/$NAME"
    echo "Это не основной телефон ($NAME) — записи пойдут в $DEST"
fi
mkdir -p "$DEST"
pull() {
    xcrun devicectl device copy from --device "$UDID" --domain-type appDataContainer \
        --domain-identifier "$BUNDLE_ID" --source "$1" --destination "$2" -q
}
# Сначала — во временную папку рядом с архивом, потом слияние tools/merge_pull.py: новые файлы
# добавляются, дописанные на телефоне — заменяются, всё остальное в архиве не трогается
# (в том числе файлы, которых на телефоне нет). Расхождения не перезаписываются — кладутся рядом.
INCOMING="$DEST/.incoming_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$INCOMING"
echo "Копирую с $NAME в $INCOMING …"
merged=0
if pull Documents/app_log.txt "$INCOMING/app_log.txt" 2>/dev/null; then
    "$PY" tools/merge_pull.py "$INCOMING/app_log.txt" "$DEST/app_log.txt" || merged=$?
else
    echo "  журнала приложения пока нет"
fi
if ! pull Documents/Recordings "$INCOMING/Recordings" 2>/dev/null; then
    # Папка целиком иногда не копируется, пока в неё идёт запись (devicectl рвёт соединение).
    # Тогда — по файлам, каждый до трёх попыток.
    rm -rf "$INCOMING/Recordings"
    LIST=$(mktemp)
    xcrun devicectl device info files --device "$UDID" --domain-type appDataContainer \
        --domain-identifier "$BUNDLE_ID" --json-output "$LIST" >/dev/null 2>&1 || true
    FILES=$(python3 - "$LIST" <<'PY'
import json, sys
try:
    files = json.load(open(sys.argv[1]))["result"]["files"]
except Exception:
    files = []
for f in files:
    p = f.get("relativePath", "")
    if p.startswith("Documents/Recordings/") and not f.get("resources", {}).get("isDirectory"):
        print(p)
PY
)
    rm -f "$LIST"
    [ -n "$FILES" ] || { echo "  записей на телефоне пока нет"; exit 0; }
    echo "  папка целиком не скопировалась — копирую по файлам"
    failed=0
    while IFS= read -r f; do
        dst="$INCOMING/${f#Documents/}"
        mkdir -p "$(dirname "$dst")"
        ok=0
        for try in 1 2 3; do
            if pull "$f" "$dst" 2>/dev/null; then ok=1; break; fi
            sleep 2
        done
        [ $ok = 1 ] || { echo "  ! не скопирован: $f"; failed=1; }
    done <<< "$FILES"
    [ $failed = 0 ] || merged=1
fi
"$PY" tools/merge_pull.py "$INCOMING/Recordings" "$DEST/Recordings" || merged=$?
if [ "$merged" = 0 ]; then
    rm -rf "$INCOMING"
else
    echo "  Временная копия оставлена: $INCOMING"
fi
# последняя запись: rec_<время>/ с подпапками Verity/ и H10/ (с 30.10.2026). До 30.10 у H10 была своя
# папка h10_<время> рядом — её показать, только если она не старше последней rec_…
latest=$(ls -d "$DEST"/Recordings/rec_* 2>/dev/null | sort | tail -1)
[ -n "$latest" ] || { echo "  записей на телефоне пока нет"; exit 0; }
echo
echo "Записей: $(ls -d "$DEST"/Recordings/rec_* "$DEST"/Recordings/h10_* 2>/dev/null | wc -l | tr -d ' '), последняя: $(basename "$latest") ($(du -sh "$latest" | cut -f1))"
"$PY" tools/vlog_read_full.py "$latest"
old_h10=$(ls -d "$DEST"/Recordings/h10_* 2>/dev/null | sort | tail -1)
if [ -n "$old_h10" ] && [[ "${old_h10##*/h10_}" > "${latest##*/rec_}" || "${old_h10##*/h10_}" == "${latest##*/rec_}" ]]; then
    echo
    echo "H10 той же записи (старый вид): $(basename "$old_h10")"
    "$PY" tools/vlog_read_full.py "$old_h10"
fi
