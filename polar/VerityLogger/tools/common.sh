# Общее для install.sh и pull.sh: подключается через `source tools/common.sh`.
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
BUNDLE_ID="${BUNDLE_ID:-com.osh1.veritylogger}"
# Свой телефон: его записи pull.sh кладёт в основной архив data/Recordings, записи других — в data/phones/<имя>/
OWN_UDID="${OWN_UDID:-00008140-001201E43ADB001C}"

fail() { echo; echo "✗ $*" >&2; exit 1; }

# Находит iPhone: UDID, NAME, DEVMODE, WIRED.
#   DEVICE=<часть имени или UDID> — выбрать явно (когда подключено несколько телефонов).
#   Без DEVICE: единственный телефон на кабеле; если кабелем никто не подключён — единственный по сети.
#   Если подходящих несколько — ничего не выбирает, показывает список и просит указать DEVICE:
#   так скрипт не поставит приложение и не заберёт записи не с того телефона.
find_iphone() {
    local json dev
    json=$(mktemp)
    xcrun devicectl list devices --json-output "$json" >/dev/null 2>&1 || true
    dev=$(DEVICE="${DEVICE:-}" python3 - "$json" <<'PY' || true
import json, os, sys
try:
    devs = json.load(open(sys.argv[1]))["result"]["devices"]
except Exception:
    devs = []
want = os.environ.get("DEVICE", "").strip().lower()
cands, untrusted = [], []
for d in devs:
    hw, cp, dp = d.get("hardwareProperties", {}), d.get("connectionProperties", {}), d.get("deviceProperties", {})
    # у только что подключённого телефона devicectl ещё не заполняет reality — отбрасываем только симуляторы
    if hw.get("platform") != "iOS" or hw.get("reality") == "virtual":
        continue
    c = {"udid": hw.get("udid", d.get("identifier", "")), "name": dp.get("name", "iPhone"),
         "wired": cp.get("transportType") == "wired", "devmode": dp.get("developerModeStatus", "unknown"),
         "ios": dp.get("osVersionNumber", "?")}
    if cp.get("pairingState") != "paired":
        untrusted.append(c)
        continue
    cands.append(c)
def line(c):
    return f"    {c['name']} — UDID {c['udid']}, iOS {c['ios']}, {'кабель' if c['wired'] else 'сеть'}"
if want:
    pick = [c for c in cands if want == c["udid"].lower() or want in c["name"].lower()]
elif any(c["wired"] for c in cands):
    pick = [c for c in cands if c["wired"]]
else:
    pick = cands
if len(pick) == 1:
    c = pick[0]
    print("OK", c["udid"], c["name"].replace(" ", "_"), c["devmode"], "wired" if c["wired"] else "network")
else:
    msg = []
    if not pick:
        msg.append("iPhone не найден" + (f" по DEVICE={want}" if want else "") + ".")
        if untrusted:
            msg.append("Подключён, но не доверяет этому Mac (разблокируй и нажми «Доверять»):")
            msg += [line(c) for c in untrusted]
        else:
            msg.append("Подключи кабелем, разблокируй, нажми «Доверять этому компьютеру».")
    else:
        msg.append("Подходят несколько iPhone — укажи нужный: DEVICE=<часть имени или UDID> ./tools/…")
    if cands:
        msg.append("Видны:")
        msg += [line(c) for c in cands]
    print("ERR " + "\n".join(msg))
PY
)
    rm -f "$json"
    case "$dev" in
        OK\ *) read -r _ UDID NAME DEVMODE TRANSPORT <<< "$dev" ;;
        ERR\ *) fail "${dev#ERR }" ;;
        *) fail "iPhone не найден. Подключи кабелем, разблокируй, нажми «Доверять этому компьютеру»." ;;
    esac
}
