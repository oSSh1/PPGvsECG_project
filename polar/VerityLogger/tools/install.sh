#!/bin/bash
# Собрать Verity Logger и поставить на подключённый кабелем iPhone. Данные на телефоне сохраняются,
# идущая запись после перезапуска приложения продолжается сама.
#
#   ./tools/install.sh                 # из папки VerityLogger
#   TEAM=ABCDE12345 ./tools/install.sh  # если команда разработчика не нашлась сама
#   DEVICE=<часть имени или UDID> ./tools/install.sh   # если подключено несколько iPhone
#
# Один раз до первого запуска: принять лицензию Xcode, добавить Apple ID в Xcode (Settings → Accounts),
# подключить iPhone кабелем, разблокировать, «Доверять этому компьютеру», включить «Режим разработчика».
# С бесплатным Apple ID приложение живёт 7 дней — повторять этот скрипт раз в несколько дней.
set -euo pipefail
cd "$(dirname "$0")/.."
source tools/common.sh
CONFIG="${CONFIG:-Release}"
mkdir -p build

if ! xcodebuild -checkFirstLaunchStatus >/dev/null 2>&1; then
    fail "Xcode не готов. В Терминале выполни:
    sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
    sudo xcodebuild -license accept
    sudo xcodebuild -runFirstLaunch"
fi

# --- команда разработчика ---
if [ -z "${TEAM:-}" ]; then   # уже запомнена в project.yml
    TEAM=$(sed -n 's/^ *DEVELOPMENT_TEAM: *"\{0,1\}\([A-Z0-9]\{10\}\)"\{0,1\} *$/\1/p' project.yml | head -1)
fi
if [ -z "${TEAM:-}" ] && [ -f VerityLogger.xcodeproj/project.pbxproj ]; then
    # выбрана в Xcode (Signing & Capabilities → Team) — Xcode записал её в проект
    TEAM=$(sed -n 's/.*DEVELOPMENT_TEAM = \([A-Z0-9]\{10\}\);.*/\1/p' VerityLogger.xcodeproj/project.pbxproj | head -1)
fi
if [ -z "${TEAM:-}" ]; then   # Personal Team из настроек Xcode (старые версии Xcode хранят её там)
    TEAM=$(defaults export com.apple.dt.Xcode - 2>/dev/null | python3 -c '
import plistlib, sys
try:
    d = plistlib.loads(sys.stdin.buffer.read())
except Exception:
    sys.exit()
teams = []
def walk(x):
    if isinstance(x, dict):
        if "teamID" in x:
            teams.append(x)
        for v in x.values():
            walk(v)
    elif isinstance(x, list):
        for v in x:
            walk(v)
walk(d)
free = [t for t in teams if t.get("isFreeProvisioningTeam") or "Personal" in str(t.get("teamName", ""))]
pick = free or teams
print(pick[0]["teamID"] if pick else "")
' || true)
fi
if [ -z "${TEAM:-}" ]; then
    # запасной путь: OU сертификата разработчика в связке ключей — это и есть ID команды
    TEAM=$(security find-certificate -a -c "Apple Development" -p 2>/dev/null \
        | openssl x509 -noout -subject 2>/dev/null | sed -n 's/.*OU *= *\([A-Z0-9]\{10\}\).*/\1/p' | head -1 || true)
fi
[ -n "${TEAM:-}" ] || fail "Не нашёл команду разработчика. Один раз выбери её в Xcode:
  open VerityLogger.xcodeproj → слева синяя иконка VerityLogger → TARGETS: VerityLogger →
  Signing & Capabilities → Team → «… (Personal Team)». Потом снова ./tools/install.sh"
echo "Команда разработчика: $TEAM"
if ! grep -q "DEVELOPMENT_TEAM" project.yml; then   # запомнить, чтобы xcodegen её не стирал
    python3 - "$TEAM" <<'PY'
import sys
p = "project.yml"; s = open(p).read()
s = s.replace("        PRODUCT_BUNDLE_IDENTIFIER:", f"        DEVELOPMENT_TEAM: {sys.argv[1]}\n        PRODUCT_BUNDLE_IDENTIFIER:", 1)
open(p, "w").write(s)
PY
    echo "Команда записана в project.yml"
fi

# --- iPhone ---
find_iphone
echo "iPhone: $NAME ($UDID), подключение: $TRANSPORT, режим разработчика: $DEVMODE"
[ "$UDID" = "$OWN_UDID" ] || echo "Это не основной телефон — ставлю на $NAME"
[ "$DEVMODE" != "disabled" ] || fail "На iPhone: Настройки → Конфиденциальность и безопасность → Режим разработчика → включить, перезагрузить.
  Если пункта нет — открой Xcode → Window → Devices and Simulators с подключённым телефоном, пункт появится."

# --- сборка ---
command -v xcodegen >/dev/null && xcodegen generate --quiet
echo "Сборка ($CONFIG)… первый раз — несколько минут: качается Polar SDK"
set +e
xcodebuild -project VerityLogger.xcodeproj -scheme VerityLogger -configuration "$CONFIG" \
    -destination "id=$UDID" -derivedDataPath build/dd \
    -allowProvisioningUpdates -allowProvisioningDeviceRegistration \
    DEVELOPMENT_TEAM="$TEAM" CODE_SIGN_STYLE=Automatic build > build/xcodebuild.log 2>&1
rc=$?
set -e
grep -E "error:|BUILD (SUCCEEDED|FAILED)" build/xcodebuild.log | sort -u | head -20 || true
[ $rc -eq 0 ] || fail "Сборка не удалась, полный журнал: build/xcodebuild.log"
APP="build/dd/Build/Products/$CONFIG-iphoneos/VerityLogger.app"
[ -d "$APP" ] || fail "Не нашёл собранное приложение: $APP"

# --- установка и запуск ---
# на заблокированном iPhone приложение после установки само не запустится — идущая запись встала бы
if xcrun devicectl device info lockState --device "$UDID" 2>/dev/null | grep -q "passcodeRequired: true"; then
    fail "iPhone заблокирован. Разблокируй его и запусти скрипт снова (сборка уже готова, второй раз — быстро)."
fi
echo "Устанавливаю на ${NAME}…"
xcrun devicectl device install app --device "$UDID" "$APP" > build/install.log 2>&1 \
    || fail "Установка не удалась, журнал: build/install.log"
if xcrun devicectl device process launch --device "$UDID" "$BUNDLE_ID" > build/launch.log 2>&1; then
    echo "✓ Установлено и запущено."
elif grep -qi "locked" build/launch.log; then
    echo "✓ Установлено. Запустить не вышло: iPhone заблокирован. Разблокируй и открой Verity Logger —"
    echo "  если шла запись, она продолжится в той же папке."
else
    echo "✓ Установлено. Запустить не вышло — скорее всего, нужно один раз доверять разработчику:"
    echo "  iPhone → Настройки → Основные → VPN и управление устройством → Apple Development → Доверять,"
    echo "  потом открыть Verity Logger вручную. (журнал: build/launch.log)"
fi
