# Как настроить окружение проекта

Все пишут код в одном окружении Python: одна версия Python (3.12) и одни версии библиотек. Этим
управляет **uv**. Список библиотек — в `pyproject.toml`, точные версии — в `uv.lock`, версия Python — в
`.python-version`. Папка `.venv` с самим окружением у каждого своя и в git не попадает.

Делается один раз, минут 15 (из них 5–10 — скачивание библиотек, около 1.2 ГБ, в основном torch для
классификатора sleepecg).

## 1. Git и доступ к репозиторию

**Git.** macOS — уже есть (если спросит, поставить «Command Line Tools»). Windows — git-scm.com
(при установке всё по умолчанию). Linux — `sudo apt install git`.

**Ключ для GitHub** (чтобы скачивать и отправлять без пароля). В терминале (Windows — PowerShell):
```
ssh-keygen -t ed25519 -C "ваш_логин_github"
```
На все вопросы — Enter. Затем показать открытую часть ключа:
```
cat ~/.ssh/id_ed25519.pub                       # macOS, Linux
type $env:USERPROFILE\.ssh\id_ed25519.pub       # Windows PowerShell
```
Скопировать строку целиком → github.com → аватар → Settings → SSH and GPG keys → New SSH key → вставить.
Проверка: `ssh -T git@github.com` → «Hi <логин>! You've successfully authenticated».

**Скачать репозиторий** (приглашение в репозиторий должно быть принято — оно приходит на почту):
```
git clone git@github.com:oSSh1/PPGvsECG_project.git
cd PPGvsECG_project
```

## 2. Поставить uv

macOS и Linux:
```
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Windows (PowerShell):
```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
**Закрыть и заново открыть терминал**, затем проверить: `uv --version`.

## 3. Собрать окружение

В папке репозитория:
```
uv sync
```
uv сам скачает Python 3.12 (системный Python не нужен и не трогается), создаст `.venv` и поставит ровно
те версии библиотек, что в `uv.lock`. Проверка:
```
uv run python -c "import neurokit2, sleepecg; print('ok', neurokit2.__version__, sleepecg.__version__)"
```

## 4. Каждый день

```
git pull          # забрать изменения команды
uv sync           # если кто-то менял библиотеки — подтянуть (если нет — ничего не делает)
uv run python скрипт.py
uv run pytest     # проверки
uv run ruff check .   # стиль кода
```
`uv run` запускает команду в окружении проекта — активировать `.venv` не нужно. Если удобнее по-старому:
`source .venv/bin/activate` (macOS, Linux) или `.venv\Scripts\activate` (Windows), дальше просто `python`.

**VS Code.** Открыть папку репозитория → Ctrl/Cmd+Shift+P → «Python: Select Interpreter» → выбрать
`.venv` (Python 3.12). В ноутбуках (.ipynb) — справа сверху «Select Kernel» → тот же `.venv`.

## 5. Добавить библиотеку

Только по договорённости с командой — она появится у всех.
```
uv add название           # нужна для кода проекта
uv add --dev название     # нужна только для разработки (тесты, ноутбуки)
```
Это меняет `pyproject.toml` и `uv.lock` — их коммитят вместе, отдельным коммитом:
```
git add pyproject.toml uv.lock
git commit -m "env: добавлена библиотека название"
```
Остальные после `git pull` делают `uv sync`.

**Не делать:** `pip install …` — библиотека встанет только у вас, и у остальных код сломается.
Не коммитить `.venv`. Не менять версию Python в `.python-version` без договорённости.