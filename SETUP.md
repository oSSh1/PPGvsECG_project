# Настройка и работа с репозиторием

Шаги 1–7 выполняются один раз на компьютере, шаги 8–11 повторяются на каждую задачу.
После каждого шага указана проверка: пока она не прошла, дальше не идите.

**Подойдёт:** Mac на Apple Silicon с macOS 14 или новее, Windows x64, Linux. На Mac с Intel, более старой
macOS и Windows на ARM окружение не соберётся: для них нет сборки torch.

**Нужно:** [аккаунт GitHub](https://github.com/signup), [VS Code](https://code.visualstudio.com/),
3 ГБ свободного места (на Linux 10 ГБ).

Команды вводятся в Терминале (macOS, Linux) или PowerShell (Windows).

## Один раз на компьютере

### 1. Получить доступ

Отправьте свой логин GitHub владельцу репозитория (oSSh1) и примите приглашение: оно придёт на почту и будет
на странице https://github.com/oSSh1/PPGvsECG_project/invitations. Приглашение действует 7 дней.
Владельцу этот шаг не нужен.

**Проверка:** открывается https://github.com/oSSh1/PPGvsECG_project. Репозиторий закрытый: без доступа там ошибка 404.

### 2. Настроить git

Проверьте, что git установлен: `git --version`. Если нет, установите и откройте новое окно терминала:
- macOS: `xcode-select --install`
- Windows: https://git-scm.com/downloads/win, все настройки по умолчанию
- Linux: `sudo apt install git curl`

Укажите своё имя и почту из профиля GitHub: по почте GitHub привязывает коммиты к аккаунту.
```
git config --global user.name "Имя Фамилия"
git config --global user.email "почта_из_github"
git config --global core.quotepath false
```
Третья строка нужна, чтобы git показывал русские имена файлов.

**Проверка:** `git config --global user.email` выводит вашу почту.

### 3. Создать SSH-ключ

На каждом компьютере свой ключ.
```
ssh-keygen -t ed25519 -C "логин_github"
```
На три вопроса нажмите Enter. Если появится `Overwrite (y/n)?`, ключ уже есть: ответьте `n`.

Выведите открытую часть ключа:
```
cat ~/.ssh/id_ed25519.pub
```
Скопируйте появившуюся строку целиком, откройте https://github.com/settings/ssh/new, вставьте её в поле **Key**,
в **Title** укажите имя компьютера и нажмите **Add SSH key**.

**Проверка:**
```
ssh -T git@github.com
```
При первом подключении появится вопрос `Are you sure you want to continue connecting`. Сверьте отпечаток
`SHA256:+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU` и введите `yes`.

Ключ работает, если ответ начинается с `Hi логин!`. Фраза `does not provide shell access` — это норма.

### 4. Поставить uv

uv ставит нужную версию Python и библиотеки.

macOS, Linux:
```
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Windows:
```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
Закройте терминал и откройте новый.

**Проверка:** `uv --version` выводит номер версии.

### 5. Скачать репозиторий

Папку заранее создавать не нужно: `git clone` создаст `PPGvsECG_project` в домашней папке.
```
cd ~ 
git clone git@github.com:oSSh1/PPGvsECG_project.git
cd PPGvsECG_project
```
Если выбираете другое место, то без облачной синхронизации (iCloud, OneDrive, Яндекс Диск): папка `.venv`
большая и при синхронизации ломается. На Windows путь к проекту должен быть не длиннее 90 символов,
иначе torch не установится.

**Проверка:** `git status` сообщает, что вы на ветке `main` и изменений нет (`nothing to commit, working tree clean`).

### 6. Собрать окружение

В папке проекта:
```
uv sync
```
uv сам скачает Python 3.12 и те версии библиотек, что записаны в `uv.lock`, и создаст папку `.venv`.
Скачивается около 0.35 ГБ (на Linux 3.3 ГБ), это занимает несколько минут.

**Проверка** (первый запуск идёт около минуты, загружается модель sleepecg):
```
uv run python -c "import sys, neurokit2, sleepecg; sleepecg.load_classifier('wrn-gru-mesa', 'SleepECG'); print(sys.version.split()[0], sys.executable)"
```
Команда должна вывести `3.12.…` и путь, заканчивающийся на `.venv/bin/python` (Windows: `.venv\Scripts\python.exe`).
Строка `Matplotlib is building the font cache` при первом запуске — это норма.

### 7. Настроить VS Code

1. File → Open Folder → папка `PPGvsECG_project`.
2. Слева Extensions: установите **Python** и **Jupyter** от Microsoft.
3. `Cmd+Shift+P` (Windows, Linux: `Ctrl+Shift+P`) → **Python: Select Interpreter** → пункт с `.venv`.
   Если его нет: **Enter interpreter path** → `./.venv/bin/python` (Windows: `.\.venv\Scripts\python.exe`).
4. Для ноутбуков (`.ipynb`): справа вверху **Select Kernel** → **Python Environments** → `.venv`.

Теперь VS Code запускает код из `.venv`, где уже стоит Python 3.12 из файла `.python-version`.
Другую версию выбирать не нужно.

**Проверка:** откройте `polar/VerityLogger/tools/vlog_read.py`: справа внизу указаны `3.12` и `.venv`.

## На каждую задачу

Команды вводите во встроенном терминале VS Code (Terminal → New Terminal): он открывается в папке проекта.
Примеры даны для модуля `ecg`, подставьте свой. Одна ветка — одна небольшая задача. В `main` напрямую не коммитьте.

### 8. Создать ветку

```
git switch main
git pull
uv sync
git switch -c ecg-detector
```
`uv sync` ставит библиотеки, которые добавили другие. Имя ветки: `модуль-задача`, латиницей, без пробелов.

**Проверка:** `git branch --show-current` выводит имя ветки.

### 9. Написать код

Код лежит в `analysis/`: `common/` — общая часть, `task1/` и `task2/` — задачи. Какая папка к какому блоку схемы
относится, описано в `analysis/README.md`, а вход, выход и условие готовности блока — в README его папки.
Какие данные модуль отдаёт и как читает чужие, определяет `analysis/DATA_CONTRACT.md`. Общие правила работы — в `papers/Разделение_работы.pdf`. Чужие папки и общие файлы меняйте только по договорённости.

Создайте файл в папке своего блока: панель Explorer → **New File** → `analysis/common/ecg/detector.py`.

Запускайте из корня проекта через `uv run`, активировать `.venv` не нужно:
```
uv run python -m analysis.common.ecg.detector
uv run python -m pytest analysis/common/ecg
uv run ruff check analysis/common/ecg
```
Первая команда запускает файл (путь через точки, без `.py`), вторая — тесты из файлов `test_*.py`, третья
проверяет стиль. Код другого блока импортируйте от корня: `from analysis.common.sync.stream import load_stream`.

Записи храните в `polar/data/`, результаты — в `results/`: эти папки в git не попадают.

**Проверка:** код запускается, тесты проходят, `ruff` пишет `All checks passed!`.
Пока тестов нет, `pytest` пишет `no tests ran`: это не ошибка.

### 10. Закоммитить и отправить

```
git status
git add analysis/common/ecg
git commit -m "ecg: детектор R-пиков"
git push -u origin ecg-detector
```
Дальше в этой ветке достаточно `git add`, `git commit`, `git push`.

- В `git status` проверьте, что нет лишнего. Записи, пароли и ключи в git не добавляйте.
- Сообщение коммита: `модуль: что сделано`.
- Если `git add` ответил `The following paths are ignored`, этот файл в git не должен попасть: уберите его из папки.
  Флаг `-f` не используйте.

**Проверка:** ветка видна на GitHub в списке Branches.

### 11. Открыть pull request и слить

1. Откройте ссылку `…/pull/new/ecg-detector`, которую вывел `git push`. Другой путь: на странице репозитория
   **Pull requests → New pull request**, base: `main`, compare: ваша ветка.
2. Опишите, что сделано и как проверить. Справа в **Reviewers** выберите проверяющего: oSSh1.
   Ветки oSSh1 проверяет другой участник. Нажмите **Create pull request**.
3. Замечания исправляйте в той же ветке: `git add`, `git commit`, `git push`. Pull request обновится сам.
4. После одобрения автор нажимает **Merge pull request → Confirm merge**, затем **Delete branch**.
5. На своём компьютере:
   ```
   git switch main
   git pull
   git branch -d ecg-detector
   ```

**Проверка:** в `git log --oneline -3` виден ваш коммит. Следующая задача начинается снова с шага 8.

## Когда понадобится

### В `main` появились чужие изменения

Если GitHub пишет `This branch has conflicts` или вам нужен чужой код из `main`, обновите свою ветку:
```
git fetch origin
git merge --no-edit origin/main
```
Если git сообщил о конфликте (`CONFLICT`), откройте файл в VS Code, оставьте нужный вариант и выполните:
```
git add файл
git commit --no-edit
```
В конце отправьте результат: `git push`.

### Нужна новая библиотека

Только по договорённости с командой: она появится у всех. Это обычная задача (шаги 8, 10, 11), только вместо кода:
```
uv add название
git add pyproject.toml uv.lock
git commit -m "env: добавлена библиотека название"
```
Для инструментов разработки: `uv add --dev название`. Остальные получат библиотеку через `uv sync` на шаге 8.

`pip install` не используйте: библиотека встанет только у вас, и у остальных код сломается.
Версию Python в `.python-version` тоже меняйте только по договорённости.

## Если что-то не так

| Что видно | Что делать |
|---|---|
| `Permission denied (publickey)` | Ключ не добавлен в GitHub: шаг 3 |
| `Repository not found` | Приглашение не принято или ключ добавлен в другой аккаунт: шаги 1 и 3 |
| `ssh` зависает или пишет `Connection timed out` | В этой сети закрыт порт 22: см. ниже |
| `uv: command not found` (Windows: `not recognized`) | Откройте новый терминал. На macOS и Linux также подойдёт `source ~/.local/bin/env` |
| `torch` … `doesn't have a source distribution or wheel` | Компьютер не подходит: см. начало инструкции |
| VS Code подчёркивает импорты или не находит библиотеки | Выбран не тот интерпретатор: шаг 7 |
| `No module named 'analysis'` | Запускайте из корня проекта: `uv run python -m analysis.common.ecg.detector`, а не кнопкой Run и не по пути к файлу |
| Ошибка импорта после `git pull` | Выполните `uv sync` |
| Окружение сломалось | Удалите папку `.venv` и выполните `uv sync` |
| `uv.lock` изменён, хотя библиотеки вы не добавляли | Выполните `git restore uv.lock` |
| Терминал VS Code на Windows пишет `Activate.ps1` … `running scripts is disabled` | Не мешает: `uv run` работает без активации |
| Коммит случайно сделан в `main` или `git pull` пишет `divergent branches` | См. ниже |

**Порт 22 закрыт.** Создайте файл `~/.ssh/config` (без расширения) с таким текстом и повторите проверку из шага 3:
```
Host github.com
  Hostname ssh.github.com
  Port 443
  User git
```

**Коммит в `main` по ошибке.** Перенесите его в новую ветку, а `main` верните к состоянию GitHub
(незакоммиченных правок при этом быть не должно):
```
git switch -c имя-ветки
git switch main
git reset --hard origin/main
git switch имя-ветки
```
Дальше продолжайте с шага 10.
