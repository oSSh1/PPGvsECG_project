"""Генератор `findings.md`: все числа берутся из CSV прогона.

Причина существования: дважды числа в отчёте расходились с данными
(«61 окно» вместо 28, «218» вместо 221), потому что таблицы набирались руками
и переносились из прошлых версий. Здесь каждое число читается из
`results/task1/*.csv`, поэтому разойтись физически не может.

Запуск:

    .tools/uv run python -m analysis.task1.report
    .tools/uv run python -m analysis.task1.report --check

`--check` не пишет файл, а сверяет существующий отчёт с данными и выходит
с кодом 1, если они разошлись. Годится для проверки перед коммитом.

Текст разделов живёт в `task1/report/text.py`; числа подставляет этот модуль.
"""
from __future__ import annotations

import argparse
import sys

from analysis.task1.report import sections, text
from analysis.task1.report.source import ROOT, load_results

OUTPUT = ROOT / "analysis/task1/report/findings.md"


def build() -> str:
    """Собирает отчёт целиком: текст из `text.py`, числа из данных."""
    data = load_results()
    parts = [
        text.heading(),
        sections.summary(data),
        text.block_map(),
        sections.numbers(data),
        sections.window_errors(data),
        text.windows_explained(data),
        sections.variants_table(data),
        text.variants_comment(data),
        sections.grid_table(data),
        sections.interp_table(data),
        text.grid_comment(),
        sections.best_candidate(data),
        sections.participants_comment(data),
        sections.participants_table(data),
        sections.spread_table(data),
        sections.holdout_table(data),
        text.findings(),
        text.config_history(data),
        text.limits(),
        text.team_requests(),
        text.reproduce(),
    ]
    return "\n\n".join(part.strip() for part in parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="не писать файл, а сверить существующий отчёт с данными",
    )
    args = parser.parse_args()

    generated = build()

    if args.check:
        if not OUTPUT.is_file():
            print(f"Отчёта нет: {OUTPUT}", file=sys.stderr)
            raise SystemExit(1)
        # Сравниваем без хвостовых пробелов: они не влияют на смысл отчёта
        # и не должны валить проверку.
        def normalize(text: str) -> str:
            return "\n".join(line.rstrip() for line in text.strip().splitlines())

        current = OUTPUT.read_text(encoding="utf-8")
        if normalize(current) == normalize(generated):
            print("Отчёт совпадает с данными")
            return
        # Показываем первое расхождение, чтобы было видно, где именно.
        old = normalize(current).splitlines()
        new = normalize(generated).splitlines()
        for i, (a, b) in enumerate(zip(old, new), start=1):
            if a != b:
                print(f"Первое расхождение в строке {i}:", file=sys.stderr)
                print(f"  в файле:    {a}", file=sys.stderr)
                print(f"  по данным:  {b}", file=sys.stderr)
                break
        else:
            print(
                f"Длина разная: в файле {len(old)} строк, по данным {len(new)}",
                file=sys.stderr,
            )
        raise SystemExit(1)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(generated, encoding="utf-8")
    print(f"Записано: {OUTPUT} ({len(generated.splitlines())} строк)")


if __name__ == "__main__":
    main()
