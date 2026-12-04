"""Полный расчёт одной ночи для одного варианта обработки ФПГ.

Собирает вместе результаты чужих модулей и наш слой:

1. общая маска (сон, покой, наличие сигналов) — `common_mask.mark_common`;
2. удары ЭКГ и качество — `ecg.detector.ecg_detector`;
3. второе мнение `sleepecg` — `task1.mask.ecg_reliability`;
4. маска задачи 1 — `task1.mask.build_mask`;
5. удары ФПГ выбранного варианта — `ppg.run.process_ppg_night`;
6. таблица пар — `pairs.match.match_beats`;
7. метрики ударов и окон.

Всё, что не зависит от варианта, считается один раз (`task1.cache`), поэтому
перебор вариантов не повторяет детектирование ЭКГ.

Запуск:

    .tools/uv run python -m analysis.task1.night p1_n01
    .tools/uv run python -m analysis.task1.night p1_n01 --channel best --rate-hz 44
    .tools/uv run python -m analysis.task1.night p1_n01 --save
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import yaml

from analysis.common.pairs.match import PairConfig
from analysis.task1.cache import NightData, prepare_night, run_variant
from analysis.task1.mask.ecg_reliability import (
    ReliabilityConfig,
    agreement_summary,
)
from analysis.task1.metrics.beats.metrics import (
    f1_score,
    jitter_sigma_ms,
    p20_share,
)
from analysis.task1.save import save_night

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "analysis/config/v0.yaml"


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def night_columns(night: str, cfg: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Посекундная общая маска ночи и потоки. Оставлено для совместимости."""
    from analysis.common.marking.common_mask import discover_events, mark_common
    from analysis.common.sync.sync import load_stream

    cfg = cfg or load_config()
    ecg = load_stream(night, "H10", "ecg")
    ppg = load_stream(night, "Verity", "ppg")
    gyro = load_stream(night, "Verity", "gyro")
    verity_acc = load_stream(night, "Verity", "acc")
    h10_acc = load_stream(night, "H10", "acc")
    common = mark_common(
        ecg,
        ppg,
        gyro,
        verity_acc=verity_acc,
        h10_acc=h10_acc,
        events_csv=discover_events(night),
    )
    return common, {"ecg": ecg, "ppg": ppg}


def run_night(
    night: str,
    *,
    channel: str = "best",
    rate_hz: int = 175,
    interpolation: str = "parabola",
    band_hz: tuple[float, float] = (0.5, 8),
    fiducial: str = "maxd",
    cfg: dict | None = None,
    data: NightData | None = None,
) -> dict:
    """Таблица пар и метрики для одной ночи и одного варианта обработки."""
    cfg = cfg or load_config()
    if data is None:
        data = prepare_night(night, cfg)
    result = run_variant(
        data,
        channel=channel,
        rate_hz=rate_hz,
        interpolation=interpolation,
        band_hz=band_hz,
        fiducial=fiducial,
    )
    result["ecg_reliable"] = agreement_summary(
        data.r_peaks, data.second_peaks, ReliabilityConfig.from_config(cfg["ecg"])
    )
    result["config"] = asdict(PairConfig.from_config(cfg["pairs"]))
    masked = result["beat_metrics_masked"]
    masked["jitter_sigma_ms"] = jitter_sigma_ms(result["pairs_in_mask"])
    masked["p20_share"] = p20_share(result["pairs_in_mask"])
    masked.update(f1_score(result["pairs_in_mask"]))
    return result


def print_result(result: dict) -> None:
    print(f"Ночь {result['night']}, вариант {result['variant']}")
    stats = result["mask_stats"]
    print(
        "маска: {candidate_seconds} с из {seconds} ({candidate_share:.1%}); "
        "сон {sleep_share:.1%}, покой {rest_share:.1%}, "
        "ЭКГ {ecg_ok_share:.1%}, ФПГ {ppg_ok_share:.1%}, "
        "экстрасистолы {ectopic_share:.1%}".format(**stats)
    )
    print(f"ударов ЭКГ {result['ecg_beats']}, ударов ФПГ {result['ppg_beats']}")
    rel = result["ecg_reliable"]
    print(
        f"надёжность ЭКГ: подтверждено {rel['confirmed']} из {rel['first']} "
        f"({rel['share_reliable']:.1%}), сдвиг {rel['shift_ms']:+.1f} мс"
    )
    seg = result["segments"]
    print(
        "участки: покой {rest}, движение {motion}, вне сна {outside_sleep}".format(**seg)
    )
    for name in ("beat_metrics_all", "beat_metrics_masked"):
        m = result[name]
        print(
            f"{name}: пар {m['pairs']}, MAE {m['mae_ms']:.1f} мс, "
            f"σ {m.get('jitter_sigma_ms', float('nan')):.1f} мс, "
            f"пропусков {m['missed_per_1000']:.1f}/1000, "
            f"лишних {m['extra_per_1000']:.1f}/1000"
        )
    pat = result["pat"]
    print(
        f"PAT: медиана {pat['pat_median_ms']:.0f} мс, "
        f"межквартильный размах {pat['pat_iqr_ms']:.0f} мс, пар {pat['pat_count']}"
    )
    summary = result["window_summary"]
    if len(summary):
        print("окна (ошибка = ЭКГ − ФПГ):")
        print(summary.to_string(index=False))
    else:
        print("окна: полных 5-минутных окон в маске нет")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("night", help="код ночи из analysis/config/nights.yaml")
    # Дефолты берутся из v0.yaml: конфиг должен быть единственным источником
    # истины, иначе CLI молча считает не тот вариант, что записан в конфиге.
    base = load_config()["ppg"]
    parser.add_argument("--channel", default=base["channels"])
    parser.add_argument("--rate-hz", type=int, default=base["rate_hz"])
    parser.add_argument(
        "--interpolation",
        default=base["interpolation"],
        choices=("none", "parabola", "spline", "upsample"),
    )
    parser.add_argument("--band-hz", nargs=2, type=float, default=base["band_hz"])
    parser.add_argument("--fiducial", default=base["fiducial"])
    parser.add_argument(
        "--save",
        action="store_true",
        help="сохранить таблицу пар, метрики и окна в results/task1/",
    )
    args = parser.parse_args()

    result = run_night(
        args.night,
        channel=args.channel,
        rate_hz=args.rate_hz,
        interpolation=args.interpolation,
        band_hz=tuple(args.band_hz),
        fiducial=args.fiducial,
    )
    print_result(result)
    if args.save:
        paths = save_night(result)
        print()
        for name, path in paths.items():
            print(f"сохранено: {name} → {path}")


if __name__ == "__main__":
    main()
