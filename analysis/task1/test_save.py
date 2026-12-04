"""Проверки выгрузки результатов: точность сохраняется, файлы полные.

Эти тесты не требуют данных: собирается синтетический результат той же формы,
что возвращает `run_variant`, и проверяется, что выгрузка его не портит.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.task1.save import night_row, save_night, save_summaries, variant_slug

NS = 1_000_000_000
MS = 1_000_000
START = 1_700_000_000 * NS


def fake_result(night: str = "pX_n01") -> dict:
    """Результат той же формы, что возвращает run_variant."""
    r = START + np.arange(20, dtype=np.int64) * 950 * MS
    pairs = pd.DataFrame(
        {
            "r_peak_ns": pd.array(r, dtype="Int64"),
            "ppg_peak_ns": pd.array(r + 250 * MS, dtype="Int64"),
            "pat_ms": 250.0,
            "status": ["pair"] * 20,
            "pat_median_ms": 250.0,
            "error_ms": 0.0,
            "segment": ["rest"] * 20,
            "ecg_reliable": True,
        }
    )
    windows = pd.DataFrame(
        {
            "start_ns": pd.array([r[0]], dtype="Int64"),
            "end_ns": pd.array([r[-1]], dtype="Int64"),
            "in_mask": [True],
            "ecg_rmssd_ms": [30.0],
            "ppg_rmssd_ms": [33.0],
            "error_rmssd_ms": [-3.0],
        }
    )
    return {
        "night": night,
        "variant": {
            "channel": "best",
            "rate_hz": 175,
            "interpolation": "parabola",
            "band_hz": [0.5, 8],
            "fiducial": "maxd",
        },
        "mask_stats": {"candidate_share": 0.5},
        "ecg_beats": 20,
        "ppg_beats": 20,
        "ecg_reliable": {"share_reliable": 0.99},
        "pairs": pairs,
        "pairs_in_mask": pairs,
        "beat_metrics_all": {
            "pairs": 20, "ecg_beats": 20, "mae_ms": 0.0, "bias_ms": 0.0,
            "sd_ms": 0.0, "missed_per_1000": 0.0, "extra_per_1000": 0.0,
            "jitter_sigma_ms": 3.0, "p20_share": 1.0, "f1": 1.0,
        },
        "beat_metrics_masked": {
            "pairs": 20, "ecg_beats": 20, "mae_ms": 0.0, "bias_ms": 0.0,
            "sd_ms": 0.0, "missed_per_1000": 0.0, "extra_per_1000": 0.0,
            "jitter_sigma_ms": 3.0, "p20_share": 1.0, "f1": 1.0,
        },
        "pat": {"pat_median_ms": 250.0, "pat_iqr_ms": 5.0, "pat_count": 20},
        "windows": windows,
        "window_summary": pd.DataFrame(
            {"metric": ["rmssd_ms"], "windows": [1], "error_mean": [-3.0],
             "sd": [np.nan], "loa_low": [np.nan], "loa_high": [np.nan],
             "mae": [3.0]}
        ),
    }


def test_variant_slug_is_stable():
    slug = variant_slug(fake_result())
    assert slug == "best_175_parabola_maxd_0.5-8"


def test_nanoseconds_survive_csv(tmp_path):
    """Наносекунды 1.7e18 не должны терять точность при записи в CSV."""
    result = fake_result()
    paths = save_night(result, directory=tmp_path)

    back = pd.read_csv(paths["пары"]).r_peak_ns.astype("int64").to_numpy()
    original = result["pairs"].r_peak_ns.astype("int64").to_numpy()
    assert np.array_equal(back, original)


def test_all_four_files_written(tmp_path):
    paths = save_night(fake_result(), directory=tmp_path)
    assert set(paths) == {"пары", "метрики ударов", "окна", "PAT"}
    for path in paths.values():
        assert path.is_file()
        assert len(pd.read_csv(path)) > 0


def test_beats_file_has_both_groups(tmp_path):
    paths = save_night(fake_result(), directory=tmp_path)
    table = pd.read_csv(paths["метрики ударов"])
    assert set(table["group"]) == {"all", "masked"}


def test_night_row_has_no_none_values():
    """Строка сводки должна быть полной: None в CSV стал бы пустой ячейкой."""
    row = night_row(fake_result())
    missing = [key for key, value in row.items() if value is None]
    assert not missing


def test_night_row_carries_variant_and_metrics():
    row = night_row(fake_result())
    assert row["variant_interpolation"] == "parabola"
    assert row["variant_fiducial"] == "maxd"
    assert row["night"] == "pX_n01"
    assert "mae_ms" in row
    assert "jitter_sigma_ms" in row


def test_summaries_round_trip(tmp_path):
    result = fake_result()
    rows = [night_row(result)]
    variants = pd.DataFrame(
        {"variant": ["v"], "metric": ["rmssd_ms"], "windows": [1], "error_mean": [-3.0]}
    )
    paths = save_summaries(rows, variants, directory=tmp_path)

    nights = pd.read_csv(paths["ночи"])
    assert len(nights) == 1
    assert nights["night"].iloc[0] == "pX_n01"

    table = pd.read_csv(paths["варианты"])
    assert table["metric"].iloc[0] == "rmssd_ms"


def test_missing_directory_is_created(tmp_path):
    target = tmp_path / "nested" / "deeper"
    save_night(fake_result(), directory=target)
    assert target.is_dir()


def test_empty_pairs_does_not_crash(tmp_path):
    result = fake_result()
    empty = result["pairs"].iloc[0:0]
    result["pairs"] = empty
    result["pairs_in_mask"] = empty
    paths = save_night(result, directory=tmp_path)
    assert pd.read_csv(paths["пары"]).empty
