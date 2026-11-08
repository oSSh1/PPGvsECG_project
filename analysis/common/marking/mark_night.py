"""Preliminary two-class night marking from the Verity gyroscope.

The diary defines the interval to mark. The classifier uses only gyroscope
data; accelerometers are for later visual/independent review, not for changing
the labels silently.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import median_filter

from analysis.common.sync.sync import ROOT, load_stream, recording_dir


CONFIG_FILE = ROOT / "analysis/config/v0.yaml"
LOCAL_TIMEZONE = "Europe/Moscow"


def _diary_window(night: str) -> tuple[int, int]:
    """Return sleep and final-rise marks in the shared UTC-nanosecond scale."""
    events_file = recording_dir(night) / "Verity" / "events.csv"
    events = pd.read_csv(events_file)
    marks = events.loc[events["label"].eq("mark")].copy()
    marks["detail_norm"] = (
        marks["details"]
        .fillna("")
        .astype(str)
        .str.casefold()
        .str.replace("ё", "е", regex=False)
        .str.strip()
    )

    sleep = marks.loc[marks["detail_norm"].eq("сон")]
    rise = marks.loc[marks["detail_norm"].eq("подъем")]
    if len(sleep) != 1 or len(rise) != 1:
        raise ValueError(
            f"Expected one 'Сон' and one 'Подъём' mark in {events_file}; "
            f"found {len(sleep)} and {len(rise)}. Review diary marks before marking."
        )

    start_ns = int(pd.Timestamp(sleep.iloc[0]["iso_time"]).value)
    end_ns = int(pd.Timestamp(rise.iloc[0]["iso_time"]).value)
    if start_ns >= end_ns:
        raise ValueError("The diary's sleep mark must precede the final-rise mark.")
    return start_ns, end_ns


def _merge_short_calm_gaps(moving: np.ndarray, t_ns: np.ndarray, gap_s: float) -> None:
    """Merge calm gaps shorter than gap_s between two movement runs, in place."""
    if gap_s <= 0 or not moving.any():
        return

    edges = np.diff(np.r_[False, moving, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)  # exclusive
    min_gap_ns = gap_s * 1e9

    for i in range(len(ends) - 1):
        gap_start, gap_end = ends[i], starts[i + 1]
        if gap_end > gap_start and t_ns[gap_end] - t_ns[gap_start - 1] < min_gap_ns:
            moving[gap_start:gap_end] = True


def _expand_movement_guard(
    moving: np.ndarray, t_ns: np.ndarray, guard_s: float, window_end_ns: int
) -> np.ndarray:
    """Mark up to guard_s before and after each detected movement bout as moving."""
    if guard_s < 0:
        raise ValueError("guard_band_s must be non-negative.")
    if guard_s == 0 or not moving.any():
        return moving.copy()

    guard_ns = int(round(guard_s * 1e9))
    expanded = moving.copy()
    edges = np.diff(np.r_[False, moving, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)  # exclusive

    for start, end in zip(starts, ends):
        bout_start_ns = int(t_ns[start])
        bout_end_ns = int(t_ns[end]) if end < len(t_ns) else int(window_end_ns)
        guard_start_ns = max(int(t_ns[0]), bout_start_ns - guard_ns)
        guard_end_ns = min(int(window_end_ns), bout_end_ns + guard_ns)
        first = int(np.searchsorted(t_ns, guard_start_ns, side="left"))
        stop = int(np.searchsorted(t_ns, guard_end_ns, side="left"))
        expanded[first:stop] = True

    return expanded


def mark_night(night: str, output_file: Path | None = None) -> pd.DataFrame:
    """Create contiguous rest/movement intervals for the diary-defined sleep window."""
    config = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))
    marking = config["marking"]
    threshold = float(marking["motion_threshold_deg_s"])
    smoothing_s = float(marking["smoothing_s"])
    merge_gap_s = float(marking.get("merge_gap_s", 0))
    guard_band_s = float(marking.get("guard_band_s", 0))

    # load_stream is the project's synchronization boundary: use its shared
    # timestamps rather than local file names or wall-clock guesses.
    gyro = load_stream(night, "Verity", "gyro")
    t_ns = gyro["t_ns"]
    if np.any(np.diff(t_ns) <= 0):
        raise ValueError(f"Gyroscope timestamps are not strictly increasing for {night}.")

    start_ns, end_ns = _diary_window(night)
    first = int(np.searchsorted(t_ns, start_ns, side="left"))
    stop = int(np.searchsorted(t_ns, end_ns, side="left"))
    if first >= stop:
        raise ValueError(f"No Verity gyroscope samples inside the diary window for {night}.")

    # Never silently classify a missing signal interval as rest or movement.
    gaps = gyro["gaps"]
    if not gaps.empty:
        overlaps = (gaps["start_ns"] < end_ns) & (gaps["end_ns"] > start_ns)
        if overlaps.any():
            raise ValueError(
                f"Verity gyroscope has {int(overlaps.sum())} data gap(s) inside the sleep window; "
                "resolve or explicitly represent them before exporting two-class labels."
            )

    window_t = t_ns[first:stop]
    axes_deg_s = gyro["values"][first:stop].astype(np.float64) / 1000.0
    angular_speed = np.linalg.norm(axes_deg_s, axis=1)

    # A median filter suppresses isolated sensor spikes while retaining short
    # sustained turns. The configured duration is converted using this night's
    # measured sample rate, not the nominal 52 Hz.
    filter_size = max(1, int(round(gyro["fs_hz"] * smoothing_s)))
    if filter_size % 2 == 0:
        filter_size += 1
    smoothed = median_filter(angular_speed, size=filter_size, mode="nearest")
    moving = smoothed >= threshold
    _merge_short_calm_gaps(moving, window_t, merge_gap_s)
    moving = _expand_movement_guard(moving, window_t, guard_band_s, end_ns)

    changes = np.flatnonzero(moving[1:] != moving[:-1]) + 1
    boundaries = [start_ns, *map(int, window_t[changes]), end_ns]
    labels = ["движение" if moving[0] else "спокойствие"]
    labels.extend("движение" if moving[i] else "спокойствие" for i in changes)

    rows = []
    for lo, hi, label in zip(boundaries[:-1], boundaries[1:], labels):
        if hi <= lo:
            continue
        rows.append(
            {
                "night": night,
                "start_ns": lo,
                "end_ns": hi,
                "label": label,
                "start_local": pd.Timestamp(lo, unit="ns", tz="UTC")
                .tz_convert(LOCAL_TIMEZONE)
                .isoformat(),
                "end_local": pd.Timestamp(hi, unit="ns", tz="UTC")
                .tz_convert(LOCAL_TIMEZONE)
                .isoformat(),
                "duration_s": (hi - lo) / 1e9,
            }
        )
    result = pd.DataFrame(rows)

    if output_file is None:
        output_file = ROOT / "results/marking" / f"{night}_intervals.csv"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_file, index=False, encoding="utf-8")

    total_s = (end_ns - start_ns) / 1e9
    moving_s = float(result.loc[result["label"].eq("движение"), "duration_s"].sum())
    print(f"Night: {night}")
    print(f"Diary window: {pd.Timestamp(start_ns, unit='ns', tz='UTC').tz_convert(LOCAL_TIMEZONE)}"
          f" — {pd.Timestamp(end_ns, unit='ns', tz='UTC').tz_convert(LOCAL_TIMEZONE)}")
    print(f"Gyro threshold: {threshold:g} deg/s; median filter: {smoothing_s:g} s; "
          f"merge calm gaps: <{merge_gap_s:g} s; movement guard: ±{guard_band_s:g} s")
    print(f"Intervals: {len(result)}; movement: {moving_s / 60:.2f} min "
          f"({100 * moving_s / total_s:.3f}% of diary window)")
    print(f"Saved: {output_file}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("night", help="Night code from analysis/config/nights.yaml")
    parser.add_argument("--output", type=Path, help="Optional output CSV path")
    args = parser.parse_args()
    mark_night(args.night, args.output)


if __name__ == "__main__":
    main()
