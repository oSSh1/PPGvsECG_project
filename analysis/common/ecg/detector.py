"""Детектирование R-пиков и оценка пригодности ЭКГ-записи для анализа."""


from pathlib import Path
import yaml

import numpy as np
import pandas as pd
import neurokit2 as nk

from analysis.common.sync.sync import load_stream


# ---------------------------------------------------------------------------
# Настройки
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]
V0_FILE = ROOT / "analysis/config/v0.yaml"

PARAMETERS = yaml.safe_load(V0_FILE.read_text(encoding="utf-8"))["ecg"]

QUALITY_WINDOW_S = PARAMETERS["quality_window_s"]      # минимальная длина хорошего промежутка, с

# ---------------------------------------------------------------------------
# 1. Разбиение записи на непрерывные куски
# ---------------------------------------------------------------------------

def ecg_to_chunks(ecg_data: pd.DataFrame, gaps: pd.DataFrame) -> dict:
    """Разбивает ЭКГ на куски по временным разрывам из load_stream.

    ecg_data: DataFrame со столбцами t_ns и values.
    gaps: DataFrame со столбцами start_ns и end_ns.

    Возвращает словарь с массивами t_ns и values для каждого куска.
    """
    t_ns = ecg_data["t_ns"].to_numpy()
    values = ecg_data["values"].to_numpy()

    if gaps.empty:
        return {"t_ns": [t_ns], "values": [values]}

    # start_ns — время отсчёта перед разрывом. Разделяем после него.
    split_indices = np.searchsorted(t_ns, gaps["start_ns"].to_numpy(), side="right")
    split_indices = np.unique(split_indices)
    boundaries = np.r_[0, split_indices, len(t_ns)]

    chunks = {"t_ns": [], "values": []}
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if start >= end:
            continue
        chunks["t_ns"].append(t_ns[start:end])
        chunks["values"].append(values[start:end])

    return chunks

# ---------------------------------------------------------------------------
# 2. Детектирование и сравнение R-пиков
# ---------------------------------------------------------------------------

import numpy as np


def parabola_peak(x_data, y_data):
    x_data = np.asarray(x_data, dtype=np.int64)
    x0 = int(x_data[1])

    # Переносим начало координат в центральный отсчёт
    x = (x_data - x0).astype(float) / 1e9

    A_matrix = np.array([[i**2, i, 1] for i in x])
    B_vector = np.asarray(y_data)

    a, b, c = np.linalg.solve(A_matrix, B_vector)

    if np.isclose(a, 0):
        return x0

    return x0 + int(round(-b / (2 * a) * 1e9))


def interpolated_peaks(chunk_values, chunk_t_ns, rpeaks):
    rpeaks_precise = []

    for i in rpeaks:
        if i <= 0 or i >= len(chunk_t_ns) - 1:
            continue

        data = [i - 1, i, i + 1]
        x_data = chunk_t_ns[data]
        y_data = chunk_values[data]

        rpeaks_precise.append(parabola_peak(x_data, y_data))

    return rpeaks_precise

def define_rpeaks(
    ecg_data: pd.DataFrame,
    gaps: pd.DataFrame,
    fs_hz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Возвращает совпавшие R-пики и временные метки несовпадений, в нс."""
    chunks = ecg_to_chunks(ecg_data, gaps)
    true_peaks = []
    normality_RR_all = []


    for chunk_values, chunk_t_ns in zip(chunks["values"], chunks["t_ns"]):
        if len(chunk_values) == 0:
            continue

        chunk_values_cleaned = nk.ecg_clean(chunk_values, sampling_rate=fs_hz, method='neurokit')

        # 1. NeuroKit2
        _, info = nk.ecg_peaks(chunk_values_cleaned, sampling_rate=fs_hz, correct_artifacts=False)
        r_peaks_nk = info["ECG_R_Peaks"]

        # Анализ RR без применения коррекции пиков
        artifacts, _ = nk.signal_fixpeaks(
            r_peaks_nk,
            sampling_rate=fs_hz,
            method="Kubios",
            iterative=False
        )

        # Все пики изначально считаем нормальными
        normality_RR = np.ones(len(r_peaks_nk), dtype=int)

        # Подозрительные RR-паттерны
        abnormal_rr_indices = (
            list(artifacts["ectopic"])
            + list(artifacts["longshort"])
        )

        # RR[i] заканчивается на R-пике rpeaks[i]
        for i in abnormal_rr_indices:
            if 1 <= i < len(r_peaks_nk):
                normality_RR[i] = 0
        
        normality_RR_all.extend(normality_RR)
        rpeaks = interpolated_peaks(chunk_values, chunk_t_ns, r_peaks_nk)
        true_peaks.append(rpeaks)

    true_peaks = (
        np.concatenate(true_peaks)
        if true_peaks
        else np.array([], dtype=np.int64)
    )

    return (
        true_peaks,
        np.asarray(normality_RR_all, dtype=int),
    )

# ---------------------------------------------------------------------------
# 3. Оценка качества записи окнами по QUALITY_WINDOW_S
# ---------------------------------------------------------------------------

def define_quality_mask(
    ecg_data: pd.DataFrame,
    gaps: pd.DataFrame,
    fs_hz: float,
    quality_window_s: float = QUALITY_WINDOW_S,
) -> pd.DataFrame:

    t_ns = ecg_data["t_ns"].to_numpy()
    ecg = ecg_data["values"].to_numpy()

    if len(t_ns) == 0:
        return pd.DataFrame(columns=["start_ns", "end_ns", "quality"])

    window_ns = int(round(quality_window_s * 1e9))
    recording_end_ns = t_ns[-1] + int(round(1e9 / fs_hz))

    start_ns = np.arange(
        t_ns[0], recording_end_ns, window_ns, dtype=np.int64
    )
    end_ns = np.minimum(start_ns + window_ns, recording_end_ns)

    quality = []

    for start, end in zip(start_ns, end_ns):

        # Если окно пересекается с пропущенным участком, оно плохое
        if not gaps.empty:
            if ((gaps["start_ns"] < end) & (gaps["end_ns"] > start)).any():
                quality.append("Unacceptable")
                continue

        # Оцениваем качество сигнала внутри окна
        mask = (t_ns >= start) & (t_ns < end)
        ecg_window = ecg[mask]

        if len(ecg_window) == 0:
            quality.append("Unacceptable")
            continue

        quality_score = nk.ecg_quality(
            ecg_window,
            sampling_rate=fs_hz,
            method="zhao",
        )

        quality.append(pd.Series(np.atleast_1d(quality_score)).mode().iloc[0])

    return pd.DataFrame({
        "start_ns": start_ns,
        "end_ns": end_ns,
        "quality": quality,
    })


def _merge_intervals(
    intervals: pd.DataFrame,
) -> pd.DataFrame:
    """Объединяет пересекающиеся и соседние интервалы."""
    merged = []

    for row in intervals.itertuples(index=False):
        if merged and row.start_ns <= merged[-1][1]:
            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], row.end_ns),
            )
        else:
            merged.append((row.start_ns, row.end_ns))

    return pd.DataFrame(merged, columns=["start_ns", "end_ns"])

def excellent_quality_mask(
    quality_mask: pd.DataFrame,
) -> pd.DataFrame:
    """Возвращает объединённые интервалы качества != Excellent."""
    intervals = quality_mask.loc[
        quality_mask["quality"] != "Excellent",
        ["start_ns", "end_ns"],
    ].sort_values("start_ns")

    return _merge_intervals(intervals)


def acceptable_quality_mask(
    quality_mask: pd.DataFrame,
) -> pd.DataFrame:
    """Возвращает объединённые интервалы качества == Unacceptable."""
    intervals = quality_mask.loc[
        quality_mask["quality"] == "Unacceptable",
        ["start_ns", "end_ns"],
    ].sort_values("start_ns")

    return _merge_intervals(intervals)

# ---------------------------------------------------------------------------
# 4. Основная функция
# ---------------------------------------------------------------------------

def ecg_detector(
    night: str,
    device: str = "H10",
    stream: str = "ecg",
    quality_window_s: float = QUALITY_WINDOW_S,
) -> dict:
    """
    Возвращает словарь:
    r_peaks — уточнённые временные метки R-пиков, нс;
    normality_RR — нормальность RR-интервалов;
    gaps — pd.DataFrame с участками плохого качества.
    """

    # Загружаем запись
    data = load_stream(night, device, stream)

    t_ns = np.asarray(data["t_ns"], dtype=np.int64)
    values = np.asarray(data["values"])
    fs_hz = data["fs_hz"]
    gaps = data["gaps"]

    # Для ЭКГ оставляем одномерный массив значений
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    elif values.ndim != 1:
        raise ValueError(
            f"Ожидался одноканальный сигнал ЭКГ, получена форма {values.shape}"
        )

    if len(t_ns) == 0:
        raise ValueError(f"Запись {night} не содержит отсчётов ЭКГ")

    ecg_data = pd.DataFrame({
        "t_ns": t_ns,
        "values": values,
    })

    # Детектирование и оценка R-пиков
    r_peaks, normality_RR = define_rpeaks(
        ecg_data,
        gaps,
        fs_hz,
    )

    # Оценка качества самого сигнала
    quality = define_quality_mask(
        ecg_data,
        gaps,
        fs_hz,
        quality_window_s,
    )

    gaps = excellent_quality_mask(quality)

    return {
        "r_peaks": r_peaks.tolist(),
        "normality_RR": normality_RR.tolist(),
        "gaps": gaps
    }