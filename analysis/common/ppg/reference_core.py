"""Временный блок: полоса, общий детектор и дискретная точка maxd."""

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt


def detect_block(t_ns, raw, fs_hz, band_hz, refractory_s):
    """Один непрерывный блок → производная и индексы найденных точек maxd."""
    guard = int(np.ceil(fs_hz / band_hz[0]))  # исключаем края двустороннего фильтра
    if len(raw) < 2 * guard + 3:
        return np.empty(0), []
    if not np.isfinite(raw).all():
        raise ValueError("В исходном канале обнаружены нечисловые отсчёты")
    sos = butter(4, band_hz, btype="bandpass", fs=fs_hz, output="sos")
    # В сыром оптическом канале приход волны уменьшает отражённый свет.
    wave = sosfiltfilt(sos, -np.asarray(raw, dtype=float))
    span = round(8 * fs_hz)
    starts = np.arange(0, len(wave), span)
    ends = np.minimum(starts + span, len(wave))
    amplitudes = [
        np.ptp(np.percentile(wave[i:j], [10, 90])) for i, j in zip(starts, ends)
    ]
    prominence = 0.35 * np.interp(
        np.arange(len(wave)), (starts + ends - 1) / 2, amplitudes
    )
    peaks, _ = find_peaks(
        wave,
        distance=int(np.ceil(refractory_s * fs_hz)),
        prominence=prominence,
        wlen=2 * round(fs_hz) + 1,
    )
    peaks = peaks[(peaks >= guard) & (peaks < len(wave) - guard)]

    derivative = np.zeros(len(wave))
    derivative[1:-1] = (wave[2:] - wave[:-2]) / ((t_ns[2:] - t_ns[:-2]) * 1e-9)
    beats = []
    for k, top in enumerate(peaks):
        start = max(guard, top - round(0.45 * fs_hz), peaks[k - 1] + 1 if k else 0)
        if top - start >= 3:
            foot = start + np.argmin(wave[start:top])
            index = foot + np.argmax(derivative[foot:top])
            if foot < index < top - 1 and derivative[index] > 0:
                beats.append(int(index))
    return derivative, beats
