import numpy as np
import neurokit2 as nk

BANDS_HZ = ([0.3, 4], [0.3, 8], [0.5, 4], [0.5, 8])
FIDUCIALS = ('maxd', 'peak', 'onset', 'midpoint')


def _locate(fiducial, wave, derivative, foot, top):
    if fiducial == "peak":
        return top
    if fiducial == "onset":
        return foot
    if fiducial == "maxd":
        idx = foot + int(np.argmax(derivative[foot:top]))
        return idx if foot < idx < top - 1 and derivative[idx] > 0 else None
    if fiducial == "midpoint":
        level = wave[foot] + 0.5 * (wave[top] - wave[foot])
        above = np.flatnonzero(wave[foot:top + 1] >= level)
        return foot + int(above[0]) if above.size else None
    raise ValueError(f"Неизвестная опорная точка: {fiducial}")

def ppg_cleaned(raw, sampling_rate, band_hz):
    wave = nk.signal_filter(-raw, sampling_rate=sampling_rate,
                                lowcut=band_hz[0], highcut=band_hz[1],
                                method="butterworth", order=4)
    return np.asarray(wave)

def detect_block(t_ns, raw, fs_hz, band_hz, fiducial, refractory_s):
    if fiducial not in FIDUCIALS:
        raise ValueError(f"fiducial должен быть из {FIDUCIALS}")
    guard = int(np.ceil(fs_hz / band_hz[0]))
    if len(raw) < 2 * guard + 3:
        return np.empty(0), []
    raw = np.asarray(raw, dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("В исходном канале обнаружены нечисловые отсчёты")

    # 1. Фильтр: инверсия + полосовой Баттерворт 4-го порядка
    wave = ppg_cleaned(raw, fs_hz, band_hz)

    # 2. Систолические пики средствами NeuroKit2
    info = nk.ppg_findpeaks(wave, sampling_rate=fs_hz, method="elgendi",
                            mindelay=refractory_s)
    peaks = np.asarray(info["PPG_Peaks"], dtype=int)
    peaks = peaks[(peaks >= guard) & (peaks < len(wave) - guard)]

    # 3. Производная по реальным временным меткам
    t = np.asarray(t_ns, dtype=float) * 1e-9
    derivative = np.gradient(wave, t)

    # 4. Опорная точка на каждом ударе
    out = []
    for k, top in enumerate(peaks):
        start = max(guard, top - round(0.45 * fs_hz),
                    peaks[k - 1] + 1 if k else 0)
        if top - start < 3:
            continue
        foot = start + int(np.argmin(wave[start:top]))
        idx = _locate(fiducial, wave, derivative, foot, top)
        if idx is not None:
            out.append(int(idx))
    return derivative, out


def detect_all(t_ns, raw, fs_hz, refractory_s,
                  bands=BANDS_HZ, fiducials=FIDUCIALS):
    return {(b, f): detect_block(t_ns, raw, fs_hz, b, f, refractory_s)
            for b in bands for f in fiducials}