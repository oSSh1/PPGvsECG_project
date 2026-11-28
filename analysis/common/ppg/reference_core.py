"""В2–В1: полосовой фильтр, поиск пульсовых волн и опорной точки."""

from typing import NamedTuple

import neurokit2 as nk
import numpy as np

BANDS_HZ = ((0.3, 4), (0.3, 8), (0.5, 4), (0.5, 8))
FIDUCIALS = ("maxd", "peak", "onset", "midpoint")


class PulseWaves(NamedTuple):
    wave: np.ndarray
    derivative: np.ndarray
    feet: np.ndarray
    tops: np.ndarray


class FiducialPoints(NamedTuple):
    feature: np.ndarray  # максимум этой функции, либо пересечение levels снизу
    indices: np.ndarray
    levels: np.ndarray | None = None  # только для midpoint


def _locate(fiducial, wave, derivative, foot, top):
    if fiducial == "peak":
        return top
    if fiducial == "onset":
        return foot
    if fiducial == "maxd":
        idx = foot + int(np.argmax(derivative[foot:top]))
        # Отсчёт прямо перед вершиной тоже лежит на фронте; его правый
        # сосед (сама вершина) доступен для последующего уточнения В3.
        return idx if foot < idx < top and derivative[idx] > 0 else None
    if fiducial == "midpoint":
        level = wave[foot] + 0.5 * (wave[top] - wave[foot])
        above = np.flatnonzero(wave[foot : top + 1] >= level)
        return foot + int(above[0]) if above.size else None
    raise ValueError(f"Неизвестная опорная точка: {fiducial}")


def ppg_cleaned(raw, sampling_rate, band_hz):
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 1:
        raise ValueError("Фильтр принимает один оптический канал")
    wave = nk.signal_filter(
        -(raw - raw.mean()),
        sampling_rate=sampling_rate,
        lowcut=band_hz[0],
        highcut=band_hz[1],
        method="butterworth",
        order=4,
    )
    return np.asarray(wave)


def detect_waves(raw, fs_hz, band_hz, refractory_s):
    """Один непрерывный канал → отфильтрованная волна и систолические пики.

    Общая часть для детектора опорных точек и независимой оценки качества.
    """
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 1:
        raise ValueError("Детектор принимает один оптический канал")
    if not np.isfinite(raw).all():
        raise ValueError("В исходном канале обнаружены нечисловые отсчёты")
    if not 0 < band_hz[0] < band_hz[1] < fs_hz / 2:
        raise ValueError("Полоса фильтра должна лежать между 0 и половиной частоты")
    if not np.isfinite(refractory_s) or refractory_s <= 0:
        raise ValueError("Интервал между волнами должен быть положительным")
    guard = int(np.ceil(fs_hz / band_hz[0]))
    if len(raw) < 2 * guard + 3:
        return np.empty(0), np.empty(0, dtype=np.intp)
    if np.ptp(raw) == 0:
        return np.zeros_like(raw), np.empty(0, dtype=np.intp)

    # 1. Фильтр: инверсия + полосовой Баттерворт 4-го порядка
    wave = ppg_cleaned(raw, fs_hz, band_hz)

    # 2. Систолические пики средствами NeuroKit2
    try:
        info = nk.ppg_findpeaks(
            wave, sampling_rate=fs_hz, method="elgendi", mindelay=refractory_s
        )
    except IndexError:
        # Elgendi в NeuroKit2 обращается к beg_waves[0], даже если волн нет.
        return wave, np.empty(0, dtype=np.intp)
    peaks = np.asarray(info["PPG_Peaks"], dtype=int)
    peaks = peaks[(peaks >= guard) & (peaks < len(wave) - guard)]
    return wave, peaks


def prepare_block(t_ns, raw, fs_hz, band_hz, refractory_s):
    """Один непрерывный канал → волны, общие для всех опорных точек В1."""
    t_ns = np.asarray(t_ns)
    if t_ns.ndim != 1 or len(t_ns) != len(raw) or np.any(np.diff(t_ns) <= 0):
        raise ValueError("Время и сигнал должны совпадать по длине; время возрастает")
    wave, peaks = detect_waves(raw, fs_hz, band_hz, refractory_s)
    if not len(wave):
        return PulseWaves(
            wave, wave, np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
        )
    guard = int(np.ceil(fs_hz / band_hz[0]))

    # 3. Производная по реальным временным меткам
    # Вычитаем начало ДО перевода в float, сохраняя точность эпохи ~10¹⁸ нс.
    t = (t_ns - t_ns[0]).astype(float) * 1e-9
    derivative = np.gradient(wave, t)

    # 4. Границы переднего фронта каждой волны
    feet, tops = [], []
    for k, top in enumerate(peaks):
        start = max(guard, top - round(0.45 * fs_hz), peaks[k - 1] + 1 if k else 0)
        if top - start < 3:
            continue
        foot = start + int(np.argmin(wave[start:top]))
        feet.append(foot)
        tops.append(top)
    return PulseWaves(
        wave,
        derivative,
        np.asarray(feet, dtype=np.intp),
        np.asarray(tops, dtype=np.intp),
    )


def locate_points(waves, fiducial):
    """Выбрать опорные точки и функцию для их последующего уточнения В3."""
    if fiducial not in FIDUCIALS:
        raise ValueError(f"fiducial должен быть из {FIDUCIALS}")
    out, levels = [], []
    for foot, top in zip(waves.feet, waves.tops):
        idx = _locate(fiducial, waves.wave, waves.derivative, foot, top)
        if idx is not None:
            out.append(int(idx))
            if fiducial == "midpoint":
                levels.append(
                    waves.wave[foot] + 0.5 * (waves.wave[top] - waves.wave[foot])
                )
    feature = waves.derivative if fiducial == "maxd" else waves.wave
    if fiducial == "onset":
        feature = -feature  # минимум волны = максимум её отрицания
    return FiducialPoints(
        feature,
        np.asarray(out, dtype=np.intp),
        np.asarray(levels) if fiducial == "midpoint" else None,
    )


def detect_block(t_ns, raw, fs_hz, band_hz, fiducial, refractory_s):
    """Производная и дискретные индексы точки.

    Полный конвейер использует prepare_block/locate_points, чтобы уточнять
    каждую опорную точку по соответствующей ей функции, а волны искать один раз.
    """
    waves = prepare_block(t_ns, raw, fs_hz, band_hz, refractory_s)
    points = locate_points(waves, fiducial)
    return waves.derivative, points.indices.tolist()


def detect_all(t_ns, raw, fs_hz, refractory_s, bands=BANDS_HZ, fiducials=FIDUCIALS):
    result = {}
    for band in bands:
        waves = prepare_block(t_ns, raw, fs_hz, band, refractory_s)
        for fiducial in fiducials:
            result[tuple(band), fiducial] = (
                waves.derivative,
                locate_points(waves, fiducial).indices.tolist(),
            )
    return result
