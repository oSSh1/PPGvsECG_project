"""В3: частота детекции и независимое уточнение времени maxd."""

from itertools import pairwise

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import resample_poly

NATIVE_HZ = 175
STUDY_RATES = (175, 87, 58, 44, 35, 25)
INTERPOLATIONS = ("none", "parabola", "spline", "upsample")


def native_blocks(t_ns, fs_hz):
    """Срезы непрерывных отсчётов load_stream, без интерполяции через пропуски."""
    if not np.isfinite(fs_hz) or abs(fs_hz - 175) > 3:
        raise ValueError(
            f"v0 ожидает исходную запись около 175 Гц, получено {fs_hz} Гц"
        )
    t = np.asarray(t_ns)
    if t.ndim != 1 or t.dtype != np.int64 or not len(t):
        raise ValueError("Ожидается непустая одномерная шкала int64 в наносекундах")
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError("Метки load_stream должны строго возрастать")
    # Тот же критерий разрыва, что и в load_stream.
    edges = np.r_[0, np.flatnonzero(dt > 1.5e9 / fs_hz) + 1, len(t)]
    return [slice(i, j) for i, j in pairwise(edges)]


def rate_grid(t, rate_hz):
    """Метки выходных отсчётов на общей шкале. Берём лишь точки внутри блока."""
    if rate_hz == NATIVE_HZ:
        return t
    count = (len(t) - 1) * rate_hz // NATIVE_HZ + 1
    # У k-го выходного отсчёта позиция k*175/rate_hz в исходном сигнале.
    i, rem = np.divmod(np.arange(count, dtype=np.int64) * NATIVE_HZ, rate_hz)
    step = t[np.minimum(i + 1, len(t) - 1)] - t[i]
    return t[i] + (step * rem + rate_hz // 2) // rate_hz


def at_rate(signal, rate_hz, count):
    """Полифазный ресемплинг с симметричным ФНЧ; один непрерывный блок."""
    if rate_hz == NATIVE_HZ or len(signal) <= 1:
        return signal
    # У оптических каналов большой постоянный уровень. Не превращаем его
    # в пульсацию из-за конечной точности полифазного фильтра.
    dc = float(np.mean(signal))
    return (
        dc
        + resample_poly(
            np.asarray(signal, dtype=float) - dc, rate_hz, NATIVE_HZ, padtype="line"
        )[:count]
    )


def parabola_time_ns(t_ns, feature, index):
    """Вершина параболы по трём точкам производной, на реальных метках времени."""
    if index is None or not 0 < index < len(feature) - 1:
        return None
    left, middle, right = map(float, feature[index - 1 : index + 2])
    if not (
        np.isfinite([left, middle, right]).all() and middle > left and middle > right
    ):
        return None
    # В float переводим только локальные разности, не абсолютное время ~10¹⁸ нс.
    center = int(t_ns[index])
    a = int(t_ns[index - 1]) - center
    b = int(t_ns[index + 1]) - center
    if not a < 0 < b:
        return None
    slope_a, slope_b = (left - middle) / a, (right - middle) / b
    curvature = (slope_b - slope_a) / (b - a)
    offset = -(slope_a - curvature * a) / (2 * curvature)
    return center + round(offset) if a <= offset <= b else None


def _spline_time_ns(t, feature, i):
    """Кубический сплайн по пяти точкам, максимум между соседями точки maxd."""
    if not 2 <= i < len(feature) - 2:
        return None
    y = feature[i - 2 : i + 3]
    if not (y[2] > y[1] and y[2] > y[3]):
        return None
    x = (t[i - 2 : i + 3] - t[i]) * 1e-9
    spline = CubicSpline(x, y)
    roots = spline.derivative().roots(extrapolate=False)
    peaks = roots[(roots >= x[1]) & (roots <= x[3]) & (spline(roots, 2) < 0)]
    if not len(peaks):
        return None
    return int(t[i]) + round(float(peaks[np.argmax(spline(peaks))]) * 1e9)


def _upsampled_times(t, feature, indices):
    """Уточнение на сетке 8×: локально повышаем частоту производной вокруг maxd."""
    factor, radius = 8, 12  # окно шире полудлины интерполяционного фильтра (10)
    indices = indices[(indices >= radius) & (indices < len(feature) - radius)]
    result = []
    for start in range(0, len(indices), 512):
        centers = indices[start : start + 512]
        windows = feature[centers[:, None] + np.arange(-radius, radius + 1)]
        dense = resample_poly(
            windows - windows[:, radius, None], factor, 1, axis=1, padtype="line"
        )
        middle = radius * factor
        phase = dense[:, middle - factor : middle + factor + 1].argmax(axis=1) - factor
        left = centers + phase // factor
        rem = phase % factor
        result.append(t[left] + ((t[left + 1] - t[left]) * rem + factor // 2) // factor)
    return np.concatenate(result) if result else np.empty(0, dtype=np.int64)


def refine_times(t, feature, indices, method):
    """Меняется только положение метки; все методы получают одни кандидаты."""
    if method == "none":
        return t[indices]
    if method == "upsample":
        return _upsampled_times(t, feature, indices)
    refine = {"parabola": parabola_time_ns, "spline": _spline_time_ns}[method]
    times = (refine(t, feature, i) for i in indices)
    return np.fromiter((v for v in times if v is not None), dtype=np.int64)
