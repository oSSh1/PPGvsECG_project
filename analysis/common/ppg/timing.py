"""В3: частота детекции и уточнение максимума, минимума или пересечения уровня."""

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
    if t.ndim != 1 or t.dtype != np.int64:
        raise ValueError("Ожидается одномерная шкала int64 в наносекундах")
    if not len(t):
        return []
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
    if not (np.isfinite(y).all() and y[2] > y[1] and y[2] > y[3]):
        return None
    x = (t[i - 2 : i + 3] - t[i]) * 1e-9
    spline = CubicSpline(x, y)
    roots = spline.derivative().roots(extrapolate=False)
    peaks = roots[(roots >= x[1]) & (roots <= x[3]) & (spline(roots, 2) < 0)]
    if not len(peaks):
        return None
    return int(t[i]) + round(float(peaks[np.argmax(spline(peaks))]) * 1e9)


def _crossing_time_ns(t, feature, i, level, method):
    """Уточнить midpoint: восходящее пересечение уровня между i−1 и i.

    parabola интерполирует три точки квадратичным полиномом, spline — пять
    кубическим сплайном. В обоих случаях ищется корень, а не вершина.
    """
    radius = 1 if method == "parabola" else 2
    if not radius <= i < len(feature) - radius:
        return None
    if not feature[i - 1] < level <= feature[i]:
        return None
    x = (t[i - radius : i + radius + 1] - t[i]) * 1e-9
    y = feature[i - radius : i + radius + 1] - level
    if not np.isfinite(y).all():
        return None
    if method == "parabola":
        left, right = x[0], x[2]
        slope_left = (y[0] - y[1]) / left
        slope_right = (y[2] - y[1]) / right
        a = (slope_right - slope_left) / (right - left)
        b = slope_left - a * left
        roots = np.roots([a, b, y[1]])
        roots = roots[np.isreal(roots)].real
        roots = roots[2 * a * roots + b > 0]
    else:
        spline = CubicSpline(x, y)
        roots = spline.roots(extrapolate=False)
        roots = roots[spline(roots, 1) > 0]
    roots = roots[(roots >= x[radius - 1]) & (roots <= 0)]
    if not len(roots):
        return None
    linear = x[radius - 1] * y[radius] / (y[radius] - y[radius - 1])
    root = roots[np.argmin(np.abs(roots - linear))]
    return int(t[i]) + round(float(root) * 1e9)


def _upsampled_times(t, feature, indices, levels=None):
    """Сетка 8×: локальный максимум или первое пересечение уровня снизу."""
    factor, radius = 8, 12  # окно шире полудлины интерполяционного фильтра (10)
    result = t[indices].copy()
    valid = np.flatnonzero((indices >= radius) & (indices < len(feature) - radius))
    centers = indices[valid]
    if levels is None:
        local_max = (feature[centers] > feature[centers - 1]) & (
            feature[centers] > feature[centers + 1]
        )
        valid = valid[local_max]
    else:
        crossing = (feature[centers - 1] < levels[valid]) & (
            levels[valid] <= feature[centers]
        )
        valid = valid[crossing]
    for start in range(0, len(valid), 512):
        positions = valid[start : start + 512]
        centers = indices[positions]
        windows = feature[centers[:, None] + np.arange(-radius, radius + 1)]
        dense = resample_poly(
            windows - windows[:, radius, None], factor, 1, axis=1, padtype="line"
        )
        middle = radius * factor
        if levels is None:
            phase = (
                dense[:, middle - factor : middle + factor + 1].argmax(axis=1) - factor
            )
        else:
            crossing = dense[:, middle - factor : middle + 1]
            crossing = crossing + windows[:, radius, None] - levels[positions, None]
            bracketed = (crossing[:, 0] <= 0) & (crossing[:, -1] >= 0)
            phase = (crossing[bracketed] >= 0).argmax(axis=1) - factor
            positions, centers = positions[bracketed], centers[bracketed]
        left = centers + phase // factor
        rem = phase % factor
        result[positions] = (
            t[left] + ((t[left + 1] - t[left]) * rem + factor // 2) // factor
        )
    return result


def refine_times(t, feature, indices, method, *, levels=None):
    """Меняется только положение метки; все методы получают одни кандидаты.

    Если уточнение невозможно (край, плато), остаётся время исходного отсчёта.
    Выбор интерполяции сам по себе не удаляет найденные детектором удары.
    По умолчанию ищется максимум feature (производная для maxd, волна для
    peak, отрицание волны для onset). levels задаёт уровни midpoint по ударам.
    """
    if method not in INTERPOLATIONS:
        raise ValueError(f"Интерполяция: выберите из {', '.join(INTERPOLATIONS)}")
    t = np.asarray(t, dtype=np.int64)
    feature = np.asarray(feature, dtype=float)
    indices = np.asarray(indices, dtype=np.intp)
    if levels is not None:
        levels = np.asarray(levels, dtype=float)
        if levels.shape != indices.shape:
            raise ValueError("Для midpoint нужен один уровень на каждую отметку")
    if method == "none":
        return t[indices]
    if method == "upsample":
        return _upsampled_times(t, feature, indices, levels)
    refine = {"parabola": parabola_time_ns, "spline": _spline_time_ns}[method]
    result = t[indices].copy()
    for k, i in enumerate(indices):
        refined = (
            refine(t, feature, i)
            if levels is None
            else _crossing_time_ns(t, feature, i, levels[k], method)
        )
        if refined is not None:
            result[k] = refined
    return result
