"""В4: выбор оптических каналов Verity и объединение их сигналов или отметок."""

from typing import NamedTuple

import numpy as np
from scipy.signal import periodogram

CHANNELS = ("ppg0", "ppg1", "ppg2")  # порядок важен; ambient не участвует
SINGLE = ("ch0", "ch1", "ch2")
CHANNEL_MODES = (*SINGLE, "best", "best_window", "mean", "snr", "median")
SCORE_WINDOW_S = 16
CONSENSUS_NS = 100_000_000  # максимальный разброс отметок одной волны, 100 мс


class ChannelQuality(NamedTuple):
    window_size: int
    by_block: list[np.ndarray]  # по каждому блоку: окно × канал
    night: np.ndarray  # медианы оценок каждого канала за ночь


def channel_quality(signals, blocks, fs_hz):
    """Доля мощности вокруг пика (0,5–3 Гц, ±0,13 Гц) в полосе 0,3–8 Гц.
    Полные неперекрывающиеся окна; равные оценки разрешаются по номеру канала.
    Если полных окон нет, оценки нулевые: ch0 для best, равные веса для snr.
    """
    width = round(SCORE_WINDOW_S * fs_hz)
    scores = []
    for block in blocks:
        n = (block.stop - block.start) // width
        rows = np.empty((n, len(CHANNELS)))
        for col, signal in enumerate(signals):
            x = signal[block]
            for k in range(0, n, 32):
                end = min(k + 32, n)
                windows = x[k * width : end * width].reshape(-1, width)
                freq, power = periodogram(
                    windows.astype(float),
                    fs_hz,
                    window="hann",
                    detrend="constant",
                    axis=-1,
                )
                pulse = (freq >= 0.5) & (freq <= 3)
                total = power[:, (freq >= 0.3) & (freq <= 8)].sum(axis=1)
                center = freq[pulse][np.argmax(power[:, pulse], axis=1)]
                near = np.abs(freq[None, :] - center[:, None]) <= 0.13
                peak = (power * near).sum(axis=1)
                valid = np.isfinite(total) & (total > 0)
                rows[k:end, col] = np.divide(
                    peak, total, out=np.zeros_like(peak), where=valid
                )
        scores.append(rows)
    all_windows = np.concatenate(scores) if scores else np.empty((0, len(CHANNELS)))
    if not len(all_windows):
        return ChannelQuality(width, scores, np.zeros(len(CHANNELS)))
    return ChannelQuality(width, scores, np.median(all_windows, axis=0))


def window_signal(signals, quality, block_index):
    """Лучший канал в каждом окне; меняем только постоянное смещение на стыке."""
    rows = quality.by_block[block_index]
    fallback = int(np.argmax(quality.night))
    if not len(rows):
        return signals[fallback]
    choices = np.argmax(rows, axis=1)
    choices[np.max(rows, axis=1) <= 0] = fallback
    changes = np.flatnonzero(np.diff(choices)) + 1
    if not len(changes):
        return signals[choices[0]]
    # Короткий хвост остаётся на последнем канале. Не добавляем скачок уровня
    # при переключении: в момент перехода новый канал продолжает старый.
    signal = np.empty(len(signals[0]), dtype=float)
    start, channel, offset = 0, choices[0], 0.0
    for window in changes:
        stop = window * quality.window_size
        signal[start:stop] = signals[channel][start:stop] + offset
        new = choices[window]
        offset += float(signals[channel][stop]) - float(signals[new][stop])
        start, channel = stop, new
    signal[start:] = signals[channel][start:] + offset
    return signal


def snr_weights(quality):
    """Фиксированные на ночь веса: мощность пика / остаточная мощность полосы."""
    q = np.clip(quality.night, 0, 1)
    if not q.any():
        # Нет информации для предпочтения какого-либо канала.
        return np.full(len(q), 1 / len(q))
    ratio = q / np.maximum(1 - q, np.finfo(float).eps)
    return ratio / ratio.sum()


def median_beat_times(trains):
    """Консенсус минимум двух разных каналов в пределах 100 мс, в одном блоке.
    Каждая отметка участвует не более одного раза; одиночные отметки отбрасываются.
    """
    pos = [0] * len(trains)
    beats = []
    while True:
        heads = [
            (int(seq[i]), c)
            for c, (seq, i) in enumerate(zip(trains, pos))
            if i < len(seq)
        ]
        if not heads:
            break
        limit = min(heads)[0] + CONSENSUS_NS
        votes = sorted((time, c) for time, c in heads if time <= limit)
        for _, c in votes:
            pos[c] += 1
        if len(votes) == 3:
            beats.append(votes[1][0])
        elif len(votes) == 2:
            a, b = votes[0][0], votes[1][0]
            beats.append(a + (b - a) // 2)
    return np.asarray(beats, dtype=np.int64)


def detect_channel_modes(raw, modes, quality, k, detect):
    """Применить режимы В4 к блоку; detect возвращает метки по методам уточнения."""
    # Если ch0, best и median используют один и тот же канал, его детектор
    # работает лишь раз. Кэш живёт только в пределах непрерывного блока.
    single = {}

    def channel_times(i):
        if i not in single:
            single[i] = detect(raw[i])
        return single[i]

    for mode in modes:
        if mode in SINGLE:
            times = channel_times(SINGLE.index(mode))
        elif mode == "best":
            times = channel_times(int(np.argmax(quality.night)))
        elif mode == "best_window":
            times = detect(window_signal(raw, quality, k))
        elif mode == "mean":
            times = detect(np.mean(raw, axis=0))
        elif mode == "snr":
            signal = sum(w * x for w, x in zip(snr_weights(quality), raw))
            times = detect(signal)
        elif mode == "median":
            trains = [channel_times(i) for i in range(len(raw))]
            times = {
                method: median_beat_times([train[method] for train in trains])
                for method in trains[0]
            }
        yield mode, times
