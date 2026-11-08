from datetime import datetime

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from analysis.common.sync.sync import load_stream

NS_PER_DAY = 86400e9


def show_night(night, points=3000):
    """Окно просмотра ночи: ЭКГ, ФПГ, акселерометр и гироскоп друг под другом с общей осью времени.
    Приближение — лупой на панели окна. На экран выводится не больше points точек на линию:
    при большом масштабе — минимум и максимум каждого кусочка, при малом — все отсчёты."""
    panels = [
        ("ЭКГ H10, мкВ", "H10", "ecg", ["ecg_uv"]),
        ("ФПГ Verity, отсчёты АЦП", "Verity", "ppg", ["ppg0"]),
        ("Акселерометр Verity, mg", "Verity", "acc", ["x_mg", "y_mg", "z_mg"]),
        ("Гироскоп Verity, mdps", "Verity", "gyro", ["x_mdps", "y_mdps", "z_mdps"]),
    ]
    fig, axes = plt.subplots(len(panels), 1, sharex=True, figsize=(15, 9))
    shown = []                                        # (ось, время в днях, частота, [(значения, линия)])

    for ax, (title, device, stream, columns) in zip(axes, panels):
        s = load_stream(night, device, stream)
        x = s["t_ns"] / NS_PER_DAY                    # дни от 1970-01-01: так matplotlib хранит даты
        lines = []
        for col in columns:
            line, = ax.plot([], [], linewidth=0.6, label=col)
            lines.append((s["values"][:, s["columns"].index(col)].astype(float), line))
        ax.set_ylabel(title, fontsize=9)
        ax.grid(alpha=0.3)
        if len(columns) > 1:
            ax.legend(loc="upper right", fontsize=8)
        shown.append((ax, x, s["fs_hz"], lines))

    def thin(x, y, lo, hi, fs_hz):
        """Точки для экрана на отрезке [lo, hi] дней; на разрывах NaN, чтобы линия не тянулась через них."""
        a, z = np.searchsorted(x, [lo, hi])
        a, z = max(a - 1, 0), min(z + 1, len(x))
        x, y = x[a:z], y[a:z]
        if len(x) <= 2 * points:                      # мало точек — все отсчёты
            cut = np.flatnonzero(np.diff(x) > 1.5 / fs_hz / 86400) + 1
            return np.insert(x, cut, np.nan), np.insert(y, cut, np.nan)
        # много точек — делим отрезок на points кусочков по времени, в каждом минимум и максимум
        edges = np.linspace(lo, hi, points + 1)
        start = np.searchsorted(x, edges[:-1])
        full = np.diff(np.r_[start, len(x)]) > 0      # пустой кусочек — разрыв
        mins = np.full(points, np.nan)
        maxs = np.full(points, np.nan)
        mins[full] = np.minimum.reduceat(y, start[full])
        maxs[full] = np.maximum.reduceat(y, start[full])
        xs = np.repeat(edges[:-1], 2)
        ys = np.column_stack([mins, maxs]).ravel()
        return xs, ys

    def redraw(_=None):
        lo, hi = axes[0].get_xlim()
        for ax, x, fs_hz, lines in shown:
            for y, line in lines:
                line.set_data(*thin(x, y, lo, hi, fs_hz))
            ax.relim()
            ax.autoscale_view(scalex=False)           # ось y подстраивается под видимый кусок
        fig.canvas.draw_idle()

    start = min(x[0] for _, x, _, _ in shown)
    end = max(x[-1] for _, x, _, _ in shown)
    axes[0].set_xlim(start, end)
    tz = datetime.now().astimezone().tzinfo           # подписи в местном времени
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=tz))
    axes[-1].set_xlabel("время")
    axes[0].set_title(f"Ночь {night}")
    axes[0].callbacks.connect("xlim_changed", redraw)
    redraw()
    fig.tight_layout()
    plt.show()


show_night("p1_n05")