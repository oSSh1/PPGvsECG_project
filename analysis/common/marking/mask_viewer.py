"""The same two-color interface as local_viewer, driven by ALL boolean CSV masks.

Run from project root:
    QT_QPA_PLATFORMTHEME=generic uv run --with pyqtgraph --with pyside6 \
        python -m analysis.common.marking.mask_viewer

No CSV files are modified. All boolean mask columns are discovered automatically.
Checked masks are combined using logical AND; numeric diagnostic columns are ignored.
"""

from __future__ import annotations

import sys
import re
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import median_filter

from analysis.common.sync.sync import ROOT, load_stream

try:
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore, QtWidgets
except ImportError as exc:  # pragma: no cover - depends on optional local GUI packages
    raise SystemExit(
        "Local GUI packages are missing. Run with: "
        "uv run --with pyqtgraph --with pyside6 "
        "python -m analysis.common.marking.mask_viewer"
    ) from exc


LOCAL_TZ = ZoneInfo("Europe/Moscow")
REST = "спокойствие"
MOVEMENT = "движение"
COLORS = {REST: "#79b77b", MOVEMENT: "#e66a5e"}
MASK_LABELS = {
    "ecg_present": "ECG есть",
    "ppg_present": "PPG есть",
    "gyro_present": "Гироскоп есть",
    "verity_acc_present": "Акселерометр Verity есть",
    "h10_acc_present": "Акселерометр H10 есть",
    "motion_gyro_raw": "Гироскоп: движение",
    "motion_gyro_guard": "Гироскоп: движение + окрестность",
    "motion_verity_acc_raw": "Verity ACC: движение",
    "motion_verity_acc_guard": "Verity ACC: движение + окрестность",
    "motion_h10_acc_raw": "H10 ACC: движение",
    "motion_h10_acc_guard": "H10 ACC: движение + окрестность",
    "motion_raw": "Движение (сырое)",
    "motion_step3_merged": "Движение: шаг 3 (объединение)",
    "motion_step4_expanded": "Движение: шаг 4 (расширение)",
    "motion_step5_final": "Движение: шаг 5 (итог)",
    "motion_or_guard": "Движение + окрестность",
    "motion_labels_known": "Метки движения известны",
    "rest_raw": "Покой (сырой)",
    "rest_step3": "Покой: шаг 3",
    "rest_step4": "Покой: шаг 4",
    "rest_step5": "Покой: шаг 5",
    "rest": "Покой",
    "both_present": "ECG и PPG есть",
    "candidate": "Готовая candidate",
}

DEFAULT = ("candidate",)


def load_mask_csv(path: Path) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("Файл CSV пуст")
    missing = {"start_ns", "end_ns"} - set(df.columns)
    if missing:
        raise ValueError(f"Нет колонок {', '.join(sorted(missing))}")
    for column in ("start_ns", "end_ns"):
        df[column] = pd.to_numeric(df[column], errors="raise").astype("int64")
    starts = df.start_ns.to_numpy()
    ends = df.end_ns.to_numpy()
    if np.any(ends <= starts) or np.any(starts[1:] != ends[:-1]):
        raise ValueError("Временные интервалы CSV должны идти подряд, без разрывов")
    # Detect boolean masks from the CSV, not from a fixed allowlist.
    # Numeric diagnostic columns (RMS, tilt, etc.) are not binary masks.
    keys = []
    for key in df.columns:
        if key in ("start_ns", "end_ns", "night"):
            continue
        series = df[key]
        if pd.api.types.is_bool_dtype(series):
            keys.append(key)
            continue
        if pd.api.types.is_numeric_dtype(series):
            # Only true binary numeric columns (0/1) count as masks.
            if not series.isna().any() and series.isin([0, 1]).all():
                df[key] = series.astype(bool)
                keys.append(key)
            continue
        # String-backed boolean columns, common when exporting masks.
        normalized = series.astype("string").str.strip().str.lower()
        if not normalized.isna().any() and normalized.isin(("true", "false", "1", "0")).all():
            df[key] = normalized.isin(("true", "1")).to_numpy(dtype=bool)
            keys.append(key)
    if not keys:
        raise ValueError("В CSV не найдено булевых столбцов с масками")
    return df, keys


def binary_runs(edges: np.ndarray, state: np.ndarray):
    """Yield maximal contiguous True/False runs, keeping ns values exact."""
    breaks = np.flatnonzero(state[1:] != state[:-1]) + 1
    for a, b in zip(np.r_[0, breaks], np.r_[breaks, len(state)]):
        yield int(edges[a]), int(edges[b]), bool(state[a])


class TimeAxis(pg.AxisItem):
    """Display seconds from the night's start as Moscow wall-clock time."""

    def __init__(self, start_ns: int, orientation: str = "bottom", **kwargs):
        super().__init__(orientation=orientation, **kwargs)
        self.start_ns = int(start_ns)

    def tickStrings(self, values, scale, spacing):
        result = []
        for value in values:
            dt = datetime.fromtimestamp(self.start_ns / 1e9 + value, timezone.utc).astimezone(LOCAL_TZ)
            result.append(dt.strftime("%H:%M:%S" if spacing < 60 else "%H:%M"))
        return result


class SelectViewBox(pg.ViewBox):
    """Left-drag selects a label range; right-drag remains available for panning."""

    rangeSelected = QtCore.Signal(float, float)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._select_start = None

    def mouseDragEvent(self, event, axis=None):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            if event.isStart():
                self._select_start = self.mapSceneToView(event.buttonDownScenePos()).x()
                event.accept()
                return
            if event.isFinish() and self._select_start is not None:
                end = self.mapSceneToView(event.scenePos()).x()
                self.rangeSelected.emit(float(self._select_start), float(end))
                self._select_start = None
            event.accept()
            return
        super().mouseDragEvent(event, axis=axis)


class LocalViewer(QtWidgets.QMainWindow):
    def __init__(self, csv_path: Path):
        super().__init__()
        self.csv_path = Path(csv_path)
        self.mask_df, self.mask_keys = load_mask_csv(self.csv_path)
        self.start_ns = int(self.mask_df.start_ns.iloc[0])
        self.end_ns = int(self.mask_df.end_ns.iloc[-1])
        self.night = (str(self.mask_df.night.iloc[0]) if "night" in self.mask_df
                      else re.sub(r"_common_mask.*$", "", self.csv_path.stem))
        self.values = {key: self.mask_df[key].to_numpy(dtype=bool) for key in self.mask_keys}
        self.edges = np.r_[self.mask_df.start_ns.to_numpy(dtype=np.int64), self.end_ns]
        self._syncing = False
        self._regions = []
        self._overview_regions = []
        self.checkboxes = {}

        config = yaml.safe_load((ROOT / "analysis/config/v0.yaml").read_text(encoding="utf-8"))["marking"]
        threshold = float(config["motion_threshold_deg_s"])
        smooth_s = float(config["smoothing_s"])

        self.statusBar().showMessage(f"Загрузка сигналов ночи {self.night}…")
        QtWidgets.QApplication.processEvents()
        gyro = load_stream(self.night, "Verity", "gyro")
        acc = load_stream(self.night, "Verity", "acc")
        if np.any(np.diff(gyro["t_ns"]) <= 0) or np.any(np.diff(acc["t_ns"]) <= 0):
            raise ValueError("Временные метки Verity должны строго возрастать.")
        self.gyro_t = (gyro["t_ns"].astype(np.float64) - self.start_ns) / 1e9
        axes = gyro["values"].astype(np.float64) / 1000.0
        speed = np.linalg.norm(axes, axis=1)
        k = max(1, int(round(gyro["fs_hz"] * smooth_s)))
        k += (k + 1) % 2
        self.gyro_y = median_filter(speed, size=k, mode="nearest")
        self.acc_t = (acc["t_ns"].astype(np.float64) - self.start_ns) / 1e9
        self.acc_y = acc["values"].astype(np.float64)
        self.acc_names = list(acc["columns"])
        self.threshold = threshold

        self.setWindowTitle(f"Маски ночи — {self.night}")
        self.resize(1450, 950)
        root = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(root)
        self.setCentralWidget(root)
        self.overview = pg.PlotWidget(axisItems={"bottom": TimeAxis(self.start_ns)})
        self.overview.setMinimumHeight(190)
        self.overview.setLabel("left", "Обзор", units="|ω| °/с")
        self.overview.showGrid(x=True, y=True, alpha=0.2)
        self.overview.setMouseEnabled(x=False, y=False)
        layout.addWidget(self.overview)
        self.overview_labels = pg.PlotWidget(axisItems={"bottom": TimeAxis(self.start_ns)})
        self.overview_labels.setMinimumHeight(44)
        self.overview_labels.setLabel("left", "Условия")
        self.overview_labels.setYRange(0, 1, padding=0)
        self.overview_labels.setMouseEnabled(x=False, y=False)
        self.overview_labels.getPlotItem().hideAxis("left")
        layout.addWidget(self.overview_labels)

        self.gyro_view = pg.ViewBox()
        self.gyro_plot = pg.PlotWidget(viewBox=self.gyro_view, axisItems={"bottom": TimeAxis(self.start_ns)})
        self.gyro_plot.setLabel("left", "|ω|", units="°/с")
        self.gyro_plot.showGrid(x=True, y=True, alpha=0.2)
        layout.addWidget(self.gyro_plot, 3)
        self.acc_plot = pg.PlotWidget(axisItems={"bottom": TimeAxis(self.start_ns)})
        self.acc_plot.setLabel("left", "Verity ACC", units="mg")
        self.acc_plot.showGrid(x=True, y=True, alpha=0.2)
        layout.addWidget(self.acc_plot, 2)
        self.labels_plot = pg.PlotWidget(axisItems={"bottom": TimeAxis(self.start_ns)})
        self.labels_plot.setLabel("left", "Условия")
        self.labels_plot.setYRange(0, 1, padding=0)
        self.labels_plot.setMouseEnabled(x=False, y=False)
        self.labels_plot.getPlotItem().hideAxis("left")
        layout.addWidget(self.labels_plot, 0.5)

        self.acc_plot.setXLink(self.gyro_plot)
        self.labels_plot.setXLink(self.gyro_plot)
        # Peak-preserving visual downsampling and clipping prevent drawing millions
        # of segments on each pan/zoom. Raw arrays remain untouched for detail.
        self.overview.plot(self.gyro_t, self.gyro_y, pen=pg.mkPen("#4775b8", width=0.7))
        # Enable clipping/downsampling after curves have been attached to their
        # PlotItem. Passing clipToView in plot() triggers a pyqtgraph
        # autoRangeEnabled/itemChange error on some Qt/PySide combinations.
        self.overview.getPlotItem().setDownsampling(auto=True, mode="peak")
        self.overview.getPlotItem().setClipToView(True)
        self.overview.addLine(y=self.threshold, pen=pg.mkPen("#c23b33", style=QtCore.Qt.PenStyle.DashLine))
        for j, name in enumerate(self.acc_names):
            self.acc_plot.plot(self.acc_t, self.acc_y[:, j], pen=pg.mkPen(pg.intColor(j, hues=3), width=0.8),
                               name=name)
        self.acc_plot.getPlotItem().setDownsampling(auto=True, mode="peak")
        self.acc_plot.getPlotItem().setClipToView(True)
        self.gyro_curve = self.gyro_plot.plot(self.gyro_t, self.gyro_y,
                                              pen=pg.mkPen("#315f9f", width=1.0))
        self.gyro_plot.getPlotItem().setDownsampling(auto=True, mode="peak")
        self.gyro_plot.getPlotItem().setClipToView(True)
        self.gyro_plot.addLine(y=self.threshold, pen=pg.mkPen("#c23b33", style=QtCore.Qt.PenStyle.DashLine))
        self.overview_labels.setXLink(self.overview)
        self.navigator = pg.LinearRegionItem(values=(0, min(600, (self.end_ns-self.start_ns)/1e9)),
                                               movable=True, brush=pg.mkBrush(40, 90, 170, 45),
                                               pen=pg.mkPen("#315f9f"))
        self.navigator.setZValue(10)
        self.overview_labels.addItem(self.navigator)
        self.navigator.sigRegionChanged.connect(self._overview_changed)
        self.gyro_plot.sigXRangeChanged.connect(self._detail_changed)

        # The entire mask is represented by ONE red/green band, not separate lanes.
        # A green segment means every checked condition is True (logical AND).
        masks_box = QtWidgets.QGroupBox("Что должно быть True, чтобы участок стал зелёным?")
        masks_layout = QtWidgets.QGridLayout(masks_box)
        # Keep the list readable for v3 (24 masks) and future CSV versions.
        columns = 4
        for index, key in enumerate(self.mask_keys):
            checkbox = QtWidgets.QCheckBox(MASK_LABELS.get(key, key))
            checkbox.setToolTip(f"CSV: {key}\nTrue = условие выполняется; выбранные условия объединяются через И (AND)")
            checkbox.setChecked(key in DEFAULT)
            checkbox.toggled.connect(self._draw_labels)
            self.checkboxes[key] = checkbox
            masks_layout.addWidget(checkbox, index // columns, index % columns)
        mask_scroller = QtWidgets.QScrollArea()
        mask_scroller.setWidgetResizable(True)
        mask_scroller.setMinimumHeight(145)
        mask_scroller.setMaximumHeight(200)
        mask_scroller.setWidget(masks_box)
        layout.addWidget(mask_scroller)

        controls = QtWidgets.QHBoxLayout()
        self.prev_btn = QtWidgets.QPushButton("← Назад")
        self.next_btn = QtWidgets.QPushButton("Вперёд →")
        self.zoom_in_btn = QtWidgets.QPushButton("Приблизить")
        self.zoom_out_btn = QtWidgets.QPushButton("Отдалить")
        self.whole_btn = QtWidgets.QPushButton("Вся ночь")
        for button in (self.prev_btn, self.next_btn, self.zoom_in_btn,
                       self.zoom_out_btn, self.whole_btn):
            controls.addWidget(button)
        layout.addLayout(controls)
        self.prev_btn.clicked.connect(lambda: self._shift(-1))
        self.next_btn.clicked.connect(lambda: self._shift(1))
        self.zoom_in_btn.clicked.connect(lambda: self._zoom(0.5))
        self.zoom_out_btn.clicked.connect(lambda: self._zoom(2.0))
        self.whole_btn.clicked.connect(self._whole_night)
        self.info = QtWidgets.QLabel()
        layout.addWidget(self.info)
        self._draw_labels()
        self._whole_night()
        self.statusBar().showMessage("Зелёный = все выбранные условия True. Красный = хотя бы одно False. ЛКМ — панорама.")

    def _whole_night(self):
        span = (self.end_ns - self.start_ns) / 1e9
        self._set_range(0, span)

    def _set_range(self, lo, hi):
        span = (self.end_ns - self.start_ns) / 1e9
        width = min(max(float(hi-lo), 2.0), span)
        lo = min(max(float(lo), 0.0), max(0.0, span-width))
        hi = lo + width
        self._syncing = True
        self.gyro_plot.setXRange(lo, hi, padding=0)
        self.navigator.setRegion((lo, hi))
        self._syncing = False

    def _overview_changed(self):
        if not self._syncing:
            lo, hi = self.navigator.getRegion()
            self._syncing = True
            self.gyro_plot.setXRange(lo, hi, padding=0)
            self._syncing = False

    def _detail_changed(self, _plot, ranges):
        if not self._syncing:
            lo, hi = ranges[0]
            self._syncing = True
            self.navigator.setRegion((lo, hi))
            self._syncing = False

    def _zoom(self, factor):
        lo, hi = self.gyro_plot.viewRange()[0]
        center = (lo+hi)/2
        width = (hi-lo)*factor
        self._set_range(center-width/2, center+width/2)

    def _shift(self, direction):
        lo, hi = self.gyro_plot.viewRange()[0]
        width = hi-lo
        self._set_range(lo+direction*width*0.8, hi+direction*width*0.8)

    def _draw_labels(self, *_):
        selected = [key for key, box in self.checkboxes.items() if box.isChecked()]
        # On an empty selection, don't implicitly paint the whole night green.
        match = np.logical_and.reduce([self.values[key] for key in selected]) if selected else np.zeros(len(self.mask_df), dtype=bool)
        for region in self._regions:
            self.labels_plot.removeItem(region)
        self._regions.clear()
        for region in self._overview_regions:
            self.overview_labels.removeItem(region)
        self._overview_regions.clear()
        for left_ns, right_ns, good in binary_runs(self.edges, match):
            x0 = (left_ns - self.start_ns) / 1e9
            x1 = (right_ns - self.start_ns) / 1e9
            color = COLORS[REST if good else MOVEMENT]
            for plot, dest in ((self.labels_plot, self._regions),
                               (self.overview_labels, self._overview_regions)):
                region = pg.LinearRegionItem(
                    values=(x0, x1), movable=False,
                    brush=pg.mkBrush(color), pen=pg.mkPen(color))
                region.setZValue(-1)
                plot.addItem(region)
                dest.append(region)
        # Measure exact durations instead of assuming every CSV row is one second.
        seconds = float(((self.edges[1:] - self.edges[:-1])[match].sum()) / 1e9)
        total = (self.end_ns - self.start_ns) / 1e9
        label = " ∧ ".join(selected) if selected else "нет выбранных условий"
        self.info.setText(f"Зелёные участки: {seconds / 3600:.2f} ч ({100 * seconds / total:.1f}% ночи). Условия: {label}")


def main():
    app = QtWidgets.QApplication(sys.argv)
    csv_path, _ = QtWidgets.QFileDialog.getOpenFileName(
        None, "Выбери *_common_mask.csv", str(ROOT / "results/marking"), "CSV (*.csv)"
    )
    if not csv_path:
        return 0
    try:
        window = LocalViewer(Path(csv_path))
    except Exception as exc:
        QtWidgets.QMessageBox.critical(None, "Не удалось открыть ночь", str(exc))
        return 1
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
