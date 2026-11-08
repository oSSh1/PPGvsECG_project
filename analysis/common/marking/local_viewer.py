"""Fast local GUI for reviewing and editing two-class night intervals.

Run from the project root with:
    uv run --with pyqtgraph --with pyside6 python -m analysis.common.marking.local_viewer

The CSV is selected in a file dialog. Signals are loaded from the project's
recording store using the night name in that CSV. Edits are saved beside the
input as ``*_manual.csv``; the original is never overwritten.
"""

from __future__ import annotations

import sys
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
        "python -m analysis.common.marking.local_viewer"
    ) from exc


LOCAL_TZ = ZoneInfo("Europe/Moscow")
REST = "спокойствие"
MOVEMENT = "движение"
COLORS = {REST: "#79b77b", MOVEMENT: "#e66a5e"}
REQUIRED = {"night", "start_ns", "end_ns", "label"}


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


def _refresh(intervals: pd.DataFrame) -> pd.DataFrame:
    intervals = intervals.sort_values("start_ns").reset_index(drop=True).copy()
    intervals["start_local"] = pd.to_datetime(intervals["start_ns"], unit="ns", utc=True).dt.tz_convert(LOCAL_TZ).astype(str)
    intervals["end_local"] = pd.to_datetime(intervals["end_ns"], unit="ns", utc=True).dt.tz_convert(LOCAL_TZ).astype(str)
    intervals["duration_s"] = (intervals["end_ns"] - intervals["start_ns"]) / 1e9
    return intervals


def _validate(intervals: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED - set(intervals.columns)
    if missing:
        raise ValueError(f"В CSV нет колонок: {', '.join(sorted(missing))}")
    if intervals.empty:
        raise ValueError("В CSV нет интервалов.")
    intervals = intervals.copy()
    intervals["start_ns"] = intervals["start_ns"].astype("int64")
    intervals["end_ns"] = intervals["end_ns"].astype("int64")
    intervals = intervals.sort_values("start_ns").reset_index(drop=True)
    if not set(intervals["label"]).issubset(COLORS):
        raise ValueError(f"Метки должны быть только: {REST}, {MOVEMENT}.")
    if (intervals["end_ns"] <= intervals["start_ns"]).any():
        raise ValueError("Найдены интервалы нулевой или отрицательной длины.")
    if len(intervals) > 1 and not np.array_equal(intervals.end_ns.to_numpy()[:-1], intervals.start_ns.to_numpy()[1:]):
        raise ValueError("Интервалы содержат разрывы/перекрытия. Сначала проверь исходный CSV.")
    return _refresh(intervals)


def _relabel(df: pd.DataFrame, start_ns: int, end_ns: int, label: str) -> pd.DataFrame:
    lo, hi = sorted((int(start_ns), int(end_ns)))
    if hi - lo < 250_000_000:
        raise ValueError("Выдели мышью участок длиннее 0,25 секунды.")
    lo = max(lo, int(df.start_ns.iloc[0]))
    hi = min(hi, int(df.end_ns.iloc[-1]))
    if hi <= lo:
        raise ValueError("Выделение находится вне размеченного окна.")
    pieces = []
    for row in df.to_dict("records"):
        a, b = int(row["start_ns"]), int(row["end_ns"])
        if b <= lo or a >= hi:
            pieces.append([a, b, row["label"]])
        else:
            if a < lo:
                pieces.append([a, lo, row["label"]])
            pieces.append([max(a, lo), min(b, hi), label])
            if b > hi:
                pieces.append([hi, b, row["label"]])
    merged = []
    for a, b, lab in pieces:
        if merged and merged[-1][2] == lab and merged[-1][1] == a:
            merged[-1][1] = b
        else:
            merged.append([a, b, lab])
    result = pd.DataFrame({"night": df.night.iloc[0], "start_ns": [x[0] for x in merged],
                           "end_ns": [x[1] for x in merged], "label": [x[2] for x in merged]})
    return _refresh(result)


class LocalViewer(QtWidgets.QMainWindow):
    def __init__(self, csv_path: Path):
        super().__init__()
        self.csv_path = csv_path
        self.output_path = csv_path.with_name(f"{csv_path.stem}_manual.csv")
        self.intervals = _validate(pd.read_csv(csv_path))
        self.night = str(self.intervals.night.iloc[0])
        self.start_ns = int(self.intervals.start_ns.iloc[0])
        self.end_ns = int(self.intervals.end_ns.iloc[-1])
        self.dirty = False
        self.selected = None
        self._syncing = False
        self._regions = []
        self._overview_regions = []
        self._undo = []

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

        self.setWindowTitle(f"Разметка ночи — {self.night}")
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
        self.overview_labels.setLabel("left", "Метки")
        self.overview_labels.setYRange(0, 1, padding=0)
        self.overview_labels.setMouseEnabled(x=False, y=False)
        self.overview_labels.getPlotItem().hideAxis("left")
        layout.addWidget(self.overview_labels)

        self.gyro_view = SelectViewBox()
        self.gyro_plot = pg.PlotWidget(viewBox=self.gyro_view, axisItems={"bottom": TimeAxis(self.start_ns)})
        self.gyro_plot.setLabel("left", "|ω|", units="°/с")
        self.gyro_plot.showGrid(x=True, y=True, alpha=0.2)
        layout.addWidget(self.gyro_plot, 3)
        self.acc_plot = pg.PlotWidget(axisItems={"bottom": TimeAxis(self.start_ns)})
        self.acc_plot.setLabel("left", "Verity ACC", units="mg")
        self.acc_plot.showGrid(x=True, y=True, alpha=0.2)
        layout.addWidget(self.acc_plot, 2)
        self.labels_plot = pg.PlotWidget(axisItems={"bottom": TimeAxis(self.start_ns)})
        self.labels_plot.setLabel("left", "Метка")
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
        self.selection_region = pg.LinearRegionItem(values=(0, min(1, (self.end_ns-self.start_ns)/1e9)),
                                                      movable=False, brush=pg.mkBrush(255, 193, 7, 65),
                                                      pen=pg.mkPen("#d5a000"))
        self.selection_region.setZValue(20)
        self.gyro_plot.addItem(self.selection_region)
        self.selection_region.hide()
        self.gyro_view.rangeSelected.connect(self._select)

        self.overview_labels.setXLink(self.overview)
        self.navigator = pg.LinearRegionItem(values=(0, min(600, (self.end_ns-self.start_ns)/1e9)),
                                               movable=True, brush=pg.mkBrush(40, 90, 170, 45),
                                               pen=pg.mkPen("#315f9f"))
        self.navigator.setZValue(10)
        self.overview_labels.addItem(self.navigator)
        self.navigator.sigRegionChanged.connect(self._overview_changed)
        self.gyro_plot.sigXRangeChanged.connect(self._detail_changed)

        controls = QtWidgets.QHBoxLayout()
        self.prev_btn = QtWidgets.QPushButton("← Назад")
        self.next_btn = QtWidgets.QPushButton("Вперёд →")
        self.zoom_in_btn = QtWidgets.QPushButton("Приблизить")
        self.zoom_out_btn = QtWidgets.QPushButton("Отдалить")
        self.whole_btn = QtWidgets.QPushButton("Вся ночь")
        self.undo_btn = QtWidgets.QPushButton("Отменить")
        self.rest_btn = QtWidgets.QPushButton(REST)
        self.move_btn = QtWidgets.QPushButton(MOVEMENT)
        self.save_btn = QtWidgets.QPushButton("Сохранить CSV")
        for button in (self.prev_btn, self.next_btn, self.zoom_in_btn, self.zoom_out_btn,
                       self.whole_btn, self.undo_btn, self.rest_btn, self.move_btn, self.save_btn):
            controls.addWidget(button)
        layout.addLayout(controls)
        self.prev_btn.clicked.connect(lambda: self._shift(-1))
        self.next_btn.clicked.connect(lambda: self._shift(1))
        self.zoom_in_btn.clicked.connect(lambda: self._zoom(0.5))
        self.zoom_out_btn.clicked.connect(lambda: self._zoom(2.0))
        self.whole_btn.clicked.connect(self._whole_night)
        self.undo_btn.clicked.connect(self._undo_last)
        self.rest_btn.clicked.connect(lambda: self._apply(REST))
        self.move_btn.clicked.connect(lambda: self._apply(MOVEMENT))
        self.save_btn.clicked.connect(self._save)
        self._draw_labels()
        self._whole_night()
        self.statusBar().showMessage("ЛКМ по графику и протяни — выделить; ПКМ — панорама; колесо — масштаб.")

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

    def _select(self, x0, x1):
        lo, hi = sorted((x0, x1))
        span = (self.end_ns - self.start_ns) / 1e9
        lo, hi = max(0.0, lo), min(span, hi)
        if hi <= lo:
            return
        self.selected = (int(self.start_ns + lo*1e9), int(self.start_ns + hi*1e9))
        self.selection_region.setRegion((lo, hi))
        self.selection_region.show()
        fmt = "%H:%M:%S"
        t0 = datetime.fromtimestamp(self.selected[0]/1e9, timezone.utc).astimezone(LOCAL_TZ).strftime(fmt)
        t1 = datetime.fromtimestamp(self.selected[1]/1e9, timezone.utc).astimezone(LOCAL_TZ).strftime(fmt)
        self.statusBar().showMessage(f"Выделено {t0} — {t1}. Нажми метку для переклассификации.")

    def _zoom(self, factor):
        lo, hi = self.gyro_plot.viewRange()[0]
        center = (lo+hi)/2
        width = (hi-lo)*factor
        self._set_range(center-width/2, center+width/2)

    def _shift(self, direction):
        lo, hi = self.gyro_plot.viewRange()[0]
        width = hi-lo
        self._set_range(lo+direction*width*0.8, hi+direction*width*0.8)

    def _draw_labels(self):
        for region in self._regions:
            self.labels_plot.removeItem(region)
        self._regions.clear()
        for region in self._overview_regions:
            self.overview_labels.removeItem(region)
        self._overview_regions.clear()
        for row in self.intervals.itertuples():
            x0 = (int(row.start_ns)-self.start_ns)/1e9
            x1 = (int(row.end_ns)-self.start_ns)/1e9
            region = pg.LinearRegionItem(values=(x0,x1), movable=False,
                brush=pg.mkBrush(COLORS[row.label]), pen=pg.mkPen(COLORS[row.label]))
            self.labels_plot.addItem(region)
            self._regions.append(region)
            overview_region = pg.LinearRegionItem(values=(x0,x1), movable=False,
                brush=pg.mkBrush(COLORS[row.label]), pen=pg.mkPen(COLORS[row.label]))
            self.overview_labels.addItem(overview_region)
            self._overview_regions.append(overview_region)

    def _apply(self, label):
        if self.selected is None:
            self.statusBar().showMessage("Сначала выдели участок на графике гироскопа.")
            return
        try:
            self._undo.append(self.intervals.copy())
            self.intervals = _relabel(self.intervals, *self.selected, label)
        except ValueError as exc:
            self.statusBar().showMessage(str(exc))
            return
        self.dirty = True
        self._draw_labels()
        self.statusBar().showMessage(f"Переклассифицировано как «{label}». Нажми «Сохранить CSV».")

    def _undo_last(self):
        if not self._undo:
            self.statusBar().showMessage("Нет изменений для отмены.")
            return
        self.intervals = self._undo.pop()
        self.dirty = True
        self._draw_labels()
        self.statusBar().showMessage("Последнее изменение отменено. Сохрани CSV, чтобы записать результат.")

    def _save(self):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.intervals.to_csv(self.output_path, index=False, encoding="utf-8")
        self.dirty = False
        self.statusBar().showMessage(f"Сохранено: {self.output_path}")

    def closeEvent(self, event):
        if self.dirty:
            answer = QtWidgets.QMessageBox.question(self, "Несохранённые изменения",
                "Сохранить ручную разметку перед закрытием?",
                QtWidgets.QMessageBox.StandardButton.Save | QtWidgets.QMessageBox.StandardButton.Discard |
                QtWidgets.QMessageBox.StandardButton.Cancel)
            if answer == QtWidgets.QMessageBox.StandardButton.Cancel:
                event.ignore()
                return
            if answer == QtWidgets.QMessageBox.StandardButton.Save:
                self._save()
        event.accept()


def main():
    app = QtWidgets.QApplication(sys.argv)
    csv_path, _ = QtWidgets.QFileDialog.getOpenFileName(
        None, "Выбери CSV с интервалами разметки", str(ROOT / "results/marking"), "CSV (*.csv)"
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
