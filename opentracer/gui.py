"""PySide6 frontend for openTracer."""

from __future__ import annotations

import os
import sys
import time
import traceback

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, QObject, QThread, Signal

from . import __version__
from .lpsf import export_result, read_lpsf
from .materials import Material, MaterialLibrary
from .physics import ELASTIC_MODELS
from .simulation import Layer, SimParams, SimResult, Simulator, default_threads, set_threads

pg.setConfigOptions(antialias=True, background="w", foreground="k")

LAYER_COLORS = ["#f4c27a", "#9ecae1", "#a1d99b", "#fdae6b", "#bcbddc", "#fc9272", "#c7e9c0",
                "#dadaeb", "#fdd0a2", "#9e9ac8"]
REF_COLORS = ["#d62728", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf"]


def dspin(decimals, lo, hi, value, suffix="", tip=""):
    w = QtWidgets.QDoubleSpinBox()
    w.setDecimals(decimals)
    w.setRange(lo, hi)
    w.setValue(value)
    if suffix:
        w.setSuffix(suffix)
    if tip:
        w.setToolTip(tip)
    return w


def ispin(lo, hi, value, step=1):
    w = QtWidgets.QSpinBox()
    w.setRange(lo, hi)
    w.setValue(value)
    w.setSingleStep(step)
    return w


def default_lpsf_name(p: SimParams, zc: float) -> str:
    """Default file name: substrate first, then the layers upwards, then energy and z."""
    parts = [p.layers[-1].material]
    for l in reversed(p.layers[:-1]):
        parts.append(f"{l.material}_{l.thickness:g}nm")
    return "_".join(parts) + f"_{p.energy_kev:g}kV_z{zc:g}nm.lpsf"


# ------------------------------------------------------------------ workers
class SimWorker(QObject):
    progress = Signal(int, int, object)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, sim: Simulator):
        super().__init__()
        self.sim = sim
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            res = self.sim.run(progress=lambda d, t, r: self.progress.emit(d, t, r),
                               should_stop=lambda: self._stop)
            self.finished.emit(res)
        except Exception:
            self.failed.emit(traceback.format_exc())


class FuncWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.finished.emit(self.fn())
        except Exception:
            self.failed.emit(traceback.format_exc())


def start_in_thread(owner, worker: QObject, entry="run"):
    th = QThread(owner)
    worker.moveToThread(th)
    th.started.connect(getattr(worker, entry))
    worker.finished.connect(th.quit)
    worker.failed.connect(th.quit)
    if not hasattr(owner, "_threads"):
        owner._threads, owner._workers = [], []
    owner._threads.append(th)
    owner._workers.append(worker)

    def cleanup():
        if th in owner._threads:
            owner._threads.remove(th)
        if worker in owner._workers:
            owner._workers.remove(worker)
        th.deleteLater()

    th.finished.connect(cleanup)
    th.start()
    return th


# ---------------------------------------------------------------- materials
class MaterialEditDialog(QtWidgets.QDialog):
    def __init__(self, parent, mat: Material | None = None):
        super().__init__(parent)
        self.setWindowTitle("Material")
        f = QtWidgets.QFormLayout(self)
        self.name = QtWidgets.QLineEdit(mat.name if mat else "")
        self.formula = QtWidgets.QLineEdit(mat.formula if mat else "")
        self.formula.setPlaceholderText("e.g. C5H8O2, Si3N4, H8Si8O12")
        self.density = dspin(3, 0.001, 30.0, mat.density if mat else 1.0, " g/cm³")
        self.iexc = dspin(1, 0.0, 2000.0, mat.mean_excitation if mat else 0.0, " eV")
        self.iexc.setSpecialValueText("auto (Bragg rule)")
        self.desc = QtWidgets.QLineEdit(mat.description if mat else "")
        self.info = QtWidgets.QLabel()
        self.info.setStyleSheet("color:#555")
        f.addRow("Name", self.name)
        f.addRow("Formula", self.formula)
        f.addRow("Density", self.density)
        f.addRow("Mean excitation I", self.iexc)
        f.addRow("Description", self.desc)
        f.addRow(self.info)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        for w in (self.formula, self.density, self.iexc):
            (w.textChanged if isinstance(w, QtWidgets.QLineEdit) else w.valueChanged).connect(self._update)
        self._update()

    def material(self) -> Material:
        return Material(self.name.text().strip(), self.formula.text().strip(), self.density.value(),
                        self.iexc.value(), self.desc.text().strip())

    def _update(self):
        try:
            m = self.material()
            self.info.setText(f"M = {m.molar_mass():.2f} g/mol, n_e = {m.electron_density():.1f} /nm³, "
                              f"I = {m.mean_excitation_energy():.1f} eV, "
                              f"K-O range @50 kV = {m.kanaya_okayama_range_nm(50) / 1000:.1f} µm")
        except Exception as exc:
            self.info.setText(f"<span style='color:#c00'>{exc}</span>")

    def _accept(self):
        try:
            m = self.material()
            if not m.name:
                raise ValueError("Enter a name")
            m.composition()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Material", str(exc))
            return
        self.accept()


class MaterialsDialog(QtWidgets.QDialog):
    def __init__(self, parent, lib: MaterialLibrary):
        super().__init__(parent)
        self.lib = lib
        self.setWindowTitle("Materials")
        self.resize(820, 520)
        v = QtWidgets.QVBoxLayout(self)
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Name", "Formula", "Density (g/cm³)", "I (eV)",
                                              "Type", "Description"])
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.doubleClicked.connect(self._edit)
        v.addWidget(self.table)
        h = QtWidgets.QHBoxLayout()
        for text, fn in (("Add…", self._add), ("Copy as new…", self._copy), ("Edit…", self._edit),
                         ("Delete", self._delete)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            h.addWidget(b)
        h.addStretch()
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.accept)
        h.addWidget(close)
        v.addLayout(h)
        v.addWidget(QtWidgets.QLabel(f"Custom materials are saved to {lib.path}"))
        self._fill()

    def _fill(self):
        mats = list(self.lib.materials.values())
        self.table.setRowCount(len(mats))
        for r, m in enumerate(mats):
            vals = [m.name, m.formula, f"{m.density:g}",
                    f"{m.mean_excitation_energy():.1f}" + ("" if m.mean_excitation else " (Bragg)"),
                    "built-in" if m.builtin else "custom", m.description]
            for c, t in enumerate(vals):
                self.table.setItem(r, c, QtWidgets.QTableWidgetItem(t))
        self.table.resizeColumnsToContents()

    def _selected(self) -> Material | None:
        r = self.table.currentRow()
        if r < 0:
            return None
        return self.lib.get(self.table.item(r, 0).text())

    def _store(self, m: Material, old: str | None = None):
        try:
            if old and old != m.name and old in self.lib.materials:
                self.lib.remove(old)
            self.lib.add(m)
            self.lib.save_user()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Material", str(exc))
        self._fill()

    def _add(self):
        d = MaterialEditDialog(self)
        if d.exec():
            self._store(d.material())

    def _copy(self):
        m = self._selected()
        if not m:
            return
        d = MaterialEditDialog(self, Material(m.name + "_custom", m.formula, m.density,
                                              m.mean_excitation, m.description))
        if d.exec():
            self._store(d.material())

    def _edit(self):
        m = self._selected()
        if not m:
            return
        if m.builtin:
            QtWidgets.QMessageBox.information(self, "Material", "Built-in materials cannot be changed; "
                                              "use 'Copy as new…' to make an editable copy.")
            return
        d = MaterialEditDialog(self, m)
        if d.exec():
            self._store(d.material(), old=m.name)

    def _delete(self):
        m = self._selected()
        if not m:
            return
        if m.builtin:
            QtWidgets.QMessageBox.information(self, "Material", "Built-in materials cannot be deleted.")
            return
        self.lib.remove(m.name)
        self.lib.save_user()
        self._fill()


# -------------------------------------------------------------- stack editor
class StackEditor(QtWidgets.QGroupBox):
    changed = Signal()

    def __init__(self, lib: MaterialLibrary):
        super().__init__("Stack (top → bottom)")
        self.lib = lib
        v = QtWidgets.QVBoxLayout(self)
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Material", "Thickness (nm)", "Resist"])
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        hh.setSectionResizeMode(1, QtWidgets.QHeaderView.Fixed)
        hh.setSectionResizeMode(2, QtWidgets.QHeaderView.Fixed)
        self.table.setColumnWidth(1, 120)
        self.table.setColumnWidth(2, 56)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setMinimumHeight(170)
        v.addWidget(self.table)
        self.group = QtWidgets.QButtonGroup(self)
        self.group.setExclusive(True)
        h = QtWidgets.QHBoxLayout()
        for text, tip, fn in (("+", "Add a layer above the selected one", self.add_layer),
                              ("−", "Remove the selected layer", self.remove_layer),
                              ("▲", "Move up", lambda: self.move(-1)),
                              ("▼", "Move down", lambda: self.move(1))):
            b = QtWidgets.QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            h.addWidget(b)
        h.addStretch()
        self.mat_btn = QtWidgets.QPushButton("Materials…")
        h.addWidget(self.mat_btn)
        v.addLayout(h)
        note = QtWidgets.QLabel("The last layer is the substrate. The resist layer is where the "
                                "deposited energy (PSF) is recorded.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#555")
        v.addWidget(note)

    # ---- rows
    def _make_row(self, r: int, layer: Layer, resist: bool):
        self.table.insertRow(r)
        cb = QtWidgets.QComboBox()
        cb.addItems(self.lib.names())
        if layer.material not in self.lib.materials:
            cb.addItem(layer.material)
        cb.setCurrentText(layer.material)
        cb.currentTextChanged.connect(self.changed)
        sp = dspin(1, 0.1, 1e7, layer.thickness)
        sp.setKeyboardTracking(False)
        sp.valueChanged.connect(self.changed)
        rb = QtWidgets.QRadioButton()
        rb.toggled.connect(lambda on: on and self.changed.emit())
        w = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout(w)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setAlignment(Qt.AlignCenter)
        hl.addWidget(rb)
        self.group.addButton(rb)
        self.table.setCellWidget(r, 0, cb)
        self.table.setCellWidget(r, 1, sp)
        self.table.setCellWidget(r, 2, w)
        rb.setChecked(resist)

    def _radio(self, r) -> QtWidgets.QRadioButton:
        return self.table.cellWidget(r, 2).findChild(QtWidgets.QRadioButton)

    def set_layers(self, layers: list[Layer], resist: int):
        self.table.blockSignals(True)
        for r in range(self.table.rowCount()):
            self.group.removeButton(self._radio(r))
        self.table.setRowCount(0)
        for i, l in enumerate(layers):
            self._make_row(i, l, i == resist)
        self.table.blockSignals(False)
        self.changed.emit()

    def layers(self) -> tuple[list[Layer], int]:
        out, resist = [], 0
        for r in range(self.table.rowCount()):
            out.append(Layer(self.table.cellWidget(r, 0).currentText(), self.table.cellWidget(r, 1).value()))
            if self._radio(r).isChecked():
                resist = r
        return out, resist

    def add_layer(self):
        layers, resist = self.layers()
        r = max(self.table.currentRow(), 0)
        layers.insert(r, Layer("SiO2", 100.0))
        self.set_layers(layers, resist + 1 if resist >= r and len(layers) > 1 else resist)
        self.table.selectRow(r)

    def remove_layer(self):
        layers, resist = self.layers()
        r = self.table.currentRow()
        if r < 0 or len(layers) <= 1:
            return
        layers.pop(r)
        if resist == r:
            resist = 0
        elif resist > r:
            resist -= 1
        self.set_layers(layers, resist)

    def move(self, d):
        layers, resist = self.layers()
        r = self.table.currentRow()
        t = r + d
        if r < 0 or not 0 <= t < len(layers):
            return
        layers[r], layers[t] = layers[t], layers[r]
        resist = t if resist == r else (r if resist == t else resist)
        self.set_layers(layers, resist)
        self.table.selectRow(t)

    def refresh_materials(self):
        layers, resist = self.layers()
        self.set_layers(layers, resist)


# ------------------------------------------------------------------- tabs
class TrajectoryTab(QtWidgets.QWidget):
    request = Signal(int)

    def __init__(self):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(QtWidgets.QLabel("Primary electrons:"))
        self.n = ispin(1, 5000, 100)
        h.addWidget(self.n)
        self.btn = QtWidgets.QPushButton("Simulate trajectories")
        self.btn.clicked.connect(lambda: self.request.emit(self.n.value()))
        h.addWidget(self.btn)
        self.show_se = QtWidgets.QCheckBox("Show secondaries")
        self.show_se.setChecked(True)
        self.show_se.toggled.connect(self._redraw)
        h.addWidget(self.show_se)
        self.zoom_btn = QtWidgets.QPushButton("Zoom to resist")
        self.zoom_btn.clicked.connect(self.zoom_resist)
        h.addWidget(self.zoom_btn)
        fit = QtWidgets.QPushButton("Fit all")
        fit.clicked.connect(lambda: self.plot.autoRange())
        h.addWidget(fit)
        h.addStretch()
        v.addLayout(h)
        self.plot = pg.PlotWidget()
        self.plot.invertY(True)
        self.plot.setLabel("bottom", "x (nm)")
        self.plot.setLabel("left", "depth z (nm)")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.plot.setAspectLocked(True)
        self.plot.addLegend(offset=(-10, 10))
        v.addWidget(self.plot)
        self.info = QtWidgets.QLabel("Blue: primary electrons, orange: secondary electrons "
                                     "(projection on the x-z plane).")
        v.addWidget(self.info)
        self.layer_items = []
        self.traj = None
        self.zb = np.array([0.0, 1.0])
        self.names = []
        self.resist = 0
        self.plot.sigRangeChanged.connect(lambda *a: self._position_labels())
        self.plot.setRange(xRange=(-150, 150), yRange=(-20, 250))
        self.prim_item = self.plot.plot([], [], pen=pg.mkPen("#1f4e9c", width=1), name="primary")
        self.se_item = self.plot.plot([], [], pen=pg.mkPen("#ff7f0e", width=1), name="secondary")

    def set_stack(self, layers: list[Layer], resist: int):
        for it in self.layer_items:
            self.plot.removeItem(it)
        self.layer_items = []
        zb = np.concatenate([[0.0], np.cumsum([l.thickness for l in layers])])
        self.zb, self.names, self.resist = zb, [l.material for l in layers], resist
        W = 1e7
        for i, l in enumerate(layers):
            col = QtGui.QColor(LAYER_COLORS[i % len(LAYER_COLORS)])
            col.setAlpha(110 if i != resist else 170)
            rect = QtWidgets.QGraphicsRectItem(-W, zb[i], 2 * W, zb[i + 1] - zb[i])
            rect.setBrush(QtGui.QBrush(col))
            rect.setPen(QtGui.QPen(Qt.NoPen))
            rect.setZValue(-10)
            self.plot.addItem(rect, ignoreBounds=True)
            self.layer_items.append(rect)
            line = pg.InfiniteLine(pos=zb[i + 1], angle=0, pen=pg.mkPen("#666", width=0.5))
            self.plot.addItem(line, ignoreBounds=True)
            self.layer_items.append(line)
            txt = pg.TextItem(f"{l.material}" + (" (resist)" if i == resist else ""), color="#333",
                              anchor=(0, 0))
            txt.setPos(0, zb[i])
            txt.setZValue(-5)
            self.plot.addItem(txt, ignoreBounds=True)
            self.layer_items.append(txt)
        self._position_labels()

    def _position_labels(self):
        (x0, _), _ = self.plot.viewRange()
        for it in self.layer_items:
            if isinstance(it, pg.TextItem):
                it.setPos(x0, it.pos().y())

    def set_trajectories(self, traj: np.ndarray):
        self.traj = traj
        self._redraw()
        self.plot.autoRange()
        self._position_labels()

    def _redraw(self):
        if self.traj is None or len(self.traj) == 0:
            self.prim_item.setData([], [])
            self.se_item.setData([], [])
            return
        t = self.traj
        eid = t[:, 0]
        connect = np.ones(len(t), dtype=bool)
        connect[:-1] = eid[1:] == eid[:-1]
        connect[-1] = False
        for kind, item in ((0, self.prim_item), (1, self.se_item)):
            m = t[:, 1] == kind
            if kind == 1 and not self.show_se.isChecked():
                m[:] = False
            idx = np.nonzero(m)[0]
            if idx.size == 0:
                item.setData([], [])
                continue
            c = connect[idx].copy()
            c[:-1] &= idx[1:] == idx[:-1] + 1
            item.setData(t[idx, 2], t[idx, 4], connect=c)
        nprim = len(np.unique(eid[t[:, 1] == 0]))
        self.info.setText(f"{nprim} primaries, {len(np.unique(eid)) - nprim} secondaries, "
                          f"{len(t)} points. Blue: primary, orange: secondary electrons "
                          "(x-z projection).")

    def zoom_resist(self):
        z0, z1 = self.zb[self.resist], self.zb[self.resist + 1]
        h = (z1 - z0) * 1.6
        self.plot.setRange(xRange=(-h, h), yRange=(z0 - 0.1 * h, z1 + 0.2 * h))
        self._position_labels()


class PsfTab(QtWidgets.QWidget):
    export_requested = Signal()

    def __init__(self):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(QtWidgets.QLabel("Depth z:"))
        self.zcombo = QtWidgets.QComboBox()
        self.zcombo.setMinimumWidth(240)
        self.zcombo.currentIndexChanged.connect(self.redraw)
        h.addWidget(self.zcombo)
        self.avg = QtWidgets.QCheckBox("Average over resist")
        self.avg.toggled.connect(self.redraw)
        h.addWidget(self.avg)
        self.weight = QtWidgets.QComboBox()
        self.weight.addItems(["PSF (eV/µm³)", "r²·PSF (energy per log r)"])
        self.weight.currentIndexChanged.connect(self.redraw)
        h.addWidget(self.weight)
        h.addStretch()
        self.ref_btn = QtWidgets.QPushButton("Load reference LPSF…")
        h.addWidget(self.ref_btn)
        self.clear_btn = QtWidgets.QPushButton("Clear references")
        h.addWidget(self.clear_btn)
        self.export_btn = QtWidgets.QPushButton("Export LPSF…")
        self.export_btn.setStyleSheet("font-weight:bold")
        self.export_btn.clicked.connect(self.export_requested)
        self.export_btn.setEnabled(False)
        h.addWidget(self.export_btn)
        v.addLayout(h)
        self.plot = pg.PlotWidget()
        self.plot.setLogMode(x=True, y=True)
        self.plot.setLabel("bottom", "radius r (nm)")
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.legend = self.plot.addLegend(offset=(-10, 10))
        v.addWidget(self.plot)
        self.info = QtWidgets.QLabel("Run a simulation to see the point spread function.")
        self.info.setWordWrap(True)
        v.addWidget(self.info)
        self.result: SimResult | None = None
        self.refs: list[tuple[str, object]] = []
        self.ref_btn.clicked.connect(self.load_reference)
        self.clear_btn.clicked.connect(self.clear_refs)

    def set_result(self, res: SimResult | None, keep_z=True):
        self.result = res
        old = self.zcombo.currentIndex()
        self.zcombo.blockSignals(True)
        self.zcombo.clear()
        if res is not None:
            for i, zc in enumerate(res.z_centers()):
                self.zcombo.addItem(f"z = {zc:g} nm   [{res.z_edges[i]:g} – {res.z_edges[i + 1]:g} nm]", zc)
            if keep_z and 0 <= old < self.zcombo.count():
                self.zcombo.setCurrentIndex(old)
            else:
                self.zcombo.setCurrentIndex(self.zcombo.count() // 2)
        self.zcombo.blockSignals(False)
        self.export_btn.setEnabled(res is not None and res.n_done > 0)
        self.redraw()

    def selected_z(self) -> float | None:
        return self.zcombo.currentData()

    def _curve(self, x, y):
        xm = 0.5 * (x[:-1] + x[1:])
        yy = y[:-1]
        m = yy > 0
        xm, yy = xm[m], yy[m]
        if self.weight.currentIndex() == 1:
            yy = yy * xm ** 2
        return xm, yy

    def redraw(self):
        self.plot.clear()
        self.legend.clear()
        self.plot.setLabel("left", "PSF (eV/µm³ per electron)" if self.weight.currentIndex() == 0
                           else "r²·PSF (eV nm²/µm³ per electron)")
        if self.result is not None and self.result.n_done > 0:
            res = self.result
            x, y, zc = res.psf(self.selected_z(), self.avg.isChecked())
            xm, yy = self._curve(x, y)
            self.plot.plot(xm, yy, pen=pg.mkPen("#1f4e9c", width=2),
                           name=f"openTracer z={zc:g} nm" + (" (layer avg.)" if self.avg.isChecked() else ""))
            slab = float(np.sum(y[:-1] * np.pi * np.diff(x ** 2)) * 1e-9)
            s = res.energy_summary()
            n = max(res.n_done, 1)
            self.info.setText(
                f"{res.n_done:,} electrons • z = {zc:g} nm • {len(x)} points up to r = {x[-1] / 1000:.1f} µm • "
                f"energy in slab {slab:.4g} eV/nm per electron • backscattered energy "
                f"{s['backscattered'] / n / res.e0:.4f} E0 • backscatter coefficient {s['backscatter coefficient']:.3f}")
        for i, (name, ref) in enumerate(self.refs):
            xm, yy = self._curve(ref.x, ref.y)
            self.plot.plot(xm, yy, pen=pg.mkPen(REF_COLORS[i % len(REF_COLORS)], width=1.5,
                                                 style=Qt.DashLine),
                           name=f"{name} (z={ref.z_um * 1000:g} nm)")

    def load_reference(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Load reference LPSF", "",
                                                          "LPSF files (*.lpsf);;All files (*)")
        for p in paths:
            try:
                self.refs.append((os.path.basename(p), read_lpsf(p)))
            except Exception as exc:
                QtWidgets.QMessageBox.warning(self, "LPSF", f"Cannot read {p}:\n{exc}")
        self.redraw()

    def clear_refs(self):
        self.refs = []
        self.redraw()


class DepthTab(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "depth z (nm)")
        self.plot.setLabel("left", "deposited energy (eV per nm depth per electron)")
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        v.addWidget(self.plot)
        v.addWidget(QtWidgets.QLabel("Energy deposited in the resist layer per depth bin, summed over all radii."))

    def set_result(self, res: SimResult | None):
        self.plot.clear()
        if res is None or res.n_done == 0:
            return
        zc, e = res.depth_profile()
        self.plot.plot(res.z_edges, e, stepMode="center", fillLevel=0,
                       brush=pg.mkBrush(31, 78, 156, 80), pen=pg.mkPen("#1f4e9c", width=2))


# -------------------------------------------------------------- main window
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"openTracer {__version__} — electron scattering & point spread functions")
        self.resize(1450, 900)
        self.lib = MaterialLibrary()
        self.result: SimResult | None = None
        self.worker: SimWorker | None = None
        self.project_path: str | None = None
        self._last_draw = 0.0
        self._t_start = 0.0

        # ---- left panel
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        self.stack = StackEditor(self.lib)
        self.stack.mat_btn.clicked.connect(self.edit_materials)
        lv.addWidget(self.stack)

        beam = QtWidgets.QGroupBox("Beam")
        bf = QtWidgets.QFormLayout(beam)
        self.kv = dspin(1, 1.0, 300.0, 50.0, " kV")
        self.sigma = dspin(2, 0.0, 1000.0, 0.75, " nm")
        self.sigma.setToolTip("Gaussian injection radius (standard deviation of the beam spot)")
        self.nel = ispin(100, 2_000_000_000, 500_000, 100_000)
        self.nel.setGroupSeparatorShown(True)
        bf.addRow("Energy", self.kv)
        bf.addRow("Beam radius σ", self.sigma)
        bf.addRow("Primary electrons", self.nel)
        lv.addWidget(beam)

        phys = QtWidgets.QGroupBox("Physics && mesh")
        pf = QtWidgets.QFormLayout(phys)
        self.elastic = QtWidgets.QComboBox()
        self.elastic.addItems(list(ELASTIC_MODELS))
        self.elastic.setCurrentText(SimParams().elastic_model)
        self.elastic.setToolTip("Mott (McKinley-Feshbach) is the recommended default.")
        self.se_cut = dspin(0, 20.0, 20000.0, 300.0, " eV")
        self.se_cut.setToolTip("Secondary electrons created with more than this energy are tracked;\n"
                               "smaller energy losses are deposited continuously along the track.")
        self.e_stop = dspin(0, 10.0, 5000.0, 50.0, " eV")
        self.e_stop.setToolTip("Electrons slower than this are absorbed where they are.")
        self.dz = dspin(1, 0.0, 10000.0, 0.0, " nm")
        self.dz.setSpecialValueText("auto (min(T/10, 50 nm))")
        self.dz.setToolTip("Thickness of the depth slabs in the resist; the PSF is exported for one slab.")
        self.spd = ispin(5, 200, 50)
        self.spd.setToolTip("Radial bins per decade (50 is the usual LPSF mesh)")
        self.seed = ispin(0, 2_000_000_000, 12345)
        self.threads = ispin(1, default_threads(), default_threads())
        pf.addRow("Elastic model", self.elastic)
        pf.addRow("SE cutoff", self.se_cut)
        pf.addRow("Stop energy", self.e_stop)
        pf.addRow("Depth bin dz", self.dz)
        pf.addRow("Radial points/decade", self.spd)
        pf.addRow("Random seed", self.seed)
        pf.addRow("CPU threads", self.threads)
        lv.addWidget(phys)

        run = QtWidgets.QGroupBox("Simulation")
        rv = QtWidgets.QVBoxLayout(run)
        h = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("▶  Run simulation")
        self.run_btn.setStyleSheet("font-weight:bold; padding:6px")
        self.run_btn.clicked.connect(self.run_simulation)
        self.stop_btn = QtWidgets.QPushButton("■  Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_simulation)
        h.addWidget(self.run_btn)
        h.addWidget(self.stop_btn)
        rv.addLayout(h)
        self.progress = QtWidgets.QProgressBar()
        rv.addWidget(self.progress)
        self.status = QtWidgets.QLabel("")
        self.status.setWordWrap(True)
        rv.addWidget(self.status)
        lv.addWidget(run)
        lv.addStretch()

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(440)

        # ---- right tabs
        self.tabs = QtWidgets.QTabWidget()
        self.traj_tab = TrajectoryTab()
        self.traj_tab.request.connect(self.run_trajectories)
        self.psf_tab = PsfTab()
        self.psf_tab.export_requested.connect(self.export_lpsf)
        self.depth_tab = DepthTab()
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.tabs.addTab(self.traj_tab, "Stack && trajectories")
        self.tabs.addTab(self.psf_tab, "PSF")
        self.tabs.addTab(self.depth_tab, "Depth profile")
        self.tabs.addTab(self.log, "Log")

        split = QtWidgets.QSplitter()
        split.addWidget(scroll)
        split.addWidget(self.tabs)
        split.setStretchFactor(1, 1)
        split.setSizes([460, 990])
        self.setCentralWidget(split)

        self._make_menu()
        self.stack.changed.connect(self._stack_changed)
        self.stack.set_layers([Layer("PMMA", 100.0), Layer("Si", 700000.0)], 0)
        self.statusBar().showMessage("Ready")
        self._warmup()

    # ------------------------------------------------------------- menus
    def _make_menu(self):
        mb = self.menuBar()
        fm = mb.addMenu("&File")
        for text, sc, fn in (("&New project", "Ctrl+N", self.new_project),
                             ("&Open project…", "Ctrl+O", self.open_project),
                             ("&Save project", "Ctrl+S", self.save_project),
                             ("Save project &as…", "Ctrl+Shift+S", lambda: self.save_project(True)),
                             (None, None, None),
                             ("Import stack from LPSF…", None, self.import_from_lpsf),
                             ("&Export LPSF…", "Ctrl+E", self.export_lpsf),
                             ("Save simulation results…", None, self.save_results),
                             ("Load simulation results…", None, self.load_results),
                             (None, None, None),
                             ("E&xit", "Ctrl+Q", self.close)):
            if text is None:
                fm.addSeparator()
                continue
            a = fm.addAction(text)
            if sc:
                a.setShortcut(sc)
            a.triggered.connect(fn)
        tm = mb.addMenu("&Tools")
        tm.addAction("&Materials…").triggered.connect(self.edit_materials)
        hm = mb.addMenu("&Help")
        hm.addAction("&About").triggered.connect(self.about)

    # ------------------------------------------------------------ params
    def params(self) -> SimParams:
        layers, resist = self.stack.layers()
        return SimParams(layers=layers, detected_layer=resist, energy_kev=self.kv.value(),
                         n_electrons=self.nel.value(), beam_sigma_nm=self.sigma.value(),
                         se_cutoff_ev=self.se_cut.value(), e_stop_ev=self.e_stop.value(),
                         elastic_model=self.elastic.currentText(), dz_nm=self.dz.value(),
                         steps_per_decade=self.spd.value(), seed=self.seed.value())

    def set_params(self, p: SimParams):
        self.stack.set_layers(p.layers, p.detected_layer)
        self.kv.setValue(p.energy_kev)
        self.nel.setValue(int(p.n_electrons))
        self.sigma.setValue(p.beam_sigma_nm)
        self.se_cut.setValue(p.se_cutoff_ev)
        self.e_stop.setValue(p.e_stop_ev)
        self.elastic.setCurrentText(p.elastic_model)
        self.dz.setValue(p.dz_nm)
        self.spd.setValue(p.steps_per_decade)
        self.seed.setValue(p.seed)

    def _stack_changed(self):
        layers, resist = self.stack.layers()
        self.traj_tab.set_stack(layers, resist)

    def _make_sim(self) -> Simulator | None:
        p = self.params()
        try:
            set_threads(self.threads.value())
            return Simulator(p, self.lib)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid input", str(exc))
            return None

    def _busy(self, busy: bool):
        self.run_btn.setEnabled(not busy)
        self.traj_tab.btn.setEnabled(not busy)
        self.stop_btn.setEnabled(busy and self.worker is not None)

    # -------------------------------------------------------------- warmup
    def _warmup(self):
        self._busy(True)
        self.status.setText("Compiling physics kernels (slow only on first start)…")

        def job():
            s = Simulator(SimParams(n_electrons=64, energy_kev=5.0), self.lib)
            s.run()
            s.trajectories(1)
            return True

        w = FuncWorker(job)
        w.finished.connect(lambda _: (self._busy(False), self.status.setText("Ready.")))
        w.failed.connect(lambda tb: (self._busy(False), self._error(tb)))
        start_in_thread(self, w)

    # ------------------------------------------------------- trajectories
    def run_trajectories(self, n: int):
        sim = self._make_sim()
        if sim is None:
            return
        self._busy(True)
        self.status.setText(f"Simulating {n} trajectories…")
        self.tabs.setCurrentWidget(self.traj_tab)
        w = FuncWorker(lambda: sim.trajectories(n, seed=int(time.time()) % 100000))
        w.finished.connect(self._traj_done)
        w.failed.connect(lambda tb: (self._busy(False), self._error(tb)))
        start_in_thread(self, w)

    def _traj_done(self, traj):
        self._busy(False)
        self.status.setText("Trajectories done.")
        self.traj_tab.set_trajectories(traj)

    # ---------------------------------------------------------- simulation
    def run_simulation(self):
        sim = self._make_sim()
        if sim is None:
            return
        p = sim.p
        self.progress.setValue(0)
        self.worker = SimWorker(sim)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self._busy(True)
        self._t_start = time.perf_counter()
        self._last_draw = 0.0
        self.tabs.setCurrentWidget(self.psf_tab)
        self.result = None
        self._log(f"--- run {time.strftime('%Y-%m-%d %H:%M:%S')}: "
                  + ", ".join(f"{l.material} {l.thickness:g} nm" for l in p.layers)
                  + f"; resist = layer {p.detected_layer + 1}; {p.energy_kev:g} kV; {p.n_electrons:,} e-; "
                    f"{p.elastic_model}; SE cutoff {p.se_cutoff_ev:g} eV; stop {p.e_stop_ev:g} eV; "
                    f"dz {sim.dz:g} nm x {sim.nz}; {sim.nr} radial bins to {sim.r_edges[-1] / 1000:.1f} µm")
        self.status.setText("Running…")
        start_in_thread(self, self.worker)

    def stop_simulation(self):
        if self.worker:
            self.worker.stop()
            self.status.setText("Stopping after the current batch…")

    def _on_progress(self, done, total, res):
        self.progress.setValue(int(100 * done / total))
        el = time.perf_counter() - self._t_start
        rate = done / max(el, 1e-9)
        self.status.setText(f"{done:,} / {total:,} electrons • {el:.0f} s elapsed • "
                            f"{rate:,.0f} e⁻/s • ~{(total - done) / max(rate, 1e-9):.0f} s left")
        if time.perf_counter() - self._last_draw > 1.0:
            self._last_draw = time.perf_counter()
            self._show_result(res)

    def _on_finished(self, res: SimResult):
        self.worker = None
        self._busy(False)
        self._show_result(res)
        el = time.perf_counter() - self._t_start
        if res is not None:
            s = res.energy_summary()
            n = max(res.n_done, 1)
            self.status.setText(f"Done: {res.n_done:,} electrons in {el:.1f} s.")
            self._log("  energy per primary (eV): " + ", ".join(
                f"{k} {s[k] / n:.5g}" for k in ("backscattered", "detected absorbed",
                                                 "other absorbed", "transmitted")))
            self._log(f"  backscattered energy fraction {s['backscattered'] / n / res.e0:.4f}, "
                      f"backscatter coefficient {s['backscatter coefficient']:.4f}, "
                      f"tracked secondaries per primary {s['secondaries per primary']:.1f}, "
                      f"time {el:.1f} s")

    def _on_failed(self, tb):
        self.worker = None
        self._busy(False)
        self._error(tb)

    def _show_result(self, res: SimResult):
        first = self.result is None
        self.result = res
        self.psf_tab.set_result(res, keep_z=not first)
        self.depth_tab.set_result(res)

    # -------------------------------------------------------------- export
    def export_lpsf(self):
        res = self.result
        if res is None or res.n_done == 0:
            QtWidgets.QMessageBox.information(self, "Export", "Run a simulation first.")
            return
        avg = self.psf_tab.avg.isChecked()
        z = self.psf_tab.selected_z()
        _, _, zc = res.psf(z, avg)
        start = os.path.join(os.path.dirname(self.project_path) if self.project_path else
                             os.path.expanduser("~"), default_lpsf_name(res.params, zc))
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export LPSF", start, "LPSF files (*.lpsf)")
        if not path:
            return
        if not path.lower().endswith(".lpsf"):
            path += ".lpsf"
        try:
            zc, npts = export_result(res, path, z, avg)
        except Exception:
            self._error(traceback.format_exc())
            return
        self._log(f"  exported {path} (z = {zc:g} nm, {npts} points)")
        self.statusBar().showMessage(f"Exported {path}", 8000)

    # ------------------------------------------------------------- project
    def new_project(self):
        self.project_path = None
        self.set_params(SimParams())
        self.result = None
        self.psf_tab.set_result(None)
        self.depth_tab.set_result(None)

    def open_project(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open project", "",
                                                        "openTracer project (*.otproj);;All files (*)")
        if not path:
            return
        try:
            self.set_params(SimParams.load(path))
            self.project_path = path
            self.statusBar().showMessage(f"Opened {path}", 5000)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Open project", str(exc))

    def save_project(self, save_as=False):
        path = self.project_path
        if save_as or not path:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save project", path or "",
                                                            "openTracer project (*.otproj)")
            if not path:
                return
            if not path.lower().endswith(".otproj"):
                path += ".otproj"
        self.params().save(path)
        self.project_path = path
        self.statusBar().showMessage(f"Saved {path}", 5000)

    def import_from_lpsf(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import stack from LPSF", "",
                                                        "LPSF files (*.lpsf)")
        if not path:
            return
        try:
            ref = read_lpsf(path)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "LPSF", str(exc))
            return
        missing = [n for n, _ in ref.stack if n not in self.lib.materials]
        flags = [c for c in ref.comments if "LayFlag" in c]
        resist = next((i for i, c in enumerate(flags) if c.strip().endswith("1")), 0)
        p = self.params()
        p.layers = [Layer(n, t) for n, t in ref.stack]
        p.detected_layer = resist
        p.energy_kev = ref.energy_kv
        dz = ref.comment_value("MeshRZSizeZ/nm")
        if dz:
            p.dz_nm = dz
        self.set_params(p)
        self.psf_tab.refs.append((os.path.basename(path), ref))
        self.psf_tab.redraw()
        msg = f"Imported stack from {os.path.basename(path)} and added it as a PSF reference."
        if missing:
            msg += f"\nUnknown materials (define them in Tools → Materials): {', '.join(missing)}"
        QtWidgets.QMessageBox.information(self, "Import", msg)

    def save_results(self):
        if self.result is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save results", "", "openTracer results (*.npz)")
        if path:
            self.result.save_npz(path)

    def load_results(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load results", "", "openTracer results (*.npz)")
        if not path:
            return
        try:
            res = SimResult.load_npz(path)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Load results", str(exc))
            return
        self.set_params(res.params)
        self.result = None
        self._show_result(res)
        self.tabs.setCurrentWidget(self.psf_tab)

    # ------------------------------------------------------------------ misc
    def edit_materials(self):
        MaterialsDialog(self, self.lib).exec()
        self.stack.refresh_materials()

    def about(self):
        QtWidgets.QMessageBox.about(
            self, "About openTracer",
            f"<b>openTracer {__version__}</b><br>Monte Carlo electron scattering in multilayer stacks, "
            "exporting point spread functions as .lpsf files.<br><br>"
            "Physics: single-scattering Monte Carlo; screened Rutherford elastic scattering with "
            "Molière screening and McKinley-Feshbach Mott correction; Møller fast secondaries; "
            "restricted relativistic Bethe stopping power with Joy-Luo low-energy correction.")

    def _log(self, text):
        self.log.appendPlainText(text)

    def _error(self, tb):
        self._log(tb)
        self.status.setText("Error — see the Log tab.")
        QtWidgets.QMessageBox.critical(self, "Error", tb.strip().splitlines()[-1])

    def closeEvent(self, ev):
        if self.worker:
            self.worker.stop()
        for th in getattr(self, "_threads", []):
            try:
                if th.isRunning():
                    th.quit()
                    th.wait(30000)
            except RuntimeError:
                pass
        super().closeEvent(ev)


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("openTracer")
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
