"""Drive the GUI programmatically: warm-up, stack edit, trajectories, simulation, export.

usage: python tools/gui_smoketest.py <output folder> [--show]
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if "--show" not in sys.argv:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore, QtWidgets  # noqa: E402

from opentracer.gui import MainWindow  # noqa: E402
from opentracer.lpsf import read_lpsf  # noqa: E402
from opentracer.simulation import Layer  # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
app = QtWidgets.QApplication(sys.argv)
w = MainWindow()
w.resize(1500, 900)
w.show()


def wait_until(cond, timeout=300.0):
    t = QtCore.QElapsedTimer()
    t.start()
    while not cond():
        app.processEvents(QtCore.QEventLoop.AllEvents, 50)
        if t.elapsed() > timeout * 1000:
            raise TimeoutError("timed out")


def snap(name):
    app.processEvents()
    w.grab().save(os.path.join(out, name))


wait_until(lambda: w.run_btn.isEnabled())
print("warm-up done:", w.status.text())

# stack: PMMA 300 / Cr 80 / SiO2 substrate at 125 kV
w.stack.set_layers([Layer("PMMA", 300), Layer("Cr", 80), Layer("SiO2", 700000)], 0)
w.kv.setValue(125)
w.nel.setValue(200000)
w.dz.setValue(30)

w.run_trajectories(60)
wait_until(lambda: w.run_btn.isEnabled())
print("trajectories:", w.traj_tab.info.text())
snap("1_trajectories.png")
w.traj_tab.zoom_resist()
snap("2_trajectories_zoom.png")

w.run_simulation()
wait_until(lambda: w.run_btn.isEnabled())
print("simulation:", w.status.text())
print("log:\n" + w.log.toPlainText())

idx = next(i for i in range(w.psf_tab.zcombo.count()) if abs(w.psf_tab.zcombo.itemData(i) - 135) < 1e-6)
w.psf_tab.zcombo.setCurrentIndex(idx)
w.psf_tab.redraw()
snap("3_psf.png")
w.psf_tab.weight.setCurrentIndex(1)
snap("4_psf_r2.png")
w.psf_tab.weight.setCurrentIndex(0)
w.tabs.setCurrentWidget(w.depth_tab)
snap("5_depth.png")

# export without the file dialog
from opentracer.lpsf import export_result  # noqa: E402
from opentracer.gui import default_lpsf_name  # noqa: E402

name = default_lpsf_name(w.result.params, 135)
path = os.path.join(out, name)
zc, n = export_result(w.result, path, 135)
back = read_lpsf(path)
print(f"exported {name}: z={zc} nm, {n} points; read back: E={back.energy_kv} kV, z={back.z_um} um, "
      f"N={back.electrons}, stack={back.stack}, slab integral {back.ring_integral():.4f} eV/nm")
w.close()
