"""Reader / writer for .lpsf point spread function files.

An .lpsf file is a zlib-compressed Boost.Serialization XML archive with root
element <LPSF_2012>:

  m_Comments        list of strings (human readable simulation log)
  m_PSFDataOriginal list of (m_x, m_y): m_x = inner radius of ring k in nm,
                    m_y = deposited energy density per primary electron in eV/um^3;
                    the final point is the outer edge of the last ring with y = 0
  m_bGaussFitted    0
  m_lBeam_Energy_kV beam energy (integer kV)
  m_dZ_Position     depth of the PSF slab centre below the surface, um
  m_lElectrons      number of primary electrons
  m_sSimulator      simulator name and version
  m_Stack           list of (material name, thickness nm), top layer first
"""

from __future__ import annotations

import datetime as _dt
import re
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass, field
from xml.sax.saxutils import escape

import numpy as np


@dataclass
class LPSF:
    x: np.ndarray
    y: np.ndarray
    energy_kv: float
    z_um: float
    electrons: int
    simulator: str
    stack: list[tuple[str, float]]
    comments: list[str] = field(default_factory=list)
    gauss_fitted: bool = False

    # values parsed from the comment block, when present
    def comment_value(self, key: str) -> float | None:
        for c in self.comments:
            m = re.search(re.escape(key) + r"\s*:?\s*([-+\d.eE]+)", c)
            if m:
                try:
                    return float(m.group(1))
                except ValueError:
                    pass
        return None

    def ring_integral(self) -> float:
        """Energy per primary per nm of depth (eV/nm) = sum y * ring area (um^3 -> nm^3)."""
        area = np.pi * np.diff(self.x ** 2)
        return float(np.sum(self.y[:-1] * area) * 1e-9)


def read_lpsf(path: str) -> LPSF:
    raw = open(path, "rb").read()
    try:
        data = zlib.decompress(raw)
    except zlib.error:
        data = raw   # tolerate uncompressed XML
    root = ET.fromstring(data)
    node = root.find("LPSF_2012")
    if node is None:
        node = root[0]
    comments = [(i.text or "") for i in node.find("m_Comments").findall("item")]
    pts = node.find("m_PSFDataOriginal").findall("item")
    x = np.array([float(p.find("m_x").text) for p in pts])
    y = np.array([float(p.find("m_y").text) for p in pts])

    def get(tag, conv, default):
        e = node.find(tag)
        return conv(e.text) if e is not None and e.text is not None else default

    stack = []
    st = node.find("m_Stack")
    if st is not None:
        for it in st.findall("item"):
            stack.append((it.find("first").text or "", float(it.find("second").text)))
    return LPSF(x, y, get("m_lBeam_Energy_kV", float, 0.0), get("m_dZ_Position", float, 0.0),
                get("m_lElectrons", lambda s: int(float(s)), 0), get("m_sSimulator", str, ""),
                stack, comments, bool(get("m_bGaussFitted", lambda s: int(float(s)), 0)))


def _f(v: float) -> str:
    return f"{v:.17e}"


def build_comments(stack, detected_layer, energy_ev, beam_sigma, se_cutoff, simulator,
                   electrons, energies: dict, nr, nz, r0, spd, dz) -> list[str]:
    now = _dt.datetime.now()
    c = [f"## PSF ARCHIVED on {now.strftime('%Y-%b-%d %H:%M:%S')}",
         f"none   {simulator.split()[0]} electron simulation (internal)",
         "#   Data Management  -------------------------------------------",
         "",
         "    RadialMode:                                      exponential",
         f"    MeshRZNumberR:   {nr}",
         f"    MeshRZNumberZ:   {nz}",
         f"    AllocSizeRZ:     {nr * nz}",
         f"    MeshRZR0/nm:     {r0:g}",
         f"    MeshRZSpD:       {spd:g}",
         f"    MeshRZSizeZ/nm:  {dz:g}",
         "",
         "#   Material Stack  --------------------------------------------",
         "",
         "    StackDescriptor:                                    internal",
         f"    NumberOfLayers:  {len(stack)}",
         ""]
    for i, (name, t) in enumerate(stack):
        c += [f"    MaterialDescriptor: {name}",
              f"    Thickness/nm:       {t:g}",
              f"    LayFlag:            {1 if i == detected_layer else 0}",
              ""]
    c[-1] = "#"
    c += ["#   Simulation Parameters  -------------------------------------",
          "",
          f"    Injection Energy/eV:          {energy_ev:g}",
          f"    Gaussian Injection Radius/nm: {beam_sigma:g}",
          f"    SE Cutoff Energy/eV:          {se_cutoff:g}",
          f"    {simulator.split()[0]} Version:{simulator.split()[-1]:>40}",
          "#",
          "#   Simulation Status & Statistics  ----------------------------",
          "",
          "    Traced Electrons",
          f"      - primary:  {electrons}",
          "    Energy Distribution",
          f"      - backscattered:       {energies.get('backscattered', 0):g}",
          f"      - detected absorbed:   {energies.get('detected absorbed', 0):g}",
          f"      - other absorbed:      {energies.get('other absorbed', 0):g}",
          f"      - transmitted:         {energies.get('transmitted', 0):g}",
          "",
          "#   Data Section  ----------------------------------------------"]
    return c


def write_lpsf(path: str, x, y, energy_kv: float, z_um: float, electrons: int,
               simulator: str, stack: list[tuple[str, float]], comments: list[str],
               compress: bool = True):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    L = ['<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>',
         "<!DOCTYPE boost_serialization>",
         '<boost_serialization signature="serialization::archive" version="17">',
         '<LPSF_2012 class_id="0" tracking_level="0" version="1">',
         '\t<m_Comments class_id="1" tracking_level="0" version="0">',
         f"\t\t<count>{len(comments)}</count>",
         "\t\t<item_version>0</item_version>"]
    L += [f"\t\t<item>{escape(c)}</item>" for c in comments]
    L += ["\t</m_Comments>",
          '\t<m_PSFDataOriginal class_id="2" tracking_level="0" version="0">',
          f"\t\t<count>{len(x)}</count>",
          "\t\t<item_version>0</item_version>"]
    for k, (xi, yi) in enumerate(zip(x, y)):
        L.append('\t\t<item class_id="3" tracking_level="0" version="0">' if k == 0 else "\t\t<item>")
        L.append(f"\t\t\t<m_x>{_f(xi)}</m_x>")
        L.append(f"\t\t\t<m_y>{_f(yi)}</m_y>")
        L.append("\t\t</item>")
    L += ["\t</m_PSFDataOriginal>",
          "\t<m_bGaussFitted>0</m_bGaussFitted>",
          f"\t<m_lBeam_Energy_kV>{int(round(energy_kv))}</m_lBeam_Energy_kV>",
          f"\t<m_dZ_Position>{_f(z_um)}</m_dZ_Position>",
          f"\t<m_lElectrons>{int(electrons)}</m_lElectrons>",
          f"\t<m_sSimulator>{escape(simulator)}</m_sSimulator>",
          '\t<m_Stack class_id="4" tracking_level="0" version="0">',
          f"\t\t<count>{len(stack)}</count>",
          "\t\t<item_version>0</item_version>"]
    for k, (name, t) in enumerate(stack):
        L.append('\t\t<item class_id="5" tracking_level="0" version="0">' if k == 0 else "\t\t<item>")
        L.append(f"\t\t\t<first>{escape(name)}</first>")
        L.append(f"\t\t\t<second>{t:g}</second>")
        L.append("\t\t</item>")
    L += ["\t</m_Stack>", "</LPSF_2012>", "</boost_serialization>", ""]
    data = "\n".join(L).encode("utf-8")
    with open(path, "wb") as f:
        f.write(zlib.compress(data, 9) if compress else data)


def export_result(result, path: str, z_nm: float | None = None, layer_average: bool = False,
                  simulator: str | None = None) -> tuple[float, int]:
    """Write the PSF of a SimResult at depth z_nm (absolute, from the surface).
    Returns (z_center_nm, number of points)."""
    from . import __version__
    p = result.params
    simulator = simulator or f"openTracer {__version__}"
    x, y, zc = result.psf(z_nm, layer_average)
    stack = [(l.material, l.thickness) for l in p.layers]
    nz = len(result.z_edges) - 1
    comments = build_comments(stack, p.detected_layer, p.energy_kev * 1e3, p.beam_sigma_nm,
                              p.se_cutoff_ev, simulator, result.n_done, result.energy_summary(),
                              len(x), nz, p.r0_nm, p.steps_per_decade,
                              float(np.diff(result.z_edges)[0]))
    write_lpsf(path, x, y, p.energy_kev, zc / 1000.0, result.n_done, simulator, stack, comments)
    return zc, len(x)
