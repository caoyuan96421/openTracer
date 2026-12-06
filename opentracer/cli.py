"""Command-line interface.

Examples
  python -m opentracer.cli --stack PMMA:100,Si:700000 --kv 50 -n 200000 --z 45 -o out.lpsf
  python -m opentracer.cli --from-lpsf reference.lpsf -n 200000 --compare
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from .lpsf import read_lpsf, export_result, LPSF
from .materials import MaterialLibrary
from .simulation import Layer, SimParams, Simulator, set_threads

COMPARE_RADII = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 40000]


def _value_at(x, y, r):
    """PSF value of the ring containing radius r."""
    k = int(np.searchsorted(x, r, side="right") - 1)
    if k < 0 or k >= len(y) - 1:
        return 0.0
    return float(y[k])


def _ring_avg(x, y, r1, r2):
    """Energy-weighted mean density between r1 and r2 (eV/um^3)."""
    area = np.pi * np.diff(x ** 2)
    m = (x[:-1] >= r1) & (x[1:] <= r2 * 1.0001)
    if not m.any():
        return 0.0
    return float(np.sum(y[:-1][m] * area[m]) / np.sum(area[m]))


def _fractions(x, y):
    area = np.pi * np.diff(x ** 2)
    e = y[:-1] * area
    c = np.cumsum(e) / e.sum()
    return {r: float(np.interp(r, x[1:], c)) for r in (2, 10, 100, 1000, 10000)}


def compare(ref: LPSF, x, y, summary: dict):
    print("\n=== comparison with reference")
    rn = ref.comment_value("primary") or ref.electrons
    e0 = (ref.comment_value("Injection Energy/eV") or ref.energy_kv * 1e3)
    for key in ("backscattered", "detected absorbed", "other absorbed"):
        rv = ref.comment_value(key)
        if rv is None:
            continue
        mine = summary[key] / summary["primaries"]
        theirs = rv / rn
        print(f"  {key:18s} per e-: ref {theirs:12.4g} eV  sim {mine:12.4g} eV   ratio {mine / theirs:7.3f}"
              f"   (fraction of E0: ref {theirs / e0:.4f} sim {mine / e0:.4f})")
    ri = ref.ring_integral()
    si = float(np.sum(y[:-1] * np.pi * np.diff(x ** 2)) * 1e-9)
    print(f"  slab energy per nm per e-: ref {ri:.4g}  sim {si:.4g}  ratio {si / ri:.3f}")
    fr, fs = _fractions(ref.x, ref.y), _fractions(x, y)
    print("  cumulative energy fraction within r:   " +
          "  ".join(f"r<{r}nm ref {fr[r]:.3f} sim {fs[r]:.3f}" for r in fr))
    print(f"  {'r band (nm)':>16s} {'ref':>11s} {'sim':>11s} {'sim/ref':>8s}")
    bands = [(0, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, 200), (200, 500),
             (500, 1000), (1000, 2000), (2000, 5000), (5000, 10000), (10000, 20000), (20000, 40000)]
    for r1, r2 in bands:
        a = _ring_avg(ref.x, ref.y, r1, r2)
        b = _ring_avg(x, y, r1, r2)
        if a == 0 and b == 0:
            continue
        print(f"  {r1:>7}-{r2:<8} {a:11.4g} {b:11.4g} {b / a if a else float('nan'):8.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opentracer", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stack", help="layers top to bottom, e.g. PMMA:100,Si:700000 (nm)")
    ap.add_argument("--from-lpsf", help="take stack, energy, z and electron count from an LPSF file")
    ap.add_argument("--detected", type=int, default=0, help="index of the resist (tallied) layer")
    ap.add_argument("--kv", type=float, help="beam energy in kV")
    ap.add_argument("-n", "--electrons", type=int)
    ap.add_argument("--z", type=float, help="PSF depth below the surface in nm (bin containing it)")
    ap.add_argument("--dz", type=float, default=0.0, help="depth bin size nm (0 = auto)")
    ap.add_argument("--sigma", type=float, default=0.75, help="beam gaussian radius nm")
    ap.add_argument("--se-cutoff", type=float, default=300.0)
    ap.add_argument("--e-stop", type=float, default=50.0)
    ap.add_argument("--elastic", choices=["rutherford", "mott"], default="mott")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("-o", "--out", help="output .lpsf file")
    ap.add_argument("--npz", help="also save the raw r-z tally to this .npz file")
    ap.add_argument("--compare", nargs="?", const=True, help="reference .lpsf to compare with "
                    "(defaults to --from-lpsf file)")
    a = ap.parse_args(argv)

    if a.threads:
        set_threads(a.threads)
    lib = MaterialLibrary()
    ref = None
    p = SimParams(detected_layer=a.detected, dz_nm=a.dz, beam_sigma_nm=a.sigma,
                  se_cutoff_ev=a.se_cutoff, e_stop_ev=a.e_stop, seed=a.seed,
                  elastic_model="Screened Rutherford" if a.elastic == "rutherford"
                  else "Mott (McKinley-Feshbach)")
    z = a.z
    if a.from_lpsf:
        ref = read_lpsf(a.from_lpsf)
        p.layers = [Layer(n, t) for n, t in ref.stack]
        p.energy_kev = ref.energy_kv
        p.n_electrons = ref.electrons
        dzc = ref.comment_value("MeshRZSizeZ/nm")
        if dzc and not a.dz:
            p.dz_nm = dzc
        for i, c in enumerate([c for c in ref.comments if "LayFlag" in c]):
            if c.strip().endswith("1"):
                p.detected_layer = i
        if z is None:
            z = ref.z_um * 1000.0
    if a.stack:
        p.layers = []
        for part in a.stack.split(","):
            name, t = part.split(":")
            p.layers.append(Layer(name.strip(), float(t)))
    if a.kv:
        p.energy_kev = a.kv
    if a.electrons:
        p.n_electrons = a.electrons
    if z is None:
        z = 0.5 * p.layers[p.detected_layer].thickness

    sim = Simulator(p, lib)
    print(f"stack: {', '.join(f'{l.material} {l.thickness:g} nm' for l in p.layers)}; "
          f"detected layer {p.detected_layer}; {p.energy_kev:g} kV; {p.n_electrons} electrons; "
          f"dz {sim.dz:g} nm x {sim.nz}; {sim.nr} radial bins up to {sim.r_edges[-1]:.0f} nm")
    t0 = time.perf_counter()

    def prog(done, total, res):
        el = time.perf_counter() - t0
        sys.stdout.write(f"\r  {done}/{total} electrons  {el:6.1f} s  "
                         f"({done / max(el, 1e-9):.0f} e/s)   ")
        sys.stdout.flush()

    res = sim.run(prog)
    print()
    s = res.energy_summary()
    print("energy per primary (eV): " + ", ".join(
        f"{k} {s[k] / s['primaries']:.4g}" for k in ("backscattered", "detected absorbed", "other absorbed", "transmitted")))
    bal = (s["backscattered"] + s["detected absorbed"] + s["other absorbed"] + s["transmitted"]) / s["total"]
    print(f"energy balance {bal:.6f}; backscatter coefficient {s['backscatter coefficient']:.4f}; "
          f"fast SE / primary {s['secondaries per primary']:.2f}")
    x, y, zc = res.psf(z)
    print(f"PSF at z = {zc:g} nm: {len(x)} points, r_max {x[-1]:.0f} nm")
    if a.out:
        export_result(res, a.out, z)
        print(f"wrote {a.out}")
    if a.npz:
        res.save_npz(a.npz)
    if a.compare:
        cref = ref if a.compare is True else read_lpsf(a.compare)
        if cref is None:
            ap.error("--compare needs a reference file")
        compare(cref, x, y, s)


if __name__ == "__main__":
    main()
