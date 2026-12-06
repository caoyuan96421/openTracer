# openTracer

Monte Carlo electron-scattering simulator for e-beam lithography stacks. It computes the
radial point spread function (PSF) of the deposited energy in a resist layer and exports it
as an **`.lpsf` file**, alongside a PySide6 GUI for defining stacks,
visualizing trajectories and comparing PSFs.

## Installation

**Windows, no setup:** clone or download this repository and double-click **`openTracer.bat`**.
On first start it creates a Python environment in `.venv` and installs the requirements
(Python 3.10+ must be installed); afterwards it opens the GUI.

**As a Python package** (any OS):

```
pip install git+https://github.com/caoyuan96421/openTracer.git
opentracer-gui                     # GUI
opentracer --help                  # command line
```

The physics kernels are compiled by numba on the first start (about 10–20 s) and cached
afterwards.

## GUI

* **Stack (top → bottom)** – choose a material and thickness for each layer; the last layer
  is the substrate. Mark the **Resist** layer: its deposited energy is recorded.
  *Materials…* lists the built-in materials and lets you add your own (chemical formula,
  density, optional mean excitation energy). They are saved in
  `%APPDATA%\openTracer\materials_user.json` (`~/.config/opentracer` on Linux/macOS).
* **Beam** – energy (1–300 kV), Gaussian beam radius σ, number of primary electrons.
  500 k–2 M electrons give smooth PSFs; speed is roughly 20 k–100 k electrons/s on 20 threads,
  depending on energy and stack.
* **Physics & mesh** – elastic model, SE cutoff, stop energy, depth-bin size `dz`
  (auto = min(T/10, 50 nm)), radial bins per decade (default 50).
* **Stack & trajectories** tab – simulate and draw a few hundred trajectories
  (blue: primaries, orange: secondary electrons).
* **PSF** tab – the PSF for any depth slab (or averaged over the resist), plain or r²-weighted;
  *Load reference LPSF…* overlays existing `.lpsf` files for comparison;
  **Export LPSF…** writes the displayed PSF. The suggested file name lists the substrate, the
  layers upwards, the energy and the depth, e.g. `Si_PMMA_100nm_50kV_z45nm.lpsf`.
* **File → Import stack from LPSF…** reproduces the stack/energy/mesh of an existing `.lpsf`
  and adds it as a reference curve.
* Projects (`.otproj`, JSON) store all inputs; results can be saved as `.npz` and reloaded to
  export other depths without re-running.

## Command line

```
opentracer --stack PMMA:100,Si:700000 --kv 50 -n 1000000 --z 45 -o Si_PMMA_100nm_50kV_z45nm.lpsf
opentracer --from-lpsf reference.lpsf -n 500000 --compare      # re-simulate an LPSF and compare
```

With the Windows launcher, use `openTracer.bat` with the same arguments instead of `opentracer`.
Layers are given top to bottom as `material:thickness_nm`; `--detected` selects the resist
layer (default 0, the top layer) and `--z` the depth of the exported PSF slab in nm.

## LPSF format

zlib-compressed Boost.Serialization XML, root `<LPSF_2012>`:

| element | meaning |
|---|---|
| `m_Comments` | simulation log (mesh, stack with `LayFlag` = 1 for the resist, energies) |
| `m_PSFDataOriginal` | points (`m_x`, `m_y`): `m_x` = inner radius of ring *k* in nm (0, r0, r0·10^(1/50), …); `m_y` = deposited energy density **per primary electron in eV/µm³** in that ring and depth slab; the last point is the outer edge with `m_y` = 0 |
| `m_lBeam_Energy_kV`, `m_lElectrons` | beam energy, number of primaries |
| `m_dZ_Position` | centre of the depth slab below the surface, **µm** |
| `m_Stack` | (material, thickness nm) top layer first |

Normalization: Σ m_y·π(x²ₖ₊₁−x²ₖ)·10⁻⁹ equals the energy deposited per nm of depth per
primary electron in that slab.

## Physics

Event-by-event (single-scattering) Monte Carlo in laterally infinite layers:

* **Elastic**: relativistic screened Rutherford cross section with Molière screening
  (Thomas-Fermi radius), Z(Z+1) for scattering on atomic electrons, multiplied by the
  **McKinley-Feshbach Mott/Rutherford ratio** (default model; sampled by rejection).
* **Inelastic**: energy transfers above the *SE cutoff* (default 300 eV) are explicit
  **Møller** collisions that create tracked secondary electrons; smaller losses are deposited
  continuously with the **restricted relativistic Bethe stopping power** with the
  **Joy-Luo** low-energy correction (matches NIST ESTAR collision stopping powers, e.g. water
  22.6 / 13.2 / 6.60 MeV cm²/g at 10 / 20 / 50 keV vs. 22.56 / 13.17 / 6.603).
* Electrons below the *stop energy* (default 50 eV) deposit their energy locally.
* Mean excitation energies: ICRU-37 element values, Bragg additivity for compounds unless a
  compound value is given.

## Limitations

* The McKinley-Feshbach Mott correction is accurate for light and medium elements (C, N, O,
  Si, Cr …). For heavy layers (Au, W, Pt, Ta) and electrons below a few keV the elastic
  cross sections are less accurate; select *Screened Rutherford* to compare.
* Layers are laterally infinite (no topography); charging and resist chemistry are not modelled.

## Development

```
git clone https://github.com/caoyuan96421/openTracer.git
cd openTracer
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -e .[dev]
pytest
```

| path | contents |
|---|---|
| `opentracer/materials.py` | element data, formula parser, material library |
| `opentracer/physics.py` | cross sections and stopping powers, table generation |
| `opentracer/engine.py` | numba transport kernels (parallel over electrons) |
| `opentracer/simulation.py` | parameters, meshing, batching, PSF extraction |
| `opentracer/lpsf.py` | `.lpsf` reader and writer |
| `opentracer/cli.py`, `opentracer/gui.py` | command line and PySide6 GUI |
| `tools/gui_smoketest.py` | drives the GUI end to end (offscreen) and saves screenshots |
| `tests/` | pytest suite |
