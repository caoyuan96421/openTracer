"""High-level simulation driver: stack definition, meshing, batching and PSF extraction."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field, asdict

import numpy as np
import numba

from . import engine
from .materials import MaterialLibrary
from .physics import build_tables, Tables, ELASTIC_MODELS


@dataclass
class Layer:
    material: str
    thickness: float  # nm


@dataclass
class SimParams:
    layers: list[Layer] = field(default_factory=lambda: [Layer("PMMA", 100.0), Layer("Si", 700000.0)])
    detected_layer: int = 0          # index of the resist layer whose deposition is tallied
    energy_kev: float = 50.0
    n_electrons: int = 200000
    beam_sigma_nm: float = 0.75      # gaussian injection radius (sigma)
    se_cutoff_ev: float = 300.0      # secondary electrons with W > cutoff are tracked
    e_stop_ev: float = 50.0          # electrons below this energy are absorbed locally
    elastic_model: str = "Mott (McKinley-Feshbach)"   # key of physics.ELASTIC_MODELS
    dz_nm: float = 0.0               # depth bin size; 0 = auto (min(T/10, 50 nm))
    r0_nm: float = 1.0               # first radial bin edge
    steps_per_decade: int = 50       # radial bins per decade
    r_max_nm: float = 0.0            # radial mesh extent; 0 = auto
    seed: int = 12345

    # --------------------------------------------------------------- helpers
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SimParams":
        d = dict(d)
        d["layers"] = [Layer(**l) for l in d.get("layers", [])]
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "SimParams":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def resolved_dz(self) -> float:
        if self.dz_nm > 0:
            return float(self.dz_nm)
        t = self.layers[self.detected_layer].thickness
        return float(min(t / 10.0, 50.0))

    def validate(self, lib: MaterialLibrary):
        if not self.layers:
            raise ValueError("The stack has no layers")
        for l in self.layers:
            lib.get(l.material)
            if not l.thickness > 0:
                raise ValueError(f"Layer '{l.material}' needs a positive thickness")
        if not 0 <= self.detected_layer < len(self.layers):
            raise ValueError("Detected (resist) layer index out of range")
        if not 1.0 <= self.energy_kev <= 300.0:
            raise ValueError("Beam energy must be between 1 and 300 keV")
        if self.n_electrons < 1:
            raise ValueError("Number of electrons must be positive")
        if self.elastic_model not in ELASTIC_MODELS:
            raise ValueError(f"Unknown elastic model '{self.elastic_model}'")
        if self.se_cutoff_ev <= self.e_stop_ev:
            raise ValueError("SE cutoff must be larger than the stop energy")


@dataclass
class SimResult:
    params: SimParams
    tally: np.ndarray        # (nz, nr) deposited energy in the detected layer, eV (sum over electrons)
    z_edges: np.ndarray      # (nz+1,) absolute depth from the top surface, nm
    r_edges: np.ndarray      # (nr+1,) nm ; r_edges[0] = 0
    edep: np.ndarray         # (nL,) energy deposited per layer, eV
    stats: np.ndarray        # engine stats vector
    n_done: int
    elapsed: float
    material_names: list[str] = field(default_factory=list)

    # ---------------------------------------------------------------- energies
    @property
    def e0(self) -> float:
        return self.params.energy_kev * 1e3

    def energy_summary(self) -> dict:
        tot = self.n_done * self.e0
        det = float(self.edep[self.params.detected_layer])
        return {
            "primaries": self.n_done,
            "backscattered": float(self.stats[engine.ST_BS_ENERGY]),
            "detected absorbed": det,
            "other absorbed": float(self.edep.sum() - det),
            "transmitted": float(self.stats[engine.ST_TR_ENERGY]),
            "total": tot,
            "backscatter coefficient": float(self.stats[engine.ST_BS_PRIMARY]) / max(self.n_done, 1),
            "secondaries per primary": float(self.stats[engine.ST_N_SE]) / max(self.n_done, 1),
        }

    # ------------------------------------------------------------- PSF output
    def z_centers(self) -> np.ndarray:
        return 0.5 * (self.z_edges[1:] + self.z_edges[:-1])

    def z_index(self, z_nm: float) -> int:
        iz = int(np.searchsorted(self.z_edges, z_nm, side="right") - 1)
        return int(np.clip(iz, 0, len(self.z_edges) - 2))

    def _volumes(self) -> np.ndarray:
        """(nz, nr) bin volumes in nm^3"""
        ring = np.pi * np.diff(self.r_edges ** 2)
        dz = np.diff(self.z_edges)
        return dz[:, None] * ring[None, :]

    def density(self) -> np.ndarray:
        """(nz, nr) energy density per primary electron, eV/um^3 (the LPSF unit)."""
        return self.tally / (self._volumes() * max(self.n_done, 1)) * 1e9

    def psf(self, z_nm: float | None = None, layer_average: bool = False):
        """Return (x_nm, y_eV_per_um3, z_center_nm) in LPSF convention:
        x[k] is the inner edge of radial ring k, the final point is the outer edge with y = 0."""
        if layer_average:
            e = self.tally.sum(0)
            vol = self._volumes().sum(0)
            y = e / (vol * max(self.n_done, 1)) * 1e9
            zc = 0.5 * (self.z_edges[0] + self.z_edges[-1])
        else:
            iz = self.z_index(z_nm if z_nm is not None else self.z_centers()[0])
            y = self.density()[iz]
            zc = float(self.z_centers()[iz])
        nz_idx = np.nonzero(y > 0)[0]
        last = int(nz_idx[-1]) if nz_idx.size else 0
        x = self.r_edges[: last + 2].copy()
        yy = np.zeros(last + 2)
        yy[: last + 1] = y[: last + 1]
        return x, yy, zc

    def depth_profile(self):
        """(z_centers, energy per nm depth per primary electron, eV/nm)"""
        dz = np.diff(self.z_edges)
        return self.z_centers(), self.tally.sum(1) / dz / max(self.n_done, 1)

    def save_npz(self, path: str):
        np.savez_compressed(path, params=json.dumps(self.params.to_dict()), tally=self.tally,
                            z_edges=self.z_edges, r_edges=self.r_edges, edep=self.edep,
                            stats=self.stats, n_done=self.n_done, elapsed=self.elapsed)

    @classmethod
    def load_npz(cls, path: str) -> "SimResult":
        d = np.load(path, allow_pickle=False)
        p = SimParams.from_dict(json.loads(str(d["params"])))
        return cls(p, d["tally"], d["z_edges"], d["r_edges"], d["edep"], d["stats"],
                   int(d["n_done"]), float(d["elapsed"]))


class Simulator:
    """Prepares tables for a parameter set and runs batches of electrons."""

    def __init__(self, params: SimParams, library: MaterialLibrary | None = None):
        self.lib = library or MaterialLibrary()
        params.validate(self.lib)
        self.p = params
        # unique materials -> table index
        names = []
        for l in params.layers:
            if l.material not in names:
                names.append(l.material)
        self.material_names = names
        self.materials = [self.lib.get(n) for n in names]
        self.lmat = np.array([names.index(l.material) for l in params.layers], dtype=np.int64)
        thick = np.array([l.thickness for l in params.layers], dtype=float)
        self.zb = np.concatenate([[0.0], np.cumsum(thick)])
        e0 = params.energy_kev * 1e3
        self.tables: Tables = build_tables(self.materials, params.se_cutoff_ev,
                                           e_min=min(10.0, params.e_stop_ev * 0.5),
                                           e_max=max(400e3, e0 * 1.05),
                                           elastic_model=ELASTIC_MODELS[params.elastic_model])
        # mesh
        dl = params.detected_layer
        self.dz = params.resolved_dz()
        t = thick[dl]
        self.nz = max(1, int(math.ceil(t / self.dz - 1e-9)))
        self.zt0 = self.zb[dl]
        z_edges = self.zt0 + self.dz * np.arange(self.nz + 1)
        z_edges[-1] = min(z_edges[-1], self.zb[dl + 1])   # last bin may be partial
        self.z_edges = z_edges
        if params.r_max_nm > 0:
            rmax = params.r_max_nm
        else:
            # twice the largest electron range among layers thick enough to matter
            ek = params.energy_kev
            ranges = [self.lib.get(l.material).kanaya_okayama_range_nm(ek) for l in params.layers]
            relevant = [r for r, l in zip(ranges, params.layers) if l.thickness > 0.02 * r]
            rmax = 2.0 * max(relevant or ranges)
        spd = params.steps_per_decade
        nr = 1 + int(math.ceil(spd * math.log10(max(rmax, params.r0_nm * 10) / params.r0_nm)))
        self.nr = nr
        self.r_edges = np.concatenate([[0.0], params.r0_nm * 10.0 ** (np.arange(nr) / spd)])

    # ------------------------------------------------------------------ run
    def _kernel_args(self):
        t = self.tables
        return (self.p.energy_kev * 1e3, self.p.beam_sigma_nm, self.zb, self.lmat, t.ln_e0,
                t.inv_dln, t.inv_el, t.inv_mo, t.s_res, t.el_cum, t.el_eta, t.n_el, t.el_z,
                t.elastic_model, self.p.se_cutoff_ev, self.p.e_stop_ev)

    def run(self, progress=None, should_stop=None, batch_size: int | None = None) -> SimResult:
        """Run the simulation. progress(n_done, n_total, partial_result) is called after each
        batch; should_stop() -> True aborts after the current batch (partial result returned)."""
        p = self.p
        n_total = int(p.n_electrons)
        nthreads = numba.get_num_threads()
        nch = nthreads * 4
        if batch_size is None:
            batch_size = int(min(max(nch * 50, n_total // 40), 200000))
        tally = np.zeros((self.nz, self.nr))
        edep = np.zeros(len(p.layers))
        stats = np.zeros(engine.N_STATS)
        done = 0
        t0 = time.perf_counter()
        batch = 0
        args = self._kernel_args()
        result = None
        while done < n_total:
            n = min(batch_size, n_total - done)
            counts = np.full(nch, n // nch, dtype=np.int64)
            counts[: n % nch] += 1
            seeds = (np.int64(p.seed) * 1000003 + batch * 7919 + np.arange(nch)).astype(np.int64) % (2**31 - 1)
            tl, ed, st = engine.run_parallel(counts, seeds, *args, p.detected_layer, self.nz,
                                             self.zt0, self.dz, p.r0_nm, float(p.steps_per_decade),
                                             self.nr)
            tally += tl
            edep += ed
            stats += st
            done += n
            batch += 1
            result = SimResult(p, tally, self.z_edges, self.r_edges, edep, stats, done,
                               time.perf_counter() - t0, self.material_names)
            if progress is not None:
                progress(done, n_total, result)
            if should_stop is not None and should_stop():
                break
        return result

    def trajectories(self, n: int = 50, max_points: int = 400000, seed: int | None = None) -> np.ndarray:
        args = self._kernel_args()
        return engine.run_trajectories(n, seed if seed is not None else self.p.seed, max_points, *args)


def default_threads() -> int:
    return numba.get_num_threads()


def set_threads(n: int):
    numba.set_num_threads(max(1, min(int(n), numba.config.NUMBA_NUM_THREADS)))
