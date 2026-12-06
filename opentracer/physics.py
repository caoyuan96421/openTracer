"""Cross-section and stopping-power tables used by the Monte Carlo engine.

Physics model (hybrid single-scattering Monte Carlo):

* Elastic scattering: relativistic screened Rutherford cross section with the
  Moliere screening parameter
      eta = 1/4 (hbar / (p a_TF))^2 (1.13 + 3.76 (alpha Z / beta)^2),
  a_TF = 0.88534 a0 Z^(-1/3).  Z(Z+1) accounts for scattering on atomic electrons.
* Inelastic scattering:
  - catastrophic collisions with energy transfer W > W_c (the "SE cutoff"):
    relativistic Moller cross section; the knocked-on electron is tracked;
  - soft collisions (W < W_c): continuous slowing down with the restricted
    stopping power  S_res = S_Bethe - S_Moller(W > W_c).
    S_Bethe is the relativistic (Rohrlich-Carlson) Bethe formula with the
    Joy-Luo low-energy modification I -> I / (1 + k I / E).

All lengths in nm, energies in eV.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .materials import Material, ELEMENTS

MC2 = 510998.95            # electron rest energy, eV
R_E = 2.8179403262e-6      # classical electron radius, nm
HBARC = 197.3269804        # eV nm
E2 = 1.43996448            # e^2 / (4 pi eps0), eV nm
A0 = 0.0529177210903       # Bohr radius, nm
ALPHA = 1.0 / 137.035999
JOY_LUO_K = 0.85

ELASTIC_ZZ1 = True         # use Z(Z+1) instead of Z^2

# Elastic models
ELASTIC_RUTHERFORD = 0     # screened Rutherford (Moliere screening)
ELASTIC_MOTT_MF = 1        # screened Rutherford x McKinley-Feshbach Mott/Rutherford ratio
ELASTIC_MODELS = {"Screened Rutherford": ELASTIC_RUTHERFORD,
                  "Mott (McKinley-Feshbach)": ELASTIC_MOTT_MF}


def kinematics(E):
    E = np.asarray(E, dtype=float)
    tau = E / MC2
    beta2 = tau * (tau + 2.0) / (tau + 1.0) ** 2
    pc = np.sqrt(E * (E + 2.0 * MC2))
    pv = pc * pc / (E + MC2)
    return tau, beta2, pc, pv


SCREENING_MOLIERE = "moliere"     # 1.13 + 3.76 (alpha Z / beta)^2
SCREENING_EMPIRICAL = "empirical" # 0.78, the relativistic form of Joy's alpha = 3.4e-3 Z^0.67 / E[keV]
SCREENING = SCREENING_MOLIERE


def elastic_element(Z: int, E, screening: str | None = None):
    """Screened Rutherford total cross section (nm^2) and screening parameter eta."""
    tau, beta2, pc, pv = kinematics(E)
    a_tf = 0.88534 * A0 * Z ** (-1.0 / 3.0)
    if (screening or SCREENING) == SCREENING_MOLIERE:
        c = 1.13 + 3.76 * (ALPHA * Z) ** 2 / beta2
    else:
        c = 0.78
    eta = 0.25 * (HBARC / (pc * a_tf)) ** 2 * c
    zz = Z * (Z + 1.0) if ELASTIC_ZZ1 else float(Z * Z)
    sigma = np.pi * zz * E2 ** 2 / (pv ** 2 * eta * (1.0 + eta))
    return sigma, eta


def mf_ratio(Z: int, beta2, s):
    """McKinley-Feshbach Mott/Rutherford ratio at s = sin(theta/2)."""
    beta = np.sqrt(beta2)
    return 1.0 - beta2 * s * s + np.pi * ALPHA * Z * beta * s * (1.0 - s)


def mf_mean_ratio(Z: int, E, eta, n_q: int = 4000):
    """Mean McKinley-Feshbach ratio over the screened-Rutherford angular distribution
    (= sigma_Mott / sigma_SR)."""
    _, beta2, _, _ = kinematics(E)
    R = (np.arange(n_q) + 0.5) / n_q                     # equal-probability quadrature
    eta = np.asarray(eta)[:, None]
    u = eta * R[None, :] / (1.0 + eta - R[None, :])      # u = sin^2(theta/2)
    return mf_ratio(Z, np.asarray(beta2)[:, None], np.sqrt(u)).mean(axis=1)


def moller(E, Wc, ne):
    """Inverse MFP (1/nm) for Moller collisions with W>Wc and the stopping power (eV/nm)
    carried by them, for electron density ne (1/nm^3)."""
    E = np.asarray(E, dtype=float)
    tau, beta2, _, _ = kinematics(E)
    inv = np.zeros_like(E)
    sm = np.zeros_like(E)
    ok = E > 2.0 * Wc
    if np.any(ok):
        e = E[ok]
        t = tau[ok]
        b2 = beta2[ok]
        ec = Wc / e
        c2 = (t / (t + 1.0)) ** 2
        d = (2.0 * t + 1.0) / (t + 1.0) ** 2
        K = 2.0 * np.pi * R_E ** 2 * MC2 / (b2 * e)      # nm^2 (per unit epsilon)
        sig = K * (1.0 / ec - 1.0 / (1.0 - ec) + c2 * (0.5 - ec)
                   - d * np.log((1.0 - ec) / ec))
        mom1 = (np.log(1.0 / (2.0 * ec))
                + (2.0 + np.log(0.5)) - (1.0 / (1.0 - ec) + np.log(1.0 - ec))
                + c2 * (0.125 - 0.5 * ec ** 2)
                - d * np.log(2.0 * (1.0 - ec)))
        inv[ok] = ne * sig
        sm[ok] = ne * K * e * mom1
    return inv, sm


def bethe_stopping(E, ne, I):
    """Relativistic Bethe collision stopping power with Joy-Luo modification (eV/nm)."""
    tau, beta2, _, _ = kinematics(E)
    I_eff = I / (1.0 + JOY_LUO_K * I / np.asarray(E, dtype=float))
    F = 1.0 - beta2 + (tau ** 2 / 8.0 - (2.0 * tau + 1.0) * np.log(2.0)) / (tau + 1.0) ** 2
    L = np.log(tau ** 2 * (tau + 2.0) / (2.0 * (I_eff / MC2) ** 2)) + F
    return 2.0 * np.pi * R_E ** 2 * MC2 * ne / beta2 * np.maximum(L, 1e-3)


@dataclass
class Tables:
    """Flattened tables for all materials of a stack (numba-friendly)."""
    ln_e0: float
    inv_dln: float
    energies: np.ndarray       # (NE,)
    inv_el: np.ndarray         # (nmat, NE)  elastic inverse MFP, 1/nm
    inv_mo: np.ndarray         # (nmat, NE)  Moller inverse MFP, 1/nm
    s_res: np.ndarray          # (nmat, NE)  restricted stopping power, eV/nm
    s_tot: np.ndarray          # (nmat, NE)  unrestricted stopping power, eV/nm
    el_cum: np.ndarray         # (nmat, maxel, NE)  cumulative element selection prob.
    el_eta: np.ndarray         # (nmat, maxel, NE)  screening parameter
    n_el: np.ndarray           # (nmat,)
    el_z: np.ndarray           # (nmat, maxel) atomic numbers
    elastic_model: int


def build_tables(materials: list[Material], Wc: float, e_min: float = 10.0,
                 e_max: float = 400e3, n_e: int = 2000,
                 elastic_model: int = ELASTIC_MOTT_MF) -> Tables:
    energies = np.exp(np.linspace(np.log(e_min), np.log(e_max), n_e))
    nmat = len(materials)
    maxel = max(len(m.composition()) for m in materials)
    inv_el = np.zeros((nmat, n_e))
    inv_mo = np.zeros((nmat, n_e))
    s_res = np.zeros((nmat, n_e))
    s_tot = np.zeros((nmat, n_e))
    el_cum = np.ones((nmat, maxel, n_e))
    el_eta = np.zeros((nmat, maxel, n_e))
    n_el = np.zeros(nmat, dtype=np.int64)
    el_z = np.ones((nmat, maxel))
    for im, m in enumerate(materials):
        dens = m.atom_densities()
        n_el[im] = len(dens)
        mu = np.zeros((len(dens), n_e))
        for j, (Z, n) in enumerate(dens):
            sig, eta = elastic_element(Z, energies)
            if elastic_model == ELASTIC_MOTT_MF:
                sig = sig * mf_mean_ratio(Z, energies, eta)
            mu[j] = n * sig
            el_eta[im, j] = eta
            el_z[im, j] = Z
        inv_el[im] = mu.sum(0)
        el_cum[im, :len(dens)] = np.cumsum(mu, 0) / inv_el[im]
        el_cum[im, len(dens) - 1] = 1.0
        ne = m.electron_density()
        inv, sm = moller(energies, Wc, ne)
        st = bethe_stopping(energies, ne, m.mean_excitation_energy())
        inv_mo[im] = inv
        s_tot[im] = st
        s_res[im] = np.maximum(st - sm, 0.05 * st)
    return Tables(np.log(e_min), (n_e - 1) / (np.log(e_max) - np.log(e_min)), energies,
                  inv_el, inv_mo, s_res, s_tot, el_cum, el_eta, n_el, el_z, int(elastic_model))


def csda_range(material: Material, E0: float) -> float:
    """CSDA range (nm) from the unrestricted stopping power."""
    E = np.exp(np.linspace(np.log(50.0), np.log(E0), 2000))
    S = bethe_stopping(E, material.electron_density(), material.mean_excitation_energy())
    return float(np.trapezoid(1.0 / S, E))
