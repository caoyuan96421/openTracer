"""Numba-compiled electron transport kernels.

Geometry: laterally infinite layers stacked along +z (z = 0 is the top surface,
z grows into the sample).  The beam enters at z = 0 travelling along +z.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

MC2 = 510998.95
ALPHA = 1.0 / 137.035999
STACK_SIZE = 512

# indices into the stats vector
ST_BS_ENERGY = 0      # energy carried out through the top surface
ST_BS_COUNT = 1       # electrons leaving through the top surface (all generations)
ST_BS_PRIMARY = 2     # primaries leaving through the top surface
ST_TR_ENERGY = 3      # energy leaving through the bottom of the stack
ST_N_SE = 4           # fast secondaries generated
ST_STEPS = 5          # transport steps
ST_LOST = 6           # energy of secondaries dropped because the stack was full
N_STATS = 8


@njit(cache=True, fastmath=True, inline="always")
def _lookup(tab, m, li):
    n = tab.shape[1]
    if li <= 0.0:
        return tab[m, 0]
    i = int(li)
    if i >= n - 1:
        return tab[m, n - 1]
    f = li - i
    return tab[m, i] * (1.0 - f) + tab[m, i + 1] * f


@njit(cache=True, fastmath=True, inline="always")
def _lookup3(tab, m, j, li):
    n = tab.shape[2]
    if li <= 0.0:
        return tab[m, j, 0]
    i = int(li)
    if i >= n - 1:
        return tab[m, j, n - 1]
    f = li - i
    return tab[m, j, i] * (1.0 - f) + tab[m, j, i + 1] * f


@njit(cache=True, fastmath=True)
def _rotate(u, v, w, cost, phi):
    sint = math.sqrt(max(0.0, 1.0 - cost * cost))
    cp = math.cos(phi)
    sp = math.sin(phi)
    if abs(w) > 0.99999:
        un = sint * cp
        vn = sint * sp
        wn = cost if w > 0 else -cost
    else:
        tmp = math.sqrt(1.0 - w * w)
        un = u * cost + sint * (u * w * cp - v * sp) / tmp
        vn = v * cost + sint * (v * w * cp + u * sp) / tmp
        wn = w * cost - sint * cp * tmp
    nrm = 1.0 / math.sqrt(un * un + vn * vn + wn * wn)
    return un * nrm, vn * nrm, wn * nrm


@njit(cache=True, fastmath=True, inline="always")
def _rbin(r, r0, spd):
    if r < r0:
        return 0
    return 1 + int(spd * math.log10(r / r0))


@njit(cache=True, fastmath=True)
def _deposit(tally, x, y, z, u, v, w, s, dE, zt0, dz, r0, spd):
    """Distribute energy dE uniformly along the straight segment of length s starting at
    (x,y,z) with direction (u,v,w) into the r-z tally (one random sample point per z bin)."""
    nz = tally.shape[0]
    nr = tally.shape[1]
    zt1 = zt0 + nz * dz
    z2 = z + w * s
    zlo = min(z, z2)
    zhi = max(z, z2)
    if zhi < zt0 or zlo >= zt1:
        return
    if abs(z2 - z) < 1e-9 * dz or s <= 0.0:
        t = np.random.random() * s
        iz = int((z - zt0) / dz)
        if iz < 0 or iz >= nz:
            return
        px = x + u * t
        py = y + v * t
        k = _rbin(math.sqrt(px * px + py * py), r0, spd)
        if k < nr:
            tally[iz, k] += dE
        return
    i0 = int((max(zlo, zt0) - zt0) / dz)
    i1 = int((min(zhi, zt1) - zt0) / dz)
    if i1 >= nz:
        i1 = nz - 1
    invw = 1.0 / w
    for iz in range(i0, i1 + 1):
        zb0 = zt0 + iz * dz
        ta = (zb0 - z) * invw
        tb = (zb0 + dz - z) * invw
        if ta > tb:
            ta, tb = tb, ta
        if ta < 0.0:
            ta = 0.0
        if tb > s:
            tb = s
        if tb <= ta:
            continue
        t = ta + np.random.random() * (tb - ta)
        px = x + u * t
        py = y + v * t
        k = _rbin(math.sqrt(px * px + py * py), r0, spd)
        if k < nr:
            tally[iz, k] += dE * (tb - ta) / s


@njit(cache=True, fastmath=True)
def track_primary(E0, sigma_beam, zb, lmat, ln_e0, inv_dln, inv_el, inv_mo, s_res,
                  el_cum, el_eta, n_el, el_z, elastic_model, Wc, e_stop, det_layer, tally, zt0, dz,
                  r0, spd, edep, stats, stk, istk, traj, ntraj, eid0):
    """Transport one primary electron and all fast secondaries it creates.

    stk/istk: scratch stack (float: x y z u v w E, int: layer kind).
    traj: (maxpts, 6) trajectory buffer [eid, kind, x, y, z, E] or shape (0, 6) to disable.
    ntraj: 1-element counter array for traj.  Returns the next free electron id.
    """
    nL = lmat.size
    record = traj.shape[0] > 0
    # gaussian beam spot
    g1 = np.random.random()
    g2 = np.random.random()
    rad = sigma_beam * math.sqrt(-2.0 * math.log(1.0 - g1))
    stk[0, 0] = rad * math.cos(2.0 * math.pi * g2)
    stk[0, 1] = rad * math.sin(2.0 * math.pi * g2)
    stk[0, 2] = 0.0
    stk[0, 3] = 0.0
    stk[0, 4] = 0.0
    stk[0, 5] = 1.0
    stk[0, 6] = E0
    istk[0, 0] = 0
    istk[0, 1] = 0
    ns = 1
    eid = eid0
    while ns > 0:
        ns -= 1
        x = stk[ns, 0]
        y = stk[ns, 1]
        z = stk[ns, 2]
        u = stk[ns, 3]
        v = stk[ns, 4]
        w = stk[ns, 5]
        E = stk[ns, 6]
        lay = istk[ns, 0]
        kind = istk[ns, 1]
        if record and ntraj[0] < traj.shape[0]:
            p = ntraj[0]
            traj[p, 0] = eid
            traj[p, 1] = kind
            traj[p, 2] = x
            traj[p, 3] = y
            traj[p, 4] = z
            traj[p, 5] = E
            ntraj[0] += 1
        while True:
            if E <= e_stop:
                # absorbed: deposit the residual energy locally
                edep[lay] += E
                if lay == det_layer:
                    _deposit(tally, x, y, z, u, v, w, 0.0, E, zt0, dz, r0, spd)
                break
            stats[ST_STEPS] += 1.0
            m = lmat[lay]
            li = (math.log(E) - ln_e0) * inv_dln
            mu_el = _lookup(inv_el, m, li)
            mu_mo = _lookup(inv_mo, m, li)
            S = _lookup(s_res, m, li)
            mu = mu_el + mu_mo
            s = -math.log(1.0 - np.random.random()) / mu
            interact = True
            smax = 0.1 * E / S
            if s > smax:
                s = smax
                interact = False
            cross = 0
            if w > 0.0:
                db = (zb[lay + 1] - z) / w
                if db <= s:
                    s = db
                    cross = 1
                    interact = False
            elif w < 0.0:
                db = (zb[lay] - z) / w
                if db <= s:
                    s = db
                    cross = -1
                    interact = False
            # continuous energy loss with a midpoint correction
            dE = S * s
            Em = E - 0.5 * dE
            if Em > e_stop * 0.5:
                dE = _lookup(s_res, m, (math.log(Em) - ln_e0) * inv_dln) * s
            if dE > E:
                dE = E
            edep[lay] += dE
            if lay == det_layer:
                _deposit(tally, x, y, z, u, v, w, s, dE, zt0, dz, r0, spd)
            x += u * s
            y += v * s
            z += w * s
            E -= dE
            if record and ntraj[0] < traj.shape[0]:
                p = ntraj[0]
                traj[p, 0] = eid
                traj[p, 1] = kind
                traj[p, 2] = x
                traj[p, 3] = y
                traj[p, 4] = z
                traj[p, 5] = E
                ntraj[0] += 1
            if cross != 0:
                if cross > 0:
                    lay += 1
                    if lay >= nL:
                        stats[ST_TR_ENERGY] += E
                        break
                    z = zb[lay]
                else:
                    lay -= 1
                    if lay < 0:
                        stats[ST_BS_ENERGY] += E
                        stats[ST_BS_COUNT] += 1.0
                        if kind == 0:
                            stats[ST_BS_PRIMARY] += 1.0
                        break
                    z = zb[lay + 1]
                continue
            if not interact or E <= e_stop:
                continue
            if np.random.random() * mu < mu_mo and E > 2.0 * Wc:
                # ---- Moller collision: create a fast secondary electron
                tau = E / MC2
                c2 = (tau / (tau + 1.0)) ** 2
                d = (2.0 * tau + 1.0) / (tau + 1.0) ** 2
                ec = Wc / E
                gmax = 2.0 + 0.25 * c2
                while True:
                    eps = ec / (1.0 - np.random.random() * (1.0 - 2.0 * ec))
                    q = eps / (1.0 - eps)
                    g = 1.0 + q * q + c2 * eps * eps - d * q
                    if np.random.random() * gmax <= g:
                        break
                W = eps * E
                phi = 2.0 * math.pi * np.random.random()
                cs = math.sqrt(W * (E + 2.0 * MC2) / (E * (W + 2.0 * MC2)))
                cp = math.sqrt((E - W) * (E + 2.0 * MC2) / (E * (E - W + 2.0 * MC2)))
                su, sv, sw = _rotate(u, v, w, min(cs, 1.0), phi + math.pi)
                u, v, w = _rotate(u, v, w, min(cp, 1.0), phi)
                E -= W
                stats[ST_N_SE] += 1.0
                if ns < stk.shape[0]:
                    stk[ns, 0] = x
                    stk[ns, 1] = y
                    stk[ns, 2] = z
                    stk[ns, 3] = su
                    stk[ns, 4] = sv
                    stk[ns, 5] = sw
                    stk[ns, 6] = W
                    istk[ns, 0] = lay
                    istk[ns, 1] = 1
                    ns += 1
                else:
                    stats[ST_LOST] += W
                    edep[lay] += W
                    if lay == det_layer:
                        _deposit(tally, x, y, z, u, v, w, 0.0, W, zt0, dz, r0, spd)
            else:
                # ---- elastic collision on one of the material's elements
                r = np.random.random()
                j = 0
                ne = n_el[m]
                while j < ne - 1 and r > _lookup3(el_cum, m, j, li):
                    j += 1
                eta = _lookup3(el_eta, m, j, li)
                if elastic_model == 1:
                    # screened Rutherford x McKinley-Feshbach ratio, by rejection
                    tau = E / MC2
                    b2 = tau * (tau + 2.0) / ((tau + 1.0) * (tau + 1.0))
                    c = math.pi * ALPHA * el_z[m, j] * math.sqrt(b2)
                    rmax = 1.0 + 0.25 * c
                    while True:
                        r = np.random.random()
                        cost = 1.0 - 2.0 * eta * r / (1.0 + eta - r)
                        sh = math.sqrt(max(0.0, 0.5 * (1.0 - cost)))
                        if np.random.random() * rmax <= 1.0 - b2 * sh * sh + c * sh * (1.0 - sh):
                            break
                else:
                    r = np.random.random()
                    cost = 1.0 - 2.0 * eta * r / (1.0 + eta - r)
                u, v, w = _rotate(u, v, w, cost, 2.0 * math.pi * np.random.random())
        eid += 1
    return eid


@njit(parallel=True, cache=True, fastmath=True, nogil=True)
def run_parallel(counts, seeds, E0, sigma_beam, zb, lmat, ln_e0, inv_dln, inv_el, inv_mo,
                 s_res, el_cum, el_eta, n_el, el_z, elastic_model, Wc, e_stop, det_layer, nz, zt0,
                 dz, r0, spd, nr):
    """Simulate counts[c] primaries in each chunk c (in parallel).
    Returns (tally[nz, nr] in eV, edep[nL] in eV, stats[N_STATS])."""
    nch = counts.size
    nL = lmat.size
    tally = np.zeros((nch, nz, nr))
    edep = np.zeros((nch, nL))
    stats = np.zeros((nch, N_STATS))
    for c in prange(nch):
        np.random.seed(seeds[c])
        stk = np.zeros((STACK_SIZE, 7))
        istk = np.zeros((STACK_SIZE, 2), dtype=np.int64)
        traj = np.zeros((0, 6))
        ntraj = np.zeros(1, dtype=np.int64)
        for i in range(counts[c]):
            track_primary(E0, sigma_beam, zb, lmat, ln_e0, inv_dln, inv_el, inv_mo, s_res,
                          el_cum, el_eta, n_el, el_z, elastic_model, Wc, e_stop, det_layer,
                          tally[c], zt0, dz, r0, spd, edep[c], stats[c], stk, istk, traj, ntraj, 0)
    return tally.sum(axis=0), edep.sum(axis=0), stats.sum(axis=0)


@njit(cache=True, fastmath=True, nogil=True)
def run_trajectories(n, seed, max_points, E0, sigma_beam, zb, lmat, ln_e0, inv_dln, inv_el,
                     inv_mo, s_res, el_cum, el_eta, n_el, el_z, elastic_model, Wc, e_stop):
    """Simulate n primaries recording their trajectories.
    Returns traj[npts, 6] = [electron id, kind (0 primary / 1 secondary), x, y, z, E]."""
    np.random.seed(seed)
    stk = np.zeros((STACK_SIZE, 7))
    istk = np.zeros((STACK_SIZE, 2), dtype=np.int64)
    traj = np.zeros((max_points, 6))
    ntraj = np.zeros(1, dtype=np.int64)
    tally = np.zeros((1, 1))
    edep = np.zeros(lmat.size)
    stats = np.zeros(N_STATS)
    eid = 0
    for i in range(n):
        eid = track_primary(E0, sigma_beam, zb, lmat, ln_e0, inv_dln, inv_el, inv_mo, s_res,
                            el_cum, el_eta, n_el, el_z, elastic_model, Wc, e_stop, -1, tally,
                            0.0, 1.0, 1.0, 50.0, edep, stats, stk, istk, traj, ntraj, eid)
        if ntraj[0] >= max_points:
            break
    return traj[:ntraj[0]]
