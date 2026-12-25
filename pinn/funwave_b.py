#!/usr/bin/env python3
"""B = u/C at every crest of FUNWAVE-TVD runs that saved the surface but not the velocity.

    python3 funwave_b.py /media/msnouri/Expansion/Ryan --sample 300 --jobs 4

FUNWAVE-TVD conserves volume exactly, so the flux through any section is the rate of change of the
volume landward of it, and that volume is in the saved surface. The model's own relation between
flux and velocity is then inverted for u_alpha, the velocity at z_alpha = -0.531 h + 0.469 eta, and
the quadratic profile of Shi et al. (2012) carries it to the free surface. Crests are followed in
time for their speed C, and B is the surface velocity at the crest over C.

That profile is not reliable on steep crests, so the table of waves holds a second value, B_pot: the
velocity at the crest of the irrotational flow with the same surface and the same flux
(crest_potential.py, which must be in the same folder), at the largest B, at the start of the
model's breaking and 0.5, 1 and 2 s before it. On exact steady waves it returns B within 0.001 when
the surface is known everywhere, and reads low when the grid does not resolve the crest (0.80 for
0.85 with a grid of a sixth of the depth).

Checked against repeats of trials exp2/tri_00152 and exp2/tri_00256 run with velocity output (see
docs/funwave_b.md): B at the crests is within 0.002 rms (moderate waves) and 0.013 rms (very
energetic waves) of B from the model's own velocity.

For each run the script writes, outside the folder it reads,
    <out>/<set>_tri_#####_crests.npz   one row per crest and output time
and adds one row to <out>/funwave_b_runs.csv and the waves of the run to <out>/funwave_b_waves.csv
(one row per followed crest). It only reads the runs: nothing in their folder changes.

Needs numpy, scipy and netCDF4 (Python 3.8 or later). Part of github.com/msnouri/BreakingPINN.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks

GRAV = 9.81
BETA_REF = -0.531          # z_alpha = BETA_REF h + BETA1 eta   (FUNWAVE-TVD mod_global.F, init.F)
BETA1 = 1.0 + BETA_REF
BETA2 = 0.04               # factor on eta in the dispersive part of the flux (init.F: Beta_2 = (1/5)**2)
SMALLF = 1.0e-6
LEADS = (0.5, 1.0, 2.0)    # seconds before the start of breaking at which B is kept

# ------------------------------------------------------------------------------------------------
# FUNWAVE-TVD pieces


def width_wk(peak_period, depth, delta):
    """Half-width of the internal wavemaker (WK_WAVEMAKER_TIME_SERIES in wavemaker.F). The mass source is zero beyond it."""
    alpha = -0.39
    alpha1 = alpha + 1.0 / 3.0
    om = 2 * np.pi / peak_period
    tb = om * om * depth / GRAV
    tc = 1 + tb * alpha
    wkn = np.sqrt((tc - np.sqrt(tc * tc - 4 * alpha1 * tb)) / (2 * alpha1)) / depth
    return delta * (2 * np.pi / wkn) / 2


def face_flux(t, eta, dx):
    """Flux through the left face of every cell (m2/s, positive toward +x, the shore).

    It is the rate of change of the volume landward of the face. eta is used in all cells, wet or dry,
    because that sum is what the model conserves; the last cell ends at a wall. Valid landward of the wavemaker."""
    vol = dx * np.cumsum(eta[:, ::-1].astype('f8'), axis=1)[:, ::-1]
    return CubicSpline(t, vol, axis=0)(t, 1)


def thomas(lo, di, up, rhs):
    """Tridiagonal systems along the last axis, all rows at once."""
    n = rhs.shape[-1]
    c = np.empty_like(rhs)
    d = np.empty_like(rhs)
    c[..., 0] = up[..., 0] / di[..., 0]
    d[..., 0] = rhs[..., 0] / di[..., 0]
    for i in range(1, n):
        m = di[..., i] - lo[..., i] * c[..., i - 1]
        c[..., i] = up[..., i] / m
        d[..., i] = (rhs[..., i] - lo[..., i] * d[..., i - 1]) / m
    u = np.empty_like(rhs)
    u[..., -1] = d[..., -1]
    for i in range(n - 2, -1, -1):
        u[..., i] = d[..., i] - c[..., i] * u[..., i + 1]
    return u


def _dispersion_coefficients(eta, hh):
    """c1, c2 of U4 = c1 u_xx + c2 (D u)_xx, the depth-averaged dispersive velocity (CAL_DISPERSION in dispersion.F)."""
    e2 = BETA2 * eta
    c1 = (1 / 3 - BETA1 + 0.5 * BETA1 ** 2) * hh ** 2 + (1 / 6 - BETA1 + BETA1 ** 2) * hh * e2 + (0.5 * BETA1 ** 2 - 1 / 6) * e2 ** 2
    c2 = (BETA1 - 0.5) * (hh + e2)
    return c1, c2


def linear_velocity(P, eta, h, wet, dx, mindep):
    """First estimate of u_alpha from the face fluxes: cell values from four faces (fourth order), then the
    model's relation  max(H, MinDepth) u + H U4 = flux  as a tridiagonal system. Linear in P."""
    eta = eta.astype('f8')
    nt = eta.shape[0]
    Pr = np.concatenate([P, np.zeros((nt, 1))], axis=1)
    f = 0.5 * (Pr[:, :-1] + Pr[:, 1:])
    f[:, 1:-1] = (-Pr[:, :-3] + 13 * Pr[:, 1:-2] + 13 * Pr[:, 2:-1] - Pr[:, 3:]) / 24.0
    hh = np.broadcast_to(h[None, :], eta.shape)
    H = eta + hh
    D = np.maximum(hh, mindep)
    c1, c2 = _dispersion_coefficients(eta, hh)
    lo = H * (c1 + c2 * np.roll(D, 1, axis=1)) / dx ** 2
    up = H * (c1 + c2 * np.roll(D, -1, axis=1)) / dx ** 2
    di = np.maximum(H, mindep) - 2 * H * (c1 + c2 * D) / dx ** 2
    dry = ~wet
    lo = np.where(dry, 0.0, lo)
    up = np.where(dry, 0.0, up)
    di = np.where(dry, 1.0, di)
    rhs = np.where(dry, 0.0, f)
    lo[:, 0] = 0
    up[:, -1] = 0
    return thomas(lo, di, up, rhs), f


def _lim(a, b, c):
    return np.where(a >= 0, np.maximum(0.0, np.minimum(a, np.minimum(2 * b, 2 * c))),
                    np.minimum(0.0, np.maximum(a, np.maximum(2 * b, 2 * c))))


def _nz(a):
    return np.where(np.abs(a) <= SMALLF, SMALLF * np.where(a < 0, -1.0, 1.0), a)


def _vanleer(num, den):
    rat = num / den
    ok = np.abs(1 + rat) > SMALLF
    return np.where(ok, (rat + np.abs(rat)) / np.where(ok, 1 + rat, 1.0), 0.0)


def construct_ho_x(V, wet):
    """Left and right states at the faces 0..nx (face j lies between cells j-1 and j): the fourth-order
    MUSCL-TVD reconstruction of FUNWAVE-TVD (CONSTRUCT_HO_X in fluxes.F)."""
    nx = V.shape[1]
    Vp = np.pad(V, ((0, 0), (3, 3)), mode='edge')
    Mp = np.pad(wet, ((0, 0), (3, 3)), mode='edge')
    j = np.arange(-1, nx + 2) + 3
    t1 = Vp[:, j - 1] - Vp[:, j - 2]
    t2 = Vp[:, j] - Vp[:, j - 1]
    t3 = Vp[:, j + 1] - Vp[:, j]
    din = t2 - (_lim(t3, t1, t2) - 2 * _lim(t2, t3, t1) + _lim(t1, t2, t3)) / 6.0
    low = (~Mp[:, j - 2]) | (~Mp[:, j + 1]) | (~Mp[:, j - 1]) | (~Mp[:, j])
    din = _nz(np.where(low, t2, din))
    f = np.arange(0, nx + 1)
    a, b, c = din[:, f], din[:, f + 1], din[:, f + 2]
    out_l = Vp[:, f + 2] + (_vanleer(b, a) * a + 2 * _vanleer(a, b) * b) / 6.0
    out_r = Vp[:, f + 3] - (2 * _vanleer(c, b) * b + _vanleer(b, c) * c) / 6.0
    return out_l, out_r


def funwave_face_flux(eta, u, h, wet, dx, mindep):
    """The mass flux FUNWAVE-TVD computes at the faces 0..nx from eta and u_alpha
    (dispersion.F, CONSTRUCTION_HO and HLL in fluxes.F, dry cells in bc.F)."""
    eta = eta.astype('f8')
    u = np.where(wet, u, 0.0)
    hh = np.broadcast_to(h[None, :], eta.shape)
    H = eta + hh
    D = np.maximum(hh, mindep)

    def dxx(g):
        gp = np.pad(g, ((0, 0), (1, 1)), mode='edge')
        return (gp[:, 2:] - 2 * gp[:, 1:-1] + gp[:, :-2]) / dx ** 2

    c1, c2 = _dispersion_coefficients(eta, hh)
    u4 = c1 * dxx(u) + c2 * dxx(D * u)
    hu = np.where(wet, np.maximum(H, mindep) * u, 0.0)
    ul, ur = construct_ho_x(u, wet)
    hul, hur = construct_ho_x(hu, wet)
    el, er = construct_ho_x(eta, wet)
    u4l, u4r = construct_ho_x(u4, wet)
    hf = np.empty(eta.shape[1] + 1)
    hf[1:-1] = 0.5 * (h[:-1] + h[1:])
    hf[0], hf[-1] = h[0], h[-1]
    hl = el + hf[None, :]
    hr = er + hf[None, :]
    pl = hul + hl * u4l
    pr = hur + hr * u4r
    sql = np.sqrt(GRAV * np.abs(hl))
    sqr = np.sqrt(GRAV * np.abs(hr))
    sqs = 0.5 * (sql + sqr) + 0.25 * (ul - ur)
    us = 0.5 * (ul + ur) + sql - sqr
    sl = np.minimum(ul - sql, us - sqs)
    sr = np.maximum(ur + sqr, us + sqs)
    den = np.where(np.abs(sr - sl) < SMALLF, SMALLF, sr - sl)
    P = np.where(sl >= 0, pl, np.where(sr <= 0, pr, (sr * pl - sl * pr + sl * sr * (er - el)) / den))
    dryp = np.pad(~wet, ((0, 0), (1, 1)), mode='edge')
    return np.where(dryp[:, :-1] | dryp[:, 1:], 0.0, P)


def cell_flux(eta, u, h, wet, dx, mindep):
    """The model's flux at cell centres, max(H, MinDepth) u + H U4, whose reconstruction to the faces gives the mass flux."""
    eta = eta.astype('f8')
    u = np.where(wet, u, 0.0)
    hh = np.broadcast_to(h[None, :], eta.shape)
    H = eta + hh
    D = np.maximum(hh, mindep)
    c1, c2 = _dispersion_coefficients(eta, hh)
    up = np.pad(u, ((0, 0), (1, 1)), mode='edge')
    dp = np.pad(D * u, ((0, 0), (1, 1)), mode='edge')
    u4 = (c1 * (up[:, 2:] - 2 * up[:, 1:-1] + up[:, :-2]) + c2 * (dp[:, 2:] - 2 * dp[:, 1:-1] + dp[:, :-2])) / dx ** 2
    return np.where(wet, np.maximum(H, mindep) * u + H * u4, 0.0)


def invert_velocity(P, eta, h, wet, dx, mindep, passes=2, block=1500000):
    """u_alpha at cell centres such that FUNWAVE-TVD's own flux formula returns P. Works through the record in blocks of rows.
    Returns u_alpha and the model's flux at cell centres (the depth-integrated velocity)."""
    nt, nx = eta.shape
    u = np.empty((nt, nx))
    f = np.empty((nt, nx))
    step = max(50, int(block // max(nx, 1)))
    for k0 in range(0, nt, step):
        s = slice(k0, min(nt, k0 + step))
        uk = linear_velocity(P[s], eta[s], h, wet[s], dx, mindep)[0]
        for _ in range(passes):
            res = P[s] - funwave_face_flux(eta[s], uk, h, wet[s], dx, mindep)[:, :-1]
            uk = uk + linear_velocity(res, eta[s], h, wet[s], dx, mindep)[0]
        u[s] = uk
        f[s] = cell_flux(eta[s], uk, h, wet[s], dx, mindep)
    return u, f


def profile_terms(u, h, dx, mindep):
    """Ax = (D u)_xx and Bx = u_xx, the two coefficients of the velocity profile, as FUNWAVE-TVD forms them."""
    D = np.maximum(h, mindep)[None, :]

    def dxx(g):
        o = np.zeros_like(g)
        o[:, 1:-1] = (g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]) / dx ** 2
        return o

    return dxx(D * u), dxx(u)


def velocity_at(z, u, Ax, Bx, eta, h):
    """Horizontal velocity at elevation z from u(z) = u_a + (z_a - z) Ax + (z_a^2 - z^2) Bx / 2 (Shi et al., 2012, Eq. 3)."""
    za = BETA_REF * h[None, :] + BETA1 * eta
    return u + (za - z) * Ax + 0.5 * (za ** 2 - z ** 2) * Bx


# ------------------------------------------------------------------------------------------------
# crests


def _at(F, k, i, d):
    """Value of field F at row k, column i + d (|d| <= 0.5): the parabola through the three cells around i,
    the same rule that gives the crest position and elevation."""
    a, b, c = F[k, i - 1], F[k, i], F[k, i + 1]
    return b + 0.5 * d * (c - a) + 0.5 * d * d * (a - 2 * b + c)


def find_crests(t, x, eta, ok, prominence, front_length=60.0):
    """Local maxima of the surface along x at every output time, with sub-grid position from a parabola.
    Returns arrays (one entry per crest and time): time index, column, offset in cells, position, elevation,
    column of the trough ahead (toward +x)."""
    dx = x[1] - x[0]
    nx = x.size
    max_front = max(3, int(round(front_length / dx)))
    K, I, D, XC, EC, IT = [], [], [], [], [], []
    for k in range(eta.shape[0]):
        row = eta[k].astype('f8')
        pk, _ = find_peaks(row, prominence=prominence)
        pk = pk[(pk > 1) & (pk < nx - 2)]
        pk = pk[ok[k, pk]]
        if pk.size == 0:
            continue
        a, b, c = row[pk - 1], row[pk], row[pk + 1]
        den = a - 2 * b + c
        d = np.where(den < 0, 0.5 * (a - c) / np.where(den < 0, den, -1.0), 0.0)
        d = np.clip(d, -0.5, 0.5)
        tr, _ = find_peaks(-row, prominence=0.25 * prominence)
        nxt = np.searchsorted(tr, pk, side='right')
        it = np.where(nxt < tr.size, tr[np.minimum(nxt, max(tr.size - 1, 0))] if tr.size else nx - 1, nx - 1)
        it = np.minimum(it, pk + max_front)
        K.append(np.full(pk.size, k))
        I.append(pk)
        D.append(d)
        XC.append(x[pk] + d * dx)
        EC.append(b - 0.25 * (a - c) * d)
        IT.append(it)
    if not K:
        z = np.zeros(0)
        return z.astype(int), z.astype(int), z, z, z, z.astype(int)
    return (np.concatenate(K), np.concatenate(I), np.concatenate(D), np.concatenate(XC), np.concatenate(EC), np.concatenate(IT))


def link_crests(t, k, xc, ctot, dx, max_gap=3):
    """Join the crests of successive output times into waves. ctot is a first guess of the speed (m/s) of each crest.
    Returns the wave number of every crest (-1 if it was not joined to anything)."""
    wave = np.full(k.size, -1)
    order = np.argsort(k, kind='stable')
    starts = np.searchsorted(k[order], np.arange(t.size + 1))
    open_ = []                                   # [wave id, last time index, last x, speed, missed]
    nwave = 0
    for kk in range(t.size):
        idx = order[starts[kk]:starts[kk + 1]]
        xs = xc[idx]
        used = np.zeros(idx.size, bool)
        keep = []
        for w in sorted(open_, key=lambda w: -w[2]):
            dt = t[kk] - t[w[1]]
            xp = w[2] + w[3] * dt
            tol = max(2.5 * dx, 1.5) + 0.5 * abs(w[3]) * dt
            j = -1
            if xs.size:
                cand = np.abs(xs - xp)
                cand[used] = np.inf
                j = int(np.argmin(cand))
                if cand[j] > tol:
                    j = -1
            if j >= 0:
                used[j] = True
                wave[idx[j]] = w[0]
                c_new = (xs[j] - w[2]) / dt
                w[3] = 0.7 * w[3] + 0.3 * c_new
                w[1], w[2], w[4] = kk, xs[j], 0
                keep.append(w)
            else:
                w[4] += 1
                if w[4] <= max_gap:
                    keep.append(w)
        for j in np.nonzero(~used)[0]:
            wave[idx[j]] = nwave
            keep.append([nwave, kk, xs[j], ctot[idx[j]], 0])
            nwave += 1
        open_ = keep
    return wave


def crest_speed(t, xc, half=4, min_points=5):
    """Speed of one wave from a straight-line fit of its crest position over 2*half+1 successive outputs."""
    n = t.size
    c = np.full(n, np.nan)
    if n < min_points:
        return c
    w = 2 * half + 1
    if n >= w:
        T = np.lib.stride_tricks.sliding_window_view(t, w)
        X = np.lib.stride_tricks.sliding_window_view(xc, w)
        Tm = T - T.mean(axis=1, keepdims=True)
        c[half:n - half] = (Tm * (X - X.mean(axis=1, keepdims=True))).sum(axis=1) / (Tm * Tm).sum(axis=1)
    for i in list(range(0, min(half, n))) + list(range(max(n - half, 0), n)):
        a, b = max(0, i - half), min(n, i + half + 1)
        if b - a < min_points:
            continue
        tt = t[a:b] - t[a:b].mean()
        c[i] = np.sum(tt * (xc[a:b] - xc[a:b].mean())) / np.sum(tt * tt)
    return c


# ------------------------------------------------------------------------------------------------
# one run

SAMPLE_COLUMNS = ('wave', 't', 'x', 'eta_c', 'depth', 'H', 'C', 'u_bar', 'u_alpha', 'u_surf', 'B', 'B_alpha', 'B_bar',
                  'height', 'front_rate', 'nubrk_front', 'dist_dry')


class CrestFlow:
    """Velocity at a crest of the irrotational flow with the surface and the flux of one run (crest_potential.py)."""

    def __init__(self, x, h, eta, P, wet, dx):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import crest_potential
        self.cp = crest_potential
        self.x, self.h, self.eta, self.P, self.wet, self.dx = x, h, eta, P, wet, dx
        self.bed = crest_potential.smooth_depth(x, h, max(1.5, dx))
        self.solver = crest_potential.Solver(nx=101, ns=12)

    def __call__(self, k, xc):
        x, dx = self.x, self.dx
        i = int(np.clip(round((xc - x[0]) / dx), 1, x.size - 2))
        reach = 4.6 * max(self.h[i] + float(self.eta[k, i]), 0.3) / dx + 6
        a, b = max(0, int(i - reach)), min(x.size, int(i + reach) + 1)
        dry = np.nonzero(~self.wet[k, i:b])[0]
        b = i + int(dry[0]) if dry.size else b
        if b - i < 4 or i - a < 4:
            return np.nan
        E = CubicSpline(x[a:b], self.eta[k, a:b].astype('f8'))
        F = CubicSpline(x[a:b] - 0.5 * dx, self.P[k, a:b])
        for _ in range(3):                                         # the top of the spline, next to the top of the parabola
            curv = float(E(xc, 2))
            if curv < 0:
                xc = xc + float(np.clip(-E(xc, 1) / curv, -0.25 * dx, 0.25 * dx))
        return self.cp.crest_velocity(E, F, self.bed, xc, width=4.0, limits=(x[a], x[b - 1] - 0.5 * dx), solver=self.solver)


def analyse_run(run, passes=2, hmin=0.3, dry_margin=5, prominence=None, pad=40, min_seconds=3.0, speed_range=(0.5, 1.5),
                keep_fields=False, potential=False):
    """Everything for one run. run is a dict with t, x, depth, eta, mask, nubrk (may be None) and attrs.
    Returns (samples, waves, info, fields): samples has one row per crest and output time, waves one row per
    followed crest, fields the full arrays when keep_fields is set (else None). potential adds B_pot, B with the
    crest velocity of the irrotational flow, at a few outputs of every wave."""
    a = run['attrs']
    t = np.asarray(run['t'], 'f8')
    x_all = np.asarray(run['x'], 'f8')
    dx = float(a['DX'])
    mindep = float(a.get('MinDepth', 0.1))
    mindep = min(mindep, float(a.get('MinDepthFrc', 0.1)))
    cbrk1 = float(a.get('Cbrk1', 0.65))
    wk_end = float(a['Xc_WK']) + width_wk(float(a['PeakPeriod']), float(a['DEP_WK']), float(a.get('Delta_WK', 0.5)))
    i_lo = int(np.searchsorted(x_all, wk_end)) + 1
    i_a = max(0, i_lo - pad)
    first = i_lo - i_a
    x = x_all[i_a:]
    h = np.asarray(run['depth'], 'f8')[i_a:]
    eta = np.asarray(run['eta'])[:, i_a:]
    wet = np.asarray(run['mask'])[:, i_a:] > 0.5
    nub = None if run.get('nubrk') is None else np.asarray(run['nubrk'])[:, i_a:]
    nt, nx = eta.shape

    P = face_flux(t, eta, dx)
    u, f = invert_velocity(P, eta, h, wet, dx, mindep, passes=passes)
    etad = eta.astype('f8')
    H = etad + h[None, :]
    Ax, Bx = profile_terms(u, h, dx, mindep)
    us = velocity_at(etad, u, Ax, Bx, etad, h)
    del Ax, Bx
    ubar = f / np.maximum(H, mindep)
    del f
    ratio = np.empty_like(P)                                       # d eta / dt, the quantity FUNWAVE's breaking test uses ...
    ratio[:, :-1] = (P[:, :-1] - P[:, 1:]) / dx
    ratio[:, -1] = P[:, -1] / dx
    ratio /= np.sqrt(GRAV * np.maximum(H, mindep))                 # ... over sqrt(g H): the viscosity starts where this reaches Cbrk1

    dry = ~wet
    dist = np.full((nt, nx), nx, dtype=np.int32)                   # cells to the nearest dry cell
    near = dry.copy()
    dist[dry] = 0
    for s in range(1, 41):
        grown = near.copy()
        grown[:, 1:] |= near[:, :-1]
        grown[:, :-1] |= near[:, 1:]
        dist[grown & ~near] = s
        near = grown
    ok = wet & (H > hmin) & (dist > dry_margin)
    ok[:, :first] = False

    if prominence is None:
        prominence = max(0.05, 0.1 * float(a.get('Hs', 1.0)))
    k, i, d, xc, ec, itr = find_crests(t, x, etad, ok, prominence)
    info = dict(dx=dx, mindep=mindep, cbrk1=cbrk1, x_first=float(x[first]), wavemaker_end=wk_end, columns=int(nx - first),
                outputs=int(nt), prominence=float(prominence), crests=int(k.size))
    cols = {c: np.zeros(0, 'f4') for c in SAMPLE_COLUMNS}
    waves = []
    fields = dict(x=x, h=h, P=P, u=u, us=us, ubar=ubar, ratio=ratio, ok=ok, first=first) if keep_fields else None
    if k.size == 0:
        return cols, waves, info, fields
    Hc = _at(H, k, i, d)
    wave = link_crests(t, k, xc, np.sqrt(GRAV * np.maximum(Hc, 0.05)), dx)

    front_rate = np.empty(k.size)
    nub_front = np.zeros(k.size)
    trough = np.empty(k.size)
    for n in range(k.size):
        j0, j1 = i[n], min(nx, max(itr[n], i[n] + 1) + 1)
        front_rate[n] = ratio[k[n], j0:j1].max()
        trough[n] = etad[k[n], j0:j1].min()
        if nub is not None:
            nub_front[n] = nub[k[n], max(j0 - 1, 0):j1].max()

    C = np.full(k.size, np.nan)
    order = np.lexsort((k, wave))
    ws = wave[order]
    bounds = np.r_[0, np.nonzero(np.diff(ws))[0] + 1, ws.size]
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        m = order[b0:b1]
        C[m] = crest_speed(t[k[m]], xc[m])
    shallow = np.sqrt(GRAV * np.maximum(Hc, mindep))
    cu = np.where((C > speed_range[0] * shallow) & (C < speed_range[1] * shallow), C, np.nan)   # B only for crests that travel like waves
    ub, ua, usf = _at(ubar, k, i, d), _at(u, k, i, d), _at(us, k, i, d)
    cols = dict(wave=wave, t=t[k], x=xc, eta_c=ec, depth=_at(np.broadcast_to(h[None, :], H.shape), k, i, d), H=Hc, C=C,
                u_bar=ub, u_alpha=ua, u_surf=usf, B=usf / cu, B_alpha=ua / cu, B_bar=ub / cu, height=ec - trough,
                front_rate=front_rate, nubrk_front=nub_front, dist_dry=dist[k, i].astype('f8'))

    flow = CrestFlow(x, h, eta, P, wet, dx) if potential else None
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        m = order[b0:b1]
        tw = t[k[m]]
        if tw[-1] - tw[0] < min_seconds:
            continue
        w = {c: cols[c][m] for c in cols}
        good = np.isfinite(w['B'])
        if good.sum() < 5:
            continue
        brk = w['nubrk_front'] > 0
        row = dict(wave=int(ws[b0]), t_first=float(tw[0]), t_last=float(tw[-1]), x_first=float(w['x'][0]), x_last=float(w['x'][-1]),
                   outputs=int(m.size), breaks=int(brk.any()))
        j_on = int(np.argmax(brk)) if brk.any() else -1
        row['born_breaking'] = int(brk.any() and tw[j_on] - tw[0] < 1.0)
        sel = good.copy()
        if j_on >= 0:
            sel &= np.arange(m.size) <= j_on
        if not sel.any():
            continue
        jb = int(np.nanargmax(np.where(sel, w['B'], -np.inf)))
        jr = int(np.nanargmax(np.where(sel, w['front_rate'], -np.inf)))
        row.update(B_max=float(w['B'][jb]), t_Bmax=float(tw[jb]), x_Bmax=float(w['x'][jb]), depth_Bmax=float(w['depth'][jb]),
                   height_Bmax=float(w['height'][jb]), C_Bmax=float(w['C'][jb]), Bbar_at_Bmax=float(w['B_bar'][jb]),
                   Balpha_at_Bmax=float(w['B_alpha'][jb]), rate_max=float(w['front_rate'][jr]), x_rate_max=float(w['x'][jr]),
                   depth_rate_max=float(w['depth'][jr]), height_max=float(np.nanmax(w['height'][sel])),
                   gamma_max=float(np.nanmax((w['height'] / np.maximum(w['depth'], 0.05))[sel])))
        for name in ('t', 'x', 'depth', 'height', 'C', 'B', 'B_bar', 'B_alpha', 'front_rate', 'eta_c'):
            row[name + '_onset'] = float(w[name][j_on]) if j_on >= 0 else float('nan')
        for lead in LEADS:
            v = float('nan')
            if j_on >= 0 and tw[j_on] - lead >= tw[0] and good.sum() > 2:
                v = float(np.interp(tw[j_on] - lead, tw[good], w['B'][good]))
            row['B_%gs_before' % lead] = v
        if flow is not None:
            def b_pot(j):
                return float(flow(int(k[m[j]]), float(w['x'][j])) / w['C'][j]) if j >= 0 and good[j] else float('nan')

            row['B_pot_at_Bmax'] = b_pot(jb)
            row['B_pot_onset'] = row['B_pot_at_Bmax'] if jb == j_on else b_pot(j_on)
            for lead in LEADS:                                       # at the output nearest to that time
                j = int(np.argmin(np.abs(tw - (tw[j_on] - lead)))) if j_on >= 0 and tw[j_on] - lead >= tw[0] else -1
                row['B_pot_%gs_before' % lead] = b_pot(j)
        waves.append(row)
    return cols, waves, info, fields


# ------------------------------------------------------------------------------------------------
# files


def _plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v.item() if hasattr(v, 'item') else v


def read_nc(path):
    """One row of a FUNWAVE-TVD run stored as NetCDF (eta, mask, nubrk over t_FW, Y, X; depth Z; settings as attributes)."""
    import netCDF4
    with netCDF4.Dataset(path, 'r') as ds:
        if 'eta' not in ds.variables:
            return None
        attrs = {k: _plain(ds.getncattr(k)) for k in ds.ncattrs()}
        x = np.asarray(ds['X'][:], 'f8')
        j = len(ds.dimensions['Y']) // 2
        i0 = max(0, int(np.searchsorted(x, float(attrs['Xc_WK']))))         # nothing seaward of the wavemaker centre is needed
        run = dict(attrs=attrs, t=np.asarray(ds['t_FW'][:], 'f8'), x=x[i0:])
        for name in ('eta', 'mask', 'nubrk'):
            run[name] = np.ma.filled(ds[name][:, j, i0:], np.nan).astype('f4') if name in ds.variables else None
        z = np.asarray(np.ma.filled(ds['Z'][:], np.nan), 'f8')
        run['depth'] = (z[:, j] if z.shape[0] == x.size else z[j, :])[i0:]
        if 'period' in ds.variables:
            run['period'] = np.asarray(ds['period'][:], 'f8')
    return run


def read_npz(path):
    """A sample written by funwave_extract_sample.py."""
    z = np.load(path, allow_pickle=False)
    run = dict(attrs=json.loads(str(z['attrs'])), t=z['t'], x=z['x'], depth=z['depth'], eta=z['eta'], mask=z['mask'],
               nubrk=z['nubrk'] if 'nubrk' in z.files else None)
    if 'period' in z.files:
        run['period'] = z['period']
    return run


def run_label(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    if path.endswith('.npz'):                                        # a sample already carries the name of its set
        return stem
    folder = os.path.basename(os.path.dirname(os.path.dirname(path))) or 'set'
    return stem if stem.startswith(folder) else f'{folder}_{stem}'


def roc_area(pos, neg):
    """Probability that a value of pos exceeds a value of neg (ties count half)."""
    from scipy.stats import rankdata
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if pos.size < 5 or neg.size < 5:
        return float('nan')
    rk = rankdata(np.r_[pos, neg])
    return float((rk[:pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def summarise(waves):
    """One row for a run: how many waves break by the model's rule, and B at the start."""
    brk = [w for w in waves if w['breaks'] and not w['born_breaking']]
    non = [w for w in waves if not w['breaks']]

    def q(key, group, p):
        v = np.array([w[key] for w in group], float)
        v = v[np.isfinite(v)]
        return float(np.percentile(v, p)) if v.size else float('nan')

    row = dict(waves=len(waves), starts=len(brk), born_breaking=sum(w['born_breaking'] for w in waves), never=len(non))
    pot = [('Bpot_start', 'B_pot_onset')] if waves and 'B_pot_onset' in waves[0] else []
    for name, key in [('B_start', 'B_onset'), ('Bbar_start', 'B_bar_onset'), ('depth_start', 'depth_onset'), ('B_1s_before', 'B_1s_before')] + pot:
        for p in (10, 50, 90):
            row['%s_p%d' % (name, p)] = q(key, brk, p)
    gam = [w['height_onset'] / max(w['depth_onset'], 0.05) for w in brk]
    row['height_over_depth_start_p50'] = float(np.median(gam)) if gam else float('nan')
    row['starts_below_085'] = int(sum(1 for w in brk if np.isfinite(w['B_onset']) and w['B_onset'] < 0.85))
    for p in (50, 95, 100):
        row['Bmax_never_p%d' % p] = q('B_max', non, p)
    row['never_reaching_085'] = int(sum(1 for w in non if w['B_max'] >= 0.85))
    row['roc_Bmax'] = roc_area([w['B_max'] for w in brk], [w['B_max'] for w in non])
    row['roc_B_1s_before'] = roc_area([w['B_1s_before'] for w in brk], [w['B_max'] for w in non])
    if pot:
        row['roc_Bpot'] = roc_area([w['B_pot_at_Bmax'] for w in brk], [w['B_pot_at_Bmax'] for w in non])
    return row


def process_file(job):
    path, outdir, passes, keep_samples, potential = job
    t0 = time.time()
    label = run_label(path)
    try:
        run = read_npz(path) if path.endswith('.npz') else read_nc(path)
        if run is None or run.get('mask') is None:
            return label, None, None, 'no surface in this file (the run did not finish)'
        cols, waves, info, _ = analyse_run(run, passes=passes, potential=potential)
        a = run['attrs']
        meta = dict(run=label, Hs=float(a.get('Hs', np.nan)), Tp=float(a.get('PeakPeriod', np.nan)), dx=info['dx'],
                    depth_wk=float(a.get('DEP_WK', np.nan)))
        summary = dict(meta, outputs=info['outputs'], columns=info['columns'], **summarise(waves))
        for w in waves + [summary]:
            w.update(meta)
            for key, v in w.items():
                if isinstance(v, float) and np.isfinite(v):
                    w[key] = float('%.5g' % v)                         # five figures are plenty and keep the tables small
        if keep_samples:
            np.savez_compressed(os.path.join(outdir, label + '_crests.npz'), info=json.dumps(info), attrs=json.dumps(a, default=str),
                                **{c: (v.astype('i4') if c == 'wave' else v.astype('f4')) for c, v in cols.items()})
        nb = sum(w['breaks'] for w in waves)
        note = (f"{len(waves)} waves, {nb} with breaking viscosity, largest B {max([w['B_max'] for w in waves], default=float('nan')):.2f}, "
                f"{time.time() - t0:.0f} s")
        summary['seconds'] = round(time.time() - t0, 1)
        return label, waves, summary, note
    except Exception as e:                                           # one bad file must not stop the rest
        return label, None, None, f'failed: {type(e).__name__}: {e}'


def list_runs(root, sample, seed):
    files = []
    for base, _, names in os.walk(root):
        for n in sorted(names):
            if n.endswith('.nc') and os.path.getsize(os.path.join(base, n)) > 1e6:
                files.append(os.path.join(base, n))
    files.sort()
    if sample and sample < len(files):
        rng = np.random.default_rng(seed)
        files = sorted(rng.choice(files, size=sample, replace=False).tolist())
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('source', help='folder of runs (searched for .nc files), or one .nc or .npz file')
    ap.add_argument('files', nargs='*', help='files to take, relative to the folder (default: all, or --sample of them)')
    ap.add_argument('--out', default=os.path.join(os.path.expanduser('~'), 'funwave_B'))
    ap.add_argument('--sample', type=int, default=0, help='take this many runs at random instead of all')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--jobs', type=int, default=1, help='runs worked on at the same time')
    ap.add_argument('--passes', type=int, default=2, help='correction passes of the velocity (2 is enough)')
    ap.add_argument('--no-samples', action='store_true', help='write only the table of waves, not the crest-by-crest files')
    ap.add_argument('--no-potential', action='store_true', help='leave out B_pot, the value from the irrotational flow')
    a = ap.parse_args()
    src = os.path.abspath(a.source)
    outdir = os.path.abspath(a.out)
    if os.path.isdir(src):
        if (outdir + os.sep).startswith(src + os.sep):
            sys.exit('choose --out outside the folder being read, so that nothing in it changes')
        paths = [os.path.join(src, f) for f in a.files] or list_runs(src, a.sample, a.seed)
    else:
        paths = [src]
    if not paths:
        sys.exit('no runs found')
    os.makedirs(outdir, exist_ok=True)
    table = os.path.join(outdir, 'funwave_b_waves.csv')
    runs_table = os.path.join(outdir, 'funwave_b_runs.csv')
    done = set()
    if os.path.exists(runs_table):
        with open(runs_table) as fh:
            rd = csv.DictReader(fh)
            if rd.fieldnames and ('Bpot_start_p50' in rd.fieldnames) == a.no_potential:
                sys.exit('%s was written with other columns (%s B_pot): choose another folder with --out'
                         % (runs_table, 'without' if not a.no_potential else 'with'))
            done = {r['run'] for r in rd}
    todo = [p for p in paths if run_label(p) not in done]
    print(f'{len(paths)} runs chosen, {len(paths) - len(todo)} already in {runs_table}', flush=True)
    jobs = [(p, outdir, a.passes, not a.no_samples, not a.no_potential) for p in todo]
    writers = {}
    t0 = time.time()
    with open(table, 'a', newline='') as fw, open(runs_table, 'a', newline='') as fr:
        def write(fh, key, rows):
            if key not in writers:
                writers[key] = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                if fh.tell() == 0:
                    writers[key].writeheader()
            writers[key].writerows(rows)
            fh.flush()

        def handle(n, res):
            label, waves, summary, note = res
            if summary is not None:
                if waves:
                    write(fw, 'waves', waves)
                write(fr, 'runs', [summary])
            print(f'[{n}/{len(jobs)}] {label}: {note}  (elapsed {(time.time() - t0) / 60:.1f} min)', flush=True)

        if a.jobs > 1:
            import multiprocessing as mp
            with mp.Pool(a.jobs) as pool:
                for n, res in enumerate(pool.imap_unordered(process_file, jobs), 1):
                    handle(n, res)
        else:
            for n, job in enumerate(jobs, 1):
                handle(n, process_file(job))
    print(f'one row per run:  {runs_table}')
    print(f'one row per wave: {table}')


if __name__ == '__main__':
    main()
