#!/usr/bin/env python3
"""Crest velocity of the irrotational flow under a surface whose volume flux is known.

In two dimensions the streamfunction psi (u = psi_z, w = -psi_x) of an incompressible, irrotational flow satisfies

    psi_xx + psi_zz = 0        in  -h(x) < z < eta(x),
    psi = 0                    at the bed (no flow through it),
    psi = P(x)                 at the surface,

where P is the volume flux through the water column. The last condition is the kinematic surface condition in integral
form: d(eta)/dt = -dP/dx. So the surface and its flux at one instant fix the velocity everywhere, without the dynamic
condition and without any assumption on the shape of the velocity profile. In a FUNWAVE-TVD run P follows from the
stored surface by the volume balance (funwave_b.face_flux). The crest velocity found this way is the one a
potential-flow network should return for the same surface, at any steepness.

    u_c = crest_velocity(eta_fun, flux_fun, h_fun, xc)

The problem is linear. It is solved on z = -h + s (h + eta), 0 < s < 1, with Chebyshev points in s and fourth-order
differences in x on a grid that is finest at the crest. Run this file to check it against exact steady waves:

    python3 crest_potential.py
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded


def cheb(n):
    """Chebyshev points s in [0, 1] (n + 1 of them, from 1 down to 0) and the first-derivative matrix."""
    k = np.arange(n + 1)
    x = np.cos(np.pi * k / n)
    c = np.where((k == 0) | (k == n), 2.0, 1.0) * (-1.0) ** k
    X = np.tile(x, (n + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1 / c) / (dX + np.eye(n + 1))
    D -= np.diag(D.sum(axis=1))
    return 0.5 * (x + 1), 2.0 * D


class Solver:
    """Reusable grid: nx points across +-width depths around the crest (spacing smallest at the crest), ns + 1 in s.

    The matrix has five blocks per row (fourth-order differences in x; second-order ones next to the far sides), so it
    is solved as a banded system, about 5 ms for the default grid."""

    def __init__(self, nx=121, ns=14, stretch=3.2):
        self.nx, self.ns = nx, ns
        self.s, self.D = cheb(ns)
        self.D2 = self.D @ self.D
        r = np.linspace(-1.0, 1.0, nx)
        b = stretch
        self.X = np.sinh(b * r) / np.sinh(b)                       # x = xc + L X(r)
        self.Xr = b * np.cosh(b * r) / np.sinh(b)
        self.Xrr = b * b * np.sinh(b * r) / np.sinh(b)
        dr = r[1] - r[0]
        w1 = np.zeros((nx - 2, 5))                                 # d/dr and d2/dr2 at the inner points, offsets -2..2
        w2 = np.zeros((nx - 2, 5))
        w1[:], w2[:] = np.array([1, -8, 0, 8, -1]) / 12.0 / dr, np.array([-1, 16, -30, 16, -1]) / 12.0 / dr ** 2
        for i in (0, nx - 3):
            w1[i], w2[i] = np.array([0, -0.5, 0, 0.5, 0]) / dr, np.array([0, 1, -2, 1, 0]) / dr ** 2
        self.w1, self.w2 = w1, w2
        m = ns + 1
        self.band = 3 * m - 1
        i, k, j, q = np.meshgrid(np.arange(1, nx - 1), np.arange(5), np.arange(1, m - 1), np.arange(m), indexing='ij')
        col = i + k - 2
        ok = (col >= 0) & (col < nx)
        self.ok = ok
        self.cc = (col * m + q)[ok]
        self.rr = self.band + (i * m + j)[ok] - self.cc
        edge = np.r_[np.arange(m), np.arange((nx - 1) * m, nx * m), np.arange(1, nx - 1) * m, np.arange(1, nx - 1) * m + m - 1]
        self.edge = edge

    def solve(self, eta, etax, etaxx, h, hx, hxx, P, L):
        """psi on the grid (nx, ns + 1), s from 1 (surface) to 0 (bed), for the fields at the nx points."""
        nx, m = self.nx, self.ns + 1
        s, D1, D2 = self.s, self.D, self.D2
        H, Hx, Hxx = (h + eta)[1:-1, None], (hx + etax)[1:-1, None], (hxx + etaxx)[1:-1, None]
        xr, xrr = L * self.Xr[1:-1, None], L * self.Xrr[1:-1, None]
        sx = (hx[1:-1, None] - s * Hx) / H                         # derivatives of s(x, z) at fixed z
        sxx = (hxx[1:-1, None] - s * Hxx - 2.0 * sx * Hx) / H
        wx = self.w1 / xr
        wxx = self.w2 / xr ** 2 - xrr / xr ** 3 * self.w1
        inner = slice(1, m - 1)
        # psi_xx|s + 2 sx psi_xs + (sx^2 + 1/H^2) psi_ss + sxx psi_s
        V = 2.0 * wx[:, :, None, None] * (sx[:, inner, None] * D1[inner])[:, None, :, :]
        jj = np.arange(m - 2)
        V[:, :, jj, jj + 1] += wxx[:, :, None]
        V[:, 2] += (sx[:, inner] ** 2 + 1.0 / H ** 2)[:, :, None] * D2[inner] + sxx[:, inner, None] * D1[inner]
        ab = np.zeros((2 * self.band + 1, nx * m))
        ab[self.rr, self.cc] = V[self.ok]
        ab[self.band, self.edge] = 1.0                             # surface, bed and far sides: psi given
        rhs = np.zeros((nx, m))
        rhs[0], rhs[-1] = P[0] * s, P[-1] * s                      # far sides: uniform velocity over the depth
        rhs[:, 0] = P
        return solve_banded((self.band, self.band), ab, rhs.ravel(), overwrite_ab=True, overwrite_b=True, check_finite=False).reshape(nx, m)


_DEFAULT = {}


def _solve_around(eta, flux, h, xc, width, limits, sol):
    """The flow around xc: (x, surface, still depth, surface slope, psi) at the points of the solver, or None."""
    H0 = float(h(xc) + eta(xc))
    L = width * H0
    if limits is not None:
        L = min(L, xc - limits[0], limits[1] - xc)
    for _ in range(4):
        if not L > 1.0 * H0:                                       # too close to the shoreline or to the end of the data
            return None
        x = xc + L * sol.X
        e, d = eta(x), h(x)
        thin = d + e < 0.1 * H0
        if not thin.any():
            break
        L = 0.95 * float(np.abs(x[thin] - xc).min())               # end the domain before the water gets thin
    else:
        return None
    ex, exx, dx, dxx = eta(x, 1), eta(x, 2), h(x, 1), h(x, 2)
    return x, e, d, ex, sol.solve(e, ex, exx, d, dx, dxx, flux(x), L)


def crest_velocity(eta, flux, h, xc, width=4.0, limits=None, solver=None, profile=False):
    """Horizontal velocity at the surface at xc (the crest) of the irrotational flow with this surface and flux.

    eta, flux, h: splines (anything callable as f(x, derivative)) of the surface, the volume flux and the still depth.
    width: half width of the domain in units of the depth under the crest. limits: (x0, x1) it may not leave.
    profile: also return (z, u) under the crest."""
    sol = solver or _DEFAULT.setdefault('s', Solver())
    r = _solve_around(eta, flux, h, xc, width, limits, sol)
    if r is None:
        return (np.nan, None) if profile else np.nan
    _, e, d, _, psi = r
    i = sol.nx // 2
    us = sol.D @ psi[i] / (d[i] + e[i])
    if profile:
        return float(us[0]), (-d[i] + sol.s * (d[i] + e[i]), us)
    return float(us[0])


def surface_flow(eta, flux, h, xc, width=4.0, limits=None, solver=None):
    """The same flow along the surface around xc: dict of splines u, w and phi (surface potential, up to a constant)
    and the ends x0, x1 of the domain. None near the shoreline."""
    sol = solver or _DEFAULT.setdefault('s', Solver())
    r = _solve_around(eta, flux, h, xc, width, limits, sol)
    if r is None:
        return None
    x, e, d, ex, psi = r
    us = psi @ sol.D[0] / (d + e)
    ws = us * ex - flux(x, 1)                                      # kinematic condition: w = eta_t + u eta_x, eta_t = -P_x
    return dict(u=CubicSpline(x, us), w=CubicSpline(x, ws), phi=CubicSpline(x, us + ws * ex).antiderivative(), x0=x[0], x1=x[-1],
                u_crest=float(us[sol.nx // 2]))


def dynamic_misfit(t, flows, etas, fluxes, k, xc, reach):
    """Departure of the flow at output k from the exact dynamic surface condition, rms over xc +- reach (m2/s2).

    A potential flow has phi_t + (u^2 + w^2) / 2 + g eta = f(t) along the surface. The surface and the flux of a run
    already fix the flow (above), so this condition is not used to find it and measures how far the model's surface is
    from that of an exact potential flow. flows: results of surface_flow at the outputs t (None where there is none)."""
    j = np.arange(k - 2, k + 3)
    if j[0] < 0 or j[-1] >= len(flows) or any(flows[q] is None for q in j):
        return np.nan
    a, b = max(flows[q]['x0'] for q in j), min(flows[q]['x1'] for q in j)
    if xc - reach < a or xc + reach > b:
        return np.nan
    x = np.linspace(xc - reach, xc + reach, 81)
    s = np.asarray(t)[j] - t[k]
    w = np.linalg.solve(np.vander(s, 5, increasing=True).T, np.array([0.0, 1.0, 0.0, 0.0, 0.0]))    # weights of d/dt at output k
    phi = np.array([flows[q]['phi'](x) - flows[q]['phi'](x[0]) for q in j])
    u, v = flows[k]['u'](x), flows[k]['w'](x)
    r = w @ phi + v * fluxes[k](x, 1) + 0.5 * (u ** 2 + v ** 2) + 9.81 * etas[k](x)                # d(phi_s)/dt = phi_t + w eta_t
    return float(np.std(r))


def smooth_depth(x, depth, scale):
    """Spline of the still depth after smoothing over +-scale metres: the bed of a run is piecewise linear, and its
    kinks have no second derivative."""
    dx = float(np.median(np.diff(x)))
    n = max(1, int(round(scale / dx)))
    k = np.hanning(2 * n + 3)[1:-1]
    k /= k.sum()
    d = np.convolve(np.pad(np.asarray(depth, float), n, mode='edge'), k, mode='valid')
    return CubicSpline(x, d)


def _check(heights=(0.3, 0.5, 0.6, 0.65, 0.70, 0.717, 0.723)):
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fenton_steady as fs
    d, L = 3.0, 40.0
    print('exact steady waves, depth 3 m, wavelength 40 m: B from the surface and its flux, given at points DX apart')
    print('  H/d    B exact   continuous   DX 0.25 m   DX 0.5 m   DX 1 m   DX 1.5 m')
    for Hd in heights:
        wave = fs.solve(d, Hd * d, L, N=48, steps=60)
        xx = np.arange(-20.0, 20.0, 0.02)
        ee = wave.eta(xx, 0.0)
        zq, wq = np.polynomial.legendre.leggauss(24)
        P = np.zeros(xx.size)
        for zi, wi in zip(zq, wq):
            z = -d + 0.5 * (zi + 1) * (d + ee)
            P += 0.5 * wi * (d + ee) * wave.velocity(xx, z, np.zeros(xx.size))[0]
        out = []
        for DX in (0.02, 0.25, 0.5, 1.0, 1.5):
            r = []
            for shift in np.linspace(0, 1, 5, endpoint=False):     # the crest falls anywhere within a cell
                xs = np.arange(-19.5 + shift * DX, 19.5, DX) if DX > 0.02 else xx
                E = CubicSpline(xs, np.interp(xs, xx, ee))
                F = CubicSpline(xs, np.interp(xs, xx, P))
                g = np.linspace(-1.5 * DX, 1.5 * DX, 601)
                xc = float(g[np.argmax(E(g))])
                r.append(crest_velocity(E, F, CubicSpline(np.linspace(-30, 30, 7), np.full(7, d)), xc, width=5.0) / wave.c)
                if DX == 0.02:
                    break
            out.append(np.mean(r))
        print('  %.3f   %.3f     %s' % (Hd, wave.B, '       '.join('%.3f' % v for v in out)))


if __name__ == '__main__':
    _check()
