"""How well does a Boussinesq-type quadratic velocity profile give the fluid velocity at the crest?

FUNWAVE-TVD carries the horizontal velocity u_alpha at the level z_alpha = -0.53 h + 0.47 eta, that
is, 0.53 (h + eta) below the surface, and assumes (Shi et al., 2012), in one horizontal dimension,

    u(z) = u_alpha + (z_alpha - z) (h u_alpha)_xx + (z_alpha^2 - z^2) (u_alpha)_xx / 2.

This script applies that formula to exact steady waves over a flat bed (fenton_steady.py). It takes
the exact velocity at z_alpha, differentiates it along x on a grid of spacing dx, projects it to the
crest and compares B = u_crest / c with the exact value. This is a best case for the profile: the
model is given the exact flow at its own level, whereas its own waves differ from the exact ones.

It also prints the largest eta_t / sqrt(g d) of each wave. FUNWAVE starts its eddy-viscosity
breaking (Kennedy et al., 2000) where eta_t exceeds Cbrk1 sqrt(g h), with Cbrk1 = 0.65 by default.

    python funwave_profile_check.py                       # depth 3 m, wavelength 40 m (the benchmark)
    python funwave_profile_check.py --d 2.5 --L 50 --dx 0.05 0.5 1.0
"""
import argparse

import numpy as np

import fenton_steady as fs

G = 9.81
ZETA, BETA = -0.53, 0.47              # z_alpha = ZETA h + BETA eta (Kennedy et al., 2001; Shi et al., 2012)


def crest_projection(wave, d, dx):
    """(depth-averaged u / c under the crest, B from the quadratic profile), with x-derivatives on a grid dx."""
    x = np.array([-dx, 0.0, dx])
    eta = wave.eta(x, 0.0)
    za = ZETA * d + BETA * eta
    ua = np.array([wave.velocity(xi, zi, 0.0)[0] for xi, zi in zip(x, za)]).ravel()
    z = np.linspace(-d, eta[1], 801)
    u = wave.velocity(np.zeros(z.size), z, np.zeros(z.size))[0]
    ubar = float(np.sum(0.5 * (u[1:] + u[:-1]) * np.diff(z))) / (d + eta[1])
    uxx = (ua[0] - 2 * ua[1] + ua[2]) / dx ** 2
    # flat bed: (z_alpha - z) h u_xx + (z_alpha^2 - z^2) u_xx / 2 = ((z_alpha + h)^2 - (z + h)^2) u_xx / 2
    u_crest = ua[1] + 0.5 * ((za[1] + d) ** 2 - (eta[1] + d) ** 2) * uxx
    return ubar / wave.c, u_crest / wave.c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--d', type=float, default=3.0, help='depth (m)')
    ap.add_argument('--L', type=float, default=40.0, help='wavelength (m)')
    ap.add_argument('--Hd', type=float, nargs='+', default=[0.40, 0.50, 0.60, 0.65, 0.70, 0.717, 0.723],
                    help='wave heights as fractions of the depth')
    ap.add_argument('--dx', type=float, nargs='+', default=[0.05, 0.5, 1.0], help='grid spacings (m)')
    a = ap.parse_args()

    print(f"exact steady waves, depth {a.d:g} m, wavelength {a.L:g} m (k d = {2 * np.pi * a.d / a.L:.2f})")
    head = f"{'H/d':>6s} {'crest/d':>8s} {'B exact':>8s} {'depth avg':>10s}"
    head += ''.join(f"{'B quad, dx ' + format(dx, 'g') + ' m':>20s}" for dx in a.dx) + f"{'max eta_t/sqrt(gd)':>20s}"
    print(head)
    for Hd in a.Hd:
        w = fs.solve(a.d, Hd * a.d, a.L, N=48, steps=60)
        xs = np.linspace(0, a.L / 2, 4001)
        slope = np.max(np.abs(np.gradient(w.eta(xs, 0.0), xs)))
        proj = [crest_projection(w, a.d, dx) for dx in a.dx]
        line = f"{Hd:6.3f} {w.eta(0, 0) / a.d:8.3f} {w.B:8.3f} {proj[0][0]:10.3f}"
        line += ''.join(f"{p[1]:20.3f}" for p in proj) + f"{w.c * slope / np.sqrt(G * a.d):20.3f}"
        print(line, flush=True)


if __name__ == '__main__':
    main()
