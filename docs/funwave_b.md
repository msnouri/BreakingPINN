# B from FUNWAVE-TVD runs that saved only the surface

Ryan Schanta's FUNWAVE-TVD trials (one-dimensional runs over measured Duck profiles, 16,553 with output) store
the surface elevation, the wet mask and the breaking viscosity along the whole transect every 0.15 s. They do
not store the velocity (`U = F` in every file looked at). `pinn/funwave_b.py` rebuilds the model's velocity
from the surface and returns B = u/C for every crest. This note records the method, the checks and what two
runs show. All numbers below were computed on 25 Dec 2026 from two of his files (`exp2/tri_00152`,
`exp2/tri_00256`) and from repeats of those trials made with the public FUNWAVE-TVD source
(github.com/fengyanshi/FUNWAVE-TVD, commit b4c322e, serial build, single precision).

## Method

1. **Flux from the volume balance.** FUNWAVE-TVD advances the surface in flux form,
   d(eta_i)/dt = -(P_{i+1} - P_i)/dx, and landward of the wavemaker nothing else changes eta
   (`etauv_solver.F`; the mass source of the internal wavemaker is zero beyond Xc_WK + Delta_WK L_p/2,
   `wavemaker.F`; both faces of a dry cell carry no flux, `bc.F`; the far end is a wall). The flux through a
   face is therefore the rate of change of the volume landward of it. That volume is the sum of eta dx over
   all cells to the wall, wet or dry. It is summed in double precision and differentiated with a cubic
   spline through the true output times (`t_FW`).
2. **Velocity from the flux.** The model builds the flux from u_alpha, its velocity at
   z_alpha = -0.531 h + 0.469 eta. At cell centres the flux is max(H, MinDepth) u + H U4, with
   U4 = c1 u_xx + c2 (D u)_xx the depth-averaged dispersive velocity (`dispersion.F`). It is carried to the
   faces by a fourth-order MUSCL-TVD reconstruction and an HLL flux (`fluxes.F`). A first estimate of
   u_alpha inverts the linear part of this relation, a tridiagonal system. Two correction passes then make
   the model's own flux formula, written out in Python (`funwave_face_flux`), return the flux of step 1.
3. **Velocity at the surface.** u(z) = u_alpha + (z_alpha - z)(D u)_xx + (z_alpha^2 - z^2) u_xx / 2
   (Shi et al., 2012, Eq. 3), evaluated at z = eta, with the same second differences the model uses.
4. **Crests.** Local maxima of eta along x at every output, with some prominence (0.1 Hs, at least 5 cm),
   located to a fraction of a cell with a parabola. Maxima of successive outputs are joined into waves
   (nearest to the predicted position, within the larger of 2.5 cells and 1.5 m plus half the distance
   travelled).
   The crest speed C is the slope of a straight line through nine successive positions (about 1.2 s).
   B is the surface velocity at the crest over C. B is kept only where C is 0.5 to 1.5 times
   sqrt(g H), the water is deeper than 0.3 m and the nearest dry cell is more than five cells away.
   The same ratio with u_alpha and with the depth-averaged velocity is kept as well.
5. **Breaking.** The model's rule is eddy viscosity on the front face (Kennedy et al., 2000). It starts in
   a cell when d(eta)/dt reaches Cbrk1 sqrt(g H) and stays on for a short time while d(eta)/dt exceeds
   Cbrk2 sqrt(g H) (`breaker.F`; Cbrk1 = 0.65 and Cbrk2 = 0.35 in the files). A crest counts as breaking at
   an output when the stored viscosity `nubrk` is above zero anywhere between the crest and the trough
   ahead of it. The start is the first such output of a wave.

## Checks

**The trials can be repeated exactly.** The files hold the full input of each trial as attributes, the depth
and the wavemaker components. A repeat of trial 152 from them gave the same first output times to the last
digit and the same surface to 5 x 10^-7 m rms over the first 100 s. The two runs then drift apart slowly as
rounding differences grow (4.5 mm rms after 800 s, correlation 0.9999). Trial 256, where far more breaks, agreed to 1 x 10^-6 m over
the first 50 s and to 0.03 m rms later (correlation 0.9994). A repeat takes 76 to 134 s on one core.

**Flux.** The flux from the volume balance was compared with the model's flux formula applied to the eta
and u written by the repeat.

| | deep | middle | shallow |
|---|---|---|---|
| trial 152 | 0.11% (deeper than 3 m) | 0.25% (1.5 to 3 m) | 0.36% (0.5 to 1.5 m) |
| trial 256 | 0.22% (deeper than 4 m) | 0.34% (2 to 4 m) | 0.36% (0.5 to 2 m) |

The differences sit on the steepest fronts, where 0.15 s between outputs is coarse.

**Velocity and B at the crests.** Rebuilt from the surface alone, against the same quantity from the u, Ax
and Bx written by the repeat, with the same crests and the same C.

| | crests | error of B, surface | at z_alpha | depth-averaged | u_alpha (m/s) | surface velocity (m/s) |
|---|---|---|---|---|---|---|
| trial 152 (Hs 1.29 m) | 93,908 | rms 0.0017, 99% 0.007, largest 0.04 | rms 0.0004 | rms 0.0006 | rms 0.0016 | rms 0.008 |
| trial 256 (Hs 4.25 m) | 83,503 | rms 0.013, 99% 0.06, largest 0.20 | rms 0.0008 | rms 0.0014 | rms 0.0035 | rms 0.097 |

For the 7,096 crests of trial 256 with the viscosity on, the rms error of the surface B is 0.034. The
surface value is the weak one because the profile takes second differences of u_alpha, which multiply
grid-scale error. The way the value at the crest is read (nearest cell, linear, parabola) changes B by about
0.02 rms on steep crests, more than the error of the rebuilt velocity.

![velocity check](funwave_velocity_check.png)

Surface velocity at the crest rebuilt from eta alone against the model's own (a), and the distribution of
the error of B (b), for the repeats of trials 152 and 256.

**A wave of known speed.** A hump of permanent form moving at a set speed over a flat bed, sampled like the
runs (exact cell averages, single precision, the output times of trial 152), returned the crest speed
within 0.02% in the median, with nine values in ten within 0.7%.

## Things in the source that matter here

- `init.F` sets `Beta_2 = (1/5)**2 = 0.04`, and `dispersion.F` multiplies the surface-dependent parts of
  the dispersive terms by it. With 0.04 the flux formula matches the flux found from the surface to 0.12%.
  With 1 the mismatch is 0.70%. The dispersion of these runs is therefore close to the weakly nonlinear
  form.
- With `VISCOSITY_BREAKING = T` the dispersive terms stay on everywhere (`MASK9 = 1`, `masks.F`).
- For the time-series wavemaker the breaking duration `T_brk` is the period of the last wave component in
  the file (2.01 s in trial 152), and the breaking age advances at each of the three Runge-Kutta stages.
  Once a cell has broken, the viscosity there restarts only when d(eta)/dt reaches Cbrk1 sqrt(g H) again.
- Inside the wavemaker, |x - Xc_WK| < Delta_WK L_p/2, another rule sets the viscosity
  (`WAVEMAKER_Cbrk`, default 1). The largest `nubrk` values of trial 256 are there. That zone is not used.
- `roller` and `U_undertow` are written only while a cell is breaking and keep their last value afterwards.
- Dry cells keep eta = -MinDepth - depth from the start (`init.F`), or the value they had when they dried.

## Two runs

| | trial 152 (Hs 1.29 m, Tp 10.8 s) | trial 256 (Hs 4.25 m, Tp 10.8 s) |
|---|---|---|
| waves followed for 3 s or more | 499 | 342 |
| viscosity starts while followed | 19 | 119 (6 more already breaking when first seen) |
| never | 480 | 217 |
| still-water depth at the start, median (10-90%) | 1.05 m (0.92-1.16) | 4.72 m (2.46-7.33) |
| wave height over depth at the start, median | 0.57 | 0.66 |
| B at the start, surface, median (10-90%) | 0.46 (0.33-0.53) | 0.66 (0.43-0.83) |
| share of starts with B below 0.85 | 100% | 92% |
| B at the start, depth-averaged, median | 0.45 | 0.35 |
| B 0.5, 1 and 2 s before the start, median | 0.42, 0.38, 0.31 | 0.64, 0.59, 0.53 |
| largest B of the waves that never break, median (max) | 0.13 (0.73) | 0.23 (0.83) |
| ROC area, largest B up to the start against largest B of the others | 0.94 | 0.96 |
| ROC area with B 0.5, 1 and 2 s before the start | 0.89, 0.86, 0.83 | 0.91, 0.89, 0.84 |

A "wave" here is a crest followed without interruption, for 18 to 22 s in the median. Offshore the crests of
an irregular sea form and vanish as the components pass through each other, so one wave of the wavemaker can
appear as several rows.

![B in two runs](funwave_b_two_runs.png)

B at every crest of the two runs against the still-water depth. Plus signs are crests with the breaking
viscosity on the front face, diamonds the first such output of each wave.

B rises steadily toward the start of the model's breaking and ranks the waves well. The value at the start
is not 0.85. It differs between the two runs, and it depends on depth and on the grid (next section). The
model's breaking is a threshold on d(eta)/dt, which for a wave of nearly steady form is the front slope
times the speed, so B and the rule that defines the label measure related things.

## The grid

Trial 152 was repeated on finer grids with everything else unchanged (depth interpolated linearly).

| | DX 1.31 m (as run) | DX 0.65 m | DX 0.33 m |
|---|---|---|---|
| Hs at x = 500 m (depth 7.7 m) | 1.25 m | 1.33 m | 1.35 m |
| Hs at x = 1000 m (depth 4.6 m) | 1.16 m | 1.31 m | 1.37 m |
| Hs over depth at x = 1075 m (depth 1.5 m) | 0.79 | 0.88 | 0.90 |
| depth where the breaking viscosity first acts | 0.73 m | 2.76 m | 2.84 m |
| share of time with the viscosity on, depth 1 to 3 m | 0% | 0.74% | 1.24% |
| waves on which the viscosity starts | 19 | 120 | 159 |
| still-water depth at the start, median | 1.05 m | 1.90 m | 1.86 m |
| B at the start, surface, median (10-90%) | 0.46 (0.33-0.53) | 0.65 (0.42-0.71) | 0.76 (0.42-0.94) |
| B at the start, depth-averaged, median | 0.45 | 0.35 | 0.36 |
| share of starts with B below 0.85 | 100% | 100% | 73% |
| ROC area, largest B up to the start | 0.943 | 0.998 | 0.993 |

![three grids](funwave_grid_trial152.png)

Bed level (a), significant wave height (b) and share of time with the breaking viscosity on (c) over the last
190 m of trial 152 on the three grids.

On the grid of the stored run the waves of this trial are 15% lower before the bar than on the finest grid
(1.16 m against 1.37 m at x = 1000 m). Their fronts do not reach the model's breaking test until the depth is
0.73 m, so the viscosity acts only at the shoreline. On the two finer grids it starts near 2.8 m of water,
and the place where it starts agrees between them. The surface B at the start rises with resolution, 0.46,
0.65 and 0.76, and has not converged. The depth-averaged ratio has (0.35 and 0.36).

DX over the depth at which the waves start to break on the fine grids (1.9 m) is 0.69, 0.34 and 0.17. Trial
256 breaks in 4.7 m of water on the stored grid, where the same DX is 0.28 of the depth, and its B at the
start, 0.66, matches the middle grid of trial 152. The stored runs therefore resolve the breaking of the
large waves better than that of the moderate ones. B at the start is still rising at a DX of 0.17 of the
breaking depth, so a test of B near 0.85 needs a finer grid than that.

## Running it

```bash
python3 pinn/funwave_b.py /media/msnouri/Expansion/Ryan --sample 300 --jobs 4
python3 pinn/plot_funwave_b.py ~/funwave_B exp2_tri_00152 exp2_tri_00256
```

The script reads one row of each NetCDF file and writes to `~/funwave_B` (never into the folder it reads):
`funwave_b_waves.csv`, one row per followed crest, and `<set>_tri_#####_crests.npz`, one row per crest and
output time (about 4 MB per run; `--no-samples` leaves these out). A run of 8,271 outputs by 645 columns takes
7 to 15 s on one core. A second call skips the runs already in the table. Needs numpy, scipy and netCDF4.

Columns of the table: `breaks` (viscosity on the front at some output), `born_breaking` (within 1 s of the
first sighting), `B_max` with its time, place, depth and wave height (up to the start for waves that break),
`rate_max` (largest d(eta)/dt over sqrt(g H) on the front), the values at the start (`*_onset`), B at 0.5, 1
and 2 s before the start, and the run's Hs, Tp and DX.

## Limits

- B here is the model's B. The quadratic profile is trusted for long waves. On steep fronts a few cells
  wide in several metres of water it is evaluated far outside its range, so the depth-averaged ratio is
  given as well.
- The label is the model's rule, not an observation of breaking, and it moves with the grid.
- Crests within five cells of a dry cell or in less than 0.3 m of water are left out, so the swash is not
  covered.
