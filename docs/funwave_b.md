# B from FUNWAVE-TVD runs that saved only the surface

Ryan Schanta's FUNWAVE-TVD trials (one-dimensional runs over measured Duck profiles, 16,553 with output) store
the surface elevation, the wet mask and the breaking viscosity along the whole transect every 0.15 s. They do
not store the velocity (`U = F` in every file looked at). `pinn/funwave_b.py` rebuilds the model's velocity
from the surface and returns B = u/C for every crest. This note records the method, the checks, what two
runs show, what a random sample of 300 runs shows, and how the crests become test cases for the PINN. The
numbers were computed on 25 Dec 2026 from two of his files (`exp2/tri_00152`, `exp2/tri_00256`), from repeats
of those trials made with the public FUNWAVE-TVD source (github.com/fengyanshi/FUNWAVE-TVD, commit b4c322e,
serial build, single precision) and from the tables `funwave_b.py` wrote for the sample.

There are two values of B in this note. B with the **quadratic profile** takes the crest velocity from the
model's own velocity profile. B of the **irrotational flow** (`B_pot` in the tables) takes it from the potential
flow with the same surface and the same volume flux. The second one is the better estimate on steep crests, for
the reasons given in "Crest velocity without the profile". The tables of the 300 runs still hold the first one
only.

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

## Crest velocity without the profile

The surface and its volume flux fix the irrotational flow beneath them. In two dimensions the streamfunction
psi (u = psi_z, w = -psi_x) satisfies the Laplace equation, psi = 0 at the bed and psi = P(x) at the surface,
where P is the volume flux through the water column. The last condition is the kinematic surface condition in
integral form, because d(eta)/dt = -dP/dx. P is known for every stored run from the volume balance (step 1 of
the method), so the crest velocity follows from one linear problem, without the dynamic condition and without
an assumed profile. `crest_potential.py` solves it within four depths of the crest (Chebyshev points over the
depth, fourth-order differences along x, about 5 ms per crest).

Check on exact steady waves (depth 3 m, wavelength 40 m), with the surface and the flux given everywhere or only
at points DX apart, and FUNWAVE's quadratic profile on the same waves:

| H/d | exact B | irrotational, continuous | DX 0.25 m | DX 0.5 m | DX 1 m | quadratic, DX 0.05 m | DX 0.5 m | DX 1 m |
|---|---|---|---|---|---|---|---|---|
| 0.50 | 0.435 | 0.435 | 0.435 | 0.435 | 0.434 | 0.460 | 0.458 | 0.453 |
| 0.60 | 0.558 | 0.558 | 0.558 | 0.558 | 0.554 | 0.631 | 0.623 | 0.604 |
| 0.65 | 0.637 | 0.637 | 0.637 | 0.635 | 0.624 | 0.773 | 0.752 | 0.707 |
| 0.70 | 0.750 | 0.750 | 0.748 | 0.739 | 0.703 | 1.091 | 0.987 | 0.848 |
| 0.717 | 0.815 | 0.814 | 0.809 | 0.784 | 0.729 | 1.364 | 1.142 | 0.905 |
| 0.723 | 0.849 | 0.848 | 0.839 | 0.801 | 0.736 | 1.522 | 1.220 | 0.925 |

The irrotational value is right to 0.001 when the surface is known everywhere. A coarse grid makes it low,
because the crest is not resolved, whereas the quadratic profile overshoots and gets worse as the grid is refined.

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

**A second run and the irrotational value.** Trial 256 was repeated on a grid twice as fine. On the settings of
the stored run the finer grids fail. The model stops with a surface of thousands of metres after 355 s on DX/2
and after 21 s on DX/4, in both cases inside the wavemaker. The breaking viscosity is treated explicitly and the
time step takes no account of it. Inside the wavemaker the viscosity is H sqrt(g H), up to 120 m2/s here, and
nu dt/dx^2 reaches 6 to 7, ten times the stability limit of the scheme. The repeats of trial 256 on finer grids
therefore use a time step that also satisfies nu dt/dx^2 < 0.5 (`funwave/funwave_viscous_step.patch`). On the stored grid
the limit is exceeded as well, in a fifth of the outputs, but it does no harm. With the shorter step the
significant wave height changes by less than 1% and the skewness by 0.03 or less (compared at eleven positions
between x = 400 and 1100 m).

| | trial 152 | | | trial 256, first 700 s | |
|---|---|---|---|---|---|
| DX | 1.31 m (stored) | 0.65 m | 0.33 m | 1.31 m (stored) | 0.65 m |
| starts in more than 0.3 m of still water | 16 | 119 | 150 | 65 | 98 |
| wave height over DX at the start, median | 0.42 | 1.98 | 4.0 | 2.2 | 5.0 |
| wave height over depth at the start, median | 0.56 | 0.67 | 0.72 | 0.66 | 0.70 |
| B at the start, irrotational, median (quartiles) | 0.47 (0.37-0.51) | 0.53 (0.49-0.56) | 0.60 (0.50-0.67) | 0.54 (0.47-0.59) | 0.69 (0.60-0.75) |
| B at the start, quadratic profile, median | 0.46 | 0.65 | 0.77 | 0.67 | 0.93 |
| B at the start, depth-averaged, median | 0.45 | 0.35 | 0.36 | 0.35 | 0.38 |
| largest irrotational B at a start | 0.60 | 0.62 | 0.79 | 0.84 | 0.93 |

(`docs/grid_test.csv`.) In both runs B at the start rises as the grid is refined, with either crest velocity,
and it has not converged at five cells per wave height. The irrotational value rises about half as much. It stays
below 0.85 at 444 of these 448 starts. So part of the rise found with the quadratic profile was the profile, and
part is real: on a finer grid the crest gets sharper and higher before its front meets the model's breaking rule.

## A sample of 300 runs

`funwave_b.py --sample 300` was run on the stored set (seed 0): 71 runs of `exp2`, 74 of `junio` and 155 of
`junio2`, with Hs 0.22 to 4.54 m, Tp 4.1 to 16.0 s, DX 0.36 to 1.98 m and 161,519 followed crests.
`summarise_funwave_b.py` prints every number of this section from the two tables and draws the figure.

**The grid of the stored runs.** DX is one seventieth of the peak wavelength at the wavemaker (linear theory
with Tp and the depth there gives a ratio of 70.9 in the median, 67.9 to 74.7 for 98% of the runs). The number
of grid cells per significant wave height, Hs/DX, is therefore 70 times the offshore steepness. Its median is
0.73 (10-90% 0.38 to 1.76), and 204 of the 300 runs have less than one cell per wave height. Because the two are
tied, the sample alone cannot tell an effect of the grid from an effect of the wave steepness. The repeats on finer
grids can (section "The grid"). For the missing breaking of the next paragraph there is one such repeat so far,
trial 152. The inputs of ten runs without breaking are part of the export below, so that they can be repeated too.

**Half of the runs do not break away from the shoreline.** In 154 of the 300 runs the breaking viscosity
never starts on a followed crest. Crests are followed while the water is deeper than 0.3 m and the nearest
dry cell is more than five cells away.

| Hs / DX | runs | runs with no start | median share of crests on which it starts |
|---|---|---|---|
| below 0.5 | 76 | 65 (86%) | 0% |
| 0.5 to 0.75 | 78 | 60 (77%) | 0% |
| 0.75 to 1 | 50 | 23 (46%) | 0.2% |
| 1 to 1.5 | 54 | 6 (11%) | 4.7% |
| 1.5 to 2.5 | 34 | 0 | 13.8% |
| above 2.5 | 8 | 0 | 20.5% |

**B at the start** (quadratic profile). The viscosity starts on 7,534 crests (4.7%). Of these, 7,366 have a B in
more than 0.3 m of still water, from 145 runs. `funwave_b.py` now also writes the irrotational value, so a new
pass over the same 300 runs gives this section with the better crest velocity.

| velocity taken | B at the start, median (10-90%) |
|---|---|
| at z_alpha, the velocity FUNWAVE writes out | 0.34 (0.27 to 0.44) |
| depth-averaged | 0.36 (0.29 to 0.45) |
| projected to the surface at the crest | 0.55 (0.38 to 0.69) |

99.4% of the starts are below 0.85 (44 at or above, in 15 runs). The still-water depth at the start is 1.52 m
in the median (0.77 to 3.22) and the wave height there is 0.67 of the depth. B rises to the start: 0.38,
0.44 and 0.49 at 2, 1 and 0.5 s before it.

**B at the start follows the grid.**

| wave height at the start / DX | starts | B at the start: 25% | median | 75% | depth-averaged, median | starts below 0.85 |
|---|---|---|---|---|---|---|
| 0.2 to 0.5 | 424 | 0.375 | 0.418 | 0.502 | 0.402 | 99.5% |
| 0.5 to 0.75 | 981 | 0.378 | 0.455 | 0.514 | 0.419 | 99.9% |
| 0.75 to 1 | 993 | 0.394 | 0.477 | 0.522 | 0.395 | 100% |
| 1 to 1.5 | 2,146 | 0.474 | 0.544 | 0.576 | 0.353 | 100% |
| 1.5 to 2 | 1,578 | 0.585 | 0.614 | 0.643 | 0.342 | 99.9% |
| 2 to 3 | 1,043 | 0.646 | 0.684 | 0.722 | 0.343 | 99.6% |
| 3 to 4 | 161 | 0.742 | 0.771 | 0.809 | 0.352 | 88.8% |
| 4 to 6 | 31 | 0.833 | 0.863 | 0.895 | 0.380 | 41.9% |

The rank correlation of B at the start is 0.77 with the wave height over DX, -0.68 with DX over the depth
and -0.11 with DX alone. At equal depth a finer grid gives a larger B: for starts in 1.5 to 2.5 m of water the
median is 0.61 for DX below 0.9 m, 0.56 for 0.9 to 1.2 m, 0.54 for 1.2 to 1.4 m and 0.50 for 1.4 to 1.6 m
(0.52 for the 22 starts with a coarser grid).
The three grids of trial 152 fall on the same curve (wave height over DX 0.42, 1.98 and 4.0, B 0.46, 0.65 and
0.77 for the starts in more than 0.3 m of still water, `docs/grid_test.csv`).

![sample of 300 runs](funwave_b_sample.png)

Share of followed crests on which the breaking viscosity starts against the number of grid cells per
significant wave height, one point per run (a), and B at each start against the number of grid cells per wave
height there (b). Line and band are the median and the quartiles, the dotted line the median with the
depth-averaged velocity, the squares trial 152 on three grids. The labels use the words of the paper: a run
is a simulation, and the start of the breaking viscosity on a crest is its model onset.

**Ranking.** ROC areas for the crests on which the viscosity starts against those on which it never does:

| | ROC area |
|---|---|
| largest B up to the start | 0.970 |
| B 0.5, 1 and 2 s before the start | 0.942, 0.922, 0.891 |
| largest wave height over depth | 0.925 |
| FUNWAVE's own test value, d(eta)/dt over sqrt(g H) | 0.990 |
| largest B, among crests of the same wave height over depth | 0.83 |
| largest B, among crests of the same wave height over depth and the same DX over depth | 0.66 |

The last two rows use the crests whose largest B is in 0.5 m of still water or more (7,382 against 146,378)
and compare within bins 0.1 wide of the wave height over depth at that place. Most of the 0.97 says that large
waves break and small ones do not. The wave height over depth alone reaches 0.93.

**Crests that never break.** 174 of 153,873 reach B = 0.85. Of these, 143 do so in less than 0.5 m of still
water, at the edge of the swash. In deeper water 31 do.

**Runs that suit a test of the network.** Ten of the 300 runs have 30 starts or more with a median DX over
depth at the start of 0.35 or less: `exp2_tri_04454`, `junio2_tri_06107`, `junio2_tri_05525`, `exp2_tri_02688`,
`junio2_tri_03016`, `exp2_tri_00926`, `junio2_tri_08486`, `junio2_tri_09740`, `junio2_tri_04191` and
`junio2_tri_08782`. The script lists them with their numbers.

## The profile at steep crests

`funwave_profile_check.py` applies FUNWAVE's quadratic profile to exact steady waves (depth 3 m, wavelength
40 m). It takes the exact velocity at z_alpha, differentiates it on a grid DX and projects it to the crest.
This is a best case for the profile, because the model is given the exact flow at its own level.

| H/d | exact B | depth-averaged | profile, DX 0.05 m | DX 0.5 m | DX 1 m | largest d(eta)/dt over sqrt(g d) |
|---|---|---|---|---|---|---|
| 0.40 | 0.330 | 0.243 | 0.338 | 0.338 | 0.336 | 0.19 |
| 0.50 | 0.435 | 0.296 | 0.460 | 0.458 | 0.453 | 0.27 |
| 0.60 | 0.558 | 0.345 | 0.631 | 0.623 | 0.604 | 0.38 |
| 0.65 | 0.637 | 0.367 | 0.773 | 0.752 | 0.707 | 0.45 |
| 0.70 | 0.750 | 0.388 | 1.091 | 0.987 | 0.848 | 0.54 |
| 0.717 | 0.815 | 0.395 | 1.364 | 1.142 | 0.905 | 0.64 |
| 0.723 | 0.849 | 0.397 | 1.522 | 1.220 | 0.925 | 0.72 |

Up to H/d = 0.5 the profile is within 0.03 of the exact B and changes by 0.007 or less between DX 0.05 m and
1 m. Near the threshold it overshoots and depends strongly on the grid: 0.93 at DX 1 m and 1.52 at DX 0.05 m
for an exact B of 0.849. The surface velocity of the model at a steep crest is therefore not a measure of the
true crest velocity, on any grid. The depth-averaged velocity does not have this problem. On the grids that
resolve it, the model starts its breaking at a depth-averaged ratio of 0.34 to 0.36, the value this exact
wave has at H/d near 0.6, where its B is 0.56. The exact wave reaches the value of FUNWAVE's breaking test,
0.65, only at B near 0.82 (with the still-water depth in the square root).

## What the runs can and cannot support

- They cannot test whether B = 0.85 marks breaking. The label is the model's rule on the slope of the front, and
  B at that moment still changes with the grid.
- They do give surfaces whose velocity is known at every crest, for irregular waves over measured profiles. That
  is a known-answer test for the network on unsteady waves over a sloping bed, with the full surface and with
  lidar-like sampling.
- Repeats are exact and cheap (one to two minutes a run on one core, 4 to 17 times as long on a grid twice as fine),
  so a few runs can be repeated with the velocity written out, at any output rate and on finer grids.

## Test cases for the PINN

`funwave_export_pinn.py` cuts windows around single crests that end shortly after a reference time. From each run it
takes

- crests with a model onset, drawn at random (`onset`), up to the onset,
- for each of them a crest of the same run that never gets the breaking viscosity, with the same wave height over
  depth within 0.06 (`steep`), up to its largest height over depth,
- the crest with the largest B at its model onset (`sharp`).

The window is the one of the field runs at Duck, 40 m and up to 5 s in 3.5 m of water, scaled to the depth under the
crest (lengths with the depth, times with its square root), so it is 11.4 depths long for every crest. The file holds
the surface on the model's own cells and output times, the depth, the flux, and at every output the crest position, C
and the crest velocity of the irrotational flow, of the quadratic profile, at z_alpha and averaged over the depth. The
network gets the surface and the depth only. The irrotational value is the answer it should give, because it solves
for the same flow.

`run_funwave_waves.py` scales every crest to 3.5 m of water in the same way (Froude scaling, which leaves B
unchanged) and fits the PINN with the settings of the field runs, so the window, the scan rate, the gaps, the noise and
the tolerances mean the same as at Duck. It uses the full surface (every output, a point every 5 cm, no noise) and a
lidar-like sample of it (5.17 scans per second, clustered gaps that leave about 55% of the points, 5 mm of noise), and
compares u_c, C and B with the known values.

The finer repeats of trials 152 (DX 0.33 m) and 256 (DX 0.65 m), written out at 20 Hz, gave a first file of 32 crests
in 1.6 to 8.0 m of water with a known largest B of 0.20 to 0.79. At these crests the velocity at z_alpha rebuilt from
the surface agrees with the one the model wrote out to 0.008 m/s rms (median velocity 1.7 m/s).

**The model's surface is not that of an exact potential flow.** An irrotational flow satisfies
phi_t + (u^2 + w^2) / 2 + g eta = f(t) along its surface. The flow beneath a surface of the model is already fixed by the
surface and its flux, so this condition is a check and not an input. At the 32 crests it is missed by 0.6 to 5.5% of g H
in the last second before the reference time (median 2.6%, column `dyn`). For exact steady waves sampled in the same way
the misfit is 0.03% at B = 0.56 and 0.5% at B = 0.75. FUNWAVE-TVD solves approximate equations, and the network enforces
the exact condition with a tolerance of 0.1 m2/s2 (`--tol-dyn`). The misfit, scaled to 3.5 m of water, is 0.09 to 1.0
m2/s2. So the network and the model cannot agree exactly, least of all near the threshold. A solver of the exact
equations (the synthetic twin) does not have this limit. The output of the stored runs, every 0.15 s, is too coarse to
measure the misfit: the same two exact waves then return 1.1% and 5.3%.

First fits, with the lidar-like sample (one processor core, 17 min each), of two of the sharpest crests of the finer runs:

| crest | depth | known B over the record | rms error of B | largest B, network | known | median error of u_c | of C | of the depth-averaged velocity | residual of the fit |
|---|---|---|---|---|---|---|---|---|---|
| trial 152, 2817 | 2.75 m | 0.41 to 0.67 | 0.02 | 0.672 | 0.670 | +2.8% | -0.3% | -2.1% | 2.6 |
| trial 256, 702 | 7.95 m | 0.36 to 0.72 | 0.02 | 0.738 | 0.719 | +1.7% | +0.9% | -11.1% | 8.8 |

![finer grids and first fits](funwave_finer_grids.png)

B at the model onset on finer grids (a), and B(t) of the two crests, known and from the network (b).

The records end 0.15 and 0.24 s before the model onset, because C needs scans on both sides. The known B reaches 0.74 at
the onset of the first crest, so the last rise is not tested here. Two crests are not a result. The batch of all 32 with
`full`, `lidar`, `lidar10` and `lidar20` is.

The window has to be scaled to the depth. With 40 m at any depth, the crest in 7.95 m of water had a window of five depths,
the residual of its fit was 24.6 instead of 8.8, and the depth-averaged velocity came out 25% too low.

## Running it

```bash
python3 pinn/funwave_b.py /media/msnouri/Expansion/Ryan --sample 300 --jobs 4
python3 pinn/plot_funwave_b.py ~/funwave_B exp2_tri_00152 exp2_tri_00256
python3 pinn/summarise_funwave_b.py ~/funwave_B --grid-test docs/grid_test.csv

# test cases for the PINN: ten resolved runs, plus the inputs of ten runs without breaking for repeats
python3 pinn/funwave_export_pinn.py /media/msnouri/Expansion/Ryan              # writes ~/funwave_pinn
python pinn/run_funwave_waves.py funwave_waves.npz --outdir runs/funwave       # on the computer with the GPU
python pinn/plot_funwave_finer.py docs/grid_test.csv RESULT.json RESULT.json --out docs/funwave_finer_grids.png
```

The script reads one row of each NetCDF file and writes to `~/funwave_B` (never into the folder it reads):
`funwave_b_runs.csv`, one row per run, `funwave_b_waves.csv`, one row per followed crest, and
`<set>_tri_#####_crests.npz`, one row per crest and output time (about 4 MB per run; `--no-samples` leaves
these out). A run of 8,271 outputs by 645 columns takes
7 to 15 s on one core (10 to 101 s, median 21 s, for the 300 runs of the sample with four jobs on the external
drive). A second call skips the runs already in the table. Needs numpy, scipy and netCDF4.

`summarise_funwave_b.py` reads the two tables, prints the summary of the section "A sample of 300 runs",
writes it to `funwave_b_summary.txt` and draws `fig_funwave_sample.pdf` and `.png` in the same folder. It
needs numpy and scipy, and matplotlib for the figure (`--no-figure` leaves it out).

Columns of the table: `breaks` (viscosity on the front at some output), `born_breaking` (within 1 s of the
first sighting), `B_max` with its time, place, depth and wave height (up to the start for waves that break),
`rate_max` (largest d(eta)/dt over sqrt(g H) on the front), the values at the start (`*_onset`), B at 0.5, 1
and 2 s before the start, and the run's Hs, Tp and DX.

## Limits

- B here is the model's B. The quadratic profile is trusted for long waves. On steep fronts a few cells
  wide in several metres of water it is evaluated far outside its range, so the depth-averaged ratio is
  given as well.
- The label is the model's rule, not an observation of breaking, and it moves with the grid.
- The sample is 300 of 16,553 runs. Shares of runs are known to a few percent (154 of 300 is 51%, with a 95%
  interval of 46 to 57%).
- Crests within five cells of a dry cell or in less than 0.3 m of water are left out, so the swash is not
  covered.
