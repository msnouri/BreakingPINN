# BreakingPINN

A physics-informed neural network for predicting which waves will break. This project reconstructs the
crest kinematics of individual waves from surface observations and tests whether the breaking criterion
**B = u_c / C ≈ 0.85** can tell breaking from non-breaking waves. It uses three kinds of data: field lidar,
a synthetic twin with known B, and phase-resolving model output.

For each wave, a potential-flow physics-informed neural network (PINN) reconstructs the free surface
η(x, t) and the velocity potential φ(x, z, t) along a cross-shore line, from the measured surface and bed.
The fluid velocity at the crest, u_c, and the crest speed, C, then give B(t) up to breaking. The field
data are the Duck, NC 2016 lidar and infrared observations of Carini et al. (CC BY,
[hdl.handle.net/1773/46586](http://hdl.handle.net/1773/46586)).

**Status.** On the field data from a single lidar line, B did not separate 165 breakers from 165 steep
non-breaking waves (ROC area 0.46). The reconstruction compresses B near the threshold, and what it resolves
is wave steepness. The synthetic twin and model data parts, which locate where the signal is lost, are in
progress. Work in progress, part of a journal paper in preparation (M. Nouri, University of Delaware).

## Method in brief

- **Equations.** Laplace equation in −h(x) < z < η; nonlinear kinematic and dynamic conditions at
  z = η; no flow through the bed. Two-dimensional, irrotational, inviscid flow.
- **Networks.** Separate tanh MLPs for η(x, t) and φ(x, z, t), with random Fourier features whose
  spread is set per input axis (none in z for φ).
- **Loss.** Each residual is divided by an acceptable error (1 cm for the surface, 2 cm/s for the
  kinematic condition, and so on), so a normalized term of order one means "satisfied to tolerance".
- **Data.** Only real lidar returns are used. Points the gridding filled across gaps are detected
  and dropped (`matlab/carini_gap_study.m`).
- **Training.** (1) η on the data; (2) φ on the physics with η frozen; (3) both together; (4) L-BFGS
  in several rounds, each on a freshly drawn batch.
- **Why stage 4 matters.** Without it the velocity field keeps a spurious uniform current that biases
  B low by 6–11 %. With a single fixed batch, L-BFGS overfits the collocation points.
- **Crest kinematics.** The crest is the highest point of η near the tracked crest. u_c = φ_x there.
  C comes from a straight-line fit to seven consecutive crest positions. Scans near the ends of the
  window, or with a one-sided fit, are flagged.

## Steady-wave benchmark

Against exact steady waves of finite height (Fenton 1988), sampled like the lidar (40-m window,
5-cm grid, 5.17 Hz, 0.3 T, 5 mm noise), B is within 0.001–0.004 of the exact value. This holds for
54–100 % coverage, H/d up to 0.58, and a 10-cm depth error. Details are in `docs/bench_results.md`.

![benchmark](docs/bench_steady.png)

## Model data (FUNWAVE-TVD)

The third data set is a large set of one-dimensional FUNWAVE-TVD runs over measured Duck profiles (R. Schanta).
The runs store the surface along the whole transect but no velocity. `pinn/funwave_b.py` rebuilds the model's
velocity from the surface alone, using the fact that the model conserves volume exactly and its own relation
between flux and velocity, follows every crest and returns B. Against repeats of two trials run with velocity
output, B at the crests is within 0.002 (moderate waves) and 0.013 (very energetic waves) rms of the value from
the model's own velocity. Method, checks and results are in `docs/funwave_b.md`.

In a random sample of 300 runs, half have no breaking away from the shoreline, nearly all of them with less
than one grid cell per wave height. Where the model does start its breaking, B is well below 0.85, and it
still rises when a run is repeated on a finer grid. The model's breaking is a rule on the slope of the front,
so these runs cannot test the criterion. They serve as a known-answer test for the network, because the surface
and its volume flux fix the velocity beneath every crest.

```bash
python3 pinn/funwave_b.py /path/to/runs --sample 300 --jobs 4     # tables of runs and waves + one file of crests per run
python3 pinn/plot_funwave_b.py ~/funwave_B exp2_tri_00152 exp2_tri_00256
python3 pinn/summarise_funwave_b.py ~/funwave_B --grid-test docs/grid_test.csv   # summary and figure of the set
python3 pinn/funwave_export_pinn.py /path/to/runs                 # single crests with known velocity, for the PINN
python pinn/run_funwave_waves.py funwave_waves.npz --outdir runs/funwave   # fit them and compare (GPU)
```

## Layout

| Path | Contents |
|---|---|
| `pinn/pinn_potential.py` | The PINN (PyTorch): `Config`, `fit(...)`, `crest_kinematics(...)` |
| `pinn/run_field_wave.py` | One Duck wave → B(t), B_max, lead time before onset, JSON + figure |
| `pinn/run_batch.py` | Many waves (breakers or non-breaking controls), resumable, writes `summary.csv` |
| `pinn/carini_pinn_load.py` | Reader for the MATLAB export |
| `pinn/fenton_steady.py` | Exact steady waves (Fourier approximation) for the benchmark |
| `pinn/bench_steady.py`, `collect_results.py`, `plot_bench.py` | Steady-wave benchmark and its table and figure |
| `pinn/bench_high.sh` | Benchmark near the threshold: steady waves with B = 0.75–0.88 |
| `pinn/plot_breakers.py`, `pinn/figstyle.py` | Field-results figure; common LaTeX figure style |
| `pinn/plot_overview.py` | Diagram of the approach: three kinds of data, one reconstruction, two tests |
| `pinn/funwave_b.py`, `plot_funwave_b.py` | B at every crest of FUNWAVE-TVD runs that saved only the surface; figure |
| `pinn/summarise_funwave_b.py` | Summary and figure of a set of runs analysed with `funwave_b.py` |
| `pinn/crest_potential.py` | Crest velocity of the irrotational flow with a given surface and volume flux |
| `pinn/funwave_export_pinn.py`, `run_funwave_waves.py` | FUNWAVE crests with known velocity as test cases for the PINN; the fits and their comparison |
| `pinn/plot_funwave_finer.py` | Figure of the finer grids and of single crests, known against reconstructed |
| `pinn/funwave_repeat.py`, `funwave/` | Repeats of stored FUNWAVE runs, on the same or a finer grid, with the velocity written out; two small patches of the model |
| `pinn/inspect_funwave_data.py`, `inspect_funwave_nc.py`, `funwave_extract_sample.py` | Inventory of a folder of FUNWAVE runs, NetCDF headers, small samples |
| `pinn/funwave_profile_check.py` | FUNWAVE's quadratic velocity profile applied to exact steady waves |
| `matlab/carini_wave_inventory.m` | Inventory of the waves, breaker classes and records before onset |
| `matlab/carini_export_pinn.m` | Export of the per-wave profiles, depths and crest tracks for the PINN |
| `matlab/carini_gap_study.m` | Lidar return pattern near the crests; mask of gap-filled points |

## Requirements

Python ≥ 3.8 with PyTorch ≥ 1.10, numpy, scipy and matplotlib. The MATLAB scripts need only base
MATLAB.

The same code runs on an NVIDIA GPU, an AMD GPU or the CPU. PyTorch's ROCm builds expose AMD GPUs
through the `torch.cuda` interface, so the log prints `device cuda` on either vendor. Only the
installation differs; choose the wheel for your platform at https://pytorch.org/get-started/locally/:

```bash
pip install numpy scipy matplotlib
pip install torch --index-url https://download.pytorch.org/whl/rocmX.Y   # AMD GPU (ROCm X.Y)
pip install torch --index-url https://download.pytorch.org/whl/cuXYZ     # NVIDIA GPU (CUDA X.Y.Z)
pip install torch                                                        # CPU only (slow)
```

Check which backend is active:
```bash
python -c "import torch; print(torch.__version__, 'HIP', torch.version.hip, 'CUDA', torch.version.cuda, torch.cuda.is_available())"
```
On ROCm, the warning `amdgpu.ids: No such file or directory` is harmless.

## Usage

1. Download `lidarIR_sharedData.mat` (and the example record) from the dataset above.
2. In MATLAB, run `carini_wave_inventory.m`, `carini_export_pinn.m` and `carini_gap_study.m`. Together
   they produce `carini_pinn_input.mat` and `carini_pinn_mask.mat`. Keep the two files in one folder.
3. Then, in Python:

```bash
cd pinn
python bench_steady.py --H 1.5 --window 0.3 --gaps 1                    # check the install
python run_field_wave.py ../carini_pinn_input.mat --best plunging        # one wave
python run_batch.py ../carini_pinn_input.mat --set breakers              # all retained breakers
python run_batch.py ../carini_pinn_input.mat --set controls              # steepest non-breaking waves
python run_batch.py ../carini_pinn_input.mat --set breakers --summary-only
```

Each field wave takes about 2.5 min on one GPU. The data and the results are not part of the
repository.

## Status and limitations

- Until 18 Dec 2026, `run_field_wave.py` left the lidar surface in its own datum (NAVD88), while the
  depth of the dataset is measured from the mean water level of each 5-min record. The bed was
  therefore 0.2–0.7 m too low in every field reconstruction. That level is now subtracted from the
  surface (`--swl record`, the default). `--swl none` reproduces the earlier runs, and
  `compare_runs.py` compares two sets of results wave by wave.
- The field results are preliminary. Measured along the transect, B peaks about 0.15–0.2 T before the
  visible onset, below 0.85, in the first waves analysed. The correction for wave obliquity
  (B_transect = B cos²θ) is not yet applied.
- A single-valued η(x, t) cannot follow an overturning front. It can also miss a short, steep front
  that forms ahead of a broad spilling crest. A quality flag for this is planned.
- Potential flow carries only a depth-uniform current, not the sheared undertow of the surf zone.

## License

Code: MIT (see `LICENSE`). Data: Carini et al., CC BY. Cite the dataset if you use it.
