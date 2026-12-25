# Changes to FUNWAVE-TVD for the repeats

Two small patches for the public source (github.com/fengyanshi/FUNWAVE-TVD, commit b4c322e).

- `funwave_one_row.patch` changes the output routine of the serial build. The middle row of every field is appended
  to one file per field as 4-byte reals (`eta.bin`, `u.bin`, ...). `pinn/funwave_repeat.py` reads these files.
- `funwave_viscous_step.patch` makes the time step respect the explicit viscous term of the breaking scheme
  (nu dt/dx^2 < 0.5). Without it, energetic runs on grids finer than the stored ones fail inside the wavemaker,
  where the viscosity is H sqrt(g H).

```bash
git clone https://github.com/fengyanshi/FUNWAVE-TVD && cd FUNWAVE-TVD && git checkout b4c322e
git apply ../BreakingPINN/funwave/funwave_one_row.patch
git apply ../BreakingPINN/funwave/funwave_viscous_step.patch      # only for finer grids
# in the Makefile: COMPILER = gnu, PARALLEL = false, PRECISION = single, FLAG_1 = -DAB_OUTPUT
make
```
