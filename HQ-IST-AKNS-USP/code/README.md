# Computation modules

Run the root `run.py` file for normal use.

- `hq_ist/cli.py`: task selection and computation dispatch.
- `hq_ist/paths.py`: separate saved-input and new-output locations.
- `hq_ist/io.py`: JSON/checkpoint helpers and numerical utilities.
- `hq_ist/numerics/`: exact benchmark fields, spatial circuits, discrete
  spectra, Gauss GLM systems, QSP phases, and QSVT circuits.
- `hq_ist/experiments/`: reflectionless fields, endpoint circuit evaluation,
  radiation fields, FPS references, and scattering convergence.

Plotting and table-export modules have been removed. Computational arrays and
metadata remain in NPZ, JSON, and JSONL formats.
