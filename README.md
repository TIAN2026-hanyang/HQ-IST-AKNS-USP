# HQ-IST-AKNS-USP

This repository contains the computation code for hybrid quantum
inverse-scattering experiments for the focusing nonlinear Schrödinger (NLS)
and real modified Korteweg-de Vries (mKdV) equations:

$$
i q_t = q_{xx} + 2|q|^2q,
\qquad
q_t + 6q^2q_x + q_{xxx} = 0.
$$

The implementation combines quantum-circuit direct scattering and spectral
time evolution with Gauss–Legendre discretization of the
Gelfand–Levitan–Marchenko (GLM) equation and a quantum singular value
transformation (QSVT) inverse solver. Classical discrete-spectrum methods,
preconditioning, and matched-system LU solutions are also included.

The retained paper experiments comprise four reflectionless soliton cases
and three real-mKdV cases with nonzero reflection. The command-line workflows
recompute these experiments from their frozen numerical inputs and fitted
phase parameters.

The notation used below is:

- `q(x,t)`: reconstructed physical field.
- `k`: real Zakharov–Shabat spectral parameter.
- `a(k), b(k)`: continuous scattering coefficients; `R(k) = b(k)/a(k)`.
- `k_j, C_j`: discrete eigenvalues and norming constants.
- `A z = h`: original discretized GLM system.
- `B y = g`: prepared system supplied to both QSVT and the LU comparison.
- `N_s`: number of spatial segments in the direct-scattering circuit.
- `N_k`: number of real spectral samples.
- `d`: QSVT polynomial degree, distinct from the quadrature node count.

This is a computation-only release. Plotting and manuscript-table export code
have been removed. Computations save numerical arrays, metadata, and restart
records in NPZ, JSON, and JSONL formats.

## Quick Start

Use Python 3.10 or later and install the dependencies:

```bash
python -m pip install -r requirements.txt
python run.py --help
```

The dependencies are Qiskit, NumPy, and SciPy. Qiskit Statevector is used
directly; Qiskit Aer is not required.

Before running a paper experiment, provide the saved input datasets and set
their location in `config/project.json`. For example, separate saved inputs
from new computation outputs:

```json
{
  "input_results": "data/saved_results",
  "output_results": "results"
}
```

Update these two entries in the supplied configuration and retain its `layout`
mapping. Relative paths are resolved from the project root.

Then edit the settings at the top of `run.py` and run that file:

```python
TASK = "status"
CASE = "all"
DRY_RUN = False
```

```bash
python run.py
```

The default `status` task checks the environment and saved field locations.
It does not run a demonstration or start an experiment. Missing datasets are
reported explicitly.

To recompute one reflectionless case, use:

```python
TASK = "solitons"
CASE = "NLS_single"
DRY_RUN = False
```

Equivalent command-line commands are available:

```bash
python run.py solitons --case NLS_single
python run.py radiation --case mkdv_A1p2
python run.py pde --case mkdv_A1p2
python run.py all --dry-run
```

| Task | Operation |
|---|---|
| `status` | Inspect dependencies, saved fields, and input/output locations. |
| `scattering` | Recompute the Lie/Strang direct-scattering convergence experiments. |
| `solitons` | Recompute the four reflectionless spacetime fields. |
| `endpoints` | Evaluate initial and final reflectionless fields with explicit Qiskit inverse circuits at every output point. |
| `radiation` | Recompute the three radiation QSVT/LU cases and attach saved unified FPS references. |
| `pde` | Recompute the three unified-grid classical reference solutions and synchronize their output fields. |
| `all` | Run `scattering`, `solitons`, `radiation`, and `pde`, in that order. |

`CASE="all"` selects all cases in the chosen group. `DRY_RUN=True` lists the
planned computation steps. The `endpoints` task is independent of `all` and
saves its two-time results separately from the full spacetime fields.

## Paper Experiment Settings

### Reflectionless benchmarks

All four cases use:

- Strang direct scattering with `N_s=1024` and `N_k=128` on `k in [-8,8)`.
- 33 Gauss–Legendre integration nodes on `[0,12]`.
- An additional zero-weight evaluation point at `u=0`: 34 collocation points
  and a 68-dimensional complex GLM system.
- QSVT degree `d=33` and a nine-qubit inverse circuit.
- 121 spatial output points and a snapshot interval of `0.1`.

Here `L_s` is the direct-scattering half-width; it is separate from the
reconstruction output interval.

| Case | `L_s` | Output interval | Spatial points | Final time | Time snapshots |
|---|---:|---|---:|---:|---:|
| `NLS_single` | 12 | `[-6,6]` | 121 | 1.2 | 13 |
| `NLS_double` | 14 | `[-8,8]` | 121 | 2.4 | 25 |
| `mKdV_single` | 12 | `[-5,10]` | 121 | 1.2 | 13 |
| `mKdV_double` | 16 | `[-8,15]` | 121 | 3.6 | 37 |

The analytic benchmark eigenvalues are `0.7i` for both single-soliton cases,
`0.35+0.8i` and `-0.30+0.6i` for `NLS_double`, and `0.9i` and `0.5i` for
`mKdV_double`. These specify the reference fields; the replay computations
load their numerical discrete-spectrum inputs from the frozen spectrum bank.

The full spacetime runner evaluates the QSVT circuit's success block through
a Chebyshev recurrence and checks selected endpoint amplitudes against
explicit Qiskit evolution. Use `endpoints` for a separate point-by-point
explicit-circuit evaluation of the initial and final snapshots.

### Nonzero-reflection real-mKdV benchmarks

The three radiation cases start from `q(x,0)=A sech(x)`. All use composite
Gauss–Legendre quadrature on `[0,256]`, with 16 panels and 15 integration
nodes per panel. The first panel is `[0,3]`; the remaining panels cover
`[3,256]` uniformly.

The 240 integration nodes are augmented by the zero-weight point `u=0`.
Including the discrete-pole unknowns gives system dimensions 241, 242, and
243, respectively. All three use a ten-qubit inverse circuit.

| Case | `A` | `L_s` | `N_s` | `N_k` | `d` | Output points | Final time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pure_A0p25` | 0.25 | 18 | 2048 | 2048 | 49 | 81 | 2 |
| `mkdv_A1p2` | 1.2 | 24 | 8192 | 16384 | 57 | 302 | 16 |
| `mkdv_A1p75` | 1.75 | 24 | 8192 | 16384 | 101 | 467 | 16 |

The corresponding output intervals are `[-24,24]`, `[-96,42]`, and
`[-96,112]`. Each saved radiation run contains the initial and final
snapshots. A second QSVT residual-correction pass is used when required by
the residual criterion.

### Classical PDE references

All three radiation references use the same periodic domain and grid:

```text
L = 1536
N = 49152
dt = 1.25e-4
dx = 0.0625
periodic domain = [-1536,1536)
```

These are the classical PDE solver settings, separate from `L_s`, `N_s`,
`N_k`, and the GLM quadrature. The implementation uses a Fourier
pseudospectral discretization with ETDRK4 time integration; these references
are labeled FPS-RK4 in the saved paper results. They are evaluated at the
same output points and times as the QSVT fields.

### Matched QSVT and LU systems

QSVT and LU receive the same prepared matrix and right-hand side and use the
same variable recovery. Pure radiation uses no preconditioner. The two mixed
cases use a discrete-pole Schur-complement left preconditioner and diagonal
equilibration:

$$
B = D P A D^{-1},\qquad g = D P h,\qquad z = D^{-1}y.
$$

The four reflectionless cases use a classical discrete-kernel preconditioner.
Their prepared matrices are close to the identity, which explains the
similar QSVT–LU discrepancies across those cases. The LU fields are comparison
solutions; the reported QSVT fields come from the recovered QSVT success
amplitudes.

## Final-Time Reconstruction Results

The following values were recomputed from the saved final-time arrays of the
current Gauss runs.

`E_2` is the relative spatial L2 error, `E_inf` is the maximum absolute field
error, and `E_M` is the relative error in the integrated squared norm. Spatial
integrals use trapezoidal weights on the output grid. `E_QSVT|LU` is the
relative L2 discrepancy with the matched-system LU field, normalized by that
LU field's L2 norm.

### Reflectionless fields

The reference is the exact soliton solution. All metrics in this table use
the full complex field.

| Case | Final time | `E_2` | `E_inf` | `E_M` | `E_QSVT\|LU` |
|---|---:|---:|---:|---:|---:|
| `NLS_single` | 1.2 | 5.20788e-05 | 3.08319e-05 | 9.68205e-07 | 1.93926e-06 |
| `NLS_double` | 2.4 | 6.20906e-05 | 7.59448e-05 | 3.18705e-06 | 1.93923e-06 |
| `mKdV_single` | 1.2 | 6.85977e-06 | 6.54111e-06 | 9.66081e-07 | 1.93874e-06 |
| `mKdV_double` | 3.6 | 5.48365e-05 | 9.29601e-05 | 5.35021e-05 | 1.93874e-06 |

### Radiation fields

The reference is the unified classical PDE solution. Physical-field and
QSVT–LU metrics both use the recovered real fields. `E_2,tail` is the relative
L2 error restricted to the left radiation tail.

| Case | Final time | `E_2` | `E_inf` | `E_M` | `E_2,tail` | `E_QSVT\|LU` |
|---|---:|---:|---:|---:|---:|---:|
| `pure_A0p25` | 2 | 2.99029e-05 | 4.76103e-06 | 1.93528e-05 | 8.56036e-05 | 2.24966e-05 |
| `mkdv_A1p2` | 16 | 2.54400e-05 | 8.80608e-06 | 1.36583e-06 | 2.37143e-04 | 2.53779e-05 |
| `mkdv_A1p75` | 16 | 2.32654e-04 | 6.60892e-05 | 2.38513e-05 | 1.75201e-04 | 2.32653e-04 |

Tail masks use `[-24,-4]` for pure radiation and `[-72,-8]` for the mixed
cases. On the pure-radiation output grid, the selected samples end at `-4.2`.
PDE-reference and QSVT–LU discrepancies use different reference fields and
normalizations, so their similar magnitudes do not by themselves identify
the dominant error source.

## Saved Inputs and Reproduction

The source archive does not bundle the numerical datasets. Paper replay
requires the frozen inputs below; installation alone does not generate them.

| Dataset group | Required files |
|---|---|
| Reflectionless baseline | `config.json`, `discrete_spectrum.json`, `phase_cache/1f037b338b91.json` |
| Reflectionless grids and direct states | `fields/<case>/grid.json`, `direct/<case>_strang_Ns1024.npz` |
| Radiation input snapshots | `inputs/<case>/metrics.json`, `inputs/<case>/fields_and_reflection.npz` |
| Radiation inverse phases | `figures/<case>/metrics.json` from the saved Gauss run |
| Radiation output grids for standalone `pde` | `figures/<case>/fields.npz` and `metrics.json`, or the outputs generated by `radiation` |
| Unified PDE references | `fps/<case>.npz` |

`config/project.json` maps the baseline, soliton-result, and radiation-result
subdirectories. The historical name `figures` remains part of the radiation
data layout for NPZ arrays and phase metadata; it does not enable plotting.

The `all` task replays the configured experiments using these inputs. It does
not regenerate the frozen discrete-spectrum bank. When input and output roots
are separate, newly computed scattering files are saved under the output root;
the soliton replay continues to use the frozen direct states under the input
root. The radiation task requires an existing unified FPS reference before it
starts, and the later `pde` task can recompute that reference.

`config/experiment_config.json` supplies defaults to the discrete-spectrum
generation API. The replay runners obtain their paper grids, times, numerical
spectra, and fitted phases from the saved snapshots.

## File Guide

### `run.py`, `cli.py`, `paths.py`, and `io.py`

- `run.py`: editable `TASK`, `CASE`, and `DRY_RUN` settings and the main entry
  point.
- `code/hq_ist/cli.py`: task parsing, saved-data checks, computation dispatch,
  and synchronization with unified PDE references.
- `code/hq_ist/paths.py`: input/output layout and `resolve_result()`, which
  reads a new output when present and otherwise its saved-input counterpart.
- `code/hq_ist/io.py`: JSON/checkpoint handling and numerical utilities.

### `code/hq_ist/numerics/`

- `soliton_models.py`: `Case`, `finite_rank_q()`, and
  `reference_transmission()` define the four analytic benchmarks.
- `scattering.py`: `spatial_circuit()` constructs the Lie/Strang
  direct-scattering circuits.
- `spectral_methods.py`: `chebyshev_spectrum()`, `matched_jost()`, and
  `validate_chebyshev()` implement classical discrete-spectrum extraction,
  norming-constant recovery, and validation.
- `discrete_spectrum.py`: `prepare_bank()`, `load_frozen_bank()`, and
  `arrays_from_record()` generate, cache, and read numerical spectrum records.
- `jost_scan.py` and `jost_midpoint.py`: supporting Jost matching and
  independent spectral checks.
- `glm.py`: `FastGLM` provides the reflectionless Gauss-discretized GLM
  operators, preconditioner actions, and diagnostic dense systems.
- `qsvt.py`: `spectral_phase()`, `qsp_global_phases()`, and
  `create_qsp_quantum_circuit()` implement spectral evolution, inverse-response
  phase fitting, and QSVT circuits.
- `phases.py`: `QSP_scalar()`, `phase_synthesis()`, and `Wrot()` provide the
  scalar QSP response, phase synthesis, and signal operators.

### `code/hq_ist/experiments/`

- `scattering.py`: direct-scattering resolution studies, saved as NPZ and JSON.
- `solitons.py`: `quadrature()`, `success_block()`, and `run()` reconstruct
  the four reflectionless spacetime fields.
- `soliton_endpoints.py`: `qsvt_solution()` evaluates explicit inverse circuits
  over the initial and final output grids and computes matched LU comparisons.
- `radiation.py`: `kernel_from_spectrum()`, `make_system()`, and
  `simulate_inverse()` construct and solve the three radiation GLM problems.
- `fps.py`: `etdrk4_coefficients()` and `solve()` implement the Fourier
  pseudospectral PDE reference.
- `sync_pde.py`: `replace_reference()` attaches the unified PDE solution and
  updates its comparison metrics while preserving the QSVT and LU fields.

## Notes

- Execution uses ideal statevector simulation, dense signal encoding, and
  classical matrix preprocessing. The reported results validate the
  implemented hybrid numerical workflow.
- Nine or ten qubits above refer to the inverse circuits. The direct-scattering
  registers have different sizes according to `N_k`.
- The source release contains computation code and configuration. Virtual
  environments, IDE state, historical archives, experiment datasets, and
  generated presentation files are excluded from the upload archive.
