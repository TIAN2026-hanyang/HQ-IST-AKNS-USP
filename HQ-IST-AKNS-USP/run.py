"""Edit the settings below, then run this file directly."""

# ==================== Editable settings ====================

# Select the operation:
# "status"     Show the environment and data locations without computing.
# "solitons"   Recompute the four reflectionless Gauss-QSVT spacetime fields.
# "radiation"  Recompute the three radiation QSVT/LU cases and attach FPS references.
# "pde"        Recompute the three unified-grid FPS references (time-consuming).
# "scattering" Recompute the direct-scattering convergence experiments.
# "endpoints"  Recompute the reflectionless endpoints with explicit Qiskit circuits.
# "all"        Recompute all current experiments (time-consuming).
TASK = "status"

# Used by solitons, endpoints, scattering, radiation, and pde.
# "all" selects every case in the chosen experiment group.
# Reflectionless: "NLS_single", "NLS_double", "mKdV_single", "mKdV_double".
# Radiation: "pure_A0p25", "mkdv_A1p2", "mkdv_A1p75".
CASE = "all"

# False executes the selected task; True only lists its steps (except status).
DRY_RUN = False

# ==================== Execution code ====================
from pathlib import Path
import os
import sys

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))


def settings_arguments():
    """Convert the editable settings into the existing experiment commands."""
    tasks = {"solitons", "radiation", "pde", "scattering", "endpoints", "all", "status"}
    if TASK not in tasks:
        raise ValueError("TASK must be one of: " + ", ".join(sorted(tasks)))
    if not isinstance(DRY_RUN, bool):
        raise ValueError("DRY_RUN must be True or False.")
    arguments = [TASK]
    if TASK in {"solitons", "radiation", "pde", "scattering", "endpoints"}:
        arguments += ["--case", str(CASE)]
    if DRY_RUN and TASK != "status":
        arguments.append("--dry-run")
    return arguments


def main(argv=None):
    from hq_ist.cli import main as execute
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        try:
            arguments = settings_arguments()
        except (TypeError, ValueError) as error:
            print("Check the settings at the top of run.py: " + str(error), file=sys.stderr)
            return 2
        print("run.py settings: " + " ".join(arguments), flush=True)
    return execute(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
