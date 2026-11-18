"""Computation commands for the seven current Gauss-QSVT benchmarks."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

SOLITONS = ("NLS_single", "NLS_double", "mKdV_single", "mKdV_double")
RADIATION_CASES = {"pure_A0p25": (.25, 49), "mkdv_A1p2": (1.2, 57), "mkdv_A1p75": (1.75, 101)}


def parser():
    p = argparse.ArgumentParser(description="Inspect saved data or run the seven current Gauss-QSVT benchmarks.")
    p.add_argument("--input-results", type=Path, help="Saved input directory; defaults to config/project.json.")
    p.add_argument("--output-results", type=Path, help="Results directory for new computations.")
    commands = p.add_subparsers(dest="command")
    commands.add_parser("menu", help="Show the computation menu.")
    commands.add_parser("status", help="Inspect the environment and data locations without running experiments.")
    for name, help_text, choices in (
        ("solitons", "Recompute the four reflectionless Gauss-QSVT spacetime fields.", SOLITONS),
        ("endpoints", "Recompute the reflectionless endpoints with explicit Qiskit circuits.", SOLITONS),
        ("radiation", "Recompute the radiation QSVT/LU cases and attach unified FPS references.", tuple(RADIATION_CASES)),
        ("pde", "Recompute the three unified-grid FPS reference solutions.", tuple(RADIATION_CASES)),
        ("scattering", "Recompute the Lie/Strang direct-scattering convergence experiments.", SOLITONS),
    ):
        item = commands.add_parser(name, help=help_text)
        item.add_argument("--case", choices=("all", *choices), default="all")
        item.add_argument("--dry-run", action="store_true", help="List the planned steps without computing.")
    all_runs = commands.add_parser("all", help="Recompute all current experiments (time-consuming).")
    all_runs.add_argument("--dry-run", action="store_true", help="List the planned steps without computing.")
    return p


def _cases(selected, names):
    return tuple(names) if selected == "all" else (selected,)


def _require(paths):
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("Missing saved inputs; check config/project.json:\n  " + "\n  ".join(missing))


def _job(module, arguments, dry_run=False):
    from hq_ist.paths import ROOT
    command = [sys.executable, "-B", "-m", "hq_ist." + module, *map(str, arguments)]
    print("\nRunning: " + subprocess.list2cmdline(command), flush=True)
    if dry_run:
        return
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "code") + os.pathsep + environment.get("PYTHONPATH", "")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def status():
    from hq_ist.paths import BASE, INPUT_RESULTS, OUTPUT_RESULTS, REPORT, RADIATION, resolve_result
    print("Inputs (saved data):", INPUT_RESULTS)
    print("Outputs (new computations):", OUTPUT_RESULTS)
    print("Python:", sys.executable)
    for package in ("qiskit", "numpy", "scipy"):
        try:
            print(f"  {package}: {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            print(f"  {package}: not installed")
    print("\nSaved fields for the seven current cases:")
    missing = 0
    for case in SOLITONS:
        path = resolve_result(REPORT / "derived_data/soliton_fields" / case / "fields.npz")
        ready = path.is_file()
        missing += not ready
        print(f"  {'FOUND' if ready else 'MISSING'}  {case}: {path}")
    for case in RADIATION_CASES:
        path = resolve_result(RADIATION / "figures" / case / "fields.npz")
        ready = path.is_file()
        missing += not ready
        print(f"  {'FOUND' if ready else 'MISSING'}  {case}: {path}")
    print("\nGLM: reflectionless [0,12] / 33 Gauss nodes / d=33; radiation [0,256] / 16 panels x 15 nodes.")
    print("FPS: L=1536, N=49152, dt=0.000125; QSVT and LU share the prepared system and variable recovery.")
    if not (BASE / "config.json").is_file():
        print("The fixed reflectionless input configuration is missing; restore it before recomputing.")
    return 0 if not missing else 2


def _solitons(selected, dry_run=False, endpoints=False):
    from hq_ist.paths import BASE, REPORT
    names = _cases(selected, SOLITONS)
    required = [BASE / name for name in ("config.json", "discrete_spectrum.json", "phase_cache/1f037b338b91.json")]
    for case in names:
        required += [BASE / "fields" / case / "grid.json", BASE / "direct" / f"{case}_strang_Ns1024.npz"]
    if not dry_run:
        _require(required)
    directory = REPORT / "derived_data" / ("soliton_endpoints" if endpoints else "soliton_fields")
    for case in names:
        _job("experiments.soliton_endpoints" if endpoints else "experiments.solitons",
             ["--baseline", BASE, "--case", case, "--output", directory], dry_run)


def _attach_reference(case, dry_run=False):
    from hq_ist.paths import RADIATION, resolve_result
    directory = RADIATION / "figures" / case
    fps = resolve_result(RADIATION / "fps" / (case + ".npz"))
    print(f"  Attaching unified FPS reference: {fps} -> {directory}", flush=True)
    if dry_run:
        return
    _require([directory / "fields.npz", directory / "metrics.json", fps])
    from hq_ist.experiments.sync_pde import replace_reference
    import numpy as np
    arrays, metrics, parameters = replace_reference(directory, fps, RADIATION_CASES[case][0])
    if parameters != (1536, 49152, .000125):
        raise ValueError("The FPS reference does not use the unified L, N, and dt.")
    np.savez_compressed(directory / "fields.npz", **arrays)
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def _radiation(selected, dry_run=False):
    from hq_ist.paths import SOURCE_RADIATION, RADIATION, resolve_result
    for case in _cases(selected, RADIATION_CASES):
        source = SOURCE_RADIATION / "inputs" / case
        phases = resolve_result(RADIATION / "figures" / case / "metrics.json")
        fps = resolve_result(RADIATION / "fps" / (case + ".npz"))
        if not dry_run:
            _require([source / "metrics.json", source / "fields_and_reflection.npz", phases, fps])
        _job("experiments.radiation", ["--case", source, "--output", RADIATION / "figures" / case,
             "--degree", RADIATION_CASES[case][1], "--panels", 16, "--order", 15,
             "--offset", 256, "--fitted-phases", phases], dry_run)
        _attach_reference(case, dry_run)


def _pde(selected, dry_run=False):
    from hq_ist.paths import RADIATION, resolve_result
    for case in _cases(selected, RADIATION_CASES):
        grid = resolve_result(RADIATION / "figures" / case / "fields.npz")
        if not dry_run:
            _require([grid])
        _job("experiments.fps", ["--amplitude", RADIATION_CASES[case][0], "--grid", grid,
             "--halfwidth", 1536, "--points", 49152, "--dt", .000125,
             "--output", RADIATION / "fps" / (case + ".npz")], dry_run)
        directory = RADIATION / "figures" / case
        if not dry_run and not (directory / "fields.npz").is_file():
            archived_metrics = resolve_result(directory / "metrics.json")
            _require([archived_metrics])
            directory.mkdir(parents=True, exist_ok=True)
            shutil.copy2(grid, directory / "fields.npz")
            shutil.copy2(archived_metrics, directory / "metrics.json")
        _attach_reference(case, dry_run)


def _scattering(selected, dry_run=False):
    from hq_ist.paths import BASE, OUTPUT_BASE
    if not dry_run:
        _require([BASE / "config.json"])
    _job("experiments.scattering", ["--baseline", BASE, "--output", OUTPUT_BASE / "direct", "--case", selected], dry_run)


def menu():
    print("\nHQ-IST-AKNS-USP - Current Gauss-QSVT experiments\n")
    items = [("status", "Inspect the environment and saved data"),
             ("solitons", "Recompute the four reflectionless spacetime fields"),
             ("endpoints", "Recompute reflectionless endpoints with explicit Qiskit circuits"),
             ("radiation", "Recompute the three radiation QSVT/LU cases"),
             ("pde", "Recompute the three FPS references (time-consuming)"),
             ("scattering", "Recompute direct-scattering convergence experiments"),
             ("all", "Recompute all current experiments (time-consuming)")]
    for index, (_, label) in enumerate(items, 1):
        print(f"  {index}. {label}")
    print("  0. Exit\n")
    try:
        answer = input("Enter an option number: ").strip()
    except EOFError:
        return 0
    if answer == "0":
        return 0
    if answer.isdecimal() and 1 <= int(answer) <= len(items):
        return main([items[int(answer) - 1][0]])
    print(f"Enter a number from 0 to {len(items)}.")
    return 2


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.input_results is not None:
        os.environ["HQ_IST_INPUT_RESULTS"] = str(args.input_results.resolve())
    if args.output_results is not None:
        os.environ["HQ_IST_OUTPUT_RESULTS"] = str(args.output_results.resolve())
    if args.command is None:
        if sys.stdin.isatty():
            return menu()
        p.print_help()
        return 0
    try:
        if args.command == "menu":
            return menu()
        if args.command == "status":
            return status()
        dry_run = args.dry_run
        if args.command in ("solitons", "endpoints"):
            _solitons(args.case, dry_run, args.command == "endpoints")
        elif args.command == "radiation":
            _radiation(args.case, dry_run)
        elif args.command == "pde":
            _pde(args.case, dry_run)
        elif args.command == "scattering":
            _scattering(args.case, dry_run)
        elif args.command == "all":
            _scattering("all", dry_run)
            _solitons("all", dry_run)
            _radiation("all", dry_run)
            _pde("all", dry_run)
    except (FileNotFoundError, ValueError, OSError) as error:
        print("\nCannot continue: " + str(error), file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as error:
        print(f"\nCommand failed (exit code {error.returncode}); see the error above.", file=sys.stderr)
        return error.returncode or 1
    if not dry_run:
        print("\nCompleted.")
    return 0
