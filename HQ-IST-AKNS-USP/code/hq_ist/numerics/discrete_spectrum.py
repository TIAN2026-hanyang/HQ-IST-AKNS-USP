"""One input-only discrete-spectrum interface for production AKNS experiments.

Chebyshev supplies the eigenvalues; adaptive matched Jost integration supplies
the bilinear norming constants and validates (never refines) those eigenvalues.
The legacy Jost option discovers its own roots. No analytic poles are used as
seeds, fallback values, or acceptance counts. Exact benchmark data stay outside
this module, except through the supplied initial-potential callable.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from hq_ist.io import clean, read_json, write_json
from hq_ist.paths import CONFIG, ROOT

SCHEMA = 1
DEFAULTS = dict(method="chebyshev", cheb_nodes=224, validation_nodes=256,
                mapping_a=0.2, search_box=[-1.2, 1.2, 0.12, 1.35],
                stability_tol=2e-5, jost_residual_tol=2e-5, match_tol=2e-4,
                ode_rtol=2e-11, ode_atol=2e-13, winding_Ns=2048,
                winding_edges=50, jost_Ns=2048, fingerprint_samples=4096)
GENERATOR_FILES = ("hq_ist/numerics/discrete_spectrum.py", "hq_ist/numerics/spectral_methods.py",
                   "hq_ist/numerics/jost_scan.py", "hq_ist/numerics/jost_midpoint.py",
                   "hq_ist/numerics/soliton_models.py")


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def content_hash(value):
    raw = json.dumps(clean(value), sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def options(cfg=None):
    if cfg is None:
        cfg = read_json(CONFIG / "experiment_config.json")["common"]
    supplied = cfg.get("discrete_spectrum", {})
    unknown = set(supplied) - set(DEFAULTS)
    if unknown:
        raise ValueError("Unknown discrete-spectrum options: " + str(sorted(unknown)))
    result = {**DEFAULTS, **supplied}
    if result["method"] not in ("chebyshev", "jost"):
        raise ValueError("discrete_spectrum.method must be chebyshev or jost")
    for key in ("cheb_nodes", "validation_nodes", "winding_Ns", "winding_edges",
                "jost_Ns", "fingerprint_samples"):
        if not isinstance(result[key], int) or isinstance(result[key], bool) or result[key] < 8:
            raise ValueError(key + " must be an integer >= 8")
    if result["validation_nodes"] <= result["cheb_nodes"]:
        raise ValueError("validation_nodes must exceed cheb_nodes")
    for key in ("mapping_a", "stability_tol", "jost_residual_tol", "match_tol", "ode_rtol", "ode_atol"):
        if not np.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(key + " must be positive and finite")
    box = np.asarray(result["search_box"], float)
    if box.shape != (4,) or not np.all(np.isfinite(box)) or not (box[0] < box[1] and 0 < box[2] < box[3]):
        raise ValueError("search_box must be [xmin,xmax,ymin,ymax] in the upper half-plane")
    if result["method"] == "jost" and list(box) != DEFAULTS["search_box"]:
        raise ValueError("The unchanged legacy Jost scan supports only its original search box")
    return result


def input_description(case, opts):
    count = opts["fingerprint_samples"]
    xs = -case.L + (np.arange(count) + 0.5) * (2 * case.L / count)
    q = np.asarray(case.q(xs), dtype=np.complex128)
    if q.shape != xs.shape or not np.all(np.isfinite(q)):
        raise ValueError("Initial potential must return a finite complex vector")
    # Fix byte order so a copied project has the same input digest.
    samples = np.column_stack((xs, q.real, q.imag)).astype("<f8").tobytes()
    return dict(case=case.name, flow=case.flow, truncation_L=float(case.L),
                initial_potential_sha256=hashlib.sha256(samples).hexdigest(),
                fingerprint_samples=count, sampling="uniform midpoint x,q.real,q.imag; float64 little endian",
                options=opts, generator_sha256={f: sha_file(ROOT / "code" / f) for f in GENERATOR_FILES})


def seal(record):
    return {**record, "content_sha256": content_hash(record)}


def verify_record(record, expected_input=None):
    body = {k: v for k, v in record.items() if k != "content_sha256"}
    if record.get("content_sha256") != content_hash(body):
        raise ValueError("Discrete-spectrum content fingerprint mismatch")
    if record.get("schema_version") != SCHEMA or not record.get("consistent_count"):
        raise ValueError("Unvalidated or unsupported discrete-spectrum record")
    if expected_input is not None and record.get("input") != expected_input:
        raise ValueError("Discrete-spectrum initial potential, settings or generator changed")
    poles = record.get("poles", [])
    if len(poles) != record.get("winding_count"):
        raise ValueError("Discrete-spectrum pole count differs from winding count")
    for p in poles:
        k, c = complex(*p["k"]), complex(*p["C"])
        if not np.isfinite(k) or not np.isfinite(c) or k.imag <= 0:
            raise ValueError("Invalid numerical pole or norming constant")
    return record


def generate(case, opts, description):
    started = time.perf_counter()
    if opts["method"] == "chebyshev":
        from hq_ist.numerics.spectral_methods import truncated_potential, chebyshev_spectrum, validate_chebyshev
        from hq_ist.numerics.jost_scan import winding_count
        q0 = truncated_potential(lambda x: case.q(x), case.L)
        print(f"DISCRETE {case.name}: Chebyshev {opts['cheb_nodes']}/{opts['validation_nodes']}, integral C", flush=True)
        base = chebyshev_spectrum(q0, case.L, opts["cheb_nodes"], opts["mapping_a"], opts["search_box"])
        high = chebyshev_spectrum(q0, case.L, opts["validation_nodes"], opts["mapping_a"], opts["search_box"])
        controls = dict(ODE_RTOL=opts["ode_rtol"], ODE_ATOL=opts["ode_atol"],
                        CHEB_STABILITY_TOL=opts["stability_tol"],
                        CHEB_JOST_RESIDUAL_TOL=opts["jost_residual_tol"], CHEB_MATCH_TOL=opts["match_tol"])
        result = validate_chebyshev(base, high, q0, case.L, controls)
        h = 2 * case.L / opts["winding_Ns"]
        xs = -case.L + (np.arange(opts["winding_Ns"]) + 0.5) * h
        q = case.q(xs)
        box = opts["search_box"]
        count, boundary = winding_count(q, h, *box, Nedge=opts["winding_edges"])
        count2, boundary2 = winding_count(q, h, *box, Nedge=2 * opts["winding_edges"])
        poles = sorted(result["poles"], key=lambda p: (-p["k"].imag, p["k"].real))
        distinct = all(abs(a["k"] - b["k"]) > opts["stability_tol"]
                       for i, a in enumerate(poles) for b in poles[i+1:])
        consistent = (count >= 0 and count == count2 == len(poles) and distinct
                      and min(boundary, boundary2) > 1e-8)
        record = dict(method="chebyshev", method_description="mapped Chebyshev eigenspectrum + adaptive bilinear Jost integral",
                      poles=poles, winding_count=count, winding_count_finer_contour=count2,
                      boundary_min_a=min(boundary, boundary2), consistent_count=bool(consistent),
                      candidate_checks=result["candidate_checks"],
                      diagnostics={k: v for k, v in result.items() if k not in ("poles", "candidate_checks")},
                      candidate_source="Chebyshev eigenvalues, unchanged by Jost validation",
                      norming_source="adaptive DOP853 bilinear integral at the Chebyshev eigenvalues",
                      validation_scope="declared upper-half-plane search box; two Chebyshev resolutions and two winding contours")
    else:
        from hq_ist.numerics.jost_scan import scan
        result = scan(case, opts["jost_Ns"])
        # Analytic error printed by the historical script is diagnostic only.
        result.pop("max_nearest_pole_error", None)
        record = {**result, "method": "jost", "method_description": result["method"],
                  "candidate_source": "unseeded midpoint Jost grid scan and root refinement",
                  "norming_source": "fourth-order finite difference of Wronskian transmission coefficient"}
    record.update(schema_version=SCHEMA, case=case.name, input=description,
                  input_sha256=content_hash(description), runtime_s=time.perf_counter()-started,
                  analytic_reference_used_for_acceptance=False)
    record = clean(record)
    if not record["consistent_count"]:
        raise RuntimeError(f"{case.name}: numerical discrete-spectrum validation/count failed; no fallback is allowed")
    return verify_record(seal(record), description)


def get_record(case, cfg=None, cache_root=None):
    opts = options(cfg)
    description = input_description(case, opts)
    key = content_hash(description)
    cache_root = Path(cache_root or ROOT / "results" / "DISCRETE_SPECTRUM_CACHE")
    path = cache_root / opts["method"] / (key + ".json")
    if path.exists():
        record = verify_record(read_json(path), description)
        print(f"DISCRETE CACHE {case.name}: {opts['method']} {key[:12]}", flush=True)
    else:
        record = generate(case, opts, description)
        write_json(path, record)
    return record


def prepare_bank(cases, cfg):
    opts = options(cfg)
    return dict(schema_version=SCHEMA, method=opts["method"], options=opts,
                records=[get_record(c, cfg) for c in cases])


def load_frozen_bank(run_dir, cases=None, cfg=None):
    run_dir = Path(run_dir)
    path = run_dir / "discrete_spectrum.json"
    provenance = read_json(run_dir / "provenance.json")
    if sha_file(path) != provenance["source_hashes"]["discrete_spectrum_snapshot"]:
        raise ValueError("Frozen spectrum differs from this run's provenance")
    bank = read_json(path)
    if cfg is not None and bank["options"] != options(cfg):
        raise ValueError("Frozen spectrum differs from this run's configuration")
    records = {r["case"]: verify_record(r) for r in bank["records"]}
    if len(records) != len(bank["records"]):
        raise ValueError("Duplicate case in frozen spectrum")
    for case in cases or []:
        verify_record(records[case.name], input_description(case, bank["options"]))
    return bank


def arrays_from_record(record):
    verify_record(record)
    poles = np.asarray([complex(*p["k"]) for p in record["poles"]], dtype=complex)
    constants = np.asarray([complex(*p["C"]) for p in record["poles"]], dtype=complex)
    return poles, constants, dict(method=record["method_description"], method_key=record["method"],
                                 n_poles=len(poles), winding_number=record["winding_count"],
                                 content_sha256=record["content_sha256"], input_sha256=record["input_sha256"])


def load_data(case, cfg=None, run_dir=None):
    if run_dir is None:
        return arrays_from_record(get_record(case, cfg))
    bank = load_frozen_bank(run_dir, [case], cfg)
    return arrays_from_record(next(r for r in bank["records"] if r["case"] == case.name))
