"""Attach the unified FPS-RK4 reference without changing QSVT or LU fields."""
import argparse
import json
from pathlib import Path
import numpy as np
from hq_ist.paths import RADIATION, resolve_result

def replace_reference(old_path, fps_path, amplitude):
    fps_path = resolve_result(fps_path)
    with np.load(resolve_result(old_path / "fields.npz")) as archived, np.load(fps_path) as new:
        fields = {key: archived[key] for key in archived.files}
        settings = json.loads(new["settings"].item())
        for key in ("x", "t"):
            np.testing.assert_array_equal(new[key], fields[key],
                                          err_msg=f"Changed comparison grid in {fps_path}")
        reference = new["q_pde"]

    if settings["amplitude"] != amplitude:
        raise ValueError(f"Unexpected amplitude in {fps_path}")
    np.testing.assert_array_equal(settings["times"], fields["t"],
                                  err_msg=f"Inconsistent time settings in {fps_path}")
    halfwidth, count, dt = (settings[key] for key in ("L", "N", "dt"))
    if (not np.isfinite([halfwidth, count, dt]).all() or count < 8 or count % 4 != 0
            or halfwidth <= max(abs(fields["x"])) or dt <= 0):
        raise ValueError(f"Invalid Fourier settings in {fps_path}")
    np.testing.assert_allclose(settings["dx"], 2 * halfwidth / count, rtol=1e-13, atol=0,
                               err_msg=f"Inconsistent Fourier grid spacing in {fps_path}")
    if (reference.shape != fields["q_pde"].shape or not np.isrealobj(reference)
            or not np.isfinite(reference).all()):
        raise ValueError(f"Invalid PDE reference in {fps_path}")
    fields["q_pde"] = reference

    metrics = json.loads(resolve_result(old_path / "metrics.json").read_text(encoding="utf-8"))
    error = abs(fields["q_qsvt"].real - reference)
    reference_norm = np.trapezoid(reference**2, fields["x"], axis=1)
    if not (reference_norm > 0).all():
        raise ValueError(f"PDE reference must have a positive norm in {fps_path}")
    metrics["fps_rk4_reference"] = settings
    metrics["max_abs_vs_pde"] = error.max(axis=1).tolist()
    metrics["relative_l2_vs_pde"] = np.sqrt(
        np.trapezoid(error**2, fields["x"], axis=1) / reference_norm
    ).tolist()
    return fields, metrics, (halfwidth, count, dt)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["pure_A0p25","mkdv_A1p2","mkdv_A1p75"], required=True)
    args = parser.parse_args(argv)
    amplitude = {"pure_A0p25":.25,"mkdv_A1p2":1.2,"mkdv_A1p75":1.75}[args.case]
    directory = RADIATION/"figures"/args.case
    arrays, metrics, _ = replace_reference(directory, RADIATION/"fps"/(args.case+".npz"), amplitude)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory/"fields.npz", **arrays)
    (directory/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
