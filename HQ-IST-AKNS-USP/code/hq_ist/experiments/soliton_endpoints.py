"""Evaluate the archived soliton endpoints with 33 Gauss–Legendre nodes."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.special import roots_legendre
from hq_ist.paths import BASE, REPORT, ROOT


def qsvt_solution(effective, prepared, settings, circuit_builder, Statevector, Operator):
    circuit, dim, pad, _ = circuit_builder(effective, prepared, settings)
    rhs_norm = np.linalg.norm(prepared)
    initial = np.zeros(4 * pad, complex)
    initial[:dim] = prepared / rhs_norm
    state = Statevector(initial)  # Exact output of the circuit's initialize instruction.
    signal = None
    for item in circuit.data[1:]:
        if item.operation.name == "unitary":
            if signal is None:
                signal = Operator(item.operation.to_matrix())
            state = state.evolve(signal)
        else:
            state = state.evolve(item.operation, qargs=[circuit.find_bit(item.qubits[0]).index])
    branch = state.data[pad:pad + dim]
    return branch * (rhs_norm / (settings["gamma"] * settings["alpha"])), circuit.num_qubits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--helpers", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--baseline", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=REPORT/"derived_data/soliton_endpoints")
    parser.add_argument("--case", required=True)
    args = parser.parse_args(argv)
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator, Statevector
    from hq_ist.numerics.discrete_spectrum import arrays_from_record
    from hq_ist.numerics.glm import FastGLM
    from hq_ist.numerics.qsvt import create_qsp_quantum_circuit, spectral_phase
    from hq_ist.numerics.scattering import spatial_circuit
    from hq_ist.numerics.soliton_models import CASES
    from hq_ist.io import read_json

    case = next(c for c in CASES if c.name == args.case)
    cfg = read_json(args.baseline / "config.json")
    assert (cfg["n"], cfg["Y"], cfg["degree"], cfg["preconditioner"]) == (
        33, 12, 33, "reflectionless"
    )
    settings = read_json(args.baseline / "phase_cache" / "1f037b338b91.json")
    assert settings["degree"] == cfg["degree"]
    roots, weights = roots_legendre(cfg["n"])
    half_width = cfg["Y"] / 2
    u = np.r_[0., half_width * (roots + 1)]
    w = np.r_[0., half_width * weights]
    np.testing.assert_allclose(w.sum(), cfg["Y"])
    for power in range(2 * cfg["n"]):
        np.testing.assert_allclose(w @ (u / cfg["Y"]) ** power,
                                   cfg["Y"] / (power + 1), atol=1e-13, rtol=1e-13)

    archive = read_json(args.baseline / "fields" / case.name / "grid.json")
    x, times = np.array(archive["x"]), np.array(archive["t"])[[0, -1]]
    assert len(x) == cfg["nx"] == 121
    bank = read_json(args.baseline / "discrete_spectrum.json")["records"]
    poles, constants = arrays_from_record(next(p for p in bank if p["case"] == case.name))[:2]
    direct_path = args.baseline / "direct" / f"{case.name}_strang_Ns{cfg['Ns']}.npz"
    with np.load(direct_path) as direct:
        k, archived_state, r0 = direct["kgrid"], direct["state"], direct["b"] / direct["a"]
    circuit, grid = spatial_circuit(case, cfg["m"], cfg["Ns"], kmin=k[0], kmax=k[-1],
                                    method=cfg["field_splitting"])
    initial = Statevector.from_instruction(circuit)
    np.testing.assert_array_equal(k, grid)
    np.testing.assert_allclose(initial.data, archived_state, rtol=0, atol=1e-12)
    spectral_basis = np.exp(1j * u[:, None] * k)
    pole_basis = np.exp(1j * u[:, None] * poles)
    spatial_phase = np.exp(2j * k[:, None] * x) * (k[1] - k[0]) / (2 * np.pi)
    spatial_poles = constants[:, None] * np.exp(2j * poles[:, None] * x)
    dispersion = -4j * k**2 if case.flow == "nls" else 8j * k**3
    pole_dispersion = -4j * poles**2 if case.flow == "nls" else 8j * poles**3

    q = np.empty((len(times), len(x)), complex)
    exact, lu = np.empty_like(q), np.empty_like(q)
    residual, lu_residual, condition = (np.empty(q.shape) for _ in range(3))
    reflection = np.empty((len(times), len(k)), complex)
    spectra = np.empty(q.shape + (2,))
    root_index = len(u)
    for ti, t in enumerate(times):
        temporal = QuantumCircuit(cfg["m"] + 1)
        spectral_phase(temporal, cfg["m"], k, t, case.flow)
        a, b = initial.evolve(temporal).data.reshape(2, len(k))
        rt = reflection[ti] = b / a
        np.testing.assert_allclose(rt, r0 * np.exp(dispersion * t), rtol=0, atol=1e-12)
        system = FastGLM(spectral_basis, pole_basis, w, rt[:, None] * spatial_phase,
                         np.exp(pole_dispersion[:, None] * t) * spatial_poles)
        exact[ti] = case.q(x, t)
        for j in range(len(x)):
            original, rhs, _, effective, prepared = system.dense(j)
            singular = np.linalg.svd(effective, compute_uv=False)
            spectra[ti, j] = [singular[-1], singular[0]]
            if not (settings["delta"] <= singular[-1] / settings["alpha"] and
                    singular[0] / settings["alpha"] <= settings["xmax"]):
                raise ValueError(f"Archived phase range exceeded at {x[j]=}, {t=}")
            solution, qubits = qsvt_solution(effective, prepared, settings,
                                            create_qsp_quantum_circuit, Statevector, Operator)
            classical = lu_solve(lu_factor(effective), prepared)
            q[ti, j] = 2 * solution[root_index]
            lu[ti, j] = 2 * classical[root_index]
            rhs_norm = np.linalg.norm(rhs)
            residual[ti, j] = np.linalg.norm(original @ solution - rhs) / rhs_norm
            lu_residual[ti, j] = np.linalg.norm(original @ classical - rhs) / rhs_norm
            condition[ti, j] = np.linalg.cond(original)
        print(f"{case.name}: t={t:g}, {len(x)} Qiskit solves, max residual={residual[ti].max():.4g}",
              flush=True)

    if not all(np.isfinite(a).all() for a in (q, exact, lu, residual, lu_residual, spectra)):
        raise ValueError("Non-finite results")
    if residual.max() > cfg["max_residual"] or qubits != 9:
        raise ValueError("Unexpected QSVT residual or circuit size")
    output = args.output / case.name
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "fields.npz", x=x, t=times, q_qsvt=q, q_exact=exact,
                        q_glm_same_grid=lu, lu_t=times, lu_relative_residual=lu_residual,
                        original_condition=condition, inverse_relative_residual=residual,
                        effective_singular_extrema=spectra, k=k, R_circuit=reflection,
                        glm_u=u, glm_weights=w)
    report = dict(case=case.name, quadrature="Gauss-Legendre", offset_interval=[0, cfg["Y"]],
                  integration_nodes=cfg["n"], evaluation_node=0, glm_dimension=2 * len(u),
                  passed_points=int(q.size), qsvt_degree=cfg["degree"], inverse_qubits=qubits,
                  simulator="Qiskit Statevector gate evolution on all output points",
                  lu_reference_system="LU of identical QSVT effective matrix and prepared RHS, with identical field recovery",
                  max_qsvt_residual=float(residual.max()),
                  max_original_condition=float(condition.max()),
                  max_original_condition_by_time=condition.max(axis=1).tolist(),
                  phase_parameters=settings, source_archive=str(args.baseline))
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
