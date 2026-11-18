"""Reconstruct the four archived soliton cases with common Gauss quadrature and QSVT."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import dct
from scipy.linalg import lu_factor, lu_solve
from scipy.special import roots_legendre

from hq_ist.numerics.glm import FastGLM
from hq_ist.paths import BASE, REPORT, ROOT


def quadrature():
    # Gauss nodes are interior. Include zero only to read q at the boundary.
    edges = np.array([0., 12.])
    roots, weights = roots_legendre(33)
    return np.r_[0., 6 * (roots + 1)], np.r_[0., 6 * weights], edges


def gate_polynomial(phases, scalar_response):
    """Obtain the polynomial of the simulated circuit's ancilla-zero block."""
    size = len(phases)
    nodes = np.cos(np.pi * (np.arange(size) + .5) / size)
    coefficients = dct(scalar_response(phases, nodes), type=2) / size
    coefficients[0] /= 2
    np.testing.assert_allclose(coefficients[::2], 0, rtol=0, atol=2e-12)
    check = np.linspace(-1., 1., 4*size + 1)
    np.testing.assert_allclose(np.polynomial.chebyshev.chebval(check, coefficients),
                               scalar_response(phases, check), rtol=0, atol=2e-12)
    return coefficients


def success_block(system, coefficients, alpha):
    """Simulate the ancilla-zero QSVT block on the Hermitian dilation.

    T_j(H/alpha) applied to the initial upper branch alternates between the
    two dilation branches. Propagating only the occupied branch preserves
    the odd-polynomial success amplitudes without forming a dense unitary.
    """
    previous = system.effective_rhs
    current = system.apply_effective_adjoint(previous) / alpha
    result = coefficients[1] * current
    for j in range(2, len(coefficients)):
        apply = system.apply_effective_adjoint if j % 2 else system.apply_effective
        previous, current = current, (2/alpha)*apply(current) - previous
        if j % 2:
            result += coefficients[j] * current
    return result


def explicit_check(system, index, response, settings, create_circuit, statevector, operator):
    _, _, _, effective, prepared = system.dense(index)
    circuit, dimension, pad, _ = create_circuit(effective, prepared, settings)
    # This is the exact state produced by the circuit's initialize instruction.
    initial = np.zeros(4*pad, complex)
    initial[:dimension] = prepared / np.linalg.norm(prepared)
    psi = statevector(initial)
    signal = None
    for item in circuit.data[1:]:
        gate = item.operation
        if gate.name == "unitary":
            if signal is None:
                signal = operator(gate.to_matrix())
            psi = psi.evolve(signal)
        else:
            indices = [circuit.find_bit(bit).index for bit in item.qubits]
            psi = psi.evolve(gate, qargs=indices)
    block = psi.data[pad:pad+dimension]
    expected = response[:, index] / np.linalg.norm(prepared)
    np.testing.assert_allclose(block, expected, rtol=0, atol=5e-9)
    return float(np.max(abs(block - expected)))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(args):
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator, Statevector
    from hq_ist.numerics.discrete_spectrum import arrays_from_record
    from hq_ist.numerics.qsvt import create_qsp_quantum_circuit, qsp_global_phases, spectral_phase
    from hq_ist.numerics.scattering import spatial_circuit
    from hq_ist.numerics.phases import QSP_scalar
    from hq_ist.numerics.soliton_models import CASES

    baseline = args.baseline
    cfg = read_json(baseline / "config.json")
    old_phases = read_json(baseline / "phase_cache" / "1f037b338b91.json")
    assert (cfg["n"], cfg["degree"], cfg["Ns"], cfg["m"], cfg["preconditioner"]) == (33, 33, 1024, 7, "reflectionless")
    pole_bank = {record["case"]:arrays_from_record(record)[:2]
                 for record in read_json(baseline / "discrete_spectrum.json")["records"]}
    u, weights, edges = quadrature()
    n = len(u)
    np.testing.assert_allclose(weights.sum(), 12.)
    for case in CASES:
        if args.case != "all" and case.name != args.case:
            continue
        metadata = read_json(baseline/"fields"/case.name/"grid.json")
        x, times = (np.array(metadata[key]) for key in ("x", "t"))
        if args.probe:
            x, times = x[::30], times[[0, -1]]
        poles, constants = pole_bank[case.name]
        path = baseline/"direct"/f"{case.name}_strang_Ns{cfg['Ns']}.npz"
        with np.load(path) as direct:
            k, saved_state = direct["kgrid"], direct["state"]
            archived_rt0 = direct["b"] / direct["a"]
        nspectral = len(k)
        circuit, grid = spatial_circuit(case, cfg["m"], cfg["Ns"], kmin=k[0], kmax=k[-1], method="strang")
        initial = Statevector.from_instruction(circuit)
        np.testing.assert_array_equal(k, grid)
        np.testing.assert_allclose(initial.data, saved_state, rtol=0, atol=1e-12)
        e_cont = np.exp(1j * u[:, None] * k)
        e_disc = np.exp(1j * u[:, None] * poles)
        phase_x = np.exp(2j * k[:, None] * x)*(k[1]-k[0])/(2*np.pi)
        discrete_x = constants[:, None]*np.exp(2j*poles[:, None]*x)
        omega = 2*poles**2 if case.flow == "nls" else -4*poles**3
        q = np.empty((len(times), len(x)), complex)
        q_exact = np.empty_like(q)
        q_lu = np.empty((2, len(x)), complex)
        lu_residual = np.empty(q_lu.shape)
        residuals = np.empty(q.shape)
        success = np.empty(q.shape)
        reflection = np.empty((len(times), nspectral), complex)
        worst_explicit = 0.
        phase_bins = {}
        polynomial_cache = {}
        norm_bound = 0.
        for ti, t in enumerate(times):
            phase = QuantumCircuit(cfg["m"] + 1)
            spectral_phase(phase, cfg["m"], k, t, case.flow)
            a, b = initial.evolve(phase).data.reshape(2, nspectral)
            rt = reflection[ti] = b/a
            evolution = np.exp((-4j*k**2 if case.flow == "nls" else 8j*k**3)*t)
            np.testing.assert_allclose(rt, archived_rt0*evolution, rtol=0, atol=1e-12)
            cont = rt[:, None]*phase_x
            disc = np.exp(-2j*omega[:, None]*t)*discrete_x
            system = FastGLM(e_cont, e_disc, weights, cont, disc)
            bounds = system.effective_deviation_bounds()
            min_old, max_old = old_phases["spectral_bin"]
            selection = 1 + bounds <= max_old
            selection &= 1 - bounds >= min_old
            norm_bound = max(norm_bound, float(np.max(bounds)))
            if np.all(selection):
                settings, key = old_phases, (min_old, max_old)
            else:
                # A Frobenius bound can be loose. Determine exact extrema at
                # the exceptional points before choosing the same type of phase bin.
                lo, hi = min_old, max_old
                for j in np.flatnonzero(~selection):
                    singular = np.linalg.svd(system.dense(j)[3], compute_uv=False)
                    lo, hi = min(lo, singular[-1]), max(hi, singular[0])
                key = (np.floor(lo*20+1e-12)/20, np.ceil(hi*20-1e-12)/20)
                if key == (min_old, max_old):
                    settings = old_phases
                else:
                    if key not in phase_bins:
                        phase_bins[key] = qsp_global_phases([{"Ae":np.diag(key)}], cfg["degree"], cfg["restarts"])
                    settings = phase_bins[key]
            phase_bins[key] = settings
            if key not in polynomial_cache:
                polynomial_cache[key] = gate_polynomial(settings["phases"], QSP_scalar)
            raw = success_block(system, polynomial_cache[key], settings["alpha"])
            solved = raw/(settings["alpha"]*settings["gamma"])
            q[ti] = 2*solved[n]
            q_exact[ti] = case.q(x, t)
            success[ti] = (np.linalg.norm(raw, axis=0)/np.linalg.norm(system.effective_rhs, axis=0))**2
            residuals[ti] = np.linalg.norm(system.apply_original(solved)-system.rhs, axis=0)/np.linalg.norm(system.rhs, axis=0)
            if ti in (0, len(times)-1):
                destination = int(ti != 0)
                for j in range(len(x)):
                    a, h, _, effective, prepared = system.dense(j)
                    diagnostic = lu_solve(lu_factor(effective), prepared)
                    q_lu[destination, j] = 2*diagnostic[n]
                    lu_residual[destination, j] = np.linalg.norm(a@diagnostic-h)/np.linalg.norm(h)
                worst_explicit = max(worst_explicit, explicit_check(
                    system, len(x)//2, raw, settings, create_qsp_quantum_circuit, Statevector, Operator))
            if ti == 0 or (ti+1)%5 == 0 or ti == len(times)-1:
                print(f"{case.name}: {ti+1}/{len(times)} times, maximum residual {residuals[:ti+1].max():.3g}, phase bin {key}", flush=True)
        if not np.isfinite(q).all() or residuals.max() > cfg["max_residual"]:
            raise RuntimeError(f"QSVT failed the archived residual threshold for {case.name}")
        output = args.output/case.name
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output/"fields.npz", x=x, t=times, q_qsvt=q, q_exact=q_exact,
                            q_glm_same_grid=q_lu, lu_t=times[[0,-1]], lu_relative_residual=lu_residual,
                            inverse_relative_residual=residuals, success_probability=success, k=k,
                            R_circuit=reflection, glm_u=u, glm_weights=weights, glm_panel_edges=edges)
        result = dict(case=case.name, output_points=int(q.size), passed_points=int(q.size),
                       maximum_original_system_residual=float(residuals.max()), original_residual_limit=cfg["max_residual"],
                       lu_reference_system="LU of identical QSVT effective matrix and prepared RHS, with identical field recovery",
                       maximum_lu_diagnostic_residual=float(lu_residual.max()),
                       maximum_qiskit_success_amplitude_difference=worst_explicit,
                       maximum_effective_deviation_bound=norm_bound, inverse_qubits=9, quadrature="Gauss-Legendre", integration_nodes=33, offset_interval=[0,12], evaluation_node=0,
                       qsvt_degree=cfg["degree"], phase_bins=[dict(bounds=k, parameters=v) for k,v in phase_bins.items()],
                       reflection_kernel_period=float(2*np.pi/(k[1]-k[0])), glm_dimension=2*n,
                       archived_baseline=str(baseline), simulator="QSVT circuit success block evaluated by Chebyshev recurrence, checked against explicit Qiskit")
        (output/"metrics.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
        print(f"{case.name}: completed {q.size} points; explicit Qiskit amplitude agreement {worst_explicit:.3g}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--baseline", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=REPORT/"derived_data/soliton_fields")
    parser.add_argument("--case", default="all", choices=("all","NLS_single","NLS_double","mKdV_single","mKdV_double"))
    parser.add_argument("--probe", action="store_true")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
