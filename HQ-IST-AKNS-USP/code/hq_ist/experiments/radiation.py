"""Reconstruct mKdV fields using common Gauss--Legendre quadrature and three circuits."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import lu_factor, lu_solve
from scipy.signal import ZoomFFT
from scipy.special import roots_legendre
from hq_ist.paths import ROOT


def kernel_from_spectrum(x, k, reflection, offset_limit):
    start = 2 * x[0]
    step = 0.015625
    size = int(np.ceil((2 * (x[-1] + offset_limit) - start) / step)) + 1
    offsets = step * np.arange(size)
    dk = k[1] - k[0]
    transform = ZoomFFT(k.size, [0., -size * step * dk / (2 * np.pi)], size, fs=1.)
    samples = transform(reflection * np.exp(1j * k * start))
    samples *= np.exp(1j * k[0] * offsets) * (dk / (2 * np.pi))
    if np.max(abs(samples.imag)) > 1e-8:
        raise ValueError("The continuous mKdV kernel is not real to numerical precision.")
    return CubicSpline(start + offsets, samples.real, extrapolate=False)


def make_system(kernel, rhs_kernel, root_weights, poles, inverse_pole_factors):
    n, count = poles.shape
    weights = root_weights[:, None] * root_weights[None, :]
    hankel = kernel * weights
    hankel[:, 0] = 0
    identity = np.eye(n, dtype=complex)
    continuous = identity + 1j * hankel
    continuous_rhs = -1j * root_weights * rhs_kernel
    if count == 0:
        return continuous, continuous_rhs, continuous, continuous_rhs, np.ones(n)

    # Scale the extra pole unknowns to avoid exponentially large entries.
    scale = 1 / np.sqrt(np.maximum(1, abs(inverse_pole_factors)))
    scaled_poles = poles * scale
    scaled_poles_transpose = scaled_poles.T.copy()
    scaled_poles_transpose[:, 0] = 0
    diagonal = np.diag(scale * inverse_pole_factors * scale)
    rhs = np.r_[continuous_rhs, -scale]
    system = np.block([[continuous, -scaled_poles],
                       [scaled_poles_transpose, diagonal]])
    # Reflectionless left preconditioner. Factor only the pole Schur complement.
    schur = diagonal + scaled_poles_transpose @ scaled_poles
    factor = lu_factor(schur)

    def precondition(values):
        upper, lower = values[:n], values[n:]
        pole_part = lu_solve(factor, lower - scaled_poles_transpose @ upper)
        return np.concatenate((upper + scaled_poles @ pole_part, pole_part), axis=0)

    # Equilibrate the pole coordinates with the reflectionless Schur diagonal.
    # Undo this diagonal change of variables when recovering the physical field.
    balance = np.r_[np.ones(n), np.sqrt(abs(schur.diagonal()))]
    effective = precondition(system) * balance[:, None] / balance[None, :]
    return system, rhs, effective, balance * precondition(rhs), balance


def evolve_inverse(circuit):
    """Evaluate the actual circuit gates with Qiskit, sharing one dense signal operator."""
    from qiskit.quantum_info import Operator, Statevector

    state = Statevector.from_int(0, 1 << circuit.num_qubits)
    signal = None
    for instruction in circuit.data:
        gate = instruction.operation
        if gate.name == "unitary":
            if signal is None:
                signal = Operator(gate.to_matrix())
            state = state.evolve(signal)
        else:
            indices = [circuit.find_bit(bit).index for bit in instruction.qubits]
            state = state.evolve(gate, qargs=indices)
    return state


def simulate_inverse(matrix, rhs, params):
    """Apply the inverse circuit using an equivalent factorization of its signal gate."""
    from qiskit.circuit.library import RZGate
    from qiskit.quantum_info import Operator, Statevector

    dim = len(rhs)
    pad = 1 << (dim - 1).bit_length()
    normalized = np.eye(pad, dtype=complex) / params["alpha"]
    normalized[:dim, :dim] = matrix / params["alpha"]
    left, singular, right_h = np.linalg.svd(normalized)
    if singular[0] >= 1 or singular[-1] < params["delta"] or singular[0] > params["xmax"]:
        raise ValueError("Singular values outside the inverse polynomial interval.")
    right = right_h.conj().T
    basis = Operator(np.block([[left, np.zeros_like(left)], [np.zeros_like(right), right]]))
    system_bits = (2 * pad).bit_length() - 1
    # Exact simulator state of the same amplitude initialization instruction.
    # Avoid decomposing it separately for each right-hand side.
    initial = np.r_[rhs, np.zeros(4 * pad - dim, complex)] / np.linalg.norm(rhs)
    state = Statevector(initial)
    state = state.evolve(basis.adjoint(), qargs=list(range(system_bits)))

    # In the basis diag(U,V), the signal is the canonical rotation with
    # off-diagonal dilation diag(sigma) and complement diag(sqrt(1-sigma^2)).
    # This basis commutes with every RZ on the signal ancilla.
    complement = 1j * np.sqrt(1 - singular**2)
    for index in range(params["degree"], -1, -1):
        state = state.evolve(RZGate(float(-2 * params["phases"][index])), qargs=[system_bits])
        if index:
            a, b, c, d = state.data.reshape(4, pad)
            state = Statevector(np.r_[singular*b + complement*c, singular*a + complement*d,
                                      complement*a + singular*d, complement*b + singular*c])
    state = state.evolve(basis, qargs=list(range(system_bits)))
    defect = max(np.linalg.norm(left.conj().T @ left - np.eye(pad)),
                 np.linalg.norm(right_h @ right - np.eye(pad)))
    return state, dim, pad, float(defect)


def run(project, case_dir, output, panels, order, offset_limit, degree, probe, final_only, fitted_phases):
    from hq_ist.numerics.qsvt import (
        QuantumCircuit, Statevector, create_qsp_quantum_circuit,
        qsp_global_phases, spatial_circuit, spectral_phase,
    )

    case_metrics = json.loads((case_dir / "metrics.json").read_text(encoding="utf-8"))
    amplitude = float(case_dir.name.split("A")[1].replace("p", "."))
    pure = case_metrics.get("discrete_poles") == []
    if pure:
        eta = constants = np.empty(0)
        settings = case_metrics["settings"]
        halfwidth = float(settings["scattering_interval"][1])
        spatial_slices = settings["Ns"]
        pde_key, glm_key, reflection_key = "mkdv_q_pde", "mkdv_q_glm_circuit", "mkdv_R_circuit"
        final_peaks = {}
    else:
        poles = np.atleast_2d(case_metrics.get("numerical_poles", case_metrics.get("numerical_pole")))
        eta = poles[:, 1]
        constants = np.atleast_2d(case_metrics["numerical_C"])[:, 0]
        halfwidth = case_metrics["direct_scattering_halfwidth"]
        spatial_slices = case_metrics["Ns"]
        pde_key, glm_key, reflection_key = "q_pde", "q_glm_full", "R_circuit"
        final_peaks = case_metrics["by_time"][-1]
    if np.any(eta <= 0) or np.any(constants == 0) or panels < 2 or order < 2 or offset_limit <= 3:
        raise ValueError("Invalid pole data or quadrature configuration.")
    with np.load(case_dir / "fields_and_reflection.npz") as saved:
        times, k, all_x = (saved[key] for key in ("t", "k", "x"))
        indices = np.arange(all_x.size)
        # Keep all original grid points near soliton peaks and four-to-one
        # sampling elsewhere. The independent reference uses these exact points.
        retain = indices % 4 == 0
        for peak in final_peaks.get("right_peaks_PDE", []):
            retain |= abs(all_x - peak["x"]) <= 2
        if "right_peak_x_PDE" in final_peaks:
            retain |= abs(all_x - final_peaks["right_peak_x_PDE"]) <= 2
        if probe:
            retain = indices % 16 == 0
        x = all_x[retain]
        time_ids = [len(times) - 1] if final_only else [0, len(times) - 1]
        reference = saved[pde_key][np.ix_(time_ids, retain)].real
        old_glm = saved[glm_key][np.ix_(time_ids, retain)].real
        saved_spectrum = saved[reflection_key][time_ids]
    times = times[time_ids]

    if probe:
        spectra = saved_spectrum
    else:
        spectral_bits = int(np.log2(k.size))
        direct, actual_k = spatial_circuit(
            SimpleNamespace(L=halfwidth, q=lambda position: amplitude / np.cosh(position)),
            spectral_bits, spatial_slices, k[0], k[-1], method="strang",
        )
        np.testing.assert_allclose(actual_k, k, rtol=0, atol=1e-14)
        initial = Statevector.from_instruction(direct)
        spectra = []
        for target in times:
            phase = QuantumCircuit(spectral_bits + 1)
            spectral_phase(phase, spectral_bits, k, float(target), "mkdv")
            a, b = initial.evolve(phase).data.reshape(2, k.size)
            spectra.append(b / a)
        spectra = np.array(spectra)
        np.testing.assert_allclose(spectra, saved_spectrum, rtol=0, atol=1e-10)
        print(f"A={amplitude:g}: direct scattering and temporal circuits replayed.", flush=True)

    # Include u=0 with zero weight so the circuit returns the boundary value
    # directly. Use a short first panel to resolve the fastest soliton pole.
    edges = np.r_[0., np.linspace(3., offset_limit, panels)]
    gauss, gauss_weights = roots_legendre(order)
    widths = np.diff(edges) / 2
    u = np.r_[0., (edges[:-1, None] + widths[:, None] * (gauss + 1)).ravel()]
    weights = np.r_[0., (widths[:, None] * gauss_weights).ravel()]
    nodes = len(u)
    root_weights = np.sqrt(weights)
    root_weights[0] = 1
    pole_shapes = root_weights[:, None] * np.exp(-u[:, None] * eta)
    sum_nodes = u[:, None] + u[None, :]
    inverse_poles = np.exp(2 * eta * (x[None, :, None] - 4 * eta**2 * times[:, None, None])) / (1j * constants)

    def field(solution):
        return 2 * solution[0].imag

    def cases():
        for ti, target in enumerate(times):
            continuous = kernel_from_spectrum(x, k, spectra[ti], offset_limit)
            for j, position in enumerate(x):
                yield ti, j, target, position, make_system(
                    continuous(2 * position + sum_nodes), continuous(2 * position + u),
                    root_weights, pole_shapes, inverse_poles[ti, j])

    low, high = 1.0, 1.0
    classical = np.empty(reference.shape)
    for ti, j, _, _, (system, rhs, effective, prepared_rhs, balance) in cases():
        singular_values = np.linalg.svd(effective, compute_uv=False)
        low = min(low, float(singular_values[-1]))
        high = max(high, float(singular_values[0]))
        prepared_classical = lu_solve(lu_factor(effective), prepared_rhs)
        classical[ti, j] = field(prepared_classical / balance)
    print(f"A={amplitude:g}, n={nodes}, Y={offset_limit:g}, grid={len(x)}, "
          f"sigma=[{low:.4g},{high:.4g}], "
          f"max classical GLM discretization differences={np.max(abs(classical-old_glm),axis=1)}",
          flush=True)
    if probe:
        return

    if fitted_phases is None:
        params = qsp_global_phases([{"Ae": np.diag([low, high])}], degree, restarts=4)
    else:
        # Reuse a phase fit only for the same quadrature and singular interval.
        previous = json.loads(fitted_phases.read_text(encoding="utf-8"))
        if (previous["amplitude"], previous["quadrature_panels"], previous["quadrature_order"],
                previous["glm_offset_limit"], previous["polynomial_degree"]) != (
                amplitude, panels, order, offset_limit, degree):
            raise ValueError("Saved phase fit belongs to a different experiment.")
        alpha, gamma = previous["alpha"], previous["gamma"]
        np.testing.assert_allclose([alpha, gamma], [high/.70, .45*.995*low/alpha], rtol=1e-10, atol=0)
        params = dict(degree=degree, alpha=alpha, gamma=gamma, delta=gamma/.45,
                      xmax=1.005*.70, phases=previous["phases"], max_fit_error=previous["max_phase_fit_error"])
    print(f"A={amplitude:g}: degree {degree} fit error {params['max_fit_error']:.3g}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    partial = output / "in_progress.jsonl"
    checkpoint = output / "run_configuration.json"
    run_configuration = dict(case=case_dir.name, nodes=nodes, panels=panels, order=order,
                             offset_limit=offset_limit, degree=degree, alpha=params["alpha"],
                             gamma=params["gamma"], phases=params["phases"], times=times.tolist(),
                             x=x.tolist())
    if checkpoint.exists():
        if json.loads(checkpoint.read_text(encoding="utf-8")) != run_configuration:
            raise ValueError("Use a fresh output directory for a different QSVT configuration.")
    elif partial.exists():
        raise ValueError("The checkpoint configuration is missing.")
    else:
        checkpoint.write_text(json.dumps(run_configuration, indent=2) + "\n", encoding="utf-8")
    rows = []
    q = np.empty_like(classical)
    if partial.exists():
        with partial.open(encoding="utf-8") as stream:
            for line in stream:
                rows.append(json.loads(line))
    saved_rows = {(row["t"], row["x"]): row for row in rows
                  if row["relative_residual"] <= 1e-4}
    rows = []
    for ti, j, target, position, (system, rhs, effective, prepared_rhs, balance) in cases():
        saved_row = saved_rows.get((target, position))
        if saved_row is not None:
            saved_row = {**saved_row, "q_classical_same_glm": float(classical[ti, j])}
            q[ti, j] = saved_row["q_qsvt"]
            rows.append(saved_row)
            continue
        state, dim, pad, defect = simulate_inverse(effective, prepared_rhs, params)
        if j in (0, len(x)//2, len(x)-1):
            reference_circuit, _, _, _ = create_qsp_quantum_circuit(effective, prepared_rhs, params)
            np.testing.assert_allclose(state.data, evolve_inverse(reference_circuit).data,
                                       rtol=0, atol=1e-8)
            del reference_circuit
        branch = state.data[pad:pad + dim]
        normalization = params["alpha"] * params["gamma"]
        prepared_solution = branch * (np.linalg.norm(prepared_rhs) / normalization)
        recovered = prepared_solution / balance
        residual = np.linalg.norm(system @ recovered - rhs) / np.linalg.norm(rhs)
        initial_residual = residual
        correction_success = None
        if residual > 1e-4:
            # Refine with a second QSVT inverse of the residual. Both updates
            # are recovered from the circuit success branch.
            remainder = prepared_rhs - effective @ prepared_solution
            correction, _, _, _ = simulate_inverse(effective, remainder, params)
            correction_branch = correction.data[pad:pad + dim]
            prepared_solution += correction_branch * (np.linalg.norm(remainder) / normalization)
            recovered = prepared_solution / balance
            residual = np.linalg.norm(system @ recovered - rhs) / np.linalg.norm(rhs)
            correction_success = float(np.linalg.norm(correction_branch)**2)
        q[ti, j] = field(recovered)
        rows.append(dict(t=float(target), x=float(position), q_qsvt=float(q[ti, j]),
                         q_pde=float(reference[ti, j]), q_classical_same_glm=float(classical[ti, j]),
                         q_classical_refined_glm=float(old_glm[ti, j]), relative_residual=float(residual),
                         success_probability=float(np.linalg.norm(branch)**2), unitary_defect=defect,
                         inverse_qubits=state.num_qubits, inverse_depth=2*degree+1,
                         inverse_signal_calls=degree * (1 + (correction_success is not None)),
                         initial_residual=float(initial_residual),
                         correction_success_probability=correction_success))
        with partial.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(rows[-1]) + "\n")
        if j == 0 or (j + 1) % 25 == 0 or j + 1 == len(x):
            print(f"A={amplitude:g}, t={target:g}: {j+1}/{len(x)} QSVT systems, "
                  f"latest residual {residual:.3g}", flush=True)

    np.savez_compressed(output / "fields.npz", x=x, t=times, q_qsvt=q, q_pde=reference,
                        q_classical_same_glm=classical, q_classical_refined_glm=old_glm,
                        k=k, R_circuit=spectra)
    residuals = np.array([row["relative_residual"] for row in rows])
    metrics = dict(amplitude=amplitude, t=times.tolist(), output_points=len(x),
                   glm_quadrature="composite Gauss–Legendre, first panel [0,3]",
                   quadrature_nodes=panels*order,
                   glm_nodes=nodes, quadrature_panels=panels, quadrature_order=order,
                   glm_offset_limit=offset_limit, glm_dimension=nodes+len(eta),
                   polynomial_degree=degree, max_relative_residual=float(residuals.max()),
                   residual_threshold=1e-4, passed_points=int(np.count_nonzero(residuals <= 1e-4)),
                   total_points=len(rows), inverse_qubits=rows[0]["inverse_qubits"],
                   inverse_depth=rows[0]["inverse_depth"], inverse_signal_calls_per_circuit=degree,
                   refined_points=sum(row["inverse_signal_calls"] > degree for row in rows),
                   max_phase_fit_error=params["max_fit_error"], phases=params["phases"],
                   alpha=params["alpha"], gamma=params["gamma"], fitting_interval=[params["delta"], params["xmax"]],
                   singular_bounds=[low, high], reused_phase_fit=str(fitted_phases) if fitted_phases else None,
                   lu_reference_system="LU of identical QSVT effective matrix and prepared RHS; identical balance reversal and field readout",
                   simulator="Qiskit Statevector with factored dense signal, checked against original circuit",
                   preconditioner="none" if pure else "reflectionless pole Schur complement, with diagonal equilibration")
    for label, ref in (("pde", reference), ("same_glm", classical)):
        delta = abs(q - ref)
        metrics[f"max_abs_vs_{label}"] = delta.max(axis=1).tolist()
        metrics[f"relative_l2_vs_{label}"] = np.sqrt(np.trapezoid(delta**2, x, axis=1)
                                                   / np.trapezoid(ref**2, x, axis=1)).tolist()
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: val for key, val in metrics.items() if key != "phases"}, indent=2), flush=True)
    if metrics["passed_points"] != len(rows):
        raise RuntimeError("Some QSVT systems missed the residual threshold. See in_progress.jsonl.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panels", type=int, default=16)
    parser.add_argument("--order", type=int, default=15)
    parser.add_argument("--offset", type=float, default=256.0)
    parser.add_argument("--degree", type=int, default=49)
    parser.add_argument("--probe", action="store_true", help="Estimate quadrature and conditioning without running circuits.")
    parser.add_argument("--final-only", action="store_true")
    parser.add_argument("--fitted-phases", type=Path)
    args = parser.parse_args(argv)
    run(args.project, args.case, args.output, args.panels, args.order, args.offset, args.degree,
        args.probe, args.final_only, args.fitted_phases)


if __name__ == "__main__":
    main()
