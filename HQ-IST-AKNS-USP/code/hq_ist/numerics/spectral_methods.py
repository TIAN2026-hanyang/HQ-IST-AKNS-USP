"""Independent classical pole discovery: mapped Chebyshev vs legacy Jost scan.

Reference: Cui & Wang, https://arxiv.org/html/2212.13490v2, Sec. 2.
Chebyshev eigenvalues are NEVER replaced by Jost-refined roots.
Analytic reference poles are not arguments to any Chebyshev solver.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig


def truncated_potential(q0, L):
    """One common compactly supported potential, with free space outside [-L,L]."""
    def evaluate(x):
        a = np.asarray(x, float)
        flat = a.reshape(-1)
        result = np.zeros(flat.size, complex)
        mask = np.abs(flat) <= L
        if mask.any():
            result[mask] = np.asarray(q0(flat[mask]), complex)
        return complex(result[0]) if a.ndim == 0 else result.reshape(a.shape)
    return evaluate


def chebyshev_differentiation(nodes):
    if not isinstance(nodes, (int, np.integer)) or nodes < 8:
        raise ValueError("Chebyshev node count must be an integer >= 8.")
    z = np.cos(np.pi*np.arange(nodes)/(nodes-1))
    weights = (-1.)**np.arange(nodes)
    weights[[0, -1]] *= 2
    differences = z[:, None]-z[None, :]
    D = (weights[:, None]/weights[None, :])/(differences+np.eye(nodes))
    D -= np.diag(D.sum(axis=1))
    return z, D


def in_box(k, box):
    xmin, xmax, ymin, ymax = box
    return xmin < k.real < xmax and ymin < k.imag < ymax


def chebyshev_spectrum(q0, L, nodes, mapping_a, box):
    """tanh-mapped ZS matrix eigenproblem; infinity endpoint values are zero.

    Endpoint rows of mapped differentiation and q are zero. Nonzero-k modes
    have zero endpoint values; removing these rows/columns removes four
    zero modes only. Matrix dimension is 2*(nodes-2).
    """
    if L <= 0 or mapping_a <= 0:
        raise ValueError("L and mapping_a must be positive.")
    start = time.perf_counter()
    z, D = chebyshev_differentiation(nodes)
    x = np.arctanh(z[1:-1])/mapping_a
    q = truncated_potential(q0, L)(x)
    Dx = mapping_a*(1-z[1:-1]**2)[:, None]*D[1:-1, 1:-1]
    # L=i*sigma3*d_x-i*sigma3*Q, Q=[[0,q],[-q*,0]].
    operator = np.block([[1j*Dx, -1j*np.diag(q)],
                         [-1j*np.diag(q.conj()), -1j*Dx]])
    build_s = time.perf_counter()-start
    start = time.perf_counter()
    eigenvalues, eigenvectors = eig(operator, check_finite=True)
    eig_s = time.perf_counter()-start
    scale = np.linalg.norm(operator, ord=np.inf)
    records = []
    for j, k in enumerate(eigenvalues):
        if in_box(k, box):
            v = eigenvectors[:, j]
            relative_residual = np.linalg.norm(operator@v-k*v)/max(
                np.finfo(float).tiny, (scale+abs(k))*np.linalg.norm(v))
            records.append(dict(k=complex(k), matrix_residual=float(relative_residual)))
    records.sort(key=lambda r: (-r["k"].imag, r["k"].real))
    return dict(nodes=int(nodes), matrix_dimension=operator.shape[0], mapping_a=float(mapping_a),
                candidates=records, build_s=build_s, eigen_s=eig_s,
                spectrum_s=build_s+eig_s, finite_nodes_min=float(x.min()),
                finite_nodes_max=float(x.max()), all_eigenvalues=eigenvalues)


def matched_jost(q0, L, k, rtol=2e-11, atol=2e-13):
    """Adaptive gauged Jost ODE with the bilinear integral as an extra state.

    Left psi=e^(-ikx)F, right phi=e^(ikx)G; psi=b*phi at a pole.
    Integrate decaying halves and join at x=0 to avoid growing-tail cancellation.
    """
    qfn = truncated_potential(q0, L)
    start = time.perf_counter()
    def rhs(side):
        def function(x, state):
            q = qfn(x)
            f, g = state[:2]
            if side == "left":
                return np.array([q*g, -q.conjugate()*f+2j*k*g,
                                 np.exp(-2j*k*x)*f*g])
            return np.array([-2j*k*f+q*g, -q.conjugate()*f,
                             np.exp(2j*k*x)*f*g])
        return function
    left = solve_ivp(rhs("left"), (-L, 0.), np.array([1, 0, 0], complex),
                     method="DOP853", rtol=rtol, atol=atol)
    right = solve_ivp(rhs("right"), (L, 0.), np.array([0, 1, 0], complex),
                      method="DOP853", rtol=rtol, atol=atol)
    if not left.success or not right.success:
        raise RuntimeError("Adaptive Jost propagation failed: "+left.message+"; "+right.message)
    F, G = left.y[:2, -1], right.y[:2, -1]
    a = F[0]*G[1]-F[1]*G[0]
    denominator = np.vdot(G, G)
    if abs(denominator) == 0:
        raise FloatingPointError("Zero right Jost vector.")
    b = np.vdot(G, F)/denominator
    if abs(b) == 0:
        raise FloatingPointError("Zero matched proportionality coefficient.")
    mismatch = np.linalg.norm(F-b*G)/max(np.linalg.norm(F), np.finfo(float).tiny)
    integral = left.y[2, -1]/b**2-right.y[2, -1]
    if not np.isfinite(integral) or abs(integral) == 0:
        raise FloatingPointError("Invalid bilinear Jost integral.")
    return dict(a=complex(a), b=complex(b), C_integral=complex(1/(2*integral)),
                match_relative_defect=float(mismatch),
                bilinear_integral=complex(integral),
                nfev=int(left.nfev+right.nfev), seconds=time.perf_counter()-start)


def common_norming_crosscheck(q0, L, k, difference_step, rtol, atol):
    """Integral vs FD at exactly the SAME pole and SAME adaptive propagator.

    These are diagnostics only; neither branch's primary C is overwritten.
    """
    at_root = matched_jost(q0, L, k, rtol, atol)
    d = difference_step
    values = [matched_jost(q0, L, k+s*d, rtol, atol)["a"] for s in (-2, -1, 1, 2)]
    derivative = (values[0]-8*values[1]+8*values[2]-values[3])/(12*d)
    C_fd = -1j*at_root["b"]/derivative
    return dict(k=complex(k), C_integral=at_root["C_integral"], C_fd=complex(C_fd),
                relative_C_difference=float(abs(C_fd-at_root["C_integral"])/abs(at_root["C_integral"])),
                adaptive_abs_a=float(abs(at_root["a"])),
                match_relative_defect=at_root["match_relative_defect"])


def validate_chebyshev(result, higher_result, q0, L, config):
    start = time.perf_counter()
    higher = np.asarray([r["k"] for r in higher_result["candidates"]], complex)
    poles, checks = [], []
    for row in result["candidates"]:
        k = row["k"]
        distance = float(np.min(abs(higher-k))) if higher.size else float("inf")
        numerical = matched_jost(q0, L, k, config["ODE_RTOL"], config["ODE_ATOL"])
        passed = (distance <= config["CHEB_STABILITY_TOL"]
                  and abs(numerical["a"]) <= config["CHEB_JOST_RESIDUAL_TOL"]
                  and numerical["match_relative_defect"] <= config["CHEB_MATCH_TOL"]
                  and row["matrix_residual"] <= 1e-10)
        record = dict(**row, C=numerical["C_integral"], validated=bool(passed),
                      stability_distance=distance, adaptive_abs_a=float(abs(numerical["a"])),
                      match_relative_defect=numerical["match_relative_defect"],
                      integral_nfev=numerical["nfev"], integral_s=numerical["seconds"])
        checks.append(record)
        if passed:
            poles.append(record)
    return dict(nodes=result["nodes"], validation_nodes=higher_result["nodes"],
                poles=poles, candidate_checks=checks, raw_candidate_count=len(checks),
                validated_count=len(poles), spectrum_s=result["spectrum_s"],
                validation_s=time.perf_counter()-start,
                higher_spectrum_s=higher_result["spectrum_s"],
                computed_method_s=result["spectrum_s"]+higher_result["spectrum_s"]
                                  +time.perf_counter()-start)
