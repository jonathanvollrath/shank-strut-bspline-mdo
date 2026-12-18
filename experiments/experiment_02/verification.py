"""Verification tests before timing (doc section 8).

1. Control-net mapping, B-spline partition of unity, positive
   Jacobians, node-set invariance and load resultants for the baseline
   and three random feasible designs.
2. K symmetry, positive definiteness after BCs, equilibrium residual
   and the strain-energy identity for each load.
3. Central finite differences of the normalized objective in at least
   five equality-tangent directions (eps sweep) and finite differences
   of K against assembled dK_i.
4. Explicit H v vs matrix-free H(v), symmetry/PSD/SPD, reduced
   eigenvalues, and the three reduced-solver kernels on identical A, q,
   working set and RHS.
5. Exact directional Hessian from finite differences of gradients
   compared with the approximate curvature H.
6. Equality projection and active-set QP KKT conditions validated
   independently with scipy SLSQP; accepted steps reduce F and respect
   the material constraint.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.linalg as sla
from scipy.linalg import null_space
from scipy.optimize import minimize
from scipy.sparse.linalg import eigsh
from scipy.sparse.linalg import splu
from scipy.sparse.linalg import LinearOperator

from model import FixedMeshTaperedBeam
from parameterization import TaperedBeamParameterization
from projection import project_feasible, projection_tests
from qp import NullSpace, QPOptions, solve_active_set_qp
from optimization import (
    OptimizationOptions,
    probe_vectors,
    regularization_from_trace,
    trace_probe_estimate,
)

from src.geometry.bspline_surface import BSplineSurface
from src.sensitivity.compliance import compliance_gradient


# ---------------------------------------------------------------------------
# Test 1: geometry, mapping, loads
# ---------------------------------------------------------------------------

def random_interior_feasible(
        param: TaperedBeamParameterization,
        rng: np.random.Generator,
        amplitude: float = 0.15,
        margin: float = 5e-3,
        max_draws: int = 200) -> np.ndarray:
    """A strictly interior feasible design (P_C of a normal draw)."""

    for _ in range(max_draws):
        z = 1.0 + amplitude * rng.standard_normal(param.n)
        r = project_feasible(
            z, param.volume_weight, param.lower, param.upper
        )
        if np.all(r > param.lower + margin) and np.all(
                r < param.upper - margin):
            return r
    raise RuntimeError("No interior feasible design found.")


def verify_geometry(
        model: FixedMeshTaperedBeam,
        param: TaperedBeamParameterization,
        rng: np.random.Generator,
        n_random: int = 3) -> dict:
    """Doc section 8.1: mapping, partition of unity, Jacobians,
    node-set invariance, load resultants."""

    designs = {
        "baseline": np.ones(param.n),
    }
    for k in range(n_random):
        designs[f"random{k + 1}"] = random_interior_feasible(
            param, rng, amplitude=0.3
        )

    # Partition of unity / linear precision / volume weights.
    s_probe = np.sort(rng.uniform(0.0, 1.0, 200))
    B_probe = param.basis_at(np.concatenate(([0.0, 1.0], s_probe)))
    partition_error = float(np.abs(B_probe.sum(axis=1) - 1.0).max())
    linear_error = float(
        np.abs(B_probe @ param.greville
               - np.concatenate(([0.0, 1.0], s_probe))).max()
    )
    weights_sum = float(param.volume_weight.sum())
    weights_positive = bool(np.all(param.volume_weight > 0.0))

    # Surface exactness: S(s, t) = (L s, (t-0.5) h(s), 0).
    surface_error = 0.0
    surface = BSplineSurface(
        ctrl_net=np.zeros((param.n, 4, 3)),
        knot_u=param.knot_u, knot_v=param.knot_v, deg_u=3, deg_v=3,
    )
    uu = rng.uniform(0.0, 1.0, 40)
    vv = rng.uniform(0.0, 1.0, 40)
    Bu = surface.basis_u(uu).toarray()
    Bv = surface.basis_v(vv).toarray()
    for r in designs.values():
        net = param.control_net(r)
        points = np.einsum("ki,kj,ijc->kc", Bu, Bv, net)
        expected = np.column_stack((
            param.length * uu,
            (vv - 0.5) * param.depth(uu, r),
            np.zeros_like(uu),
        ))
        surface_error = max(
            surface_error, float(np.abs(points - expected).max())
        )

    # Chain rule dP[i, j].y / dr[k] (doc section 2.1).
    velocity = param.control_net_velocity()
    velocity_ok = bool(
        np.abs(
            velocity
            - param.h0
            * (np.arange(4) / 3.0 - 0.5)[None, :, None]
            * np.eye(param.n)[:, None, :]
        ).max() <= 1e-15
    )

    # Per-design checks: Jacobians, node-set invariance, resultants.
    per_design = {}
    X_reference = None
    load_rows_reference = None
    for label, r in designs.items():
        result = model.evaluate(r)
        X = result.node_coordinates
        if X_reference is None:
            X_reference = X
            load_rows_reference = {
                c: {
                    x: line.rows for x, line in case.items()
                }
                for c, case in enumerate(model.load_node_rows)
            }
        xz_invariant = float(
            np.abs(X[:, [0, 2]] - X_reference[:, [0, 2]]).max()
        )

        # Load node coordinates fixed at (x, 0, z).
        load_coordinate_error = 0.0
        for c, case in enumerate(model.load_cases):
            for load in case["loads"]:
                x = float(load[0])
                line = model._find_load_line(x)
                coords = X[line.rows]
                expected = np.column_stack((
                    np.full(line.rows.size, x),
                    np.zeros(line.rows.size),
                    model.mesh.node_z_planes(),
                ))
                load_coordinate_error = max(
                    load_coordinate_error,
                    float(np.abs(coords - expected).max()),
                )

        # Applied load resultants and moments.
        resultants = {}
        for c, case in enumerate(model.load_cases):
            f = model.f_full[:, c].reshape(-1, 3)
            total = f.sum(axis=0)
            moment = float(
                np.sum(X[:, 0] * f[:, 1] - X[:, 1] * f[:, 0])
            )
            expected_total = sum(
                load[1] for load in case["loads"]
            )
            resultants[case["name"]] = {
                "sum_fy": float(total[1]),
                "expected_sum_fy": float(expected_total),
                "sum_fx": float(total[0]),
                "sum_fz": float(total[2]),
                "moment_z": moment,
                "expected_moment_z": float(sum(
                    load[0] * load[1] for load in case["loads"]
                )),
            }

        per_design[label] = {
            "min_jacobian": float(result.min_jacobian),
            "mesh_volume": float(result.mesh_volume),
            "cad_volume": param.cad_volume(r),
            "mesh_volume_relative_error": (
                float(result.mesh_volume) - param.cad_volume(r)
            ) / param.cad_volume(r),
            "xz_invariance": xz_invariant,
            "load_coordinate_error": load_coordinate_error,
            "resultants": resultants,
        }

    return {
        "n_random": n_random,
        "partition_of_unity_error": partition_error,
        "linear_precision_error": linear_error,
        "volume_weights_sum": weights_sum,
        "volume_weights_positive": weights_positive,
        "surface_exactness_max_error_mm": surface_error,
        "chain_rule_velocity_ok": velocity_ok,
        "per_design": per_design,
        "passed": (
            partition_error < 1e-12
            and linear_error < 1e-12
            and abs(weights_sum - 1.0) < 1e-12
            and weights_positive
            and surface_error < 1e-9
            and velocity_ok
            and all(
                entry["min_jacobian"] > 0.0
                and entry["xz_invariance"] < 1e-12
                and entry["load_coordinate_error"] < 1e-12
                and all(
                    abs(v["sum_fy"] - v["expected_sum_fy"]) < 1e-9
                    and abs(v["moment_z"] - v["expected_moment_z"]) < 1e-9
                    for v in entry["resultants"].values()
                )
                for entry in per_design.values()
            )
        ),
    }


# ---------------------------------------------------------------------------
# Test 2: equilibrium
# ---------------------------------------------------------------------------

def verify_equilibrium(model: FixedMeshTaperedBeam, r: np.ndarray) -> dict:
    """Doc section 8.2: K symmetry, PD, residuals, energy identity."""

    K = model.stiffness(r)
    result = model.evaluate(r)

    symmetry_error = float(
        abs(K - K.T).sum() / max(abs(K).sum(), 1e-300)
    )
    factor = splu(K.tocsc())
    inverse = LinearOperator(K.shape, matvec=factor.solve, dtype=float)
    lambda_min = float(np.ravel(eigsh(
        K, k=1, which="LM", sigma=0.0, OPinv=inverse,
        tol=1e-8, maxiter=5000,
    )[0])[0])
    lambda_max = float(np.ravel(eigsh(
        K, k=1, which="LA", tol=1e-8
    )[0])[0])

    per_case = {}
    for c, case in enumerate(model.load_cases):
        u = result.displacements[:, c]
        f = model.f_free[:, c]
        residual = float(np.linalg.norm(K @ u - f) / np.linalg.norm(f))
        energy_identity = abs(
            float(f @ u) - 2.0 * float(result.strain_energy_cases[c])
        ) / abs(float(f @ u))
        kuk = float(u @ (K @ u))
        per_case[case["name"]] = {
            "residual_relative": residual,
            "fTu_minus_2U_relative": energy_identity,
            "uTKu_minus_fTu_relative": (
                abs(kuk - float(f @ u)) / abs(kuk)
            ),
        }

    return {
        "n_free": int(model.n_free),
        "symmetry_error": symmetry_error,
        "lambda_min": lambda_min,
        "lambda_max": lambda_max,
        "positive_definite": lambda_min > 0.0,
        "per_case": per_case,
        "passed": (
            symmetry_error < 1e-10
            and lambda_min > 0.0
            and all(
                entry["residual_relative"] <= 1e-9
                and entry["fTu_minus_2U_relative"] <= 1e-8
                for entry in per_case.values()
            )
        ),
    }


# ---------------------------------------------------------------------------
# Test 3: gradient finite differences in tangent directions
# ---------------------------------------------------------------------------

def tangent_directions(
        param: TaperedBeamParameterization,
        rng: np.random.Generator,
        count: int = 5) -> np.ndarray:
    """Normalized vectors v with a.v = 0 (doc section 8.3)."""

    basis = null_space(param.volume_weight[None, :])   # (n, n-1)
    directions = []
    for _ in range(count):
        coefficients = rng.standard_normal(basis.shape[1])
        v = basis @ coefficients
        v /= np.linalg.norm(v)
        directions.append(v)
    return np.asarray(directions)


def verify_gradient_fd(
        model: FixedMeshTaperedBeam,
        param: TaperedBeamParameterization,
        designs: dict[str, np.ndarray],
        directions: np.ndarray,
        eps_values: tuple[float, ...] = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7),
        kernel_check: bool = True) -> dict:
    """Doc section 8.3: central FD of F in tangent directions."""

    results = {"eps_values": list(eps_values), "configs": {}}
    for label, r in designs.items():
        base = model.evaluate(r, products=True)
        g = np.asarray(base.gradient, dtype=float)

        # Cross-check the vectorized Q-based gradient against the
        # production scalar kernel on identical inputs (experiment 01
        # setup pattern), one call per load case.
        kernel_error = None
        if kernel_check:
            dXdp = model.design_velocity(r)
            reference = np.zeros(param.n)
            for c, case in enumerate(model.load_cases):
                gradient_c, _ = compliance_gradient(
                    base.node_coordinates,
                    base.displacements_full[:, c].reshape(-1, 3),
                    model.mesh.conn_rows,
                    model.D,
                    dXdp,
                    method="contraction",
                )
                reference += model.case_weights[c] * gradient_c
            reference = reference / model.J0
            scale = max(float(np.linalg.norm(reference)), 1e-300)
            kernel_error = float(
                np.linalg.norm(g - reference) / scale
            )

        per_eps = {}
        for eps in eps_values:
            errors = []
            scaled_errors = []
            for v in directions:
                plus = model.evaluate(r + eps * v, products=False)
                minus = model.evaluate(r - eps * v, products=False)
                fd = (
                    plus.normalized_objective
                    - minus.normalized_objective
                ) / (2.0 * eps)
                exact = float(g @ v)
                errors.append(abs(fd - exact))
                scaled_errors.append(
                    abs(fd - exact) / max(1.0, abs(exact))
                )
            per_eps[f"{eps:g}"] = {
                "max_absolute_error": float(max(errors)),
                "max_scaled_error": float(max(scaled_errors)),
                "per_direction_absolute": [float(e) for e in errors],
                "per_direction_gv": [
                    float(g @ v) for v in directions
                ],
            }
        best_eps = min(
            eps_values,
            key=lambda e: per_eps[f"{e:g}"]["max_scaled_error"],
        )
        results["configs"][label] = {
            "r": r.tolist(),
            "F": base.normalized_objective,
            "kernel_vs_production_relative": kernel_error,
            "per_eps": per_eps,
            "best_eps": best_eps,
            "best_scaled_error": per_eps[f"{best_eps:g}"][
                "max_scaled_error"
            ],
        }
    return results


def verify_stiffness_derivative_fd(
        model: FixedMeshTaperedBeam,
        r: np.ndarray,
        variables: list[int],
        eps: float = 1e-5) -> dict:
    """Doc section 8.3: individual K_i actions vs FD of K."""

    free = model.free_dofs
    results = {}
    for ell in variables:
        r_plus = r.copy()
        r_minus = r.copy()
        r_plus[ell] += eps
        r_minus[ell] -= eps
        # model.stiffness already returns the free-reduced matrix.
        K_plus = model.stiffness(r_plus)
        K_minus = model.stiffness(r_minus)
        fd = (K_plus - K_minus) / (2.0 * eps)
        dK = model.stiffness_derivatives(r, [ell])[ell][free][:, free]
        scale = max(
            float(sla.norm(fd.toarray())), 1e-300
        )
        results[f"r_{ell}"] = {
            "relative_error": float(
                abs(dK - fd).sum() / max(abs(fd).sum(), 1e-300)
            ),
            "frobenius_relative_error": float(
                sla.norm((dK - fd).toarray()) / scale
            ),
        }
    return results


# ---------------------------------------------------------------------------
# Test 4: Hessian operators and reduced kernels
# ---------------------------------------------------------------------------

def verify_hessian_operators(
        model: FixedMeshTaperedBeam,
        param: TaperedBeamParameterization,
        r: np.ndarray,
        seed: int = 2026,
        n_vectors: int = 10) -> dict:
    """Doc section 8.4: explicit H v vs matrix-free H(v), symmetry,
    PSD before regularization, SPD after, positive reduced eigenvalues."""

    hessian = model.explicit_hessian(r)
    H = hessian["H"]
    operator, _, _ = model.matrix_free_operator(r, 0.0)

    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((n_vectors, param.n))
    vectors /= np.linalg.norm(vectors, axis=1)[:, None]

    errors = []
    for v in vectors:
        explicit = H @ v
        free_apply = operator.matvec(v)
        scale = max(float(np.linalg.norm(explicit)), 1e-300)
        errors.append(
            float(np.linalg.norm(explicit - free_apply) / scale)
        )

    symmetry_error = float(
        np.linalg.norm(H - H.T) / max(np.linalg.norm(H), 1e-300)
    )
    eigenvalues = np.linalg.eigvalsh(H)

    options = OptimizationOptions()
    probes = probe_vectors(
        param.n, options.probe_count, options.probe_seed
    )
    trace = trace_probe_estimate(H=H, probes=probes)
    lam = regularization_from_trace(trace["value"], param.n, options)
    regularized = np.linalg.eigvalsh(H + lam * np.eye(param.n))

    # Reduced eigenvalues on the equality tangent.
    U = null_space(param.volume_weight[None, :])
    reduced = np.linalg.eigvalsh(U.T @ (H + lam * np.eye(param.n)) @ U)

    return {
        "n_vectors": n_vectors,
        "max_matvec_relative_error": float(max(errors)),
        "median_matvec_relative_error": float(np.median(errors)),
        "hessian_symmetry_error": symmetry_error,
        "eigenvalues": eigenvalues.tolist(),
        "lambda_min_unregularized": float(eigenvalues[0]),
        "psd_unregularized": bool(eigenvalues[0] > -1e-12),
        "trace_probe_value": trace["value"],
        "lambda": lam,
        "eigenvalues_regularized": regularized.tolist(),
        "spd_regularized": bool(regularized[0] > 0.0),
        "reduced_eigenvalues": reduced.tolist(),
        "reduced_positive": bool(reduced[0] > 0.0),
        "reduced_condition_number": float(reduced[-1] / reduced[0]),
        "passed": (
            max(errors) < 1e-9
            and symmetry_error < 1e-12
            and eigenvalues[0] > -1e-12
            and regularized[0] > 0.0
            and reduced[0] > 0.0
        ),
    }


def compare_reduced_kernels(
        model: FixedMeshTaperedBeam,
        param: TaperedBeamParameterization,
        r: np.ndarray,
        active_indices: tuple[int, ...] = (),
        seed: int = 2026) -> dict:
    """Doc section 8.4: all three kernels on identical A, q, working
    set and RHS, compared with Cholesky (residual target 1e-8)."""

    from qp import conjugate_gradient

    n = param.n
    hessian = model.explicit_hessian(r)
    H = hessian["H"]
    options = OptimizationOptions()
    probes = probe_vectors(n, options.probe_count, options.probe_seed)
    trace = trace_probe_estimate(H=H, probes=probes)
    lam = regularization_from_trace(trace["value"], n, options)
    A = H + lam * np.eye(n)
    g = np.asarray(model.evaluate(r, products=True).gradient, dtype=float)

    # Fixed working set: variables in active_indices are pinned at their
    # current bound values.
    r_modified = r.copy()
    for i in active_indices:
        r_modified[i] = (
            param.lower if i % 2 == 0 else param.upper
        )
    r_modified = project_feasible(
        r_modified, param.volume_weight, param.lower, param.upper
    )
    # Note: the pinned values may move slightly under the projection;
    # the working set membership is what is being compared here.

    W = np.zeros(n, dtype=np.int8)
    for i in active_indices:
        W[i] = -1 if r_modified[i] <= param.lower + 1e-9 else 1
    free = np.flatnonzero(W == 0)
    a_F = param.volume_weight[free]
    null = NullSpace(a_F)

    q = g.copy()  # d = 0, so q = g
    q_F = q[free]
    rhs = -null.project(q_F)
    U = null.matrix()
    A_FF = A[np.ix_(free, free)]
    M = U.T @ (A_FF @ U)
    M = 0.5 * (M + M.T)

    factor = sla.cho_factor(M)
    z_direct = sla.cho_solve(factor, rhs)
    residual_direct = float(
        np.linalg.norm(M @ z_direct - rhs)
        / max(np.linalg.norm(rhs), 1e-300)
    )

    options_qp = QPOptions()
    cg_explicit = conjugate_gradient(
        M.__matmul__, rhs,
        rel_tol=options_qp.cg_rel_tol,
        abs_tol=options_qp.cg_abs_tol,
        max_iterations=options_qp.cg_maxiter_factor * null.dim,
    )

    operator, _, _ = model.matrix_free_operator(r, lam)
    n_global = n

    def reduced_matvec(w, free=free, null=null):
        v_global = np.zeros(n_global)
        v_global[free] = null.apply(w)
        return null.project(operator.matvec(v_global)[free])

    cg_matrix_free = conjugate_gradient(
        reduced_matvec, rhs,
        rel_tol=options_qp.cg_rel_tol,
        abs_tol=options_qp.cg_abs_tol,
        max_iterations=options_qp.cg_maxiter_factor * null.dim,
    )

    scale = max(float(np.linalg.norm(z_direct)), 1e-300)
    return {
        "n_free": int(free.size),
        "reduced_dimension": int(null.dim),
        "lambda": lam,
        "condition_number": float(
            np.linalg.eigvalsh(M)[-1] / np.linalg.eigvalsh(M)[0]
        ),
        "cholesky_residual": residual_direct,
        "cg_explicit_iterations": cg_explicit.iterations,
        "cg_explicit_residual": cg_explicit.residual,
        "cg_explicit_solution_error": float(
            np.linalg.norm(cg_explicit.x - z_direct) / scale
        ),
        "cg_matrix_free_iterations": cg_matrix_free.iterations,
        "cg_matrix_free_residual": cg_matrix_free.residual,
        "cg_matrix_free_solution_error": float(
            np.linalg.norm(cg_matrix_free.x - z_direct) / scale
        ),
        "matvec_equivalence_residual": float(
            np.linalg.norm(
                np.asarray([reduced_matvec(w) for w in
                            np.eye(null.dim)][: min(null.dim, 5)])
                - np.asarray(
                    [M @ w for w in np.eye(null.dim)][: min(null.dim, 5)]
                )
            ) / max(
                float(np.linalg.norm(M)), 1e-300
            )
        ),
        "passed": (
            residual_direct <= 1e-8
            and cg_explicit.residual <= 1e-8
            and cg_matrix_free.residual <= 1e-8
            and float(
                np.linalg.norm(cg_explicit.x - z_direct) / scale
            ) <= 1e-6
            and float(
                np.linalg.norm(cg_matrix_free.x - z_direct) / scale
            ) <= 1e-6
        ),
    }


# ---------------------------------------------------------------------------
# Test 5: exact directional Hessian
# ---------------------------------------------------------------------------

def verify_directional_hessian(
        model: FixedMeshTaperedBeam,
        param: TaperedBeamParameterization,
        r: np.ndarray,
        directions: np.ndarray,
        eps: float = 1e-3) -> dict:
    """Doc section 8.5: FD of gradients vs the approximate curvature."""

    hessian = model.explicit_hessian(r)
    H = hessian["H"]
    results = []
    for v in directions:
        g_plus = np.asarray(
            model.evaluate(r + eps * v, products=True).gradient
        )
        g_minus = np.asarray(
            model.evaluate(r - eps * v, products=True).gradient
        )
        H_exact_v = (g_plus - g_minus) / (2.0 * eps)
        approx_v = H @ v
        denominator = float(v @ H_exact_v)
        results.append({
            "vTHv_approx": float(v @ approx_v),
            "vTHv_exact": denominator,
            "ratio": (
                float(v @ approx_v) / denominator
                if abs(denominator) > 1e-14 else None
            ),
            "missing_term_relative": float(
                np.linalg.norm(approx_v - H_exact_v)
                / max(np.linalg.norm(H_exact_v), 1e-300)
            ),
        })
    return {
        "eps": eps,
        "directions": results,
        "mean_ratio": float(np.mean([
            entry["ratio"] for entry in results
            if entry["ratio"] is not None
        ])) if any(entry["ratio"] is not None
                   for entry in results) else None,
    }


# ---------------------------------------------------------------------------
# Test 6: projection and QP vs SLSQP
# ---------------------------------------------------------------------------

def verify_qp_against_slsqp(
        param: TaperedBeamParameterization,
        rng: np.random.Generator,
        n_problems: int = 25,
        seed: int = 2026) -> dict:
    """Doc section 8.6: active-set QP KKT conditions validated with
    scipy SLSQP on random convex problems."""

    n = param.n
    a = param.volume_weight
    worst_distance = 0.0
    worst_objective = 0.0
    worst_kkt = 0.0
    worst_equality = 0.0
    failures = 0
    for _ in range(n_problems):
        # Random convex QP data.
        B = rng.standard_normal((n, n))
        A = B @ B.T + 0.5 * np.eye(n)
        g = rng.standard_normal(n)
        z = rng.uniform(param.lower, param.upper, n)
        r = project_feasible(
            z, a, param.lower, param.upper
        )

        d_qp, info = solve_active_set_qp(
            g, r, a, param.lower, param.upper,
            A=A, kernel="cholesky",
        )

        def objective(d):
            return float(g @ d + 0.5 * d @ (A @ d))

        def objective_grad(d):
            return g + A @ d

        bounds = [
            (param.lower - r[i], param.upper - r[i]) for i in range(n)
        ]
        sol = minimize(
            lambda d: objective(d), np.zeros(n),
            jac=lambda d: objective_grad(d),
            method="SLSQP",
            bounds=bounds,
            constraints=[{
                "type": "eq",
                "fun": lambda d: float(a @ d),
                "jac": lambda d: a,
            }],
            options={"ftol": 1e-14, "maxiter": 500},
        )
        d_slsqp = sol.x
        worst_distance = max(
            worst_distance,
            float(np.linalg.norm(d_qp - d_slsqp)),
        )
        worst_objective = max(
            worst_objective, abs(objective(d_qp) - objective(d_slsqp))
        )
        worst_kkt = max(worst_kkt, info.kkt_violation)
        worst_equality = max(worst_equality, info.equality_residual)
        if info.status != "optimal":
            failures += 1

    return {
        "n_problems": n_problems,
        "max_solution_distance": worst_distance,
        "max_objective_difference": worst_objective,
        "max_kkt_violation": worst_kkt,
        "max_equality_residual": worst_equality,
        "non_optimal_statuses": failures,
        "passed": (
            worst_distance < 1e-5
            and worst_kkt < 1e-8
            and worst_equality < 1e-9
            and failures == 0
        ),
    }


def verify_run_steps(records: dict) -> dict:
    """Doc section 8.6: every accepted step reduces F and respects the
    material equality."""

    worst_increase = 0.0
    worst_equality = 0.0
    for record in records.values():
        F = [float(row["F"]) for row in record.iterations]
        equality = [
            float(row["volume_error_cad"]) for row in record.iterations
        ]
        for i in range(1, len(F)):
            worst_increase = max(worst_increase, F[i] - F[i - 1])
        worst_equality = max(worst_equality, max(equality))
    return {
        "max_F_increase": worst_increase,
        "max_equality_error": worst_equality,
        "passed": (
            worst_increase <= 1e-12 and worst_equality <= 1e-12
        ),
    }


def projection_verification(param, seed: int = 2026) -> dict:
    return projection_tests(
        param, np.random.default_rng(seed), n_checks=200
    )
