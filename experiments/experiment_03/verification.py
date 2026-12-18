"""Verification protocol (doc section 7).

1. Geometry: top/bottom positions, linked derivatives, B-spline
   partition of unity, volume formula and equality projection; minimum
   thickness, positive element Jacobians, element volumes and node IDs
   for baseline and randomly projected r.
2. State solve: K symmetry and SPD after clamp, equilibrium residual,
   energy identity, reaction resultants and moments, baseline case 1 /
   case 2 reflection symmetry, CalculiX comparison (<1e-3 target).
3. Sensitivity: K_i u_c against finite differences of stiffness at
   fixed u_c; weighted and per-case gradient on 10 seeded equality
   tangent directions with eps = 1e-3 ... 1e-7, on uniform and
   asymmetric designs.
4. Hessian: at n = 36, explicit vs matrix-free H(v) on 10 random
   vectors, symmetry, PSD, SPD of the regularized reduced system; the
   exact Hessian-vector product from gradient differences (omitted-term
   diagnostic); Lanczos extreme-eigenvalue estimates for large n.
5. Constraints: equality projection and active-set QP validated
   against SLSQP at n = 36; fixed working-set snapshots comparing all
   three Newton kernels.
6. Mesh convergence: standard / fine / through-thickness refinement.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.linalg as sla
from scipy.linalg import null_space
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from model import FixedMeshPlate
from parameterization import PlateParameterization
from projection import project_feasible, projection_tests
from qp import NullSpace, QPOptions, solve_active_set_qp
from optimization import (
    OptimizationOptions,
    probe_vectors,
    regularization_from_trace,
    trace_probe_estimate,
)

from src.sensitivity.compliance import compliance_gradient
from src.sensitivity.c3d6 import wedge_stiffness


# ---------------------------------------------------------------------------
# Test 1: geometry
# ---------------------------------------------------------------------------

def random_interior_feasible(
        param: PlateParameterization,
        rng: np.random.Generator,
        amplitude: float = 0.2,
        margin: float = 5e-3,
        max_draws: int = 200) -> np.ndarray:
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
        model: FixedMeshPlate,
        param: PlateParameterization,
        rng: np.random.Generator,
        n_random: int = 3) -> dict:
    designs = {"uniform": np.ones(param.n)}
    for k in range(n_random):
        designs[f"random{k + 1}"] = random_interior_feasible(
            param, rng, amplitude=0.4
        )

    # Partition of unity / linear precision / volume weights.
    s_probe = rng.uniform(0.0, 1.0, 200)
    t_probe = rng.uniform(0.0, 1.0, 200)
    B_probe = param.tensor_basis(s_probe, t_probe)
    partition_error = float(np.abs(B_probe.sum(axis=1) - 1.0).max())
    linear_error = float(
        np.abs(B_probe @ (param.length * param.greville_x[:, None]
                          * np.ones((1, param.m_y))).ravel()
               - param.length * s_probe).max()
        + np.abs(B_probe @ (np.ones((param.m_x, 1))
                            * param.width * param.greville_y[None, :]).ravel()
                 - param.width * t_probe).max()
    )
    weights_sum = float(param.volume_weight.sum())
    weights_positive = bool(np.all(param.volume_weight > 0.0))

    # Surface exactness: S_top = (L s, W t, h/2), S_bot mirrored,
    # checked through the evaluated node coordinates at r = ones (only
    # the top/bottom plane nodes carry z = +/- h/2).
    result_uniform = model.evaluate(np.ones(param.n))
    z_nodes = result_uniform.node_coordinates[:, 2]
    thickness_nodes = model.thickness_field(np.ones(param.n))
    zeta = model.mesh.node_zeta
    top = np.isclose(zeta, 0.5)
    bottom = np.isclose(zeta, -0.5)
    surface_error = max(
        float(np.abs(z_nodes[top] - 0.5 * thickness_nodes[top]).max()),
        float(np.abs(z_nodes[bottom] + 0.5 * thickness_nodes[bottom]).max()),
    )

    # Linked derivatives: dP_top.z/dr_k = +h0/2 delta, bottom -h0/2.
    top_deriv, bottom_deriv = param.control_net_derivative()
    identity = 0.5 * param.h0 * np.eye(param.n)
    derivative_ok = bool(
        np.abs(top_deriv - identity).max() <= 1e-15
        and np.abs(bottom_deriv + identity).max() <= 1e-15
    )

    per_design = {}
    X_reference = None
    for label, r in designs.items():
        result = model.evaluate(r)
        X = result.node_coordinates
        if X_reference is None:
            X_reference = X
        xy_invariant = float(
            np.abs(X[:, [0, 1]] - X_reference[:, [0, 1]]).max()
        )
        thickness = model.thickness_field(r)
        min_thickness = float(thickness.min())
        within_thickness_bounds = bool(
            min_thickness >= 5.0 - 1e-9
            and thickness.max() <= 24.0 + 1e-9
        )


        # Applied load resultants and moments.
        resultants = {}
        for c, case in enumerate(model.load_cases):
            f = model.f_full[:, c].reshape(-1, 3)
            total = f.sum(axis=0)
            moment = np.cross(X, f).sum(axis=0)
            index = next(
                i for i, patch in enumerate(model.mesh.patches)
                if patch.name == str(case["name"])
            )
            patch = model.mesh.patches[index]
            resultants[case["name"]] = {
                "sum_fz": float(total[2]),
                "expected_sum_fz": float(patch.force_z),
                "sum_fx": float(total[0]),
                "sum_fy": float(total[1]),
                "moment_x": float(moment[0]),
                "moment_y": float(moment[1]),
                "expected_moment_x": float(
                    -0.5 * (patch.y_interval[0] + patch.y_interval[1])
                    * patch.force_z
                ),
                "expected_moment_y": float(
                    0.5 * (patch.x_interval[0] + patch.x_interval[1])
                    * patch.force_z
                ),
            }

        per_design[label] = {
            "min_jacobian": float(result.min_jacobian),
            "mesh_volume": float(result.mesh_volume),
            "cad_volume": param.cad_volume(r),
            "mesh_volume_relative_error": (
                float(result.mesh_volume) - param.cad_volume(r)
            ) / param.cad_volume(r),
            "min_thickness_mm": min_thickness,
            "within_thickness_bounds": within_thickness_bounds,
            "xy_invariance": xy_invariant,
            "resultants": resultants,
        }

    return {
        "n_random": n_random,
        "partition_of_unity_error": partition_error,
        "linear_precision_error": linear_error,
        "volume_weights_sum": weights_sum,
        "volume_weights_positive": weights_positive,
        "surface_exactness_max_error_mm": surface_error,
        "linked_derivative_ok": derivative_ok,
        "per_design": per_design,
        "passed": (
            partition_error < 1e-12
            and linear_error < 1e-10
            and abs(weights_sum - 1.0) < 1e-12
            and weights_positive
            and surface_error < 1e-9
            and derivative_ok
            and all(
                entry["min_jacobian"] > 0.0
                and entry["within_thickness_bounds"]
                and entry["xy_invariance"] < 1e-12
                for entry in per_design.values()
            )
        ),
    }


# ---------------------------------------------------------------------------
# Test 2: state solve
# ---------------------------------------------------------------------------

def verify_equilibrium(model: FixedMeshPlate, r: np.ndarray) -> dict:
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

    # Baseline reflection symmetry: case 1 vs case 2 (doc 7.2).
    reflection = None
    if np.allclose(r, 1.0, atol=1e-12):
        J1 = float(result.compliance_cases[0])
        J2 = float(result.compliance_cases[1])
        reflection = {
            "J_case1": J1,
            "J_case2": J2,
            "relative_difference": abs(J1 - J2) / max(J1, J2),
        }

    # Reactions: force resultants and clamp moments (doc section 3),
    # computed from the nodal reaction forces at the current geometry.
    reactions, rows = model.reactions(r)
    X = result.node_coordinates
    total = reactions.sum(axis=0)                 # (3, C)
    moment_cases = []
    for c in range(model.n_cases):
        moment_cases.append(np.cross(
            X[rows], reactions[:, :, c]
        ).sum(axis=0))
    moment_cases = np.asarray(moment_cases)       # (C, 3)

    reaction_checks = {}
    for c, case in enumerate(model.load_cases):
        index = next(
            i for i, patch in enumerate(model.mesh.patches)
            if patch.name == str(case["name"])
        )
        patch = model.mesh.patches[index]
        x_c = 0.5 * (patch.x_interval[0] + patch.x_interval[1])
        y_c = 0.5 * (patch.y_interval[0] + patch.y_interval[1])
        expected_moment = np.asarray([
            -y_c * patch.force_z, x_c * patch.force_z, 0.0
        ])
        reaction_checks[case["name"]] = {
            "reaction_fz": float(total[2, c]),
            "expected_fz": -patch.force_z,
            "reaction_moment": moment_cases[c].tolist(),
            "expected_moment": expected_moment.tolist(),
            "moment_error": float(
                np.linalg.norm(moment_cases[c] - expected_moment)
            ),
        }

    return {
        "n_free": int(model.n_free),
        "symmetry_error": symmetry_error,
        "lambda_min": lambda_min,
        "lambda_max": lambda_max,
        "positive_definite": lambda_min > 0.0,
        "per_case": per_case,
        "baseline_reflection": reflection,
        "reaction_checks": reaction_checks,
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
# Test 3: gradient finite differences
# ---------------------------------------------------------------------------

def tangent_directions(
        param: PlateParameterization,
        rng: np.random.Generator,
        count: int = 10) -> np.ndarray:
    basis = null_space(param.volume_weight[None, :])
    directions = []
    for _ in range(count):
        coefficients = rng.standard_normal(basis.shape[1])
        v = basis @ coefficients
        v /= np.linalg.norm(v)
        directions.append(v)
    return np.asarray(directions)


def verify_gradient_fd(
        model: FixedMeshPlate,
        param: PlateParameterization,
        designs: dict[str, np.ndarray],
        directions: np.ndarray,
        eps_values: tuple[float, ...] = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7),
        kernel_check: bool = True) -> dict:
    results = {"eps_values": list(eps_values), "configs": {}}
    for label, r in designs.items():
        base = model.evaluate(r, products=True)
        g = np.asarray(base.gradient, dtype=float)

        # Vectorized Q-based gradient vs the production scalar kernel
        # (one call per load case).
        kernel_error = None
        if kernel_check:
            dXdp = model.design_velocity(r)
            reference = np.zeros(param.n)
            for c in range(model.n_cases):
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
        model: FixedMeshPlate,
        r: np.ndarray,
        variables: list[int],
        eps: float = 1e-5) -> dict:
    """K_i u_c vs finite differences of stiffness at fixed u (doc 7.3)."""

    from model import _build_csr_pattern

    free = model.free_dofs
    result = model.evaluate(r)
    entry = model._entry(r)
    model._ensure_quadrature(entry)
    results = {}
    for ell in variables:
        r_plus = r.copy()
        r_minus = r.copy()
        r_plus[ell] += eps
        r_minus[ell] -= eps
        K_plus = model.stiffness(r_plus)
        K_minus = model.stiffness(r_minus)
        fd = (K_plus - K_minus) / (2.0 * eps)

        # Reference dK via the vectorized element derivative
        # (restricted to the free DOFs, matching model.stiffness).
        dK = _assemble_stiffness_derivative(model, entry, ell)
        dK = dK[free][:, free]
        results[f"r_{ell}"] = {
            "relative_error": float(
                abs(dK - fd).sum() / max(abs(fd).sum(), 1e-300)
            ),
        }
    return results


def _assemble_stiffness_derivative(
        model: FixedMeshPlate, entry, ell: int):
    """Sparse dK/dr_ell via the vectorized element terms."""

    from scipy.sparse import csr_matrix

    model._ensure_quadrature(entry)
    dXdp = model.design_velocity(r=None)
    dXe = dXdp[model.mesh.conn_rows][:, :, :, ell]
    terms = model._velocity_terms(entry.qp, dXe)
    dKe = np.zeros((model.mesh.n_elements, 18, 18))
    D = model.D
    for term in terms:
        DB = np.matmul(D, term["B"])
        Qe = np.matmul(term["B"].transpose(0, 2, 1), DB)
        R = np.matmul(term["Bdot"].transpose(0, 2, 1), DB)
        dKe += term["w"] * (
            term["j"][:, None, None]
            * (R + np.transpose(R, (0, 2, 1)))
            + term["jdot"][:, None, None] * Qe
        )
    indices, indptr, slot, nnz = model._assembly_pattern
    data = np.bincount(slot, weights=dKe.ravel(), minlength=nnz)
    return csr_matrix(
        (data, indices, indptr), shape=(model.n_dof, model.n_dof)
    )


# ---------------------------------------------------------------------------
# Test 4: Hessian operators and kernels
# ---------------------------------------------------------------------------

def verify_hessian_operators(
        model: FixedMeshPlate,
        param: PlateParameterization,
        r: np.ndarray,
        seed: int = 2026,
        n_vectors: int = 10) -> dict:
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
    U = null_space(param.volume_weight[None, :])
    reduced = np.linalg.eigvalsh(
        U.T @ (H + lam * np.eye(param.n)) @ U
    )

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


def lanczos_extreme_eigenvalues(
        matvec, n: int, iterations: int = 60, seed: int = 2026
        ) -> dict:
    """Lanczos/Ritz extreme eigenvalue estimates for large n (doc 7.4)."""

    rng = np.random.default_rng(seed)
    q = rng.standard_normal(n)
    q /= np.linalg.norm(q)
    Q = np.zeros((iterations + 1, n))
    Q[0] = q
    alpha = np.zeros(iterations)
    beta = np.zeros(iterations + 1)
    for k in range(iterations):
        w = matvec(Q[k])
        alpha[k] = float(Q[k] @ w)
        w = w - alpha[k] * Q[k] - beta[k] * Q[k - 1] if k > 0 \
            else w - alpha[k] * Q[k]
        beta[k + 1] = float(np.linalg.norm(w))
        if beta[k + 1] < 1e-14 or k == iterations - 1:
            iterations = k + 1
            break
        Q[k + 1] = w / beta[k + 1]
    T = np.diag(alpha[:iterations])
    for k in range(iterations - 1):
        T[k, k + 1] = T[k + 1, k] = beta[k + 1]
    eigenvalues = np.linalg.eigvalsh(T)
    return {
        "method": f"Lanczos ({iterations} iterations)",
        "lambda_min_estimate": float(eigenvalues[0]),
        "lambda_max_estimate": float(eigenvalues[-1]),
        "condition_estimate": float(
            eigenvalues[-1] / max(eigenvalues[0], 1e-300)
        ),
    }


def compare_reduced_kernels(
        model: FixedMeshPlate,
        param: PlateParameterization,
        r: np.ndarray,
        active_indices: tuple[int, ...] = (),
        seed: int = 2026) -> dict:
    """All three kernels on identical A, q, working set and RHS (doc
    7.5), compared with Cholesky."""

    from qp import conjugate_gradient

    n = param.n
    hessian = model.explicit_hessian(r)
    H = hessian["H"]
    options = OptimizationOptions()
    probes = probe_vectors(n, options.probe_count, options.probe_seed)
    trace = trace_probe_estimate(H=H, probes=probes)
    lam = regularization_from_trace(trace["value"], n, options)
    A = H + lam * np.eye(n)
    g = np.asarray(
        model.evaluate(r, products=True).gradient, dtype=float
    )

    r_modified = r.copy()
    for i in active_indices:
        r_modified[i] = (
            param.lower if i % 2 == 0 else param.upper
        )
    r_modified = project_feasible(
        r_modified, param.volume_weight, param.lower, param.upper
    )

    W = np.zeros(n, dtype=np.int8)
    for i in active_indices:
        W[i] = -1 if r_modified[i] <= param.lower + 1e-9 else 1
    free = np.flatnonzero(W == 0)
    a_F = param.volume_weight[free]
    null = NullSpace(a_F)

    q = g.copy()  # d = 0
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

    def reduced_matvec(w, free=free, null=null):
        v_global = np.zeros(n)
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
        "passed": (
            residual_direct <= 1e-8
            and cg_explicit.residual <= 1e-8
            and cg_matrix_free.residual <= 1e-8
        ),
    }


# ---------------------------------------------------------------------------
# Test 5: exact directional Hessian (omitted-term diagnostic)
# ---------------------------------------------------------------------------

def verify_directional_hessian(
        model: FixedMeshPlate,
        param: PlateParameterization,
        r: np.ndarray,
        directions: np.ndarray,
        eps: float = 1e-3) -> dict:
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
    ratios = [
        entry["ratio"] for entry in results
        if entry["ratio"] is not None
    ]
    return {
        "eps": eps,
        "directions": results,
        "mean_ratio": (
            float(np.mean(ratios)) if ratios else None
        ),
    }


# ---------------------------------------------------------------------------
# Test 6: projection and QP validation
# ---------------------------------------------------------------------------

def verify_qp_against_slsqp(
        param: PlateParameterization,
        rng: np.random.Generator,
        n_problems: int = 15) -> dict:
    n = param.n
    a = param.volume_weight
    worst_distance = 0.0
    worst_kkt = 0.0
    worst_equality = 0.0
    failures = 0
    for _ in range(n_problems):
        B = rng.standard_normal((n, n))
        A = B @ B.T + 0.5 * np.eye(n)
        g = rng.standard_normal(n)
        z = rng.uniform(param.lower, param.upper, n)
        r = project_feasible(z, a, param.lower, param.upper)

        d_qp, info = solve_active_set_qp(
            g, r, a, param.lower, param.upper,
            A=A, kernel="cholesky",
        )

        def objective(d):
            return float(g @ d + 0.5 * d @ (A @ d))

        bounds = [
            (param.lower - r[i], param.upper - r[i]) for i in range(n)
        ]
        sol = minimize(
            lambda d: objective(d), np.zeros(n),
            jac=lambda d: g + A @ d,
            method="SLSQP",
            bounds=bounds,
            constraints=[{
                "type": "eq",
                "fun": lambda d: float(a @ d),
                "jac": lambda d: a,
            }],
            options={"ftol": 1e-14, "maxiter": 500},
        )
        worst_distance = max(
            worst_distance,
            float(np.linalg.norm(d_qp - sol.x)),
        )
        worst_kkt = max(worst_kkt, info.kkt_violation)
        worst_equality = max(worst_equality, info.equality_residual)
        if info.status != "optimal":
            failures += 1

    return {
        "n_problems": n_problems,
        "max_solution_distance": worst_distance,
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
    """Doc section 6.5: accepted steps reduce F and stay feasible."""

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
        param, np.random.default_rng(seed), n_checks=100
    )


def verify_chunked_products(
        model: FixedMeshPlate, r: np.ndarray) -> dict:
    """Local-support chunked products vs the per-variable reference."""

    entry = model._entry(r)
    model._ensure_quadrature(entry)
    Ue = entry.u_full[model.element_dofs]
    dXdp = model.design_velocity(r)
    Q_ref = model._sensitivity_products(entry.qp, dXdp, Ue)
    Q_chunk = model._sensitivity_products_chunked(entry.qp, dXdp, Ue)
    error = float(
        np.linalg.norm(Q_ref - Q_chunk)
        / max(np.linalg.norm(Q_ref), 1e-300)
    )
    return {
        "relative_error": error,
        "chunk_size": model._products_chunk,
        "n_chunks": len(model._chunks),
        "passed": error < 1e-10,
    }
