"""Part F - verify optimization behavior (doc sections 17-21).

Four optimization runs per case, all starting from the same zero design
with identical bounds, objective, discretization, stopping rule and
projected-backtracking acceptance strategy (doc section 20):

1. projected gradient descent (no Hessian),
2. regularized approximate Newton, update solved by Cholesky,
3. regularized approximate Newton, update solved by explicit CG,
4. regularized approximate Newton, update solved by matrix-free CG.

Also implements the descent check (section 17), bounded updates with
projected backtracking (section 18), predicted-vs-actual objective
change (section 19), the projected-gradient convergence mapping
(section 21) and the scalar sweep of Case A (section 2.1).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from conjugate_gradient import cg
from matrix_free_operator import make_matrix_free_operator
from model import FixedMeshCantilever, InvalidMeshError
from test_cases import CaseSpec
from verify_matrix_properties import solve_direct_cholesky

RUN_METHODS = (
    "projected_gradient",
    "newton_cholesky",
    "newton_cg_explicit",
    "newton_cg_matrix_free",
)

METHOD_TITLES = {
    "projected_gradient": "Projected gradient descent",
    "newton_cholesky": "Regularized approximate Newton (Cholesky)",
    "newton_cg_explicit": "Regularized approximate Newton (explicit CG)",
    "newton_cg_matrix_free": (
        "Regularized approximate Newton (matrix-free CG)"
    ),
}


@dataclass
class OptimizationOptions:
    beta: float                      # regularization beta
    cg_tolerance: float              # CG tolerance for Newton updates
    max_iterations: int
    armijo_c1: float
    max_backtrack_trials: int
    pg_relative_tolerance: float
    pg_absolute_tolerance: float     # N
    projected_gradient_gamma: float  # mm/N
    newton_initial_step: float
    pgd_initial_step_rule: str       # documented rule description

    @staticmethod
    def from_experiment_config(config: dict) -> "OptimizationOptions":
        part_f = config.get("part_f", {}) or {}
        return OptimizationOptions(
            beta=float(part_f.get("newton_beta", 1e-4)),
            cg_tolerance=float(part_f.get("newton_cg_tolerance", 1e-8)),
            max_iterations=int(part_f.get("max_iterations", 100)),
            armijo_c1=float(part_f.get("armijo_c1", 1e-4)),
            max_backtrack_trials=int(
                part_f.get("max_backtrack_trials", 30)
            ),
            pg_relative_tolerance=float(
                part_f.get("pg_relative_tolerance", 1e-6)
            ),
            pg_absolute_tolerance=float(
                part_f.get("pg_absolute_tolerance", 1e-6)
            ),
            projected_gradient_gamma=float(
                part_f.get("projected_gradient_gamma", 1.0)
            ),
            newton_initial_step=float(part_f.get("newton_initial_step", 1.0)),
            pgd_initial_step_rule=str(
                part_f.get("pgd_initial_step_rule", "J0/||g0||^2")
            ),
        )


@dataclass
class OptimizationRecord:
    """Record of one optimization run (doc section 20)."""

    method: str
    case: str
    iterations: list[dict] = field(default_factory=list)
    status: str = "not run"
    converged: bool = False
    final_p: np.ndarray | None = None
    final_objective: float | None = None
    initial_objective: float | None = None
    total_seconds: float | None = None
    model_stats: dict | None = None
    fallback_events: int = 0
    rejected_trials: int = 0
    accepted_steps: int = 0
    final_pg_norm: float | None = None
    final_pg_relative: float | None = None


def projected_gradient(
        p: np.ndarray,
        g: np.ndarray,
        bounds: tuple[float, float],
        gamma: float) -> np.ndarray:
    """Projected-gradient mapping (doc section 21)."""

    lower, upper = bounds
    return (p - np.clip(p - gamma * g, lower, upper)) / gamma


def _pg_norm(p, g, bounds, gamma) -> float:
    return float(
        np.linalg.norm(projected_gradient(p, g, bounds, gamma))
    )


def _projected_backtracking(
        model: FixedMeshCantilever,
        case: CaseSpec,
        p: np.ndarray,
        g: np.ndarray,
        J: float,
        direction: np.ndarray,
        alpha: float,
        options: OptimizationOptions) -> dict:
    """Projected backtracking line search (doc section 18).

    Accept a feasible nonzero step ``s`` with ``g^T s < 0`` and
    ``J(p_trial) <= J + c1 g^T s``; halve alpha after an unsuccessful
    trial; reject invalid geometry or failed solves.
    """

    lower, upper = case.bounds
    trials = 0
    alpha_used = None
    while trials < options.max_backtrack_trials:
        p_trial = np.clip(p + alpha * direction, lower, upper)
        s = p_trial - p
        alpha_used = alpha
        trials += 1
        if float(np.linalg.norm(s)) == 0.0:
            alpha *= 0.5
            continue
        g_s = float(g @ s)
        if g_s >= 0.0:
            # The projected displacement is not a descent step (doc
            # section 18: at a bound, descent of the raw direction does
            # not imply descent of its projected displacement).  The
            # acceptance rule fails regardless of J, so no structural
            # evaluation is spent on this trial.
            alpha *= 0.5
            continue
        try:
            J_trial = model.evaluate(
                p_trial, derivatives=False
            ).compliance
        except InvalidMeshError:
            # Invalid geometry: reject the trial (doc section 18).
            alpha *= 0.5
            continue
        if J_trial <= J + options.armijo_c1 * g_s:
            return {
                "accepted": True,
                "p_new": p_trial,
                "s": s,
                "J_new": J_trial,
                "alpha": alpha_used,
                "trials": trials,
                "g_s": g_s,
            }
        alpha *= 0.5

    return {
        "accepted": False,
        "p_new": None,
        "s": None,
        "J_new": None,
        "alpha": alpha_used,
        "trials": trials,
        "g_s": None,
    }


def _newton_direction(
        model: FixedMeshCantilever,
        case: CaseSpec,
        p: np.ndarray,
        result,
        options: OptimizationOptions,
        method: str) -> tuple[np.ndarray, dict]:
    """Solve (2 Q^T K^{-1} Q + lambda I) dp = -g (doc sections 10-15)."""

    Q = result.stiffness_sensitivity_products
    K = model.stiffness(p)
    g = np.asarray(result.gradient, dtype=float)

    Z = model.solve_reduced(p, Q)
    H = 2.0 * (Q.T @ Z)
    H = 0.5 * (H + H.T)
    n = case.n_design
    scale = float(np.trace(H)) / n
    lam = options.beta * scale
    A = H + lam * np.eye(n)
    b = -g

    info = {
        "hessian_scale": scale,
        "lambda": lam,
        "KZ_residual": float(
            np.linalg.norm(K @ Z - Q) / max(np.linalg.norm(Q), 1e-300)
        ),
        "H": H,  # unregularized approximate model (doc section 19)
    }

    if method == "newton_cholesky":
        direct = solve_direct_cholesky(A, b)
        info["update_residual"] = direct["true_relative_residual"]
        return direct["x"], info

    if method == "newton_cg_explicit":
        run = cg(A.__matmul__, b, tol=options.cg_tolerance)
        info["update_residual"] = float(
            np.linalg.norm(b - A @ run.x) / max(np.linalg.norm(b), 1e-300)
        )
        info["update_iterations"] = run.iterations
        info["update_converged"] = run.converged
        return run.x, info

    if method == "newton_cg_matrix_free":
        factor = model.factorization(p)
        operator = make_matrix_free_operator(Q, factor.solve, lam)
        run = cg(operator.matvec, b, tol=options.cg_tolerance)
        info["update_residual"] = float(
            np.linalg.norm(b - A @ run.x) / max(np.linalg.norm(b), 1e-300)
        )
        info["update_iterations"] = run.iterations
        info["update_converged"] = run.converged
        info["update_matvecs"] = run.matvec_count
        return run.x, info

    raise ValueError(f"Unknown update method '{method}'.")


def run_optimization(
        model: FixedMeshCantilever,
        case: CaseSpec,
        method: str,
        options: OptimizationOptions) -> OptimizationRecord:
    """One bounded optimization run (doc sections 17-21)."""

    if method not in RUN_METHODS:
        raise ValueError(f"Unknown method '{method}'.")

    model.reset_stats()
    started = time.perf_counter()

    p = np.zeros(case.n_design)

    record = OptimizationRecord(method=method, case=case.name)
    result = model.evaluate(
        p, derivatives=True, products=(method != "projected_gradient")
    )
    J = result.compliance
    g = np.asarray(result.gradient, dtype=float)
    record.initial_objective = J

    gamma = options.projected_gradient_gamma
    pg0 = _pg_norm(p, g, case.bounds, gamma)
    if pg0 == 0.0:
        record.status = "initial design first-order stationary"
        record.converged = True
        record.final_p = p.copy()
        record.final_objective = J
        record.total_seconds = time.perf_counter() - started
        record.model_stats = model.stats()
        record.final_pg_norm = 0.0
        record.final_pg_relative = 0.0
        return record

    # Documented PGD initial step scaling (mm/N, dimensionally the
    # inverse of a curvature scale); retained between iterations and
    # doubled when the previous line search accepted on its first trial.
    alpha = J / float(g @ g)
    alpha_initial = alpha

    for iteration in range(options.max_iterations):
        pg = _pg_norm(p, g, case.bounds, gamma)
        relative = pg / pg0
        entry = {
            "iteration": iteration,
            "p": p.tolist(),
            "J": J,
            "pg_norm": pg,
            "pg_relative": relative,
        }

        if (
            relative <= options.pg_relative_tolerance
            or pg <= options.pg_absolute_tolerance
        ):
            record.status = "projected-gradient criterion satisfied"
            record.converged = True
            entry["elapsed"] = time.perf_counter() - started
            record.iterations.append(entry)
            break

        if method == "projected_gradient":
            line_result = _projected_backtracking(
                model, case, p, g, J, -g, alpha, options
            )
            H = None
        else:
            result = model.evaluate(p, products=True)
            J = result.compliance
            g = np.asarray(result.gradient, dtype=float)
            dp, newton_info = _newton_direction(
                model, case, p, result, options, method
            )
            H = newton_info.pop("H")
            entry.update(newton_info)
            descent = float(g @ dp)
            entry["newton_descent"] = descent

            if descent < 0.0:
                # Doc section 17: descent checked numerically before
                # updating the geometry (also for inexact CG solves).
                line_result = _projected_backtracking(
                    model, case, p, g, J, dp,
                    options.newton_initial_step, options,
                )
            else:
                line_result = None

            if line_result is None or not line_result["accepted"]:
                # Projected Newton direction failed: fall back to a
                # suitably scaled projected negative-gradient direction
                # with the same acceptance rule (doc section 18).
                record.fallback_events += 1
                entry["fallback"] = True
                line_result = _projected_backtracking(
                    model, case, p, g, J, -g, J / float(g @ g), options
                )

        record.rejected_trials += (
            line_result["trials"] - (1 if line_result["accepted"] else 0)
        )
        entry["line_search_trials"] = line_result["trials"]
        entry["alpha"] = line_result["alpha"]

        if not line_result["accepted"]:
            entry["status"] = "line-search failure"
            entry["elapsed"] = time.perf_counter() - started
            record.iterations.append(entry)
            record.status = (
                "line-search failure (projected-gradient norm reported; "
                "not labeled convergence)"
            )
            record.converged = False
            break

        s = line_result["s"]
        J_new = line_result["J_new"]
        record.accepted_steps += 1

        entry["accepted"] = True
        entry["J_new"] = J_new
        entry["step_norm"] = float(np.linalg.norm(s))

        if H is not None:
            # Predicted vs actual objective change (doc section 19) with
            # the unregularized approximate quadratic model.
            predicted = float(g @ s + 0.5 * s @ (H @ s))
            actual = J_new - J
            entry["dJ_predicted"] = predicted
            entry["dJ_actual"] = actual
            entry["rho"] = (
                actual / predicted if abs(predicted) > 1e-15 else None
            )

        # PGD step-size update rule.
        if method == "projected_gradient":
            if line_result["trials"] == 1:
                alpha = min(2.0 * line_result["alpha"], 10.0 * alpha_initial)
            else:
                alpha = line_result["alpha"]

        p = line_result["p_new"]
        J = J_new
        entry["elapsed"] = time.perf_counter() - started
        record.iterations.append(entry)

        # Refresh the gradient (and products for Newton runs) at the
        # accepted design.
        result = model.evaluate(
            p, derivatives=True, products=(method != "projected_gradient")
        )
        g = np.asarray(result.gradient, dtype=float)
    else:
        record.status = "iteration limit reached"
        record.converged = False

    record.final_p = p.copy()
    record.final_objective = J
    record.total_seconds = time.perf_counter() - started
    record.model_stats = model.stats()
    record.final_pg_norm = _pg_norm(p, g, case.bounds, gamma)
    record.final_pg_relative = record.final_pg_norm / pg0
    return record


def scalar_sweep(
        model: FixedMeshCantilever,
        case: CaseSpec,
        points: int = 21) -> list[dict]:
    """Discrete objective sweep for Case A (doc section 2.1)."""

    if case.n_design != 1:
        raise ValueError("The scalar sweep is defined for Case A only.")
    lower, upper = case.bounds
    rows = []
    for p in np.linspace(lower, upper, points):
        result = model.evaluate(np.array([p]), derivatives=False)
        rows.append({
            "p": float(p),
            "compliance": result.compliance,
            "strain_energy": result.strain_energy,
        })
    return rows


def beam_reference(p: float) -> dict:
    """Euler-Bernoulli reference values of the cantilever md."""

    length, height0, thickness = 300.0, 20.0, 2.0
    modulus, force = 70000.0, 5.0
    h = height0 + 2.0 * p
    inertia = thickness * h ** 3 / 12.0
    compliance = force ** 2 * length ** 3 / (3.0 * modulus * inertia)
    return {
        "h": h,
        "inertia": inertia,
        "compliance": compliance,
        "dC_dp": -6.0 * compliance / h,
    }
