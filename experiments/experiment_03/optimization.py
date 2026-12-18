"""Optimization methods with common constraint handling (doc section 6).

Five methods share the feasible initial point, mesh, gradient,
stationarity test, globalization and budget:

- ``pgd``: projected gradient descent, ``d = P_C(r - g) - r``;
- ``bb_pgd``: spectral BB-PGD, ``s = clip(dr.dr / dr.dg, 1e-4, 1e4)``
  for positive denominator, s = 1 otherwise (also initially);
- ``newton_cholesky`` / ``newton_cg_explicit`` /
  ``newton_cg_matrix_free``: the regularized approximate Newton
  subproblem of doc section 6.2 solved with the three kernels of
  section 6.3, reusing experiment 02's tested feasible active-set QP.

Common line search (doc section 6.5): alpha starts at 1 and halves
until ``F_trial <= F + 1e-4 alpha g^T d``; invalid mesh / K rejected;
``g^T d >= 0`` away from stationarity, QP failure or no accepted alpha
above 2^-30 falls back to PGD (logged) or terminates.  Model agreement
``rho = (F - F_trial) / (-alpha g^T d - 0.5 alpha^2 d^T A d)`` is
recorded when the predicted reduction is positive (reported, not used
to change beta).

Convergence: ``||r - P_C(r - g)||_inf <= 1e-7`` with exact relative
volume residual <= 1e-10; milestones 1e-4 / 1e-5 / 1e-6; budgets 2000
accepted steps, 10000 objective evaluations and a common wall-time
limit.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from model import FixedMeshPlate, InvalidMeshError
from parameterization import PlateParameterization
from projection import project_feasible, stationarity_residual
from qp import QPOptions, solve_active_set_qp

METHODS = (
    "pgd",
    "bb_pgd",
    "newton_cholesky",
    "newton_cg_explicit",
    "newton_cg_matrix_free",
)

METHOD_TITLES = {
    "pgd": "PGD (plain, s = 1)",
    "bb_pgd": "BB-PGD (spectral)",
    "newton_cholesky": "Newton-Cholesky",
    "newton_cg_explicit": "Newton-explicit CG",
    "newton_cg_matrix_free": "Newton-matrix-free CG",
}

NEWTON_METHODS = (
    "newton_cholesky",
    "newton_cg_explicit",
    "newton_cg_matrix_free",
)


@dataclass
class OptimizationOptions:
    beta: float = 1e-4                 # lambda = max(beta*trace/n, floor)
    lambda_floor: float = 1e-12
    trace_policy: str = "probe"        # "probe" | "exact"
    probe_count: int = 16
    probe_seed: int = 2026
    armijo_c1: float = 1e-4
    max_backtrack_trials: int = 40
    min_alpha: float = 2.0 ** -30
    residual_tolerance: float = 1e-7
    equality_tolerance: float = 1e-10
    max_accepted_steps: int = 2000
    max_objective_evaluations: int = 10000
    max_wall_seconds: float = 7200.0   # common per-run wall-time limit
    milestone_tolerances: tuple = (1e-4, 1e-5, 1e-6)
    qp: QPOptions = field(default_factory=QPOptions)


@dataclass
class OptimizationRecord:
    method: str
    method_title: str
    mesh_level: str
    m: int
    n: int
    seed_label: str
    status: str = "not run"
    converged: bool = False
    stopped_reason: str = ""
    iterations: list[dict] = field(default_factory=list)
    linear_rows: list[dict] = field(default_factory=list)
    initial_r: np.ndarray | None = None
    final_r: np.ndarray | None = None
    initial_J: float | None = None
    final_J: float | None = None
    J0: float | None = None
    initial_F: float | None = None
    final_F: float | None = None
    final_J_cases: np.ndarray | None = None
    milestones: dict = field(default_factory=dict)
    accepted_steps: int = 0
    attempted_trials: int = 0
    fallback_events: list = field(default_factory=list)
    lambda_history: list = field(default_factory=list)
    trace_history: list = field(default_factory=list)
    cg_histories: list = field(default_factory=list)
    rho_history: list = field(default_factory=list)
    counters: dict | None = None
    phase_times: dict | None = None
    total_seconds: float | None = None
    peak_rss_mb: float | None = None
    final_residual: float | None = None
    final_residual_2norm: float | None = None
    final_equality_error: float | None = None
    objective_gap: float | None = None
    best_reference_F: float | None = None
    budget: int | None = None
    run_dir: str | None = None

    def summary(self) -> dict:
        return {
            "method": self.method,
            "method_title": self.method_title,
            "mesh_level": self.mesh_level,
            "m": self.m,
            "n": self.n,
            "seed_label": self.seed_label,
            "status": self.status,
            "converged": self.converged,
            "stopped_reason": self.stopped_reason,
            "budget": self.budget,
            "J0": self.J0,
            "J_initial": self.initial_J,
            "J_final": self.final_J,
            "J_final_cases": (
                None if self.final_J_cases is None
                else self.final_J_cases.tolist()
            ),
            "F_initial": self.initial_F,
            "F_final": self.final_F,
            "reduction": (
                None if not self.initial_J
                else 1.0 - self.final_J / self.initial_J
            ),
            "final_r": None if self.final_r is None
            else self.final_r.tolist(),
            "final_projected_residual": self.final_residual,
            "final_projected_residual_2norm": self.final_residual_2norm,
            "final_equality_error": self.final_equality_error,
            "accepted_steps": self.accepted_steps,
            "attempted_trials": self.attempted_trials,
            "objective_evaluations": (
                None if self.counters is None
                else self.counters.get("evaluations")
            ),
            "milestones": self.milestones,
            "fallbacks": len(self.fallback_events),
            "fallback_events": self.fallback_events[:20],
            "counters": self.counters,
            "phase_times": self.phase_times,
            "total_seconds": self.total_seconds,
            "peak_rss_mb": self.peak_rss_mb,
            "lambda_first": (
                self.lambda_history[0] if self.lambda_history else None
            ),
            "mean_rho": (
                float(np.mean([r for r in self.rho_history
                               if r is not None]))
                if any(r is not None for r in self.rho_history) else None
            ),
            "cg_iterations_total": sum(
                int(row.get("cg_iterations") or 0)
                for row in self.linear_rows
            ),
            "objective_gap": self.objective_gap,
            "best_reference_F": self.best_reference_F,
            "run_dir": self.run_dir,
        }


# ---------------------------------------------------------------------------
# Trace policies (doc section 6.4)
# ---------------------------------------------------------------------------

_PROBE_CACHE: dict[tuple, np.ndarray] = {}


def probe_vectors(n: int, m: int, seed: int = 2026) -> np.ndarray:
    """Deterministic Rademacher probe vectors, shared across methods
    at a given n (doc section 6.4)."""

    key = (n, m, seed)
    if key not in _PROBE_CACHE:
        rng = np.random.default_rng(seed)
        _PROBE_CACHE[key] = rng.choice([-1.0, 1.0], size=(m, n))
    return _PROBE_CACHE[key]


def trace_probe_estimate(H=None, H_matvec=None, probes=None) -> dict:
    started = time.perf_counter()
    total = 0.0
    matvecs = 0
    for probe in probes:
        if H is not None:
            total += float(probe @ (H @ probe))
        else:
            total += float(probe @ H_matvec(probe))
            matvecs += 1
    return {
        "value": total / len(probes),
        "matvecs": matvecs,
        "probes": len(probes),
        "seconds": time.perf_counter() - started,
    }


def trace_exact(H=None, H_matvec=None, n=None) -> dict:
    started = time.perf_counter()
    if H is not None:
        value = float(np.trace(H))
        matvecs = 0
    else:
        total = 0.0
        for i in range(n):
            column = np.zeros(n)
            column[i] = 1.0
            total += float(H_matvec(column)[i])
        value = total
        matvecs = n
    return {
        "value": value,
        "matvecs": matvecs,
        "probes": 0,
        "seconds": time.perf_counter() - started,
    }


def regularization_from_trace(
        trace_value: float, n: int, options: OptimizationOptions) -> float:
    return max(
        options.beta * float(trace_value) / n, options.lambda_floor
    )


# ---------------------------------------------------------------------------
# The optimization run
# ---------------------------------------------------------------------------

def run_optimization(
        model: FixedMeshPlate,
        param: PlateParameterization,
        method: str,
        options: OptimizationOptions | None = None,
        r0: np.ndarray | None = None,
        seed_label: str = "uniform") -> OptimizationRecord:
    """One optimization run with common constraint handling."""

    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}'.")
    options = options or OptimizationOptions()

    from common import peak_rss_mb

    a = param.volume_weight
    lower, upper = param.lower, param.upper
    n = param.n

    model.reset_stats()
    started = time.perf_counter()

    r = (
        np.ones(n) if r0 is None
        else project_feasible(
            np.asarray(r0, dtype=float), a, lower, upper
        )
    )

    record = OptimizationRecord(
        method=method,
        method_title=METHOD_TITLES[method],
        mesh_level=model.mesh.level,
        m=param.m_x,
        n=n,
        seed_label=seed_label,
        budget=options.max_accepted_steps,
    )
    record.initial_r = r.copy()
    record.J0 = model.J0

    result = model.evaluate(r, products=True)
    J = float(result.compliance)
    F = J / model.J0
    g = np.asarray(result.gradient, dtype=float).copy()
    refresh = result
    record.initial_J = J
    record.initial_F = F

    previous_r = None
    previous_g = None
    accepted_steps = 0
    attempted_trials = 0
    milestone_index = {tol: None for tol in options.milestone_tolerances}
    reference_volume = param.cad_volume(np.ones(n))

    qp_kernel = {
        "newton_cholesky": "cholesky",
        "newton_cg_explicit": "cg_explicit",
        "newton_cg_matrix_free": "cg_matrix_free",
    }.get(method)

    def log_iteration(
            iteration, r_now, J_now, F_now, g_now, residual, residual2,
            equality, step_info=None) -> dict:
        result_now = model.evaluate(r_now)
        row = {
            "iteration": iteration,
            "objective_evaluations": model.counters.evaluations,
            "attempted_trials": attempted_trials,
            "J": J_now,
            "J_case1": float(result_now.compliance_cases[0]),
            "J_case2": (
                float(result_now.compliance_cases[1])
                if model.n_cases > 1 else None
            ),
            "J_case3": (
                float(result_now.compliance_cases[2])
                if model.n_cases > 2 else None
            ),
            "F": F_now,
            "projected_residual": residual,
            "projected_residual_2norm": residual2,
            "equality_error": equality,
            "volume_error_cad": abs(float(a @ r_now) - 1.0),
            "mesh_volume": float(result_now.mesh_volume),
            "mesh_volume_error_rel": (
                float(result_now.mesh_volume) - reference_volume
            ) / reference_volume,
            "min_jacobian": float(result_now.min_jacobian),
            "max_displacement": float(result_now.max_displacement),
            "r_min": float(np.min(r_now)),
            "r_max": float(np.max(r_now)),
            "active_lower": int(np.sum(r_now <= lower + 1e-9)),
            "active_upper": int(np.sum(r_now >= upper - 1e-9)),
            "cumulative_seconds": time.perf_counter() - started,
        }
        if step_info:
            row.update(step_info)
        record.iterations.append(row)
        return row

    def residuals(g_now):
        mapped = r - project_feasible(r - g_now, a, lower, upper)
        return (
            float(np.linalg.norm(mapped, np.inf)),
            float(np.linalg.norm(mapped)),
        )

    status = "not run"
    stopped_reason = ""
    converged = False
    iteration = 0

    while True:
        residual, residual2 = residuals(g)
        equality_error = abs(float(a @ r) - 1.0)
        for tol in options.milestone_tolerances:
            if milestone_index[tol] is None and residual <= tol:
                milestone_index[tol] = {
                    "iteration": iteration,
                    "seconds": time.perf_counter() - started,
                    "residual": residual,
                }
        record.final_residual = residual
        record.final_residual_2norm = residual2
        record.final_equality_error = equality_error

        if (
            residual <= options.residual_tolerance
            and equality_error <= options.equality_tolerance
        ):
            status = "converged"
            stopped_reason = (
                f"projected residual {residual:.3e} <= "
                f"{options.residual_tolerance:g}; equality error "
                f"{equality_error:.3e}"
            )
            converged = True
            log_iteration(iteration, r, J, F, g, residual, residual2,
                          equality_error)
            break

        if accepted_steps >= options.max_accepted_steps:
            status = "budget exhausted"
            stopped_reason = (
                f"max accepted steps ({options.max_accepted_steps}) reached"
            )
            log_iteration(iteration, r, J, F, g, residual, residual2,
                          equality_error)
            break
        if model.counters.evaluations >= options.max_objective_evaluations:
            status = "budget exhausted"
            stopped_reason = (
                f"max objective evaluations "
                f"({options.max_objective_evaluations}) reached"
            )
            log_iteration(iteration, r, J, F, g, residual, residual2,
                          equality_error)
            break
        elapsed = time.perf_counter() - started
        if elapsed >= options.max_wall_seconds:
            status = "budget exhausted"
            stopped_reason = (
                f"wall-time limit ({options.max_wall_seconds:g} s) reached"
            )
            log_iteration(iteration, r, J, F, g, residual, residual2,
                          equality_error)
            break

        # --- direction -------------------------------------------------
        step_info = {}
        fallback_reason = None
        if method == "pgd":
            d = project_feasible(r - g, a, lower, upper) - r
        elif method == "bb_pgd":
            s = 1.0
            if previous_r is not None:
                dr = r - previous_r
                dg = g - previous_g
                denominator = float(dr @ dg)
                if denominator > 0.0:
                    s = float(
                        np.clip(float(dr @ dr) / denominator, 1e-4, 1e4)
                    )
            step_info["bb_step"] = s
            d = project_feasible(r - s * g, a, lower, upper) - r
        else:
            d, newton_info = _newton_direction(
                model, param, method, qp_kernel, r, g, options, record,
                iteration,
            )
            step_info.update({
                "lambda": newton_info["lambda"],
                "trace_value": newton_info["trace_value"],
                "qp_status": newton_info["qp_status"],
                "qp_working_set_iterations": (
                    newton_info["working_set_iterations"]
                ),
                "qp_cg_iterations": newton_info["cg_iterations"],
                "qp_kkt_violation": newton_info["kkt_violation"],
                "free_variables": newton_info["free_variables"],
            })
            if newton_info["qp_status"] != "optimal":
                fallback_reason = (
                    f"QP failed: {newton_info['qp_status']}"
                )
            elif float(g @ d) >= 0.0:
                fallback_reason = (
                    f"QP direction not descent (g.d = {float(g @ d):.3e})"
                )

        if fallback_reason is not None:
            record.fallback_events.append(
                f"iteration {iteration}: {fallback_reason}"
            )
            d = project_feasible(r - g, a, lower, upper) - r
            step_info["fallback"] = 1
        else:
            step_info["fallback"] = 0

        gTd = float(g @ d)
        step_info["gTd"] = gTd
        if gTd >= 0.0:
            status = "line-search failure"
            stopped_reason = (
                f"no descent direction available (g.d = {gTd:.3e})"
            )
            log_iteration(iteration, r, J, F, g, residual, residual2,
                          equality_error, step_info)
            break

        # --- common line search ----------------------------------------
        dAd = newton_A_cache[0]
        alpha, accepted, trial_result, trials, rho = _line_search(
            model, r, d, F, gTd, options, dAd=dAd,
        )
        attempted_trials += trials
        step_info["alpha"] = alpha if accepted else None
        step_info["line_search_trials"] = trials
        step_info["step_norm"] = (
            float(np.linalg.norm(alpha * d)) if accepted else None
        )
        step_info["rho"] = rho

        if not accepted:
            if method in NEWTON_METHODS:
                d_fb = project_feasible(r - g, a, lower, upper) - r
                gTd_fb = float(g @ d_fb)
                record.fallback_events.append(
                    f"iteration {iteration}: line search failed on the "
                    "QP direction; PGD fallback"
                )
                if gTd_fb < 0.0:
                    alpha, accepted, trial_result, trials, _ = _line_search(
                        model, r, d_fb, F, gTd_fb, options,
                    )
                    attempted_trials += trials
                    step_info["fallback"] = 1
                    step_info["alpha"] = alpha if accepted else None
                    step_info["line_search_trials"] += trials
            if not accepted:
                status = "line-search failure"
                stopped_reason = (
                    "no accepted step above 2^-30 (fallback included)"
                )
                log_iteration(iteration, r, J, F, g, residual, residual2,
                              equality_error, step_info)
                break

        # --- accept ----------------------------------------------------
        log_iteration(
            iteration, r, J, F, g, residual, residual2, equality_error,
            step_info,
        )
        previous_r = r.copy()
        previous_g = g.copy()
        r = r + alpha * d
        J = float(trial_result.compliance)
        F = J / model.J0
        accepted_steps += 1
        iteration += 1

        refresh = model.evaluate(r, products=True)
        g = np.asarray(refresh.gradient, dtype=float).copy()
        newton_A_cache[0] = None

    record.status = status
    record.stopped_reason = stopped_reason
    record.converged = converged
    record.final_r = r.copy()
    record.final_J = J
    record.final_F = F
    record.final_J_cases = np.asarray(refresh.compliance_cases).copy()
    record.accepted_steps = accepted_steps
    record.attempted_trials = attempted_trials
    record.milestones = {
        f"residual_{tol:g}": milestone_index[tol]
        for tol in options.milestone_tolerances
    }
    record.rho_history = [
        row.get("rho") for row in record.iterations
    ]
    record.total_seconds = time.perf_counter() - started
    record.counters = model.stats()
    record.phase_times = model.phase_times()
    record.peak_rss_mb = peak_rss_mb()
    return record


# Cache of the last Newton quadratic model (for rho within an
# iteration; reset after each accepted step).
newton_A_cache = [None]


def _line_search(
        model: FixedMeshPlate,
        r: np.ndarray,
        d: np.ndarray,
        F: float,
        gTd: float,
        options: OptimizationOptions,
        dAd: float | None = None):
    """Common line search (doc section 6.5) with rho agreement.

    ``dAd`` is the quadratic model term ``d^T A d`` of the last Newton
    subproblem (when available); the doc's model-agreement ratio
    ``rho = (F - F_trial) / (-alpha g^T d - 0.5 alpha^2 d^T A d)`` is
    recorded when the predicted reduction is positive.
    """

    alpha = 1.0
    trials = 0
    while (
        alpha >= options.min_alpha
        and trials < options.max_backtrack_trials
    ):
        trials += 1
        trial = r + alpha * d
        try:
            result = model.evaluate(trial, linesearch=True)
        except InvalidMeshError:
            alpha *= 0.5
            continue
        F_trial = result.normalized_objective
        if F_trial <= F + options.armijo_c1 * alpha * gTd:
            rho = None
            if dAd is not None:
                predicted_reduction = -(
                    alpha * gTd + 0.5 * alpha * alpha * dAd
                )
                if predicted_reduction > 1e-15:
                    rho = (F - F_trial) / predicted_reduction
            return alpha, True, result, trials, rho
        alpha *= 0.5
    return alpha, False, None, trials, None


def _newton_direction(
        model: FixedMeshPlate,
        param: PlateParameterization,
        method: str,
        kernel: str,
        r: np.ndarray,
        g: np.ndarray,
        options: OptimizationOptions,
        record: OptimizationRecord,
        iteration: int) -> tuple[np.ndarray, dict]:
    """Regularized approximate Newton direction via the feasible QP."""

    n = param.n
    a = param.volume_weight
    started = time.perf_counter()

    if method == "newton_cg_matrix_free":
        operator, Q, result = model.matrix_free_operator(r, 0.0)
        probes = probe_vectors(n, options.probe_count, options.probe_seed)
        if options.trace_policy == "exact":
            trace = trace_exact(H_matvec=operator.matvec, n=n)
        else:
            trace = trace_probe_estimate(
                H_matvec=operator.matvec, probes=probes
            )
        lam = regularization_from_trace(trace["value"], n, options)
        operator.regularization = lam
        with_trace = trace
        d, info = solve_active_set_qp(
            g, r, a, param.lower, param.upper,
            A_matvec=operator.matvec, kernel=kernel,
            options=options.qp, outer_iteration=iteration,
        )
        # Quadratic model term for the doc section 6.5 rho diagnostic
        # (one extra operator application, counted in the RHS work).
        newton_A_cache[0] = (
            float(d @ operator.matvec(d)) if d is not None else None
        )
    else:
        hessian = model.explicit_hessian(r)
        H = hessian["H"]
        probes = probe_vectors(n, options.probe_count, options.probe_seed)
        if options.trace_policy == "exact":
            trace = trace_exact(H=H)
        else:
            trace = trace_probe_estimate(H=H, probes=probes)
        lam = regularization_from_trace(trace["value"], n, options)
        A = H + lam * np.eye(n)
        d, info = solve_active_set_qp(
            g, r, a, param.lower, param.upper,
            A=A, kernel=kernel,
            options=options.qp, outer_iteration=iteration,
        )
        # Quadratic model term for the doc section 6.5 rho diagnostic.
        model_dAd = (
            float(d @ (A @ d)) if d is not None else None
        )
        newton_A_cache[0] = model_dAd

    record.trace_history.append({
        "iteration": iteration,
        "policy": options.trace_policy,
        "value": trace["value"],
        "matvecs": trace["matvecs"],
        "seconds": trace["seconds"],
    })
    record.lambda_history.append(lam)
    record.cg_histories.extend(
        info.cg_histories if info.cg_histories else []
    )

    for row in info.rows:
        row.update({
            "outer_iteration": iteration,
            "lambda": lam,
            "trace_policy": options.trace_policy,
            "trace_value": trace["value"],
            "trace_matvecs": trace["matvecs"],
            "qp_status": info.status,
            "qp_releases": info.releases,
            "qp_blocking_steps": info.blocking_steps,
            "qp_seconds": info.seconds,
            "qp_kkt_violation": info.kkt_violation,
            "qp_equality_residual": info.equality_residual,
        })
        record.linear_rows.append(row)

    return d, {
        "lambda": lam,
        "trace_value": trace["value"],
        "trace_seconds": trace["seconds"],
        "qp_status": info.status,
        "working_set_iterations": info.working_set_iterations,
        "cg_iterations": info.cg_iterations,
        "kkt_violation": info.kkt_violation,
        "free_variables": info.free_variables,
        "seconds": time.perf_counter() - started,
        "condition_estimate": info.condition_number,
    }


# ---------------------------------------------------------------------------
# Per-run output writing (doc section 11)
# ---------------------------------------------------------------------------

ITERATION_FIELDS = (
    "iteration", "objective_evaluations", "attempted_trials", "J",
    "J_case1", "J_case2", "J_case3", "F", "projected_residual",
    "projected_residual_2norm", "equality_error", "volume_error_cad",
    "mesh_volume", "mesh_volume_error_rel", "min_jacobian",
    "max_displacement", "r_min", "r_max", "active_lower", "active_upper",
    "cumulative_seconds", "bb_step", "lambda", "trace_value",
    "qp_status", "qp_working_set_iterations", "qp_cg_iterations",
    "qp_kkt_violation", "free_variables", "fallback", "gTd", "alpha",
    "line_search_trials", "step_norm", "rho",
)

LINEAR_SOLVE_FIELDS = (
    "outer_iteration", "ws_iteration", "free_variables",
    "reduced_dimension", "kernel", "cg_iterations", "cg_residual",
    "condition_estimate", "lambda", "trace_policy", "trace_value",
    "trace_matvecs", "qp_status", "qp_releases", "qp_blocking_steps",
    "qp_seconds", "qp_kkt_violation", "qp_equality_residual",
)


def write_run_outputs(
        record: OptimizationRecord,
        model: FixedMeshPlate,
        param: PlateParameterization,
        options: OptimizationOptions,
        run_path: Path,
        exp_config: dict | None = None) -> dict:
    """Write the per-run output files (doc section 11 layout)."""

    from common import save_csv, save_json_at

    import csv
    import yaml

    run_path = Path(run_path)
    run_path.mkdir(parents=True, exist_ok=True)

    # config_resolved.yaml
    resolved = {
        "method": record.method,
        "method_title": record.method_title,
        "mesh_level": record.mesh_level,
        "mesh_nx_ny_nz": [
            model.mesh.nx, model.mesh.ny, model.mesh.n_z,
        ],
        "m": record.m,
        "n": record.n,
        "seed_label": record.seed_label,
        "options": {
            "beta": options.beta,
            "lambda_floor": options.lambda_floor,
            "trace_policy": options.trace_policy,
            "probe_count": options.probe_count,
            "probe_seed": options.probe_seed,
            "armijo_c1": options.armijo_c1,
            "residual_tolerance": options.residual_tolerance,
            "equality_tolerance": options.equality_tolerance,
            "max_accepted_steps": options.max_accepted_steps,
            "max_objective_evaluations": options.max_objective_evaluations,
            "max_wall_seconds": options.max_wall_seconds,
            "cg_rel_tol": options.qp.cg_rel_tol,
            "cg_abs_tol": options.qp.cg_abs_tol,
            "preconditioner": options.qp.preconditioner,
        },
        "experiment_config": exp_config or {},
    }
    with open(run_path / "config_resolved.yaml", "w",
              encoding="utf-8") as handle:
        yaml.safe_dump(resolved, handle, sort_keys=False)

    # iterations.csv / linear_solves.csv
    save_csv(run_path / "iterations.csv", record.iterations,
             fieldnames=ITERATION_FIELDS)
    linear_path = run_path / "linear_solves.csv"
    if not record.linear_rows:
        with open(linear_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(LINEAR_SOLVE_FIELDS)
    else:
        save_csv(linear_path, record.linear_rows,
                 fieldnames=LINEAR_SOLVE_FIELDS)

    # final_control_points.csv (both linked surfaces)
    param.export_control_points_csv(
        run_path / "final_control_points.csv", record.final_r
    )

    # final_mesh.inp (C3D6 mesh at the final design)
    from calculix import write_mesh_inp

    write_mesh_inp(model, record.final_r, run_path / "final_mesh.inp")

    # displacements_case_*.csv (doc section 11 layout)
    result = model.evaluate(record.final_r)
    X = result.node_coordinates
    U = result.displacements_full.reshape(
        model.n_nodes, 3, model.n_cases
    )
    for c, case in enumerate(model.load_cases):
        lines = ["node,x_mm,y_mm,z_mm,ux_mm,uy_mm,uz_mm"]
        for index, node in enumerate(result.node_ids):
            lines.append(
                f"{int(node)},{X[index, 0]:.9g},{X[index, 1]:.9g},"
                f"{X[index, 2]:.9g},{U[index, 0, c]:.9e},"
                f"{U[index, 1, c]:.9e},{U[index, 2, c]:.9e}"
            )
        (run_path / f"displacements_case{c + 1}.csv").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    # summary.json
    save_json_at(run_path / "summary.json", record.summary())

    # Per-run figures (doc section 11 layout).
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        iterations = [row["iteration"] for row in record.iterations]
        F = [row["F"] for row in record.iterations]
        residual = [
            max(row["projected_residual"], 1e-16)
            for row in record.iterations
        ]
        seconds = [row["cumulative_seconds"] for row in record.iterations]

        figure, axes = plt.subplots(1, 3, figsize=(12, 3.2))
        axes[0].plot(iterations, F)
        axes[0].set_xlabel("outer iteration")
        axes[0].set_ylabel("F = J / J0")
        axes[0].set_title(
            f"{record.method_title} (m = {record.m}, n = {record.n})"
        )
        axes[0].grid(alpha=0.3)
        axes[1].semilogy(iterations, residual)
        axes[1].axhline(1e-7, color="k", ls=":", lw=0.8)
        axes[1].set_xlabel("outer iteration")
        axes[1].set_ylabel("projected residual")
        axes[1].grid(alpha=0.3)
        axes[2].semilogy(seconds, residual)
        axes[2].set_xlabel("cumulative seconds")
        axes[2].set_ylabel("projected residual")
        axes[2].grid(alpha=0.3)
        figure.tight_layout()
        figure.savefig(
            run_path / "figures" / "convergence.png", dpi=130
        )
        plt.close(figure)
    except Exception:  # noqa: BLE001 - figures are best-effort
        pass

    return {"run_dir": str(run_path)}
