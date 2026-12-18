"""Parts D and E - direct, iterative and matrix-free update solvers.

Compares the regularized update solves ``A dp = b`` (doc sections 12-
16):

- explicit direct: Cholesky factorization + two triangular solves,
- explicit iterative: standalone CG on the assembled matrix,
- matrix-free iterative: CG on the operator
  ``A v = 2 Q^T K^{-1} (Q v) + lambda v`` reusing one sparse
  factorization of K,

including true-residual/solution-error verification, the theoretical
energy-norm bound, matrix-free operator equivalence on random vectors,
and a fair timing benchmark with warmup and repeated measurements.
"""
from __future__ import annotations

import time

import numpy as np

from conjugate_gradient import cg, cg_error_metrics, theoretical_bound
from construct_hessian import approximate_hessian
from matrix_free_operator import make_matrix_free_operator
from model import FixedMeshCantilever
from test_cases import CaseSpec
from verify_matrix_properties import solve_direct_cholesky


def build_system(case: CaseSpec, model: FixedMeshCantilever, p, beta: float):
    """A = H~ + lambda I, b = -g at one design (doc section 10)."""

    hessian = approximate_hessian(case, model, np.asarray(p, dtype=float))
    H = 0.5 * (hessian["H"] + hessian["H"].T)
    n = H.shape[0]
    scale = float(np.trace(H)) / n
    lam = beta * scale
    A = H + lam * np.eye(n)
    b = -np.asarray(hessian["gradient"], dtype=float)
    return {
        "A": A,
        "b": b,
        "H": H,
        "lambda": lam,
        "scale": scale,
        "Q": hessian["Q"],
        "K": hessian["K"],
        "gradient": hessian["gradient"],
        "compliance": hessian["compliance"],
        "solve_residual": hessian["solve_residual"],
        "hessian_symmetry_error": hessian["symmetry_error"],
    }


def explicit_cg_runs(
        A: np.ndarray,
        b: np.ndarray,
        x_direct: np.ndarray,
        tolerances: list[float]) -> list[dict]:
    """Instrumented explicit CG runs (verification metrics, not timing)."""

    runs = []
    for tau in tolerances:
        result = cg(A.__matmul__, b, tol=tau, store_iterates=True)
        metrics = cg_error_metrics(result, A, b, x_direct)
        metrics["tolerance"] = tau
        metrics["recursive_history"] = result.history
        metrics["energy_norm_history"] = metrics.pop(
            "energy_norm_error_history", []
        )
        runs.append(metrics)
    return runs


def matrix_free_equivalence(
        A: np.ndarray,
        Q: np.ndarray,
        solve_K,
        lam: float,
        n_vectors: int,
        seed: int) -> dict:
    """E_matvec = ||A v - A_MF v|| / ||A v|| on random vectors (doc §16)."""

    operator = make_matrix_free_operator(Q, solve_K, lam)
    rng = np.random.default_rng(seed)
    errors = []
    for _ in range(n_vectors):
        v = rng.standard_normal(A.shape[0])
        explicit = A @ v
        matrix_free = operator.matvec(v)
        norm = float(np.linalg.norm(explicit))
        errors.append(
            float(np.linalg.norm(explicit - matrix_free)) / max(norm, 1e-300)
        )
    return {
        "n_vectors": n_vectors,
        "seed": seed,
        "errors": errors,
        "max_error": float(np.max(errors)),
        "median_error": float(np.median(errors)),
    }


def matrix_free_cg_runs(
        A: np.ndarray,
        b: np.ndarray,
        x_direct: np.ndarray,
        Q: np.ndarray,
        solve_K,
        lam: float,
        tolerances: list[float]) -> list[dict]:
    """Instrumented matrix-free CG runs (verification metrics)."""

    operator = make_matrix_free_operator(Q, solve_K, lam)
    runs = []
    for tau in tolerances:
        operator.reset_counts()
        result = cg(operator.matvec, b, tol=tau, store_iterates=True)
        metrics = cg_error_metrics(result, A, b, x_direct)
        metrics["tolerance"] = tau
        metrics["recursive_history"] = result.history
        metrics["energy_norm_history"] = metrics.pop(
            "energy_norm_error_history", []
        )
        metrics["inner_rhs_solves"] = operator.inner_rhs_solves
        runs.append(metrics)
    return runs


def solver_table_rows(
        case_name: str,
        config: str,
        beta: float,
        direct: dict,
        explicit_runs: list[dict],
        matrix_free_runs: list[dict]) -> list[dict]:
    """The required results table of doc section 14 (per design/lambda)."""

    rows = [{
        "case": case_name,
        "config": config,
        "beta": beta,
        "method": "Cholesky",
        "tolerance": None,
        "iterations": 0,
        "matvecs": 0,
        "true_relative_residual": direct["true_relative_residual"],
        "relative_solution_error": 0.0,
        "seconds": (
            direct["factorization_seconds"] + direct["solve_seconds"]
        ),
        "converged": True,
    }]
    for metrics in explicit_runs:
        rows.append({
            "case": case_name,
            "config": config,
            "beta": beta,
            "method": "CG explicit",
            "tolerance": metrics["tolerance"],
            "iterations": metrics["iterations"],
            "matvecs": metrics["matvecs"],
            "true_relative_residual": metrics["true_relative_residual"],
            "relative_solution_error": metrics["relative_solution_error"],
            "seconds": None,  # from the timing benchmark
            "converged": metrics["converged"],
        })
    for metrics in matrix_free_runs:
        rows.append({
            "case": case_name,
            "config": config,
            "beta": beta,
            "method": "CG matrix-free",
            "tolerance": metrics["tolerance"],
            "iterations": metrics["iterations"],
            "matvecs": metrics["matvecs"],
            "true_relative_residual": metrics["true_relative_residual"],
            "relative_solution_error": metrics["relative_solution_error"],
            "seconds": None,
            "converged": metrics["converged"],
        })
    return rows


# ---------------------------------------------------------------------------
# Timing benchmark (doc section 16)
# ---------------------------------------------------------------------------

def _time_call(function, warmup: int, repeats: int) -> dict:
    for _ in range(warmup):
        function()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        samples.append(time.perf_counter() - started)
    return {
        "median_seconds": float(np.median(samples)),
        "min_seconds": float(np.min(samples)),
        "max_seconds": float(np.max(samples)),
        "std_seconds": float(np.std(samples)),
        "samples": samples,
    }


def timing_benchmark(
        case: CaseSpec,
        model: FixedMeshCantilever,
        p,
        beta: float,
        tolerance: float,
        warmup: int,
        repeats: int,
        seed: int) -> dict:
    """Fair timing of the three update solvers at identical inputs.

    Common setup (charged to every method, reported separately): the
    design evaluation ``K`` assembly, factorization, displacement solve
    and sensitivity products ``Q``.  Method-specific setup: the
    explicit methods additionally form ``H~ = 2 Q^T K^{-1} Q`` (one
    batched multi-RHS solve); the matrix-free method uses the operator
    directly.  The regularization uses a common preselected dimensional
    ``lambda`` derived from the explicit Hessian at the benchmark design
    (disclosed; doc section 16).
    """

    p = np.asarray(p, dtype=float)
    result = model.evaluate(p, products=True)
    Q = result.stiffness_sensitivity_products
    g = np.asarray(result.gradient, dtype=float)
    n = case.n_design

    hessian_data = approximate_hessian(case, model, p)
    H = 0.5 * (hessian_data["H"] + hessian_data["H"].T)
    scale = float(np.trace(H)) / n
    lam = beta * scale
    A = H + lam * np.eye(n)
    b = -g
    factor = model.factorization(p)

    # ---- explicit setup: H~ formation ---------------------------------
    def form_hessian():
        Z = model.solve_reduced(p, Q)
        return 2.0 * (Q.T @ Z)

    explicit_setup = _time_call(form_hessian, warmup, repeats)

    # ---- direct solve --------------------------------------------------
    def direct_solve():
        return solve_direct_cholesky(A, b)

    direct = direct_solve()
    direct_timing = _time_call(direct_solve, warmup, repeats)

    # ---- explicit CG ---------------------------------------------------
    cg_instrumented = cg(A.__matmul__, b, tol=tolerance,
                         store_iterates=False)
    explicit_cg_timing = _time_call(
        lambda: cg(A.__matmul__, b, tol=tolerance, store_iterates=False),
        warmup, repeats,
    )

    # ---- matrix-free CG ------------------------------------------------
    operator = make_matrix_free_operator(Q, factor.solve, lam)
    operator.reset_counts()
    matrix_free_instrumented = cg(operator.matvec, b, tol=tolerance,
                                  store_iterates=False)
    matrix_free_rhs_solves = operator.inner_rhs_solves
    matrix_free_timing = _time_call(
        lambda: cg(operator.matvec, b, tol=tolerance,
                   store_iterates=False),
        warmup, repeats,
    )

    # ---- common setup timing -----------------------------------------
    # The common setup (K assembly + factorization + displacement solve
    # + sensitivity products Q) is charged to every method and reported
    # separately.  It is measured last, on distinct fresh designs
    # (offset by 1e-9 mm), so every sample is a genuine cold evaluation
    # rather than a cache hit.
    common_setup_samples = []
    for k in range(warmup + repeats):
        scratch = p + (k + 1) * 1e-9 * np.ones(n)
        started = time.perf_counter()
        model.evaluate(scratch, products=True)
        common_setup_samples.append(time.perf_counter() - started)
    common_setup = {
        "median_seconds": float(np.median(common_setup_samples)),
        "min_seconds": float(np.min(common_setup_samples)),
        "max_seconds": float(np.max(common_setup_samples)),
        "std_seconds": float(np.std(common_setup_samples)),
        "samples": common_setup_samples,
    }

    return {
        "beta": beta,
        "tolerance": tolerance,
        "lambda": lam,
        "scale": scale,
        "warmup": warmup,
        "repeats": repeats,
        "common_setup": common_setup,
        "explicit_hessian_setup": explicit_setup,
        "direct_factorization_seconds": direct["factorization_seconds"],
        "direct_solve_seconds": direct["solve_seconds"],
        "direct_total_timing": direct_timing,
        "explicit_cg_timing": explicit_cg_timing,
        "explicit_cg_iterations": cg_instrumented.iterations,
        "matrix_free_timing": matrix_free_timing,
        "matrix_free_iterations": matrix_free_instrumented.iterations,
        "matrix_free_matvecs": matrix_free_instrumented.matvec_count,
        "matrix_free_inner_rhs_solves": matrix_free_rhs_solves,
        "model_stats_during_benchmark": model.stats(),
    }


def cg_bound_comparison(
        A: np.ndarray,
        b: np.ndarray,
        x_direct: np.ndarray,
        tolerance: float,
        condition_number: float) -> dict:
    """Energy-norm error history vs the theoretical bound (doc 14.1)."""

    result = cg(A.__matmul__, b, tol=tolerance, store_iterates=True)
    metrics = cg_error_metrics(result, A, b, x_direct)
    history = metrics["energy_norm_error_history"]
    bounds = [
        theoretical_bound(condition_number, m) for m in range(len(history))
    ]
    return {
        "tolerance": tolerance,
        "condition_number": condition_number,
        "iterations": result.iterations,
        "energy_norm_history": history,
        "theoretical_bound": bounds,
        "recursive_residual_history": result.history,
    }
