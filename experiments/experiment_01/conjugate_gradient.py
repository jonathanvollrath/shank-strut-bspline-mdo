"""Standalone conjugate gradient solver (doc Part D, section 13).

Implements the reference algorithm of
``docs/experiment_01_cantilever_verification.md`` section 13 with
instrumentation: every matrix-vector product is counted (including
true-residual checks), iterates are stored for error verification, and
the recursively computed residual is validated against the true
residual before convergence is reported.  The routine accepts a
matrix-vector function so the same implementation serves the explicit
(``A @ v``) and matrix-free (Part E) operators.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class CGResult:
    """Result of one conjugate gradient solve."""

    x: np.ndarray                       # solution
    iterates: list[np.ndarray]          # x_0, x_1, ...
    history: list[float]                # recursive rel. residual norm
    converged: bool
    iterations: int                     # accepted iterations (matvecs)
    matvec_count: int                   # total operator applications
    true_residual_history: list[float] = field(default_factory=list)
    restarts: int = 0


class CGCounter:
    """Wrapper counting operator applications."""

    def __init__(self, matvec: Callable[[np.ndarray], np.ndarray]):
        self._matvec = matvec
        self.count = 0

    def __call__(self, v: np.ndarray) -> np.ndarray:
        self.count += 1
        return self._matvec(v)


def cg(
        matvec: Callable[[np.ndarray], np.ndarray],
        b: np.ndarray,
        tol: float = 1e-8,
        maxiter: int | None = None,
        store_iterates: bool = True,
) -> CGResult:
    """Solve A x = b with conjugate gradient (A SPD, via ``matvec``).

    Follows the doc's core algorithm: zero start vector, recursive
    residual, Polak-Ribiere-free Fletcher-Reeves beta, restart when the
    recursive residual is overly optimistic, and nonpositive curvature
    is an arithmetic error.
    """

    b = np.asarray(b, dtype=float)
    x = np.zeros_like(b)
    bnorm = np.linalg.norm(b)
    if bnorm == 0:
        return CGResult(x, [x.copy()], [0.0], True, 0, 0, [0.0], 0)
    if maxiter is None:
        maxiter = max(20, 10 * b.size)

    counter = CGCounter(matvec)

    r = b.copy()  # x starts at zero
    d = r.copy()
    rr = r @ r
    iterates = [x.copy()] if store_iterates else []
    history = [np.linalg.norm(r) / bnorm]
    true_history: list[float] = []

    if history[-1] <= tol:
        return CGResult(x, iterates or [x.copy()], history, True, 0,
                        counter.count, [history[-1]], 0)

    iterations = 0
    restarts = 0
    for _ in range(maxiter):
        Ad = counter(d)
        iterations += 1
        curvature = d @ Ad
        if not np.isfinite(curvature) or curvature <= 0:
            raise ArithmeticError(
                "CG encountered nonpositive curvature "
                f"(curvature = {curvature!r}); the operator is not "
                "positive definite for this direction."
            )
        alpha = rr / curvature
        x = x + alpha * d
        r = r - alpha * Ad
        rr_new = r @ r
        if store_iterates:
            iterates.append(x.copy())
        history.append(np.sqrt(rr_new) / bnorm)

        if history[-1] <= tol:
            # Independently check the true residual in floating point.
            r_true = b - counter(x)
            true_history.append(float(np.linalg.norm(r_true) / bnorm))
            if np.linalg.norm(r_true) / bnorm <= tol:
                return CGResult(x, iterates or [x.copy()], history, True,
                                iterations, counter.count,
                                true_history, restarts)
            # Restart if the recursive residual was overly optimistic.
            r = r_true
            d = r.copy()
            rr = r @ r
            restarts += 1
            continue

        d = r + (rr_new / rr) * d
        rr = rr_new

    r_true = b - counter(x)
    true_history.append(float(np.linalg.norm(r_true) / bnorm))
    converged = np.linalg.norm(r_true) / bnorm <= tol
    return CGResult(x, iterates or [x.copy()], history, converged,
                    iterations, counter.count, true_history, restarts)


def cg_error_metrics(
        result: CGResult,
        A: np.ndarray,
        b: np.ndarray,
        x_direct: np.ndarray) -> dict:
    """Post-solve verification metrics (doc section 14).

    True relative residual, relative solution error and the energy-norm
    error history of the stored iterates.
    """

    x = result.x
    bnorm = np.linalg.norm(b)
    metrics = {
        "iterations": result.iterations,
        "matvecs": result.matvec_count,
        "converged": result.converged,
        "true_relative_residual": float(np.linalg.norm(b - A @ x) / bnorm),
        "relative_solution_error": (
            float(np.linalg.norm(x - x_direct) / np.linalg.norm(x_direct))
            if np.linalg.norm(x_direct) > 0 else float("nan")
        ),
    }

    if result.iterates:
        x0 = result.iterates[0]
        denominator = _energy_norm(x0 - x_direct, A)
        metrics["energy_norm_error_history"] = [
            float(_energy_norm(xi - x_direct, A) / denominator)
            if denominator > 0 else float("nan")
            for xi in result.iterates
        ]
    return metrics


def _energy_norm(v: np.ndarray, A: np.ndarray) -> float:
    return float(np.sqrt(max(v @ (A @ v), 0.0)))


def theoretical_bound(kappa: float, m: int) -> float:
    """Exact-arithmetic CG energy-norm error bound (doc section 14.1)."""

    root = np.sqrt(kappa)
    factor = (root - 1.0) / (root + 1.0)
    return 2.0 * factor ** m
