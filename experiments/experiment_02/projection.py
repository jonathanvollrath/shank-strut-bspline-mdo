"""Exact Euclidean projection onto the material equality + box set.

Implements doc section 4:

    C = {r : l <= r <= u, a.r = 1}
    P_C(z)[i] = clip(z[i] - theta*a[i], l[i], u[i])

with ``theta`` found by bisection so that ``a.P_C(z) = 1``.  The set
``C`` is convex (box intersected with a hyperplane), so ``P_C`` is a
true Euclidean projection: feasible, idempotent, non-expansive, and the
projected-gradient stationarity metric

    ||r - P_C(r - g)||_inf

is valid for every method (doc sections 4 and 7.3).
"""
from __future__ import annotations

import numpy as np

BISECTION_ITERATIONS = 200


def project_feasible(
        z: np.ndarray,
        a: np.ndarray,
        lower: float | np.ndarray,
        upper: float | np.ndarray,
        target: float = 1.0,
        equality_tolerance: float = 1e-12) -> np.ndarray:
    """Exact Euclidean projection onto {l <= r <= u, a.r = target}.

    Raises ValueError when the set is empty (``a.l > target`` or
    ``a.u < target``).
    """

    z = np.asarray(z, dtype=float)
    a = np.asarray(a, dtype=float)
    lower = np.broadcast_to(np.asarray(lower, dtype=float), z.shape)
    upper = np.broadcast_to(np.asarray(upper, dtype=float), z.shape)

    if np.any(a <= 0.0):
        raise ValueError("Projection requires positive weights a_i.")

    lo_volume = float(a @ np.clip(z, lower, upper))
    if abs(lo_volume - target) <= equality_tolerance:
        # z already feasible: the projection is z itself.
        return np.clip(z, lower, upper).copy()

    # Bracket: g(theta) = a @ clip(z - theta*a, l, u) is non-increasing.
    lo = float(np.min((z - upper) / a))
    hi = float(np.max((z - lower) / a))

    def volume_at(theta: float) -> float:
        return float(a @ np.clip(z - theta * a, lower, upper))

    for _ in range(BISECTION_ITERATIONS):
        mid = 0.5 * (lo + hi)
        if volume_at(mid) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 0.0:
            break

    theta = 0.5 * (lo + hi)
    r = np.clip(z - theta * a, lower, upper)
    error = abs(float(a @ r) - target)
    if error > equality_tolerance:
        raise ValueError(
            f"Projection failed to reach equality (|a.r - {target}| = "
            f"{error:.3e}); the feasible set may be empty "
            f"(a.l = {volume_at(np.inf) if False else float(a @ lower):.6g}, "
            f"a.u = {float(a @ upper):.6g})."
        )
    return r


def projection_tests(
        param,
        rng: np.random.Generator,
        n_checks: int = 200) -> dict:
    """Feasibility, idempotence and stationarity tests (doc section 4
    and section 8.6)."""

    a = param.volume_weight
    worst_equality = 0.0
    worst_bounds = 0.0
    worst_idempotence = 0.0
    for _ in range(n_checks):
        z = rng.uniform(param.lower - 0.8, param.upper + 0.8, param.n)
        p = project_feasible(z, a, param.lower, param.upper)
        worst_equality = max(worst_equality, abs(float(a @ p) - 1.0))
        worst_bounds = max(
            worst_bounds,
            float(np.max(np.maximum(param.lower - p, p - param.upper))),
        )
        p2 = project_feasible(p, a, param.lower, param.upper)
        worst_idempotence = max(
            worst_idempotence, float(np.linalg.norm(p2 - p, np.inf))
        )

    # Fixed points: feasible z must project to itself.
    r = project_feasible(
        rng.uniform(param.lower, param.upper, param.n), a,
        param.lower, param.upper,
    )
    fixed = project_feasible(r, a, param.lower, param.upper)
    fixed_point_error = float(np.linalg.norm(fixed - r, np.inf))

    return {
        "n_checks": n_checks,
        "max_equality_error": worst_equality,
        "max_bound_violation": worst_bounds,
        "max_idempotence_error": worst_idempotence,
        "fixed_point_error": fixed_point_error,
        "passed": (
            worst_equality <= 1e-12
            and worst_bounds <= 0.0
            and worst_idempotence <= 1e-12
            and fixed_point_error <= 1e-12
        ),
    }


def stationarity_residual(
        r: np.ndarray,
        g: np.ndarray,
        a: np.ndarray,
        lower: float,
        upper: float) -> float:
    """||r - P_C(r - g)||_inf with unit step (doc section 7.3)."""

    return float(
        np.linalg.norm(
            r - project_feasible(r - g, a, lower, upper), np.inf
        )
    )
