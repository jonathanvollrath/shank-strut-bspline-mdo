"""Feasible active-set QP for the equality+box constrained quadratic
subproblem (doc section 7.2).

    min_d  g^T d + 0.5 d^T A d
    s.t.   a^T d = 0,   l - r <= d <= u - r

Primal feasible active-set method shared by all three Newton kernels:

- start ``d = 0`` (feasible), initialize the working set with variables
  on bounds,
- at the current feasible ``d`` with ``q = g + A d``, build the
  orthonormal null-space operator ``U`` of the equality weights ``a_F``
  on the free indices,
- solve ``(U^T A_FF U) z = -U^T q_F`` (Cholesky / explicit CG /
  matrix-free CG),
- move ``d`` along ``v`` (``v[free] = U z``) by ``min(1, first positive
  step to a bound)``; a blocking bound enters the working set,
- when ``v`` is numerically zero, compute the equality multiplier
  ``mu = -(a_F^T q_F)/(a_F^T a_F)`` and test the reduced gradient
  ``q + mu a`` against the bound signs; release the most violating
  bound and repeat until feasible KKT,
- with one free variable the tangent dimension is zero and the
  multiplier tests still apply; with no free variables a multiplier
  interval test is used and a conflicting pair is released if empty.

The null space is built from a Householder reflector ``Q`` (symmetric,
``Q a_F = ||a_F|| e_1``) so ``U = Q[1:, :]^T``; the same reflector
serves the explicit kernels (dense ``U``) and the matrix-free kernel
(implicit O(m) applications, doc section 7.2 "implicit Householder
null-space for scalable runs").
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla


# ---------------------------------------------------------------------------
# Householder null-space operator
# ---------------------------------------------------------------------------

class NullSpace:
    """Orthonormal basis of {x in R^m : a_F^T x = 0} via Householder.

    ``Q = I - 2 v v^T / (v^T v)`` is symmetric with ``Q a_F = c e_1``,
    so ``U = Q[1:, :]^T`` has orthonormal columns orthogonal to
    ``a_F``; ``U x = Q [0; x]`` and ``U^T y = (Q y)[1:]``.
    """

    def __init__(self, a_F: np.ndarray):
        a_F = np.asarray(a_F, dtype=float)
        m = a_F.size
        self.m = m
        self.dim = m - 1
        norm = float(np.linalg.norm(a_F))
        if norm <= 0.0:
            raise ValueError("Zero equality weights on the free set.")
        alpha = -norm if a_F[0] >= 0.0 else norm
        v = a_F.copy()
        v[0] -= alpha
        self.v = v
        self.vv = float(v @ v)
        self.trivial = self.vv <= 1e-300

    def _reflect(self, y: np.ndarray) -> np.ndarray:
        if self.trivial:
            return y
        return y - (2.0 / self.vv) * self.v * (self.v @ y)

    def apply(self, x: np.ndarray) -> np.ndarray:
        """U x: (m-1,) -> (m,)."""

        padded = np.zeros(self.m)
        padded[1:] = np.asarray(x, dtype=float)
        return self._reflect(padded)

    def project(self, y: np.ndarray) -> np.ndarray:
        """U^T y: (m,) -> (m-1,)."""

        return self._reflect(np.asarray(y, dtype=float))[1:]

    def matrix(self) -> np.ndarray:
        """Explicit U, shape (m, m-1)."""

        if self.dim == 0:
            return np.zeros((self.m, 0))
        rows = np.eye(self.m)[1:, :]                         # (m-1, m)
        if self.trivial:
            return rows.T.copy()
        reflection = rows - (2.0 / self.vv) * np.outer(
            self.v[1:], self.v
        )
        return reflection.T


# ---------------------------------------------------------------------------
# Conjugate gradient on the reduced SPD system
# ---------------------------------------------------------------------------

@dataclass
class CGSolve:
    x: np.ndarray
    iterations: int
    matvecs: int
    residual: float              # final true relative residual
    residual_history: list = field(default_factory=list)
    converged: bool = True


def conjugate_gradient(
        matvec,
        b: np.ndarray,
        rel_tol: float = 1e-8,
        abs_tol: float = 1e-12,
        max_iterations: int | None = None,
        preconditioner=None) -> CGSolve:
    """CG (optionally preconditioned) on an SPD operator, zero start."""

    b = np.asarray(b, dtype=float)
    x = np.zeros_like(b)
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0:
        return CGSolve(x, 0, 0, 0.0, [0.0], True)
    if max_iterations is None:
        max_iterations = max(20, 5 * b.size)

    matvecs = [0]

    def operator(v: np.ndarray) -> np.ndarray:
        matvecs[0] += 1
        return matvec(v)

    def pre(v: np.ndarray) -> np.ndarray:
        return v if preconditioner is None else preconditioner(v)

    r = b.copy()
    z = pre(r)
    p = z.copy()
    rz = float(r @ z)
    history = [float(np.linalg.norm(r)) / bnorm]

    iterations = 0
    for _ in range(max_iterations):
        Ap = operator(p)
        curvature = float(p @ Ap)
        if not np.isfinite(curvature) or curvature <= 0.0:
            raise ArithmeticError(
                f"CG encountered nonpositive curvature ({curvature!r})."
            )
        alpha = rz / curvature
        x = x + alpha * p
        r = r - alpha * Ap
        iterations += 1
        rr = float(np.linalg.norm(r))
        history.append(rr / bnorm)
        if rr <= max(rel_tol * bnorm, abs_tol):
            break
        z = pre(r)
        rz_new = float(r @ z)
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new

    residual = float(np.linalg.norm(b - matvec(x)) / bnorm)
    matvecs[0] += 1
    return CGSolve(
        x, iterations, matvecs[0], residual, history,
        converged=residual <= rel_tol,
    )


# ---------------------------------------------------------------------------
# Active-set QP
# ---------------------------------------------------------------------------

@dataclass
class QPOptions:
    v_tol: float = 1e-11             # numerically-zero direction test
    kkt_tol: float = 1e-10           # bound multiplier sign tolerance
    bound_tol: float = 1e-10         # initial working-set membership
    blocking_tol: float = 1e-12      # |v_i| below which no block occurs
    max_working_set_iterations: int | None = None  # default 20 n
    cycle_limit: int = 3
    cg_rel_tol: float = 1e-8
    cg_abs_tol: float = 1e-12
    cg_maxiter_factor: int = 5
    preconditioner: str = "none"     # "none" | "jacobi"


@dataclass
class QPInfo:
    status: str = "optimal"
    working_set_iterations: int = 0
    releases: int = 0
    blocking_steps: int = 0
    kkt_violation: float = 0.0
    equality_residual: float = 0.0
    bound_violation: float = 0.0
    cg_iterations: int = 0
    cg_matvecs: int = 0
    cg_residual: float = 0.0
    reduced_dimension: int = 0
    free_variables: int = 0
    condition_number: float | None = None
    seconds: float = 0.0
    cg_histories: list = field(default_factory=list)
    rows: list = field(default_factory=list)


def _multiplier_interval(
        q: np.ndarray, W: np.ndarray, a: np.ndarray, tol: float
        ) -> tuple[float, float, int, int, list]:
    """Multiplier interval test when no variables are free (doc 7.2).

    Returns (mu_lo, mu_hi, index_lo, index_hi, zero_weight_violations):
    ``index_lo``/``index_hi`` are the bound indices that conflict.
    """

    mu_lo, mu_hi = -np.inf, np.inf
    index_lo, index_hi = -1, -1
    zero_weight = []
    for i in np.flatnonzero(W != 0):
        if abs(a[i]) <= 1e-14:
            violated = (W[i] == -1 and q[i] < -tol) or (
                W[i] == 1 and q[i] > tol
            )
            if violated:
                zero_weight.append(int(i))
            continue
        bound = -q[i] / a[i]
        needs_ge = (W[i] == -1 and a[i] > 0) or (W[i] == 1 and a[i] < 0)
        if needs_ge:      # mu >= bound
            if bound > mu_lo:
                mu_lo, index_lo = bound, int(i)
        else:              # mu <= bound
            if bound < mu_hi:
                mu_hi, index_hi = bound, int(i)
    return mu_lo, mu_hi, index_lo, index_hi, zero_weight


def solve_active_set_qp(
        g: np.ndarray,
        r: np.ndarray,
        a: np.ndarray,
        lower: float,
        upper: float,
        A: np.ndarray | None = None,
        A_matvec=None,
        kernel: str = "cholesky",
        options: QPOptions | None = None,
        outer_iteration: int | None = None) -> tuple[np.ndarray, QPInfo]:
    """Solve the feasible quadratic subproblem (doc section 7.2).

    Parameters
    ----------
    A
        Dense SPD matrix (kernels ``cholesky`` / ``cg_explicit``).
    A_matvec
        Callable applying the SPD operator (kernel ``cg_matrix_free``).
    kernel
        ``cholesky`` | ``cg_explicit`` | ``cg_matrix_free``.
    """

    if kernel not in ("cholesky", "cg_explicit", "cg_matrix_free"):
        raise ValueError(f"Unknown QP kernel '{kernel}'.")
    if kernel == "cg_matrix_free":
        if A_matvec is None:
            raise ValueError("cg_matrix_free kernel requires A_matvec.")
    elif A is None:
        raise ValueError(f"Kernel '{kernel}' requires a dense A.")

    options = options or QPOptions()
    n = g.size
    started = time.perf_counter()

    g = np.asarray(g, dtype=float)
    r = np.asarray(r, dtype=float)
    a = np.asarray(a, dtype=float)

    d = np.zeros(n)
    W = np.where(
        r <= lower + options.bound_tol, -1,
        np.where(r >= upper - options.bound_tol, 1, 0),
    ).astype(np.int8)

    max_iterations = options.max_working_set_iterations or 20 * n
    seen: dict[tuple, int] = {}
    info = QPInfo()

    def apply_A(v: np.ndarray) -> np.ndarray:
        if kernel == "cg_matrix_free":
            return A_matvec(v)
        return A @ v

    for ws_iteration in range(max_iterations):
        info.working_set_iterations = ws_iteration + 1
        key = tuple(W.tolist())
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > options.cycle_limit:
            info.status = "cycling detected"
            return d, _finish(info, d, a, lower, upper, r, started)

        q = g + apply_A(d)
        free = np.flatnonzero(W == 0)
        m = free.size
        info.free_variables = m

        if m == 0:
            # Doc 7.2: no free variables -> multiplier interval test.
            mu_lo, mu_hi, i_lo, i_hi, zero_weight = _multiplier_interval(
                q, W, a, options.kkt_tol
            )
            if mu_lo <= mu_hi and not zero_weight:
                info.status = "optimal (no free variables)"
                return d, _finish(info, d, a, lower, upper, r, started)
            for i in zero_weight:            # deterministic (first hit)
                W[i] = 0
                info.releases += 1
            if i_lo >= 0:
                W[i_lo] = 0
                info.releases += 1
            if i_hi >= 0 and i_hi != i_lo:
                W[i_hi] = 0
                info.releases += 1
            continue

        a_F = a[free]
        q_F = q[free]
        null = NullSpace(a_F)
        info.reduced_dimension = null.dim

        v = np.zeros(n)
        cg = None
        row = {
            "outer_iteration": outer_iteration,
            "ws_iteration": ws_iteration,
            "free_variables": int(m),
            "reduced_dimension": int(null.dim),
            "kernel": kernel,
            "cg_iterations": 0,
            "cg_residual": None,
            "condition_estimate": None,
        }
        if null.dim > 0:
            rhs = -null.project(q_F)
            if kernel == "cholesky":
                U = null.matrix()
                A_FF = A[np.ix_(free, free)]
                M = U.T @ (A_FF @ U)
                M = 0.5 * (M + M.T)
                factor = sla.cho_factor(M)
                z = sla.cho_solve(factor, rhs)
                info.condition_number = _condition_number(M)
                residual = float(
                    np.linalg.norm(M @ z - rhs)
                    / max(float(np.linalg.norm(rhs)), 1e-300)
                )
                cg = CGSolve(z, 0, 0, residual, [residual], True)
            else:
                if kernel == "cg_explicit":
                    U = null.matrix()
                    A_FF = A[np.ix_(free, free)]
                    M = U.T @ (A_FF @ U)
                    M = 0.5 * (M + M.T)
                    info.condition_number = _condition_number(M)
                    matvec = M.__matmul__
                    precond = _jacobi(M, options)
                else:
                    def reduced_matvec(w, free=free, null=null):
                        v_global = np.zeros(n)
                        v_global[free] = null.apply(w)
                        return null.project(apply_A(v_global)[free])

                    matvec = reduced_matvec
                    precond = _matrix_free_jacobi(
                        matvec, null.dim, options, info
                    )
                cg = conjugate_gradient(
                    matvec, rhs,
                    rel_tol=options.cg_rel_tol,
                    abs_tol=options.cg_abs_tol,
                    max_iterations=options.cg_maxiter_factor * null.dim,
                    preconditioner=precond,
                )
            v[free] = null.apply(cg.x)
            info.cg_iterations += cg.iterations
            info.cg_matvecs += cg.matvecs
            info.cg_residual = max(info.cg_residual, cg.residual)
            info.cg_histories.append(cg.residual_history)
            row["cg_iterations"] = cg.iterations
            row["cg_residual"] = float(cg.residual)
            row["condition_estimate"] = (
                float(info.condition_number)
                if info.condition_number is not None else None
            )
        info.rows.append(row)

        if float(np.linalg.norm(v, np.inf)) < options.v_tol:
            # Working-set minimizer reached: KKT multiplier test.
            mu = -float(a_F @ q_F) / float(a_F @ a_F)
            qbar = q + mu * a
            violation = W * qbar                # > 0 means violated
            violation[free] = -np.inf
            worst = int(np.argmax(violation))
            if float(violation[worst]) <= options.kkt_tol:
                info.status = "optimal"
                return d, _finish(info, d, a, lower, upper, r, started)
            W[worst] = 0
            info.releases += 1
            continue

        # Feasible step along v to the first blocking bound.
        alpha = np.full(n, np.inf)
        positive = v > options.blocking_tol
        negative = v < -options.blocking_tol
        room_upper = (upper - r - d)
        room_lower = (lower - r - d)
        alpha[positive] = room_upper[positive] / v[positive]
        alpha[negative] = room_lower[negative] / v[negative]
        blocking = np.flatnonzero(np.isfinite(alpha))
        if blocking.size:
            j = int(blocking[np.argmin(alpha[blocking])])
            step = max(0.0, min(1.0, float(alpha[j])))
        else:
            j, step = -1, 1.0
        d = d + step * v
        if step < 1.0 - 1e-12:
            W[j] = 1 if v[j] > 0 else -1
            info.blocking_steps += 1

    info.status = "working-set iteration limit"
    return d, _finish(info, d, a, lower, upper, r, started)


def _condition_number(M: np.ndarray) -> float:
    eigenvalues = np.linalg.eigvalsh(M)
    if eigenvalues[0] <= 0.0:
        return float("inf")
    return float(eigenvalues[-1] / eigenvalues[0])


def _jacobi(M: np.ndarray, options: QPOptions):
    if options.preconditioner != "jacobi":
        return None
    diagonal = np.diag(M).copy()
    if np.any(diagonal <= 0.0):
        return None
    inverse = 1.0 / diagonal
    return lambda w: inverse * w


def _matrix_free_jacobi(matvec, dim: int, options: QPOptions, info: QPInfo):
    """Rademacher-probe Jacobi estimate of the reduced diagonal
    (setup cost counted into the QP info)."""

    if options.preconditioner != "jacobi" or dim == 0:
        return None
    rng = np.random.default_rng(2026)
    probes = rng.choice([-1.0, 1.0], size=(8, dim))
    estimates = np.zeros(dim)
    for probe in probes:
        estimates += probe * matvec(probe)
    info.cg_matvecs += len(probes)
    estimates /= len(probes)
    estimates = np.where(estimates > 0.0, estimates, 1.0)
    inverse = 1.0 / estimates
    return lambda w: inverse * w


def _finish(info: QPInfo, d, a, lower, upper, r, started) -> QPInfo:
    info.equality_residual = float(abs(a @ d))
    info.bound_violation = float(max(
        np.max(np.maximum(lower - r - d, 0.0)),
        np.max(np.maximum(d - (upper - r), 0.0)),
    ))
    info.seconds = time.perf_counter() - started
    return info
