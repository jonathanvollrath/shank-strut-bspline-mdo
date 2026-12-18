"""Euler-Bernoulli reference model of the tapered beam (doc section 9).

For a slender beam with rectangular section ``I(x) = b h(x)^3 / 12``
the bending-only compliance of case c is
``J_c = integral M_c(x)^2 / (E I(x)) dx`` with

    M1(x) =  5 (L - x)
    M2(x) = 30 ((L - x) - max(270 - x, 0))
    S(x)  = 0.5 M1^2 + 0.5 M2^2
    J     = (12 / (E b)) integral_0^L S(x) / h(x)^3 dx

Using ``h = h0 B r`` the normalized exact beam gradient and Hessian
are

    g_i      = -(36 h0 / (E b J0)) integral S N_i / h^4 dx
    H_exact  = (144 h0^2 / (E b J0)) integral S N_i N_j / h^5 dx

Executed numerical reference (16-point Gauss-Legendre per nonzero knot
span, split at x = 270, scipy SLSQP, ftol 1e-13): J0 = 2.420357143,
J* = 2.103683 (n=12) / 2.099425 (n=24) / 2.098556 (n=48).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BSpline
from scipy.linalg import null_space

L = 300.0
E = 70000.0
B_WIDTH = 2.0
H0 = 20.0


def moments(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bending moment fields of the two load cases (doc section 9)."""

    M1 = 5.0 * (L - x)
    M2 = 30.0 * ((L - x) - np.maximum(270.0 - x, 0.0))
    return M1, M2


def quadrature(n: int, gauss_points: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes/weights per nonzero knot span, split at 0.9."""

    knots = np.r_[np.zeros(4), np.arange(1, n - 3) / (n - 3), np.ones(4)]
    breaks = np.unique(np.r_[knots, 0.9])
    q, w = leggauss(gauss_points)
    x = np.concatenate([
        (lo + hi) / 2 + (hi - lo) / 2 * q
        for lo, hi in zip(breaks[:-1], breaks[1:])
    ])
    W = np.concatenate([
        (hi - lo) / 2 * w
        for lo, hi in zip(breaks[:-1], breaks[1:])
    ])
    return x, W


@dataclass
class BeamModel:
    """The beam surrogate at one ``n`` (doc section 9)."""

    n: int
    x: np.ndarray
    W: np.ndarray
    B: np.ndarray
    M1: np.ndarray
    M2: np.ndarray
    c: np.ndarray                # W * L * 12/(E b) * S(x)

    @staticmethod
    def build(n: int, gauss_points: int = 16) -> "BeamModel":
        s, W = quadrature(n, gauss_points)
        knots = np.r_[np.zeros(4), np.arange(1, n - 3) / (n - 3), np.ones(4)]
        B = BSpline.design_matrix(s, knots, 3).toarray()
        # Moments at the physical positions x = L * s; the quadrature
        # weights W are parametric, so the compliance integral carries
        # the L factor (dx = L ds).
        M1, M2 = moments(L * s)
        S = 0.5 * M1 ** 2 + 0.5 * M2 ** 2
        c = W * L * 12.0 / (E * B_WIDTH) * S
        return BeamModel(
            n=n, x=L * s, W=W, B=B, M1=M1, M2=M2, c=c
        )

    # -- objective -----------------------------------------------------

    def compliance(self, r: np.ndarray) -> float:
        h = H0 * (self.B @ r)
        return float(np.sum(self.c / h ** 3))

    def case_compliances(self, r: np.ndarray) -> tuple[float, float]:
        h = H0 * (self.B @ r)
        # J_c = 12/(E b) integral M_c^2 / h^3 dx (physical x; the
        # parametric weights carry the L factor).
        scale = self.W * L * 12.0 / (E * B_WIDTH)
        J1 = float(np.sum(scale * self.M1 ** 2 / h ** 3))
        J2 = float(np.sum(scale * self.M2 ** 2 / h ** 3))
        return J1, J2

    def gradient(self, r: np.ndarray) -> np.ndarray:
        h = H0 * (self.B @ r)
        return -60.0 * (self.B.T @ (self.c / h ** 4))

    def hessian_exact(self, r: np.ndarray) -> np.ndarray:
        h = H0 * (self.B @ r)
        return self.B.T @ ((12 * 400 * self.c / h ** 5)[:, None] * self.B)

    def normalized(self, r: np.ndarray):
        """(F, g) with F = J/J0, g = dJ/dr / J0."""

        j = self.compliance(r)
        j0 = self.compliance(np.ones(self.n))
        return j / j0, self.gradient(r) / j0


def solve_reference_optimum(n: int) -> dict:
    """SLSQP reference optimum (doc section 9 executed reference)."""

    from scipy.optimize import minimize

    model = BeamModel.build(n)
    J0 = model.compliance(np.ones(n))

    def objective(r):
        j, g = model.compliance(r), model.gradient(r)
        return j / J0, g / J0

    knots = np.r_[np.zeros(4), np.arange(1, n - 3) / (n - 3), np.ones(4)]
    a = (knots[4:n + 4] - knots[:n]) / 4.0

    sol = minimize(
        objective, np.ones(n), jac=True, method="SLSQP",
        bounds=[(0.4, 1.6)] * n,
        constraints=[{
            "type": "eq",
            "fun": lambda r: a @ r - 1.0,
            "jac": lambda r: a,
        }],
        options={"ftol": 1e-13, "maxiter": 2000},
    )
    r = sol.x
    h = H0 * (model.B @ r)
    H = model.hessian_exact(r) / J0
    U = null_space(a[None, :])
    eig = np.linalg.eigvalsh(U.T @ H @ U)
    H0_matrix = model.hessian_exact(np.ones(n)) / J0
    eig0 = np.linalg.eigvalsh(U.T @ H0_matrix @ U)
    return {
        "n": n,
        "J0": J0,
        "J_star": model.compliance(r),
        "J0_normalized": 1.0,
        "reduction": 1.0 - model.compliance(r) / J0,
        "success": bool(sol.success),
        "niter": int(sol.nit),
        "coefficients": (r * H0).tolist(),
        "r": r.tolist(),
        "min_coefficient": float(min(r) * H0),
        "cond_baseline": float(eig0[-1] / eig0[0]),
        "cond_final": float(eig[-1] / eig[0]),
    }


def continuous_optimum() -> dict:
    """Continuous bounded-thickness stationarity check (doc section 9).

    ``h(x) ~ S(x)^(1/4)`` clipped to [8, 32], with the volume
    multiplier chosen by bisection.
    """

    x = np.linspace(0.0, L, 60001)
    M1, M2 = moments(x)
    S = 0.5 * M1 ** 2 + 0.5 * M2 ** 2
    V0 = 12000.0

    def volume_at(multiplier: float) -> float:
        h = np.clip(multiplier * S ** 0.25, 8.0, 32.0)
        return B_WIDTH * np.trapezoid(h, x)

    lo, hi = 1e-6, 1e3
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if volume_at(mid) < V0:
            lo = mid
        else:
            hi = mid
    h = np.clip(0.5 * (lo + hi) * S ** 0.25, 8.0, 32.0)
    scale = 12.0 / (E * B_WIDTH)
    J = float(np.trapezoid(scale * S / h ** 3, x))
    J0 = float(
        scale * np.trapezoid(S, x) / H0 ** 3
    )
    return {
        "h": h,
        "x": x,
        "J": J,
        "J0_uniform": J0,
        "volume": B_WIDTH * float(np.trapezoid(h, x)),
        "clipped_fraction": float(np.mean(
            (h <= 8.0 + 1e-9) | (h >= 32.0 - 1e-9)
        )),
    }


def reference_optimization_counts(n: int) -> dict:
    """Beam-model method comparison (doc section 9 iteration table).

    Plain PGD (s = 1), spectral BB-PGD and the approximate Newton with
    the state-response-only curvature ``1.5 * H_exact`` solved by the
    production feasible active-set QP; identical projection, Armijo
    line search and 1e-7 projected-residual stop.
    """

    import sys
    from pathlib import Path

    experiment_dir = Path(__file__).resolve().parent
    if str(experiment_dir) not in sys.path:
        sys.path.insert(0, str(experiment_dir))

    from optimization import OptimizationOptions
    from projection import project_feasible
    from qp import solve_active_set_qp

    model = BeamModel.build(n)
    J0 = model.compliance(np.ones(n))
    knots = np.r_[np.zeros(4), np.arange(1, n - 3) / (n - 3), np.ones(4)]
    a = (knots[4:n + 4] - knots[:n]) / 4.0
    options = OptimizationOptions()
    results = {}

    for method in ("pgd", "bb_pgd", "newton_cholesky"):
        r = np.ones(n)
        old_r = old_g = None
        ev = 0
        g = model.gradient(r) / J0
        for k in range(20000):
            j, g = model.compliance(r) / J0, model.gradient(r) / J0
            ev += 1
            residual = float(
                np.linalg.norm(
                    r - project_feasible(r - g, a, 0.4, 1.6), np.inf
                )
            )
            if residual < 1e-7:
                break
            if method.startswith("newton"):
                H = 1.5 * model.hessian_exact(r) / J0
                H += 1e-4 * np.trace(H) / n * np.eye(n)
                d, _ = solve_active_set_qp(
                    g, r, a, 0.4, 1.6, A=H, kernel="cholesky",
                )
            else:
                s = 1.0
                if method == "bb_pgd" and old_r is not None:
                    dr = r - old_r
                    dg = g - old_g
                    denominator = float(dr @ dg)
                    if denominator > 0.0:
                        s = float(np.clip(dr @ dr / denominator, 1e-4, 1e4))
                d = project_feasible(r - s * g, a, 0.4, 1.6) - r
            alpha = 1.0
            old_r, old_g = r.copy(), g.copy()
            while alpha > 1e-12:
                trial = r + alpha * d
                j2 = model.compliance(trial) / J0
                ev += 1
                if j2 <= j + 1e-4 * alpha * (g @ d) + 1e-15:
                    break
                alpha *= 0.5
            r = r + alpha * d
        results[method] = {
            "updates": int(k),
            "function_evaluations": int(ev),
            "residual": float(residual),
            "F_final": float(model.compliance(r) / J0),
        }
    return results
