"""Kirchhoff-Love thin-plate Ritz reference (doc section 9).

The independent approximate check of experiment 03: a Ritz
displacement model ``w(x,y)`` with clamp conditions ``w = w_x = 0`` at
``x = 0``, basis

    phi_ij(s,t) = s^2 * P_i(2s-1) * P_j(2t-1)

(P = Legendre), isotropic plate-bending stiffness
``D = E h^3 / (12 (1 - nu^2))`` and the same tensor-product thickness
field, exact CAD volume equality, coefficient bounds and normalized
objective as the 3D experiment.  8-point Gauss-Legendre per knot cell;
uniform rectangular load patches integrated directly with 8x8 points.

Executed reference results (doc section 9): uniform J = 1.167321 /
1.169061 (6/8 Ritz modes), optimized J = 0.478498 / 0.480912 (6x6 net)
and 0.433605 (8x8 net, 8 modes).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import Legendre, leggauss
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

L, W, E, NU, H0 = 300.0, 180.0, 70000.0, 0.3, 12.0

PATCHES = (
    (250.0, 280.0, 20.0, 50.0),
    (250.0, 280.0, 130.0, 160.0),
    (140.0, 180.0, 95.0, 145.0),
)
WEIGHTS = np.array([0.5, 0.3, 0.2])
FORCE = 20.0


def knots(m: int) -> np.ndarray:
    return np.r_[np.zeros(4), np.arange(1, m - 3) / (m - 3), np.ones(4)]


def quad(breaks, k: int = 8):
    q, w = leggauss(k)
    return (
        np.concatenate([
            (lo + hi) / 2 + (hi - lo) / 2 * q
            for lo, hi in zip(breaks[:-1], breaks[1:])
        ]),
        np.concatenate([
            (hi - lo) / 2 * w
            for lo, hi in zip(breaks[:-1], breaks[1:])
        ]),
    )


def ritz_basis(x, m, clamp):
    pol = [
        Legendre.basis(i, domain=[0, 1]).convert(kind=Polynomial)
        * (Polynomial([0, 0, 1]) if clamp else 1)
        for i in range(m)
    ]
    return [
        np.column_stack([p.deriv(d)(x) for p in pol]) for d in range(3)
    ]


def tensor(a, b):
    return np.einsum(
        "qi,rj->qrij", a, b
    ).reshape(len(a) * len(b), a.shape[1] * b.shape[1])


@dataclass
class PlateRitzModel:
    """The Ritz plate surrogate for one thickness net and mode count."""

    m: int                       # thickness net (m x m)
    modes: int                   # Ritz modes per axis
    B: np.ndarray                # thickness basis on the quadrature grid
    T: list                      # transformed curvature vectors
    coef: np.ndarray             # quadrature coefficient
    F: np.ndarray                # load vectors, (nmodes^2, 3)
    a: np.ndarray                # volume weights
    j0: float
    j0_cases: np.ndarray

    @staticmethod
    def build(m: int, modes: int) -> "PlateRitzModel":
        t = knots(m)
        a_x = (t[4:m + 4] - t[:m]) / 4
        a = np.outer(a_x, a_x).ravel()
        x, wx = quad(np.unique(t))
        y, wy = quad(np.unique(t))
        w = np.outer(wx, wy).ravel() * L * W
        B = tensor(
            BSpline.design_matrix(x, t, 3).toarray(),
            BSpline.design_matrix(y, t, 3).toarray(),
        )
        X = ritz_basis(x, modes, True)
        Y = ritz_basis(y, modes, False)
        A = tensor(X[2] / L ** 2, Y[0])
        Dd = tensor(X[0], Y[2] / W ** 2)
        Cc = tensor(X[1] / L, Y[1] / W)
        T = [
            np.sqrt((1 + NU) / 2) * (A + Dd),
            np.sqrt((1 - NU) / 2) * (A - Dd),
            np.sqrt(2 * (1 - NU)) * Cc,
        ]
        coef = E / (12 * (1 - NU ** 2)) * w

        F = []
        for x0, x1, y0, y1 in PATCHES:
            xp, wp = quad([x0 / L, x1 / L])
            yp, vp = quad([y0 / W, y1 / W])
            P = tensor(
                ritz_basis(xp, modes, True)[0],
                ritz_basis(yp, modes, False)[0],
            )
            F.append(
                -FORCE * (np.outer(wp, vp).ravel() @ P)
                / ((x1 - x0) * (y1 - y0) / (L * W))
            )
        F = np.array(F).T

        model = PlateRitzModel(
            m=m, modes=modes, B=B, T=T, coef=coef, F=F, a=a,
            j0=0.0, j0_cases=np.zeros(3),
        )
        raw = model.raw(np.ones(m * m))
        model.j0 = float(raw[0])
        model.j0_cases = np.asarray(raw[2]).copy()
        return model

    def raw(self, r: np.ndarray):
        """(J, gradient, per-case compliances) of the physical model."""

        h = H0 * (self.B @ r)
        kh = self.coef * h ** 3
        K = sum(v.T @ (kh[:, None] * v) for v in self.T)
        u = cho_solve(cho_factor(K), self.F)
        js = np.sum(self.F * u, axis=0)
        energy = sum((v @ u) ** 2 for v in self.T) @ WEIGHTS
        gradient = -3 * H0 * self.B.T @ (self.coef * h ** 2 * energy)
        return float(js @ WEIGHTS), gradient, js

    def normalized(self, r: np.ndarray):
        j, g, js = self.raw(r)
        return j / self.j0, g / self.j0, js / self.j0


def solve_reference(m: int, modes: int) -> dict:
    """SLSQP reference optimum (doc section 9)."""

    model = PlateRitzModel.build(m, modes)

    def objective(r):
        j, g, _ = model.normalized(r)
        return j, g

    sol = minimize(
        objective, np.ones(m * m), jac=True, method="SLSQP",
        bounds=[(5.0 / 12.0, 2.0)] * (m * m),
        constraints=[{
            "type": "eq",
            "fun": lambda r: model.a @ r - 1.0,
            "jac": lambda r: model.a,
        }],
        options={"ftol": 1e-11, "maxiter": 600},
    )
    r = sol.x
    j, _, js = model.raw(r)
    return {
        "m": m,
        "modes": modes,
        "J_uniform": model.j0,
        "J_uniform_cases": model.j0_cases.tolist(),
        "J_optimized": j,
        "J_optimized_cases": js.tolist(),
        "reduction": 1.0 - j / model.j0,
        "success": bool(sol.success),
        "niter": int(sol.nit),
        "min_thickness_mm": float(min(r) * H0),
        "max_thickness_mm": float(max(r) * H0),
        "volume_residual": float(model.a @ r - 1.0),
        "r": r.tolist(),
        "coefficients_mm": (r * H0).reshape(m, m).tolist(),
    }
