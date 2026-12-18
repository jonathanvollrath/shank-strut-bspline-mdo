"""Linked tensor-product B-spline thickness field (doc sections 2.1,
2.2).

Degree 3 in both directions with open-uniform knots

    U(m) = [0,0,0,0, 1/(m-3), ..., (m-4)/(m-3), 1,1,1,1]

(and V likewise), Greville abscissae ``xi_i`` / ``eta_j``, and one
thickness coefficient ``r[i,j]`` per pair of top/bottom control points:

    P_top[i,j] = (L*xi_i, W*eta_j, +h0*r[i,j]/2)
    P_bot[i,j] = (L*xi_i, W*eta_j, -h0*r[i,j]/2)

representing exactly ``S_top(s,t) = (L*s, W*t, h(s,t)/2)`` (and the
bottom with the opposite sign) where

    h(s,t) = h0 * sum_ij N_i(s) N_j(t) r[i,j].

Flattening is row-major ``k = i*m_y + j`` (x index first), retained
for every Q column, Hessian, plot and CSV (doc section 2.1).

Exact CAD volume: ``a[k] = a_x[i]*a_y[j]`` with the basis integrals
``a_x[i] = (U[i+4]-U[i])/4``, ``V(r) = L*W*h0*(a.r)`` and the material
equality ``a.r = 1``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline


def open_uniform_knots(m: int) -> np.ndarray:
    """Degree-3 open-uniform knot vector with ``m`` basis functions."""

    if m < 4:
        raise ValueError(f"m must be >= 4, got {m}.")
    interior = np.arange(1, m - 3, dtype=float) / (m - 3)
    return np.concatenate((
        np.zeros(4), interior, np.ones(4)
    ))


def greville_abscissae(knots: np.ndarray, m: int) -> np.ndarray:
    return np.asarray(
        [(knots[i + 1] + knots[i + 2] + knots[i + 3]) / 3.0
         for i in range(m)],
        dtype=float,
    )


def basis_integrals(knots: np.ndarray, m: int) -> np.ndarray:
    """``a_i = integral N_i ds = (U[i+4]-U[i])/4``."""

    return (np.asarray(knots)[4:m + 4] - np.asarray(knots)[:m]) / 4.0


@dataclass(frozen=True)
class PlateParameterization:
    """The linked 2D thickness-coefficient design space of one ``m``."""

    m_x: int
    m_y: int
    length: float                  # L [mm]
    width: float                   # W [mm]
    h0: float                      # initial thickness [mm]
    lower: float                   # coefficient bound (thickness/L)
    upper: float
    knot_u: np.ndarray
    knot_v: np.ndarray
    greville_x: np.ndarray         # (m_x,)
    greville_y: np.ndarray         # (m_y,)
    volume_weight: np.ndarray      # a, (m_x*m_y,) row-major
    basis_cache: dict = None

    def __post_init__(self):
        object.__setattr__(self, "basis_cache", {})

    # ------------------------------------------------------------------
    # Indexing (row-major, x index first - doc section 2.1)
    # ------------------------------------------------------------------

    @property
    def n(self) -> int:
        return self.m_x * self.m_y

    def flat_index(self, i: int, j: int) -> int:
        return i * self.m_y + j

    def unravel(self, k: int) -> tuple[int, int]:
        return k // self.m_y, k % self.m_y

    # ------------------------------------------------------------------
    # Basis evaluation
    # ------------------------------------------------------------------

    def basis_x(self, s_values: np.ndarray) -> np.ndarray:
        return BSpline.design_matrix(
            np.asarray(s_values, dtype=float), self.knot_u, 3
        ).toarray()

    def basis_y(self, t_values: np.ndarray) -> np.ndarray:
        return BSpline.design_matrix(
            np.asarray(t_values, dtype=float), self.knot_v, 3
        ).toarray()

    def tensor_basis(
            self, s_values: np.ndarray, t_values: np.ndarray
            ) -> np.ndarray:
        """Tensor-product basis ``N_ij(s,t) = B_i(s) B_j(t)``.

        Returns shape (N, m_x*m_y) in the row-major ordering.
        """

        Bx = self.basis_x(s_values)
        By = self.basis_y(t_values)
        return np.einsum(
            "qi,qj->qij", Bx, By
        ).reshape(s_values.size, self.m_x * self.m_y)

    def thickness(self, s_values: np.ndarray, t_values: np.ndarray,
                  r: np.ndarray) -> np.ndarray:
        return self.h0 * (self.tensor_basis(s_values, t_values)
                          @ np.asarray(r))

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def top_control_net(self, r: np.ndarray) -> np.ndarray:
        """Top control net ``(m_x, m_y, 3)`` at design ``r``."""

        r = np.asarray(r, dtype=float).reshape(self.m_x, self.m_y)
        net = np.zeros((self.m_x, self.m_y, 3))
        net[:, :, 0] = self.length * self.greville_x[:, None]
        net[:, :, 1] = self.width * self.greville_y[None, :]
        net[:, :, 2] = 0.5 * self.h0 * r
        return net

    def bottom_control_net(self, r: np.ndarray) -> np.ndarray:
        net = self.top_control_net(r)
        net[:, :, 2] = -net[:, :, 2]
        return net

    def control_net_derivative(self) -> tuple[np.ndarray, np.ndarray]:
        """dP_top[i,j].z/dr[k] = +h0/2*delta(k, i*m+j) (and -h0/2 for the
        bottom), doc section 2.1."""

        scale = 0.5 * self.h0 * np.eye(self.n)
        return +scale, -scale

    # ------------------------------------------------------------------
    # Constraint data
    # ------------------------------------------------------------------

    def cad_volume(self, r: np.ndarray) -> float:
        return self.length * self.width * self.h0 * float(
            self.volume_weight @ np.asarray(r)
        )

    def check_bounds(self, r: np.ndarray, tolerance: float = 0.0) -> None:
        r = np.asarray(r, dtype=float)
        if np.any(r < self.lower - tolerance) or np.any(
                r > self.upper + tolerance):
            raise ValueError(
                f"Design r outside bounds [{self.lower}, {self.upper}]: "
                f"min {r.min()}, max {r.max()}."
            )

    # ------------------------------------------------------------------
    # Export (doc section 2.1: two surface IDs + linked design map)
    # ------------------------------------------------------------------

    def export_control_points_csv(self, path: Path, r: np.ndarray) -> Path:
        top = self.top_control_net(r)
        bottom = self.bottom_control_net(r)
        lines = [
            "surface_id,u_index,v_index,point_id,x,y,z,"
            "is_design_var,u_tag,v_tag"
        ]
        for surface, net in (("top", top), ("bottom", bottom)):
            for i in range(self.m_x):
                for j in range(self.m_y):
                    x, y, z = net[i, j]
                    lines.append(
                        f"{surface},{i},{j},cp_{surface}_u{i:02d}_v{j:02d},"
                        f"{x:.12g},{y:.12g},{z:.12g},true,"
                        f"thickness_{i * self.m_y + j:04d},col_{j}"
                    )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def export_design_map_json(self, path: Path) -> Path:
        rows = []
        for i in range(self.m_x):
            for j in range(self.m_y):
                k = self.flat_index(i, j)
                rows.append({
                    "flat_index": k,
                    "u_index": i,
                    "v_index": j,
                    "top_point": {"u_index": i, "v_index": j,
                                  "z_derivative": 0.5 * self.h0},
                    "bottom_point": {"u_index": i, "v_index": j,
                                     "z_derivative": -0.5 * self.h0},
                    "x_greville_mm": float(
                        self.length * self.greville_x[i]
                    ),
                    "y_greville_mm": float(
                        self.width * self.greville_y[j]
                    ),
                })
        payload = {
            "parameterization": "linked_2d_thickness_coefficients",
            "m_x": self.m_x,
            "m_y": self.m_y,
            "n": self.n,
            "variable": "r",
            "ordering": "row-major k = i*m_y + j (x index first)",
            "bounds": [self.lower, self.upper],
            "rows": rows,
            "volume_weights": self.volume_weight.tolist(),
            "volume_formula": "V(r) = L*W*h0*(a.r)",
            "knot_u": self.knot_u.tolist(),
            "knot_v": self.knot_v.tolist(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path


def make_parameterization(
        m_x: int,
        m_y: int | None = None,
        length: float = 300.0,
        width: float = 180.0,
        h0: float = 12.0,
        lower: float = 5.0 / 12.0,
        upper: float = 2.0) -> PlateParameterization:
    m_y = m_x if m_y is None else m_y
    knot_u = open_uniform_knots(m_x)
    knot_v = open_uniform_knots(m_y)
    a_x = basis_integrals(knot_u, m_x)
    a_y = basis_integrals(knot_v, m_y)
    volume_weight = np.outer(a_x, a_y).ravel()
    return PlateParameterization(
        m_x=m_x,
        m_y=m_y,
        length=length,
        width=width,
        h0=h0,
        lower=lower,
        upper=upper,
        knot_u=knot_u,
        knot_v=knot_v,
        greville_x=greville_abscissae(knot_u, m_x),
        greville_y=greville_abscissae(knot_v, m_y),
        volume_weight=volume_weight,
    )


# ---------------------------------------------------------------------------
# Initial designs (doc section 8A)
# ---------------------------------------------------------------------------

def initial_designs(
        param: PlateParameterization,
        robustness_seeds: tuple[int, ...] = (2026, 2027, 2028),
        perturbation: float = 0.2):
    """Uniform start plus the doc section 8A alternate starts.

    Random starts are ``P_C(1 + 0.2*normal(0,1))`` with the given seeds;
    the smooth asymmetric start is
    ``P_C(1 + 0.3*sin(pi*xi)*cos(pi*eta))`` on the Greville grid.
    """

    from projection import project_feasible

    designs = {"uniform": np.ones(param.n)}
    for seed in robustness_seeds:
        generator = np.random.default_rng(seed)
        z = 1.0 + perturbation * generator.standard_normal(param.n)
        designs[f"rand{seed}"] = project_feasible(
            z, param.volume_weight, param.lower, param.upper
        )
    xi, eta = np.meshgrid(param.greville_x, param.greville_y,
                          indexing="ij")
    smooth = 1.0 + 0.3 * np.sin(np.pi * xi) * np.cos(np.pi * eta)
    designs["smooth"] = project_feasible(
        smooth.ravel(), param.volume_weight, param.lower, param.upper
    )
    return designs
