"""Linked B-spline control net of the tapered beam (doc section 2.1).

``n`` longitudinal control rows x 4 transverse columns, degree 3 in
both directions, open-uniform knots

    U = [0,0,0,0, 1/(n-3), ..., (n-4)/(n-3), 1,1,1,1]
    V = [0,0,0,0,1,1,1,1]

with Greville abscissae ``xi[i] = (U[i+1]+U[i+2]+U[i+3])/3`` so that
``x(s) = L*s`` is exactly linear.  The original surface is

    P[i,j] = (L*xi[i], (j/3-0.5)*h[i], 0),   h[i] = h0 * r[i]

representing exactly ``S(s,t) = (L*s, (t-0.5)*h(s), 0)`` with
``h(s) = h0 * sum_i N_i(s) r_i``.  All four y coordinates of row ``i``
are driven by the single coefficient ``r_i`` (linked design variable,
``dP[i,j].y / dr[k] = h0*(j/3-0.5)*delta(i,k)``).

Exact CAD volume: ``V(r) = b*L*h0*(a.r)`` with the basis integrals
``a_i = (U[i+4]-U[i])/4 > 0``, ``sum a_i = 1``; the material equality
is ``a.r = 1``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline


def open_uniform_knots(n: int) -> np.ndarray:
    """Degree-3 open-uniform longitudinal knot vector with ``n`` basis
    functions (doc section 2.1)."""

    if n < 4:
        raise ValueError(f"n must be >= 4, got {n}.")
    interior = np.arange(1, n - 3, dtype=float) / (n - 3)
    return np.concatenate((
        np.zeros(4), interior, np.ones(4)
    ))


def greville_abscissae(knots: np.ndarray, n: int) -> np.ndarray:
    """Greville abscissae ``xi[i] = (U[i+1]+U[i+2]+U[i+3])/3``."""

    return np.asarray(
        [(knots[i + 1] + knots[i + 2] + knots[i + 3]) / 3.0
         for i in range(n)],
        dtype=float,
    )


def volume_weights(knots: np.ndarray, n: int) -> np.ndarray:
    """Basis integrals ``a_i = integral N_i ds = (U[i+4]-U[i])/4``."""

    return (np.asarray(knots)[4:n + 4] - np.asarray(knots)[:n]) / 4.0


@dataclass(frozen=True)
class TaperedBeamParameterization:
    """The linked depth-coefficient design space of one ``n``."""

    n: int
    length: float                  # L [mm]
    h0: float                      # initial depth [mm]
    width: float                   # b [mm]
    lower: float                   # coefficient bound
    upper: float
    knot_u: np.ndarray
    knot_v: np.ndarray
    greville: np.ndarray           # (n,)
    volume_weight: np.ndarray      # a, (n,)
    basis_cache: dict = None

    def __post_init__(self):
        object.__setattr__(self, "basis_cache", {})

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def basis(self, s_values: np.ndarray) -> np.ndarray:
        """Longitudinal basis matrix at ``s`` values, shape (N, n)."""

        key = (len(s_values), float(np.min(s_values)),
               float(np.max(s_values)))
        cached = self.basis_cache.get("dense")
        if cached is None or cached.shape[0] != len(s_values):
            cached = BSpline.design_matrix(
                np.asarray(s_values, dtype=float), self.knot_u, 3
            ).toarray()
            self.basis_cache["dense"] = cached
        return cached

    def basis_at(self, s_values: np.ndarray) -> np.ndarray:
        """Uncached basis matrix (used by tests / fresh evaluations)."""

        return BSpline.design_matrix(
            np.asarray(s_values, dtype=float), self.knot_u, 3
        ).toarray()

    def depth(self, s_values: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Evaluated depth ``h(s) = h0 * sum_i N_i(s) r_i``."""

        return self.h0 * (self.basis_at(s_values) @ np.asarray(r))

    def control_net(self, r: np.ndarray) -> np.ndarray:
        """Control net ``(n, 4, 3)`` at design ``r``."""

        r = np.asarray(r, dtype=float)
        if r.shape != (self.n,):
            raise ValueError(
                f"Expected {self.n} depth coefficients, got {r.shape}."
            )
        h = self.h0 * r
        net = np.zeros((self.n, 4, 3))
        net[:, :, 0] = self.length * self.greville[:, None]
        net[:, :, 1] = (np.arange(4, dtype=float) / 3.0 - 0.5) * h[:, None]
        return net

    def control_net_velocity(self) -> np.ndarray:
        """dP[i, j].y / dr[k] = h0*(j/3-0.5)*delta(i,k), (n, 4, n)."""

        j_factor = np.arange(4, dtype=float) / 3.0 - 0.5
        return (
            self.h0
            * j_factor[None, :, None]
            * np.eye(self.n)[:, None, :]
        )

    # ------------------------------------------------------------------
    # Constraint data
    # ------------------------------------------------------------------

    def cad_volume(self, r: np.ndarray) -> float:
        return self.width * self.length * self.h0 * float(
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
    # Export (doc section 2.1 CSV format + design-variable mapping)
    # ------------------------------------------------------------------

    def export_control_points_csv(self, path: Path, r: np.ndarray) -> Path:
        """Control-point CSV in the repository column format."""

        net = self.control_net(r)
        lines = [
            "surface_id,u_index,v_index,point_id,x,y,z,"
            "is_design_var,u_tag,v_tag"
        ]
        for i in range(self.n):
            for j in range(4):
                x, y, z = net[i, j]
                lines.append(
                    f"tapered_beam,{i},{j},cp_u{i:02d}_v{j},{x:.12g},"
                    f"{y:.12g},{z:.12g},true,depth_row_{i:02d},col_{j}"
                )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def export_design_map_json(self, path: Path) -> Path:
        """Design-variable mapping: all four y coordinates in row ``i``
        are driven by the same ``r_i`` (doc section 2.1)."""

        payload = {
            "parameterization": "linked_depth_coefficients",
            "n": self.n,
            "variable": "r",
            "units": "mm (depth); coefficients are dimensionless",
            "rows": [
                {
                    "row_index": i,
                    "variable": f"r_{i}",
                    "u_index": i,
                    "control_points": [
                        {"u_index": i, "v_index": j} for j in range(4)
                    ],
                    "chain_rule": {
                        f"dP[{i},{j}].y/dr[{i}]": float(
                            self.h0 * (j / 3.0 - 0.5)
                        )
                        for j in range(4)
                    },
                    "x_greville_mm": float(self.length * self.greville[i]),
                }
                for i in range(self.n)
            ],
            "bounds": [self.lower, self.upper],
            "volume_weights": self.volume_weight.tolist(),
            "volume_formula": "V(r) = b*L*h0*(a.r)",
            "knot_u": self.knot_u.tolist(),
            "knot_v": self.knot_v.tolist(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path


def make_parameterization(
        n: int,
        length: float = 300.0,
        h0: float = 20.0,
        width: float = 2.0,
        lower: float = 0.4,
        upper: float = 1.6) -> TaperedBeamParameterization:
    knot_u = open_uniform_knots(n)
    return TaperedBeamParameterization(
        n=n,
        length=length,
        h0=h0,
        width=width,
        lower=lower,
        upper=upper,
        knot_u=knot_u,
        knot_v=np.asarray([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
        greville=greville_abscissae(knot_u, n),
        volume_weight=volume_weights(knot_u, n),
    )


# ---------------------------------------------------------------------------
# Initial designs (doc section 10)
# ---------------------------------------------------------------------------

def initial_designs(
        param: TaperedBeamParameterization,
        rng: np.random.Generator | None = None,
        robustness_seeds: tuple[int, ...] = (2026, 2027, 2028),
        perturbation: float = 0.15) -> dict[str, np.ndarray]:
    """Baseline and robustness start designs (doc section 10).

    Random starts are ``P_C(1 + 0.15*normal(0,1))`` with the given
    RNG seeds; the tip-heavy start is ``P_C(1 + 0.3*(2*xi-1))`` using
    the normalized Greville abscissae.
    """

    from projection import project_feasible

    designs: dict[str, np.ndarray] = {
        "ones": np.ones(param.n),
    }
    for seed in robustness_seeds:
        generator = np.random.default_rng(seed)
        z = 1.0 + perturbation * generator.standard_normal(param.n)
        designs[f"rand{seed}"] = project_feasible(
            z, param.volume_weight, param.lower, param.upper
        )
    xi01 = param.greville  # already in [0, 1]
    designs["tipheavy"] = project_feasible(
        1.0 + 0.3 * (2.0 * xi01 - 1.0),
        param.volume_weight, param.lower, param.upper,
    )
    return designs
