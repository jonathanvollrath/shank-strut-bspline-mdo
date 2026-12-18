"""Test-case definitions for experiment 01.

Implements the two design-variable parameterizations of
``docs/experiment_01_cantilever_verification.md`` section 2 on top of
the existing cantilever benchmark (``testing/cantilever_optimization.md``
section 2):

- **Case A** (scalar): the existing tied vertical ramp.  Every control
  point of the 4x4 net moves vertically with ``dy/dp = 2j/(n_v-1) - 1``
  (=-1, -1/3, +1/3, +1 for j = 0..3), i.e. exactly the production
  ``linear_ramp_v`` rule, so ``h(p) = 20 + 2p``.

- **Case B** (8 variables): the control points of the two interior
  longitudinal columns (u-index 1 and 2) move vertically and
  independently; both end columns stay fixed so the clamp and loaded
  end remain unchanged.  The design variables are offsets from the
  initial control net, bounded by +/-2 mm.

Both cases share the identical initial control net, mesh topology, UV
coordinates, constraints and load vector, so a single pipeline run at
the zero design provides the reference mesh for both.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.geometry.parametrization import (
    ControlNetDesignData,
    TiedParameterization,
    load_control_net_design_data,
    load_parameterization,
)

# Working specification of docs/experiment_01_cantilever_verification.md
# section 2, verified against the repository configuration in setup.
DOC_SPECIFICATION = {
    "beam_length_mm": 300.0,
    "initial_beam_height_mm": 20.0,
    "beam_thickness_mm": 2.0,
    "youngs_modulus_mpa": 70000.0,
    "poissons_ratio": 0.3,
    "tip_force_n": 5.0,
    "u_degree": 3,
    "v_degree": 3,
    "control_net_shape": (4, 4),
    "movement": "vertical only",
    "max_abs_movement_mm": 2.0,
    "objective": "minimize compliance",
    "element_type": "C3D6",
}


class ConfigurationMismatch(ValueError):
    """Raised when the repo config deviates from the doc specification."""


@dataclass(frozen=True)
class CaseSpec:
    """Design-variable parameterization of one test case."""

    name: str                    # "A" or "B"
    title: str
    description: str
    n_design: int
    bounds: tuple[float, float]  # same box for every variable
    design_labels: tuple[str, ...]
    baseline_net: np.ndarray     # (n_u, n_v, 3) initial control net
    dP: np.ndarray               # (n_u, n_v, n) per-variable y velocity
    design_data: ControlNetDesignData

    def control_net(self, p: np.ndarray) -> np.ndarray:
        """Control net at design vector ``p`` (offsets, linear mapping)."""

        p = np.asarray(p, dtype=float).reshape(-1)
        if p.size != self.n_design:
            raise ValueError(
                f"Case {self.name}: expected {self.n_design} design "
                f"variables, got {p.size}."
            )
        net = self.baseline_net.copy()
        net[..., 1] = net[..., 1] + np.einsum("ijl,l->ij", self.dP, p)
        return net

    def control_net_derivative(self) -> np.ndarray:
        """d(control point y)/dp_l, shape (n_u, n_v, n)."""

        return self.dP

    def check_bounds(self, p: np.ndarray) -> None:
        p = np.asarray(p, dtype=float)
        lower, upper = self.bounds
        if np.any(p < lower) or np.any(p > upper):
            raise ValueError(
                f"Case {self.name}: design {p.tolist()} outside bounds "
                f"[{lower}, {upper}]."
            )

    def movable_mask(self) -> np.ndarray:
        """(n_u, n_v) bool mask of control points affected by any variable."""

        return np.any(self.dP != 0.0, axis=2)


def _case_a_spec(
        design_data: ControlNetDesignData,
        bounds: tuple[float, float]) -> CaseSpec:
    n_u, n_v = design_data.ctrl_net.shape[:2]
    ramp = 2.0 * np.arange(n_v, dtype=float) / (n_v - 1) - 1.0
    dP = (design_data.is_design.astype(float)
          * ramp[np.newaxis, :])[..., np.newaxis]  # (n_u, n_v, 1)
    return CaseSpec(
        name="A",
        title="Case A - single tied design variable",
        description=(
            "All 16 control points move vertically, tied to one scalar p "
            "through dy/dp = 2j/(n_v-1)-1 (production linear_ramp_v rule); "
            "h(p) = 20 + 2p, bounds [-2, 2] mm. Beam-theory optimum "
            "p* = +2 mm."
        ),
        n_design=1,
        bounds=bounds,
        design_labels=("p",),
        baseline_net=design_data.ctrl_net.copy(),
        dP=dP,
        design_data=design_data,
    )


def _case_b_spec(
        design_data: ControlNetDesignData,
        bounds: tuple[float, float]) -> CaseSpec:
    n_u, n_v = design_data.ctrl_net.shape[:2]
    if n_u != 4 or n_v != 4:
        raise ValueError(
            f"Case B requires the 4x4 control net of the cantilever "
            f"benchmark, got {n_u}x{n_v}."
        )

    # Interior longitudinal columns i = 1, 2; vertical rows j = 0..3.
    # Variable order: column 1 top-to-bottom, then column 2.
    labels = []
    dP = np.zeros((n_u, n_v, 8))
    column = 0
    for i in (1, 2):
        for j in range(n_v):
            labels.append(f"cp({i},{j})")
            dP[i, j, column] = 1.0
            column += 1

    return CaseSpec(
        name="B",
        title="Case B - eight independent control points",
        description=(
            "The eight control points of the two interior longitudinal "
            "columns (u-index 1, 2) move vertically and independently "
            "(offsets from the initial net, bounds [-2, 2] mm); both end "
            "columns are fixed so the clamp and loaded end remain "
            "unchanged. The global optimum is not known a priori."
        ),
        n_design=8,
        bounds=bounds,
        design_labels=tuple(labels),
        baseline_net=design_data.ctrl_net.copy(),
        dP=dP,
        design_data=design_data,
    )


def load_case(
        name: str,
        scenario_config: dict,
        control_points_csv) -> CaseSpec:
    """Build a CaseSpec from the cantilever scenario configuration."""

    optimization = scenario_config.get("optimization", {}) or {}
    bounds = tuple(float(b) for b in optimization.get("bounds", (-2.0, 2.0)))

    design_data = load_control_net_design_data(control_points_csv)

    if name.upper() == "A":
        spec = _case_a_spec(design_data, bounds)
    elif name.upper() == "B":
        spec = _case_b_spec(design_data, bounds)
    else:
        raise ValueError(f"Unknown case '{name}'; expected 'A' or 'B'.")

    # Cross-check Case A against the production tied parameterization:
    # the experiment must reuse the existing mapping, not redefine it.
    production = load_parameterization(control_points_csv, scenario_config)
    if name.upper() == "A":
        if not np.allclose(production.dP_dp, spec.dP[..., 0]):
            raise ConfigurationMismatch(
                "Case A ramp disagrees with the production "
                "TiedParameterization linear_ramp_v rule."
            )
    return spec


def load_production_parameterization(
        scenario_config: dict, control_points_csv) -> TiedParameterization:
    return load_parameterization(control_points_csv, scenario_config)


def verify_configuration(scenario_config: dict) -> list[dict]:
    """Compare the repository cantilever configuration with the doc
    working specification (doc section 2: "verify them ... and document
    any differences instead of silently changing a functioning test
    case").
    """

    geometry = scenario_config["geometry"]
    material = scenario_config["analysis"]["material"]
    loads = scenario_config["analysis"]["loads"]["tip_load"]
    surface = geometry["surface_definition"]
    optimization = scenario_config["optimization"]

    checks: list[tuple[str, object, object]] = [
        ("beam length [mm]", DOC_SPECIFICATION["beam_length_mm"],
         float(loads["position"][0])),
        ("thickness [mm]", DOC_SPECIFICATION["beam_thickness_mm"],
         float(geometry["thickness"])),
        ("E [MPa]", DOC_SPECIFICATION["youngs_modulus_mpa"],
         float(material["youngs_modulus"])),
        ("nu", DOC_SPECIFICATION["poissons_ratio"],
         float(material["poissons_ratio"])),
        ("tip force [N]", DOC_SPECIFICATION["tip_force_n"],
         float(loads["magnitude"])),
        ("u degree", DOC_SPECIFICATION["u_degree"], int(surface["u_degree"])),
        ("v degree", DOC_SPECIFICATION["v_degree"], int(surface["v_degree"])),
        ("movement", DOC_SPECIFICATION["movement"],
         "vertical only" if str(
             optimization["parameterization"]["axis"]
         ).lower() == "y" else str(
             optimization["parameterization"]["axis"]
         )),
        ("bound magnitude [mm]", DOC_SPECIFICATION["max_abs_movement_mm"],
         max(abs(b) for b in optimization["bounds"])),
        ("element type", DOC_SPECIFICATION["element_type"], "C3D6"),
        ("objective", DOC_SPECIFICATION["objective"],
         "minimize compliance"),
    ]

    return [
        {
            "item": label,
            "doc_spec": spec_value,
            "repo": repo_value,
            "match": _values_match(spec_value, repo_value),
        }
        for label, spec_value, repo_value in checks
    ]


def _values_match(spec: object, repo: object) -> bool:
    if isinstance(spec, (int, float)) and isinstance(repo, (int, float)):
        return abs(float(spec) - float(repo)) <= 1e-12
    return str(spec).strip().lower() == str(repo).strip().lower()


def verify_net_against_spec(
        design_data: ControlNetDesignData) -> list[dict]:
    """Geometry-level spec checks (height, net shape, planarity)."""

    net = design_data.ctrl_net
    n_u, n_v = net.shape[:2]
    y_min = float(net[..., 1].min())
    y_max = float(net[..., 1].max())

    results = [
        {
            "item": "control net shape",
            "doc_spec": "4 x 4",
            "repo": f"{n_u} x {n_v}",
            "match": (n_u, n_v) == DOC_SPECIFICATION["control_net_shape"],
        },
        {
            "item": "initial height [mm]",
            "doc_spec": DOC_SPECIFICATION["initial_beam_height_mm"],
            "repo": y_max - y_min,
            "match": abs((y_max - y_min)
                         - DOC_SPECIFICATION["initial_beam_height_mm"]) <= 1e-9,
        },
        {
            "item": "net symmetric about y = 0",
            "doc_spec": True,
            "repo": abs(y_max + y_min) <= 1e-9,
            "match": abs(y_max + y_min) <= 1e-9,
        },
        {
            "item": "net planar (z = 0)",
            "doc_spec": True,
            "repo": float(np.abs(net[..., 2]).max()),
            "match": float(np.abs(net[..., 2]).max()) <= 1e-12,
        },
    ]
    return results


def verify_case_a_uniform_height(
        case: CaseSpec,
        scenario_config: dict) -> dict:
    """Confirm the scalar mapping changes the beam height uniformly.

    Doc section 2.1: "Confirm that the existing scalar mapping actually
    changes height uniformly, rather than translating or bending the
    whole beam."  For the equally spaced bicubic net the surface is
    exactly S(u, v; p) = [L u, (2v - 1)(h0/2 + p), 0].
    """

    from src.geometry.bspline_surface import BSplineSurface
    from src.geometry.bspline_surface import (
        import_degrees_from_config,
        import_knot_vectors_from_config,
    )

    knot_u, knot_v = import_knot_vectors_from_config(scenario_config)
    deg_u, deg_v = import_degrees_from_config(scenario_config)

    uu, vv = np.meshgrid(np.linspace(0.0, 1.0, 9), np.linspace(0.0, 1.0, 7))
    uv = np.column_stack((uu.ravel(), vv.ravel()))

    errors = {}
    for p in (-2.0, -1.0, 0.0, 1.0, 2.0):
        surface = BSplineSurface(
            ctrl_net=case.control_net(np.array([p])),
            knot_u=knot_u, knot_v=knot_v, deg_u=deg_u, deg_v=deg_v,
        )
        Bu = surface.basis_u(uv[:, 0]).toarray()
        Bv = surface.basis_v(uv[:, 1]).toarray()
        points = np.einsum(
            "ki,kj,ijc->kc", Bu, Bv, surface.ctrl_net
        )
        expected = np.column_stack((
            300.0 * uv[:, 0],
            (2.0 * uv[:, 1] - 1.0) * (10.0 + p),
            np.zeros(len(uv)),
        ))
        errors[p] = float(np.abs(points - expected).max())

    max_error = max(errors.values())
    height = lambda p: 20.0 + 2.0 * p  # noqa: E731
    return {
        "description": "S(u,v;p) = [300u, (2v-1)(10+p), 0] exactness",
        "per_p_max_abs_error_mm": errors,
        "max_abs_error_mm": max_error,
        "uniform_height": max_error <= 1e-9,
        "height_formula": "h(p) = 20 + 2p",
        "heights_mm": {str(p): height(p) for p in errors},
    }


# ---------------------------------------------------------------------------
# Configuration designs used by Parts A/B (doc section 6 table)
# ---------------------------------------------------------------------------

def configuration_designs(
        case: CaseSpec,
        experiment_config: dict,
        random_design: np.ndarray) -> dict[str, np.ndarray]:
    """The four verification designs of doc section 6.

    Case A: initial p=0, perturbed p=-1 mm, perturbed p=+1 mm, seeded
    random interior scalar.  Case B: zero vector, two documented
    feasible nonzero designs, seeded random interior vector.
    """

    setup = experiment_config.get("setup", {}) or {}

    if case.name == "A":
        designs = {
            "initial": np.zeros(1),
            "perturbed_minus": np.array([-1.0]),
            "perturbed_plus": np.array([1.0]),
            "random_interior": np.asarray(random_design, dtype=float).reshape(1),
        }
    else:
        checkpoints = setup.get("case_B_checkpoints", {}) or {}
        alternating = np.asarray(
            checkpoints.get("alternating",
                            [0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5]),
            dtype=float,
        )
        graded = np.asarray(
            checkpoints.get("graded",
                            [0.8, 0.6, 0.4, 0.2, -0.2, -0.4, -0.6, -0.8]),
            dtype=float,
        )
        designs = {
            "initial": np.zeros(8),
            "perturbed_alternating": alternating,
            "perturbed_graded": graded,
            "random_interior": np.asarray(random_design, dtype=float).reshape(8),
        }

    for label, design in designs.items():
        case.check_bounds(design)
    return designs


class FrozenNetParameterization:
    """Pipeline-compatible shim evaluating one fixed control net.

    ``evaluate_design`` consumes a ``TiedParameterization``-like object
    (``bounds``, scalar ``evaluate``, ``design`` metadata).  For Case B
    checkpoint designs there is no scalar tied parameterization, so this
    shim presents the control net of an arbitrary design vector as a
    static parameterization at p = 0.  It is used only to reproduce the
    Gmsh/CalculiX pipeline at fixed checkpoint designs for consistency
    verification; the experiment model itself never uses it.
    """

    def __init__(self, case: CaseSpec, design: np.ndarray):
        self.case = case
        self.net = case.control_net(design)
        self.bounds = case.bounds
        self.design = case.design_data
        self.variable = f"{case.name}_checkpoint"
        self.axis = "y"

    def evaluate(self, p: float) -> np.ndarray:
        if float(p) != 0.0:
            raise ValueError(
                "FrozenNetParameterization only supports p = 0 "
                "(the design vector is baked into the control net)."
            )
        return self.net.copy()
