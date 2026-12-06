"""Verification of the extruded solid-node design velocity.

Two checks (no solver dependency), following
``docs/analytical_stiffness_sensitivity_C3D6.md`` section 10
("Solid node derivative"):

1. Flat cantilever surface: the midsurface velocity must equal the
   analytical derivative ``[0, 2v - 1, 0]`` of
   ``testing/cantilever_optimization.md`` section 2, and the normal
   derivative must vanish.

2. Curved surface: the solid-node derivative ``V + z n_dot`` is
   compared against central finite differences of the actual
   coordinate generation ``S_p(u, v) + z n_p(u, v)`` at fixed UV,
   which exercises the full normal-derivative chain rule.

Run:  python verification/test_design_velocity.py
"""
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.geometry.bspline_surface import BSplineSurface  # noqa: E402
from src.geometry.parametrization import (  # noqa: E402
    LINEAR_RAMP_V,
    ControlNetDesignData,
    TiedParameterization,
)
from src.sensitivity.design_velocity import (  # noqa: E402
    control_net_displacement,
    evaluate_points,
    midsurface_position_and_derivatives,
    velocity_fields,
)
from src.settings import load_config  # noqa: E402

rng = np.random.default_rng(6644)

KNOTS = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])


def _cantilever_parameterization() -> TiedParameterization:
    config = load_config(
        PROJECT_ROOT / "config" / "cantilever.yaml"
    )
    csv_path = PROJECT_ROOT / "data" / "user" / "cantilever_control_net.csv"

    net = np.zeros((4, 4, 3))
    for i in range(4):
        for j in range(4):
            net[i, j] = [100.0 * i, (2.0 * j / 3.0 - 1.0) * 10.0, 0.0]

    design = ControlNetDesignData(
        surface_id="cantilever_surface",
        ctrl_net=net,
        is_design=np.ones((4, 4), dtype=bool),
        point_ids=np.array(
            [[f"cp_u{i:02d}_v{j:02d}" for j in range(4)] for i in range(4)],
            dtype=object,
        ),
        u_tags=np.full((4, 4), "", dtype=object),
        v_tags=np.full((4, 4), "", dtype=object),
    )

    ramp = 2.0 * np.arange(4, dtype=float) / 3.0 - 1.0
    dP_dp = design.is_design.astype(float) * ramp[np.newaxis, :]

    return TiedParameterization(
        variable="p",
        axis="y",
        bounds=tuple(
            float(b) for b in config["optimization"]["bounds"]
        ),
        design=design,
        dP_dp=dP_dp,
    )


def check_flat_cantilever() -> list[tuple[str, bool, float]]:
    parameterization = _cantilever_parameterization()
    surface = BSplineSurface(
        ctrl_net=parameterization.evaluate(0.0),
        knot_u=KNOTS,
        knot_v=KNOTS,
        deg_u=3,
        deg_v=3,
    )
    dP = control_net_displacement(parameterization)

    uv = np.column_stack((
        rng.random(200),
        rng.random(200),
    ))
    V, n_dot, _ = velocity_fields(surface, dP, uv)

    # md section 2: dS/dp = [0, 2v - 1, 0]
    exact = np.column_stack((
        np.zeros(len(uv)),
        2.0 * uv[:, 1] - 1.0,
        np.zeros(len(uv)),
    ))
    velocity_error = float(np.abs(V - exact).max())

    # Planar surface with depth-only motion: the normal cannot rotate.
    normal_error = float(np.abs(n_dot).max())

    return [
        (
            "flat: V equals md analytic dS/dp",
            velocity_error < 1e-10,
            velocity_error,
        ),
        (
            "flat: normal derivative vanishes",
            normal_error < 1e-10,
            normal_error,
        ),
    ]


def check_curved_surface() -> list[tuple[str, bool, float]]:
    """Curved 4x4 B-spline: FD of the exact extrusion vs V + z n_dot."""

    # Curved base net: parabolic z bump over the unit square.
    base = np.zeros((4, 4, 3))
    for i in range(4):
        for j in range(4):
            u = i / 3.0
            v = j / 3.0
            base[i, j] = [
                100.0 * u,
                30.0 * v - 15.0,
                8.0 * u * (1.0 - u) + 5.0 * v * (1.0 - v),
            ]

    # Design motion: vertical control-point ramp (plus a small x
    # component to exercise a fully 3D velocity field).
    dP = np.zeros((4, 4, 3))
    for j in range(4):
        ramp = 2.0 * j / 3.0 - 1.0
        dP[:, j, 1] = 2.0 * ramp
        dP[:, j, 0] = 0.3 * ramp

    def surface_at(p: float) -> BSplineSurface:
        return BSplineSurface(
            ctrl_net=base + p * dP,
            knot_u=KNOTS,
            knot_v=KNOTS,
            deg_u=3,
            deg_v=3,
        )

    uv = np.column_stack((rng.random(300), rng.random(300)))
    z = rng.uniform(-1.5, 1.5, size=len(uv))

    p0 = 0.7
    h = 1e-6

    def extruded_points(p: float) -> np.ndarray:
        surface = surface_at(p)
        X, X_u, X_v = midsurface_position_and_derivatives(surface, uv)
        c = np.cross(X_u, X_v)
        n = c / np.linalg.norm(c, axis=1)[:, None]
        return evaluate_points(surface, uv) + z[:, None] * n

    fd = (extruded_points(p0 + h) - extruded_points(p0 - h)) / (2.0 * h)

    V, n_dot, _ = velocity_fields(surface_at(p0), dP, uv)
    analytical = V + z[:, None] * n_dot

    scale = np.abs(fd).max()
    relative_error = float(np.abs(analytical - fd).max() / scale)

    return [
        (
            "curved: V + z n_dot vs central FD",
            relative_error < 1e-6,
            relative_error,
        )
    ]


def main() -> int:
    all_checks: list[tuple[str, bool, float]] = []
    all_checks += check_flat_cantilever()
    all_checks += check_curved_surface()

    print("Design velocity verification")
    print("-" * 72)
    failed = 0
    for description, passed, value in all_checks:
        status = "PASS" if passed else "FAIL"
        failed += not passed
        print(f"  [{status}] {description:<40} max error = {value:.3e}")
    print("-" * 72)
    print(f"{len(all_checks) - failed}/{len(all_checks)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
