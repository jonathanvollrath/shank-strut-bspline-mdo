"""Design velocity of the extruded solid nodes.

Implements ``docs/analytical_stiffness_sensitivity_C3D6.md`` section
4.2.  For a control-point displacement field ``dP`` (the design
velocity of the control net for a unit step of one design variable),
the midsurface velocity and its parametric derivatives are

    V   = dX/dp     = sum_ij N_i(u) N_j(v) dP_ij,
    V_u = dX_u/dp   = sum_ij N'_i(u) N_j(v) dP_ij,
    V_v = dX_v/dp   = sum_ij N_i(u) N'_j(v) dP_ij,

and, with ``c = X_u x X_v`` and ``n = c / ||c||``,

    c_dot = V_u x X_v + X_u x V_v,
    n_dot = (I - n n^T) c_dot / ||c||.

The solid node derivative at thickness offset ``z_r`` is

    x_dot = V + z_r n_dot.

For the flat cantilever (planar surface, depth-only motion) the normal
derivative vanishes and ``x_dot`` is the pure midsurface velocity
``V = (0, 2v - 1, 0)`` of ``testing/cantilever_optimization.md``
section 2.
"""
from dataclasses import dataclass

import numpy as np

from src.geometry.bspline_surface import BSplineSurface
from src.geometry.parametrization import TiedParameterization
from src.mesh.solid_mesh import SolidWedgeMesh


def control_net_displacement(
        parameterization: TiedParameterization) -> np.ndarray:
    """Control-point displacement field for a unit step of ``p``.

    Shape ``(n_u, n_v, 3)``: only the parameterization axis moves, by
    ``dP_dp`` per control point (zero for non-design points).
    """

    if parameterization.axis != "y":
        raise NotImplementedError(
            f"Only the 'y' axis is supported, got '{parameterization.axis}'."
        )

    dP = np.zeros(parameterization.design.ctrl_net.shape)
    dP[..., 1] = parameterization.dP_dp
    return dP


def _paired_basis(
        surface: BSplineSurface,
        uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Basis matrices for paired (u, v) points, shape (M, n_basis)."""

    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    Bu = surface.basis_u(uv[:, 0]).toarray()
    Bv = surface.basis_v(uv[:, 1]).toarray()
    dBu = surface.basis_u_derivative(uv[:, 0])
    dBv = surface.basis_v_derivative(uv[:, 1])
    return Bu, Bv, dBu, dBv


def evaluate_points(surface: BSplineSurface, uv: np.ndarray) -> np.ndarray:
    """Point-wise surface evaluation at paired (u, v), shape (M, 3)."""

    Bu, Bv, _, _ = _paired_basis(surface, uv)
    return np.einsum(
        "ki,kj,ijc->kc", Bu, Bv, surface.ctrl_net
    )


def midsurface_position_and_derivatives(
        surface: BSplineSurface,
        uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """X, X_u, X_v at paired (u, v) points, each shape (M, 3)."""

    Bu, Bv, dBu, dBv = _paired_basis(surface, uv)
    net = surface.ctrl_net

    X = np.einsum("ki,kj,ijc->kc", Bu, Bv, net)
    X_u = np.einsum("ki,kj,ijc->kc", dBu, Bv, net)
    X_v = np.einsum("ki,kj,ijc->kc", Bu, dBv, net)
    return X, X_u, X_v


def velocity_fields(
        surface: BSplineSurface,
        dP: np.ndarray,
        uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Midsurface velocity, normal derivative and normal.

    Returns ``(V, n_dot, n)``; each has shape (M, 3) for the M paired
    (u, v) points.  The surface derivatives are evaluated on the
    current design (the control net held by ``surface``).
    """

    X, X_u, X_v = midsurface_position_and_derivatives(surface, uv)
    V, V_u, V_v = midsurface_velocity(surface, dP, uv)

    c = np.cross(X_u, X_v)
    c_norm = np.linalg.norm(c, axis=1)
    if np.any(c_norm <= 0.0):
        raise ValueError(
            "Degenerate surface normal at one or more mesh nodes."
        )
    n = c / c_norm[:, None]

    c_dot = np.cross(V_u, X_v) + np.cross(X_u, V_v)
    n_dot = (
        c_dot - n * np.einsum("kc,kc->k", n, c_dot)[:, None]
    ) / c_norm[:, None]

    return V, n_dot, n


def midsurface_velocity(
        surface: BSplineSurface,
        dP: np.ndarray,
        uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """V, V_u, V_v at paired (u, v) points, each shape (M, 3)."""

    Bu, Bv, dBu, dBv = _paired_basis(surface, uv)

    V = np.einsum("ki,kj,ijc->kc", Bu, Bv, dP)
    V_u = np.einsum("ki,kj,ijc->kc", dBu, Bv, dP)
    V_v = np.einsum("ki,kj,ijc->kc", Bu, dBv, dP)
    return V, V_u, V_v


@dataclass(frozen=True)
class SolidNodeDerivatives:
    """Design velocity of every solid (wedge) node."""

    node_ids: np.ndarray  # (N,) solid node numbers
    dx_dp: np.ndarray     # (N, 3) coordinate derivatives


def solid_node_derivatives(
        surface: BSplineSurface,
        parameterization: TiedParameterization,
        surface_node_tags: np.ndarray,
        surface_node_uv: np.ndarray,
        solid_mesh: SolidWedgeMesh,
        thickness: float) -> SolidNodeDerivatives:
    """Design velocity of the extruded wedge nodes.

    The bottom/top wedge nodes are the midsurface nodes offset by
    +/-(thickness/2) along the surface normal, so their derivatives are
    ``V -/+ (thickness/2) n_dot`` per docs section 4.2.  The returned
    arrays are ordered by node number for direct alignment with the
    solid node coordinate and displacement arrays.
    """

    dP = control_net_displacement(parameterization)

    surface_node_tags = np.asarray(surface_node_tags, dtype=np.int64)
    uv = np.asarray(surface_node_uv, dtype=float).reshape(-1, 2)

    if len(surface_node_tags) != len(uv):
        raise ValueError(
            f"Node tags ({len(surface_node_tags)}) and UV coordinates "
            f"({len(uv)}) must have the same length."
        )

    V, n_dot, _ = velocity_fields(surface, dP, uv)

    half_thickness = 0.5 * float(thickness)

    derivatives: dict[int, np.ndarray] = {}
    for k, tag in enumerate(surface_node_tags):
        if int(tag) not in solid_mesh.node_map:
            raise ValueError(
                f"Surface node {int(tag)} has no wedge counterpart."
            )
        bottom, top = solid_mesh.node_map[int(tag)]
        derivatives[int(bottom)] = V[k] - half_thickness * n_dot[k]
        derivatives[int(top)] = V[k] + half_thickness * n_dot[k]

    node_ids = np.asarray(sorted(derivatives), dtype=np.int64)
    dx_dp = np.stack([derivatives[int(node)] for node in node_ids])

    return SolidNodeDerivatives(node_ids=node_ids, dx_dp=dx_dp)


def extrusion_normal_mismatch(
        surface: BSplineSurface,
        surface_node_tags: np.ndarray,
        surface_node_uv: np.ndarray,
        solid_mesh: SolidWedgeMesh,
        thickness: float) -> float:
    """Max deviation of the mesh extrusion direction from the exact normal.

    The wedge extrusion uses area-weighted node normals of the triangle
    mesh; for curved surfaces these differ slightly from the exact
    surface normal used by the design-velocity formula.  A large value
    means the fixed-UV coordinate regeneration of the analytical work
    would not reproduce the actual pipeline mesh; for the flat
    cantilever it is zero to machine precision.
    """

    surface_node_tags = np.asarray(surface_node_tags, dtype=np.int64)
    uv = np.asarray(surface_node_uv, dtype=float).reshape(-1, 2)

    _, X_u, X_v = midsurface_position_and_derivatives(surface, uv)
    c = np.cross(X_u, X_v)
    c_norm = np.linalg.norm(c, axis=1)
    n = c / c_norm[:, None]

    thickness = float(thickness)
    max_mismatch = 0.0
    for k, tag in enumerate(surface_node_tags):
        bottom, top = solid_mesh.node_map[int(tag)]
        direction = (
            np.asarray(solid_mesh.points[int(top)], dtype=float)
            - np.asarray(solid_mesh.points[int(bottom)], dtype=float)
        ) / thickness
        max_mismatch = max(
            max_mismatch, float(np.linalg.norm(direction - n[k]))
        )

    return max_mismatch
