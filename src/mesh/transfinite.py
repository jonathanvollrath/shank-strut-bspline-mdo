"""Transfinite (structured) meshing for four-sided B-spline patch surfaces.

The cantilever verification case (``testing/cantilever_optimization.md``
section 4) requires a uniform parametric grid: ``nx`` intervals along
``u`` and ``ny`` intervals along ``v``, each cell split into two
triangles, with a mesh node exactly at the tip center.  Using an even
``ny`` places a node at ``v = 0.5`` (and the tip load position stays at
(300, 0, 0) for every design because the x coordinates are fixed and
y vanishes at v = 0.5).

The reference mesh of the test document is ``nx=180, ny=12`` -> 2,353
nodes and 4,320 triangles.  Gmsh's default size-based mesher cannot
guarantee a node at the tip center, hence the transfinite constraints.
"""
from dataclasses import dataclass

import gmsh
import numpy as np


@dataclass(frozen=True)
class TransfiniteSpec:
    """Structured mesh sizes in the parametric directions."""

    nx: int
    ny: int

    @property
    def expected_nodes(self) -> int:
        return (self.nx + 1) * (self.ny + 1)

    @property
    def expected_triangles(self) -> int:
        return 2 * self.nx * self.ny


def _curve_endpoint_tags(curve_tag: int) -> list[int]:
    entities = gmsh.model.getBoundary(
        [(1, curve_tag)], oriented=False, combined=False
    )
    return sorted({abs(int(tag)) for dim, tag in entities if dim == 0})


def classify_boundary_curves(surface_tag: int) -> tuple[list[int], list[int]]:
    """Split the four boundary curves of a surface into directions.

    Returns ``(u_running, v_running)`` curve tag lists.  A curve whose
    bounding box x extent exceeds its y extent runs along ``u`` (its
    v coordinate is constant); the opposite case runs along ``v``.  This
    assumes the rectangular-patch layout of the cantilever test case
    where the u direction aligns with the global x axis.
    """

    boundary = gmsh.model.getBoundary(
        [(2, surface_tag)], oriented=False, combined=False
    )
    curves = sorted({abs(int(tag)) for dim, tag in boundary if dim == 1})

    if len(curves) != 4:
        raise ValueError(
            f"Transfinite meshing expects a four-sided surface; surface "
            f"{surface_tag} has {len(curves)} boundary curves."
        )

    u_curves: list[int] = []
    v_curves: list[int] = []

    for curve_tag in curves:
        xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(1, curve_tag)
        x_extent = xmax - xmin
        y_extent = ymax - ymin
        if x_extent > y_extent:
            u_curves.append(curve_tag)
        else:
            v_curves.append(curve_tag)

    if len(u_curves) != 2 or len(v_curves) != 2:
        raise ValueError(
            f"Could not classify the boundary curves of surface "
            f"{surface_tag} into two u-running and two v-running edges "
            f"(got {len(u_curves)} and {len(v_curves)})."
        )

    return u_curves, v_curves


def ordered_corner_points(surface_tag: int) -> list[int]:
    """Boundary corner points in cyclic (loop) order."""

    boundary = gmsh.model.getBoundary(
        [(2, surface_tag)], oriented=False, combined=False
    )
    curves = sorted({abs(int(tag)) for dim, tag in boundary if dim == 1})

    curve_points = {
        curve: _curve_endpoint_tags(curve) for curve in curves
    }
    point_curves: dict[int, set[int]] = {}
    for curve, points in curve_points.items():
        for point in points:
            point_curves.setdefault(point, set()).add(curve)

    corners = [p for p, cs in point_curves.items() if len(cs) == 2]
    if len(point_curves) != 4 or len(corners) != 4:
        raise ValueError(
            f"Surface {surface_tag} does not have four corner points."
        )

    # Walk the boundary loop for a deterministic cyclic corner order.
    start = min(corners)
    order: list[int] = []
    current_point = start
    current_curve = min(point_curves[start])

    while True:
        order.append(current_point)
        p1, p2 = curve_points[current_curve]
        next_point = p2 if p1 == current_point else p1
        if next_point == start:
            break
        next_curves = point_curves[next_point] - {current_curve}
        if len(next_curves) != 1:
            raise ValueError(
                "Boundary curve loop is not a simple closed loop."
            )
        current_curve = next_curves.pop()
        current_point = next_point

    if len(order) != 4:
        raise ValueError(
            f"Expected four corner points in the boundary loop, got "
            f"{len(order)}."
        )

    return order


def apply_transfinite_meshing(
        surface_tag: int,
        spec: TransfiniteSpec) -> None:
    """Constrain a surface to a structured transfinite triangular mesh.

    ``nx + 1`` nodes are placed on the u-running boundary curves and
    ``ny + 1`` on the v-running curves, so the surface fills with a
    (nx x ny) grid of two-triangle cells.
    """

    if spec.nx < 1 or spec.ny < 1:
        raise ValueError(
            f"Transfinite intervals must be positive, got nx={spec.nx}, "
            f"ny={spec.ny}."
        )

    u_curves, v_curves = classify_boundary_curves(surface_tag)

    for curve_tag in u_curves:
        gmsh.model.mesh.setTransfiniteCurve(curve_tag, spec.nx + 1)
    for curve_tag in v_curves:
        gmsh.model.mesh.setTransfiniteCurve(curve_tag, spec.ny + 1)

    corners = ordered_corner_points(surface_tag)
    gmsh.model.mesh.setTransfiniteSurface(surface_tag, "Left", corners)

    print(
        f"Applied transfinite meshing to surface {surface_tag}: "
        f"{spec.nx} x {spec.ny} cells "
        f"({spec.expected_nodes} nodes, {spec.expected_triangles} "
        f"triangles expected)."
    )
