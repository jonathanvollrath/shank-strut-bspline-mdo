"""Extract and persist the midsurface mesh data needed for sensitivities.

Implements the data contract of
``docs/analytical_stiffness_sensitivity_C3D6.md`` section 3: after
meshing (and before ``gmsh.finalize()``), capture

- surface node tags, XYZ and UV (parametric coordinates on the parent
  B-spline surface),
- triangle element tags and ordered connectivity,
- boundary edges per named physical group (ordered node pairs, not just
  node sets),

and verify that the Gmsh/OCC parametrization is compatible with the
Python B-spline evaluator.  Persisted as ``.npz`` plus a JSON sidecar
so later analytical work can regenerate solid coordinates from the
saved UV (fixed-UV design updates) without re-meshing.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import gmsh
import numpy as np

from src.geometry.bspline_surface import BSplineSurface
from src.mesh.solid_mesh import SolidWedgeMesh


@dataclass(frozen=True)
class SurfaceMeshData:
    """Reference midsurface mesh (docs section 3.2 storage arrays)."""

    surface_tag: int
    node_tags: np.ndarray  # (Ns,) unique gmsh node tags
    node_xyz: np.ndarray   # (Ns, 3)
    node_uv: np.ndarray    # (Ns, 2) parametric coordinates
    triangle_tags: np.ndarray  # (Nt,)
    triangle_conn: np.ndarray  # (Nt, 3) node tags in connectivity order
    boundary_edges_by_group: dict[str, list[tuple[int, int]]]


def _element_rows(dim: int, entity_tag: int, expected_num_nodes: int):
    """Element tags and connectivity of one entity, one element type."""

    element_types, element_tags_by_type, node_tags_by_type = (
        gmsh.model.mesh.getElements(dim=dim, tag=entity_tag)
    )

    for element_type, element_tags, node_tags in zip(
        element_types, element_tags_by_type, node_tags_by_type, strict=True
    ):
        properties = gmsh.model.mesh.getElementProperties(element_type)
        num_nodes = properties[3]

        if num_nodes != expected_num_nodes:
            raise ValueError(
                f"Unexpected element type {element_type} on entity "
                f"({dim}, {entity_tag}): {num_nodes} nodes, expected "
                f"{expected_num_nodes}."
            )

        connectivity = np.asarray(node_tags, dtype=np.int64).reshape(
            -1, expected_num_nodes
        )
        return (
            np.asarray(element_tags, dtype=np.int64),
            connectivity,
        )

    raise ValueError(
        f"No mesh elements found on entity ({dim}, {entity_tag})."
    )


def extract_surface_mesh(
        surface_tag: int,
        boundary_groups: dict[str, tuple[int, ...]] | None = None,
) -> SurfaceMeshData:
    """Extract nodes, UV, triangles and boundary edges of a surface.

    ``boundary_groups`` maps a group name to the curve entity tags of a
    (1D) physical group; the ordered line connectivity of each curve is
    retained as node pairs.
    """

    node_tags, node_coords, uv = gmsh.model.mesh.getNodes(
        2, surface_tag, includeBoundary=True, returnParametricCoord=True
    )

    node_tags = np.asarray(node_tags, dtype=np.int64)
    node_xyz = np.asarray(node_coords, dtype=float).reshape(-1, 3)

    if len(uv) != 2 * len(node_tags):
        # Parametric coordinates unavailable: recover them from the
        # CAD surface (docs section 3, "Missing surface UV").
        uv = gmsh.model.getParametrization(
            2, surface_tag, node_xyz.ravel().tolist()
        )

    node_uv = np.asarray(uv, dtype=float).reshape(-1, 2)

    if not (len(node_tags) == len(node_xyz) == len(node_uv)):
        raise ValueError(
            "Inconsistent node arrays extracted from the mesh: "
            f"{len(node_tags)} tags, {len(node_xyz)} coordinates, "
            f"{len(node_uv)} parametric coordinates."
        )

    triangle_tags, triangle_conn = _element_rows(2, surface_tag, 3)

    boundary_edges_by_group: dict[str, list[tuple[int, int]]] = {}
    for name, curve_tags in (boundary_groups or {}).items():
        edges: list[tuple[int, int]] = []
        for curve_tag in curve_tags:
            _, line_conn = _element_rows(1, int(curve_tag), 2)
            edges.extend(
                (int(a), int(b)) for a, b in line_conn
            )
        boundary_edges_by_group[name] = edges

    return SurfaceMeshData(
        surface_tag=int(surface_tag),
        node_tags=node_tags,
        node_xyz=node_xyz,
        node_uv=node_uv,
        triangle_tags=triangle_tags,
        triangle_conn=triangle_conn,
        boundary_edges_by_group=boundary_edges_by_group,
    )


def verify_uv_against_surface(
        surface_mesh: SurfaceMeshData,
        surface: BSplineSurface,
        samples: int = 512) -> float:
    """Max ||Python surface(u, v) - gmsh XYZ|| over the mesh nodes.

    Implements the UV compatibility check of docs section 3.1: the
    Gmsh/OCC parametrization must match the Python B-spline convention
    before the coordinates can be regenerated from the saved UV.
    """

    max_mismatch = 0.0

    for start in range(0, len(surface_mesh.node_tags), samples):
        uv_block = surface_mesh.node_uv[start:start + samples]
        xyz_block = surface_mesh.node_xyz[start:start + samples]

        evaluated = surface.evaluate(uv_block[:, 0], uv_block[:, 1])
        # evaluate returns (n_uv, n_uv, 3) for the full tensor product;
        # take the diagonal for point-wise evaluation.
        indices = np.arange(len(uv_block))
        points = evaluated[indices, indices]

        mismatch = np.linalg.norm(points - xyz_block, axis=1)
        max_mismatch = max(max_mismatch, float(np.max(mismatch)))

    return max_mismatch


def save_surface_mesh(
        surface_mesh: SurfaceMeshData,
        output_dir: str | Path,
        prefix: str = "surface_mesh") -> tuple[Path, Path]:
    """Persist the reference mesh arrays (.npz) and metadata (.json)."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    npz_path = output_dir / f"{prefix}.npz"
    json_path = output_dir / f"{prefix}.json"

    np.savez_compressed(
        npz_path,
        surface_tag=np.int64(surface_mesh.surface_tag),
        node_tags=surface_mesh.node_tags,
        node_xyz=surface_mesh.node_xyz,
        node_uv=surface_mesh.node_uv,
        triangle_tags=surface_mesh.triangle_tags,
        triangle_conn=surface_mesh.triangle_conn,
    )

    metadata = {
        "surface_tag": surface_mesh.surface_tag,
        "num_nodes": int(len(surface_mesh.node_tags)),
        "num_triangles": int(len(surface_mesh.triangle_tags)),
        "boundary_edges_by_group": {
            name: [list(edge) for edge in edges]
            for name, edges in surface_mesh.boundary_edges_by_group.items()
        },
    }
    json_path.write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    return npz_path, json_path


def save_solid_mesh(
        solid_mesh: SolidWedgeMesh,
        node_sets: dict[str, list[int]],
        output_dir: str | Path,
        prefix: str = "solid_mesh") -> tuple[Path, Path]:
    """Persist the extruded solid mesh arrays (docs section 4.4).

    Stores the solid node IDs/XYZ, the wedge element IDs and ordered
    connectivity, the parent surface node and layer index of every
    solid node, and the exported node set membership, so analytical
    work can consume the exact mesh the deck was built from.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    npz_path = output_dir / f"{prefix}.npz"
    json_path = output_dir / f"{prefix}.json"

    node_ids = sorted(solid_mesh.points)

    parent_surface_node = np.empty(len(node_ids), dtype=np.int64)
    layer = np.empty(len(node_ids), dtype=np.int64)
    row_of_node = {node: row for row, node in enumerate(node_ids)}
    for surface_node, (bottom, top) in solid_mesh.node_map.items():
        parent_surface_node[row_of_node[bottom]] = surface_node
        layer[row_of_node[bottom]] = 0
        parent_surface_node[row_of_node[top]] = surface_node
        layer[row_of_node[top]] = 1

    wedges = np.asarray(solid_mesh.wedges, dtype=np.int64)

    np.savez_compressed(
        npz_path,
        node_ids=np.asarray(node_ids, dtype=np.int64),
        node_xyz=np.stack([
            np.asarray(solid_mesh.points[node], dtype=float)
            for node in node_ids
        ]),
        wedge_element_ids=wedges[:, 0],
        wedge_conn=wedges[:, 1:],
        parent_surface_node=parent_surface_node,
        layer=layer,
    )

    metadata = {
        "num_nodes": len(node_ids),
        "num_wedges": int(len(wedges)),
        "thickness": solid_mesh.thickness,
        "node_number_offset": solid_mesh.node_number_offset,
        "node_sets": {
            name: [int(node) for node in nodes]
            for name, nodes in node_sets.items()
        },
    }
    json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return npz_path, json_path
