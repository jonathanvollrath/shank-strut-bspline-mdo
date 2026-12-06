from pathlib import Path
from dataclasses import dataclass

import gmsh
import numpy as np


@dataclass(frozen=True)
class SolidWedgeMesh:
    """C3D6 wedge mesh extruded from the 2D triangular surface mesh.

    Every 2D mesh node used by the surface triangles is offset by
    +/- thickness/2 along its (area-weighted) surface normal, giving a
    bottom and a top node. Every 2D triangle becomes one C3D6 wedge
    that keeps the triangle's element number, so element face labels
    computed for the 2D mesh (side faces S3/S4/S5 over the triangle
    edges) apply unchanged to the wedges.

    Node numbering: the bottom node keeps the 2D node number, the top
    node number is the 2D node number plus an offset above the largest
    2D node number.
    """

    points: dict[int, tuple[float, float, float]]
    wedges: tuple[tuple[int, ...], ...]
    node_map: dict[int, tuple[int, int]]
    thickness: float
    node_number_offset: int

    def map_group_nodes(self, curve_tags: tuple[int, ...]) -> list[int]:
        """Wedge node numbers (bottom and top) for nodes on the given curves.

        The nodes are taken from the 1D mesh elements on the curves
        (physical groups such as hole rims or the symmetry edge) and
        mapped to their two wedge nodes.
        """

        nodes: set[int] = set()

        for curve_tag in curve_tags:
            element_types, _, node_tags_by_type = (
                gmsh.model.mesh.getElements(dim=1, tag=curve_tag)
            )

            for element_type, node_tags in zip(
                element_types, node_tags_by_type, strict=True
            ):
                properties = gmsh.model.mesh.getElementProperties(element_type)
                num_nodes = properties[3]

                if num_nodes != 2:
                    raise ValueError(
                        f"Unexpected number of nodes for element type "
                        f"{element_type} on curve {curve_tag}. Expected 2, "
                        f"got {num_nodes}."
                    )

                connectivity = np.asarray(node_tags, dtype=int).reshape(-1, 2)
                nodes.update(int(n) for n in connectivity.ravel())

        mapped: list[int] = []
        for node in sorted(nodes):
            if node not in self.node_map:
                raise ValueError(
                    f"Node {node} on a physical group curve is not used by "
                    "the surface mesh and has no wedge counterpart."
                )
            bottom, top = self.node_map[node]
            mapped.extend((bottom, top))

        return mapped


def build_solid_wedge_mesh(surface_tag: int, thickness: float) -> SolidWedgeMesh:
    """Extrude the 2D triangular mesh of a surface into C3D6 wedges.

    Each wedge's bottom face keeps the orientation convention required
    by CalculiX (bottom face 1-2-3 right-hand normal pointing toward
    the top face 4-5-6); a non-positive wedge orientation raises.
    """

    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    node_tags = [int(tag) for tag in node_tags]
    coords = np.asarray(node_coords, dtype=float).reshape(-1, 3)
    tag_to_index = {tag: i for i, tag in enumerate(node_tags)}

    element_types, element_tags_by_type, node_tags_by_type = (
        gmsh.model.mesh.getElements(dim=2, tag=surface_tag)
    )

    tri_tags: list[int] | None = None
    tri_conn: np.ndarray | None = None

    for element_type, element_tags, element_node_tags in zip(
        element_types, element_tags_by_type, node_tags_by_type, strict=True
    ):
        properties = gmsh.model.mesh.getElementProperties(element_type)
        num_nodes = properties[3]

        if num_nodes != 3:
            continue

        tri_tags = [int(tag) for tag in element_tags]
        tri_conn = np.asarray(element_node_tags, dtype=int).reshape(-1, 3)
        break

    if tri_tags is None or tri_conn is None:
        raise ValueError(
            f"No triangular elements found on surface {surface_tag} to "
            "extrude into C3D6 wedges."
        )

    # Area-weighted node normals from the (consistently oriented)
    # triangle normals.
    indices = np.asarray(
        [[tag_to_index[int(n)] for n in row] for row in tri_conn],
        dtype=int,
    )
    p1 = coords[indices[:, 0]]
    p2 = coords[indices[:, 1]]
    p3 = coords[indices[:, 2]]

    face_normals = np.cross(p2 - p1, p3 - p1)

    node_normals = np.zeros_like(coords)
    for col in range(3):
        np.add.at(node_normals, indices[:, col], face_normals)

    used_tags = sorted({int(n) for n in tri_conn.ravel()})

    normals_lookup: dict[int, np.ndarray] = {}
    for tag in used_tags:
        vec = node_normals[tag_to_index[tag]]
        length = float(np.linalg.norm(vec))
        if length <= 0.0:
            raise ValueError(
                f"Degenerate surface normal at node {tag}; cannot extrude "
                "the mesh into wedges."
            )
        normals_lookup[tag] = vec / length

    # Bottom nodes keep the 2D node numbers, top nodes are offset above
    # the largest 2D node number.
    max_node_tag = max(node_tags)
    node_number_offset = (max_node_tag // 1000 + 1) * 1000
    half_thickness = 0.5 * float(thickness)

    node_map: dict[int, tuple[int, int]] = {}
    points: dict[int, tuple[float, float, float]] = {}

    for tag in used_tags:
        p = coords[tag_to_index[tag]]
        n = normals_lookup[tag]

        bottom = tag
        top = tag + node_number_offset

        node_map[tag] = (bottom, top)
        points[bottom] = (
            float(p[0] - half_thickness * n[0]),
            float(p[1] - half_thickness * n[1]),
            float(p[2] - half_thickness * n[2]),
        )
        points[top] = (
            float(p[0] + half_thickness * n[0]),
            float(p[1] + half_thickness * n[1]),
            float(p[2] + half_thickness * n[2]),
        )

    wedges: list[tuple[int, ...]] = []

    for element_tag, (n1, n2, n3) in zip(tri_tags, tri_conn, strict=True):
        b1, b2, b3 = (node_map[int(m)][0] for m in (n1, n2, n3))
        t1, t2, t3 = (node_map[int(m)][1] for m in (n1, n2, n3))

        # CalculiX C3D6 orientation: the bottom face (1, 2, 3) right-hand
        # normal must point toward the top face (4, 5, 6).
        pb1 = np.asarray(points[b1], dtype=float)
        pb2 = np.asarray(points[b2], dtype=float)
        pb3 = np.asarray(points[b3], dtype=float)
        pt1 = np.asarray(points[t1], dtype=float)

        orientation = float(
            np.dot(np.cross(pb2 - pb1, pb3 - pb1), pt1 - pb1)
        )
        if orientation <= 0.0:
            raise ValueError(
                f"Wedge for element {element_tag} has a non-positive "
                "orientation; the surface mesh is not consistently "
                "oriented."
            )

        wedges.append((element_tag, b1, b2, b3, t1, t2, t3))

    print(
        f"Extruded {len(wedges)} triangles into C3D6 wedges "
        f"({len(points)} nodes, thickness {thickness:g})."
    )

    return SolidWedgeMesh(
        points=points,
        wedges=tuple(wedges),
        node_map=node_map,
        thickness=float(thickness),
        node_number_offset=node_number_offset,
    )


def write_solid_mesh_inp(
    inp_path: str | Path,
    solid_mesh: SolidWedgeMesh,
    node_sets: dict[str, list[int]],
    elset_name: str = "structure",
) -> None:
    """Write the C3D6 wedge mesh as a CalculiX/Abaqus .inp file.

    Writes nodes, wedge elements (one element set) and the given node
    sets. The coupling surfaces and reference nodes for loads are
    appended later by the load writers.
    """

    inp_path = Path(inp_path)

    lines: list[str] = [
        "** Solid C3D6 wedge mesh generated by shank-strut-bspline-mdo",
        f"** Extruded from the 2D surface mesh, thickness = {solid_mesh.thickness:g} mm",
        f"** Bottom nodes keep the 2D node numbers; top nodes = 2D node number + {solid_mesh.node_number_offset}",
        "*NODE",
    ]

    for number in sorted(solid_mesh.points):
        x, y, z = solid_mesh.points[number]
        lines.append(f"{number}, {x:.12g}, {y:.12g}, {z:.12g}")

    lines.append(f"*ELEMENT, TYPE=C3D6, ELSET={elset_name}")
    for wedge in solid_mesh.wedges:
        lines.append(", ".join(str(n) for n in wedge))

    for name, node_numbers in node_sets.items():
        lines.append(f"*NSET, NSET={name}")
        for start in range(0, len(node_numbers), 10):
            chunk = node_numbers[start:start + 10]
            lines.append(", ".join(str(n) for n in chunk))

    inp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"Wrote solid mesh with {len(solid_mesh.points)} nodes and "
        f"{len(solid_mesh.wedges)} C3D6 elements to {inp_path}."
    )
