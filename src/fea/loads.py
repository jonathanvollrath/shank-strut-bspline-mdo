import re
from pathlib import Path
from dataclasses import dataclass
import gmsh
import numpy as np

from src.fea.physical_grouping import HolePhysicalGroup, PhysicalGroup
from src.mesh.hole_mesh import DrilledHoleLoop
from src.settings import ANALYSIS_DEF_INP_FILE, MESH_INP_FILE, load_config

@dataclass(frozen=True)
class HoleLoad:
    load_name: str
    magnitude: float
    direction: np.ndarray
    position: np.ndarray
    node_groups: list[str]
    ref_node: int | None = None
    hole_groups: tuple[HolePhysicalGroup, ...] = ()
    surface_name: str = ""

def normalize_vector(vector: tuple[float, float, float]) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)

    magnitude = np.linalg.norm(vector)

    if magnitude == 0:
        raise ValueError("Direction vector cannot be zero.")

    return vector / magnitude

def resolve_hole_group(
    holes: dict[str, HolePhysicalGroup],
    group_ref: str,
) -> HolePhysicalGroup:
    """Resolve a load node group reference to a hole physical group.

    Accepts either the hole id (e.g. 'bowden_1') or the physical group
    name that gmsh exports as an NSET (e.g. 'hole_bowden_1').
    """

    if group_ref in holes:
        return holes[group_ref]

    holes_by_name = {
        group.name: group
        for group in holes.values()
    }

    if group_ref in holes_by_name:
        return holes_by_name[group_ref]

    raise ValueError(
        f"Node group '{group_ref}' does not match any hole id or hole "
        f"physical group name. Available hole ids: {sorted(holes.keys())}."
    )

def make_loading_surface_name(load_name: str) -> str:
    """Build the CalculiX element surface name for a load's coupling surface."""

    sanitized = re.sub(r"[^A-Za-z0-9_]+", "_", load_name.strip()).strip("_").upper()
    return f"{sanitized}_LOADING_SURFACE"

def make_coupling_constraint_name(load_name: str) -> str:
    """Build the CalculiX constraint name for a load's coupling."""

    sanitized = re.sub(r"[^A-Za-z0-9_]+", "_", load_name.strip()).strip("_").upper()
    return f"{sanitized}_COUPLING"

def configure_hole_loads(holes: dict[str, HolePhysicalGroup], config=load_config()) -> list[HoleLoad]:

    hole_loads: list[HoleLoad] = []
    loads_config = config["analysis"]["loads"]
    node_tags, _, _ = gmsh.model.mesh.getNodes()
    max_node_tag = int(np.max(node_tags))
    ref_node = max_node_tag + 1

    for load_id, load_data in loads_config.items():

        node_groups = load_data["node_groups"]
        hole_groups = tuple(
            resolve_hole_group(holes, group)
            for group in node_groups
        )
        surface_name = make_loading_surface_name(load_id)

        magnitude = load_data["magnitude"]
        direction = normalize_vector(load_data["direction"])
        position = load_data["position"]

        hole_load = HoleLoad(
            load_name=load_id,
            magnitude=magnitude,
            direction=direction,
            position=position,
            node_groups=node_groups,
            ref_node=ref_node,
            hole_groups=hole_groups,
            surface_name=surface_name,
        )
        hole_loads.append(hole_load)
        ref_node += 1

    return hole_loads

def get_physical_group_edges(physical_group: PhysicalGroup) -> set[frozenset[int]]:

    edges: set[frozenset[int]] = set()

    for curve_tag in physical_group.entity_tags:

        element_types, _, node_tags_by_type = (
            gmsh.model.mesh.getElements(dim=1, tag=curve_tag)
        )

        for element_type, node_tags in zip(element_types, node_tags_by_type):

            properties = gmsh.model.mesh.getElementProperties(element_type)

            num_nodes = properties[3]

            if num_nodes != 2:
                raise ValueError(
                    f"Unexpected number of nodes for element type {element_type} "
                    f"on curve {curve_tag}. Expected 2, got {num_nodes}."
                )

            connectivity = np.asarray(
                node_tags, dtype=int
            ).reshape(-1, 2)

            for n1, n2 in connectivity:
                edges.add(
                    frozenset((int(n1), int(n2))
                    )
                )
    return edges

def get_calculix_surface_faces(
    boundary_edges: set[frozenset[int]],
    surface_tag: int,
) -> list[tuple[int, str]]:

    faces: list[tuple[int, str]] = []

    element_types, element_tags_by_type, node_tags_by_type = (
        gmsh.model.mesh.getElements(
            dim=2,
            tag=surface_tag,
        )
    )

    for element_type, element_tags, node_tags in zip(
        element_types,
        element_tags_by_type,
        node_tags_by_type,
    ):
        properties = gmsh.model.mesh.getElementProperties(
            element_type
        )

        num_nodes = properties[3]

        if num_nodes != 3:
            continue

        connectivity = np.asarray(
            node_tags,
            dtype=int,
        ).reshape(-1, 3)

        for element_tag, nodes in zip(element_tags, connectivity):

            n1, n2, n3 = map(int, nodes)
            # Wedge side faces of the extruded C3D6 elements (each wedge
            # keeps its triangle's element number): S3 = face 1-2-5-4 over
            # triangle edge (n1, n2), S4 = 2-3-6-5 over (n2, n3),
            # S5 = 3-1-4-6 over (n3, n1).
            element_edges = (
                ("S3", frozenset((n1, n2))),
                ("S4", frozenset((n2, n3))),
                ("S5", frozenset((n3, n1))),
            )

            for face_name, edge in element_edges:
                if edge in boundary_edges:
                    faces.append(
                        (int(element_tag), face_name)
                    )

    if len(faces) != len(boundary_edges):
        raise ValueError(
            f"Mismatch between number of boundary edges ({len(boundary_edges)}) "
            f"and number of faces found ({len(faces)})."
        )

    return faces

def write_load_group(
        faces: list[tuple[int, str]],
        surface_name: str, # NOTE: This isn't the surface name of the shank strut, for some reason, Calculix just uses the term surface to refer to the grouping
        mesh_inp_path: str | Path = MESH_INP_FILE,
) -> None:

    mesh_text = Path(mesh_inp_path).read_text()
    mesh_text = (
        mesh_text.rstrip() + "\n" +
        f"*SURFACE, NAME={surface_name}, TYPE=ELEMENT\n"
    )

    face_lines:str = ""
    for element_tag, edge_type in faces:
        face_lines += f"{element_tag}, {edge_type}\n"

    mesh_text += face_lines.rstrip() + "\n"
    mesh_inp_path.write_text(mesh_text.rstrip() + "\n", encoding="utf-8")

def write_couplings(
    hole_loads: list[HoleLoad],
    inp_path: str | Path = ANALYSIS_DEF_INP_FILE,
) -> None:
    """Write distributing couplings into the analysis deck.

    Each load's ref node is tied to its coupling surface with a
    *DISTRIBUTING coupling so the point load is carried into the
    structure. Couplings are model data and must be defined before
    the first *STEP.
    """

    inp_path = Path(inp_path)
    text = inp_path.read_text()

    coupling_cards = ""
    for load in hole_loads:
        constraint_name = make_coupling_constraint_name(load.load_name)
        coupling_cards += (
            f"** {load.load_name}\n"
            f"*COUPLING, CONSTRAINT NAME={constraint_name}, "
            f"REF NODE={load.ref_node}, SURFACE={load.surface_name}\n"
            "*DISTRIBUTING\n"
            "1, 3\n"
            "\n"
        )

    generated_block = f"""\
** --------------------------------------------------
** BEGIN GENERATED COUPLINGS
** --------------------------------------------------
** DISTRIBUTING COUPLINGS (ref node -> loading surface)
{coupling_cards.rstrip()}

** --------------------------------------------------
** END GENERATED COUPLINGS
** --------------------------------------------------
    """

    block_pattern = re.compile(
        r"\*\* --------------------------------------------------\s*"
        r"\*\* BEGIN GENERATED COUPLINGS.*?"
        r"\*\* END GENERATED COUPLINGS\s*"
        r"\*\* --------------------------------------------------\s*",
        flags=re.DOTALL,
    )

    if block_pattern.search(text):
        text = block_pattern.sub(
            generated_block.rstrip() + "\n\n",
            text,
            count=1
        )
    else:
        # Couplings are model data: insert before the first *STEP when
        # a step already exists, otherwise append for the step writer
        # to follow.
        step_match = re.search(
            r"(?im)^\s*\*STEP\b",
            text,
        )

        if step_match:
            insert_index = step_match.start()

            text = (
                text[:insert_index].rstrip()
                + "\n\n"
                + generated_block.rstrip()
                + "\n\n"
                + text[insert_index:].lstrip()
            )
        else:
            text = (
                text.rstrip()
                + "\n\n"
                + generated_block.rstrip()
            )

    inp_path.write_text(text.rstrip() + "\n", encoding="utf-8")

def write_loads(
    hole_loads: list[HoleLoad],
    analysis_def_inp_path: str | Path = ANALYSIS_DEF_INP_FILE,
    mesh_inp_path: str | Path = MESH_INP_FILE,
) -> None:

    analysis_def_inp_path = Path(analysis_def_inp_path)
    mesh_inp_path = Path(mesh_inp_path)
    analysis_text = analysis_def_inp_path.read_text()
    mesh_text = mesh_inp_path.read_text()

    mesh_text = (
        mesh_text.rstrip() + "\n"
        "*NODE" + "\n"
    )

    analysis_block_l = f"""\
** --------------------------------------------------
** BEGIN GENERATED LOADS
** --------------------------------------------------
** HOLE LOADS
*CLOAD
"""

    for load in hole_loads:
        mesh_text += f"{load.ref_node}, {load.position[0]}, {load.position[1]}, {load.position[2]}\n"
        analysis_block_l += f"""\
{load.ref_node}, 1, {load.magnitude * load.direction[0]}
{load.ref_node}, 2, {load.magnitude * load.direction[1]}
{load.ref_node}, 3, {load.magnitude * load.direction[2]}
""" + "\n"

    mesh_inp_path.write_text(mesh_text.rstrip() + "\n", encoding="utf-8")


    analysis_block_r = f"""\
** --------------------------------------------------
** END GENERATED LOADS
** --------------------------------------------------
"""

    analysis_block = analysis_block_l.rstrip() + "\n" + analysis_block_r.lstrip()

    block_pattern = re.compile(
        r"\*\* --------------------------------------------------\s*"
        r"\*\* BEGIN GENERATED LOADS.*?"
        r"\*\* END GENERATED LOADS\s*"
        r"\*\* --------------------------------------------------\s*",
        flags=re.DOTALL,
    )

    if block_pattern.search(analysis_text):
        analysis_text = block_pattern.sub(
            analysis_block + "\n",
            analysis_text,
            count=1
        )
    else:
        # CalculiX treats *CLOAD as history data: it must appear inside
        # the *STEP ... *END STEP block. Insert directly after *STATIC
        # when a step exists (the step writer normally leaves a loads
        # placeholder inside the step for this block to replace).
        static_match = re.search(
            r"(?im)^\s*\*STATIC\b[^\n]*\n",
            analysis_text,
        )

        if static_match:
            insert_index = static_match.end()

            analysis_text = (
                analysis_text[:insert_index]
                + analysis_block
                + "\n"
                + analysis_text[insert_index:].lstrip()
            )
        else:
            analysis_text = (
                analysis_text.rstrip()
                + "\n\n"
                + analysis_block
            )
    analysis_def_inp_path.write_text(analysis_text.rstrip() + "\n", encoding="utf-8")