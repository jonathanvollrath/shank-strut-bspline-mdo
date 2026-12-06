"""Direct nodal point loads for hole-free scenarios.

The cantilever verification case (``testing/cantilever_optimization.md``
section 1) applies exactly one point load at the tip node (300, 0, 0)
with no reference-node couplings ("no spiders").  A load of this type is
selected in the scenario config with ``type: node_point_load`` and is
resolved against the mesh by coordinate matching.

Because the pipeline uses explicit C3D6 wedges, the surface node found
at the load position maps to a bottom/top wedge node pair at
z = +/-(thickness/2).  The load is split equally over the pair: -2.5 N
each for the 5 N tip load.  This keeps the resultant at the exact load
position and avoids a spurious twisting moment about the global x axis
that a single-sided application would introduce on a thin solid.

The compliance objective is computed from the same load records:
``C = sum f . u`` over the loaded nodes, evaluated from the ``.dat``
``*NODE PRINT`` displacement output (the standardized results path for
the optimization loop and the analytical sensitivity work).
"""
import re
from dataclasses import dataclass
from pathlib import Path

import gmsh
import numpy as np

from src.fea.loads import normalize_vector
from src.mesh.solid_mesh import SolidWedgeMesh
from src.settings import ANALYSIS_DEF_INP_FILE, load_config

POINT_LOAD_TYPE = "node_point_load"


@dataclass(frozen=True)
class PointLoadSpec:
    """A point load definition read from the scenario config."""

    load_name: str
    magnitude: float
    direction: np.ndarray  # unit vector
    position: np.ndarray
    nset_name: str


@dataclass(frozen=True)
class PointLoad:
    """A point load resolved against the extruded solid mesh."""

    spec: PointLoadSpec
    surface_node: int
    nodes: tuple[int, ...]  # wedge node numbers carrying the load
    node_forces: tuple[tuple[float, float, float], ...]


def make_point_load_nset_name(load_name: str) -> str:
    sanitized = re.sub(
        r"[^A-Za-z0-9_]+", "_", load_name.strip()
    ).strip("_").upper()
    return f"{sanitized}_NODES"


def configure_point_loads(config=load_config()) -> list[PointLoadSpec]:
    """Build the point load specs defined in the config file.

    Only entries with ``type: node_point_load`` are returned; the shank
    strut coupling loads use a different type and are handled by
    ``src.fea.loads``.
    """

    loads_config = (config.get("analysis", {}) or {}).get("loads", {}) or {}

    specs: list[PointLoadSpec] = []

    for load_id, load_data in loads_config.items():
        load_type = str(load_data.get("type", "")).strip().lower()
        if load_type != POINT_LOAD_TYPE:
            continue

        position = np.asarray(load_data["position"], dtype=float)
        if position.shape != (3,):
            raise ValueError(
                f"Point load '{load_id}' position must have three "
                f"components, got {load_data['position']}."
            )

        specs.append(
            PointLoadSpec(
                load_name=load_id,
                magnitude=float(load_data["magnitude"]),
                direction=normalize_vector(load_data["direction"]),
                position=position,
                nset_name=str(
                    load_data.get("nset", make_point_load_nset_name(load_id))
                ),
            )
        )

    return specs


def find_surface_node_near(
        position: np.ndarray,
        tolerance: float = 1e-6) -> int:
    """Find the unique mesh node within ``tolerance`` of ``position``."""

    position = np.asarray(position, dtype=float).reshape(3)

    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    coords = np.asarray(node_coords, dtype=float).reshape(-1, 3)

    distances = np.linalg.norm(coords - position, axis=1)
    within = np.flatnonzero(distances <= tolerance)

    if within.size == 0:
        nearest = int(np.argmin(distances))
        raise ValueError(
            f"No mesh node within {tolerance:g} of {tuple(position)}; "
            f"nearest node {int(node_tags[nearest])} is "
            f"{distances[nearest]:.6g} away."
        )
    if within.size > 1:
        raise ValueError(
            f"Mesh node selection at {tuple(position)} is ambiguous: "
            f"{within.size} nodes within {tolerance:g}."
        )

    return int(node_tags[within[0]])


def resolve_point_load(
        spec: PointLoadSpec,
        solid_mesh: SolidWedgeMesh,
        tolerance: float = 1e-6) -> PointLoad:
    """Resolve a point load spec to the wedge nodes at the load position."""

    surface_node = find_surface_node_near(spec.position, tolerance)

    if surface_node not in solid_mesh.node_map:
        raise ValueError(
            f"Node {surface_node} at the load position of "
            f"'{spec.load_name}' is not used by the surface mesh and has "
            "no wedge counterpart."
        )

    wedge_nodes = solid_mesh.node_map[surface_node]

    total_force = spec.magnitude * spec.direction
    per_node_force = total_force / len(wedge_nodes)

    return PointLoad(
        spec=spec,
        surface_node=surface_node,
        nodes=tuple(int(node) for node in wedge_nodes),
        node_forces=tuple(
            tuple(float(component) for component in per_node_force)
            for _ in wedge_nodes
        ),
    )


def point_load_node_sets(
        point_loads: list[PointLoad]) -> dict[str, list[int]]:
    """Node sets (NSET names -> wedge node numbers) for the point loads."""

    node_sets: dict[str, list[int]] = {}

    for load in point_loads:
        nodes = node_sets.setdefault(load.spec.nset_name, [])
        nodes.extend(load.nodes)

    return {
        name: sorted(set(nodes)) for name, nodes in node_sets.items()
    }


def point_load_displacements(
        point_loads: list[PointLoad],
        dat_results) -> dict[int, np.ndarray]:
    """Displacements of every loaded node from the .dat results."""

    displacements: dict[int, np.ndarray] = {}

    for load in point_loads:
        block = dat_results.get("U", load.spec.nset_name)
        for node in load.nodes:
            if node not in block:
                raise ValueError(
                    f"Node {node} of load '{load.load_name}' is missing "
                    f"from the *NODE PRINT set '{load.spec.nset_name}'."
                )
            displacements[node] = block[node]

    return displacements


def point_load_compliance(
        point_loads: list[PointLoad],
        displacements: dict[int, np.ndarray]) -> float:
    """Compliance ``C = sum f . u`` over all loaded nodes."""

    total = 0.0
    for load in point_loads:
        for node, force in zip(load.nodes, load.node_forces, strict=True):
            displacement = displacements[node]
            total += float(np.dot(force, displacement))
    return total


def write_point_loads(
    point_loads: list[PointLoad],
    inp_path: str | Path = ANALYSIS_DEF_INP_FILE,
) -> None:
    """Write the point loads block into the analysis deck.

    Uses the same generated-block format as ``write_loads`` so the step
    writer's block migration keeps working.  ``*CLOAD`` entries address
    the individual wedge nodes; only non-zero force components are
    written.
    """

    inp_path = Path(inp_path)
    text = inp_path.read_text()

    cload_cards = ""
    for load in point_loads:
        cload_cards += (
            f"** {load.spec.load_name} at node(s) "
            f"{', '.join(map(str, load.nodes))}\n"
        )
        for node, force in zip(load.nodes, load.node_forces, strict=True):
            for dof, component in enumerate(force, start=1):
                if component != 0.0:
                    cload_cards += f"{node}, {dof}, {component:.12g}\n"
        cload_cards += "\n"

    generated_block = f"""\
** --------------------------------------------------
** BEGIN GENERATED LOADS
** --------------------------------------------------
** POINT LOADS
*CLOAD
{cload_cards.rstrip()}

** --------------------------------------------------
** END GENERATED LOADS
** --------------------------------------------------
    """

    block_pattern = re.compile(
        r"\*\* --------------------------------------------------\s*"
        r"\*\* BEGIN GENERATED LOADS.*?"
        r"\*\* END GENERATED LOADS\s*"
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
        # CalculiX treats *CLOAD as history data: it must appear inside
        # the *STEP ... *END STEP block. Insert directly after *STATIC
        # when a step exists (the step writer normally leaves a loads
        # placeholder inside the step for this block to replace).
        static_match = re.search(
            r"(?im)^\s*\*STATIC\b[^\n]*\n",
            text,
        )

        if static_match:
            insert_index = static_match.end()

            text = (
                text[:insert_index]
                + generated_block.rstrip()
                + "\n"
                + text[insert_index:].lstrip()
            )
        else:
            text = (
                text.rstrip()
                + "\n\n"
                + generated_block.rstrip()
            )

    inp_path.write_text(text.rstrip() + "\n", encoding="utf-8")
