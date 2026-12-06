"""Scenario-driven end-to-end evaluation of one design.

``evaluate_design(p)`` runs the full chain for a scenario configuration
without holes, visualization or the gmsh GUI:

    control net (p) -> B-spline surface -> gmsh OCC surface
    -> transfinite mesh -> C3D6 wedge extrusion -> mesh .inp
    -> analysis deck (material, step, constraints, point loads,
    *NODE PRINT requests) -> CalculiX solve -> .dat parsing.

It is the evaluation kernel of the cantilever verification case
(``testing/cantilever_optimization.md`` section 7) and reuses the exact
stage functions of the shank strut pipeline, so the behavior verified
here transfers to the strut scenario.

The mesh data required by the analytical stiffness sensitivity work
(``docs/analytical_stiffness_sensitivity_C3D6.md`` section 3) - node
tags/XYZ/UV, triangle connectivity and boundary edges - is extracted,
verified against the Python B-spline and persisted into each run
directory as ``surface_mesh.npz`` / ``surface_mesh.json``.
"""
import contextlib
from dataclasses import dataclass
from pathlib import Path

import gmsh
import numpy as np

from src.fea.analysis_setup import assign_material, create_analysis_deck, write_step
from src.fea.constraints import BoundaryConstraint, configure_constraints, write_constraints
from src.fea.dat_results import DatResults, read_dat_results, reaction_sum
from src.fea.nodal_loads import (
    PointLoad,
    configure_point_loads,
    point_load_displacements,
    point_load_compliance,
    point_load_node_sets,
    resolve_point_load,
    write_point_loads,
)
from src.fea.physical_grouping import GmshPhysicalGroups, add_fea_physical_groups
from src.fea.solver import SolverRun, run_analysis
from src.geometry.bspline_surface import (
    BSplineSurface,
    import_degrees_from_config,
    import_knot_vectors_from_config,
)
from src.geometry.parametrization import (
    TiedParameterization,
    export_control_net_csv,
)
from src.mesh.mesh_config import configure_gmsh_mesh, load_mesh_config
from src.mesh.mesh_export import (
    SurfaceMeshData,
    extract_surface_mesh,
    save_solid_mesh,
    save_surface_mesh,
    verify_uv_against_surface,
)
from src.mesh.solid_mesh import SolidWedgeMesh, build_solid_wedge_mesh, write_solid_mesh_inp
from src.mesh.surface_mesh import add_bspline_surface_to_gmsh
from src.mesh.transfinite import apply_transfinite_meshing
from src.settings import RunPaths, load_config

# Name of the exported NSET containing every solid node; the *NODE
# PRINT target used by the analytical sensitivity work.
STRUCTURE_NODE_SET = "structure_nodes"


@dataclass(frozen=True)
class MeshStats:
    """Mesh size bookkeeping of one design evaluation."""

    surface_nodes: int
    triangles: int
    wedge_nodes: int
    wedges: int
    expected_nodes: int | None
    expected_triangles: int | None
    volume: float


@dataclass(frozen=True)
class DesignResult:
    """Results of one end-to-end design evaluation.

    ``surface``, ``surface_mesh``, ``solid_mesh`` and ``node_sets``
    carry the exact geometry/mesh/loads data consumed by the
    analytical stiffness sensitivity work
    (docs/analytical_stiffness_sensitivity_C3D6.md sections 3-5): the
    B-spline at the evaluated design, the reference midsurface mesh
    (tags/XYZ/UV/connectivity/boundary edges), the extruded C3D6 mesh
    (points/wedges/parent map) and the exported node set membership.
    """

    p: float
    paths: RunPaths
    mesh_stats: MeshStats
    point_loads: tuple[PointLoad, ...]
    constraints: tuple[BoundaryConstraint, ...]
    solver_run: SolverRun
    dat_results: DatResults
    compliance: float
    loaded_displacements: dict[int, np.ndarray]
    reaction_sums: dict[str, tuple[float, float, float]]
    uv_max_mismatch: float
    surface: BSplineSurface
    surface_mesh: SurfaceMeshData
    solid_mesh: SolidWedgeMesh
    node_sets: dict[str, list[int]]


@contextlib.contextmanager
def gmsh_session(verbose: bool = False):
    """Initialize gmsh for a batch of design evaluations."""

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", int(bool(verbose)))
        yield
    finally:
        gmsh.finalize()


def _wedge_volume(
        points: dict[int, tuple[float, float, float]],
        wedge: tuple[int, ...]) -> float:
    """Volume of one linear wedge via its three-tetrahedra split.

    ``wedge`` is the stored connectivity record
    ``(element_tag, b1, b2, b3, t1, t2, t3)``.
    """

    _, b1, b2, b3, t1, t2, t3 = wedge

    tets = (
        (b1, b2, b3, t1),
        (b2, b3, t1, t2),
        (b3, t1, t2, t3),
    )

    volume = 0.0
    for p1, p2, p3, p4 in tets:
        v1 = np.asarray(points[p1], dtype=float)
        v2 = np.asarray(points[p2], dtype=float)
        v3 = np.asarray(points[p3], dtype=float)
        v4 = np.asarray(points[p4], dtype=float)
        volume += abs(
            float(np.linalg.det(np.column_stack((v2 - v1, v3 - v1, v4 - v1))))
        ) / 6.0

    return volume


def _boundary_group_settings(config: dict) -> tuple[str, float]:
    geometry = config.get("geometry", {}) or {}
    name = str(geometry.get("boundary_group_name", "symmetry_curve"))
    x_value = float(geometry.get("boundary_x_value", 0.0))
    return name, x_value


def evaluate_design(
        p: float,
        parameterization: TiedParameterization,
        config: dict,
        paths: RunPaths) -> DesignResult:
    """Evaluate one design end-to-end; requires an active gmsh session.

    Call this inside ``with gmsh_session():``; each call clears the
    gmsh model and rebuilds it deterministically from ``p``.
    """

    if not gmsh.isInitialized():
        raise RuntimeError(
            "evaluate_design requires an initialized gmsh session; use "
            "the gmsh_session context manager."
        )

    p = float(p)
    lower, upper = parameterization.bounds
    if not lower <= p <= upper:
        raise ValueError(
            f"Design variable p={p:g} outside bounds [{lower:g}, {upper:g}]."
        )

    gmsh.clear()
    model_name = str((config.get("project", {}) or {}).get("name", "design"))
    gmsh.model.add(model_name)

    paths.output_dir.mkdir(parents=True, exist_ok=True)

    # --- Geometry ---------------------------------------------------
    ctrl_net = parameterization.evaluate(p)
    export_control_net_csv(
        parameterization, ctrl_net, paths.output_dir / "control_net.csv"
    )

    knot_u, knot_v = import_knot_vectors_from_config(config)
    deg_u, deg_v = import_degrees_from_config(config)
    surface = BSplineSurface(
        ctrl_net=ctrl_net,
        knot_u=knot_u,
        knot_v=knot_v,
        deg_u=deg_u,
        deg_v=deg_v,
    )

    # --- Gmsh model and mesh ----------------------------------------
    mesh_config = load_mesh_config(config)
    configure_gmsh_mesh(mesh_config)

    surface_tag = add_bspline_surface_to_gmsh(surface)
    if mesh_config.transfinite is not None:
        apply_transfinite_meshing(surface_tag, mesh_config.transfinite)

    boundary_name, boundary_x = _boundary_group_settings(config)
    physical_groups: GmshPhysicalGroups = add_fea_physical_groups(
        surface_tag=surface_tag,
        hole_regions=None,
        x_value=boundary_x,
        tolerance=1e-5,
        boundary_group_name=boundary_name,
    )

    gmsh.model.mesh.generate(2)

    # Reference midsurface mesh for the analytical sensitivity work.
    surface_mesh: SurfaceMeshData = extract_surface_mesh(
        surface_tag,
        boundary_groups={
            physical_groups.symmetry.name: physical_groups.symmetry.entity_tags,
        },
    )
    uv_max_mismatch = verify_uv_against_surface(surface_mesh, surface)
    if uv_max_mismatch > 1e-6:
        raise RuntimeError(
            "Gmsh node coordinates disagree with the Python B-spline "
            f"evaluation at the recovered UV (max mismatch "
            f"{uv_max_mismatch:.3e} mm). The parameter conventions are "
            "incompatible; see docs/analytical_stiffness_sensitivity_"
            "C3D6.md section 3.1."
        )
    save_surface_mesh(surface_mesh, paths.output_dir)

    # --- Solid wedge mesh -------------------------------------------
    thickness = float(config["geometry"]["thickness"])
    solid_mesh: SolidWedgeMesh = build_solid_wedge_mesh(
        surface_tag=physical_groups.structure.entity_tags[0],
        thickness=thickness,
    )

    node_sets = {
        physical_groups.symmetry.name: solid_mesh.map_group_nodes(
            physical_groups.symmetry.entity_tags
        ),
    }

    point_load_specs = configure_point_loads(config)
    point_loads = [
        resolve_point_load(spec, solid_mesh) for spec in point_load_specs
    ]
    node_sets.update(point_load_node_sets(point_loads))

    # All solid nodes: the *NODE PRINT target of the analytical
    # sensitivity work (U at every structural node, keyed by number).
    node_sets[STRUCTURE_NODE_SET] = sorted(solid_mesh.points)

    write_solid_mesh_inp(
        paths.mesh_inp_file,
        solid_mesh,
        node_sets=node_sets,
        elset_name=physical_groups.structure.name,
    )
    save_solid_mesh(solid_mesh, node_sets, paths.output_dir)

    # --- Analysis deck ----------------------------------------------
    create_analysis_deck(
        paths.analysis_inp_file, paths.mesh_inp_file, config
    )
    assign_material(
        elset_name=physical_groups.structure.name,
        inp_path=paths.analysis_inp_file,
        config=config,
    )
    write_step(paths.analysis_inp_file, config=config)

    constraints = tuple(
        configure_constraints(physical_groups=physical_groups, config=config)
    )
    write_constraints(list(constraints), paths.analysis_inp_file)

    write_point_loads(point_loads, paths.analysis_inp_file)

    # --- Solve and extract results ----------------------------------
    solver_run: SolverRun = run_analysis(
        paths.analysis_inp_file, config=config
    )
    dat_results = read_dat_results(solver_run.dat_file)

    displacements = point_load_displacements(point_loads, dat_results)
    compliance = point_load_compliance(point_loads, displacements)

    reaction_sums = {}
    for constraint in constraints:
        values = dat_results.get("RF", constraint.node_group)
        sums = np.sum(
            np.stack([v for v in values.values()]), axis=0
        ) if values else np.zeros(3)
        reaction_sums[constraint.node_group] = (
            float(sums[0]), float(sums[1]), float(sums[2]),
        )

    volume = sum(
        _wedge_volume(solid_mesh.points, wedge)
        for wedge in solid_mesh.wedges
    )

    expected_nodes = (
        mesh_config.transfinite.expected_nodes
        if mesh_config.transfinite else None
    )
    expected_triangles = (
        mesh_config.transfinite.expected_triangles
        if mesh_config.transfinite else None
    )

    mesh_stats = MeshStats(
        surface_nodes=len(surface_mesh.node_tags),
        triangles=len(surface_mesh.triangle_tags),
        wedge_nodes=len(solid_mesh.points),
        wedges=len(solid_mesh.wedges),
        expected_nodes=expected_nodes,
        expected_triangles=expected_triangles,
        volume=volume,
    )

    if expected_nodes is not None and mesh_stats.surface_nodes != expected_nodes:
        print(
            f"WARNING: transfinite mesh has {mesh_stats.surface_nodes} "
            f"nodes, expected {expected_nodes}."
        )
    if (
        expected_triangles is not None
        and mesh_stats.triangles != expected_triangles
    ):
        print(
            f"WARNING: transfinite mesh has {mesh_stats.triangles} "
            f"triangles, expected {expected_triangles}."
        )

    return DesignResult(
        p=p,
        paths=paths,
        mesh_stats=mesh_stats,
        point_loads=tuple(point_loads),
        constraints=constraints,
        solver_run=solver_run,
        dat_results=dat_results,
        compliance=compliance,
        loaded_displacements=displacements,
        reaction_sums=reaction_sums,
        uv_max_mismatch=uv_max_mismatch,
        surface=surface,
        surface_mesh=surface_mesh,
        solid_mesh=solid_mesh,
        node_sets=node_sets,
    )
