"""Independent CalculiX verification of the experiment 03 model.

Writes one CalculiX deck per load case (doc section 3:
``*NODE``/``*ELEMENT,TYPE=C3D6,ELSET=SOLID`` via the
``src.mesh.solid_mesh`` export, ``*MATERIAL``/``*ELASTIC``/
``*SOLID SECTION`` via ``src.fea.analysis_setup``, ``*BOUNDARY`` via
``src.fea.constraints``, ``*CLOAD`` nodal patch loads via
``src.fea.nodal_loads``, one static step per case), runs ``ccx`` via
``src.fea.solver.run_analysis`` and compares

- displacements (all nodes, from the ``*NODE PRINT`` output),
- per-case compliance ``J_c = sum f.u`` over the patch-loaded nodes,
- reaction resultants and clamp moments computed from the nodal
  reaction forces and the current clamped geometry (doc section 3:
  case 1 (+20 N, +700 N.mm, -5300 N.mm), case 2 (+20 N, +2900,
  -5300), case 3 (+20 N, +2400, -3200)).

The deck builders of ``src/fea`` are reused unchanged; only the mesh
(the experiment's deterministic reference mesh, morphed to the design)
and the load records (top-surface patch loads) are
experiment-specific.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.fea.analysis_setup import (
    assign_material,
    create_analysis_deck,
    write_step,
)
from src.fea.constraints import BoundaryConstraint, write_constraints
from src.fea.dat_results import read_dat_results
from src.fea.nodal_loads import (
    PointLoad,
    PointLoadSpec,
    point_load_compliance,
    point_load_displacements,
    write_point_loads,
)
from src.fea.solver import run_analysis
from src.fea.loads import normalize_vector
from src.mesh.solid_mesh import SolidWedgeMesh, write_solid_mesh_inp

from model import FixedMeshPlate


def solid_wedge_mesh(model: FixedMeshPlate, X: np.ndarray
                     ) -> SolidWedgeMesh:
    """Wrap the experiment mesh + coordinates as a ``SolidWedgeMesh``."""

    mesh = model.mesh
    points = {
        int(node): (
            float(X[index, 0]), float(X[index, 1]), float(X[index, 2])
        )
        for index, node in enumerate(mesh.node_ids)
    }
    wedges = [
        (int(tag), *(int(mesh.node_ids[row]) for row in conn))
        for tag, conn in zip(
            mesh.element_tags, mesh.conn_rows, strict=True
        )
    ]
    return SolidWedgeMesh(
        points=points,
        wedges=tuple(wedges),
        node_map={},
        thickness=mesh.width,
        node_number_offset=0,
    )


def write_mesh_inp(
        model: FixedMeshPlate,
        r: np.ndarray,
        path: Path,
        elset_name: str = "SOLID") -> Path:
    """Write the C3D6 mesh of one design as a CalculiX .inp file."""

    result = model.evaluate(r)
    solid = solid_wedge_mesh(model, result.node_coordinates)
    return write_solid_mesh_inp(
        path, solid, node_sets=model.mesh.node_sets(),
        elset_name=elset_name,
    )


def case_point_loads(model: FixedMeshPlate, case_index: int
                     ) -> list[PointLoad]:
    """The ``PointLoad`` records of one patch load case."""

    case = model.load_cases[case_index]
    index = next(
        i for i, patch in enumerate(model.mesh.patches)
        if patch.name == str(case["name"])
    )
    patch = model.mesh.patches[index]
    rows = model.mesh.patch_rows[index][0]
    weights = model.mesh.patch_weights[index][0]
    direction = np.asarray([0.0, np.sign(patch.force_z), 0.0])
    if direction[1] == 0.0:
        direction = np.asarray([0.0, 1.0, 0.0])
    spec = PointLoadSpec(
        load_name=f"{case['name']}_patch",
        magnitude=abs(patch.force_z),
        direction=normalize_vector(direction),
        position=np.asarray([
            0.5 * (patch.x_interval[0] + patch.x_interval[1]),
            0.5 * (patch.y_interval[0] + patch.y_interval[1]),
            0.5 * model.param.h0,
        ]),
        nset_name=patch.node_set,
    )
    nodes = tuple(int(model.mesh.node_ids[row]) for row in rows)
    forces = tuple(
        (0.0, 0.0, float(weight)) for weight in weights
    )
    return [PointLoad(
        spec=spec,
        surface_node=nodes[0],
        nodes=nodes,
        node_forces=forces,
    )]


@dataclass
class CaseCheck:
    """Comparison of the model against one CalculiX run."""

    case_index: int
    case_name: str
    job_dir: str
    J_model: float
    J_calculix: float
    J_relative_difference: float
    displacement_rms_relative: float
    displacement_max_relative: float
    reaction_sum: tuple
    reaction_moment: tuple
    expected_reaction_sum_z: float
    expected_reaction_moment: tuple


def verify_design_with_calculix(
        model: FixedMeshPlate,
        r: np.ndarray,
        label: str,
        out_dir: Path,
        scenario: dict,
        mesh_file_name: str | None = None) -> list[CaseCheck]:
    """Run all load cases in CalculiX at one design and compare."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result = model.evaluate(r)
    mesh_name = mesh_file_name or f"{label}_mesh.inp"
    write_mesh_inp(model, r, out_dir / mesh_name, elset_name="SOLID")

    constraint = BoundaryConstraint(
        name="clamp", node_group="root", dofs=(1, 2, 3)
    )

    checks = []
    for c, case in enumerate(model.load_cases):
        analysis_inp = out_dir / f"{label}_{case['name']}.inp"
        create_analysis_deck(analysis_inp, out_dir / mesh_name, scenario)
        assign_material(
            elset_name="SOLID", inp_path=analysis_inp, config=scenario
        )
        write_step(analysis_inp, config=scenario)
        write_constraints([constraint], analysis_inp)
        loads = case_point_loads(model, c)
        write_point_loads(loads, analysis_inp)

        run = run_analysis(analysis_inp, config=scenario)
        dat = read_dat_results(run.dat_file)

        displacements = point_load_displacements(loads, dat)
        J_ccx = point_load_compliance(loads, displacements)

        # Full-field displacement comparison (this deck = load case c).
        u_ccx = dat.get("U", "structure_nodes")
        node_rows = {
            int(node): index
            for index, node in enumerate(model.mesh.node_ids)
        }
        U_model = result.displacements_full.reshape(
            model.n_nodes, 3, model.n_cases
        )[:, :, c]
        difference = np.zeros_like(U_model)
        for node, values in u_ccx.items():
            difference[node_rows[node]] = (
                U_model[node_rows[node]] - np.asarray(values)
            )
        scale = float(np.abs(U_model).max())
        free_rows = np.ones(model.n_nodes, dtype=bool)
        free_rows[np.unique(model.fixed_dofs // 3)] = False
        valid_rows = [
            node_rows[node] for node in u_ccx
            if free_rows[node_rows[node]]
        ]
        if valid_rows:
            diff_free = difference[valid_rows]
            model_free = U_model[valid_rows]
            rms = float(np.sqrt(np.mean(np.sum(diff_free ** 2, axis=1))))
            rms_scale = float(
                np.sqrt(np.mean(np.sum(model_free ** 2, axis=1)))
            )
            displacement_rms = rms / rms_scale if rms_scale else 0.0
        else:
            displacement_rms = float("nan")
        displacement_max = (
            float(np.abs(difference[free_rows]).max() / scale)
            if scale else 0.0
        )

        # Reactions: force resultants and moments about the origin,
        # from the nodal reaction forces at the current geometry.
        reactions = dat.get("RF", "root")
        X = result.node_coordinates
        total = np.zeros(3)
        moment = np.zeros(3)
        for node, values in reactions.items():
            values = np.asarray(values, dtype=float)
            total += values
            row = node_rows[int(node)]
            moment += np.cross(X[row], values)
        expected = _expected_reactions(model, c)

        J_model = float(result.compliance_cases[c])
        checks.append(CaseCheck(
            case_index=c,
            case_name=case["name"],
            job_dir=str(run.job_dir),
            J_model=J_model,
            J_calculix=float(J_ccx),
            J_relative_difference=abs(J_ccx - J_model) / abs(J_model),
            displacement_rms_relative=displacement_rms,
            displacement_max_relative=displacement_max,
            reaction_sum=(float(total[0]), float(total[1]),
                          float(total[2])),
            reaction_moment=(float(moment[0]), float(moment[1]),
                             float(moment[2])),
            expected_reaction_sum_z=expected[0],
            expected_reaction_moment=(expected[1], expected[2]),
        ))

    return checks


def _expected_reactions(model: FixedMeshPlate, c: int) -> tuple:
    """(+Fz, +Mx, +My) expected at the clamp (doc section 3)."""

    index = next(
        i for i, patch in enumerate(model.mesh.patches)
        if patch.name == str(model.load_cases[c]["name"])
    )
    patch = model.mesh.patches[index]
    x_c = 0.5 * (patch.x_interval[0] + patch.x_interval[1])
    y_c = 0.5 * (patch.y_interval[0] + patch.y_interval[1])
    fz = patch.force_z
    # Reactions equilibrate the external force (0, 0, fz) at (x_c, y_c):
    # M_ext = (y_c*fz, -x_c*fz, 0) -> reactions (-y_c*fz, +x_c*fz, 0).
    return (-fz, -y_c * fz, x_c * fz)


def case_check_rows(checks: list[CaseCheck], label: str) -> list[dict]:
    rows = []
    for check in checks:
        rows.append({
            "checkpoint": label,
            "case": check.case_name,
            "J_model": check.J_model,
            "J_calculix": check.J_calculix,
            "J_relative_difference": check.J_relative_difference,
            "displacement_rms_relative": check.displacement_rms_relative,
            "displacement_max_relative": check.displacement_max_relative,
            "reaction_sum_z": check.reaction_sum[2],
            "reaction_moment_x": check.reaction_moment[0],
            "reaction_moment_y": check.reaction_moment[1],
            "expected_reaction_sum_z": check.expected_reaction_sum_z,
            "expected_reaction_moment_x": (
                check.expected_reaction_moment[0]
            ),
            "expected_reaction_moment_y": (
                check.expected_reaction_moment[1]
            ),
        })
    return rows
