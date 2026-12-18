"""Independent CalculiX verification of the experiment model.

Writes one CalculiX deck per load case (doc section 3:
``*NODE``/``*ELEMENT,TYPE=C3D6`` via ``src.mesh.solid_mesh`` export,
``*MATERIAL``/``*ELASTIC``/``*SOLID SECTION`` via
``src.fea.analysis_setup``, ``*BOUNDARY`` via ``src.fea.constraints``,
``*CLOAD`` via ``src.fea.nodal_loads``, one static step per case), runs
``ccx`` via ``src.fea.solver.run_analysis`` and compares

- displacements (all nodes, from the ``*NODE PRINT`` output),
- per-case compliance ``J_c = sum f.u`` over the loaded nodes,
- reaction resultants and clamp moments computed from the nodal
  reaction forces and actual coordinates (doc section 3: case 1
  ``+5 N`` in y and ``+1500 N.mm`` about z; case 2 zero resultant and
  ``+900 N.mm`` about z).

The deck builders of ``src/fea`` are reused unchanged; only the mesh
(the experiment's deterministic reference mesh, morphed to the design)
and the load records (tributary line loads) are experiment-specific.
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

from model import FixedMeshTaperedBeam


def solid_wedge_mesh(model: FixedMeshTaperedBeam, X: np.ndarray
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
        model: FixedMeshTaperedBeam,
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


def case_point_loads(model: FixedMeshTaperedBeam, case_index: int
                     ) -> list[PointLoad]:
    """The ``PointLoad`` records of one load case (tributary weights)."""

    case = model.load_cases[case_index]
    loads = []
    for load in case["loads"]:
        x, total = float(load[0]), float(load[1])
        line = model._find_load_line(x)
        direction = np.asarray([0.0, np.sign(total), 0.0])
        if direction[1] == 0.0:
            direction = np.asarray([0.0, 1.0, 0.0])
        spec = PointLoadSpec(
            load_name=f"{case['name']}_x{int(x)}",
            magnitude=abs(total),
            direction=normalize_vector(direction),
            position=np.asarray([x, 0.0, 0.0]),
            nset_name=line.node_set,
        )
        nodes = tuple(int(model.mesh.node_ids[row]) for row in line.rows)
        forces = tuple(
            (0.0, total * float(weight), 0.0)
            for weight in line.weights
        )
        loads.append(PointLoad(
            spec=spec,
            surface_node=nodes[0],
            nodes=nodes,
            node_forces=forces,
        ))
    return loads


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
    reaction_moment_z: float
    expected_reaction_sum_y: float
    expected_reaction_moment_z: float
    applied_sum_y: float
    applied_moment_z: float


def verify_design_with_calculix(
        model: FixedMeshTaperedBeam,
        r: np.ndarray,
        label: str,
        out_dir: Path,
        scenario: dict,
        mesh_file_name: str | None = None) -> list[CaseCheck]:
    """Run both load cases in CalculiX at one design and compare."""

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
        write_point_loads(
            case_point_loads(model, c), analysis_inp
        )

        run = run_analysis(analysis_inp, config=scenario)
        dat = read_dat_results(run.dat_file)

        displacements = point_load_displacements(
            case_point_loads(model, c), dat
        )
        J_ccx = point_load_compliance(
            case_point_loads(model, c), displacements
        )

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
            node_rows[node] for node in u_ccx if free_rows[node_rows[node]]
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

        # Reactions from nodal forces and actual coordinates.
        reactions = dat.get("RF", "root")
        X = result.node_coordinates
        total = np.zeros(3)
        moment_z = 0.0
        for node, values in reactions.items():
            values = np.asarray(values, dtype=float)
            total += values
            row = node_rows[int(node)]
            moment_z += (
                X[row, 0] * values[1] - X[row, 1] * values[0]
            )

        applied_y = float(np.sum(model.f_full[:, c].reshape(-1, 3)[:, 1]))
        applied_moment = 0.0
        f_case = model.f_full[:, c].reshape(-1, 3)
        for index in range(model.n_nodes):
            applied_moment += X[index, 0] * f_case[index, 1] - (
                X[index, 1] * f_case[index, 0]
            )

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
            reaction_moment_z=float(moment_z),
            expected_reaction_sum_y=-applied_y,
            expected_reaction_moment_z=-applied_moment,
            applied_sum_y=applied_y,
            applied_moment_z=applied_moment,
        ))

    return checks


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
            "reaction_sum_y": check.reaction_sum[1],
            "reaction_moment_z": check.reaction_moment_z,
            "expected_reaction_sum_y": check.expected_reaction_sum_y,
            "expected_reaction_moment_z": check.expected_reaction_moment_z,
        })
    return rows
