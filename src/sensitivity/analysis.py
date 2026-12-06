"""Analytical stiffness-sensitivity analysis of one design evaluation.

Façade connecting the pipeline to the sensitivity kernel of
``docs/analytical_stiffness_sensitivity_C3D6.md``: from one
``DesignResult`` (mesh, node sets, ``.dat`` displacements) plus the
tied parameterization and scenario config it assembles

- the solid node coordinate/displacement arrays in a canonical
  (sorted node number) order,
- the wedge connectivity as row indices,
- the fixed DOF set from the applied constraints,
- the external force field from the point loads,
- the design velocity of every solid node,

and computes the analytical compliance gradient, the strain-energy
identity check, and (optionally) the independent sparse equilibrium
solution for comparison with CalculiX.
"""
from dataclasses import dataclass

import numpy as np

from src.fea.constraints import BoundaryConstraint
from src.fea.nodal_loads import PointLoad
from src.geometry.bspline_surface import BSplineSurface
from src.geometry.parametrization import TiedParameterization
from src.mesh.solid_mesh import SolidWedgeMesh
from src.pipeline import DesignResult
from src.settings import load_config
from src.sensitivity.compliance import compliance_gradient
from src.sensitivity.c3d6 import isotropic_D
from src.sensitivity.design_velocity import (
    extrusion_normal_mismatch,
    solid_node_derivatives,
)
from src.sensitivity.equilibrium import (
    compliance_from_forces,
    solve_equilibrium,
)

STRUCTURE_NODE_SET = "structure_nodes"


@dataclass(frozen=True)
class SensitivityData:
    """Kernel inputs assembled from one design evaluation."""

    node_ids: np.ndarray          # (N,) sorted solid node numbers
    X: np.ndarray                 # (N, 3) node coordinates
    U: np.ndarray                 # (N, 3) CalculiX displacements
    wedge_element_ids: np.ndarray # (Ne,)
    conn_rows: np.ndarray         # (Ne, 6) row indices into X/U/dXdp
    D: np.ndarray                 # (6, 6) constitutive matrix
    dXdp: np.ndarray              # (N, 3, n_design) node derivatives
    fixed_dofs: np.ndarray        # sorted zero-based constrained DOFs
    external_forces: np.ndarray   # (N, 3)
    normal_mismatch: float        # mesh extrusion vs analytic normal


@dataclass(frozen=True)
class GradientResult:
    """Analytical compliance gradient of one design evaluation."""

    gradient: np.ndarray          # (n_design,) dC/dp
    strain_energy: float          # 0.5 d^T K d from the kernel
    compliance: float             # f^T u from the CalculiX solution
    energy_identity_error: float  # |J - 2 U_strain| / J
    data: SensitivityData


@dataclass(frozen=True)
class EquilibriumResult:
    """Independent sparse equilibrium check against CalculiX."""

    compliance_python: float
    compliance_calculix: float
    compliance_relative_error: float
    displacement_max_abs_diff: float
    displacement_max_relative: float
    displacement_rms_relative: float


def _material_matrix(config: dict) -> np.ndarray:
    material = config["analysis"]["material"]
    return isotropic_D(
        youngs_modulus=float(material["youngs_modulus"]),
        poissons_ratio=float(material["poissons_ratio"]),
    )


def build_sensitivity_data(
        result: DesignResult,
        parameterization: TiedParameterization,
        config: dict) -> SensitivityData:
    """Assemble the kernel inputs from one design evaluation."""

    solid_mesh: SolidWedgeMesh = result.solid_mesh

    node_ids = np.asarray(sorted(solid_mesh.points), dtype=np.int64)
    row_of_node = {
        int(node): row for row, node in enumerate(node_ids)
    }
    X = np.stack([
        np.asarray(solid_mesh.points[int(node)], dtype=float)
        for node in node_ids
    ])

    # Displacements of every structural node, keyed by node number.
    displacements = result.dat_results.get("U", STRUCTURE_NODE_SET)
    missing = [int(n) for n in node_ids if int(n) not in displacements]
    if missing:
        raise ValueError(
            f"{len(missing)} solid nodes are missing from the "
            f"'{STRUCTURE_NODE_SET}' *NODE PRINT set (e.g. {missing[:5]}). "
            "Add the output request to the scenario config."
        )
    U = np.stack([displacements[int(n)] for n in node_ids])

    wedges = np.asarray(solid_mesh.wedges, dtype=np.int64)
    wedge_element_ids = wedges[:, 0]
    conn_rows = np.asarray(
        [[row_of_node[int(n)] for n in wedge[1:]] for wedge in wedges],
        dtype=np.int64,
    )

    # Design velocity of the solid nodes (docs section 4.2).
    derivatives = solid_node_derivatives(
        surface=result.surface,
        parameterization=parameterization,
        surface_node_tags=result.surface_mesh.node_tags,
        surface_node_uv=result.surface_mesh.node_uv,
        solid_mesh=solid_mesh,
        thickness=float(config["geometry"]["thickness"]),
    )
    if not np.array_equal(derivatives.node_ids, node_ids):
        raise ValueError(
            "Design-velocity node numbering does not match the solid "
            "mesh node numbering."
        )
    dXdp = derivatives.dx_dp[:, :, np.newaxis]

    # Constrained DOFs from the applied boundary conditions.
    constraints: tuple[BoundaryConstraint, ...] = result.constraints
    node_sets: dict[str, list[int]] = result.node_sets
    fixed: set[int] = set()
    for constraint in constraints:
        if constraint.node_group not in node_sets:
            raise ValueError(
                f"Constraint node group '{constraint.node_group}' is not "
                "among the exported node sets."
            )
        for node in node_sets[constraint.node_group]:
            row = row_of_node[int(node)]
            for dof in constraint.dofs:
                fixed.add(3 * row + (dof - 1))

    # External force field from the point loads.
    external_forces = np.zeros_like(X)
    point_loads: tuple[PointLoad, ...] = result.point_loads
    for load in point_loads:
        for node, force in zip(
                load.nodes, load.node_forces, strict=True):
            external_forces[row_of_node[int(node)]] += np.asarray(force)

    return SensitivityData(
        node_ids=node_ids,
        X=X,
        U=U,
        wedge_element_ids=wedge_element_ids,
        conn_rows=conn_rows,
        D=_material_matrix(config),
        dXdp=dXdp,
        fixed_dofs=np.asarray(sorted(fixed), dtype=np.int64),
        external_forces=external_forces,
        normal_mismatch=extrusion_normal_mismatch(
            surface=result.surface,
            surface_node_tags=result.surface_mesh.node_tags,
            surface_node_uv=result.surface_mesh.node_uv,
            solid_mesh=solid_mesh,
            thickness=float(config["geometry"]["thickness"]),
        ),
    )


def analytical_compliance_gradient(
        result: DesignResult,
        parameterization: TiedParameterization,
        config: dict,
        method: str = "contraction") -> GradientResult:
    """Analytical compliance gradient dC/dp of one design evaluation."""

    data = build_sensitivity_data(result, parameterization, config)
    gradient, strain_energy = compliance_gradient(
        data.X, data.U, data.conn_rows, data.D, data.dXdp, method=method
    )

    compliance = float(result.compliance)
    energy_identity_error = (
        abs(compliance - 2.0 * strain_energy) / abs(compliance)
        if compliance != 0.0
        else float("inf")
    )

    return GradientResult(
        gradient=gradient,
        strain_energy=strain_energy,
        compliance=compliance,
        energy_identity_error=energy_identity_error,
        data=data,
    )


def independent_equilibrium(
        result: DesignResult,
        parameterization: TiedParameterization,
        config: dict) -> EquilibriumResult:
    """Solve the equilibrium independently and compare with CalculiX."""

    data = build_sensitivity_data(result, parameterization, config)
    U_python, _ = solve_equilibrium(
        data.X,
        data.conn_rows,
        data.D,
        data.external_forces,
        data.fixed_dofs,
    )

    compliance_python = compliance_from_forces(
        data.external_forces, U_python
    )
    compliance_calculix = float(result.compliance)

    free_rows = np.ones(len(data.node_ids), dtype=bool)
    free_rows[np.unique(data.fixed_dofs // 3)] = False

    difference = np.abs(U_python - data.U)
    displacement_max_abs_diff = float(difference.max())
    displacement_scale = float(np.abs(data.U).max())
    displacement_max_relative = (
        displacement_max_abs_diff / displacement_scale
        if displacement_scale > 0.0
        else float("inf")
    )
    rms = float(
        np.sqrt(np.mean(np.sum(difference[free_rows] ** 2, axis=1)))
    )
    rms_scale = float(
        np.sqrt(np.mean(np.sum(data.U[free_rows] ** 2, axis=1)))
    )
    displacement_rms_relative = rms / rms_scale if rms_scale > 0.0 else 0.0

    return EquilibriumResult(
        compliance_python=compliance_python,
        compliance_calculix=compliance_calculix,
        compliance_relative_error=(
            abs(compliance_python - compliance_calculix)
            / abs(compliance_calculix)
        ),
        displacement_max_abs_diff=displacement_max_abs_diff,
        displacement_max_relative=displacement_max_relative,
        displacement_rms_relative=displacement_rms_relative,
    )
