"""Independent sparse equilibrium solve for verification.

Implements ``docs/analytical_stiffness_sensitivity_C3D6.md`` section
9.2: assemble the global stiffness from the same C3D6 kernel used for
the sensitivities, remove the constrained DOFs, and solve the reduced
system with a SciPy direct solver.  Comparing the result with the
CalculiX displacement field validates that the Python element
formulation matches the installed solver on the identical mesh,
material, loads and boundary conditions.

Only suited for the first verification model (direct nodal loads, zero
prescribed displacements, no MPCs): reference nodes not attached to
structural elements cannot be introduced into this solve, and for
multipoint constraints the transformation ``T`` must be assembled
rather than simply deleting dependent DOFs.
"""
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

from src.sensitivity.c3d6 import wedge_stiffness


def element_dof_rows(conn_rows: np.ndarray) -> np.ndarray:
    """Global translational DOF numbers of every element.

    Node-major DOF ordering: node row ``r`` owns DOFs ``3r, 3r+1,
    3r+2``.  Returns shape (n_elements, 18).
    """

    conn_rows = np.asarray(conn_rows)
    return (3 * conn_rows[:, :, None] + np.arange(3)).reshape(
        conn_rows.shape[0], 18
    )


def assemble_global_stiffness(
        X: np.ndarray,
        conn_rows: np.ndarray,
        D: np.ndarray) -> csr_matrix:
    """Assemble the global sparse stiffness matrix (COO -> CSR)."""

    X = np.asarray(X, dtype=float)
    n_dof = 3 * X.shape[0]

    element_dofs = element_dof_rows(conn_rows)

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    values: list[np.ndarray] = []

    for dofs, element_rows in zip(element_dofs, conn_rows, strict=True):
        Ke, _ = wedge_stiffness(X[element_rows], D)
        rows.append(np.repeat(dofs, 18))
        cols.append(np.tile(dofs, 18))
        values.append(Ke.ravel())

    matrix = coo_matrix(
        (
            np.concatenate(values),
            (np.concatenate(rows), np.concatenate(cols)),
        ),
        shape=(n_dof, n_dof),
    )
    return matrix.tocsr()


def solve_equilibrium(
        X: np.ndarray,
        conn_rows: np.ndarray,
        D: np.ndarray,
        external_forces: np.ndarray,
        fixed_dofs: np.ndarray,
) -> tuple[np.ndarray, csr_matrix]:
    """Solve the reduced equilibrium problem.

    Parameters
    ----------
    X, conn_rows, D
        Node coordinates, wedge connectivity (row indices) and the
        constitutive matrix.
    external_forces
        Nodal force vectors, shape (N, 3), zero at unconstrained and
        unloaded nodes.
    fixed_dofs
        Zero-based constrained global DOF numbers.

    Returns
    -------
    (U, K)
        Displacements, shape (N, 3) (zero at constrained DOFs), and the
        assembled global stiffness matrix.
    """

    X = np.asarray(X, dtype=float)
    external_forces = np.asarray(external_forces, dtype=float)
    fixed_dofs = np.asarray(fixed_dofs, dtype=np.int64)

    if external_forces.shape != X.shape:
        raise ValueError(
            f"external_forces must have shape {X.shape}, got "
            f"{external_forces.shape}."
        )

    K = assemble_global_stiffness(X, conn_rows, D)

    force_vector = external_forces.reshape(-1)
    all_dofs = np.arange(K.shape[0])
    free_dofs = np.setdiff1d(all_dofs, fixed_dofs)

    displacement = np.zeros(K.shape[0])
    displacement[free_dofs] = spsolve(
        K[free_dofs][:, free_dofs], force_vector[free_dofs]
    )

    return displacement.reshape(-1, 3), K


def compliance_from_forces(
        external_forces: np.ndarray,
        U: np.ndarray) -> float:
    """Compliance ``f^T u`` from the external force field."""

    external_forces = np.asarray(external_forces, dtype=float)
    U = np.asarray(U, dtype=float)
    return float(np.sum(external_forces * U))
