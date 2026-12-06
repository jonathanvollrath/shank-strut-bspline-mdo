"""Compliance gradient via the adjoint-free stiffness contraction.

Implements ``docs/analytical_stiffness_sensitivity_C3D6.md`` section 7:

    dJ/dp_l = - sum_e d_e^T (dK_e/dp_l) d_e

with the CalculiX baseline displacement solution ``d`` taken from the
``.dat`` ``*NODE PRINT`` output.  Two algebraically identical methods
are provided:

- ``"contraction"`` (default): forms the element strain/stress at the
  quadrature points and contracts the derivative without building the
  18x18 matrices,

      g_e_l = - sum_q w_q [ 2 j_e eps_dot^T sigma + j_dot eps^T sigma ],

  with ``eps = B_e d_e``, ``sigma = D eps`` and ``eps_dot = Bdot_e d_e``
  holding the baseline nodal coefficients fixed,

- ``"stiffness"``: the reference implementation of the doc, forming
  ``K_e`` and ``dK_e/dp_l`` through ``wedge_stiffness`` (for debugging
  and cross-checks).

The strain energy ``0.5 sum_e d_e^T K_e d_e`` is returned as well: for
fixed loads, zero prescribed displacements and workless constraints it
must satisfy ``J = 2 U_strain``.
"""
import numpy as np

from src.sensitivity.c3d6 import B_matrix, QUADRATURE, wedge_stiffness


def _active_design_variables(dX_element: np.ndarray) -> np.ndarray:
    """Design variables with a nonzero contribution in one element."""

    return np.flatnonzero(np.any(dX_element != 0.0, axis=(0, 1)))


def compliance_gradient(
        X: np.ndarray,
        U: np.ndarray,
        conn_rows: np.ndarray,
        D: np.ndarray,
        dXdp: np.ndarray,
        method: str = "contraction") -> tuple[np.ndarray, float]:
    """Compliance gradient and strain energy of the discrete model.

    Parameters
    ----------
    X
        Solid node coordinates, shape (N, 3).
    U
        Solid node displacements (CalculiX solution), shape (N, 3).
    conn_rows
        Wedge connectivity as row indices into ``X``/``U``/``dXdp``,
        shape (n_elements, 6), in the exact order used for the stiffness
        calculation.
    D
        Constitutive matrix, shape (6, 6).
    dXdp
        Node coordinate derivatives, shape (N, 3, n_design).
    method
        ``"contraction"`` (efficient) or ``"stiffness"`` (reference).

    Returns
    -------
    (gradient, strain_energy)
        ``gradient`` has shape (n_design,); ``strain_energy`` is
        ``0.5 sum_e d_e^T K_e d_e``.
    """

    X = np.asarray(X, dtype=float)
    U = np.asarray(U, dtype=float)
    conn_rows = np.asarray(conn_rows)
    D = np.asarray(D, dtype=float)
    dXdp = np.asarray(dXdp, dtype=float)

    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError(f"X must have shape (N, 3), got {X.shape}.")
    if U.shape != X.shape:
        raise ValueError(
            f"U must have shape {X.shape}, got {U.shape}."
        )
    if dXdp.shape[:2] != X.shape or dXdp.ndim != 3:
        raise ValueError(
            f"dXdp must have shape {X.shape + (dXdp.shape[2],)}, got "
            f"{dXdp.shape}."
        )

    n_design = dXdp.shape[2]
    gradient = np.zeros(n_design)
    strain_energy = 0.0

    if method == "contraction":
        for rows in conn_rows:
            Xe = X[rows]
            de = U[rows].reshape(18)
            dX_element = dXdp[rows]
            active = _active_design_variables(dX_element)

            for Ghat, w in QUADRATURE:
                A = Xe.T @ Ghat
                j = np.linalg.det(A)
                if not np.isfinite(j) or j <= 0.0:
                    raise ValueError(
                        f"Invalid wedge Jacobian determinant: {j}."
                    )
                G = np.linalg.solve(A.T, Ghat.T).T
                B = B_matrix(G)

                eps = B @ de
                sig = D @ eps
                strain_energy += 0.5 * w * j * float(eps @ sig)

                for ell in active:
                    dXe = dX_element[:, :, ell]
                    Adot = dXe.T @ Ghat
                    jdot = j * np.trace(np.linalg.solve(A, Adot))
                    Gdot = -np.linalg.solve(A.T, Adot.T @ G.T).T
                    Bdot = B_matrix(Gdot)

                    eps_dot = Bdot @ de
                    gradient[ell] -= w * (
                        2.0 * j * float(eps_dot @ sig)
                        + jdot * float(eps @ sig)
                    )

    elif method == "stiffness":
        for rows in conn_rows:
            Xe = X[rows]
            de = U[rows].reshape(18)
            dX_element = dXdp[rows]

            Ke, _ = wedge_stiffness(Xe, D)
            strain_energy += 0.5 * float(de @ Ke @ de)

            for ell in _active_design_variables(dX_element):
                _, dKe = wedge_stiffness(
                    Xe, D, dX_element[:, :, ell]
                )
                gradient[ell] -= float(de @ dKe @ de)

    else:
        raise ValueError(
            f"Unknown method '{method}'; expected 'contraction' or "
            "'stiffness'."
        )

    return gradient, strain_energy
