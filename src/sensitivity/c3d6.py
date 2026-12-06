"""Analytical C3D6 wedge stiffness and stiffness derivative.

Implements the reference element of
``docs/analytical_stiffness_sensitivity_C3D6.md`` section 6: the
CalculiX-compatible two-point wedge quadrature, the isotropic 3D
constitutive matrix in CalculiX strain/stress ordering, the
strain-displacement matrix, and the element stiffness with its exact
design derivative.

Conventions (must match CalculiX):
- Natural coordinates (xi, eta, zeta) with xi, eta >= 0, xi+eta <= 1,
  -1 <= zeta <= 1; nodes 1-3 bottom, 4-6 top.
- Strain order (eps_xx, eps_yy, eps_zz, gamma_xy, gamma_yz, gamma_zx)
  with engineering shear strains; stress order
  (sig_xx, sig_yy, sig_zz, tau_xy, tau_yz, tau_zx).
- DOF ordering node-major: (ux1, uy1, uz1, ..., ux6, uy6, uz6).
"""
import numpy as np

_SQRT_3 = np.sqrt(3.0)


def wedge_shape_functions(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Reference shape functions H_a(xi, eta, zeta), shape (6,)."""

    L = np.array([1.0 - xi - eta, xi, eta])
    b_minus = 0.5 * (1.0 - zeta)
    b_plus = 0.5 * (1.0 + zeta)
    return np.concatenate((b_minus * L, b_plus * L))


def wedge_gradients(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Rows of natural-coordinate gradients, shape (6, 3).

    ``Ghat[a] = [dH_a/dxi, dH_a/deta, dH_a/dzeta]``.
    """

    L = np.array([1.0 - xi - eta, xi, eta])
    dL = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    return np.vstack((
        np.column_stack((0.5 * (1.0 - zeta) * dL, -0.5 * L)),
        np.column_stack((0.5 * (1.0 + zeta) * dL, 0.5 * L)),
    ))


def wedge_quadrature() -> tuple[tuple[np.ndarray, float], ...]:
    """CalculiX C3D6 integration rule (gauss3d7/weight3d7).

    Two points at (1/3, 1/3, +/- 1/sqrt(3)) with weight 1/2; the
    weights sum to 1, the volume of the reference wedge.  The solver's
    rule is matched deliberately: a different (higher-order) rule would
    correspond to a different discrete model.
    """

    return (
        (wedge_gradients(1.0 / 3.0, 1.0 / 3.0, -1.0 / _SQRT_3), 0.5),
        (wedge_gradients(1.0 / 3.0, 1.0 / 3.0, 1.0 / _SQRT_3), 0.5),
    )


QUADRATURE = wedge_quadrature()


def isotropic_D(youngs_modulus: float, poissons_ratio: float) -> np.ndarray:
    """Isotropic 3D constitutive matrix, shape (6, 6)."""

    E = float(youngs_modulus)
    nu = float(poissons_ratio)

    if E <= 0 or not -1.0 < nu < 0.5:
        raise ValueError(
            f"Invalid elastic constants: E={E}, nu={nu}."
        )

    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))

    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[:3, :3] += 2.0 * mu * np.eye(3)
    D[3:, 3:] = mu * np.eye(3)
    return D


def B_matrix(G: np.ndarray) -> np.ndarray:
    """Strain-displacement matrix, shape (6, 18).

    ``G`` holds one row of physical gradients
    ``[g_x, g_y, g_z]`` per node (shape (6, 3) or (n, 6, 3)).
    """

    G = np.asarray(G, dtype=float)
    single = G.ndim == 2
    if single:
        G = G[np.newaxis, :, :]

    n_elements = G.shape[0]
    B = np.zeros((n_elements, 6, 18))
    for a in range(6):
        gx, gy, gz = G[:, a, 0], G[:, a, 1], G[:, a, 2]
        B[:, 0, 3 * a] = gx
        B[:, 1, 3 * a + 1] = gy
        B[:, 2, 3 * a + 2] = gz
        B[:, 3, 3 * a] = gy
        B[:, 3, 3 * a + 1] = gx
        B[:, 4, 3 * a + 1] = gz
        B[:, 4, 3 * a + 2] = gy
        B[:, 5, 3 * a] = gz
        B[:, 5, 3 * a + 2] = gx

    if single:
        return B[0]
    return B


def _check_element_coordinates(Xe: np.ndarray, dXe: np.ndarray | None):
    Xe = np.asarray(Xe, dtype=float)
    if Xe.shape != (6, 3):
        raise ValueError(f"Xe must have shape (6, 3), got {Xe.shape}.")
    if dXe is not None:
        dXe = np.asarray(dXe, dtype=float)
        if dXe.shape != (6, 3):
            raise ValueError(
                f"dXe must have shape (6, 3), got {dXe.shape}."
            )
    return Xe, dXe


def wedge_stiffness(
        Xe: np.ndarray,
        D: np.ndarray,
        dXe: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """C3D6 element stiffness and its exact design derivative.

    ``Xe`` contains the six ordered node coordinates; ``dXe`` their
    derivatives with respect to one design variable.  Returns
    ``(K, Kdot)``, both (18, 18); ``Kdot`` is None when ``dXe`` is
    None.

    Raises ValueError for a non-positive Jacobian determinant (invalid
    or inverted wedge); negative determinants are rejected, not
    absolutized.
    """

    Xe, dXe = _check_element_coordinates(Xe, dXe)
    D = np.asarray(D, dtype=float)

    K = np.zeros((18, 18))
    Kdot = None if dXe is None else np.zeros((18, 18))

    for Ghat, w in QUADRATURE:
        A = Xe.T @ Ghat
        j = np.linalg.det(A)
        if not np.isfinite(j) or j <= 0.0:
            raise ValueError(
                f"Invalid wedge Jacobian determinant: {j}."
            )

        G = np.linalg.solve(A.T, Ghat.T).T
        B = B_matrix(G)
        Q = B.T @ D @ B
        K += w * j * Q

        if dXe is not None:
            Adot = dXe.T @ Ghat
            jdot = j * np.trace(np.linalg.solve(A, Adot))
            Gdot = -np.linalg.solve(A.T, Adot.T @ G.T).T
            Bdot = B_matrix(Gdot)
            R = Bdot.T @ D @ B
            Kdot += w * (j * (R + R.T) + jdot * Q)

    return K, Kdot


def wedge_volume(Xe: np.ndarray) -> float:
    """Element volume from the quadrature (exact for linear wedges)."""

    Xe, _ = _check_element_coordinates(Xe, None)
    volume = 0.0
    for Ghat, w in QUADRATURE:
        j = np.linalg.det(Xe.T @ Ghat)
        volume += w * j
    return volume
