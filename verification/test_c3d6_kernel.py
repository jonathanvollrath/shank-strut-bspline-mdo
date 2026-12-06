"""Element-level verification of the C3D6 stiffness kernel.

Standalone checks (no pipeline / solver dependency), following the
acceptance tests of
``docs/analytical_stiffness_sensitivity_C3D6.md`` section 10:

- reference interpolation: partition of unity, vanishing gradient sums,
  linear field reproduction,
- wedge stiffness: symmetry, rigid translation and rotation modes
  carry no elastic energy,
- element derivative: analytical Kdot vs central finite differences of
  ``wedge_stiffness``,
- volume: quadrature volume vs the three-tetrahedra decomposition,
- compliance contraction: the efficient (strain/stress) contraction vs
  the full stiffness-matrix formulation of
  ``src.sensitivity.compliance``.

Run:  python verification/test_c3d6_kernel.py
"""
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sensitivity.c3d6 import (  # noqa: E402
    B_matrix,
    QUADRATURE,
    isotropic_D,
    wedge_gradients,
    wedge_shape_functions,
    wedge_stiffness,
    wedge_volume,
)
from src.sensitivity.compliance import compliance_gradient  # noqa: E402

rng = np.random.default_rng(6644)


def _reference_nodes() -> np.ndarray:
    """The six reference wedge nodes in (xi, eta, zeta) coordinates."""

    return np.array([
        [0.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 1.0, -1.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0],
    ])


def _random_wedge(scale: float = 1.0) -> np.ndarray:
    """A well-shaped wedge: a random rotation of the reference."""

    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0

    offset = rng.standard_normal(3) * scale
    return _reference_nodes() @ Q.T * scale + offset


def check_reference_interpolation() -> list[tuple[str, bool, float]]:
    checks = []

    # Partition of unity and vanishing gradient sums.
    max_unity_error = 0.0
    max_gradient_sum_error = 0.0
    for _ in range(100):
        xi = rng.random()
        eta = rng.random() * (1.0 - xi)
        zeta = 2.0 * rng.random() - 1.0

        H = wedge_shape_functions(xi, eta, zeta)
        Ghat = wedge_gradients(xi, eta, zeta)

        max_unity_error = max(max_unity_error, abs(H.sum() - 1.0))
        max_gradient_sum_error = max(
            max_gradient_sum_error, np.abs(Ghat.sum(axis=0)).max()
        )
    checks.append(("partition of unity", max_unity_error < 1e-14, max_unity_error))
    checks.append(
        ("sum of shape gradients = 0", max_gradient_sum_error < 1e-14, max_gradient_sum_error)
    )

    # Linear field reproduction: H interpolates affine fields exactly.
    max_field_error = 0.0
    for _ in range(100):
        affine = rng.standard_normal((3, 4))  # 3 rows: a*x+b*y+c*z+d
        xi = rng.random()
        eta = rng.random() * (1.0 - xi)
        zeta = 2.0 * rng.random() - 1.0

        ref = _reference_nodes()
        nodal_values = ref @ affine[:, :3] + affine[:, 3]
        H = wedge_shape_functions(xi, eta, zeta)
        point = np.array([xi, eta, zeta])
        exact = point @ affine[:, :3] + affine[:, 3]
        max_field_error = max(
            max_field_error, np.abs(H @ nodal_values - exact).max()
        )
    checks.append(
        ("linear field reproduction", max_field_error < 1e-13, max_field_error)
    )
    return checks


def check_wedge_stiffness() -> list[tuple[str, bool, float]]:
    D = isotropic_D(70000.0, 0.3)
    checks = []

    symmetry_error = 0.0
    translation_energy = 0.0
    rotation_energy = 0.0

    for _ in range(20):
        Xe = _random_wedge(scale=1.0)
        K, _ = wedge_stiffness(Xe, D)

        symmetry_error = max(
            symmetry_error, np.linalg.norm(K - K.T) / np.linalg.norm(K)
        )

        # Rigid translation.
        t = rng.standard_normal(3)
        d = np.tile(t, 6)
        translation_energy = max(
            translation_energy, np.linalg.norm(K @ d)
        )

        # Rigid rotation: u = omega x x.
        omega = rng.standard_normal(3)
        d = (np.cross(np.full(Xe.shape, omega), Xe)).reshape(-1)
        rotation_energy = max(
            rotation_energy, np.linalg.norm(K @ d) / np.linalg.norm(K)
        )

    checks.append(("K symmetric", symmetry_error < 1e-12, symmetry_error))
    checks.append(
        ("rigid translation mode", translation_energy < 1e-8, translation_energy)
    )
    checks.append(
        ("rigid rotation mode", rotation_energy < 1e-10, rotation_energy)
    )
    return checks


def check_volume() -> list[tuple[str, bool, float]]:
    checks = []
    max_volume_error = 0.0
    for _ in range(20):
        Xe = _random_wedge(scale=1.0)
        quadrature_volume = wedge_volume(Xe)

        # Three-tetrahedra decomposition of the same wedge.
        tets = (
            (0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5),
        )
        tet_volume = 0.0
        for i1, i2, i3, i4 in tets:
            tet_volume += abs(
                np.linalg.det(
                    np.column_stack(
                        (Xe[i2] - Xe[i1], Xe[i3] - Xe[i1], Xe[i4] - Xe[i1])
                    )
                )
            ) / 6.0

        max_volume_error = max(
            max_volume_error,
            abs(quadrature_volume - tet_volume) / tet_volume,
        )
    checks.append(
        ("quadrature volume = tet decomposition", max_volume_error < 1e-12, max_volume_error)
    )
    return checks


def check_element_derivative() -> list[tuple[str, bool, float]]:
    D = isotropic_D(70000.0, 0.3)

    stiffness_scale = 0.0
    relative_error = 0.0
    for _ in range(20):
        Xe = _random_wedge(scale=1.0)
        dXe = rng.standard_normal((6, 3)) * 0.01

        _, Kdot = wedge_stiffness(Xe, D, dXe)

        h = 1e-6
        K_plus, _ = wedge_stiffness(Xe + h * dXe, D)
        K_minus, _ = wedge_stiffness(Xe - h * dXe, D)
        Kdot_fd = (K_plus - K_minus) / (2.0 * h)

        stiffness_scale = max(stiffness_scale, np.linalg.norm(Kdot))
        relative_error = max(
            relative_error,
            np.linalg.norm(Kdot - Kdot_fd)
            / max(np.linalg.norm(Kdot), np.linalg.norm(Kdot_fd), 1e-14),
        )
    return [
        ("analytical Kdot vs central FD", relative_error < 1e-6, relative_error)
    ]


def check_compliance_contraction() -> list[tuple[str, bool, float]]:
    """Efficient contraction vs full stiffness formulation."""

    D = isotropic_D(70000.0, 0.3)

    # Build a small mesh of isolated well-shaped wedges (fresh nodes per
    # element: no shared nodes, so no degenerate connectivity).
    n_elements = 8
    coordinates: list[np.ndarray] = []
    conn_rows = np.empty((n_elements, 6), dtype=int)
    for element in range(n_elements):
        wedge = _random_wedge(scale=1.0)
        conn_rows[element] = np.arange(
            6 * element, 6 * element + 6
        )
        coordinates.append(wedge)

    X = np.vstack(coordinates)
    U = rng.standard_normal(X.shape) * 1e-3
    dXdp = rng.standard_normal(X.shape + (1,)) * 1e-2

    grad_contraction, energy_contraction = compliance_gradient(
        X, U, conn_rows, D, dXdp, method="contraction"
    )
    grad_stiffness, energy_stiffness = compliance_gradient(
        X, U, conn_rows, D, dXdp, method="stiffness"
    )

    grad_error = abs(grad_contraction[0] - grad_stiffness[0]) / abs(
        grad_stiffness[0]
    )
    energy_error = abs(energy_contraction - energy_stiffness) / abs(
        energy_stiffness
    )

    return [
        ("contraction == stiffness gradient", grad_error < 1e-12, grad_error),
        ("contraction == stiffness energy", energy_error < 1e-12, energy_error),
    ]


def main() -> int:
    all_checks: list[tuple[str, bool, float]] = []
    all_checks += check_reference_interpolation()
    all_checks += check_wedge_stiffness()
    all_checks += check_volume()
    all_checks += check_element_derivative()
    all_checks += check_compliance_contraction()

    print("C3D6 kernel verification")
    print("-" * 72)
    failed = 0
    for description, passed, value in all_checks:
        status = "PASS" if passed else "FAIL"
        failed += not passed
        print(f"  [{status}] {description:<40} max error = {value:.3e}")
    print("-" * 72)
    print(f"{len(all_checks) - failed}/{len(all_checks)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
