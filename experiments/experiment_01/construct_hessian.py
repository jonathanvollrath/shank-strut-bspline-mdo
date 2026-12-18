"""Part B - construct the approximate Hessian and its FD reference.

Implements doc sections 7 and 8:

- the approximate Hessian ``H~ = 2 Q^T K^{-1} Q`` from the sensitivity
  products, solved with one reused sparse factorization (multiple RHS),
- the finite-difference reference Hessian
  ``H_FD[:, j] = (g(p + h e_j) - g(p - h e_j)) / (2h)`` built from the
  analytical gradient (2n gradient evaluations per perturbation size).
"""
from __future__ import annotations

import numpy as np

from model import FixedMeshCantilever
from test_cases import CaseSpec


def approximate_hessian(
        case: CaseSpec,
        model: FixedMeshCantilever,
        p: np.ndarray) -> dict:
    """Assemble H~ = 2 Q^T K^{-1} Q at one design (doc section 7)."""

    p = np.asarray(p, dtype=float)
    result = model.evaluate(p, products=True)

    Q = result.stiffness_sensitivity_products
    K = model.stiffness(p)

    # K Z = Q with the reused factorization (batched RHS).
    Z = model.solve_reduced(p, Q)
    residual_matrix = K @ Z - Q
    solve_residual = float(
        np.linalg.norm(residual_matrix) / max(np.linalg.norm(Q), 1e-300)
    )

    H = 2.0 * (Q.T @ Z)
    symmetry_error = float(
        np.linalg.norm(H - H.T) / max(np.linalg.norm(H), 1e-300)
    )

    return {
        "p": p,
        "H": H,
        "Q": Q,
        "Z": Z,
        "solve_residual": solve_residual,
        "symmetry_error": symmetry_error,
        "gradient": result.gradient,          # -Q^T u
        "compliance": result.compliance,
        "K": K,
        "displacements": result.displacements,
        "force_vector": result.force_vector,
    }


def fd_hessian(
        case: CaseSpec,
        model: FixedMeshCantilever,
        p: np.ndarray,
        h: float) -> np.ndarray:
    """Central finite differences of the analytical gradient (doc §8)."""

    p = np.asarray(p, dtype=float)
    n = case.n_design
    H = np.zeros((n, n))
    for j in range(n):
        p_plus = p.copy()
        p_minus = p.copy()
        p_plus[j] += h
        p_minus[j] -= h
        case.check_bounds(p_plus)
        case.check_bounds(p_minus)
        g_plus = model.evaluate(p_plus, derivatives=True).gradient
        g_minus = model.evaluate(p_minus, derivatives=True).gradient
        H[:, j] = (np.asarray(g_plus) - np.asarray(g_minus)) / (2.0 * h)
    return H


def hessian_stability(
        case: CaseSpec,
        model: FixedMeshCantilever,
        p: np.ndarray,
        steps: list[float]) -> dict:
    """FD Hessians for a sweep of perturbation sizes (doc section 8)."""

    per_step = {}
    for h in steps:
        H = fd_hessian(case, model, p, h)
        per_step[f"{h:g}"] = {
            "H": H,
            "symmetry_error": float(
                np.linalg.norm(H - H.T) / max(np.linalg.norm(H), 1e-300)
            ),
        }
    return per_step
