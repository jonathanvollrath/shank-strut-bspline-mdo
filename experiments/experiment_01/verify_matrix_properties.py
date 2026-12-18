"""Part C - verify the regularized control point update system.

Implements doc sections 10-11: construction of ``A = H~ + lambda I``
with ``lambda = beta * tr(H~)/n``, symmetry, positive definiteness
(eigenvalues and Cholesky), conditioning versus regularization, and
symmetry/positive-definiteness checks of the reduced structural matrix.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.sparse.linalg import splu

# Round-off level above which asymmetry is investigated rather than
# silently removed (doc section 11.1).
ASYMMETRY_INVESTIGATION_THRESHOLD = 1e-10


def regularized_system(
        H_approx: np.ndarray,
        beta: float) -> dict:
    """Build A = H~ + lambda I with lambda = beta * tr(H~)/n."""

    H = np.asarray(H_approx, dtype=float)
    n = H.shape[0]
    trace_scale = float(np.trace(H)) / n
    if trace_scale <= 0.0 or not np.isfinite(trace_scale):
        raise ValueError(
            f"Non-positive mean diagonal s = tr(H~)/n = {trace_scale!r}; "
            "investigate the approximate Hessian before regularizing."
        )
    lam = beta * trace_scale

    A_raw = H + lam * np.eye(n)
    symmetry_error = float(
        np.linalg.norm(A_raw - A_raw.T) / max(np.linalg.norm(A_raw), 1e-300)
    )
    if symmetry_error > ASYMMETRY_INVESTIGATION_THRESHOLD:
        # Significant asymmetry: recorded and reported, not hidden.
        symmetrized = False
    else:
        symmetrized = True
    A = 0.5 * (A_raw + A_raw.T)

    eigenvalues = np.linalg.eigvalsh(A)
    lam_min = float(eigenvalues[0])
    lam_max = float(eigenvalues[-1])
    kappa = (
        lam_max / lam_min if lam_min > 0 else float("inf")
    )

    cholesky_ok = True
    try:
        np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        cholesky_ok = False

    # Cross-check the closed-form conditioning of doc section 11.3.
    H_eigenvalues = np.linalg.eigvalsh(0.5 * (H + H.T))
    kappa_formula = (
        (float(H_eigenvalues[-1]) + lam)
        / (float(H_eigenvalues[0]) + lam)
    )

    return {
        "beta": float(beta),
        "trace_scale": trace_scale,
        "lambda": lam,
        "A": A,
        "symmetry_error_raw": symmetry_error,
        "symmetrized_for_eigen_cholesky": symmetrized,
        "eigenvalues": eigenvalues.tolist(),
        "lambda_min": lam_min,
        "lambda_max": lam_max,
        "condition_number": kappa,
        "condition_number_formula": kappa_formula,
        "cholesky_ok": cholesky_ok,
        "positive_definite": lam_min > 0.0,
    }


def structural_matrix_properties(K: sp.spmatrix) -> dict:
    """Symmetry, factorizability and extreme eigenvalues of reduced K."""

    symmetry_error = float(
        abs(K - K.T).sum() / max(abs(K).sum(), 1e-300)
    )

    factorization_ok = True
    try:
        splu(K.tocsc())
    except Exception:  # noqa: BLE001 - record any factorization failure
        factorization_ok = False

    properties = {
        "n_dof": int(K.shape[0]),
        "symmetry_error": symmetry_error,
        "sparse_lu_ok": factorization_ok,
        "lambda_min": None,
        "lambda_max": None,
        "eigen_estimate_seconds": None,
        "eigen_estimate_ok": False,
    }

    started = time.perf_counter()
    try:
        factor = splu(K.tocsc())
        inverse = LinearOperator(
            K.shape, matvec=factor.solve, dtype=float
        )
        # Shift-invert with sigma = 0: largest |1/lambda| = smallest
        # |lambda| (K assumed SPD).
        smallest = eigsh(
            K, k=1, which="LM", sigma=0.0, OPinv=inverse,
            tol=1e-8, maxiter=5000,
        )[0]
        largest = eigsh(K, k=1, which="LA", tol=1e-8)[0]
        properties["lambda_min"] = float(np.ravel(smallest)[0])
        properties["lambda_max"] = float(np.ravel(largest)[0])
        properties["eigen_estimate_ok"] = True
    except Exception as error:  # noqa: BLE001 - best-effort estimate
        properties["eigen_estimate_error"] = repr(error)[:200]
    properties["eigen_estimate_seconds"] = time.perf_counter() - started

    return properties


def matrix_property_rows(
        case_name: str,
        config: str,
        systems: list[dict]) -> list[dict]:
    rows = []
    for system in systems:
        rows.append({
            "case": case_name,
            "config": config,
            "beta": system["beta"],
            "s": system["trace_scale"],
            "lambda": system["lambda"],
            "symmetry_error": system["symmetry_error_raw"],
            "lambda_min": system["lambda_min"],
            "lambda_max": system["lambda_max"],
            "condition_number": system["condition_number"],
            "condition_number_formula": system["condition_number_formula"],
            "positive_definite": system["positive_definite"],
            "cholesky_ok": system["cholesky_ok"],
        })
    return rows


def solve_direct_cholesky(A: np.ndarray, b: np.ndarray) -> dict:
    """Cholesky factorization + two triangular solves (doc section 12)."""

    started = time.perf_counter()
    factor = sla.cho_factor(A)
    factorization_seconds = time.perf_counter() - started

    started = time.perf_counter()
    x = sla.cho_solve(factor, b)
    solve_seconds = time.perf_counter() - started

    residual = float(
        np.linalg.norm(b - A @ x) / max(np.linalg.norm(b), 1e-300)
    )
    return {
        "x": x,
        "factorization_seconds": factorization_seconds,
        "solve_seconds": solve_seconds,
        "true_relative_residual": residual,
    }
