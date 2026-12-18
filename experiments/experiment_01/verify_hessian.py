"""Part B - compare the approximate and finite-difference Hessians.

Implements doc section 9: relative Frobenius difference ``E_H``,
difference matrix ``R = H_FD - H~``, symmetry error of the raw FD
matrix, eigenvalue distributions of both Hessians, and the stability of
the FD reference with respect to the perturbation size.
"""
from __future__ import annotations

import numpy as np


def compare_hessians(
        H_approx: np.ndarray,
        H_fd: np.ndarray) -> dict:
    """Metrics comparing H~ with a finite-difference reference."""

    norm_fd = float(np.linalg.norm(H_fd))
    difference = H_fd - H_approx
    absolute_error = float(np.linalg.norm(difference))
    relative_error = (
        absolute_error / norm_fd if norm_fd > 0 else absolute_error
    )

    H_fd_symmetric = 0.5 * (H_fd + H_fd.T)
    return {
        "relative_error": relative_error,
        "absolute_error": absolute_error,
        "R": difference,
        "fd_symmetry_error": float(
            np.linalg.norm(H_fd - H_fd.T) / max(norm_fd, 1e-300)
        ),
        "eigenvalues_approx": np.linalg.eigvalsh(
            0.5 * (H_approx + H_approx.T)
        ).tolist(),
        "eigenvalues_fd_symmetrized": np.linalg.eigvalsh(
            H_fd_symmetric
        ).tolist(),
        "norm_fd": norm_fd,
        "norm_approx": float(np.linalg.norm(H_approx)),
    }


def stability_metrics(per_step: dict) -> dict:
    """Stability of the FD Hessian across perturbation sizes.

    For every pair of steps, the relative difference of the FD Hessians
    measures whether the reference has converged in ``h``; the
    sweep is summarized by the maximum deviation from the smallest-step
    reference of the stable range.
    """

    steps = sorted(
        (float(key) for key in per_step), reverse=True
    )  # largest first
    result = {}
    reference = per_step[f"{steps[-1]:g}"]["H"]
    for h in steps:
        entry = per_step[f"{h:g}"]
        H = entry["H"]
        symmetry_error = entry.get(
            "symmetry_error", entry.get("fd_symmetry_error")
        )
        result[f"{h:g}"] = {
            "symmetry_error": symmetry_error,
            "relative_difference_vs_smallest_step": float(
                np.linalg.norm(H - reference)
                / max(np.linalg.norm(reference), 1e-300)
            ),
        }
    return result


def hessian_csv_rows(case_name, config, comparison, step) -> list[dict]:
    n = len(comparison["eigenvalues_approx"])
    rows = []
    for i in range(n):
        rows.append({
            "case": case_name,
            "config": config,
            "h": step,
            "index": i,
            "eigenvalue_approx": comparison["eigenvalues_approx"][i],
            "eigenvalue_fd_symmetrized": (
                comparison["eigenvalues_fd_symmetrized"][i]
            ),
        })
    return rows
