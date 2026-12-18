"""Matrix-free regularized Hessian operator (doc Part E, section 15).

For an arbitrary vector ``v``,

    w = Q v,        K z = w,        A v = 2 Q^T z + lambda v,

with ``solve_K`` reusing one sparse direct factorization per design
(never refactorizing per multiplication).  The implementation is
matrix-free with respect to the update Hessian, not with respect to
``K`` or ``Q`` (doc section 15).
"""
from __future__ import annotations

from typing import Callable

import numpy as np


class MatrixFreeOperator:
    """A v = 2 Q^T K^{-1} Q v + lambda v, counting every application."""

    def __init__(
            self,
            Q: np.ndarray,
            solve_K: Callable[[np.ndarray], np.ndarray],
            regularization: float):
        self.Q = np.asarray(Q, dtype=float)
        self.solve_K = solve_K
        self.regularization = float(regularization)
        self.matvec_count = 0
        # One batched direct solve is issued per matvec (single RHS).
        self.inner_rhs_solves = 0

    def matvec(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        self.matvec_count += 1
        w = self.Q @ v
        z = self.solve_K(w)
        self.inner_rhs_solves += 1
        return 2.0 * (self.Q.T @ z) + self.regularization * v

    def reset_counts(self) -> None:
        self.matvec_count = 0
        self.inner_rhs_solves = 0


def make_matrix_free_operator(
        Q: np.ndarray,
        solve_K: Callable[[np.ndarray], np.ndarray],
        regularization: float) -> MatrixFreeOperator:
    return MatrixFreeOperator(Q, solve_K, regularization)
