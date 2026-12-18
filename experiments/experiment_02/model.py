"""Fixed-topology tapered-beam evaluation model for experiment 02.

The counterpart of experiment 01's ``FixedMeshCantilever``: one design
vector ``r`` (n linked depth coefficients) evaluated on the
deterministic reference wedge mesh *without remeshing* (doc section 5).
Node coordinates are regenerated from the differentiable depth mapping
``(s, t, z) -> (L*s, (t-0.5)*h(s), z)``, the C3D6 stiffness is
assembled with the production element kernel
(``src/sensitivity/c3d6.py``: identical quadrature, constitutive
matrix, B matrix and node order), and the reduced system is solved
with a sparse direct factorization reused for every right-hand side.

Two independent load cases share the stiffness: ``K`` is factored once
per design and both state vectors ``u_c`` are solved together (doc
section 3).  The objective is the weighted compliance
``J = sum_c w_c f_c^T u_c`` with the normalized form ``F = J / J0``.

The sensitivity products ``Q_c[:, i] = K_i u_c`` (restricted to free
DOFs) are accumulated per design variable without retaining global
``K_i`` (doc section 6), for both load cases in one pass, giving

    g = -sum_c w_c Q_c^T u_c / J0        (normalized gradient)
    H = 2 sum_c w_c Q_c^T K^-1 Q_c / J0  (approximate curvature)

Memory policy: light per-design results are cached for every design;
heavy data (sparse stiffness, factorization, Q, quadrature work
arrays) is kept only for the most recent designs and regenerated on
demand (experiment 01 pattern).
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import splu

from parameterization import TaperedBeamParameterization
from reference_mesh import LoadLine, ReferenceMesh
from src.sensitivity.c3d6 import QUADRATURE, B_matrix, isotropic_D


class InvalidMeshError(RuntimeError):
    """Raised when a design produces invalid (inverted) elements."""


def _inverse_3x3(A: np.ndarray, det: np.ndarray) -> np.ndarray:
    """Exact batched 3x3 inverse via the adjugate (no per-item LAPACK
    dispatch); ``det`` holds the determinants of ``A``."""

    inv = np.empty_like(A)
    a, b, c = A[:, 0, 0], A[:, 0, 1], A[:, 0, 2]
    d, e, f = A[:, 1, 0], A[:, 1, 1], A[:, 1, 2]
    g, h, i = A[:, 2, 0], A[:, 2, 1], A[:, 2, 2]
    inv[:, 0, 0] = (e * i - f * h) / det
    inv[:, 0, 1] = (c * h - b * i) / det
    inv[:, 0, 2] = (b * f - c * e) / det
    inv[:, 1, 0] = (f * g - d * i) / det
    inv[:, 1, 1] = (a * i - c * g) / det
    inv[:, 1, 2] = (c * d - a * f) / det
    inv[:, 2, 0] = (d * h - e * g) / det
    inv[:, 2, 1] = (b * g - a * h) / det
    inv[:, 2, 2] = (a * e - b * d) / det
    return inv


def _build_csr_pattern(
        rows: np.ndarray, cols: np.ndarray, n: int
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Canonical CSR pattern of a fixed COO structure.

    Returns ``(indices, indptr, slot, nnz)`` where ``slot[k]`` is the
    CSR data position of COO entry ``k`` (in the given order), so an
    assembly with values ``v`` is
    ``csr_matrix((bincount(slot, v, nnz), indices, indptr))``.
    """

    order = np.lexsort((cols, rows))
    rows_sorted = rows[order]
    cols_sorted = cols[order]
    new = np.ones(rows_sorted.size, dtype=bool)
    new[1:] = (
        (rows_sorted[1:] != rows_sorted[:-1])
        | (cols_sorted[1:] != cols_sorted[:-1])
    )
    starts = np.flatnonzero(new)
    nnz = starts.size
    indices = cols_sorted[starts].astype(np.int32)
    counts = np.bincount(
        rows_sorted[starts], minlength=n
    ).astype(np.int64)
    indptr = np.concatenate(([0], np.cumsum(counts)))
    slot_sorted = np.cumsum(new) - 1
    slot = np.empty(rows.size, dtype=np.int64)
    slot[order] = slot_sorted
    return indices, indptr, slot, nnz


def _build_scatter(element_index: np.ndarray, n: int):
    """(n, Ne*18) scatter matrix mapping element rows to global DOFs."""

    from scipy.sparse import csr_matrix as _csr

    n_entries = element_index.size
    entries = np.arange(n_entries, dtype=np.int64)
    indices, indptr, slot, nnz = _build_csr_pattern(
        element_index, entries, n
    )
    data = np.bincount(slot, weights=np.ones(n_entries), minlength=nnz)
    return _csr(
        (data, indices, indptr), shape=(n, n_entries)
    )


@dataclass
class ModelCounters:
    """Operation counts for fair cost reporting (doc section 11).

    ``state_solve_*`` counts equilibrium solves at evaluated designs,
    ``linesearch_solve_*`` the subset spent on line-search trials,
    ``hessian_solve_*`` the RHS work of the Hessian operator (Z solves,
    trace probes, CG inner solves).  A multi-RHS batched call counts
    once as a call and once per column.
    """

    evaluations: int = 0
    cache_hits: int = 0
    stiffness_assemblies: int = 0
    stiffness_factorizations: int = 0
    state_solve_calls: int = 0
    state_solve_columns: int = 0
    linesearch_solve_calls: int = 0
    linesearch_solve_columns: int = 0
    hessian_solve_calls: int = 0
    hessian_solve_columns: int = 0
    derivative_passes: int = 0

    def as_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


@dataclass
class AnalysisResult:
    """Quantities exposed at one design."""

    design_variables: np.ndarray                      # (n,)
    r: np.ndarray                                    # same, alias
    stiffness_matrix: csr_matrix | None               # reduced K
    displacements: np.ndarray                        # (n_free, C)
    displacements_full: np.ndarray                   # (n_dof, C)
    compliance: float                                # J (weighted)
    compliance_cases: np.ndarray                     # (C,)
    normalized_objective: float                      # F = J / J0
    gradient: np.ndarray | None                      # (n,) normalized
    stiffness_sensitivity_products: np.ndarray | None  # Q (n_free, n, C)
    strain_energy_cases: np.ndarray                  # (C,)
    residual_relative_cases: np.ndarray              # (C,)
    node_coordinates: np.ndarray                     # (N, 3)
    mesh_volume: float                               # quadrature volume
    min_jacobian: float
    fixed_dofs: np.ndarray
    free_dofs: np.ndarray
    node_ids: np.ndarray


@dataclass
class _CachedEval:
    """Cached evaluation of one design vector.

    Light fields are retained for every design; heavy fields
    (``K_free``, ``factor``, ``Q``, ``qp``) only for the most recent
    designs (LRU) and are regenerated on demand.
    """

    key: tuple[float, ...]
    X: np.ndarray                    # (N, 3)
    u_full: np.ndarray               # (n_dof, C) free values, 0 at fixed
    compliance: float
    compliance_cases: np.ndarray
    strain_energy_cases: np.ndarray
    residual_cases: np.ndarray
    mesh_volume: float
    min_jacobian: float
    gradient: np.ndarray | None = None
    Q: np.ndarray | None = None
    seconds: float | None = None
    # heavy (regenerable):
    K_free: csr_matrix | None = None
    factor: object | None = None
    qp: list | None = None


class FixedMeshTaperedBeam:
    """Fixed-topology, fixed-UV evaluation model of the tapered beam."""

    HEAVY_CACHE_SIZE = 4

    def __init__(
            self,
            parameterization: TaperedBeamParameterization,
            mesh: ReferenceMesh,
            load_cases: tuple[dict, ...],
            youngs_modulus: float = 70000.0,
            poissons_ratio: float = 0.3):
        self.param = parameterization
        self.mesh = mesh
        self.load_cases = load_cases
        self.n_cases = len(load_cases)
        self.case_weights = np.asarray(
            [float(case["weight"]) for case in load_cases]
        )

        n = parameterization.n
        n_nodes = mesh.n_nodes
        self.n_design = n
        self.n_nodes = n_nodes
        self.n_dof = 3 * n_nodes

        self.D = isotropic_D(
            youngs_modulus=youngs_modulus, poissons_ratio=poissons_ratio
        )

        # Fixed / free DOFs: clamp translations 1, 2, 3 on x = 0.
        fixed = np.asarray(
            sorted(
                int(3 * row + dof)
                for row in mesh.fixed_rows
                for dof in range(3)
            ),
            dtype=np.int64,
        )
        free_mask = np.ones(self.n_dof, dtype=bool)
        free_mask[fixed] = False
        self.fixed_dofs = fixed
        self.free_dofs = np.flatnonzero(free_mask)
        self.n_free = int(self.free_dofs.size)

        # Design-independent geometry data.
        self._x_nodes = mesh.length * mesh.node_s
        self._z_nodes = mesh.node_z.copy()
        self._y_factor = (mesh.node_t - 0.5) * parameterization.h0  # (N,)
        self._B_nodes = parameterization.basis_at(mesh.node_s)      # (N, n)
        # Design velocity (r-independent): dX[:, 1, k] = y_factor*B_k.
        self._dXy = self._y_factor[:, None] * self._B_nodes         # (N, n)

        # External force vectors per load case, (n_dof, C).
        self.f_full = np.zeros((self.n_dof, self.n_cases))
        self.load_node_rows: list[dict] = []
        for c, case in enumerate(load_cases):
            case_rows = {}
            for load in case["loads"]:
                x, total = float(load[0]), float(load[1])
                line = self._find_load_line(x)
                for row, weight in zip(line.rows, line.weights):
                    self.f_full[3 * row + 1, c] += total * weight
                case_rows[x] = line
            self.load_node_rows.append(case_rows)
        self.f_free = self.f_full[self.free_dofs, :]

        # Element scatter indices (design independent).
        self.element_dofs = (
            3 * mesh.conn_rows[:, :, None] + np.arange(3)
        ).reshape(mesh.conn_rows.shape[0], 18)
        self._coo_rows = np.repeat(self.element_dofs, 18, axis=1).ravel()
        self._coo_cols = np.tile(self.element_dofs, (1, 18)).ravel()
        self._element_index = self.element_dofs.ravel()  # (Ne*18,)

        # Fixed sparsity pattern of the global stiffness (design
        # independent): canonical CSR ordering + slot map so repeated
        # assemblies only bincount the element values (no COO->CSR
        # sorting per design).  Same summation, different order.
        self._assembly_pattern = _build_csr_pattern(
            self._coo_rows, self._coo_cols, self.n_dof
        )
        # Q scatter: (n_dof, Ne*18) matrix mapping element rows to
        # global DOFs (one entry per element node row).
        self._scatter = _build_scatter(self._element_index, self.n_dof)

        # Products are batched over design variables in chunks sized
        # to a memory budget (identical formulation to the per-variable
        # reference implementation, verified in the setup).
        bytes_per_variable = (
            mesh.n_elements * 6 * 18 * 8
        )
        self._products_chunk = int(
            max(1, min(self.n_design, 300_000_000 // max(
                1, bytes_per_variable
            )))
        )

        self._cache: dict[tuple[float, ...], _CachedEval] = {}
        self._heavy_keys: list[tuple[float, ...]] = []
        self.counters = ModelCounters()
        self.phases = _PhaseAccumulator()

        # J0: weighted FEA compliance at r = ones on this fixed mesh
        # (doc section 4); identical for every algorithm and shared via
        # the mesh (r = ones gives h = h0 for any n).
        base = self.evaluate(np.ones(n))
        self.J0 = float(base.compliance)
        self.J0_cases = np.asarray(base.compliance_cases).copy()
        self.reset_stats()

    # ------------------------------------------------------------------
    # Loads
    # ------------------------------------------------------------------

    def _find_load_line(self, x: float) -> LoadLine:
        for line in self.mesh.load_lines:
            if abs(line.x - x) <= 1e-9:
                return line
        raise ValueError(f"No load line at x = {x} in the reference mesh.")

    # ------------------------------------------------------------------
    # Geometry regeneration (fixed UV, fixed topology)
    # ------------------------------------------------------------------

    def solid_coordinates(self, r: np.ndarray) -> np.ndarray:
        """Solid node coordinates ``(L s, (t-0.5) h(s), z)``."""

        r = np.asarray(r, dtype=float)
        y = self._y_factor * (self._B_nodes @ r)
        return np.column_stack((self._x_nodes, y, self._z_nodes))

    def design_velocity(self, r: np.ndarray | None = None) -> np.ndarray:
        """Solid-node design velocity dX/dr, shape (N, 3, n).

        Only the y component is nonzero and it is design independent
        (the analytical coordinate derivative of doc section 5).
        """

        velocity = np.zeros((self.n_nodes, 3, self.n_design))
        velocity[:, 1, :] = self._dXy
        return velocity

    # ------------------------------------------------------------------
    # Vectorized C3D6 element kernel (production formulation)
    # ------------------------------------------------------------------

    def _quadrature_data(self, Xe: np.ndarray) -> list[dict]:
        """Per-quadrature-point arrays for all elements (experiment 01
        kernel; rejects non-positive Jacobians).  ``invA`` is the exact
        3x3 inverse via the adjugate, reused by the batched sensitivity
        products."""

        data = []
        min_jacobian = np.inf
        for Ghat, w in QUADRATURE:
            A = np.matmul(Xe.transpose(0, 2, 1), Ghat)
            j = np.linalg.det(A)
            if not np.all(np.isfinite(j)) or np.any(j <= 0.0):
                worst = (
                    float(np.nanmin(j)) if np.all(np.isfinite(j))
                    else float("nan")
                )
                raise InvalidMeshError(
                    "Invalid wedge Jacobian determinant "
                    f"(min = {worst:.3e}); the design contains inverted "
                    "or degenerate elements."
                )
            min_jacobian = min(min_jacobian, float(j.min()))
            rhs = np.broadcast_to(Ghat.T, (Xe.shape[0], 3, 6))
            G = np.transpose(
                np.linalg.solve(np.transpose(A, (0, 2, 1)), rhs), (0, 2, 1)
            )
            B = B_matrix(G)
            data.append(
                {"Ghat": Ghat, "w": w, "A": A, "j": j, "G": G, "B": B,
                 "invA": _inverse_3x3(A, j)}
            )
        self._min_jacobian_last = min_jacobian
        return data

    def _element_stiffness(self, qp, Xe: np.ndarray) -> np.ndarray:
        """Batched element stiffness matrices (Ne, 18, 18)."""

        D = self.D
        Ke = np.zeros((Xe.shape[0], 18, 18))
        for point in qp:
            DB = np.matmul(D, point["B"])                    # (Ne, 6, 18)
            Qe = np.matmul(point["B"].transpose(0, 2, 1), DB)  # (Ne,18,18)
            Ke += (point["w"] * point["j"])[:, None, None] * Qe
        return Ke

    def _assemble(self, X: np.ndarray) -> tuple[csr_matrix, float]:
        """Assemble the global (full-DOF) sparse stiffness matrix.

        Returns (K, mesh_volume); the volume uses the same quadrature
        (exact for linear wedges).  The CSR pattern is precomputed, so
        the assembly only bincounts the element stiffness values into
        the fixed slots.
        """

        with self.phases.phase("stiffness_assembly"):
            Xe = X[self.mesh.conn_rows]
            qp = self._quadrature_data(Xe)
            Ke = self._element_stiffness(qp, Xe)

            volume = 0.0
            for point in qp:
                volume += float(
                    np.sum(point["w"] * point["j"])
                )

            indices, indptr, slot, nnz = self._assembly_pattern
            data = np.bincount(
                slot, weights=Ke.ravel(), minlength=nnz
            )
            matrix = csr_matrix(
                (data, indices, indptr), shape=(self.n_dof, self.n_dof)
            )
            self.counters.stiffness_assemblies += 1
        return matrix, volume

    def _velocity_terms(self, qp, dXe: np.ndarray) -> list[dict]:
        """Per-quadrature-point derivative terms for one variable."""

        terms = []
        for point in qp:
            Adot = np.matmul(dXe.transpose(0, 2, 1), point["Ghat"])
            jdot = point["j"] * np.trace(
                np.linalg.solve(point["A"], Adot), axis1=1, axis2=2
            )
            rhs = np.matmul(
                np.transpose(Adot, (0, 2, 1)),
                np.transpose(point["G"], (0, 2, 1)),
            )
            Gdot = -np.transpose(
                np.linalg.solve(
                    np.transpose(point["A"], (0, 2, 1)), rhs
                ),
                (0, 2, 1),
            )
            terms.append(
                {"A": point["A"], "j": point["j"], "jdot": jdot,
                 "Bdot": B_matrix(Gdot), "B": point["B"], "w": point["w"]}
            )
        return terms

    def _gradient_contraction(
            self, qp, dXdp: np.ndarray, Ue: np.ndarray) -> np.ndarray:
        """Analytical gradient via the contraction method (production
        ``src/sensitivity/compliance.py`` formulation) for all cases.

        ``Ue`` holds the baseline element displacements (Ne, 18, C).
        Returns the (unnormalized) per-case gradients, (n, C).
        """

        D = self.D
        eps = [
            np.matmul(point["B"], Ue) for point in qp
        ]
        sig = [np.matmul(D, e) for e in eps]

        gradient = np.zeros((self.n_design, self.n_cases))
        for ell in range(self.n_design):
            dXe = dXdp[self.mesh.conn_rows][:, :, :, ell]
            terms = self._velocity_terms(qp, dXe)
            for index, term in enumerate(terms):
                eps_dot = np.matmul(term["Bdot"], Ue)
                inner = (
                    2.0 * term["j"][:, None]
                    * np.sum(eps_dot * sig[index], axis=1)
                    + term["jdot"][:, None]
                    * np.sum(eps[index] * sig[index], axis=1)
                )
                gradient[ell, :] -= term["w"] * inner.sum(axis=0)
            self.counters.derivative_passes += 1
        return gradient

    def _sensitivity_products(
            self, qp, dXdp: np.ndarray, Ue: np.ndarray) -> np.ndarray:
        """Q = [K_1 u_c, ..., K_n u_c] for every load case.

        ``Ue`` holds the baseline element displacements (Ne, 18, C);
        the result has shape (n_free, n, C).  Element contributions
        ``q_e_l = dK_e/dp_l @ u_e`` are formed without materializing
        the 18x18 derivative matrices (doc section 6), using
        ``dK = w (j (R + R^T) + jdot Q)`` with ``R = Bdot^T D B``.
        """

        D = self.D
        n_cases = Ue.shape[2]
        Q = np.zeros((self.n_free, self.n_design, n_cases))

        for ell in range(self.n_design):
            dXe = dXdp[self.mesh.conn_rows][:, :, :, ell]
            terms = self._velocity_terms(qp, dXe)
            q_e = np.zeros((Ue.shape[0], 18, n_cases))
            for term in terms:
                Bd = np.matmul(term["B"], Ue)
                Bdotd = np.matmul(term["Bdot"], Ue)
                DBd = np.matmul(D, Bd)
                DBdotd = np.matmul(D, Bdotd)
                BT = term["B"].transpose(0, 2, 1)
                BdotT = term["Bdot"].transpose(0, 2, 1)
                q_e += term["w"] * (
                    term["j"][:, None, None] * (
                        np.matmul(BdotT, DBd)
                        + np.matmul(BT, DBdotd)
                    )
                    + term["jdot"][:, None, None]
                    * np.matmul(BT, DBd)
                )
            # Scatter per case; homogeneous prescribed displacements
            # make the free-restriction of the product exact.
            for c in range(n_cases):
                q_full = np.zeros(self.n_dof)
                np.add.at(
                    q_full, self._element_index, q_e[:, :, c].ravel()
                )
                Q[:, ell, c] = q_full[self.free_dofs]
            self.counters.derivative_passes += 1

        return Q

    def _sensitivity_products_chunked(
            self, qp, dXdp: np.ndarray, Ue: np.ndarray) -> np.ndarray:
        """Q = [K_1 u_c, ..., K_n u_c] for every load case, batched over
        design variables.

        Identical formulation to ``_sensitivity_products`` (the
        per-variable reference implementation), with the variable axis
        folded into the matrix rows of batched GEMMs and the scatter
        performed through the precomputed DOF map.  Equivalence is
        verified in the setup stage.
        """

        D = self.D
        Ne = Ue.shape[0]
        C = Ue.shape[2]
        n = self.n_design
        chunk = self._products_chunk
        Q = np.zeros((self.n_free, n, C))

        for l0 in range(0, n, chunk):
            L = min(chunk, n - l0)
            # dXe_all[e, a, c, l] -> X[e, l, c, a] folded to (Ne, L*3, 6)
            dXe_all = dXdp[self.mesh.conn_rows][:, :, :, l0:l0 + L]
            X = np.ascontiguousarray(
                dXe_all.transpose(0, 3, 2, 1)
            ).reshape(Ne, L * 3, 6)

            # Element contributions accumulated over the quadrature
            # points (the per-variable reference sums over qp as well).
            q_e = np.zeros((Ne, L, 18, C))

            for point in qp:
                B = point["B"]
                j = point["j"]
                w = point["w"]
                invA = point["invA"]

                # Adot[e, l, c, d] (rows (l, c) folded).
                Adot = np.matmul(X, point["Ghat"])          # (Ne, L*3, 3)
                Adot4 = Adot.reshape(Ne, L, 3, 3)           # [e, l, c, d]
                # jdot = j * trace(invA @ Adot), summed per (e, l).
                jdot = j[:, None] * np.einsum(
                    "eck,elkc->el", invA, Adot4, optimize=True
                )                                            # (Ne, L)

                # rhs[e, l, c, b] = sum_k Adot[e, l, k, c] G[e, b, k]
                # with (l, c) folded into rows: A2[e, (l, c), k].
                A2 = np.ascontiguousarray(
                    Adot4.transpose(0, 1, 3, 2)
                ).reshape(Ne, L * 3, 3)
                rhs = np.matmul(
                    A2, np.ascontiguousarray(
                        np.transpose(point["G"], (0, 2, 1))
                    )
                ).reshape(Ne, L, 3, 6)                       # (Ne, L, 3, 6)

                # solved = A^{-T} rhs with (l, b) folded into columns:
                # solved_f[e, c, l*6+b] = sum_k invA[e, k, c] rhs[e, l, k, b]
                rhs_folded = np.ascontiguousarray(
                    rhs.transpose(0, 2, 1, 3)
                ).reshape(Ne, 3, L * 6)
                solved_f = np.matmul(
                    np.ascontiguousarray(np.transpose(invA, (0, 2, 1))),
                    rhs_folded,
                )                                            # (Ne, 3, L*6)
                # Gdot[e, l, a, b] = -solved[e, l, b, a]
                Gdot = -np.transpose(
                    solved_f.reshape(Ne, 3, L, 6), (0, 2, 3, 1)
                )                                            # (Ne, L, 6, 3)
                Bdot = B_matrix(
                    np.ascontiguousarray(Gdot.reshape(-1, 6, 3))
                ).reshape(Ne, L, 6, 18)

                # Baseline strains/stress (per case).
                eps = np.matmul(B, Ue)                       # (Ne, 6, C)
                sig = np.matmul(D, eps)                      # (Ne, 6, C)
                BT = np.ascontiguousarray(B.transpose(0, 2, 1))
                BD = np.matmul(BT, D)                        # (Ne, 18, 6)
                BTsig = np.matmul(BT, sig)                   # (Ne, 18, C)

                # eps_dot = Bdot @ Ue with (l) folded into rows.
                eps_dot = np.matmul(
                    Bdot.reshape(Ne, L * 6, 18), Ue
                ).reshape(Ne, L, 6, C)                       # (Ne, L, 6, C)

                # term2 = B^T (D eps_dot) = (B^T D) @ eps_dot with
                # (l, c) folded into columns.
                E = np.ascontiguousarray(
                    eps_dot.transpose(0, 1, 3, 2)
                ).reshape(Ne, L * C, 6)
                term2 = np.matmul(
                    E, np.ascontiguousarray(BD.transpose(0, 2, 1))
                ).reshape(Ne, L, C, 18).transpose(0, 1, 3, 2)  # (Ne,L,18,C)

                # term1 = Bdot^T sig with (l) folded into rows.
                BdotT = np.ascontiguousarray(
                    Bdot.transpose(0, 1, 3, 2)
                ).reshape(Ne, L * 18, 6)
                term1 = np.matmul(BdotT, sig).reshape(Ne, L, 18, C)

                q_e += w * (
                    j[:, None, None, None] * (term1 + term2)
                    + jdot[:, :, None, None] * BTsig[:, None, :, :]
                )                                            # (Ne, L, 18, C)

            q_flat = np.ascontiguousarray(
                q_e.transpose(0, 2, 1, 3)
            ).reshape(Ne * 18, L * C)
            scattered = self._scatter @ q_flat           # (n_dof, L*C)
            Q[:, l0:l0 + L, :] = scattered.reshape(
                self.n_dof, L, C
            )[self.free_dofs]

            self.counters.derivative_passes += L

        return Q

    def stiffness_derivatives(
            self, r: np.ndarray, variables: list[int]) -> dict[int, object]:
        """Assemble sparse dK/dr_i for the given variables (doc §8.3).

        Used only by the finite-difference verification of individual
        K_i actions; production runs never materialize K_i.
        """

        entry = self._entry(r)
        self._ensure_quadrature(entry)
        X = entry.X
        qp = entry.qp
        dXdp = self.design_velocity(r)
        D = self.D
        indices, indptr, slot, nnz = self._assembly_pattern

        out: dict[int, object] = {}
        for ell in variables:
            dXe = dXdp[self.mesh.conn_rows][:, :, :, ell]
            terms = self._velocity_terms(qp, dXe)
            dKe = np.zeros((X[self.mesh.conn_rows].shape[0], 18, 18))
            for term in terms:
                DB = np.matmul(D, term["B"])
                Qe = np.matmul(term["B"].transpose(0, 2, 1), DB)
                R = np.matmul(term["Bdot"].transpose(0, 2, 1), DB)
                dKe += term["w"] * (
                    term["j"][:, None, None] * (R + np.transpose(R, (0, 2, 1)))
                    + term["jdot"][:, None, None] * Qe
                )
            data = np.bincount(
                slot, weights=dKe.ravel(), minlength=nnz
            )
            out[ell] = csr_matrix(
                (data, indices, indptr), shape=(self.n_dof, self.n_dof)
            )
        return out

    # ------------------------------------------------------------------
    # Evaluation entry point
    # ------------------------------------------------------------------

    def evaluate(
            self,
            r,
            products: bool = False,
            linesearch: bool = False) -> AnalysisResult:
        """Evaluate one design vector.

        ``products`` computes ``Q`` and the normalized gradient
        ``g = -sum_c w_c Q_c^T u_c / J0``.  ``linesearch`` marks the
        evaluation as a line-search trial for the solve counters.
        """

        r = np.asarray(r, dtype=float).reshape(-1)
        self.param.check_bounds(r, tolerance=1e-9)
        key = tuple(np.round(r, 12))

        entry = self._cache.get(key)
        if entry is None:
            entry = self._compute_base(r, key, linesearch)
        else:
            self.counters.cache_hits += 1

        if products and entry.Q is None:
            self._compute_products(entry, r)
        elif products and entry.gradient is None:
            # Q cached but gradient dropped: recover g = -sum w Q^T u/J0.
            u_free = entry.u_full[self.free_dofs, :]
            contraction = np.einsum(
                "kic,kc->ic", entry.Q, u_free, optimize=True
            )
            entry.gradient = -(
                contraction @ self.case_weights
            ) / self.J0

        J0 = getattr(self, "J0", None)
        if J0 is None:
            # First evaluation (the J0 reference itself): the physical
            # objective is reported; F is exact once J0 is set.
            J0 = float(entry.compliance)

        return AnalysisResult(
            design_variables=r.copy(),
            r=r.copy(),
            stiffness_matrix=entry.K_free,
            displacements=entry.u_full[self.free_dofs, :].copy(),
            displacements_full=entry.u_full.copy(),
            compliance=float(entry.compliance),
            compliance_cases=entry.compliance_cases.copy(),
            normalized_objective=float(entry.compliance) / J0,
            gradient=None if entry.gradient is None else entry.gradient.copy(),
            stiffness_sensitivity_products=(
                None if entry.Q is None else entry.Q.copy()
            ),
            strain_energy_cases=entry.strain_energy_cases.copy(),
            residual_relative_cases=entry.residual_cases.copy(),
            node_coordinates=entry.X.copy(),
            mesh_volume=float(entry.mesh_volume),
            min_jacobian=float(entry.min_jacobian),
            fixed_dofs=self.fixed_dofs,
            free_dofs=self.free_dofs,
            node_ids=self.mesh.node_ids,
        )

    def stiffness(self, r) -> csr_matrix:
        """The reduced stiffness matrix of one design (materialized)."""

        entry = self._entry(r)
        self._ensure_stiffness(entry)
        return entry.K_free

    def factorization(self, r):
        """The reused sparse direct factorization of one design."""

        entry = self._entry(r)
        if entry.factor is None:
            self._ensure_stiffness(entry)
            with self.phases.phase("factorization"):
                entry.factor = splu(entry.K_free.tocsc())
                self.counters.stiffness_factorizations += 1
            self._touch_heavy(entry.key)
        return entry.factor

    def solve_reduced(
            self,
            r,
            rhs: np.ndarray,
            purpose: str = "hessian") -> np.ndarray:
        """Solve K x = rhs (reduced system) with the reused factorization.

        ``rhs`` may be a vector or a matrix of columns; one batched
        direct solve is performed per call.  ``purpose`` selects the
        counter bucket: ``"state"``, ``"linesearch"`` or ``"hessian"``.
        """

        rhs = np.asarray(rhs, dtype=float)
        single = rhs.ndim == 1
        if single:
            rhs = rhs[:, None]
        factor = self.factorization(r)
        with self.phases.phase("state_solves" if purpose != "hessian"
                               else "hessian_solves"):
            solution = factor.solve(rhs)
        columns = rhs.shape[1]
        if purpose == "hessian":
            self.counters.hessian_solve_calls += 1
            self.counters.hessian_solve_columns += columns
        else:
            self.counters.state_solve_calls += 1
            self.counters.state_solve_columns += columns
            if purpose == "linesearch":
                self.counters.linesearch_solve_calls += 1
                self.counters.linesearch_solve_columns += columns
        return solution[:, 0] if single else solution

    def reactions(self, r) -> tuple[np.ndarray, np.ndarray]:
        """Reaction forces at the constrained nodes per load case.

        Returns (reactions (n_fixed_nodes, 3, C), fixed node rows).
        """

        result = self.evaluate(r)
        K_full = self._assemble(result.node_coordinates)[0]
        residual = (
            K_full @ result.displacements_full
            - self.f_full
        )
        rows = self.fixed_dofs // 3
        return residual.reshape(-1, 3)[rows], np.unique(rows)

    def contraction_gradient(self, r) -> np.ndarray:
        """Analytical gradient via the contraction method (all cases,
        weighted, normalized).  Kept separate from the Q-based gradient
        for independent verification (experiment 01 pattern)."""

        r = np.asarray(r, dtype=float).reshape(-1)
        entry = self._entry(r)
        self._ensure_quadrature(entry)
        Ue = entry.u_full[self.element_dofs]
        raw = self._gradient_contraction(
            entry.qp, self.design_velocity(r), Ue
        )
        return (self.case_weights @ raw.T) / self.J0

    # ------------------------------------------------------------------
    # Hessian operands (doc section 6)
    # ------------------------------------------------------------------

    def explicit_hessian(self, r) -> dict:
        """Assemble H = 2 sum_c w_c Q_c^T K^-1 Q_c / J0 explicitly.

        ``Z = K^-1 [Q_1, ..., Q_C]`` is solved as one batched direct
        call (hessian-purpose counters).
        """

        with self.phases.phase("hessian_assembly"):
            result = self.evaluate(r, products=True)
            Q = result.stiffness_sensitivity_products
            n = self.n_design
            n_free = self.n_free
            block = np.zeros((n_free, n * self.n_cases))
            for c in range(self.n_cases):
                block[:, c * n:(c + 1) * n] = Q[:, :, c]
            Z = self.solve_reduced(r, block, purpose="hessian")
            H = np.zeros((n, n))
            for c in range(self.n_cases):
                Zc = Z[:, c * n:(c + 1) * n]
                H += (
                    2.0 * self.case_weights[c]
                    * (Q[:, :, c].T @ Zc)
                )
            H /= self.J0
            H = 0.5 * (H + H.T)
        return {
            "H": H,
            "Q": Q,
            "Z": Z,
            "gradient": result.gradient,
            "compliance": result.compliance,
            "lambda_available": True,
        }

    def matrix_free_operator(self, r, regularization: float):
        """A(v) = 2 sum_c w_c Q_c^T K^-1 (Q_c v) / J0 + lambda v.

        The regularization is a mutable attribute so the trace can be
        estimated with lambda = 0 before the final operator is fixed
        (doc section 6).
        """

        result = self.evaluate(r, products=True)
        Q = result.stiffness_sensitivity_products
        weights = self.case_weights
        J0 = self.J0
        model = self

        class _Operator:
            def __init__(self):
                self.regularization = float(regularization)
                self.matvec_count = 0
                self.inner_rhs_calls = 0
                self.inner_rhs_columns = 0

            def matvec(self, v: np.ndarray) -> np.ndarray:
                v = np.asarray(v, dtype=float)
                self.matvec_count += 1
                columns = []
                for c in range(model.n_cases):
                    columns.append(Q[:, :, c] @ v)
                block = np.column_stack(columns)
                self.inner_rhs_calls += 1
                self.inner_rhs_columns += block.shape[1]
                z = model.solve_reduced(r, block, purpose="hessian")
                out = np.zeros_like(v)
                for c in range(model.n_cases):
                    out += (
                        2.0 * weights[c]
                        * (Q[:, :, c].T @ z[:, c])
                    )
                return out / J0 + self.regularization * v

        return _Operator(), Q, result

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _entry(self, r) -> _CachedEval:
        r = np.asarray(r, dtype=float).reshape(-1)
        self.param.check_bounds(r, tolerance=1e-9)
        key = tuple(np.round(r, 12))
        entry = self._cache.get(key)
        if entry is None:
            entry = self._compute_base(r, key, False)
        else:
            self.counters.cache_hits += 1
        return entry

    def _compute_base(
            self,
            r: np.ndarray,
            key: tuple,
            linesearch: bool) -> _CachedEval:
        started = time.perf_counter()

        with self.phases.phase("mesh_morph"):
            X = self.solid_coordinates(r)

        K_full, volume = self._assemble(X)
        K_free = K_full[self.free_dofs][:, self.free_dofs].tocsr()

        entry = _CachedEval(
            key=key,
            X=X,
            u_full=np.zeros((self.n_dof, self.n_cases)),
            compliance=0.0,
            compliance_cases=np.zeros(self.n_cases),
            strain_energy_cases=np.zeros(self.n_cases),
            residual_cases=np.full(self.n_cases, np.inf),
            mesh_volume=volume,
            min_jacobian=float(getattr(self, "_min_jacobian_last", np.nan)),
            K_free=K_free,
        )
        self._cache[key] = entry

        with self.phases.phase("factorization"):
            entry.factor = splu(K_free.tocsc())
            self.counters.stiffness_factorizations += 1
        self._touch_heavy(key)

        purpose = "linesearch" if linesearch else "state"
        with self.phases.phase("state_solves"):
            u_free = entry.factor.solve(self.f_free)
        self.counters.state_solve_calls += 1
        self.counters.state_solve_columns += self.n_cases
        if linesearch:
            self.counters.linesearch_solve_calls += 1
            self.counters.linesearch_solve_columns += self.n_cases

        entry.u_full[self.free_dofs, :] = u_free

        entry.compliance_cases = np.einsum(
            "kc,kc->c", self.f_free, u_free
        )
        entry.compliance = float(
            self.case_weights @ entry.compliance_cases
        )
        for c in range(self.n_cases):
            residual = K_free @ u_free[:, c] - self.f_free[:, c]
            norm_f = float(np.linalg.norm(self.f_free[:, c]))
            entry.residual_cases[c] = (
                float(np.linalg.norm(residual)) / norm_f if norm_f else 0.0
            )
            entry.strain_energy_cases[c] = 0.5 * float(
                u_free[:, c] @ (K_free @ u_free[:, c])
            )

        self.counters.evaluations += 1
        entry.seconds = time.perf_counter() - started
        return entry

    def _compute_products(self, entry: _CachedEval, r: np.ndarray) -> None:
        with self.phases.phase("gradient_q"):
            self._ensure_quadrature(entry)
            Ue = entry.u_full[self.element_dofs]
            Q = self._sensitivity_products_chunked(
                entry.qp, self.design_velocity(r), Ue
            )
            entry.Q = Q
            # Doc section 6: g = -sum_c w_c Q_c^T u_c / J0.
            u_free = entry.u_full[self.free_dofs, :]
            contraction = np.einsum("kic,kc->ic", Q, u_free, optimize=True)
            entry.gradient = -(
                contraction @ self.case_weights
            ) / self.J0
        self._touch_heavy(entry.key)

    def _ensure_stiffness(self, entry: _CachedEval) -> None:
        if entry.K_free is None:
            K_full, _ = self._assemble(entry.X)
            entry.K_free = (
                K_full[self.free_dofs][:, self.free_dofs].tocsr()
            )
            self._touch_heavy(entry.key)

    def _ensure_quadrature(self, entry: _CachedEval) -> None:
        if entry.qp is None:
            entry.qp = self._quadrature_data(
                entry.X[self.mesh.conn_rows]
            )
            self._touch_heavy(entry.key)

    def _touch_heavy(self, key: tuple) -> None:
        """Keep heavy cached data only for the most recent designs."""

        if key in self._heavy_keys:
            self._heavy_keys.remove(key)
        self._heavy_keys.append(key)
        while len(self._heavy_keys) > self.HEAVY_CACHE_SIZE:
            evicted = self._cache.get(self._heavy_keys.pop(0))
            if evicted is not None:
                evicted.factor = None
                evicted.Q = None
                evicted.qp = None
                evicted.K_free = None

    def stats(self) -> dict[str, int]:
        return self.counters.as_dict()

    def phase_times(self) -> dict[str, float]:
        return self.phases.as_dict()

    def reset_stats(self) -> None:
        self.counters = ModelCounters()
        self.phases = _PhaseAccumulator()
        # Preserve J0; drop nothing else (cache stays valid).

    def cache_size(self) -> int:
        return len(self._cache)


class _PhaseAccumulator:
    """Disjoint wall-time accounting per phase (doc section 11)."""

    def __init__(self):
        self.times: dict[str, float] = {}

    @contextmanager
    def phase(self, key: str):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.times[key] = self.times.get(key, 0.0) + (
                time.perf_counter() - started
            )

    def as_dict(self) -> dict[str, float]:
        return {key: float(value) for key, value in self.times.items()}
