"""Fixed-topology multi-load plate evaluation model for experiment 03.

The counterpart of experiment 02's ``FixedMeshTaperedBeam``: one design
vector ``r`` (m_x*m_y linked thickness coefficients) evaluated on the
deterministic reference wedge mesh *without remeshing*.  Node
coordinates are regenerated from the differentiable thickness map
``(s, t, zeta) -> (L*s, W*t, zeta*h(s,t))``; the C3D6 stiffness is
assembled with the production element kernel
(``src/sensitivity/c3d6.py``) and the reduced system is solved with a
sparse direct factorization reused for every right-hand side.

Three independent load cases share the stiffness: ``K`` is factored
once per design and all state vectors ``u_c`` are solved together.
The objective is the weighted compliance ``J = sum_c w_c f_c^T u_c``
with the normalized form ``F = J / J0``.

The sensitivity products ``Q_c[:, k] = (dK/dr_k) u_c`` (free DOFs) are
accumulated without retaining global ``K_k`` (doc section 5).  Because
the design velocity is purely through-thickness and the tensor-product
B-spline support is local (at most 4x4 basis functions per node), the
products are computed in variable chunks restricted to the elements in
the chunk's support (doc section 5: "exploit this rather than looping
over every global design index for every element").  The formulation
is identical to the full-loop reference implementation; equivalence is
verified in the verification stage.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import splu

from parameterization import PlateParameterization
from reference_mesh import ReferenceMesh
from src.sensitivity.c3d6 import QUADRATURE, B_matrix, isotropic_D


class InvalidMeshError(RuntimeError):
    """Raised when a design produces invalid (inverted) elements."""


def _inverse_3x3(A: np.ndarray, det: np.ndarray) -> np.ndarray:
    """Exact batched 3x3 inverse via the adjugate."""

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
    """Canonical CSR pattern of a fixed COO structure (see exp02)."""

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

    n_entries = element_index.size
    entries = np.arange(n_entries, dtype=np.int64)
    indices, indptr, slot, nnz = _build_csr_pattern(
        element_index, entries, n
    )
    data = np.bincount(slot, weights=np.ones(n_entries), minlength=nnz)
    return csr_matrix((data, indices, indptr), shape=(n, n_entries))


@dataclass
class ModelCounters:
    """Operation counts for fair cost reporting (doc section 11)."""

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

    design_variables: np.ndarray
    r: np.ndarray
    stiffness_matrix: csr_matrix | None
    displacements: np.ndarray                 # (n_free, C)
    displacements_full: np.ndarray            # (n_dof, C)
    compliance: float
    compliance_cases: np.ndarray              # (C,)
    normalized_objective: float
    gradient: np.ndarray | None
    stiffness_sensitivity_products: np.ndarray | None   # (n_free, n, C)
    strain_energy_cases: np.ndarray
    residual_relative_cases: np.ndarray
    node_coordinates: np.ndarray
    mesh_volume: float
    min_jacobian: float
    max_displacement: float
    fixed_dofs: np.ndarray
    free_dofs: np.ndarray
    node_ids: np.ndarray


@dataclass
class _CachedEval:
    key: tuple[float, ...]
    X: np.ndarray
    u_full: np.ndarray
    compliance: float
    compliance_cases: np.ndarray
    strain_energy_cases: np.ndarray
    residual_cases: np.ndarray
    mesh_volume: float
    min_jacobian: float
    max_displacement: float
    gradient: np.ndarray | None = None
    Q: np.ndarray | None = None
    seconds: float | None = None
    K_free: csr_matrix | None = None
    factor: object | None = None
    qp: list | None = None


class FixedMeshPlate:
    """Fixed-topology, fixed-UV evaluation model of the plate."""

    HEAVY_CACHE_SIZE = 3

    def __init__(
            self,
            parameterization: PlateParameterization,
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

        self.n_design = parameterization.n
        self.n_nodes = mesh.n_nodes
        self.n_dof = 3 * self.n_nodes

        self.D = isotropic_D(
            youngs_modulus=youngs_modulus, poissons_ratio=poissons_ratio
        )

        # Clamp translations 1, 2, 3 on the x = 0 face.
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

        # Design-independent geometry data: fixed x, y and zeta, and the
        # tensor-product basis at the node (s, t) positions.
        self._x_nodes = mesh.length * mesh.node_s
        self._y_nodes = mesh.width * mesh.node_t
        self._zeta_nodes = mesh.node_zeta.copy()
        self._B_nodes = parameterization.tensor_basis(
            mesh.node_s, mesh.node_t
        )                                              # (N, n)
        # Design velocity (r-independent): dX[:, 2, k] = zeta*h0*N_k.
        self._dXz = self._zeta_nodes[:, None] * parameterization.h0 \
            * self._B_nodes                          # (N, n)

        # External force vectors per load case, (n_dof, C), applied on
        # the top-plane patch nodes (z DOF, fixed values).
        self.f_full = np.zeros((self.n_dof, self.n_cases))
        for c, case in enumerate(load_cases):
            index = next(
                i for i, patch in enumerate(mesh.patches)
                if patch.name == str(case["name"])
            )
            rows = mesh.patch_rows[index][0]
            weights = mesh.patch_weights[index][0]
            self.f_full[3 * rows + 2, c] = weights
        self.f_free = self.f_full[self.free_dofs, :]

        # Element scatter indices (design independent).
        self.element_dofs = (
            3 * mesh.conn_rows[:, :, None] + np.arange(3)
        ).reshape(mesh.conn_rows.shape[0], 18)
        self._coo_rows = np.repeat(self.element_dofs, 18, axis=1).ravel()
        self._coo_cols = np.tile(self.element_dofs, (1, 18)).ravel()
        self._element_index = self.element_dofs.ravel()

        # Fixed sparsity pattern of the stiffness assembly.
        self._assembly_pattern = _build_csr_pattern(
            self._coo_rows, self._coo_cols, self.n_dof
        )
        self._scatter = _build_scatter(self._element_index, self.n_dof)

        # Local-support chunking of the sensitivity products (doc
        # section 5): consecutive variable chunks (row-major) restricted
        # to the elements in the union of the chunk's supports.
        self._build_support_chunks()

        self._cache: dict[tuple[float, ...], _CachedEval] = {}
        self._heavy_keys: list[tuple[float, ...]] = []
        self.counters = ModelCounters()
        self.phases = _PhaseAccumulator()

        # J0: weighted FEA compliance at r = ones on this fixed mesh
        # (r = ones gives h = h0 for any m).
        base = self.evaluate(np.ones(self.n_design))
        self.J0 = float(base.compliance)
        self.J0_cases = np.asarray(base.compliance_cases).copy()
        self.reset_stats()

    # ------------------------------------------------------------------
    # Local support structure (doc section 5)
    # ------------------------------------------------------------------

    def _build_support_chunks(self) -> None:
        """Precompute per-chunk element subsets and scatter matrices.

        The active design variables of a mesh cell are the tensor
        basis functions nonzero on it (<= 4x4 in knot-span-aligned
        meshes, up to 5x5 when a cell straddles a knot).  The per-node
        nonzero pattern is read from ``_B_nodes`` (the exact basis), so
        the support data is exact by construction.
        """

        param = self.param
        mesh = self.mesh
        n = self.n_design
        Ne = mesh.n_elements
        nx, ny = mesh.nx, mesh.ny
        n_per_plane = (nx + 1) * (ny + 1)

        # Nonzero basis pattern per (s, t) grid node (exact, read from
        # the node basis; zeta planes share the same (s, t) pattern).
        reshaped = self._B_nodes.reshape(
            mesh.n_z + 1, ny + 1, nx + 1, n
        )
        pattern = (reshaped > 0).any(axis=0).transpose(1, 0, 2)
        # pattern[i, j, k] = True iff N_k is nonzero at grid node (i, j).

        # Active set per element: union over its 6 nodes' patterns.
        plane_row = mesh.conn_rows % n_per_plane
        node_i = plane_row % (nx + 1)
        node_j = plane_row // (nx + 1)
        element_pattern = pattern[node_i, node_j].any(axis=1)  # (Ne, n)

        # Per variable: active elements.
        self._variable_elements = [
            np.flatnonzero(element_pattern[:, k]) for k in range(n)
        ]

        # Chunk size: row-major groups capped by a memory budget.
        bytes_per_pair = 6 * 18 * 8
        chunk_cap = int(max(1, 250_000_000 // (Ne * bytes_per_pair)))
        chunk = min(n, max(1, min(param.m_y, chunk_cap)))
        self._products_chunk = chunk
        self._chunks = []
        for l0 in range(0, n, chunk):
            L = min(chunk, n - l0)
            if L < n:
                subset = np.unique(np.concatenate(
                    [self._variable_elements[k]
                     for k in range(l0, l0 + L)]
                ))
            else:
                subset = np.arange(Ne)
            scatter = _build_scatter(
                self._element_index.reshape(Ne, 18)[subset].ravel(),
                self.n_dof,
            )
            self._chunks.append({
                "l0": l0, "L": L, "subset": subset, "scatter": scatter,
            })

    # ------------------------------------------------------------------
    # Geometry regeneration (fixed UV, fixed topology)
    # ------------------------------------------------------------------

    def solid_coordinates(self, r: np.ndarray) -> np.ndarray:
        """Solid node coordinates ``(L s, W t, zeta*h(s,t))``."""

        r = np.asarray(r, dtype=float)
        z = self._zeta_nodes * self.h0 * (
            self._B_nodes @ r
        )
        return np.column_stack((self._x_nodes, self._y_nodes, z))

    def thickness_field(self, r: np.ndarray) -> np.ndarray:
        """Nodal thickness h(s,t) = h0 * (B @ r), (N,)."""

        return self.h0 * (self._B_nodes @ np.asarray(r, dtype=float))

    def design_velocity(self, r: np.ndarray | None = None) -> np.ndarray:
        """Solid-node design velocity dX/dr, shape (N, 3, n).

        Only the z component is nonzero: (0, 0, zeta*h0*N_k).
        """

        velocity = np.zeros((self.n_nodes, 3, self.n_design))
        velocity[:, 2, :] = self._dXz
        return velocity

    @property
    def h0(self) -> float:
        return self.param.h0

    # ------------------------------------------------------------------
    # Vectorized C3D6 element kernel (production formulation)
    # ------------------------------------------------------------------

    def _quadrature_data(self, Xe: np.ndarray) -> list[dict]:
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
        D = self.D
        Ke = np.zeros((Xe.shape[0], 18, 18))
        for point in qp:
            DB = np.matmul(D, point["B"])
            Qe = np.matmul(point["B"].transpose(0, 2, 1), DB)
            Ke += (point["w"] * point["j"])[:, None, None] * Qe
        return Ke

    def _assemble(self, X: np.ndarray) -> tuple[csr_matrix, float]:
        with self.phases.phase("stiffness_assembly"):
            Xe = X[self.mesh.conn_rows]
            qp = self._quadrature_data(Xe)
            Ke = self._element_stiffness(qp, Xe)
            volume = 0.0
            for point in qp:
                volume += float(np.sum(point["w"] * point["j"]))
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
        """Per-variable reference gradient (all cases), (n, C)."""

        D = self.D
        eps = [np.matmul(point["B"], Ue) for point in qp]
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
        """Reference products: per-variable loop over all elements."""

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
                BT = np.ascontiguousarray(term["B"].transpose(0, 2, 1))
                BdotT = np.ascontiguousarray(
                    term["Bdot"].transpose(0, 2, 1)
                )
                q_e += term["w"] * (
                    term["j"][:, None, None] * (
                        np.matmul(BdotT, DBd) + np.matmul(BT, DBdotd)
                    )
                    + term["jdot"][:, None, None]
                    * np.matmul(BT, DBd)
                )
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
        """Local-support chunked products (doc section 5).

        Identical formulation to ``_sensitivity_products``, batched
        over design-variable chunks and restricted to the elements in
        each chunk's support union.  The design velocity has only the z
        component ``dXz[e, a, k] = zeta_a * h0 * N_k(s_a, t_a)``, so the
        folded velocity matrix X[e, l*3+2, a] is built directly.
        """

        D = self.D
        C = Ue.shape[2]
        n = self.n_design
        Q = np.zeros((self.n_free, n, C))
        conn = self.mesh.conn_rows

        for chunk in self._chunks:
            l0, L, subset, scatter = (
                chunk["l0"], chunk["L"], chunk["subset"],
                chunk["scatter"],
            )
            Ne_sub = subset.size
            # Folded velocity X[e, l*3+2, a] = zeta_a*h0*N_k(node).
            dXz_sub = self._dXz[conn[subset]][:, :, l0:l0 + L]
            X = np.zeros((Ne_sub, L * 3, 6))
            X[:, np.arange(L) * 3 + 2, :] = np.transpose(dXz_sub, (0, 2, 1))
            Ue_sub = Ue[subset]
            q_accum = np.zeros((Ne_sub, L, 18, C))

            for point in qp:
                B = point["B"][subset]
                j = point["j"][subset]
                w = point["w"]
                invA = point["invA"][subset]
                G = point["G"][subset]
                Ghat = point["Ghat"]

                Adot = np.matmul(X, Ghat).reshape(Ne_sub, L, 3, 3)
                jdot = j[:, None] * np.einsum(
                    "eck,elkc->el", invA, Adot, optimize=True
                )
                A2 = np.ascontiguousarray(
                    Adot.transpose(0, 1, 3, 2)
                ).reshape(Ne_sub, L * 3, 3)
                rhs = np.matmul(
                    A2, np.ascontiguousarray(
                        np.transpose(G, (0, 2, 1))
                    )
                ).reshape(Ne_sub, L, 3, 6)
                rhs_folded = np.ascontiguousarray(
                    rhs.transpose(0, 2, 1, 3)
                ).reshape(Ne_sub, 3, L * 6)
                solved_f = np.matmul(
                    np.ascontiguousarray(np.transpose(invA, (0, 2, 1))),
                    rhs_folded,
                )
                Gdot = -np.transpose(
                    solved_f.reshape(Ne_sub, 3, L, 6), (0, 2, 3, 1)
                )
                Bdot = B_matrix(
                    np.ascontiguousarray(Gdot.reshape(-1, 6, 3))
                ).reshape(Ne_sub, L, 6, 18)

                eps = np.matmul(B, Ue_sub)
                sig = np.matmul(D, eps)
                BT = np.ascontiguousarray(B.transpose(0, 2, 1))
                BD = np.matmul(BT, D)
                BTsig = np.matmul(BT, sig)

                eps_dot = np.matmul(
                    Bdot.reshape(Ne_sub, L * 6, 18), Ue_sub
                ).reshape(Ne_sub, L, 6, C)

                E = np.ascontiguousarray(
                    eps_dot.transpose(0, 1, 3, 2)
                ).reshape(Ne_sub, L * C, 6)
                term2 = np.matmul(
                    E, np.ascontiguousarray(BD.transpose(0, 2, 1))
                ).reshape(Ne_sub, L, C, 18).transpose(0, 1, 3, 2)

                BdotT = np.ascontiguousarray(
                    Bdot.transpose(0, 1, 3, 2)
                ).reshape(Ne_sub, L * 18, 6)
                term1 = np.matmul(BdotT, sig).reshape(Ne_sub, L, 18, C)

                q_accum += w * (
                    j[:, None, None, None] * (term1 + term2)
                    + jdot[:, :, None, None] * BTsig[:, None, :, :]
                )

            q_flat = np.ascontiguousarray(
                q_accum.transpose(0, 2, 1, 3)
            ).reshape(Ne_sub * 18, L * C)
            scattered = scatter @ q_flat               # (n_dof, L*C)
            Q[:, l0:l0 + L, :] += scattered.reshape(
                self.n_dof, L, C
            )[self.free_dofs]
            self.counters.derivative_passes += L

        return Q

    # ------------------------------------------------------------------
    # Evaluation entry point
    # ------------------------------------------------------------------

    def evaluate(
            self,
            r,
            products: bool = False,
            linesearch: bool = False) -> AnalysisResult:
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
            u_free = entry.u_full[self.free_dofs, :]
            contraction = np.einsum(
                "kic,kc->ic", entry.Q, u_free, optimize=True
            )
            entry.gradient = -(
                contraction @ self.case_weights
            ) / self.J0

        J0 = getattr(self, "J0", None)
        if J0 is None:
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
            gradient=None if entry.gradient is None
            else entry.gradient.copy(),
            stiffness_sensitivity_products=(
                None if entry.Q is None else entry.Q.copy()
            ),
            strain_energy_cases=entry.strain_energy_cases.copy(),
            residual_relative_cases=entry.residual_cases.copy(),
            node_coordinates=entry.X.copy(),
            mesh_volume=float(entry.mesh_volume),
            min_jacobian=float(entry.min_jacobian),
            max_displacement=float(entry.max_displacement),
            fixed_dofs=self.fixed_dofs,
            free_dofs=self.free_dofs,
            node_ids=self.mesh.node_ids,
        )

    def stiffness(self, r) -> csr_matrix:
        entry = self._entry(r)
        self._ensure_stiffness(entry)
        return entry.K_free

    def factorization(self, r):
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
        """Reaction forces at the clamped nodes per load case.

        Returns (reactions (n_fixed_nodes, 3, C), fixed node rows).
        """

        result = self.evaluate(r)
        K_full = self._assemble(result.node_coordinates)[0]
        residual = K_full @ result.displacements_full - self.f_full
        rows = np.unique(self.fixed_dofs // 3)
        reactions = np.stack(
            [residual[:, c].reshape(-1, 3) for c in range(self.n_cases)],
            axis=2,
        )                                      # (n_fixed, 3, C)
        return reactions[rows], rows

    def contraction_gradient(self, r) -> np.ndarray:
        """Analytical gradient via the contraction method (reference)."""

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
        """H = 2 sum_c w_c Q_c^T K^-1 Q_c / J0, assembled per case.

        ``Z_c = K^-1 Q_c`` is solved per load case (blocked, doc
        section 6.3: "compute Z_c in blocks to control memory, add
        ... and release temporary blocks").
        """

        with self.phases.phase("hessian_assembly"):
            result = self.evaluate(r, products=True)
            Q = result.stiffness_sensitivity_products
            n = self.n_design
            H = np.zeros((n, n))
            for c in range(self.n_cases):
                Qc = Q[:, :, c]
                Zc = self.solve_reduced(r, Qc, purpose="hessian")
                H += 2.0 * self.case_weights[c] * (Qc.T @ Zc)
                del Zc
            H /= self.J0
            H = 0.5 * (H + H.T)
        return {
            "H": H,
            "Q": Q,
            "gradient": result.gradient,
            "compliance": result.compliance,
        }

    def matrix_free_operator(self, r, regularization: float):
        """A(v) = 2/J0 sum_c w_c Q_c^T K^-1 (Q_c v) + lambda v."""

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
                columns = [
                    Q[:, :, c] @ v for c in range(model.n_cases)
                ]
                block = np.column_stack(columns)
                self.inner_rhs_calls += 1
                self.inner_rhs_columns += block.shape[1]
                z = model.solve_reduced(r, block, purpose="hessian")
                out = np.zeros_like(v)
                for c in range(model.n_cases):
                    out += (
                        2.0 * weights[c] * (Q[:, :, c].T @ z[:, c])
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
            max_displacement=0.0,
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
        entry.max_displacement = float(np.abs(u_free).max())

        entry.compliance_cases = np.einsum(
            "kc,kc->c", self.f_free, u_free
        )
        entry.compliance = float(self.case_weights @ entry.compliance_cases)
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
            u_free = entry.u_full[self.free_dofs, :]
            contraction = np.einsum(
                "kic,kc->ic", Q, u_free, optimize=True
            )
            # Doc section 5: g = -sum_c w_c Q_c^T u_c / J0.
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
