"""Fixed-topology cantilever evaluation model for experiment 01.

Adapter exposing the quantities required by
``docs/experiment_01_cantilever_verification.md`` section 3 from one
design vector ``p``: the reduced stiffness matrix ``K``, the free
displacement/force vectors, the compliance ``J``, the analytical
gradient ``g`` and the sensitivity products ``Q = [K_1 u, ..., K_n u]``
(restricted to the free DOFs).

Construction reuses the existing pipeline exactly once: a full
``evaluate_design`` run (Gmsh transfinite mesh + CalculiX solve) at the
zero design provides the reference midsurface mesh (node tags, UV,
triangle connectivity), the wedge node map, the constrained DOFs and
the load vector.  All further designs are evaluated *without
remeshing*: node coordinates are regenerated from the differentiable
B-spline mapping at fixed parametric coordinates and fixed topology
(doc section 3), the C3D6 stiffness is assembled with the production
element kernel (``src/sensitivity/c3d6.py``), and the reduced system is
solved with a sparse direct factorization that is reused for every
right-hand side at that geometry.

The element-level work is vectorized over elements.  The formulation,
quadrature, DOF ordering and constitutive matrix are identical to the
scalar production kernel; agreement with that reference implementation
(and with CalculiX) is verified in the setup stage.

Memory policy: light per-design results (coordinates, displacements,
objective, gradient) are cached for every evaluated design; heavy data
(sparse stiffness, factorization, sensitivity products, quadrature
work arrays) is kept only for the most recent designs and transparently
regenerated on demand.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import splu

from src.fea.constraints import BoundaryConstraint
from src.fea.nodal_loads import PointLoad
from src.geometry.bspline_surface import (
    BSplineSurface,
    import_degrees_from_config,
    import_knot_vectors_from_config,
)
from src.mesh.solid_mesh import SolidWedgeMesh
from src.pipeline import DesignResult
from src.sensitivity.c3d6 import QUADRATURE, B_matrix, isotropic_D
from test_cases import CaseSpec


class InvalidMeshError(RuntimeError):
    """Raised when a design produces invalid (inverted) elements."""


@dataclass
class AnalysisResult:
    """Quantities exposed at one design (doc section 3 table).

    ``stiffness_matrix`` is the reduced stiffness when it is currently
    materialized; callers that require it should use
    ``FixedMeshCantilever.stiffness`` instead.
    """

    design_variables: np.ndarray                      # (n,)
    stiffness_matrix: csr_matrix | None               # reduced K, (N, N)
    displacements: np.ndarray                         # free u, (N,)
    force_vector: np.ndarray                          # free f, (N,)
    compliance: float                                 # J = f^T u
    gradient: np.ndarray | None                       # (n,) analytical
    stiffness_sensitivity_products: np.ndarray | None  # Q, (N, n)
    strain_energy: float
    residual_relative: float                          # ||Ku - f|| / ||f||
    node_coordinates: np.ndarray                      # (N_nodes, 3)
    full_displacements: np.ndarray                    # (N_nodes, 3)
    fixed_dofs: np.ndarray
    free_dofs: np.ndarray
    node_ids: np.ndarray


@dataclass
class MeshData:
    """Fixed-topology mesh extracted from one pipeline run."""

    surface_node_tags: np.ndarray   # (Ns,) gmsh surface node tags
    node_uv: np.ndarray             # (Ns, 2)
    triangle_rows: np.ndarray       # (Nt, 3) rows into surface arrays
    solid_node_ids: np.ndarray      # (N,) sorted solid node numbers
    parent_surface_row: np.ndarray  # (N,) surface row of each solid node
    layer: np.ndarray               # (N,) 0 = bottom, 1 = top
    conn_rows: np.ndarray           # (Ne, 6) solid rows per wedge
    fixed_dofs: np.ndarray          # sorted zero-based constrained DOFs
    external_forces: np.ndarray     # (N, 3)
    D: np.ndarray                   # (6, 6)
    thickness: float
    knot_u: np.ndarray
    knot_v: np.ndarray
    deg_u: int
    deg_v: int
    X_base: np.ndarray              # (N, 3) solid coordinates of base run


def extract_mesh_data(result: DesignResult, config: dict) -> MeshData:
    """Assemble the fixed-topology mesh from one pipeline run."""

    solid_mesh: SolidWedgeMesh = result.solid_mesh
    surface = result.surface_mesh

    surface_node_tags = np.asarray(surface.node_tags, dtype=np.int64)
    node_uv = np.asarray(surface.node_uv, dtype=float).reshape(-1, 2)
    row_of_surface = {
        int(tag): row for row, tag in enumerate(surface_node_tags)
    }
    triangle_rows = np.asarray(
        [[row_of_surface[int(n)] for n in tri]
         for tri in surface.triangle_conn],
        dtype=np.int64,
    )

    solid_node_ids = np.asarray(sorted(solid_mesh.points), dtype=np.int64)
    row_of_solid = {int(node): row for row, node in enumerate(solid_node_ids)}

    parent_surface_row = np.empty(len(solid_node_ids), dtype=np.int64)
    layer = np.empty(len(solid_node_ids), dtype=np.int64)
    for surface_tag, (bottom, top) in solid_mesh.node_map.items():
        parent_surface_row[row_of_solid[int(bottom)]] = (
            row_of_surface[int(surface_tag)]
        )
        layer[row_of_solid[int(bottom)]] = 0
        parent_surface_row[row_of_solid[int(top)]] = (
            row_of_surface[int(surface_tag)]
        )
        layer[row_of_solid[int(top)]] = 1

    wedges = np.asarray(solid_mesh.wedges, dtype=np.int64)
    conn_rows = np.asarray(
        [[row_of_solid[int(n)] for n in wedge[1:]] for wedge in wedges],
        dtype=np.int64,
    )

    constraints: tuple[BoundaryConstraint, ...] = result.constraints
    node_sets: dict[str, list[int]] = result.node_sets
    fixed: set[int] = set()
    for constraint in constraints:
        if constraint.node_group not in node_sets:
            raise ValueError(
                f"Constraint node group '{constraint.node_group}' is not "
                "among the exported node sets."
            )
        for node in node_sets[constraint.node_group]:
            row = row_of_solid[int(node)]
            for dof in constraint.dofs:
                fixed.add(3 * row + (dof - 1))

    external_forces = np.zeros((len(solid_node_ids), 3))
    point_loads: tuple[PointLoad, ...] = result.point_loads
    for load in point_loads:
        for node, force in zip(load.nodes, load.node_forces, strict=True):
            external_forces[row_of_solid[int(node)]] += np.asarray(force)

    material = config["analysis"]["material"]
    knot_u, knot_v = import_knot_vectors_from_config(config)
    deg_u, deg_v = import_degrees_from_config(config)

    X_base = np.stack([
        np.asarray(solid_mesh.points[int(node)], dtype=float)
        for node in solid_node_ids
    ])

    return MeshData(
        surface_node_tags=surface_node_tags,
        node_uv=node_uv,
        triangle_rows=triangle_rows,
        solid_node_ids=solid_node_ids,
        parent_surface_row=parent_surface_row,
        layer=layer,
        conn_rows=conn_rows,
        fixed_dofs=np.asarray(sorted(fixed), dtype=np.int64),
        external_forces=external_forces,
        D=isotropic_D(
            youngs_modulus=float(material["youngs_modulus"]),
            poissons_ratio=float(material["poissons_ratio"]),
        ),
        thickness=float(config["geometry"]["thickness"]),
        knot_u=np.asarray(knot_u, dtype=float),
        knot_v=np.asarray(knot_v, dtype=float),
        deg_u=int(deg_u),
        deg_v=int(deg_v),
        X_base=X_base,
    )


@dataclass
class ModelCounters:
    """Operation counts for fair cost reporting (doc sections 16/20)."""

    evaluations: int = 0            # new designs evaluated
    stiffness_assemblies: int = 0
    stiffness_factorizations: int = 0
    batched_rhs_solves: int = 0     # direct solves on the K factorization
    rhs_columns: int = 0            # total right-hand-side columns solved
    derivative_passes: int = 0      # per (design, variable) dK/dp passes
    cache_hits: int = 0

    def as_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


@dataclass
class _CachedEval:
    """Cached evaluation of one design vector.

    Light fields are retained for every design; heavy fields
    (``K_free``, ``factor``, ``Q``, ``qp``) are kept only for the most
    recent designs (LRU) and regenerated on demand.
    """

    p: tuple[float, ...]
    X: np.ndarray                    # (N, 3) solid node coordinates
    u_full: np.ndarray               # (n_dof,) free values, zero at fixed
    compliance: float
    residual_relative: float
    strain_energy: float
    gradient: np.ndarray | None = None
    seconds: float | None = None
    # heavy (regenerable):
    K_free: csr_matrix | None = None
    factor: object | None = None
    Q: np.ndarray | None = None
    qp: list | None = None


class FixedMeshCantilever:
    """Fixed-topology, fixed-UV evaluation model of the cantilever."""

    # Number of cache entries that keep heavy data (factorization, Q).
    HEAVY_CACHE_SIZE = 4

    def __init__(self, case: CaseSpec, mesh: MeshData, config: dict):
        self.case = case
        self.mesh = mesh
        self.config = config

        n = case.n_design
        n_nodes = len(mesh.solid_node_ids)

        self.n_design = n
        self.n_nodes = n_nodes
        self.n_dof = 3 * n_nodes

        fixed = mesh.fixed_dofs
        free_mask = np.ones(self.n_dof, dtype=bool)
        free_mask[fixed] = False
        self.fixed_dofs = fixed
        self.free_dofs = np.flatnonzero(free_mask)
        self.n_free = int(self.free_dofs.size)

        self.f_full = mesh.external_forces.reshape(-1)
        self.f_free = self.f_full[self.free_dofs]
        self.f_free_norm = float(np.linalg.norm(self.f_free))

        # Element scatter indices (design independent).
        self.element_dofs = (
            3 * mesh.conn_rows[:, :, None] + np.arange(3)
        ).reshape(mesh.conn_rows.shape[0], 18)
        self._coo_rows = np.repeat(self.element_dofs, 18, axis=1).ravel()
        self._coo_cols = np.tile(self.element_dofs, (1, 18)).ravel()
        self._element_index = self.element_dofs.ravel()  # (Ne*18,)

        # Design-independent B-spline bases at the fixed mesh UV.
        template = BSplineSurface(
            ctrl_net=np.zeros(case.baseline_net.shape),
            knot_u=mesh.knot_u, knot_v=mesh.knot_v,
            deg_u=mesh.deg_u, deg_v=mesh.deg_v,
        )
        self._Bu = template.basis_u(mesh.node_uv[:, 0]).toarray()
        self._Bv = template.basis_v(mesh.node_uv[:, 1]).toarray()
        self._dBu = template.basis_u_derivative(mesh.node_uv[:, 0])
        self._dBv = template.basis_v_derivative(mesh.node_uv[:, 1])

        # Extrusion / velocity maps.
        self._parent = mesh.parent_surface_row
        self._layer_sign = 2.0 * mesh.layer - 1.0        # (N,) +1 / -1
        self._half_thickness = 0.5 * mesh.thickness

        # Control-point velocity fields (n_u, n_v, 3, n), y-only motion.
        dP4 = np.zeros(case.baseline_net.shape + (n,))
        dP4[..., 1, :] = case.control_net_derivative()
        self._dP4 = dP4

        self._cache: dict[tuple[float, ...], _CachedEval] = {}
        self._heavy_keys: list[tuple[float, ...]] = []
        self.counters = ModelCounters()

    # ------------------------------------------------------------------
    # Geometry regeneration (fixed UV, fixed topology)
    # ------------------------------------------------------------------

    def _midsurface(self, net: np.ndarray):
        """Midsurface points and parametric derivatives at fixed UV."""

        X = np.einsum("ki,kj,ijc->kc", self._Bu, self._Bv, net)
        X_u = np.einsum("ki,kj,ijc->kc", self._dBu, self._Bv, net)
        X_v = np.einsum("ki,kj,ijc->kc", self._Bu, self._dBv, net)
        return X, X_u, X_v

    def _area_weighted_normals(self, X_mid: np.ndarray) -> np.ndarray:
        """Node normals of the current triangle mesh (pipeline extrusion)."""

        tri = self.mesh.triangle_rows
        p1 = X_mid[tri[:, 0]]
        p2 = X_mid[tri[:, 1]]
        p3 = X_mid[tri[:, 2]]
        face_normals = np.cross(p2 - p1, p3 - p1)

        node_normals = np.zeros_like(X_mid)
        np.add.at(
            node_normals, tri.ravel(), np.repeat(face_normals, 3, axis=0)
        )

        norms = np.linalg.norm(node_normals, axis=1)
        if np.any(norms <= 0.0):
            raise InvalidMeshError(
                "Degenerate surface normal: the design collapsed a mesh "
                "region."
            )
        return node_normals / norms[:, None]

    def solid_coordinates(self, net: np.ndarray) -> np.ndarray:
        """Extruded solid coordinates, reproducing build_solid_wedge_mesh."""

        X_mid, _, _ = self._midsurface(net)
        n_hat = self._area_weighted_normals(X_mid)
        return (
            X_mid[self._parent]
            + self._layer_sign[:, None] * self._half_thickness
            * n_hat[self._parent]
        )

    def _design_velocity(self, X_u: np.ndarray, X_v: np.ndarray) -> np.ndarray:
        """Solid-node design velocity dX/dp, shape (N, 3, n).

        Per design variable: V, V_u, V_v from the control-point velocity
        fields; the normal derivative follows the analytic formula of
        ``src/sensitivity/design_velocity.py`` (sensitivity guide
        section 4.2).  For the planar cantilever the extrusion normal is
        exactly constant, so the solid velocity reduces to the
        midsurface velocity; the setup stage verifies this numerically
        against finite differences of the regenerated coordinates.
        """

        # (Ns, n, 3): variable axis 1, coordinates last.
        V = np.einsum("ki,kj,ijla->kal", self._Bu, self._Bv, self._dP4)
        V_u = np.einsum("ki,kj,ijla->kal", self._dBu, self._Bv, self._dP4)
        V_v = np.einsum("ki,kj,ijla->kal", self._Bu, self._dBv, self._dP4)

        c = np.cross(X_u, X_v)          # (Ns, 3)
        c_norm = np.linalg.norm(c, axis=1)
        if np.any(c_norm <= 0.0):
            raise InvalidMeshError("Degenerate surface normal in velocity.")
        n = c / c_norm[:, None]

        # c_dot_l = V_u,l x X_v + X_u x V_v,l  -> (Ns, n, 3)
        c_dot = np.cross(V_u, X_v[:, None, :]) + np.cross(
            X_u[:, None, :], V_v
        )
        projection = np.einsum("kla,ka->kl", c_dot, n)   # (Ns, n)
        n_dot = (
            c_dot - n[:, None, :] * projection[:, :, None]
        ) / c_norm[:, None, None]                        # (Ns, n, 3)

        solid_velocity = (
            V[self._parent]
            + self._layer_sign[:, None, None]
            * self._half_thickness * n_dot[self._parent]
        )                                                # (N, n, 3)
        return np.transpose(solid_velocity, (0, 2, 1))   # (N, 3, n)

    def _design_velocity_at(self, p: np.ndarray) -> np.ndarray:
        net = self.case.control_net(p)
        _, X_u, X_v = self._midsurface(net)
        return self._design_velocity(X_u, X_v)

    # ------------------------------------------------------------------
    # Vectorized C3D6 element kernel
    # ------------------------------------------------------------------

    def _quadrature_data(self, Xe: np.ndarray) -> list[dict]:
        """Per-quadrature-point arrays for all elements.

        Each entry holds the reference gradients ``Ghat``, weight ``w``,
        Jacobian matrices ``A`` (Ne, 3, 3), determinants ``j`` (Ne,),
        physical gradients ``G`` (Ne, 6, 3) and strain-displacement
        matrices ``B`` (Ne, 6, 18).  Non-positive Jacobians are
        rejected (doc section 3).
        """

        data = []
        for Ghat, w in QUADRATURE:
            A = np.einsum("eac,ad->ecd", Xe, Ghat)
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
            rhs = np.broadcast_to(Ghat.T, (Xe.shape[0], 3, 6))
            G = np.transpose(
                np.linalg.solve(np.transpose(A, (0, 2, 1)), rhs), (0, 2, 1)
            )
            B = B_matrix(G)
            data.append({"Ghat": Ghat, "w": w, "A": A, "j": j, "G": G, "B": B})
        return data

    def _element_stiffness(self, qp, Xe: np.ndarray) -> np.ndarray:
        """Batched element stiffness matrices (Ne, 18, 18)."""

        D = self.mesh.D
        Ke = np.zeros((Xe.shape[0], 18, 18))
        for point in qp:
            Qe = np.einsum("eia,ij,ejb->eab", point["B"], D, point["B"])
            Ke += (point["w"] * point["j"])[:, None, None] * Qe
        return Ke

    def _assemble(self, X: np.ndarray) -> csr_matrix:
        """Assemble the global (full-DOF) sparse stiffness matrix."""

        Xe = X[self.mesh.conn_rows]
        qp = self._quadrature_data(Xe)
        Ke = self._element_stiffness(qp, Xe)

        matrix = coo_matrix(
            (Ke.ravel(), (self._coo_rows, self._coo_cols)),
            shape=(self.n_dof, self.n_dof),
        ).tocsr()
        self.counters.stiffness_assemblies += 1
        return matrix

    def _velocity_terms(self, qp, dXe: np.ndarray) -> list[dict]:
        """Per-quadrature-point derivative terms for one design variable.

        Returns ``A``, ``j``, ``jdot``, ``B`` and ``Bdot`` for each
        quadrature point.
        """

        terms = []
        for point in qp:
            Adot = np.einsum("eac,ad->ecd", dXe, point["Ghat"])
            jdot = point["j"] * np.trace(
                np.linalg.solve(point["A"], Adot), axis1=1, axis2=2
            )
            rhs = np.einsum(
                "eab,ebc->eac",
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
        """Analytical gradient without forming dK_e (contraction method).

        Implements the formulation of ``src/sensitivity/compliance.py``
        (sensitivity guide section 7):

            g_l = -sum_e sum_q w [ 2 j eps_dot^T sigma + jdot eps^T sigma ]

        ``Ue`` holds the baseline element displacements (Ne, 18).
        """

        D = self.mesh.D
        eps = [np.einsum("eab,eb->ea", point["B"], Ue) for point in qp]
        sig = [e @ D for e in eps]

        gradient = np.zeros(self.n_design)
        for ell in range(self.n_design):
            dXe = dXdp[self.mesh.conn_rows][:, :, :, ell]
            terms = self._velocity_terms(qp, dXe)
            for index, term in enumerate(terms):
                eps_dot = np.einsum("eab,eb->ea", term["Bdot"], Ue)
                gradient[ell] -= term["w"] * float(
                    np.sum(
                        2.0 * term["j"]
                        * np.sum(eps_dot * sig[index], axis=1)
                        + term["jdot"]
                        * np.sum(eps[index] * sig[index], axis=1)
                    )
                )
            self.counters.derivative_passes += 1
        return gradient

    def _sensitivity_products(
            self, qp, dXdp: np.ndarray, Ue: np.ndarray) -> np.ndarray:
        """Sensitivity products Q = [K_1 u, ..., K_n u] (doc section 7).

        For each design variable the element contributions

            q_e_l = dK_e/dp_l @ u_e

        are formed without materializing the 18x18 derivative matrices,
        using ``dK = w (j (R + R^T) + jdot Q)`` with
        ``R = Bdot^T D B``:

            q_e_l = sum_q w [ j (Bdot^T D (B u_e) + B^T D (Bdot u_e))
                              + jdot (B^T D (B u_e)) ].

        The result is scattered to global DOFs and restricted to the
        free DOFs (homogeneous prescribed displacements make the
        free-restriction of the full-space product exact).
        """

        D = self.mesh.D
        n_elements = Ue.shape[0]
        Q_free = np.zeros((self.n_free, self.n_design))

        for ell in range(self.n_design):
            dXe = dXdp[self.mesh.conn_rows][:, :, :, ell]
            terms = self._velocity_terms(qp, dXe)
            q_e = np.zeros((n_elements, 18))
            for term in terms:
                Bd = np.einsum("eab,eb->ea", term["B"], Ue)
                Bdotd = np.einsum("eab,eb->ea", term["Bdot"], Ue)
                DBd = Bd @ D
                DBdotd = Bdotd @ D
                q_e += term["w"] * (
                    term["j"][:, None] * (
                        np.einsum("eia,ei->ea", term["Bdot"], DBd)
                        + np.einsum("eia,ei->ea", term["B"], DBdotd)
                    )
                    + term["jdot"][:, None]
                    * np.einsum("eia,ei->ea", term["B"], DBd)
                )
            q_full = np.zeros(self.n_dof)
            np.add.at(q_full, self._element_index, q_e.ravel())
            Q_free[:, ell] = q_full[self.free_dofs]
            self.counters.derivative_passes += 1

        return Q_free

    # ------------------------------------------------------------------
    # Evaluation entry point
    # ------------------------------------------------------------------

    def evaluate(
            self,
            p,
            derivatives: bool = True,
            products: bool = False) -> AnalysisResult:
        """Evaluate one design vector.

        Parameters
        ----------
        p
            Design vector (offsets from the initial control net).
        derivatives
            Compute the analytical gradient (contraction method).
        products
            Compute Q = [K_i u]; the gradient is then recovered from
            ``g = -Q^T u`` (doc section 7) and the contraction gradient
            is not evaluated.
        """

        p = np.asarray(p, dtype=float).reshape(-1)
        self.case.check_bounds(p)
        key = tuple(np.round(p, 12))

        entry = self._cache.get(key)
        if entry is None:
            entry = self._compute_base(p, key)
        else:
            self.counters.cache_hits += 1

        if products and entry.Q is None:
            self._compute_products(entry, p)
        elif derivatives and entry.gradient is None:
            self._compute_gradient(entry, p)

        u_free = entry.u_full[self.free_dofs]
        return AnalysisResult(
            design_variables=p.copy(),
            stiffness_matrix=entry.K_free,
            displacements=u_free,
            force_vector=self.f_free,
            compliance=entry.compliance,
            gradient=entry.gradient,
            stiffness_sensitivity_products=entry.Q,
            strain_energy=entry.strain_energy,
            residual_relative=entry.residual_relative,
            node_coordinates=entry.X,
            full_displacements=entry.u_full.reshape(-1, 3),
            fixed_dofs=self.fixed_dofs,
            free_dofs=self.free_dofs,
            node_ids=self.mesh.solid_node_ids,
        )

    def stiffness(self, p) -> csr_matrix:
        """The reduced stiffness matrix of one design (materialized)."""

        entry = self._entry(p)
        self._ensure_stiffness(entry)
        return entry.K_free

    def factorization(self, p):
        """The reused sparse direct factorization of one design."""

        entry = self._entry(p)
        if entry.factor is None:
            self._ensure_stiffness(entry)
            entry.factor = splu(entry.K_free.tocsc())
            self.counters.stiffness_factorizations += 1
            self._touch_heavy(entry.p)
        return entry.factor

    def solve_reduced(self, p, rhs: np.ndarray) -> np.ndarray:
        """Solve K x = rhs (reduced system) with the reused factorization.

        ``rhs`` may be a vector or a matrix of columns; one batched
        direct solve is performed per call.
        """

        rhs = np.asarray(rhs, dtype=float)
        factor = self.factorization(p)
        self.counters.batched_rhs_solves += 1
        self.counters.rhs_columns += (
            rhs.shape[1] if rhs.ndim == 2 else 1
        )
        return factor.solve(rhs)

    def design_velocity(self, p) -> np.ndarray:
        """Solid-node design velocity dX/dp at one design, (N, 3, n)."""

        return self._design_velocity_at(np.asarray(p, dtype=float).reshape(-1))

    def contraction_gradient(self, p) -> np.ndarray:
        """Analytical gradient via the contraction method only.

        This is the formulation of the existing sensitivity
        implementation (``src/sensitivity/compliance.py``); it is kept
        separate from the Q-based gradient ``-Q^T u`` so the two can be
        compared independently (doc section 7).
        """

        p = np.asarray(p, dtype=float).reshape(-1)
        entry = self._entry(p)
        self._ensure_quadrature(entry)
        Ue = entry.u_full[self.element_dofs]
        return self._gradient_contraction(
            entry.qp, self._design_velocity_at(p), Ue
        )

    def reactions(self, p) -> np.ndarray:
        """Reaction force vector R = K u - f at the constrained DOFs."""

        result = self.evaluate(p, derivatives=False)
        K_full = self._assemble(result.node_coordinates)
        residual = K_full @ result.full_displacements.reshape(-1)
        residual -= self.f_full
        return residual.reshape(-1, 3)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _entry(self, p) -> _CachedEval:
        p = np.asarray(p, dtype=float).reshape(-1)
        self.case.check_bounds(p)
        key = tuple(np.round(p, 12))
        entry = self._cache.get(key)
        if entry is None:
            entry = self._compute_base(p, key)
        else:
            self.counters.cache_hits += 1
        return entry

    def _compute_base(self, p: np.ndarray, key: tuple) -> _CachedEval:
        started = time.perf_counter()
        net = self.case.control_net(p)
        X = self.solid_coordinates(net)

        K_full = self._assemble(X)
        K_free = K_full[self.free_dofs][:, self.free_dofs].tocsr()

        entry = _CachedEval(
            p=key,
            X=X,
            u_full=np.zeros(self.n_dof),
            compliance=0.0,
            residual_relative=float("inf"),
            strain_energy=0.0,
            K_free=K_free,
        )
        self._cache[key] = entry

        entry.factor = splu(K_free.tocsc())
        self.counters.stiffness_factorizations += 1
        self._touch_heavy(key)

        u_free = self.solve_reduced(p, self.f_free)
        entry.u_full[self.free_dofs] = u_free

        entry.compliance = float(self.f_free @ u_free)
        residual = K_free @ u_free - self.f_free
        entry.residual_relative = (
            float(np.linalg.norm(residual)) / self.f_free_norm
        )
        entry.strain_energy = 0.5 * float(u_free @ (K_free @ u_free))

        self.counters.evaluations += 1
        entry.seconds = time.perf_counter() - started
        return entry

    def _compute_gradient(self, entry: _CachedEval, p: np.ndarray) -> None:
        self._ensure_quadrature(entry)
        Ue = entry.u_full[self.element_dofs]
        entry.gradient = self._gradient_contraction(
            entry.qp, self._design_velocity_at(p), Ue
        )

    def _compute_products(self, entry: _CachedEval, p: np.ndarray) -> None:
        self._ensure_quadrature(entry)
        Ue = entry.u_full[self.element_dofs]
        entry.Q = self._sensitivity_products(
            entry.qp, self._design_velocity_at(p), Ue
        )
        # Doc section 7: g = -Q^T u (verified against the contraction
        # method in the setup stage).
        entry.gradient = -(entry.Q.T @ (entry.u_full[self.free_dofs]))
        self._touch_heavy(entry.p)

    def _ensure_stiffness(self, entry: _CachedEval) -> None:
        if entry.K_free is None:
            entry.K_free = (
                self._assemble(entry.X)[self.free_dofs][:, self.free_dofs]
                .tocsr()
            )
            self._touch_heavy(entry.p)

    def _ensure_quadrature(self, entry: _CachedEval) -> None:
        if entry.qp is None:
            entry.qp = self._quadrature_data(
                entry.X[self.mesh.conn_rows]
            )
            self._touch_heavy(entry.p)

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

    def reset_stats(self) -> None:
        self.counters = ModelCounters()

    def cache_size(self) -> int:
        return len(self._cache)
