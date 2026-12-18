"""Deterministic structured wedge mesh of the plate (doc section 4).

A fixed triangular mesh of the x-y reference rectangle (structured
``nx x ny`` grid with checkerboard diagonals), layered through the
thickness with ``n_z`` element layers of six-node linear wedges.
Reference coordinates ``(s, t, zeta)`` with ``zeta in [-0.5, 0.5]``
map to

    X(s, t, zeta; r) = (L*s, W*t, zeta*h(s,t))
    dX/dr_k = (0, 0, zeta*h0*N_k(s,t))

The mesh is generated deterministically with invariant node IDs,
connectivity and node sets; it is *never* remeshed (doc section 4).
In-plane spacings of 5 mm (nx=60, ny=36) and 2.5 mm (nx=120, ny=72)
align all patch boundaries exactly, so every patch is tiled by whole
triangles and the doc section 3 patch load rule applies exactly: each
patch triangle contributes ``force_z*A_triangle/(3*A_patch)`` to each
of its three top-surface nodes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PatchLoad:
    """A rectangular top-surface patch load (doc section 3)."""

    name: str
    x_interval: tuple[float, float]
    y_interval: tuple[float, float]
    force_z: float                  # total force [N]
    weight: float                   # objective weight
    node_set: str                   # NSET name
    area: float


@dataclass(frozen=True)
class ReferenceMesh:
    """The fixed-topology reference mesh of one mesh level."""

    level: str
    nx: int
    ny: int
    n_z: int
    length: float                   # L [mm]
    width: float                    # W [mm]

    node_ids: np.ndarray            # (N,) 1-based CalculiX node numbers
    node_s: np.ndarray              # (N,)
    node_t: np.ndarray              # (N,)
    node_zeta: np.ndarray           # (N,) in [-0.5, 0.5]
    conn_rows: np.ndarray           # (Ne, 6) 0-based rows into node arrays
    element_tags: np.ndarray        # (Ne,)
    fixed_rows: np.ndarray          # rows of nodes on x = 0 (clamp)
    patches: tuple[PatchLoad, ...]
    patch_rows: tuple[tuple[np.ndarray, ...], ...]  # per case, node rows
    patch_weights: tuple[tuple[np.ndarray, ...], ...]
    root_set: str = "root"
    structure_set: str = "structure_nodes"

    @property
    def n_nodes(self) -> int:
        return int(self.node_ids.size)

    @property
    def n_elements(self) -> int:
        return int(self.conn_rows.shape[0])

    def node_sets(self) -> dict[str, list[int]]:
        sets = {
            self.structure_set: [int(v) for v in self.node_ids],
            self.root_set: [
                int(self.node_ids[row]) for row in self.fixed_rows
            ],
        }
        for index, patch in enumerate(self.patches):
            rows = np.unique(self.patch_rows[index][0])
            sets[patch.node_set] = [
                int(self.node_ids[row]) for row in rows
            ]
        return sets

    def verify_orientation(self) -> float:
        """Minimum bottom-face orientation product (must be > 0)."""

        x = self.length * self.node_s
        y = self.width * self.node_t
        p = np.column_stack((x, y))
        tri = self.conn_rows[:, :3]
        v1 = p[tri[:, 1]] - p[tri[:, 0]]
        v2 = p[tri[:, 2]] - p[tri[:, 0]]
        cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
        return float(cross.min())


def build_reference_mesh(
        level: str,
        nx: int,
        ny: int,
        n_z: int,
        length: float = 300.0,
        width: float = 180.0,
        load_cases: tuple[dict, ...] = ()) -> ReferenceMesh:
    """Generate the deterministic reference mesh and patch loads."""

    planes = np.linspace(-0.5, 0.5, n_z + 1)

    n_per_plane = (nx + 1) * (ny + 1)
    total = n_per_plane * (n_z + 1)

    node_s = np.empty(total)
    node_t = np.empty(total)
    node_zeta = np.empty(total)

    s_grid = np.arange(nx + 1, dtype=float) / nx
    t_grid = np.arange(ny + 1, dtype=float) / ny

    index = 0
    for k in range(n_z + 1):
        for j in range(ny + 1):
            block = slice(index, index + nx + 1)
            node_s[block] = s_grid
            node_t[block] = np.full(nx + 1, t_grid[j])
            node_zeta[block] = np.full(nx + 1, planes[k])
            index += nx + 1

    node_ids = np.arange(1, total + 1, dtype=np.int64)

    def row(i: int, j: int, k: int) -> int:
        return k * n_per_plane + j * (nx + 1) + i

    # Triangles with checkerboard diagonals, CCW in (s, t).
    triangles: list[tuple[int, int, int]] = []
    for i in range(nx):
        for j in range(ny):
            a = row(i, j, 0)
            b = row(i + 1, j, 0)
            c = row(i + 1, j + 1, 0)
            d = row(i, j + 1, 0)
            if (i + j) % 2 == 0:
                triangles.append((a, b, c))
                triangles.append((a, c, d))
            else:
                triangles.append((a, b, d))
                triangles.append((b, c, d))

    # Extrude each triangle through the z layers into wedges.
    conn: list[tuple[int, ...]] = []
    for tri in triangles:
        ijs = []
        for node in tri:
            plane_row = node % n_per_plane
            ijs.append((plane_row % (nx + 1), plane_row // (nx + 1)))
        for k in range(n_z):
            bottom = [row(ij[0], ij[1], k) for ij in ijs]
            top = [row(ij[0], ij[1], k + 1) for ij in ijs]
            conn.append(tuple(bottom + top))

    conn_rows = np.asarray(conn, dtype=np.int64)
    element_tags = np.arange(1, conn_rows.shape[0] + 1, dtype=np.int64)
    fixed_rows = np.flatnonzero(node_s <= 0.0)

    # Patch loads on the top plane (k = n_z), doc section 3: the mesh
    # must align with patch boundaries so each patch is tiled by whole
    # triangles.
    dx = length / nx
    dy = width / ny
    patches = []
    patch_rows = []
    patch_weights = []
    for index, case in enumerate(load_cases):
        x0, x1, y0, y1 = (float(v) for v in case["patch"])
        force = float(case["force_z"])
        area = (x1 - x0) * (y1 - y0)

        i0, i1 = x0 / dx, x1 / dx
        j0, j1 = y0 / dy, y1 / dy
        for name, value in (("x0", i0), ("x1", i1),
                            ("y0", j0), ("y1", j1)):
            if abs(value - round(value)) > 1e-9:
                raise ValueError(
                    f"Patch {case['name']} boundary {name}={value:g} does "
                    f"not align with the mesh grid (dx={dx:g}, dy={dy:g})."
                )
        i0, i1 = int(round(i0)), int(round(i1))
        j0, j1 = int(round(j0)), int(round(j1))

        node_forces: dict[int, float] = {}
        a_tri = dx * dy / 2.0
        per_node = force * a_tri / (3.0 * area)
        for i in range(i0, i1):
            for j in range(j0, j1):
                # The two checkerboard triangles of cell (i, j) on the
                # top plane; both have reference area dx*dy/2 and each
                # contributes force*A_tri/(3*A_patch) to its 3 nodes.
                a = row(i, j, n_z)
                b = row(i + 1, j, n_z)
                c = row(i + 1, j + 1, n_z)
                d = row(i, j + 1, n_z)
                if (i + j) % 2 == 0:
                    cell_triangles = ((a, b, c), (a, c, d))
                else:
                    cell_triangles = ((a, b, d), (b, c, d))
                for triangle in cell_triangles:
                    for node in triangle:
                        node_forces[node] = (
                            node_forces.get(node, 0.0) + per_node
                        )
        rows = np.asarray(sorted(node_forces), dtype=np.int64)
        weights = np.asarray(
            [node_forces[int(r)] for r in rows], dtype=float
        )
        total_force = float(weights.sum())
        if abs(total_force - force) > 1e-9:
            raise ValueError(
                f"Patch {case['name']} load integration sums to "
                f"{total_force:g} N, expected {force:g} N."
            )
        patches.append(PatchLoad(
            name=str(case["name"]),
            x_interval=(x0, x1),
            y_interval=(y0, y1),
            force_z=force,
            weight=float(case["weight"]),
            node_set=f"load_patch_{case['name']}",
            area=area,
        ))
        patch_rows.append((rows,))
        patch_weights.append((weights,))

    return ReferenceMesh(
        level=level,
        nx=nx,
        ny=ny,
        n_z=n_z,
        length=length,
        width=width,
        node_ids=node_ids,
        node_s=node_s,
        node_t=node_t,
        node_zeta=node_zeta,
        conn_rows=conn_rows,
        element_tags=element_tags,
        fixed_rows=fixed_rows,
        patches=tuple(patches),
        patch_rows=tuple(patch_rows),
        patch_weights=tuple(patch_weights),
    )
