"""Deterministic structured reference wedge mesh (doc section 5).

A fixed reference triangulation in the x-y plane (structured
``nx x ny`` grid with checkerboard diagonals to reduce directional
bias), extruded through ``z`` with ``n_z`` element layers into C3D6
wedges.  The mesh is generated deterministically with invariant node
IDs, connectivity and node sets; it is *never* remeshed during the
optimization (doc section 5: changing connectivity invalidates the
analytical derivative of the discretized problem).

Reference node ``(s, t, z)`` maps to ``(L*s, (t-0.5)*h(s), z)``; ``s``,
``t``, ``z`` and connectivity stay fixed for every design.

Layout guarantees required by the doc: the transverse subdivision
count ``ny`` is even so ``t = 0.5`` (y = 0) is a node line, and ``nx``
is divisible by 10 so ``x = 270`` (s = 0.9) is a node column.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LoadLine:
    """A line of loaded nodes across the width z at fixed (x, y=0)."""

    x: float                      # physical x [mm]
    s: float                      # parametric position
    rows: np.ndarray              # (n_planes,) node rows on the line
    weights: np.ndarray           # tributary weights summing to 1
    node_set: str                 # NSET name for the CalculiX deck


@dataclass(frozen=True)
class ReferenceMesh:
    """The fixed-topology reference mesh of one mesh level."""

    level: str
    nx: int
    ny: int
    n_z: int
    length: float                 # L [mm]
    width: float                  # b [mm]

    node_ids: np.ndarray          # (N,) 1-based CalculiX node numbers
    node_s: np.ndarray            # (N,)
    node_t: np.ndarray            # (N,)
    node_z: np.ndarray            # (N,) physical z coordinates
    node_plane: np.ndarray        # (N,) z-plane index 0..n_z
    conn_rows: np.ndarray         # (Ne, 6) 0-based rows into node arrays
    element_tags: np.ndarray      # (Ne,) 1-based element numbers
    fixed_rows: np.ndarray        # rows of nodes on x = 0 (clamp)
    load_lines: tuple[LoadLine, ...]
    root_set: str = "root"
    structure_set: str = "structure_nodes"

    @property
    def n_nodes(self) -> int:
        return int(self.node_ids.size)

    @property
    def n_elements(self) -> int:
        return int(self.conn_rows.shape[0])

    def node_sets(self) -> dict[str, list[int]]:
        """NSET definitions for the CalculiX deck (doc section 3)."""

        sets = {
            self.structure_set: [int(v) for v in self.node_ids],
            self.root_set: [
                int(self.node_ids[row]) for row in self.fixed_rows
            ],
        }
        for line in self.load_lines:
            sets[line.node_set] = [
                int(self.node_ids[row]) for row in line.rows
            ]
        return sets

    def node_z_planes(self) -> np.ndarray:
        """The sorted distinct z-plane coordinates."""

        return np.linspace(-0.5 * self.width, 0.5 * self.width,
                           self.n_z + 1)

    def z_plane_weights(self) -> np.ndarray:
        """Constant reference tributary-length weights per z plane,
        summing to 1 (half weights at the end planes)."""

        planes = self.node_z_planes()
        spacing = self.width / self.n_z
        weights = np.full(planes.size, spacing)
        weights[0] = weights[-1] = 0.5 * spacing
        return weights / self.width

    def verify_orientation(self) -> float:
        """Minimum bottom-face orientation product (must be > 0).

        Uses a unit depth field: the (s, t) -> (x, y) map is orientation
        preserving for every feasible depth (det = L*h(s) > 0), so this
        structural check is design independent.
        """

        h0 = 1.0
        x = self.length * self.node_s
        y = (self.node_t - 0.5) * h0 * np.ones_like(self.node_s)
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
        width: float = 2.0,
        load_line_specs: tuple[tuple[float, str], ...] = (
            (300.0, "load_x300"),
            (270.0, "load_x270"),
        )) -> ReferenceMesh:
    """Generate the deterministic reference mesh of one level.

    ``load_line_specs`` lists the (x position, NSET name) pairs that
    need a loaded node line at y = 0; each must coincide with a node
    column of the grid.
    """

    if ny % 2 != 0:
        raise ValueError(f"ny must be even (y = 0 node line), got {ny}.")
    if nx % 10 != 0:
        raise ValueError(
            f"nx must be divisible by 10 (x = 270 node), got {nx}."
        )

    planes = np.linspace(-0.5 * width, 0.5 * width, n_z + 1)

    # Node (i, j, k): i = 0..nx (s), j = 0..ny (t), k = 0..n_z (plane).
    n_per_plane = (nx + 1) * (ny + 1)
    total = n_per_plane * (n_z + 1)

    node_s = np.empty(total)
    node_t = np.empty(total)
    node_z = np.empty(total)
    node_plane = np.empty(total, dtype=np.int64)

    s_grid = np.arange(nx + 1, dtype=float) / nx
    t_grid = np.arange(ny + 1, dtype=float) / ny

    index = 0
    for k in range(n_z + 1):
        for j in range(ny + 1):
            block = slice(index, index + nx + 1)
            node_s[block] = s_grid
            node_t[block] = np.full(nx + 1, t_grid[j])
            node_z[block] = np.full(nx + 1, planes[k])
            node_plane[block] = k
            index += nx + 1

    node_ids = np.arange(1, total + 1, dtype=np.int64)

    def row(i: int, j: int, k: int) -> int:
        return k * n_per_plane + j * (nx + 1) + i

    # Triangles with checkerboard diagonals, all CCW in (s, t).
    triangles: list[tuple[int, int, int]] = []
    for i in range(nx):
        for j in range(ny):
            a = row(i, j, 0)
            b = row(i + 1, j, 0)
            c = row(i + 1, j + 1, 0)
            d = row(i, j + 1, 0)
            if (i + j) % 2 == 0:
                # diagonal a-c
                triangles.append((a, b, c))
                triangles.append((a, c, d))
            else:
                # diagonal b-d
                triangles.append((a, b, d))
                triangles.append((b, c, d))

    # Extrude each triangle through the z layers into wedges.
    conn: list[tuple[int, ...]] = []
    for tri in triangles:
        # Recover (i, j) of each corner from the plane-0 rows.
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

    # Clamp: every node with s = 0.
    fixed_rows = np.flatnonzero(node_s <= 0.0)

    # Load lines: nodes at (x, y = 0) across the z planes.
    z_weights = None
    lines = []
    for x, nset_name in load_line_specs:
        s = x / length
        i = s * nx
        if abs(i - round(i)) > 1e-9:
            raise ValueError(
                f"Load line x = {x} does not coincide with a node column "
                f"of the nx = {nx} grid."
            )
        i = int(round(i))
        j = ny // 2  # t = 0.5 exactly (y = 0)
        rows = np.asarray(
            [row(i, j, k) for k in range(n_z + 1)], dtype=np.int64
        )
        lines.append(LoadLine(
            x=x, s=s, rows=rows, weights=z_weights, node_set=nset_name
        ))

    mesh = ReferenceMesh(
        level=level,
        nx=nx,
        ny=ny,
        n_z=n_z,
        length=length,
        width=width,
        node_ids=node_ids,
        node_s=node_s,
        node_t=node_t,
        node_z=node_z,
        node_plane=node_plane,
        conn_rows=conn_rows,
        element_tags=element_tags,
        fixed_rows=fixed_rows,
        load_lines=tuple(lines),
    )

    # Attach the constant tributary weights (sum to 1).
    z_weights = mesh.z_plane_weights()
    lines = tuple(
        LoadLine(
            x=line.x, s=line.s, rows=line.rows,
            weights=z_weights, node_set=line.node_set,
        )
        for line in lines
    )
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
        node_z=node_z,
        node_plane=node_plane,
        conn_rows=conn_rows,
        element_tags=element_tags,
        fixed_rows=fixed_rows,
        load_lines=tuple(lines),
    )
