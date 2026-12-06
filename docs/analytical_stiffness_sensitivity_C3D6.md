# Analytical stiffness and compliance sensitivity — C3D6 implementation guide

**Project:** Hephaestus / B-spline shank strut shape optimization  
**Purpose:** extend the existing Python → Gmsh → CalculiX analysis pipeline to calculate analytical derivatives of element stiffness and structural compliance with respect to B-spline control-point coordinates.

This is an implementation specification, not a claim that the existing repository has been modified or that the full model has been tested. It assumes the previously described bicubic B-spline midsurface, trimmed hole curves, named physical groups, YAML material/load definitions, symmetry about the yz-plane, and generated CalculiX mesh and analysis decks. The live repository was not available for inspection; function names and file names introduced below are proposed interfaces.

## 1. Target results and division of responsibility

At a given design vector $\mathbf p$, solve the linear elastic equilibrium problem and calculate

$$
\mathbf K(\mathbf p)\mathbf d=\mathbf f,\qquad
J(\mathbf p)=\mathbf f^T\mathbf d,\qquad
\frac{\partial J}{\partial p_\ell}=-\sum_e\mathbf d_e^T\frac{\partial\mathbf K_e}{\partial p_\ell}\mathbf d_e.
$$

Here $p_\ell$ is an independent control-point coordinate, $\mathbf d_e$ contains the 18 translational DOFs of a C3D6 element, and $J$ is compliance, not maximum displacement. This expression assumes fixed loads, homogeneous prescribed displacements, and a design-independent constraint mapping. Section 8 describes the generalization when these assumptions fail.

| Component | Responsibility | Required output |
|---|---|---|
| B-spline geometry code | Surface, basis functions, derivatives and design variable mapping | $\mathbf X$, $\mathbf X_{,u}$, $\mathbf X_{,v}$ and their design sensitivities |
| Gmsh | Mesh the trimmed midsurface and identify boundary groups | Surface node IDs, XYZ, UV, triangle IDs/connectivity, boundary edges |
| Python extrusion | Create explicit C3D6 mesh from surface triangles | Solid node IDs/XYZ, ordered wedge connectivity, parent node/layer map, solid face and node sets |
| Existing deck generator | Write the solid model, loads and constraints | `.inp` files and the exact load/constraint definitions used |
| CalculiX | Solve equilibrium once per design and load case | Nodal translations for all structural nodes and loaded reference nodes |
| Python sensitivity kernel (NumPy) | Reconstruct element stiffness and differentiate it | $\mathbf K_e$, $\partial\mathbf K_e/\partial p_\ell$, or directly the scalar contraction |
| Optional sparse solver (SciPy) | Independent equilibrium verification and future matrix-based optimization | Sparse global $\mathbf K$, reduced system, verification displacement |
| Optimization driver | Consume objective and gradient | Design update (not part of the stiffness derivation) |

**No modification of CalculiX source, export of the global stiffness matrix, stress output, additional adjoint solve, or separate linear solver is required for the basic compliance gradient.** The baseline displacement solve is performed by CalculiX; Python computes the derivatives by local element calculations. An independent sparse solve is strongly recommended for verification.

## 2. Modeling assumptions for the first implementation

- Explicit C3D6 solid wedges (not S3 shells internally expanded by CalculiX).
- Small-strain, geometrically linear, static elasticity; homogeneous isotropic material with constant Young's modulus $E$ and Poisson ratio $\nu$.
- Constant thickness $t$, fixed knots/degrees and fixed mesh topology within a sensitivity evaluation.
- Fixed midsurface node UV coordinates for movable regions; no remeshing during perturbation verification or a smooth optimization subproblem.
- Zero prescribed displacements and fixed global nodal forces. No contact, follower pressure, gravity, plasticity, or other geometry-dependent loading initially.
- Freeze the geometry of hole/support/coupling regions initially, or explicitly differentiate their movement and constraint equations.
- Use N, mm, MPa consistently: $K_e$ in N/mm, $J$ in N·mm, and $\partial J/\partial p_\ell$ in N if $p_\ell$ is in mm.

C3D6 is a useful first element because the three-dimensional stiffness derivative applies directly, and the surface triangles can be reused. It is not a guarantee of accurate thin-strut bending behavior. Check in-plane and thickness mesh convergence; consider C3D15 later. A carbon-fiber laminate requires a separate material/orientation model and corresponding sensitivities if its orientation changes with geometry.

## 3. Gmsh: extract and preserve the midsurface mesh

Retain the existing sequence: construct B-spline surface → project drilling loops → trim surface → define physical groups → generate a first-order triangular mesh. Extract the following **before** `gmsh.finalize()` or removing the CAD model.

| Data | Gmsh API | Notes |
|---|---|---|
| Actual trimmed surface tags | `gmsh.model.getEntitiesForPhysicalGroup(2, structure_tag)` | Use the final entity tags after trimming and synchronization, not an obsolete untrimmed surface tag. |
| Surface node tags, XYZ, surface UV | `gmsh.model.mesh.getNodes(2, surface_tag, includeBoundary=True, returnParametricCoord=True)` | UV must be parametrized on the parent surface, not on a boundary curve. |
| Triangle element tags and ordered connectivity | `gmsh.model.mesh.getElements(2, surface_tag)` | Filter Gmsh type 2 (linear 3-node triangle); reject unexpected element types. |
| Hole and symmetry curve entities | `gmsh.model.getEntitiesForPhysicalGroup(1, physical_tag)` | Use the existing named physical groups. |
| Ordered boundary line connectivity | `gmsh.model.mesh.getElements(1, curve_tag)` | Filter type 1 (2-node line). Retain exact edge pairs, not just a node set. |
| Boundary node sets | `gmsh.model.mesh.getNodesForPhysicalGroup(1, physical_tag)` | Useful for checking the node IDs collected from edge connectivity. |
| Missing surface UV | `gmsh.model.getParametrization(2, surface_tag, xyz_flat)` | Verify the result, especially for trimmed boundary nodes. |

Example extraction for a single trimmed B-spline surface (extend to multiple patches using a surface ID):

```python
import numpy as np
import gmsh

node_tags, xyz, uv = gmsh.model.mesh.getNodes(
    2, surface_tag, includeBoundary=True, returnParametricCoord=True
)
xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
if len(uv) != 2 * len(node_tags):
    uv = gmsh.model.getParametrization(2, surface_tag, xyz.ravel())
uv = np.asarray(uv, dtype=float).reshape(-1, 2)
assert len(node_tags) == len(xyz) == len(uv)

node_xyz = {int(a): x for a, x in zip(node_tags, xyz)}
node_uv = {int(a): q for a, q in zip(node_tags, uv)}
triangles = {}
types, tags, conn = gmsh.model.mesh.getElements(2, surface_tag)
for typ, etags, ntags in zip(types, tags, conn):
    if int(typ) != 2:
        raise ValueError(f"Unexpected surface element type {typ}")
    for e, nodes in zip(etags, np.asarray(ntags).reshape(-1, 3)):
        triangles[int(e)] = tuple(map(int, nodes))

# For each physical group of boundary curves:
boundary_edges = set()
for curve in gmsh.model.getEntitiesForPhysicalGroup(1, physical_tag):
    types, tags, conn = gmsh.model.mesh.getElements(1, int(curve))
    for typ, etags, ntags in zip(types, tags, conn):
        if int(typ) != 1:
            raise ValueError(f"Unexpected boundary element type {typ}")
        boundary_edges.update(frozenset(map(int, ab))
                              for ab in np.asarray(ntags).reshape(-1, 2))
```

### 3.1. Verify UV compatibility with the Python B-spline

The Gmsh/OCC surface parametrization is not automatically guaranteed to match the Python surface's parameter convention or knot range. For every node, evaluate the Python surface at the recovered UV and verify

$$
\|\mathbf X(u_a,v_a;\mathbf p_0)-\mathbf X_a^{\mathrm{Gmsh}}\|\leq\varepsilon_{\mathrm{geom}}.
$$

Choose the tolerance based on CAD/mesh tolerances and model length scale; report the maximum mismatch. If this fails, establish the mapping between the parameter conventions, or invert the Python B-spline using a bounded nonlinear least-squares solve with the known XYZ as the target. Do not silently use incompatible UV coordinates. For multiple patches, key UV by `(surface_id, node_id)` and reconcile shared boundary nodes.

Persist this mesh and the UV data as a reference mesh. Do not generate a fresh Gmsh mesh for every plus/minus perturbation; doing so changes the discrete problem. At a new design, regenerate coordinates from the saved UV and retain node IDs and connectivity until a mesh quality or topology change requires remeshing.

### 3.2. Suggested stored arrays

| Array | Shape | Meaning |
|---|---|---|
| `surface_node_ids` | `(Ns,)` | Unique Gmsh tags |
| `surface_xyz0` | `(Ns, 3)` | Initial undeformed mesh coordinates |
| `surface_uv` | `(Ns, 2)` | Python B-spline parameters |
| `triangle_ids` | `(Nt,)` | Original triangle tags |
| `triangle_conn` | `(Nt, 3)` | Ordered node tags or explicitly mapped row indices |
| `boundary_edges_by_group` | dict | Named sets of original node-tag pairs |
| `design_variables` | `(Np,)` records | Control point `(i,j)`, axis `k`, bounds, tied coordinates if any |

Store arrays in `.npz` and metadata/group maps in JSON, or equivalent. Never assume that Gmsh node IDs are contiguous or one-based indices into a NumPy array.

## 4. Generate explicit C3D6 elements and their geometric sensitivities

### 4.1. Through-thickness mapping

Use the existing B-spline midsurface

$$
\mathbf X(u,v;\mathbf p)=\sum_{i,j}N_{i,3}(u)N_{j,3}(v)\mathbf P_{ij}.
$$

Choose $n_t$ layers and fixed thickness coordinates $z_r=-t/2+rt/n_t$, $r=0,\ldots,n_t$. Generate one solid node for each `(surface_node_id, layer_index)`:

$$
\mathbf x_{a,r}=\mathbf X(u_a,v_a)+z_r\mathbf n(u_a,v_a),\qquad
\mathbf n=\frac{\mathbf X_{,u}\times\mathbf X_{,v}}{\|\mathbf X_{,u}\times\mathbf X_{,v}\|}.
$$

Use the same shared node ID for every adjacent wedge that references this pair; do not extrude each triangle independently with duplicate nodes. With consistently oriented triangles $(a,b,c)$ and the extrusion direction aligned with the triangle normal, the wedge ordering for layer $r$ is

```python
wedge_conn = (
    solid_id[a, r], solid_id[b, r], solid_id[c, r],
    solid_id[a, r+1], solid_id[b, r+1], solid_id[c, r+1],
)
```

If orientation is reversed, swap two triangle vertices and the corresponding upper vertices together. Check positive Jacobian determinants at the CalculiX quadrature points and at additional sample locations/corners; check for self-intersections, offset collapse and bad aspect ratios. Reject invalid designs rather than replacing negative determinants with absolute values. Normal extrusion of a trimmed midsurface is an approximation to a drilled solid: it does not in general produce cylindrical walls along the specified hole axes. Freeze such regions for the first implementation and inspect their geometry; exact drilled walls require a different mapping.

### 4.2. Differentiate each solid node

For $p_\ell=P_{ij,k}$, define $R_\ell=N_{i,3}(u)N_{j,3}(v)$ and the midsurface design velocity $\mathbf V_\ell$:

$$
\mathbf V_\ell=\frac{\partial\mathbf X}{\partial p_\ell}=R_\ell\mathbf e_k,
$$

$$
\mathbf V_{\ell,u}=N'_{i,3}(u)N_{j,3}(v)\mathbf e_k,\qquad
\mathbf V_{\ell,v}=N_{i,3}(u)N'_{j,3}(v)\mathbf e_k.
$$

Let $\mathbf c=\mathbf X_{,u}\times\mathbf X_{,v}$ and use a dot to denote differentiation with respect to $p_\ell$ (not time). Then

$$
\dot{\mathbf c}=\mathbf V_{\ell,u}\times\mathbf X_{,v}+\mathbf X_{,u}\times\mathbf V_{\ell,v},\qquad
\dot{\mathbf n}=\frac{(\mathbf I-\mathbf n\mathbf n^T)\dot{\mathbf c}}{\|\mathbf c\|},
$$

$$
\boxed{\dot{\mathbf x}_{a,r}=\mathbf V_\ell(u_a,v_a)+z_r\dot{\mathbf n}(u_a,v_a).}
$$

This is the input geometry derivative for the stiffness kernel. Evaluate the same geometry mapping in the actual mesh writer and in the sensitivity code. For fixed UV and knots, precompute basis values/derivatives per surface node. If a design variable moves several symmetry-linked control points, sum their contributions using the chain rule and the signed coordinate mapping. Merely freezing the midsurface position does not guarantee a fixed extruded node: the normal derivative must vanish as well.

For nodes whose UV changes with design (e.g., intersection of a fixed drilling cylinder and moving surface), the full derivative includes $(\mathbf X_{,u}+z_r\mathbf n_{,u})\dot u_a+(\mathbf X_{,v}+z_r\mathbf n_{,v})\dot v_a$ in addition to the fixed-UV result. This is not implemented by the simplified formula; exclude these design changes initially or derive the trim mapping.

### 4.3. Lift boundary groups to solid faces

The face labels for a C3D6 wedge in CalculiX are:

| Face | Local node numbers | Original triangle edge |
|---|---|---|
| S1 | 1,2,3 | bottom cap |
| S2 | 4,5,6 | top cap |
| S3 | 1,2,5,4 | 1–2 |
| S4 | 2,3,6,5 | 2–3 |
| S5 | 3,1,4,6 | 3–1 |

Reuse the original edge matching logic with `frozenset((a,b))`, etc., to identify the parent triangle and lateral face. Repeat over all thickness layers. Store each group as `(solid_element_id, face_label)` records; derive solid node sets by union of the face nodes. Build the symmetry node set from all layers of the symmetry edges and check that their physical x-coordinate is zero. At symmetry boundaries, extrusion normals must preserve the plane; reject or constrain the geometry to ensure this.

### 4.4. Data passed to CalculiX and the sensitivity kernel

| Array | Shape |
|---|---|
| `solid_node_ids` | `(N,)` |
| `solid_xyz` | `(N, 3)` |
| `solid_conn` | `(Ne, 6)` ordered node IDs, with a row-index view |
| `solid_element_ids` | `(Ne,)` |
| `solid_parent` | `(N, 2)` parent surface node index, layer index |
| `node_sens` | `(N, 3, Np)` or sparse/on-demand equivalent |
| `face_sets`, `node_sets` | named dictionaries |

The dense `node_sens` tensor is optional. B-spline local support permits caching only nonzero contributions; for extruded nodes include both basis values and basis derivatives when finding affected elements.

## 5. CalculiX: baseline structural solution

### 5.1. Input deck changes

Write the actual solid mesh rather than changing `TYPE=S3` on a three-node element record. `*NODE` contains all extruded nodes; `*ELEMENT, TYPE=C3D6` contains six IDs per element. Retain `*MATERIAL`/`*ELASTIC`; replace `*SHELL SECTION` with `*SOLID SECTION`. The thickness is in the mesh, not a section data line.

The following is an illustrative analysis deck, assuming `solid_mesh.inp` defines the `STRUCTURE` element set and the `STRUCTURE_NODES`, `SYMMETRY`, `SUPPORT`, and `LOADED_NODES` node sets. Generate actual node IDs and force entries from the model; the sample forces below are illustrative, not a prescription for your load distribution.

```text
*HEADING
Shank strut: explicit C3D6, linear static
*INCLUDE, INPUT=solid_mesh.inp
*MATERIAL, NAME=STRUT_MATERIAL
*ELASTIC
70000., 0.3
*SOLID SECTION, ELSET=STRUCTURE, MATERIAL=STRUT_MATERIAL
*BOUNDARY
SYMMETRY, 1, 1, 0.
SUPPORT, 1, 3, 0.
*STEP, NLGEOM=NO
*STATIC
*CLOAD
101, 2, -350.
102, 2, -350.
*NODE PRINT, NSET=STRUCTURE_NODES, GLOBAL=YES
U
*NODE PRINT, NSET=SUPPORT, GLOBAL=YES
RF
*NODE FILE
U
*END STEP
```

Use the actual configured material properties and physical supports; a fully fixed hole is only a deliberately simplified verification boundary condition. With solids, symmetry about the yz-plane constrains global DOF 1 only; do not carry over shell rotational constraints to solid nodes. `*CLOAD` entries use the model's actual half-model load if symmetry reduction is used. Verify whether 700 N is the full-model or half-model force before applying it; keep the objective and gradient in the same convention.

### 5.2. Existing reference-node and hole coupling setup

The current hole grouping and reference-node generator can be retained for the solid model. A hole face surface can be written as:

```text
*SURFACE, NAME=HOLE_BOWDEN_1, TYPE=ELEMENT
201, S3
202, S4
```

Populate all face records from Section 4.3. Use your existing `*COUPLING` and `*KINEMATIC` / `*DISTRIBUTING` choice after checking the installed CalculiX version and its requirements. Reference nodes must have unique IDs; any rotations or additional DOFs associated with reference nodes must be handled by that coupling formulation, not by the C3D6 element kernel.

**First verification model:** replace reference-node couplings with fixed global nodal force vectors on selected hole nodes and homogeneous supports. Freeze the nodal load distribution across perturbations. This establishes the element derivative without coupling complications.

**Then restore the existing coupling model:** hold the coupled geometry, reference position and coupling definition fixed with respect to the selected design variables, and verify the gradient again. Fixed node membership alone is not sufficient: rigid offsets and area weights may change with geometry. If the coupling contains nonstructural elements with elastic energy, those elements must also be included in the energy check and stiffness sensitivity. See Section 8.

A force applied via a reference node contributes to compliance at that reference node, not again at the coupled structural nodes. Do not confuse a prescribed force with a reaction force.

### 5.3. Exactly what to extract from CalculiX

Run `ccx -i jobname` (or the installed executable, with a job basename not ending in `.inp`) in a dedicated working directory. Check exit status, solver diagnostics and successful completion of the intended step/increment. Read the final full-load solution, not an intermediate increment or an earlier run's files.

**Required:**

- Global translations `U1,U2,U3` at every solid node. `*NODE PRINT, NSET=STRUCTURE_NODES, GLOBAL=YES` with `U` writes nodal data to `.dat`. `*NODE FILE` with `U` writes displacement fields to `.frd` for postprocessing.
- Displacements of loaded reference nodes, if used. Include a separate `*NODE PRINT, NSET=LOAD_REFS, GLOBAL=YES` followed by `U`. Do not rely on FRD output for nodes that do not belong to solid elements. If external moments are applied, obtain the conjugate rotations from the relevant reference/rotational-node output convention of the installed version and verify their DOF mapping; omit moments initially.
- Exact applied loads and their node/DOF labels, from the deck generator (not inferred from displacement or `RF`).

**Optional for verification:** support forces `RF`, stresses/strain energy for diagnostics, and a global stiffness matrix export. None is required for the elementary gradient. Output precision in the `.dat` or `.frd` file may limit finite-difference comparisons; inspect the actual precision of the chosen format.

Construct `u_by_id: dict[int, ndarray]` and then `U = np.stack([u_by_id[id] for id in solid_node_ids])`, shape `(N,3)`. Validate that every required ID is present, no records are ambiguous, the selected load case is correct, and prescribed translations are satisfied. Do not silently insert zeros for missing free DOFs. Compute compliance independently from the external loads:

$$
J=\sum_{a\ \mathrm{loaded}}\mathbf f_a\cdot\mathbf d_a.
$$

When using only `CLOAD` with zero prescribed displacements, this is the entire objective. For a reference load, use the reference displacement and the external force. With an ideal workless, fixed coupling, the solid strain energy should satisfy $J=2U_{\mathrm{strain}}$.

## 6. Python: implement the analytical C3D6 stiffness kernel

### 6.1. Reference element and quadrature

Use natural coordinates $(\xi,\eta,\zeta)$, with $\xi,\eta\geq0$, $\xi+\eta\leq1$, $-1\leq\zeta\leq1$. Define $L=(1-\xi-\eta,\xi,\eta)$ and $b_\pm=(1\pm\zeta)/2$.

$$
(H_1,H_2,H_3)=b_-L,\qquad (H_4,H_5,H_6)=b_+L.
$$

The CalculiX C3D6 rule uses $q_\pm=(1/3,1/3,\pm1/\sqrt{3})$ and $w_\pm=1/2$. The weights sum to 1, the volume of the reference wedge. Match the solver's rule rather than selecting a higher-order quadrature rule simply because it is more accurate. Otherwise the analytical derivative will correspond to a different discrete model.

Use a row-per-node gradient matrix `Ghat[a,:] = [H_a,xi, H_a,eta, H_a,zeta]`. A compact implementation is:

```python
def wedge_gradients(xi, eta, zeta):
    L = np.array([1-xi-eta, xi, eta])
    dL = np.array([[-1., -1.], [1., 0.], [0., 1.]])
    return np.vstack((
        np.column_stack((0.5*(1-zeta)*dL, -0.5*L)),
        np.column_stack((0.5*(1+zeta)*dL,  0.5*L)),
    ))  # (6, 3)

quadrature = [(wedge_gradients(1/3, 1/3, z), 0.5)
              for z in (-1/np.sqrt(3), 1/np.sqrt(3))]
```

### 6.2. Material matrix

Use the global engineering-strain order $(\epsilon_{xx},\epsilon_{yy},\epsilon_{zz},\gamma_{xy},\gamma_{yz},\gamma_{zx})$ with $\gamma_{ij}=2\epsilon_{ij}$. Use the matching stress order $(\sigma_{xx},\sigma_{yy},\sigma_{zz},\tau_{xy},\tau_{yz},\tau_{zx})$.

$$
\lambda=\frac{E\nu}{(1+\nu)(1-2\nu)},\qquad \mu=\frac{E}{2(1+\nu)}.
$$

$$
\mathbf D=\begin{bmatrix}
\lambda+2\mu&\lambda&\lambda&0&0&0\\
\lambda&\lambda+2\mu&\lambda&0&0&0\\
\lambda&\lambda&\lambda+2\mu&0&0&0\\
0&0&0&\mu&0&0\\
0&0&0&0&\mu&0\\
0&0&0&0&0&\mu
\end{bmatrix}.
$$

```python
def isotropic_D(E, nu):
    if E <= 0 or not -1 < nu < 0.5:
        raise ValueError("Invalid elastic constants")
    lam = E*nu/((1+nu)*(1-2*nu))
    mu = E/(2*(1+nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[:3, :3] += 2*mu*np.eye(3)
    D[3:, 3:] = mu*np.eye(3)
    return D
```

### 6.3. Element geometry and physical gradients

For an element, `Xe.shape == (6,3)` contains ordered physical nodes. `dXe.shape == (6,3)` contains their derivatives for one $p_\ell$. At each quadrature point,

$$
\mathbf A_e=\sum_{a=1}^6\mathbf x_a(\nabla_\xi H_a)^T,\qquad
\dot{\mathbf A}_e=\sum_{a=1}^6\dot{\mathbf x}_a(\nabla_\xi H_a)^T,
$$

$$
j_e=\det\mathbf A_e,\qquad
\dot j_e=j_e\operatorname{tr}(\mathbf A_e^{-1}\dot{\mathbf A}_e),
$$

$$
\nabla_xH_a=\mathbf A_e^{-T}\nabla_\xi H_a,\qquad
\frac{\partial\nabla_xH_a}{\partial p_\ell}=-\mathbf A_e^{-T}\dot{\mathbf A}_e^T\nabla_xH_a.
$$

Use `np.linalg.solve` for the small 3-by-3 systems rather than explicitly computing inverses. With row gradients `Ghat` and `G`, the implementation is

```python
A = Xe.T @ Ghat
Adot = dXe.T @ Ghat
j = np.linalg.det(A)
if not np.isfinite(j) or j <= 0:
    raise ValueError("Invalid wedge Jacobian")
G = np.linalg.solve(A.T, Ghat.T).T
Gdot = -np.linalg.solve(A.T, Adot.T @ G.T).T
jdot = j * np.trace(np.linalg.solve(A, Adot))
```

Also reject poorly conditioned Jacobians using a scale-aware quality test; a positive determinant alone is not enough.

### 6.4. Strain-displacement matrix and stiffness

For each node $a$, write $g_x=H_{a,x}$, $g_y=H_{a,y}$, $g_z=H_{a,z}$. The nodal block is

$$
\mathbf B_a=\begin{bmatrix}g_x&0&0\\0&g_y&0\\0&0&g_z\\g_y&g_x&0\\0&g_z&g_y\\g_z&0&g_x\end{bmatrix},\qquad
\mathbf B_e=[\mathbf B_1\;\cdots\;\mathbf B_6].
$$

The derivative is the same construction applied to `Gdot`. The quadrature stiffness and stiffness derivative are

$$
\mathbf K_e=\sum_q w_q j_e\mathbf B_e^T\mathbf D\mathbf B_e,
$$

$$
\boxed{\dot{\mathbf K}_e=\sum_qw_q\left[j_e(\dot{\mathbf B}_e^T\mathbf D\mathbf B_e+\mathbf B_e^T\mathbf D\dot{\mathbf B}_e)+\dot j_e\mathbf B_e^T\mathbf D\mathbf B_e\right].}
$$

Reference implementation (NumPy only):

```python
def B_matrix(G):
    B = np.zeros((6, 18))
    for a, (gx, gy, gz) in enumerate(G):
        B[:, 3*a:3*a+3] = [
            [gx, 0, 0], [0, gy, 0], [0, 0, gz],
            [gy, gx, 0], [0, gz, gy], [gz, 0, gx],
        ]
    return B


def wedge_stiffness(Xe, D, dXe=None):
    """Xe: (6,3); dXe: derivative of Xe for one design variable."""
    K = np.zeros((18, 18))
    Kdot = None if dXe is None else np.zeros_like(K)
    for Ghat, w in quadrature:
        A = Xe.T @ Ghat
        j = np.linalg.det(A)
        if not np.isfinite(j) or j <= 0:
            raise ValueError("Invalid wedge Jacobian")
        G = np.linalg.solve(A.T, Ghat.T).T
        B = B_matrix(G)
        Q = B.T @ D @ B
        K += w*j*Q
        if dXe is not None:
            Adot = dXe.T @ Ghat
            jdot = j*np.trace(np.linalg.solve(A, Adot))
            Gdot = -np.linalg.solve(A.T, Adot.T @ G.T).T
            Bdot = B_matrix(Gdot)
            R = Bdot.T @ D @ B
            Kdot += w*(j*(R + R.T) + jdot*Q)
    return K, Kdot
```

The use of `R + R.T` assumes symmetric $\mathbf D$. This kernel computes the ordinary displacement-based, linear elastic C3D6 formulation; compare it against the specific installed CalculiX executable before assuming equivalence to machine precision. Do not apply this kernel directly to the original S3 mesh.

## 7. Compute the gradient using the baseline displacement solution

For each element, gather all six node displacements in the exact connectivity order used for the stiffness calculation. Flatten in node-major order (`ux1, uy1, uz1, ..., ux6, uy6, uz6`). The element contribution for each design variable is

$$
g_{e\ell}=-\mathbf d_e^T\dot{\mathbf K}_e\mathbf d_e,\qquad g_\ell=\sum_e g_{e\ell}.
$$

A direct implementation, with `conn_rows` containing row indices into `X`, `U` and `dXdp`, is

```python
def compliance_gradient(X, U, conn_rows, D, dXdp):
    n_design = dXdp.shape[2]
    grad = np.zeros(n_design)
    energy = 0.0
    for rows in conn_rows:
        Xe = X[rows]
        de = U[rows].reshape(18)
        Ke, _ = wedge_stiffness(Xe, D)
        energy += 0.5*(de @ Ke @ de)
        dX_e = dXdp[rows]  # (6, 3, n_design)
        active = np.flatnonzero(np.any(dX_e != 0, axis=(0, 1)))
        for ell in active:
            _, dKe = wedge_stiffness(Xe, D, dX_e[:, :, ell])
            grad[ell] -= de @ dKe @ de
    return grad, energy
```

For production, avoid recomputing $\mathbf A_e$, $j_e$, $\mathbf B_e$ and the baseline strain for every variable. Cache them once per quadrature point. In fact, if only the compliance gradient is required, the entire $18\times18$ derivative matrix need not be formed. Define $\epsilon=\mathbf B_e\mathbf d_e$, $\sigma=\mathbf D\epsilon$, and $\dot\epsilon=\dot{\mathbf B}_e\mathbf d_e$ while **holding the baseline nodal coefficients fixed**. Then

$$
g_{e\ell}=-\sum_qw_q\left[2j_e\dot\epsilon^T\sigma+\dot j_e\epsilon^T\sigma\right].
$$

This is algebraically identical to contracting $\dot{\mathbf K}_e$ with the baseline displacement. It is not necessary to retrieve stress from CalculiX; it is reconstructed locally. Retain the full element derivative implementation for debugging and future stiffness-based solvers.

## 8. Loads and constraints that depend on the design

The simple gradient is exact for the discrete model when the force vector and admissible displacement mapping are fixed. Let $\mathbf d=\mathbf T(\mathbf p)\mathbf q$ be the full displacement vector expressed in independent DOFs $\mathbf q$ using a homogeneous constraint mapping. For ideal linear constraints,

$$
\mathbf K_r=\mathbf T^T\mathbf K\mathbf T,\qquad \mathbf f_r=\mathbf T^T\mathbf f,\qquad \mathbf K_r\mathbf q=\mathbf f_r.
$$

The general compliance derivative is

$$
\boxed{\dot J=2\mathbf q^T\dot{\mathbf f}_r-\mathbf q^T\dot{\mathbf K}_r\mathbf q,}
$$

where

$$
\dot{\mathbf K}_r=\dot{\mathbf T}^T\mathbf K\mathbf T+\mathbf T^T\dot{\mathbf K}\mathbf T+\mathbf T^T\mathbf K\dot{\mathbf T},\qquad
\dot{\mathbf f}_r=\dot{\mathbf T}^T\mathbf f+\mathbf T^T\dot{\mathbf f}.
$$

If $\mathbf T$ is fixed but forces change, add $2\mathbf d^T\dot{\mathbf f}$ to the basic stiffness contraction. With both fixed, the original expression follows. Include reference DOFs and any additional stiffness in the full system when modeling couplings. Nonzero prescribed displacements require an affine constraint treatment and are excluded here.

Examples of geometry dependence in the existing pipeline:

| Feature | What can change | Initial treatment |
|---|---|---|
| Normal/tributary hole forces | Direction, area or arc-length weights, force normalization | Freeze actual nodal force vector, or analytically differentiate the force-generation algorithm |
| Kinematic reference-node coupling | Lever arms relative to reference point, constraint coefficients | Keep coupled node coordinates and reference location fixed |
| Distributing coupling | Surface area weights and reference offsets | Keep the entire coupled geometry and weighting fixed |
| Fixed drilling axis with moving B-spline | UV of hole boundary and actual wall geometry | Freeze affected control-point variables or derive the intersection mapping |
| Symmetry | Node membership or normal alignment | Preserve yz-plane and identical constrained DOFs |
| Material axes following surface | Constitutive matrix in global coordinates | Use isotropic material initially; later add $\mathbf B^T\dot{\mathbf D}\mathbf B j$ |

A fixed force magnitude and direction at a reference node does not by itself guarantee a fixed reduced force vector when the coupling changes. Validate the full reference-node setup by finite differences before using the analytical gradient in optimization.

## 9. Do we need a separate solver?

### 9.1. Recommended minimum: CalculiX + NumPy

At each design iteration, CalculiX solves equilibrium with an available direct solver (use the installed default initially). NumPy performs small local Jacobian solves and dense element operations. No separate global solve is needed to obtain the compliance gradient. For multiple load cases, solve each case and sum their weighted objective and gradient contributions; the stiffness kernel can be reused at the same geometry.

### 9.2. Optional independent SciPy sparse equilibrium solver

Implement this to validate that the Python element formulation matches CalculiX, and to support later iterative solver experiments. Start with direct nodal loads and zero prescribed DOFs, without MPCs. Assemble the global sparse matrix using COO triplets and convert to CSR. For three DOFs per structural node, `edofs = (3*rows[:,None] + np.arange(3)).ravel()`.

```python
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def assemble_K(X, conn_rows, D):
    ii, jj, vv = [], [], []
    for rows in conn_rows:
        Ke, _ = wedge_stiffness(X[rows], D)
        dofs = (3*rows[:, None] + np.arange(3)).ravel()
        ii.extend(np.repeat(dofs, 18))
        jj.extend(np.tile(dofs, 18))
        vv.extend(Ke.ravel())
    return coo_matrix((vv, (ii, jj)), shape=(3*len(X),)*2).tocsr()

K = assemble_K(X, conn_rows, D)
# f: (3*N,) external nodal forces; fixed_dofs: zero-based constrained indices
free = np.setdiff1d(np.arange(K.shape[0]), fixed_dofs)
u = np.zeros(K.shape[0])
Kff = K[free][:, free]
u[free] = spsolve(Kff, f[free])
```

Compare with CalculiX on the same mesh, material, load and boundary conditions. For fixed multipoint constraints, assemble the corresponding transformation $T$ and solve $T^TKT$; simply deleting dependent DOFs is wrong. A reference node not attached to any structural element cannot be introduced as an unconstrained, zero-stiffness DOF in an ordinary solid-only solve. For a correctly constrained SPD reduced matrix, `scipy.sparse.linalg.cg` with an SPD preconditioner is an optional iterative alternative. Do not assume CG will work for a singular, unstable or indefinite system. For a multiplier-based indefinite KKT system, use a suitable indefinite-system solver (e.g. MINRES if symmetric with an appropriate preconditioner).

If exact global matrix export from CalculiX becomes useful, investigate the version-specific `*FREQUENCY, SOLVER=MATRIXSTORAGE` workflow and equation-number mapping separately. It is not needed here and must not be assumed to export the unconstrained matrix or the same DOF ordering as the `.frd` file.

### 9.3. Optimization is a separate operation

The sensitivity kernel returns $\nabla J$; it does not itself determine a globally optimal geometry. A bound-constrained optimizer (e.g. L-BFGS-B) or a constrained optimizer can use this gradient. Keep equilibrium solves and design updates separate. If mass/volume limits are needed, calculate $V=\sum_{e,q}w_qj_e$, $\partial V/\partial p_\ell=\sum_{e,q}w_q\dot j_e$ using the same mesh mapping; multiply by density for mass. Physical volume accuracy still depends on the geometry and integration rule. Minimum compliance without a material constraint may favor adding material or increasing geometric section depth. Use the appropriate project design constraints rather than treating the objective alone as sufficient.

## 10. Verification and acceptance tests

Use a small flat extruded triangular mesh first, then a curved B-spline strip, then the full strut. The following are suggested engineering checks, not measured results from the existing model.

| Test | Procedure | Acceptance criterion / diagnostic |
|---|---|---|
| Geometry reconstruction | Compare Python surface evaluation to Gmsh XYZ | Within documented CAD tolerance |
| Solid node derivative | Central difference the actual coordinate-generation function at fixed UV | Relative agreement around $10^{-6}$ for a well-scaled smooth example, with step-size study |
| Reference interpolation | Check partition of unity, sum of shape gradients = 0, linear field reproduction | Near floating-point precision |
| Wedge stiffness | Check symmetry and rigid translation/rotation modes | Symmetric; rigid modes produce negligible elastic energy; detect additional mechanisms |
| Element derivative | Compare analytical `Kdot` to central difference of `wedge_stiffness` | Relative Frobenius error typically $10^{-6}$ or better on well-conditioned tests |
| Baseline equilibrium | Compare SciPy and CalculiX free displacements and compliance | Agreement within solver/output precision and a documented tolerance |
| Energy | Compare $\sum_e d_e^T K_e d_e$ to $J$ | Agreement for zero prescribed displacements and ideal workless constraints; discrepancies signal formulation/DOF/load mismatch |
| Whole-model gradient | Compare analytical directional derivative with finite differences of full CalculiX runs | Agreement over a step-size plateau; aim for $10^{-3}$ relative or better where output precision permits |
| Coupled model | Repeat gradient check after restoring existing reference loads | No missing force/constraint derivatives |
| Mesh convergence | Refine in-plane mesh and thickness layers independently | Stable compliance, displacements and representative gradient components/directions |

For the element test:

```python
Ke, analytic = wedge_stiffness(Xe, D, dXe)
Kplus, _ = wedge_stiffness(Xe + h*dXe, D)
Kminus, _ = wedge_stiffness(Xe - h*dXe, D)
fd = (Kplus - Kminus)/(2*h)
error = np.linalg.norm(analytic-fd) / max(
    np.linalg.norm(analytic), np.linalg.norm(fd), 1e-14
)
```

For the complete system, choose an admissible normalized design direction $\mathbf v$, regenerate solid coordinates using the original UV/layer map and run CalculiX at $\mathbf p\pm h\mathbf v$. Use exactly the same force/constraint rules and connectivity as in the baseline. Compare

$$
\nabla J^T\mathbf v\quad\text{to}\quad\frac{J(\mathbf p+h\mathbf v)-J(\mathbf p-h\mathbf v)}{2h}.
$$

Test several design directions and a logarithmic range of steps (for mm-scale coordinates, e.g. $10^{-1}$ to $10^{-5}$ mm, subject to design bounds and mesh validity). Large $h$ introduces truncation error; small $h$ amplifies output rounding and solver error. For near-zero derivatives report absolute error as well. Verify an unconstrained interior perturbation first; use one-sided differences near active bounds if needed. Remeshing is a separate convergence experiment, not a valid finite-difference check of the fixed-mesh discrete derivative.

## 11. Proposed integration into the existing codebase

The following module names are suggestions; adapt them to the current package organization. Keep the geometry and FEA modules independent of the optimizer.

```text
existing geometry / B-spline evaluator
    + basis first derivatives and design-velocity evaluation
existing hole projection and trimming
    (retain; freeze relevant design regions initially)
existing Gmsh meshing / physical group generation
    + export stable node UV, IDs, connectivity and named edges
solid_mesh.py
    build_wedge_mesh(reference_surface_mesh, surface, thickness, layers)
    build_solid_boundary_groups(...)
    evaluate_solid_node_sensitivities(...)
existing CalculiX deck generator
    + C3D6 connectivity, SOLID SECTION, solid face/node sets
    + nodal U and loaded reference-node output
existing solver runner / new results reader
    run_calculix(...)
    read_nodal_displacements(...)
    evaluate_compliance(...)
sensitivity/c3d6.py
    wedge_gradients(...)
    isotropic_D(...)
    B_matrix(...)
    wedge_stiffness(...)
sensitivity/compliance.py
    compliance_gradient(...)
    optional volume and mass sensitivities
verification/
    element finite-difference tests
    baseline SciPy / CalculiX comparison
    full-gradient and mesh convergence tests
```

Suggested configuration additions (example values, not current project settings):

```yaml
mesh:
  element_type: C3D6
  thickness_layers: 3
  preserve_connectivity: true
analysis:
  geometric_nonlinearity: false
  sensitivity:
    enabled: true
    method: analytical
    fixed_nodal_loads: true
    freeze_coupled_geometry: true
    verify_gradient: true
```

The number of layers is a starting point only; select it by convergence testing. Enforce the stated flags in code instead of relying on configuration names to establish the assumptions.

A design-evaluation interface could return `J`, `grad_J`, `volume`, `grad_volume`, diagnostic errors and the baseline displacement field, all tagged with the same geometry/mesh/load-case identifier. A stiffness derivative should never be combined with a displacement solution from another design or a differently ordered mesh.

### 11.1. Implementation order

- [ ] Recover and verify Python-compatible surface UV from Gmsh.
- [ ] Generate C3D6 mesh, parent mappings, positive Jacobians and lifted physical groups.
- [ ] Change section and symmetry definitions; solve a simple fixed-nodal-force model in CalculiX.
- [ ] Parse all structural translations and compute external compliance.
- [ ] Implement the wedge stiffness and derivative kernels; verify each with finite differences.
- [ ] Implement and verify extruded nodal coordinate sensitivities (including normal derivatives).
- [ ] Validate baseline element energy and independent sparse equilibrium against CalculiX.
- [ ] Calculate the full control-point gradient; verify directional derivatives on a curved B-spline mesh.
- [ ] Restore the reference-node/hole coupling configuration and verify again with fixed coupling geometry.
- [ ] Run thickness/in-plane convergence studies and document the admissible design region.
- [ ] Integrate objective and gradient with the optimization driver only after these checks pass.

## 12. References and implementation conventions

Software documentation used to establish the API, element and deck conventions (check against the installed versions):

- [Gmsh API reference](https://www.gmsh.info/doc/texinfo/gmsh.html) — `getNodes`, `getElements`, `getParametrization`, physical groups.
- [CalculiX 2.18: C3D6 wedge](https://feacluster.com/CalculiX/ccx_2.18/doc/ccx/node36.html) — element type, integration points and limitations.
- [CalculiX source: shape6w.f](https://github.com/Dhondtguido/CalculiX/blob/master/src/shape6w.f) — wedge shape function convention.
- [CalculiX source: gauss.f](https://github.com/Dhondtguido/CalculiX/blob/master/src/gauss.f) — `gauss3d7`, `weight3d7` quadrature arrays.
- [CalculiX 2.18: DLOAD](https://www.feacluster.com/CalculiX/ccx_2.18/doc/ccx/node257.html) — solid wedge face numbering.
- [CalculiX 2.18: NODE PRINT](https://feacluster.com/CalculiX/ccx_2.18/doc/ccx/node307.html) and [NODE FILE](https://feacluster.com/CalculiX/ccx_2.18/doc/ccx/node305.html) — displacement and diagnostic output.
- [CalculiX 2.18: COUPLING](https://www.feacluster.com/CalculiX/ccx_2.18/doc/ccx/node241.html) and [coupling theory](https://feacluster.com/CalculiX/ccx_2.18/doc/ccx/node133.html) — constraint behavior and reference nodes.
- [CalculiX 2.18 manual](https://www.feacluster.com/CalculiX/ccx_2.18/doc/ccx/) — full input syntax and solver options.

The equations above follow the linear-elastic, isoparametric stiffness and compliance-sensitivity derivation developed for this project. The proposed Python snippets are reference implementations; the installed CalculiX formulation, mesh quality, coupling behavior and actual repository interfaces still require the verification described in Section 10.
