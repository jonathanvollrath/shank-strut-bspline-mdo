# B-spline cantilever: a minimal shape-optimization verification case

**Purpose:** Check the control-net → surface → triangular mesh → linear elastic analysis → compliance sensitivity → bounded optimization loop before applying it to the shank strut. This is deliberately a one-variable, known-answer problem, not a minimum-mass beam design.

**Execution status:** The numerical results below were obtained by running `benchmark.py` (NumPy/SciPy, independent constant-strain triangular plane-stress FEA). The original shank-strut repository, Gmsh and CalculiX executables were not available in the execution environment; installing the latter two was blocked by network/DNS access. The supplied Gmsh generator and CalculiX inputs are provided for local verification, not represented as successfully executed. The benchmark preserves the geometry/mesh/deck/analysis workflow, but is not a tested drop-in integration with the original code.

## 1. Physical model

Use a flat, rectangular cantilever in the global XY plane. The load bends the beam **in the plane of the surface**, not out of the plane. Increasing its vertical depth therefore increases the bending moment of inertia. The surface has a constant out-of-plane thickness.

```text
                   y ↑
        fixed end    │                     free end
                ║ ┌───────────────────────────┐
                ║ │                           │
                ║ │---------------------------●  (L, 0, 0)
                ║ │                           │  ↓ F = 5 N
                ║ └───────────────────────────┘
                  x = 0        x →           x = L

                h = 20 + 2p mm; thickness t = 2 mm in z
```

Use N, mm, MPa throughout.

| Quantity | Value |
|---|---:|
| Length L | 300 mm |
| Initial vertical depth h₀ | 20 mm |
| Out-of-plane thickness t | 2 mm |
| Young's modulus E | 70,000 MPa |
| Poisson ratio ν | 0.30 |
| Point load magnitude F | 5 N |
| Point load location | (300, 0, 0) mm |
| Load direction | (0, −1, 0) |
| Design-variable bounds | −2 ≤ p ≤ 2 mm |
| Model | Small-displacement, linear elastic, isotropic |
| Constraint | Entire x = 0 edge fixed |
| Objective | Minimize compliance C = fᵀq |

No holes, spiders, symmetry boundary conditions, contact, body forces, or mass constraint. The clamp is applied to the whole root edge in each design; its depth is allowed to change, while the root x-coordinate and tip load location are fixed. Adding a volume constraint or prescribing an unchanged root outline would define a different optimization problem.

## 2. B-spline surface and control net

Use a tensor-product, degree-(3,3), nonrational B-spline with four control points in each direction (16 total). The full knot vectors are

```text
U = V = [0, 0, 0, 0, 1, 1, 1, 1]
```

For Gmsh/OpenCASCADE these are unique knots `[0, 1]` and multiplicities `[4, 4]` in both directions. All weights equal 1.

Let i,j = 0,1,2,3; i is longitudinal and j is vertical. The control points are

$$
\mathbf P_{ij}(p)=\begin{bmatrix}iL/3\\ (2j/3-1)(h_0/2+p)\\0\end{bmatrix}.
$$

The B-spline is

$$
\mathbf S(u,v;p)=\sum_{i=0}^3\sum_{j=0}^3 N_{i,3}(u)N_{j,3}(v)\mathbf P_{ij}(p),\qquad (u,v)\in[0,1]^2.
$$

Because the control-point coordinates are equally spaced and the cubic basis reproduces affine functions, this particular spline is exactly

$$
\mathbf S(u,v;p)=[Lu,\ (2v-1)(h_0/2+p),\ 0]^T.
$$

This deliberately avoids any geometric approximation in the analytical reference. Every row in the following table is repeated at x = 0, 100, 200, 300 mm, with z = 0.

| j | Baseline y (mm) | Optimized y (mm) | Change (mm) | ∂Pᵧ/∂p |
|---:|---:|---:|---:|---:|
| 0 | −10 | −12 | −2 | −1 |
| 1 | −10/3 | −4 | −2/3 | −1/3 |
| 2 | 10/3 | 4 | 2/3 | 1/3 |
| 3 | 10 | 12 | 2 | 1 |

All x,z coordinates remain constant. The only permitted control-point motion is vertical, and no control point moves more than 2 mm. The 16 vertical coordinates are tied to a single scalar p, rather than optimized independently. This is intentional: it makes the optimum exactly predictable. The CSVs use the shank-strut-style column names with zero-based u/v indices and one-based point IDs; `is_design_var=1` denotes membership in the tied design, **not** permission to move x, z or independently change y. Enforce the formula above in the parameter-update routine.

The geometry derivative at a mesh node with fixed parametric coordinates is

$$
\frac{\partial\mathbf S}{\partial p}=[0,2v-1,0]^T.
$$

For this first test, use identical parametric node positions and element connectivity for all designs. No mesh sensitivity due to changing topology is involved.

## 3. Analytical expected result

For an Euler–Bernoulli cantilever with a transverse point force at its free end,

$$
h(p)=20+2p,\qquad I(p)=\frac{th(p)^3}{12},\qquad
u_y(L)=-\frac{FL^3}{3EI(p)}.
$$

With f_y = −F, compliance is positive:

$$
C(p)=f_y u_y(L)=\frac{4F^2L^3}{Et(20+2p)^3}.
$$

The derivative is

$$
\frac{dC}{dp}=-\frac{6C(p)}{20+2p}<0.
$$

Therefore the analytical beam-theory global optimum is simply **p* = +2 mm**, at the upper bound. There is no interior stationary point. The gradient should remain negative at the optimum: the upper bound prevents further improvement, so the projected gradient is zero.

| Analytical quantity | Baseline p=0 | Optimum p=2 |
|---|---:|---:|
| h (mm) | 20 | 24 |
| I (mm⁴) | 1,333.333333 | 2,304 |
| Tip U2 (mm) | −0.482142857 | −0.279017857 |
| Compliance (N·mm) | 2.410714286 | 1.395089286 |
| dC/dp (N) | −0.723214286 | −0.348772321 |
| Volume (mm³) | 12,000 | 14,400 |

$$
\frac{C(2)}{C(0)}=\left(\frac{20}{24}\right)^3=0.578703704.
$$

Expected improvement: **42.12963%**. This comes with 20% more volume/mass at constant density. This is a verification case for stiffness optimization under box constraints, not an efficiency claim. Beam theory neglects shear deformation and local 2D stress effects at the clamp and load.

## 4. FEA setup and correspondence to the shank-strut pipeline

| Pipeline stage | Benchmark implementation |
|---|---|
| Control-net definition | `control_net(p)`; same-style CSVs |
| Surface evaluation | `surface()` using cubic SciPy B-spline basis; optional OCC `addBSplineSurface` |
| Meshing | Uniform parametric triangular grid; optional Gmsh transfinite surface |
| Physical groups | `structure`, `root`, `free_end` in Gmsh; `STRUCTURE`, `ROOT`, `TIP` in exported decks |
| Element type | CPS3 (3-node plane stress) for the independent in-plane check; optional S3 shell deck |
| Material/section | Isotropic aluminum-like elastic constants; constant 2 mm thickness |
| Boundary | ROOT, translations 1–2 fixed in CPS3; all six root DOFs fixed in S3 |
| Load | Exactly one node at (300,0,0), U2 load = −5 N |
| Output | Tip displacement, reactions, compliance; independent element derivative |
| Optimizer | SciPy L-BFGS-B, analytic discrete derivative, bound −2 ≤ p ≤ 2 |

**Why CPS3?** The benchmark is flat with purely in-plane loading, so plane stress avoids shell rotational DOFs and isolates the geometry derivative in a simple element stiffness. It is a conscious simplification of the shank strut's S3 shell analysis. The included S3 decks allow a separate check using the current shell convention. CalculiX internally expands its CPS3/S3 elements; exact agreement with the independent CST implementation is not guaranteed. For shell input use `*SHELL SECTION`; for CPS3 use `*SOLID SECTION` with the thickness line.

The main reference mesh has 180 intervals along u and 12 along v. Each parametric cell is divided into two counterclockwise three-node triangles. That yields 2,353 nodes and 4,320 triangles. Using an even number of vertical intervals ensures a node exactly at the tip center. Mesh IDs are stable as p changes, allowing the load vector and constrained DOF set to remain fixed. In the optional Gmsh mesher the diagonal orientation may differ.

### Example analysis deck (CPS3)

```text
*INCLUDE, INPUT=baseline_mesh.inp
*MATERIAL, NAME=ALUMINUM
*ELASTIC
70000., 0.3
*SOLID SECTION, ELSET=STRUCTURE, MATERIAL=ALUMINUM
2.
*BOUNDARY
ROOT, 1, 2, 0.
*STEP
*STATIC
*CLOAD
TIP, 2, -5.
*NODE PRINT, NSET=TIP
U
*NODE PRINT, NSET=ROOT
RF
*END STEP
```

The full decks also contain a heading and displacement file-output request. For S3, select the corresponding `_shell.inp` analysis/mesh pair. Neither has been run with CalculiX here.

## 5. Exact discrete sensitivity used for optimization

The independent solver assembles the small-strain plane-stress CST element stiffness

$$
K_e(p)=t A_e(p) B_e(p)^T D B_e(p),
$$

where B contains constant shape-function gradients and D is the isotropic plane-stress constitutive matrix (engineering shear strain):

$$
D=\frac{E}{1-\nu^2}\begin{bmatrix}1&\nu&0\\\nu&1&0\\0&0&(1-\nu)/2\end{bmatrix}.
$$

For fixed load and fixed constrained DOF identities, solve the reduced system Kq=f. Differentiate it and use symmetry to eliminate dq/dp:

$$
\frac{dC}{dp}=-\mathbf q^T\frac{dK}{dp}\mathbf q
=-\sum_e\mathbf q_e^T\frac{dK_e}{dp}\mathbf q_e.
$$

This is precisely an elementwise contribution summed over the entire mesh. Differentiating Kₑ gives

$$
\frac{dK_e}{dp}=t\left[\frac{dA_e}{dp}B_e^T D B_e+A_e\left(\frac{dB_e^T}{dp}DB_e+B_e^TD\frac{dB_e}{dp}\right)\right].
$$

Here all element coordinates undergo the same vertical scaling; h'=2. Therefore

$$
\frac{dA_e}{dp}=\frac{2}{h}A_e,\qquad
\frac{d}{dp}\left(\frac{\partial N_a}{\partial x}\right)=0,\qquad
\frac{d}{dp}\left(\frac{\partial N_a}{\partial y}\right)=-\frac{2}{h}\frac{\partial N_a}{\partial y}.
$$

Use those expressions to form dBₑ/dp. This is the exact derivative of the discrete CST stiffness with respect to p, not a derivative of the beam-theory approximation. It includes both the integration-domain/area derivative and the shape-gradient derivative. The applied force is design independent, so df/dp=0. This particular tied-variable test does not exercise general independent control-point sensitivities or shell bending sensitivities.

For a check, independently compute the central finite difference

$$
C'_{FD}(0)\approx\frac{C(0+10^{-3})-C(0-10^{-3})}{2\times10^{-3}}.
$$

## 6. Executed numerical results

### Baseline and optimized geometry

| Quantity | Baseline | Optimized |
|---|---:|---:|
| p (mm) | 0 | 2 |
| h (mm) | 20 | 24 |
| Tip U2 (mm) | −0.471818061 | −0.274063641 |
| Compliance (N·mm) | 2.359090307 | 1.370318204 |
| Strain energy (N·mm) | 1.179545153 | 0.685159102 |
| dC/dp (N) | −0.702625485 | −0.340320479 |
| Vertical root reaction (N) | 5.000000 | 5.000000 |
| Free-DOF residual norm (N) | 9.88e−10 | 5.51e−10 |
| Compliance difference vs beam theory | −2.1414% | −1.7756% |

**Measured compliance reduction: 41.91328%.** The prediction was 42.12963%, a difference of 0.21635 percentage points. Both baseline and optimized numerical displacements and compliance are slightly below beam theory on this mesh. The reaction balances the applied force and compliance equals twice the strain energy, as required for the linear static problem.

### Optimizer history

The objective supplied to L-BFGS-B was C(p)/C(0), with the consistently scaled exact derivative. Starting from p=0, the optimizer reported successful convergence using the projected-gradient test in two iterations and three objective/gradient evaluations.

| Evaluation | p (mm) | Compliance (N·mm) |
|---:|---:|---:|
| 1 | 0.000000 | 2.359090307 |
| 2 | 0.297837 | 2.161617756 |
| 3 | 2.000000 | 1.370318204 |

Independent parameter sweep (same mesh):

| p (mm) | C (N·mm) | dC/dp (N) |
|---:|---:|---:|
| −2.0 | 4.582570 | −1.702419 |
| −1.5 | 3.826746 | −1.339009 |
| −1.0 | 3.228319 | −1.067486 |
| −0.5 | 2.748406 | −0.861360 |
| 0.0 | 2.359090 | −0.702625 |
| 0.5 | 2.039982 | −0.578801 |
| 1.0 | 1.775954 | −0.481072 |
| 1.5 | 1.555624 | −0.403115 |
| 2.0 | 1.370318 | −0.340320 |

### Gradient verification

| Method at p=0 | dC/dp (N) |
|---|---:|
| Exact discrete derivative | −0.702625485435 |
| Central finite difference (step 0.001 mm) | −0.702625318101 |
| Absolute difference | 1.67334e−7 |
| Relative difference | 2.38155e−5% |

The numerical gradient check passes comfortably. Do not compare the discrete derivative only to the beam-theory derivative: their difference includes the model and discretization error.

### Mesh refinement

The following actual runs use the same parametric mesh construction, material, loads and boundary conditions for both designs.

| Intervals u × v | Triangles | C baseline | C optimum | Baseline difference vs EB | Optimum difference vs EB |
|---|---:|---:|---:|---:|---:|
| 60 × 4 | 480 | 1.986172 | 1.172259 | −17.611% | −15.972% |
| 120 × 8 | 1,920 | 2.291580 | 1.334900 | −4.942% | −4.314% |
| 180 × 12 | 4,320 | 2.359090 | 1.370318 | −2.141% | −1.776% |
| 240 × 16 | 7,680 | 2.383762 | 1.383225 | −1.118% | −0.850% |
| 360 × 24 | 17,280 | 2.401788 | 1.392655 | −0.370% | −0.175% |
| 480 × 32 | 30,720 | 2.408207 | 1.396020 | −0.104% | +0.067% |

CSTs are artificially stiff on coarse bending meshes. Refinement reduces this error over the tested range. **Caution:** a mathematical concentrated force in 2D elasticity produces a local singularity; the displacement measured at that exact point is mesh-dependent and need not converge to the Euler–Bernoulli prediction in the limit of arbitrarily fine meshes. The close finite-mesh agreement above is not proof of continuum convergence. For a later mesh-independent benchmark replace the point force with a fixed-width distributed traction and use work-conjugate averaged displacement, or compare displacement at an interior point. Do not use peak stresses near the clamp or the force point as validation quantities here.

## 7. Reproduce and integrate

The archive contains all inputs and machine-readable results. Unzip, enter its directory and run:

```bash
python -m pip install numpy scipy
python benchmark.py
```

The script regenerates the control nets, separate analysis/mesh decks for both designs and both element choices, and `results.json`. You can change the main mesh using `--nx 240 --ny 16` (ny must be even). The convergence sweep is fixed in the script. No Gmsh/CalculiX installation is required for these reference computations.

To use the actual geometry and solver tools on your machine (assuming `ccx` is on PATH):

```bash
python -m pip install gmsh
python gmsh_mesh.py --p 0 --output gmsh_baseline.inp
python gmsh_mesh.py --p 2 --output gmsh_optimized.inp
ccx -i gmsh_baseline
ccx -i gmsh_optimized
```

For the shell version used in the shank-strut pipeline:

```bash
python gmsh_mesh.py --p 0 --shell --output gmsh_baseline_shell.inp
python gmsh_mesh.py --p 2 --shell --output gmsh_optimized_shell.inp
ccx -i gmsh_baseline_shell
ccx -i gmsh_optimized_shell
```

Alternatively, isolate CalculiX from Gmsh by directly running the supplied structured-mesh decks:

```bash
ccx -i baseline
ccx -i optimized
ccx -i baseline_shell
ccx -i optimized_shell
```

Inspect the final tip displacement in each `.dat` file and calculate `C = -5 * U2`. Sum the root vertical reaction components. The Gmsh script constructs an actual OCC B-spline surface, defines physical groups, produces a transfinite triangular mesh and selects the tip center by coordinates before generating the two decks. It is untested here. If the Gmsh installation is unable to mesh the surface or exports a different diagonal pattern, first verify physical groups, tip location, element count and orientation; the independent reference mesh provides a known starting point.

Suggested integration into the current analysis loop:

```python
# Pseudocode: replace these names with the existing project functions.
def objective(p):
    net = control_net(p)
    surface = build_bspline_surface(net)
    mesh = mesh_surface(surface)
    write_calculix_decks(mesh, fixed_root=True, tip_force=-5.0)
    result = run_calculix_and_read_tip_displacement()
    return -5.0 * result.uy
```

First use a bounded scalar minimizer or a parameter sweep to isolate the actual CalculiX/Gmsh loop from the derivative implementation. Then compare the discrete analytical sensitivity to finite differences using identical mesh topology. The derivative in `benchmark.py` uses its own CST stiffness and displacements; do not attach it unmodified to an S3 shell objective. For a shell gradient derive/obtain the matching shell stiffness and sensitivity, including local frame and rotational DOFs, or use finite differences for the entire shell-analysis loop.

### Suggested acceptance checks

| Check | Expected | Reference status |
|---|---|---|
| All control-point changes purely vertical, bounded by 2 mm | Yes | Pass by construction |
| Load node unchanged | (300, 0, 0) | Pass |
| Vertical reaction balances force | +5 N | Pass |
| Compliance = twice strain energy | Yes | Pass |
| Discrete gradient vs central difference | Relative error < 0.1% | Pass |
| Optimum p | Within 0.001 mm of +2 mm | Pass |
| Compliance improvement | Approximately 42% | Pass |
| Gmsh mesh and physical groups | Correct topology and tip node | Not executed |
| CalculiX CPS3 / S3 results | Compare with independent reference and EB theory | Not executed |

A reasonable initial target for your actual solver is baseline and optimized displacement within 5% of beam theory on the specified main mesh, plus the correct optimum. This is a proposed tolerance, not a measured CalculiX result; investigate discrepancies and mesh effects rather than treating it as a universal tolerance.

## 8. Included files and documentation references

- `benchmark.py`: executed independent solver, optimizer, gradient check, mesh refinement, CSV and deck export.
- `gmsh_mesh.py`: optional Gmsh/OCC reproduction script (not executed).
- `baseline_control_net.csv`, `optimized_control_net.csv`: control-net coordinates.
- `baseline.inp`, `optimized.inp`, and their `_mesh.inp` files: CPS3 analyses.
- `baseline_shell.inp`, `optimized_shell.inp`, and their `_shell_mesh.inp` files: optional S3 analyses.
- `results.json`: complete numerical output including optimizer history, parameter sweep, and refinement.
- `README.md`: this report.

API and input-card references: [Gmsh reference manual](https://gmsh.info/doc/texinfo/gmsh.html) (`gmsh/model/occ/addBSplineSurface` and transfinite mesh functions); CalculiX 2.18 manual mirrors for [CPS3](https://www.feacluster.com/CalculiX/ccx_2.18/doc/ccx/node46.html), [S3](https://feacluster.com/CalculiX/ccx_2.18/doc/ccx/node38.html), and [*SOLID SECTION](https://www.feacluster.com/CalculiX/ccx_2.18/doc/ccx/node326.html). These support the proposed local reproduction setup, not the independent solver results.
