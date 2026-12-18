# Experiment 03 — Multi-load, fixed-volume B-spline plate with a 2D thickness field

**Purpose:** Move beyond one-dimensional beam shape updates into a genuinely coupled two-dimensional structural design problem, then determine when the Newton update, and particularly its matrix-free CG implementation, becomes advantageous relative to PGD and dense Newton solvers.

**Status:** Proposed full 3D FEA benchmark; independently executed Kirchhoff–Love plate/Ritz reference results appear in Section 9. No full Gmsh/CalculiX optimization, wall-clock measurements or 3D optimum are claimed. This file specifies the experiment independently, but Experiment 02's feasible QP and solver code can be reused. Units are mm, N, MPa and N·mm.

## 1. Problem and hypotheses

Optimize a rectangular cantilevered plate under three independent, spatially distinct transverse loads. Its top and bottom B-spline surfaces move in opposite directions, producing a smooth 2D thickness field while preserving total material volume. The midplane, footprint, clamp location and force vectors are unchanged. The optimum must balance load paths, plate bending and twisting; it cannot be obtained by moving all coefficients to their upper bounds. Unlike the beam, moments and stresses redistribute with design. There is no simple closed-form optimum.

The primary design has 8×8=64 independent thickness variables. A 6×6=36 variable case is for debugging; progressively scale to 12×12=144, 16×16=256 and optionally 24×24=576. This increases the complexity from Experiment 02 (12–48 independent variables and a one-dimensional field), not merely the number of elements. The physical plate and load patches are the same for every control-net resolution.

A useful outcome is separation of two questions:

1. Does an approximate Newton direction reduce expensive outer FEA iterations and RHS work relative to PGD (including spectral PGD)?
2. For a fixed Newton direction accuracy, when does forming/factoring the dense design Hessian become more costly than applying it using repeated stiffness solves? Matrix-free CG is not guaranteed to win. Dense batched triangular solves can be efficient, CG may need many iterations, and active-set changes or trace estimation add overhead.

## 2. Geometry, material, design variables

| Quantity | Value |
|---|---:|
| Length L (x) | 300 mm |
| Width W (y) | 180 mm |
| Initial thickness h0 (z) | 12 mm |
| Coefficient bounds | 5 to 24 mm |
| Young's modulus | 70,000 N/mm² |
| Poisson ratio | 0.30 |
| Exact initial volume | 648,000 mm³ |
| Optional density and mass | 2.70e-6 kg/mm³; 1.7496 kg |

Plate footprint `0≤x≤300`, `0≤y≤180`; midplane z=0. Surfaces are at z=±h(x,y)/2. No holes or geometric changes to the planar footprint; introduce holes in a subsequent experiment only after this benchmark is understood. This keeps the sensitivity calculation free of topology changes and avoids having a remeshing issue masquerade as an optimization issue. The clamp spans the variable thickness at x=0, not a fixed-size interface.

### 2.1 Tensor-product B-spline surface

Let s=x/L and t=y/W. Use degree 3 in both directions, `m_x=m_y=m` for the scaling sequence above. Open-uniform knots in each direction:

```
U(m)=[0,0,0,0,1/(m-3),..., (m-4)/(m-3),1,1,1,1]
```

Use the respective Greville abscissae `xi_i=(U[i+1]+U[i+2]+U[i+3])/3`, `eta_j` similarly, zero-based indices. Define

```
N_ij(s,t) = B_i(s)*B_j(t)
h(s,t) = h0*sum_i sum_j N_ij(s,t)*r[i,j]
P_top[i,j] = (L*xi_i, W*eta_j, +h0*r[i,j]/2)
P_bot[i,j] = (L*xi_i, W*eta_j, -h0*r[i,j]/2)
```

The top and bottom use identical knot vectors and x/y coordinates; the mapping is exactly `S_top(s,t)=(L*s,W*t,h(s,t)/2)` and likewise for the bottom. Initial `r[i,j]=1`, coefficient bounds `5/12≤r≤2`. B-spline convex hull ensures physical thickness stays within the same bounds. Use a single r per pair of upper and lower control points, not 2m² independent variables. Flatten with `k=i*m_y+j` (row-major, x index first). Retain this ordering for every Q column, Hessian, plot and CSV.

For the existing CSV pipeline, use two surface IDs `top`, `bottom` and a linked design map identifying the associated r for each top/bottom control point. Do not create an arbitrary constant-thickness normal extrusion from the curved top surface. Instead loft/connect corresponding top and bottom points vertically or directly use the volume map below. The derivatives of top and bottom z coordinates are ±h0/2 for their linked r. The physical x and y control-point coordinates are never design variables.

### 2.2 Material budget

Let `a_x[i]=(U[i+4]-U[i])/4`, `a_y[j]` similarly. With `a[k]=a_x[i]*a_y[j]`, `a>0`, `sum(a)=1`, exact CAD volume is

```
V(r) = L*W*h0*(a.T @ r)
a.T @ r = 1
```

The equality holds throughout optimization. It is not a volume penalty, approximate postprocessing rescaling or a thickness mean calculated by averaging control points. Nonuniform weights are essential, especially at clamped knot ends. Save actual volume and relative mesh volume discrepancy; for the primary run require exact CAD equality to 1e-10 relative and mesh/CAD volume error <0.5% after refinement. Use the same definition across all solvers. A discrete-mesh equality based on exact integration of wedge volume is a valid separate control experiment, but label it separately.

## 3. Loads and BCs

Clamp every node on the x=0 face in translations 1,2,3. All other faces are traction-free except for the active load patch. Use the full plate; symmetry constraints would be incorrect with these weights and patches. Small-strain linear elasticity, no gravity, no contact, no stress constraints, no buckling, no geometric nonlinearity.

All three load cases apply a total downward force of 20 N in global z, independently, on a rectangular reference patch of the top surface. Coordinates below are measured in the fixed x–y footprint. Each patch uses a constant reference-area distribution, not constant pressure normal to the deformed or sloping top surface.

| Load case | Patch x interval | Patch y interval | Area | Weight in J |
|---|---|---|---:|---:|
| 1 — near tip, low-y side | [250,280] | [20,50] | 900 mm² | 0.5 |
| 2 — near tip, high-y side | [250,280] | [130,160] | 900 mm² | 0.3 |
| 3 — intermediate, high-y | [140,180] | [95,145] | 2,000 mm² | 0.2 |

Uniform reference traction magnitudes are 20/900, 20/900 and 20/2000 N/mm² respectively. Integrate the top reference triangular face shape functions on each patch: if mesh edges align with patch boundaries, every patch triangle contributes `−20*A_triangle/(3*A_patch)` to each of its three nodal z forces. Accumulate shared nodes; use exactly the same node indices and values at all designs. Do not use follower pressures, design-dependent current surface areas, or add all three forces in a single load case. If the mesh does not align with patches, clip/integrate the reference triangles consistently once; prefer aligned meshes.

The independent reaction checks (origin at x=y=z=0) are:

| Case | Reaction force (z) | Reaction moment Mx | Reaction moment My |
|---|---:|---:|---:|
| 1 | +20 N | +700 N·mm | −5,300 N·mm |
| 2 | +20 N | +2,900 N·mm | −5,300 N·mm |
| 3 | +20 N | +2,400 N·mm | −3,200 N·mm |

External force is (0,0,−20); external moment is (−20*y_c,+20*x_c,0), so the signs above follow equilibrium. Because the load is vertical and x,y are fixed, these checks do not change with h. Compute moments from reactions including all nodal force components at the current clamped geometry. Check case 1 and case 2 initial compliance equality by reflection; their objective weights do not alter the individual state solutions. Case 3 is closer to the clamp and should have smaller baseline compliance.

CalculiX export: `*NODE`, `*ELEMENT,TYPE=C3D6,ELSET=SOLID`, `*MATERIAL`, `*ELASTIC`, `*SOLID SECTION`, `*BOUNDARY`, `*STATIC`, and per-case `*CLOAD` nodal loads; use `*NODE FILE` U,RF for comparison. For performance, use the in-process reduced stiffness solver and one K factorization for all three load cases, not three full deck launches. Independently cross-check with CalculiX at baseline and selected optimized designs.

## 4. Reference mesh and geometry sensitivities

Use a fixed triangular mesh of the x–y reference rectangle, layered through thickness with six-node linear wedges. Define reference coordinates `(s,t,ζ)` with `ζ∈[-0.5,0.5]`. Physical map:

```
X(s,t,ζ;r) = (L*s, W*t, ζ*h(s,t))
dX/dr_k = (0,0,ζ*h0*N_k(s,t))
```

Use Gmsh to create a reference triangulation, extrude with layers and recombination, verify element type Gmsh 6 (six-node prism); or generate a structured wedge mesh and import it into the current mesh pipeline. Reference mesh can be of constant thickness h0 and morphed at every evaluation by scaling z. Store reference nodal coordinates, connectivity, BC DOF mask, force vectors and precomputed sparse basis weights. Do not run a new mesh generator each step, or identify the nodes nearest each load again; this would create discontinuities in the discrete objective and invalidate derivatives. Ensure top and bottom surface orientation, local C3D6 node order, positive Jacobian at all quadrature points and consistent quadrature. A checkerboard diagonal pattern is suggested.

| Level | x intervals | y intervals | z layers | Wedges | Nodes | Free displacement DOFs (nominal) |
|---|---:|---:|---:|---:|---:|---:|
| Debug | 60 | 36 | 2 | 8,640 | 6,771 | 19,980 |
| Standard | 60 | 36 | 4 | 17,280 | 11,285 | 33,300 |
| Fine | 120 | 72 | 4 | 69,120 | 44,165 | 131,400 |
| Through-thickness check | 120 | 72 | 8 | 138,240 | 79,497 | 236,520 |

Counts assume a structured rectangular grid with two triangles per in-plane rectangle, vertical layers, no duplicate nodes and all three DOFs fixed at x=0. 5 mm and 2.5 mm in-plane spacings exactly align all patch boundaries. Use standard for the 36/64 variable feasibility and derivative checks; use fine for the scaling study if computationally feasible, especially m=16 and m=24. A fixed mesh for all n is essential to isolate design dimension; perform a second mesh scaling study at fixed n. Do not claim convergence for high m on an underresolved mesh (aim for at least 4 in-plane intervals per knot span in each direction and verify by refinement; m=24 requires further y refinement, e.g. 2 mm or finer with patch-aligned nodes). For accuracy, compare J, case compliances, and selected directional derivatives at baseline and a highly nonuniform feasible design on successive meshes; target <2% J difference and <5% gradient-direction difference. Wedge bending accuracy may require further refinement or higher-order element comparisons; treat a different element type as a separate validation, not a silent change to the analytical C3D6 kernel.

Record max displacement and check linear elasticity remains credible (deflections should be small relative to geometry/thickness). Plot von Mises stress and local bending patterns as diagnostics only; stress does not enter this experiment's objective or constraints. Pointwise stress near the clamp can be mesh dependent; do not treat peak stress as a convergence target.

## 5. Objective and analytical gradient/Hessian

`K(r)u_c=f_c`, c=1,2,3. `J=sum_c w_c*f_c.T@u_c`, `w=[0.5,0.3,0.2]`. Optimize normalized F=J/J0, where J0 is the weighted compliance of the uniform plate on that mesh. Each case uses the same SPD reduced K. Do not cross-multiply load cases; sum their independent energies. Define `Q_c[:,k]=(dK/dr_k)@u_c` using free DOFs.

```
g = -sum_c w_c*Q_c.T@u_c / J0
H_exact[i,j] = sum_c w_c*(2*Q_c[:,i].T@solve(K,Q_c[:,j])
                            - u_c.T@K_ij@u_c)/J0
H = 2*sum_c w_c*Q_c.T@solve(K,Q_c) / J0
A = sym(H)+lambda*I
```

The second term of H_exact is intentionally omitted, consistent with the existing approximate Newton method. The resulting H is symmetric PSD, regularized A is SPD. It may be a poor approximation when load paths change strongly with shape; do not assume Newton will have quadratic convergence or dominate PGD simply because there are more variables. Diagnose this using directional finite differences of gradients and actual/predicted reduction. Use the same approximation for all three Newton variants.

Element implementation: compute derivative of nodal coordinates via basis weights, then derivative of element Jacobian, inverse, strain-displacement matrix B and determinant. Contract each derivative stiffness directly with local u_c, scatter to Q_c. B-spline support is local (at most 4×4 nonzero basis functions per node); exploit this rather than looping over every global design index for every element. For each stiffness evaluation, factor K once and reuse across all load cases and Hessian products. Do not store n full global K_i matrices. Store Q in sparse or dense form as warranted; report the representation and memory. If both implementations are available, cross-check outputs on a debug mesh.

## 6. Optimization algorithms and global safeguards

All methods operate on identical feasible set `C={r: l≤r≤u, a.T@r=1}` and use identical initial designs and FE accuracy. The new equality requires a deliberate extension of the box-only optimizer. Use the same constraint logic for every Newton variant.

### 6.1 Projection and PGD

`P_C(z)=clip(z−theta*a,l,u)`, solve `a.T@P_C(z)=1` by bisection on `[min((z-u)/a), max((z-l)/a)]`; increase theta when weighted sum is too large. Bisection to volume residual ≤1e-12. Primary PGD `d=P_C(r-g)-r`. Strong baseline BB-PGD uses `s=clip(dr.T@dr/(dr.T@dg),1e-4,1e4)` for positive denominator, s=1 otherwise (also initial s=1), `d=P_C(r-s*g)-r`. Retain the existing PGD strategy as a separate baseline if different.

### 6.2 Newton constrained subproblem

Use the SPD model on feasible directions:

```
min_d g.T@d + 0.5*d.T@A@d
s.t. a.T@d=0, l-r≤d≤u-r
```

Implement primal feasible active set. Start at d=0 with bounds at r active (or use a warm working-set guess only if compatible with a feasible d). At each QP iteration, q=g+A@d. Let F be free indices and U a null-space operator with orthonormal columns supported on F and orthogonal to a_F. Solve `U.T@A@U z = -U.T@q` and set v=U@z. Step d along v up to 1 or the first blocking bound, activate blocker, and repeat. If v≈0, `mu=−(a_F.T@q_F)/(a_F.T@a_F)`, require `q+mu*a≥0` on lower active bounds and ≤0 on upper. Release the worst violating bound and continue. One free variable means zero-dimensional tangent; still check multiplier signs. If none free, check whether the multiplier interval from active signs is nonempty; if not, release a conflicting lower/upper pair. Use deterministic tie-breaking, feasibility tolerances, and QP KKT residual ≤1e-8 for matched-accuracy runs. If infeasible working set, cycling, numerical failure or no descent, log and fall back to PGD; never falsely report successful Newton. Inexact CG experiments may use relaxed QP tolerances, but report achieved accuracy. Verify this logic on small problems against a separate convex QP solver before running large cases.

For n large, do not explicitly store an n×(n−1) null-space basis in the matrix-free version. On free indices use an implicit Householder reflection that maps normalized a_F to the first coordinate; the last |F|−1 coordinates give the null-space. Implement U and U.T as O(|F|) scatter/gather/reflection. This enforces equality without solving an indefinite saddle-point system with CG. Check U.T@U=I and a.T@U=0 numerically.

### 6.3 The three Newton linear-solver kernels

| Method | Setup | Application or solve |
|---|---|---|
| Cholesky | Explicit H, A, reduced dense matrix | Dense SPD Cholesky, triangular solves |
| Explicit CG | Explicit H, A | CG on `U.T@A@U` (matrix or operator) |
| Matrix-free CG | K factor and Q_c; no H or Z | CG operator `U.T@A(U@v)` |

Matrix-free application in the full design space:

```
def A_mv(v):
    rhs = column_stack([Q_c @ v for Q_c in Qs]) # Ndof x 3
    Z = solve_reduced_factor(rhs)              # one block, 3 RHS
    return 2/J0 * sum(w[c]*(Qs[c].T @ Z[:,c]) for c in range(3)) + lam*v
```

In explicit mode compute `Z_c=K^-1 Q_c` in blocks to control memory, add `2*w[c]*Q_c.T@Z_c/J0`, and release temporary blocks. Report peak memory for the actual implementation, not a theoretical full-Z allocation if it is blocked. Both approaches must reuse the same factorization. Matrix-free refers to H, not necessarily K or Q. An optional strictly Q-free variant may compute `dK[v]@u_c` on demand and its transpose contraction elementwise; benchmark it separately because it trades memory for derivative work.

### 6.4 Regularization and preconditioner fairness

`lambda=max(beta*trace(H)/n,1e-12)`, beta=1e-4. For a small-n diagnostic compare the exact same A (exact trace calculated from explicit reference) across methods and include its cost if timing that workflow. A run which explicitly assembles H to obtain trace is NOT genuinely matrix-free. For the primary scaling comparison use a shared stochastic trace estimate using 16 Rademacher vectors from `numpy.random.default_rng(2026)` at each n, reused across all iterations/methods for repeatability, `trace_hat=mean(v.T@H(v))`. Use identical vectors, beta and floor across variants. Explicit H can evaluate probes cheaply; matrix-free evaluates with its operator; include the time and RHS cost in the result. Probe estimates are nonnegative for PSD H in exact arithmetic. Cross-check error at smaller n, test 8/32/64 probes, and report uncertainty/impact if significant. A zero trace estimate is handled by the floor, not by inventing a different lambda for CG.

CG accuracy study: relative residual ≤1e-8 and absolute ≤1e-12, max 5× reduced dimension, zero initial guess. Record actual relative residual and direction agreement. Then test inexact solves at 1e-3 and 1e-5; report outer iteration/RHS/time tradeoff. First compare unpreconditioned CG. Next test a Jacobi preconditioner using an exact diagonal (diagnostic only; expensive if matrix-free) or a matched inexpensive estimated diagonal, with positive floor. For example, estimate full diagonal by averaging `v*H(v)` over the same probes, clamp to positive floor then add lambda; use `U.T@diag(A_est)^-1@U` as an SPD approximate inverse on the reduced space. This is not the exact inverse of the reduced diagonal; label it as projected diagonal preconditioning. Use the same estimated diagonal for explicit and matrix-free CG and count its setup cost. A block/control-net preconditioner is an optional later study. Do not tune one method without reporting the others' settings.

### 6.5 Line search, convergence and performance safeguards

All feasible directions d use `r_trial=r+alpha*d`, alpha starts at 1 and halves until normalized Armijo condition `F_trial ≤ F+1e-4*alpha*g.T@d` holds. Each trial costs three state RHS and usually a new K assembly/factorization; cache accepted trial data for the next iteration. Reject invalid mesh, invalid K or failed solve and halve. If g.T@d≥0 away from stationarity, QP failure or no accepted alpha above 2^-30, use PGD fallback, log it, terminate if fallback fails. Every accepted iterate remains feasible. Check model agreement `rho=(F-F_trial)/(-alpha*g.T@d-0.5*alpha²*d.T@A@d)` when predicted reduction is positive; poor agreement flags omitted curvature, constraint effects or bad FE sensitivities. Report rho but do not use it to silently change beta in the fixed-beta runs.

Convergence: `||r-P_C(r-g)||_inf≤1e-7`, exact relative volume residual ≤1e-10. Report crossing 1e-4, 1e-5 and 1e-6 milestones as well. The unit-step projected residual is normalized by design variables and J0 and may depend on n; include dimension-aware stationarity checks (`||...||_2`, max KKT sign violation, objective gap) so a small component at large n is not mistaken for better accuracy. Max 2,000 accepted outer steps or 10,000 objective evaluations; also set a common wall-time limit appropriate to available resources before the run (suggest 2 h per high-n method run, adjustable but identical across methods). This is a proposed experimental timeout, not a runtime prediction. Stop and label budget-exhausted runs, not converged. Use exact same solver settings and criteria for all methods at each n.

## 7. Implementation and verification protocol

1. **Geometry:** check top/bottom positions, linked derivatives, B-spline partition of unity, volume formula and equality projection. Verify min thickness, positive element Jacobians at all quadrature points, element volumes and node IDs for baseline and randomly projected r. Use strict interior r for central FD tests.
2. **State solve:** verify K symmetry and SPD after clamp, equilibrium residual ≤1e-9, energy identity `f_c.T@u_c=u_c.T@K@u_c=2*strain_energy_c`, reaction resultants and moments. Baseline J1≈J2 due to geometric reflection; if checkerboard mesh is not exactly symmetric, discrepancy should decrease under refinement. Compare displacement fields and compliance against independent CalculiX output (target <1e-3 relative after matching integration, material and BC implementation; investigate if not met). Compare plate/Ritz reference in Section 9 qualitatively and for baseline magnitude, not as an exact 3D answer.
3. **Sensitivity:** check `K_i @ u_c` against finite differences of stiffness at fixed u_c; check weighted and per-case g using 10 seeded equality-tangent directions and eps=1e-3 to 1e-7. Target best relative error <1e-4, absolute scaled error near zero. Keep load vectors unchanged; verify by array equality. Check an asymmetric design as well as uniform.
4. **Hessian:** on n=36 compare explicit/matrix-free H(v) for 10 random v (relative error <1e-9), symmetry, PSD, and SPD of reduced A. Compare exact Hessian-vector product from gradient difference with H(v) to quantify omitted term. Sample curvature ratio and possible negative exact curvature; this latter finding is not a failure of the PSD approximation. For large n use Lanczos/Ritz or CG estimates of extreme eigenvalues (record estimation method); no dense eigensolve hidden in the matrix-free timing.
5. **Constraints:** validate equality projection and active QP on n=36 with independent SLSQP/convex QP, check QP signs and all feasibility errors. Use identical fixed working-set snapshots to compare all three Newton linear solvers independently of active-set path. Confirm CG residuals and directions relative to Cholesky (allow conditioning-related direction error). Compare complete accepted steps when residuals match.
6. **Mesh convergence:** same design on standard/fine and through-thickness refinement; compare J, directional g and at least selected H(v) before concluding that the methods differ for physical reasons. If a fine mesh is not feasible, explicitly limit claims to the tested mesh.

## 8. Experimental matrix and timing

### A. Progression in design dimension

| Stage | Control net | n | Recommended purpose |
|---|---:|---:|---|
| A0 | 6×6 | 36 | Verification, independent plate comparison |
| A1 | 8×8 | 64 | Main production comparison, multiple starts |
| A2 | 12×12 | 144 | Intermediate design-Hessian scaling |
| A3 | 16×16 | 256 | Large design space, active-set and solver tradeoff |
| A4 | 24×24 | 576 | Optional stress test, refined mesh and memory accounting |

For each stage run PGD, BB-PGD, Newton–Cholesky, Newton–explicit CG, Newton–matrix-free CG with uniform initial r and shared trace policy. At n=64 and 256 repeat from three common feasible starts `P_C(1+0.2*normal(0,1))` seeds 2026,2027,2028; also try smooth asymmetric feasible start `P_C(1+0.3*sin(pi*xi)*cos(pi*eta))`. Use identical seed/config across algorithms. Since the 3D problem can be nonconvex, different stationary designs may be valid; report them rather than force the same optimum. For resolution scaling, compare design dimension on the same mesh with adequate knot-span resolution (refine first if necessary); compare refined meshes separately.

### B. Controlled Newton sensitivity studies

At n=64/256, one variable at a time: beta={1e-6,1e-4,1e-2}; CG relative tolerance={1e-3,1e-5,1e-8}; preconditioning off/on; trace probes={8,16,32,64}. Use fixed beta and exact-trace diagnostic at n=36. Also run only case 1 as a control at n=64 with weight 1 and redefined J0, to quantify the impact of multiple load cases. Never compare objectives across different loads as if they were the same problem.

### C. Linear-solve-only replay

Save at least 3 snapshots for each n: baseline, mid-optimization and late iteration, including K factor, Q or reproducible state/derivatives, r,g,lambda and working set. Solve the exact same reduced Newton system with each kernel. Measure setup separately from solve; also measure setup+solve once per outer iteration, then replay several working-set solves with the same A. This isolates linear algebra from globalization and QP paths. If serializing factors is not supported, reconstruct them deterministically and account for their cost. Do not include serialization time for only one method. Repeat ≥3 times with same process/thread counts and report medians and ranges.

### D. Complexity and break-even estimates

Let n be design variables, N_f free displacement DOFs, L_c=3 load cases, and k total Hessian matvecs per outer iteration including CG iterations, QP gradient applications and probe work. The explicit dense route solves approximately L_c*n structural Hessian RHS, then forms H; Cholesky on reduced dimension m_f costs about m_f³/3 flops. Explicit CG uses O(m_f²) dense matvecs (or full H operator with O(n²)) after the same H setup. Matrix-free solves L_c structural RHS per Hessian application; rough solve-work crossover is k < n, adjusted for probe overhead, QP steps, BLAS efficiency and sparse factor reuse. Count actual RHS rather than just block calls. In addition, matrix-free avoids dense H assembly and reduced dense factorization, while explicit H may amortize well over many working-set iterations. If CG k is comparable to or exceeds n, matrix-free may lose even at high n.

Illustrative memory of one float64 dense Q_c at fixed standard mesh N_f=33,300, and one dense H; these are arithmetic estimates, not measured RSS. Storing all 3 Q_c or Z_c multiplies Q_c memory by 3. Blocked explicit solves do not need to store all Z_c simultaneously. Q may be sparse due to local support.

| n | One Q_c (MiB) | All 3 Q_c (MiB) | H (MiB) |
|---:|---:|---:|---:|
| 36 | 9.15 | 27.44 | 0.0099 |
| 64 | 16.26 | 48.78 | 0.0313 |
| 144 | 36.58 | 109.75 | 0.1582 |
| 256 | 65.04 | 195.12 | 0.5000 |
| 576 | 146.34 | 439.01 | 2.5313 |

At the fine mesh these dense Q costs are ~3.95× larger. This demonstrates why eliminating only H does not necessarily solve memory pressure at these dimensions. Report K factor memory, Q/Z temporaries, sparse/dense representations and peak RSS, rather than claiming a dense n² matrix is automatically the dominant cost.

## 9. Independent plate reference — executed numerical results

Use a Kirchhoff–Love thin-plate bending model as an independent approximate check. It neglects transverse shear and local 3D clamp/load effects. At h=12 mm and W=180 mm it is a reasonable initial comparison; the optimized h=24 mm regions are thicker, so agreement there may be worse. The Ritz displacement is w(x,y) (out-of-plane), with clamp conditions w=w_x=0 at x=0. Use dimensionless s,t and basis

```
phi_ij(s,t)=s^2 * P_i(2*s-1) * P_j(2*t-1)
```

where P_i is the Legendre polynomial, i,j=0,...,m_R−1. This satisfies clamp displacement and slope; remaining free-edge conditions are natural. Physical derivatives scale with L and W. Stiffness for isotropic plate bending, `D=E*h³/[12*(1−nu²)]`:

```
K_ab = integral D * [phi_a,xx*phi_b,xx + phi_a,yy*phi_b,yy
        + nu*(phi_a,xx*phi_b,yy + phi_a,yy*phi_b,xx)
        + 2*(1-nu)*phi_a,xy*phi_b,xy] dA
f_c,a = -20/A_patch * integral_patch phi_a dA
J = sum_c w_c*f_c.T@solve(K,f_c)
```

Differentiate D analytically (`dD/dr_k=3*E*h²*h0*N_k/[12*(1−nu²)]`), use the same adjoint compliance gradient, exact CAD equality, coefficient bounds and normalized objective. Use 8-point tensor-product Gauss–Legendre quadrature per knot cell; for uniform rectangular load patches integrate the basis directly on each patch with 8×8 points. Use scipy SLSQP from uniform r, `ftol=1e-11`. The Python code in Appendix A was executed to obtain the following results. The plate reference is nonconvex in general; SLSQP solutions are candidate optima, not certified global minimizers. Increasing Ritz basis order from 6 to 8 gives a check on displacement approximation, not full convergence certification.

| Thickness net | Ritz modes per axis | Uniform J | Optimized J | Reduction | SLSQP iterations |
|---|---:|---:|---:|---:|---:|
| 6×6 | 6 | 1.167321 | 0.478498 | 59.01% | 68 |
| 6×6 | 8 | 1.169061 | 0.480912 | 58.86% | 76 |
| 8×8 | 8 | 1.169061 | 0.433605 | 62.91% | 86 |

All J in N·mm; volume equality satisfied to approximately 3e-12 or better in these runs. All reached SLSQP's reported success condition. Individual load compliances for the 6×6 net and 8-mode reference:

| Design | Case 1 | Case 2 | Case 3 | Weighted total |
|---|---:|---:|---:|---:|
| Uniform | 1.387037 | 1.387037 | 0.297154 | 1.169061 |
| Optimized candidate | 0.467262 | 0.740324 | 0.125923 | 0.480912 |

The 6×6 candidate thickness coefficients (mm; row index x, column index y, starting at x=0 and y=0):

```
24.00  24.00  24.00  12.04   5.00   5.00
24.00  24.00  24.00   5.00   5.00   5.00
24.00  24.00  24.00   5.00   5.00   5.00
 5.00  23.16  24.00   5.00   5.00   5.00
 5.00   5.00   5.00   8.82   5.00   5.00
 5.00   5.00   5.00   5.00   5.00   5.00
```

These are control coefficients, not physical thickness values at a grid of interpolation nodes; evaluate the spline to visualize the smooth field. Values are rounded, so do not use this table as an exact feasible initializer without projection. The stronger load on the low-y side produces an asymmetric material path, much of the far free plate thins, and the second load retains substantial compliance despite optimization. A large number of coefficients is active; that is a meaningful test of the working-set algorithm and may reduce the dimension of the late Newton system. The 8×8 reference gave a different distribution but lower J; finer design freedom can improve the candidate, not guaranteed monotonic across unrelated knot spaces or nonconvex local solutions. These results are not a target exact 3D optimum; compare qualitative shape and order of magnitude, and compare 3D optimizers against each other on their common model. If the 3D solver shows a very different pattern, inspect shear, mesh resolution, boundary/load conventions and multi-start behavior before treating it as a bug.

## 10. Expected results and criteria for conclusions

- **Physical response:** initial case 1 and 2 compliance should be almost equal by reflection, case 3 lower. Final thickness should be distributed nonuniformly, favoring load paths to the clamp, particularly the stronger low-y load. Volume remains fixed. A substantial compliance reduction is plausible based on the plate reference, but the actual 3D magnitude is unknown.
- **Outer convergence:** expect Newton to reduce the projected residual in fewer iterations than plain PGD for portions of the optimization with stable active sets and strongly coupled design curvature; compare against BB-PGD too. Unlike the beam, load redistribution can make the omitted Hessian term important, so line-search failures, regularization sensitivity and different stationary points are possible. If Newton wins only during a late phase, quantify where the advantage begins.
- **Dense vs CG:** at n=36–64, Cholesky will often be the most efficient Newton kernel. At n=144–576, matrix-free becomes a credible competitor only if its actual total Hessian RHS work, including active-set/trace/preconditioner cost, and time beat explicit assembly plus solve. Inexact/preconditioned CG may be essential. Cholesky, explicit CG and matrix-free CG should produce similar steps for identical A and working sets when linear residual is sufficiently small; differences in outer count can be explained by inexactness/globalization, not by fundamentally different Hessians.
- **Evidence of Newton thriving:** verified gradients and Hessian products; common feasibility/stationarity tolerance; fewer state evaluations or lower wall time to reach that tolerance (with matched final objective quality); and a repeatable break-even plot versus n. Fewer outer iterations alone is not sufficient to claim wall-time superiority. If no crossover occurs, report that as a valid result and explain it using measured phase costs and conditioning. No predetermined winner or artificial weakening of PGD.
- **Negative cases:** if most variables saturate early, the remaining active tangent may be tiny. Record free tangent dimension and phase timings, then optionally repeat a narrower coefficient-bound or alternative volume-budget case as a separately labeled sensitivity analysis. Do not change the primary benchmark after seeing results. If nonconvex stationary solutions differ, compare final feasible J, stationarity and robustness over starts; do not assert global optimality.

## 11. Files, plots and reporting

Suggested layout:

```
experiments/03_multiload_plate/{config.yaml,control_points.csv,design_map.json,reference_mesh.*,run.py,reference.py}
results/03_multiload_plate/<mesh>/<m>/<seed>/<method>/
  config_resolved.yaml, iterations.csv, linear_solves.csv, final_control_points.csv
  final_mesh.inp, displacements_case_*.frd, summary.json, figures/
```

Suggested config skeleton (adapt to current schema; names are proposals, not claims about existing API):

```yaml
geometry: {L: 300.0, W: 180.0, h0: 12.0, degree: [3, 3], net: [8, 8]}
material: {E: 70000.0, nu: 0.3}
mesh: {element: C3D6, nx: 60, ny: 36, nz: 4, fixed_connectivity: true}
design: {lower_h: 5.0, upper_h: 24.0, volume: 648000.0, initial: uniform}
loads:
  - {patch: [250, 280, 20, 50], force_z: -20.0, weight: 0.5}
  - {patch: [250, 280, 130, 160], force_z: -20.0, weight: 0.3}
  - {patch: [140, 180, 95, 145], force_z: -20.0, weight: 0.2}
optimizer: {beta: 0.0001, trace_probes: 16, trace_seed: 2026, cg_rtol: 1.0e-8, stationarity_tol: 1.0e-7, max_steps: 2000}
```

Save per iteration: J_c, J, F, feasible volume residual, mesh volume error, min Jacobian, max displacement, projected residual (inf and 2 norm), KKT signs, number free/active coefficients, reduced condition estimate when computed, beta/lambda, rho, alpha, QP iterations and fallbacks. Per linear solve: system dimension, method, achieved absolute/relative residual, CG iterations, preconditioner, RHS counts and timing. Count state RHS, Hessian RHS (including trace/probes/preconditioner/QP working-set actions), block calls, K assemblies/factorizations and rejected line-search trials separately. Time mesh morph, assembly, factorization, state solves, derivative/Q, trace, explicit H, preconditioner, QP, line search and total wall. Record peak RSS, machine/CPU/threads/solver versions and reproducibility seed. Do not log dense matrices only for the matrix-free version or hide setup work.

Required plots:

1. Baseline and optimized top/bottom surfaces, plan-view thickness contours with patch and clamp outlines, identical color scale. Overlay thickness control net or plot coefficients separately; plot active bound mask.
2. Displacement and strain-energy density for each load case at baseline and final; individual compliance histories.
3. Normalized objective and stationarity residual vs outer iterations, cumulative total RHS and wall time, across methods.
4. Total wall time to each tolerance vs n; median with range and clearly marked budget-exhausted runs. Repeat at fixed mesh. Plot Hessian assembly/solve/trace cost and total FE work separately.
5. Peak RSS vs n, reduced free dimension and CG iterations vs outer iteration, residual history snapshots and Hessian condition/eigenvalue estimates. Plot actual/predicted reduction ratio and accepted alpha to diagnose the approximation.
6. Multiple-start final compliance vs stationarity; report which start and mesh produced each candidate.

Production table (fill per n/mesh/start; no numerical entries yet):

| Method | J final | Projected residual | Outer steps | Objective calls | K factors | State RHS | Hessian RHS | Total CG iters | Total sec | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PGD | — | — | — | — | — | — | — | — | — | — |
| BB-PGD | — | — | — | — | — | — | — | — | — | — |
| Newton–Cholesky | — | — | — | — | — | — | — | — | — | — |
| Newton–explicit CG | — | — | — | — | — | — | — | — | — | — |
| Newton–matrix-free CG | — | — | — | — | — | — | — | — | — | — |

## 12. Setup checklist and order of execution

- [ ] Reuse Experiment 02's tested volume projection, feasible QP, optimizer and line search.
- [ ] Generate two linked B-spline surfaces, exact volume weights, wedge reference mesh and three fixed patch load vectors.
- [ ] Run independent plate reference below; validate baseline symmetry and approximate compliance scale.
- [ ] Validate FE equilibrium, reactions, CalculiX agreement, mesh convergence, coordinate and stiffness derivatives.
- [ ] Compare H(v), reduced Newton directions and QP KKT at n=36; verify equality handling and trace accounting.
- [ ] Run n=64 from uniform and alternate starts with all methods, establish primary comparison.
- [ ] Scale n with fixed adequate mesh, replay linear systems, tune only through predeclared secondary studies.
- [ ] Report full timing, feasibility, residuals, objective quality, failure modes and crossover or lack thereof.

## 13. References

- Timoshenko, S. and Woinowsky-Krieger, S., *Theory of Plates and Shells*, 2nd ed., McGraw-Hill, 1959. Classical isotropic plate bending.
- Piegl, L. and Tiller, W., *The NURBS Book*, 2nd ed., Springer, 1997. Tensor-product spline geometry.
- Nocedal, J. and Wright, S. J., *Numerical Optimization*, 2nd ed., Springer, 2006. Newton-CG, active-set QP, line search.
- Bertsekas, D. P., “Projected Newton Methods for Optimization Problems with Simple Constraints,” SIAM J. Control Optim. 20(2), 1982, 221–246. https://doi.org/10.1137/0320018
- Hutchinson, M. F., “A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines,” Communications in Statistics – Simulation and Computation 19(2), 1990, 433–450. Rademacher trace estimator.
- CalculiX 2.18 documentation, C3D6: https://www.feacluster.com/CalculiX/ccx_2.18/doc/ccx/node36.html

## Appendix A — Executed standalone Ritz plate reference (Python)

Requires numpy and scipy. Save as `reference.py` and run with e.g. `OPENBLAS_NUM_THREADS=1 python reference.py`. This is a low-dimensional independent reference, not the 3D production solver; SLSQP success is not a proof of global optimum. Higher Ritz orders may require a numerically better-conditioned basis.

```python
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.linalg import cho_factor,cho_solve
from numpy.polynomial.legendre import leggauss,Legendre
from numpy.polynomial import Polynomial
L,W,E,nu,h0=300.,180.,70000.,.3,12.
patches=[(250,280,20,50),(250,280,130,160),(140,180,95,145)]
weights=np.array([.5,.3,.2]); force=20.
def knots(n):return np.r_[np.zeros(4),np.arange(1,n-3)/(n-3),np.ones(4)]
def quad(breaks,k=8):
 q,w=leggauss(k); return (np.concatenate([(lo+hi)/2+(hi-lo)/2*q for lo,hi in zip(breaks[:-1],breaks[1:])]),np.concatenate([(hi-lo)/2*w for lo,hi in zip(breaks[:-1],breaks[1:])]))
def basis(x,m,clamp):
 pol=[Legendre.basis(i,domain=[0,1]).convert(kind=Polynomial)*(Polynomial([0,0,1]) if clamp else 1) for i in range(m)]
 return [np.column_stack([p.deriv(d)(x) for p in pol]) for d in range(3)]
def tensor(a,b):return np.einsum('qi,rj->qrij',a,b).reshape(len(a)*len(b),a.shape[1]*b.shape[1])
for n,m in [(6,6),(6,8),(8,8)]:
 t=knots(n); a=(t[4:n+4]-t[:n])/4; a=np.outer(a,a).ravel(); x,wx=quad(np.unique(t)); y,wy=quad(np.unique(t)); w=np.outer(wx,wy).ravel()*L*W
 B=tensor(BSpline.design_matrix(x,t,3).toarray(),BSpline.design_matrix(y,t,3).toarray()); X=basis(x,m,True); Y=basis(y,m,False)
 A=tensor(X[2]/L**2,Y[0]); D=tensor(X[0],Y[2]/W**2); C=tensor(X[1]/L,Y[1]/W)
 # transformed curvature vectors, energy positive
 T=[np.sqrt((1+nu)/2)*(A+D),np.sqrt((1-nu)/2)*(A-D),np.sqrt(2*(1-nu))*C]; coef=E/(12*(1-nu**2))*w
 F=[]
 for x0,x1,y0,y1 in patches:
  xp,wp=quad([x0/L,x1/L]);yp,vp=quad([y0/W,y1/W]); P=tensor(basis(xp,m,True)[0],basis(yp,m,False)[0]); F.append(-force*(np.outer(wp,vp).ravel()@P)/((x1-x0)*(y1-y0)/(L*W)))
 F=np.array(F).T
 def raw(r):
  h=h0*(B@r); kh=coef*h**3; K=sum(v.T@(kh[:,None]*v) for v in T); u=cho_solve(cho_factor(K),F); js=np.sum(F*u,axis=0); energy=sum((v@u)**2 for v in T)@weights; g=-3*h0*B.T@(coef*h**2*energy); return js@weights,g,js
 j0=raw(np.ones(n*n))[0]
 def fun(r): j,g,_=raw(r);return j/j0,g/j0
 sol=minimize(fun,np.ones(n*n),jac=True,method='SLSQP',bounds=[(5/12,24/12)]*(n*n),constraints=[{'type':'eq','fun':lambda r:a@r-1,'jac':lambda r:a}],options={'ftol':1e-11,'maxiter':600})
 print(n,m,'baseline',raw(np.ones(n*n))[::2],'final',raw(sol.x)[::2],'improvement',1-sol.fun,'success',sol.success,'iters',sol.nit, 'minmax', min(sol.x)*12,max(sol.x)*12, 'volume',a@sol.x,flush=True)
 print(np.round(sol.x.reshape(n,n)*12,2),flush=True)

```
