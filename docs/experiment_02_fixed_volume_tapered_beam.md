# Experiment 02 — Fixed-volume, two-load B-spline cantilever

**Purpose:** Determine when regularized Newton updates outperform projected gradient descent (PGD) on the existing analytical compliance-sensitivity pipeline. This is the intermediate benchmark between Experiment 01 (small box-constrained cantilever) and Experiment 03 (a two-dimensional thickness field with several load cases).

**Status:** The specifications below are proposed. An independent Euler–Bernoulli reference calculation was actually executed; its numbers are provided in Section 9. No Gmsh/CalculiX or production-optimizer results are claimed. All dimensions are in mm, forces in N, stresses in MPa, and compliance in N·mm.

## 1. Why this is a better Newton benchmark

Experiment 01 used a 300 × 20 × 2 mm cantilever, a 5 N tip force, and bounded vertical control-point motion. Increasing section depth was generally beneficial, so the simple optimum was at a bound. PGD could move directly toward it without resolving much curvature.

Here, material must be redistributed, not added. Two independent load cases, a highly nonuniform bending-moment field, overlapping cubic B-spline basis functions and multiple thickness degrees of freedom produce coupled and ill-conditioned updates. Most coefficients of the 12-variable reference optimum are interior, with a small active set near the tip. A scalar step length cannot simultaneously address all curvature scales; Newton can.

Run n = 12 first, then 24 and 48. Do not change the physical problem when changing n. The primary comparison is outer convergence against PGD; the secondary comparison is the cost of Cholesky, explicit CG and matrix-free CG.

## 2. Geometry and material

| Quantity | Value |
|---|---:|
| Length L | 300 mm |
| Initial total in-plane depth h0 | 20 mm |
| Constant out-of-plane width b | 2 mm |
| Young's modulus E | 70,000 N/mm² |
| Poisson ratio | 0.30 |
| Depth coefficient bounds | 8 to 32 mm |
| Reference volume V0 | 12,000 mm³ |
| Optional density | 2.70e-6 kg/mm³ (32.4 g total) |

Axes: x runs from the clamped end to the tip; y is the bending direction; z is the width direction. The centerline is y=z=0. The design occupies 0 ≤ x ≤ L, −h(x)/2 ≤ y ≤ h(x)/2, −b/2 ≤ z ≤ b/2. Both upper and lower boundaries move symmetrically; no centerline or x/z control-point motion is permitted. The clamped section may change depth, but its x coordinate and center stay fixed. This intentionally does not model a fixed-sized mounting interface.

### 2.1 B-spline control net

Let s=x/L, t∈[0,1] be the transverse surface parameter. Use degree 3 in both directions. For n longitudinal control rows and 4 transverse columns, define open-uniform knots

```
U = [0,0,0,0, 1/(n-3), 2/(n-3), ..., (n-4)/(n-3), 1,1,1,1]
V = [0,0,0,0,1,1,1,1]
```

Zero-based indices i=0,...,n−1, j=0,...,3. Greville abscissae `xi[i]=(U[i+1]+U[i+2]+U[i+3])/3`. The original surface is

```
P[i,j] = (L*xi[i], (j/3-0.5)*h[i], 0)
h[i] = h0*r[i]
```

This represents exactly `S(s,t)=(L*s,(t-0.5)*h(s),0)` where `h(s)=h0*sum_i N_i(s)*r_i`. Extrude in z by ±b/2, or directly generate the equivalent volume mapping. Use n×4 control points but only n independent, linked variables `r_i`. Do not optimize 4n y coordinates independently. Initial `r_i=1`; bounds `0.4 ≤ r_i ≤ 1.6`. Positive basis and partition of unity ensure the actual depth remains within bounds.

For the existing CSV control net use `surface_id,u_index,v_index,point_id,x,y,z,is_design_var,u_tag,v_tag`; add a separate design-variable mapping file or group identifier so all four y coordinates in row i are driven by the same r_i. For the chain rule,

```
dP[i,j].y / dr[k] = h0*(j/3-0.5)*delta(i,k).
```

Control-point x coordinates MUST be the Greville positions, not equally spaced for n>4, otherwise x(s) is not linear and the following volume formula changes.

## 3. Loads and boundary conditions

Use small-strain, linear elastic statics. Fix translations 1,2,3 on every node on x=0. Do not impose symmetry-plane boundary conditions: use the entire solid. Separate the two independent load cases; never combine their force vectors into one load case.

| Case | Forces (global y direction) | Weight |
|---|---|---:|
| 1 | −5 N total at x=300, y=0 | 0.5 |
| 2 | −30 N total at x=300, y=0; +30 N total at x=270, y=0 | 0.5 |

Distribute each force along the line of nodes across the width z at the specified x and reference y=0. Use constant reference tributary-length weights summing to 1 (half weights at end nodes for uniform width spacing). The resultant of case 2 is zero and its moment about the origin is −900 N·mm around z. This force couple gives a different moment field from the tip force. Since x,z and the loaded centerline are fixed, f is independent of design; no follower force, traction-area dependence or load derivatives are introduced.

CalculiX deck: `*NODE`, `*ELEMENT,TYPE=C3D6,ELSET=SOLID`, `*MATERIAL`, `*ELASTIC`, `*SOLID SECTION`, `*BOUNDARY`, then one static load case per independent solve/deck using `*CLOAD`. Use `*NODE FILE` for U and RF if desired. Check reactions: case 1 +5 N in y and +1500 N·mm about z; case 2 zero resultant and +900 N·mm about z. Compute reaction moments from the nodal reaction forces and actual coordinates. The two load cases share identical stiffness; factor the reduced stiffness once at each design and solve both RHS together.

## 4. Optimization problem and volume constraint

Minimize weighted compliance `J(r)=sum_c w_c f_c^T u_c`, with `K(r)u_c=f_c`, subject to the above bounds and exact CAD material volume `V(r)=V0`.

For cubic B-spline N_i, `a_i=integral_0^1 N_i(s)ds=(U[i+4]-U[i])/4`. Thus `a_i>0`, `sum a_i=1`, and

```
V(r) = b*L*h0*(a.T @ r)
a.T @ r = 1
```

Use dimensionless variables r and normalized objective `F=J/J0`, where J0 is the weighted FEA compliance at r=ones for that fixed mesh. Both the gradient and curvature must be divided by J0. Save physical J as well. The same J0 must be used by all algorithms for a mesh. Do not normalize each load separately.

The equality is essential; deleting it makes the optimum all upper bounds again. Do not enforce it using a large penalty or clip independently and then rescale. Implement the exact Euclidean projection onto `C={r: l≤r≤u, a^T r=1}`:

```
P_C(z)[i] = clip(z[i]-theta*a[i], l[i], u[i])
find theta by bisection so a.T @ P_C(z) = 1
lo = min((z-u)/a); hi = max((z-l)/a)
```

If the weighted sum exceeds 1, increase theta. Aim for equality error ≤1e-12. Test feasibility and idempotence. This same projection defines the stationarity metric for every algorithm. The discrete wedge mesh approximates the CAD boundary; its integrated volume may differ slightly. Keep the exact CAD equality for the primary run, record mesh-volume error at every accepted step, and refine until its relative error is <0.5% at all reported designs. If using discrete mesh volume instead, derive its linear weights consistently and report it as a separate experiment; do not mix constraint definitions.

## 5. Mesh and FEA implementation

Use a fixed reference triangulation in the x–y plane, extruded through z to C3D6 wedges. Never remesh during the optimization: changing connectivity invalidates the analytical derivative of the discretized problem and introduces numerical noise. A structured mesh is acceptable even if the existing pipeline normally meshes via Gmsh OCC. A reference triangle mesh can be made in Gmsh, extruded with layers and `recombine=True`, or generated deterministically and imported to Gmsh/CalculiX. Assert element type 6-node prism (Gmsh type 6), not tetrahedron or brick. Verify positive orientation at all stiffness quadrature points and correct local node ordering in the export.

Reference node `(s,t,z)` maps to `(L*s,(t−0.5)*h(s),z)`; keep s,t,z and connectivity fixed. Analytical coordinate derivative is `(0,(t−0.5)*h0*N_i(s),0)`. Store the reference map and sparse derivative weights once. Include y=0 (even transverse subdivisions) and x=270 (longitudinal count divisible by 10). Use identical triangle orientation patterns across all solvers; checkerboard diagonals are recommended to reduce directional bias. Mesh sequence:

| Level | x intervals | y intervals | z layers | Nominal wedges |
|---|---:|---:|---:|---:|
| Debug | 60 | 8 | 1 | 960 |
| Standard | 120 | 12 | 2 | 5,760 |
| Fine | 240 | 24 | 2 | 23,040 |
| Optional thickness check | 240 | 24 | 4 | 46,080 |

Perform n=12/24 on standard first and n=48 on fine or a mesh demonstrated adequate for the shortest knot span. At fixed r, compare standard/fine J, individual case compliances, and directional derivative; target <2% change in J and <5% in representative directional derivatives. Refine if needed. C3D6 is a linear wedge; bending accuracy and aspect-ratio effects must be checked, not assumed. Match the quadrature, elastic constitutive matrix, BC reduction, and node order between the production stiffness assembly and CalculiX. Use an independent CalculiX check at baseline, an intermediate and final design; do not include external executable/I/O overhead in only one optimizer's timing. Log maximum displacement; the small-deflection model is intended.

## 6. Gradient and approximate Newton curvature

Let `K_i=dK/dr_i`, `K_ij=d²K/(dr_i dr_j)`, `Q_c[:,i]=K_i @ u_c` on free displacement DOFs. With fixed loads and symmetric K,

```
g = -sum_c w_c * Q_c.T @ u_c / J0
H_exact[i,j] = sum_c w_c * (2*(Q_c[:,i].T @ K^-1 @ Q_c[:,j]) - u_c.T @ K_ij @ u_c)/J0
H = 2*sum_c w_c * Q_c.T @ K^-1 @ Q_c / J0
A = (H+H.T)/2 + lambda*I
lambda = max(1e-4*trace(H)/n, 1e-12)   # normalized units
```

The floor is a proposed safeguard. With K SPD, H is PSD and positive lambda makes A SPD. H is NOT the exact Hessian: it omits second derivatives of stiffness. In the Euler–Bernoulli depth model K scales as h³; Section 9 demonstrates why this approximate curvature can still work well. Do not claim quadratic convergence from this approximation.

For the existing analytical C3D6 sensitivity pipeline, use the chain rule through nodal positions, Jacobian, B matrix and determinant to assemble `K_i @ u_c` without retaining global K_i. Accumulate each element contribution to Q_c and g. Factor K once per accepted design; reuse for every displacement and Hessian RHS. In the explicit methods, batch RHS solves if memory permits. In matrix-free mode, `A(v)=2*sum_c w_c Q_c.T @ solve(K,Q_c@v)/J0 + lambda*v`. For multiple cases, solve the RHS block simultaneously. Do not assemble H or Z in a purportedly matrix-free run.

**Regularization fairness:** exact trace is easy for explicit H. For a strictly matrix-free method an exact trace requires n applications (per case), negating much of its advantage. Run (a) matched-exact-lambda diagnostic, timing and labeling the trace cost, then (b) all methods using the same deterministic Rademacher probe estimate: `trace_hat=mean(z.T@H(z))` for m=16 probes, seed 2026, `numpy.random.default_rng`, draws from {−1,+1}. Use identical probe vectors across methods at a given n, include their cost, and repeat m=8,32 if sensitivity matters. Always use the positive floor. In (b) an explicit method may compute the same estimate using its already assembled H. Report which policy was used. Matrix-free means Hessian-free; Q may still be stored. Truly Q-free is an optional separate variant with directional stiffness actions and adjoint accumulation.

## 7. Four optimization methods (common constraint handling)

Use the same feasible initial point, mesh, gradient, stationarity test, globalization and budget. A box-only projected Newton implementation from Experiment 01 cannot simply be reused: it would violate the material equality. The following extension retains the three linear solver kernels but uses them inside the same feasible quadratic subproblem. It is a deliberate algorithm change shared by all Newton variants.

### 7.1 PGD

`d=P_C(r-s*g)-r`. Primary plain PGD uses `s=1` in normalized coordinates. Also include a strong spectral (Barzilai–Borwein) PGD baseline: first s=1, subsequently `s=clip((dr.T@dr)/(dr.T@dg),1e-4,1e4)` if denominator positive, otherwise 1. Both use the common line search. If your existing PGD adapts step size differently, retain it as an additional baseline. Do not interpret a win only against an arbitrarily slow fixed-step PGD as strong evidence.

### 7.2 Regularized approximate Newton: constrained quadratic model

At each outer iteration solve the convex SPD quadratic subproblem

```
min_d g.T @ d + 0.5*d.T @ A @ d
s.t. a.T @ d = 0, l-r <= d <= u-r.
```

Use a primal feasible active-set QP algorithm shared by all three Newton methods (or equivalent well-tested solver with the same linear kernel). Start d=0; initialize working set with variables on bounds. At current feasible d, q=g+A@d. Let F denote free indices and a_F corresponding equality weights. A null-space operator U has orthonormal columns spanning vectors supported on F and orthogonal to a_F. Solve

```
(U.T @ A @ U) z = -U.T @ q
v = U @ z
```

Move d along v by `min(1, first positive step to a bound)`; add a blocking bound if step <1. If v is numerically zero, compute equality multiplier `mu=−(a_F.T@q_F)/(a_F.T@a_F)` when free variables exist, and test reduced gradient `q+mu*a`: lower-bound entries must be ≥0, upper-bound entries ≤0. Release the most violating bound and repeat until feasible KKT. With one free variable, tangent dimension is zero and multiplier tests still apply. With no free variables, look for a multiplier interval satisfying all bound signs; if empty, release a conflicting lower/upper pair and continue. Use deterministic tie breaking and tolerances; if active-set cycling or failure occurs, log it and use the PGD fallback. An off-the-shelf QP can validate the small-n implementation but should not silently replace the kernel being benchmarked. Require QP stationarity residual ≤1e-8 in normalized units in the accuracy study (or report achievable residual for inexact solves). For the large experiment use warm-started working sets, not infeasible steps.

| Method | Reduced linear-system implementation |
|---|---|
| Newton–Cholesky | Form H and A; factor SPD reduced matrix; triangular solves. |
| Newton–explicit CG | Form H and A; CG on the same reduced operator, initially zero. |
| Newton–matrix-free CG | Apply `U.T @ A(U@v)` with reused K factor; no dense H/Z. Use an implicit Householder null-space for scalable runs. |

Use CG relative residual 1e-8 (and absolute 1e-12) for accuracy study, max 5× reduced dimension; test 1e-3 and 1e-5 for inexact solves separately. Start unpreconditioned, then compare a common Jacobi preconditioner (positive diagonal of reduced operator, explicit or estimated; account for setup cost). Report residual histories, inner CG iterations and number of working-set solves. Do not apply ordinary CG to an indefinite equality-constrained KKT matrix. The null-space system above is SPD.

### 7.3 Common line search and stopping

The QP and PGD directions are feasible from r; trial `r_new=r+alpha*d` remains feasible for alpha∈[0,1]. Start alpha=1, halve until `F(r_new) ≤ F(r)+1e-4*alpha*(g.T@d)`. Reject any invalid mesh/stiffness solve and halve. Recompute equilibrium for each trial, not gradients unless accepted. If g.T@d≥0 (except at stationarity), the QP fails, or no accepted step above 2^-30, use a PGD fallback and log why; if fallback fails, terminate with failure. No silent projection of a Newton step after the equality-constrained solve.

Stop on `||r-P_C(r-g)||_inf ≤ 1e-7` with `|a.T@r−1|≤1e-10`; report success at 1e-5 and 1e-6 as intermediate milestones. Compliance stagnation is not a success criterion. Set max accepted outer steps 2,000, max objective evaluations 10,000; report budget exhaustion explicitly. The projection residual uses unit s regardless of the method. Store J0 separately. Near convergence, also report objective gap to the best independently feasible reference (not necessarily a global optimum in FEA).

## 8. Verification tests before timing

1. Check control-net mapping, B-spline partition of unity, positive Jacobians, node-set invariance and load resultants for baseline and three random feasible designs.
2. Check FEA K symmetry, positive definiteness after BCs, residual `||Ku-f||/||f||≤1e-9`, and `f^T u=u^T K u=2*strain_energy` for each load. Validate with CalculiX as above.
3. At strictly interior feasible designs, use central finite difference in at least five normalized equality-tangent directions. For eps in {1e-3,...,1e-7}, compare `(F(r+eps*v)-F(r-eps*v))/(2eps)` with `g.T@v`. Expect a U-shaped error curve and best relative error <1e-4 (or absolute error scaled by max(1,|g.T@v|) if near zero). Also check individual K_i actions with finite differences of K. Do not difference across active bounds without a feasible one-sided test.
4. At n=12, compare explicit H@v and matrix-free H(v) for 10 seeded vectors; relative error target 1e-9. Verify symmetry, PSD before regularization, SPD after and positive reduced eigenvalues. Compare all three solutions for identical A, q, working set and RHS to Cholesky (relative residual ≤1e-8; direction error scales with condition number).
5. Compare exact directional Hessian from finite differences of gradients with H (they need not match). Report missing-term norm or `v.T H v / (v.T H_exact v)` where denominator nonzero; interpret negative exact curvature separately.
6. Validate equality projection and active-set QP KKT conditions independently with scipy SLSQP or a convex QP solver at small n. Verify every accepted step reduces F and respects the material constraint.

## 9. Independent analytical and numerical reference — actual executed results

For a slender Euler–Bernoulli beam with rectangular section, `I(x)=b*h(x)^3/12`. The bending-only compliance of case c is `J_c=integral M_c(x)^2/(E*I(x)) dx`. The load signs do not affect these individual energies:

```
M1(x) = 5*(L-x)
M2(x) = 30*((L-x) - max(270-x,0))
S(x) = 0.5*M1(x)^2 + 0.5*M2(x)^2
J = (12/(E*b))*integral_0^L S(x)/h(x)^3 dx
```

This gives uniform baseline J1=2.410714286 and J2=2.430000000 N·mm (weighted J0=2.420357143). In the continuous, bounded thickness problem, the unconstrained stationarity condition is `h(x) ∝ S(x)^(1/4)`; clip to [8,32] and choose the multiplier to satisfy the volume. The finite B-spline optimization instead has coupled coefficients, and this continuous solution is only a sanity check. In the beam surrogate the B-spline objective is convex (strictly convex when all basis directions affect nonzero-energy regions), so the numerical reference is a global solution to numerical tolerance. The 3D FEA objective need not share that guarantee.

Using h=h0*B*r, the normalized exact beam gradient and Hessian are

```
g_i = -(36*h0/(E*b*J0))*integral S*N_i/h^4 dx
H_exact_ij = (144*h0^2/(E*b*J0))*integral S*N_i*N_j/h^5 dx
```

The state-response-only curvature for the corresponding statically determinate bending model is `H_approx=(3/2)*H_exact`. To see this, bending strain energy is weighted by `1/(E I)`, its first stiffness variation is proportional to `3/h`, and the state-response term contributes `2*(3/h)^2=18/h^2`, while the exact second derivative of h^-3 contributes `12/h^2`. Equivalently, bending moment is independent of stiffness and the derivative of curvature is local. This relation is NOT expected to hold identically for a 3D elasticity mesh. In this reference, 1.5× curvature predicts an approximate local contraction near 1/3 when the correct active set is fixed and regularization is small; convergence is linear rather than quadratic.

Executed numerical reference: 16-point Gauss–Legendre per nonzero knot span, split also at x=270; scipy SLSQP with analytic gradient and exact equality, `ftol=1e-13`. The following are measured reduced-model results, not FEA.

| n | J0 (N·mm) | J* (N·mm) | Reduction | Baseline exact Hessian condition number on equality tangent | Minimum coefficient |
|---:|---:|---:|---:|---:|---:|
| 12 | 2.420357 | 2.103683 | 13.08% | 276 | 8 mm |
| 24 | 2.420357 | 2.099425 | 13.26% | 1,582 | 8 mm |
| 48 | 2.420357 | 2.098556 | 13.30% | 7,648 | 8 mm |

n=12 reference depth coefficients, root to tip (mm): `[24.6799,24.4001,23.6199,22.7448,21.5254,20.8968,19.3362,19.6816,16.7925,21.2965,9.9305,8.0000]`. The control coefficients themselves need not be monotonic; plot the evaluated smooth curve as well. The optimizer retains more material near the root, maintains depth where the force couple supplies moment, and thins near the tip.

The following actual iteration counts come from a separate Python reference optimization using normalized F, the same projection and Armijo line search, a direct active-set QP for the approximate Newton curvature `1.5*H_exact + lambda*I`, and the same 1e-7 projected residual stopping condition. Plain PGD uses s=1; BB-PGD uses the rule in Section 7. Accepted updates are shown; no FEA cost is represented.

| n | Plain PGD updates | Spectral BB-PGD updates | Approximate Newton updates | Newton / BB-PGD reduction in update count |
|---:|---:|---:|---:|---:|
| 12 | 188 | 43 | 14 | 67% fewer |
| 24 | 509 | 45 | 14 | 69% fewer |
| 48 | 999 | 42 | 15 | 64% fewer |

All methods agreed with the SLSQP optimum to the displayed compliance precision. These results establish a plausible Newton-favorable case, not a guaranteed wall-time advantage. The reference intentionally tests approximate curvature rather than giving Newton the exact Hessian. The Python reproduction is included at the end of this file.

## 10. Production experiment matrix and expected FEA outcomes

- Run n=12,24,48 with initial r=ones, all four methods plus BB-PGD. Use identical mesh at each n (for a fixed-mesh scaling plot use the fine mesh for all n). Separately study mesh convergence at n=12. Repeat timing at least three times; record median and range, fixed threads, same BLAS/sparse-solver backend.
- Robustness study: project `1+0.15*normal(0,1)` with RNG seeds 2026,2027,2028 onto C; all methods share each initial design. Also test deterministic feasible tip-heavy start `P_C(1+0.3*(2*xi−1))`.
- Regularization sweep beta={1e-6,1e-4,1e-2}, one change at a time. Test inner CG tolerance and preconditioning only after the matched-accuracy baseline.
- Hypotheses: (i) FEA depth trends and reduction should be qualitatively similar to the beam reference; (ii) Newton will require fewer outer updates than plain PGD, and may beat spectral PGD, especially at stringent tolerance; (iii) Newton–Cholesky likely wins among Newton methods at small n; (iv) explicit CG and Cholesky may give nearly identical outer histories; (v) matrix-free CG may be slower at n=12–48 because each matvec needs structural solves. Actual FEA compliance and timing are unknown; shear, local force application and solid-element errors can alter the reference numbers.
- Success: feasible converged designs, agreement of methods at a common stationary solution when starting identically (target relative compliance difference ≤1e-4; if not, investigate), verified sensitivities, and an explained break-even or lack thereof. Do not tune away a negative result.

## 11. Output requirements and timing accounting

Suggested layout (adapt to existing repository):

```
experiments/02_tapered_beam/{config.yaml,control_points.csv,design_map.json,reference_mesh.*,run.py,reference.py}
results/02_tapered_beam/<mesh>/<n>/<seed>/<method>/
  config_resolved.yaml, iterations.csv, linear_solves.csv, final_control_points.csv
  final_mesh.inp, final_displacements.*, summary.json, figures/
```

`iterations.csv`: accepted iteration, attempted objective evaluations, J and J_c, F, projected residual, volume error, mesh volume, min Jacobian, r min/max, active lower/upper counts, alpha, fallback, cumulative wall time. `linear_solves.csv`: outer/QP working-set iteration, dimensions, CG count, residual, trace policy/estimate, lambda, condition estimate, factorization/solve/matvec costs. Count sparse K factorizations, state RHS solves, Hessian RHS solves and line-search state solves separately (block calls and RHS counts); a multi-RHS call is not one RHS. Timing phases: mesh morph, stiffness assembly, factorization, state solves, gradient/Q assembly, trace, Hessian assembly, QP/linear solves, line search and total. Include logging overhead consistently; record peak process RSS.

Plots: (1) baseline/final shape overlaid with evaluated depth and control coefficients; (2) load-specific bending moments and compliance; (3) F versus outer iteration and wall time; (4) projected residual versus outer iterations, state RHS work and wall time; (5) eigenvalue spectra/condition numbers and inner CG residual; (6) stacked total runtime by phase. Use the same scales and stopping marks across methods.

Fill in the production result table for each n:

| Method | J final | Projected residual | Accepted updates | All objective calls | K factorizations | Total RHS | CG iters | Total seconds | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PGD | — | — | — | — | — | — | — | — | — |
| BB-PGD | — | — | — | — | — | — | — | — | — |
| Newton–Cholesky | — | — | — | — | — | — | — | — | — |
| Newton–explicit CG | — | — | — | — | — | — | — | — | — |
| Newton–matrix-free CG | — | — | — | — | — | — | — | — | — |

## 12. Setup checklist

- [ ] Create linked control net and exact volume weights; implement projection and tests.
- [ ] Generate reference wedge mesh with invariant node IDs, sets and load vectors.
- [ ] Cross-check production K/u/J with CalculiX and mesh convergence.
- [ ] Implement multiple RHS, normalized g/H, matched trace policy and three reduced solver kernels.
- [ ] Implement feasible active-set QP, PGD/BB-PGD, common line search and residual tests.
- [ ] Run standalone reference below; reproduce numerical targets.
- [ ] Verify all derivatives and directions before timing; run matrix and plots above.

## 13. References

- Piegl, L. and Tiller, W., *The NURBS Book*, 2nd ed., Springer, 1997. B-spline basis and geometry.
- Bertsekas, D. P., “Projected Newton Methods for Optimization Problems with Simple Constraints,” SIAM Journal on Control and Optimization 20(2), 1982, 221–246. https://doi.org/10.1137/0320018 (bound-constrained Newton and globalization; the feasible equality QP above is an extension specific to this benchmark).
- Nocedal, J. and Wright, S. J., *Numerical Optimization*, 2nd ed., Springer, 2006. Active-set QP, CG, line searches.
- CalculiX 2.18 documentation, C3D6 wedge: https://www.feacluster.com/CalculiX/ccx_2.18/doc/ccx/node36.html

## Appendix A — Executed standalone beam reference (Python)

Requires numpy and scipy. Save the following as `reference.py`; run e.g. `OPENBLAS_NUM_THREADS=1 python reference.py`. The small direct QP is for this particular reference and does not handle all degenerate working sets; use the more robust production protocol in Section 7. Printed `J` for the method loop is normalized by J0; the preceding SLSQP line gives physical J. `ev` counts function invocations in this script including gradient calls and repeated current evaluations; it is not a production FEA cost measure.

```python
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from numpy.polynomial.legendre import leggauss
L=300.; E=70000.; b=2.; h0=20.
for n in [12,24,48]:
 t=np.r_[np.zeros(4),np.arange(1,n-3)/(n-3),np.ones(4)]
 a=(t[4:n+4]-t[:n])/4
 breaks=np.unique(np.r_[t,.9]); q,w=leggauss(16); x=np.concatenate([(lo+hi)/2+(hi-lo)/2*q for lo,hi in zip(breaks[:-1],breaks[1:])]); W=np.concatenate([(hi-lo)/2*w for lo,hi in zip(breaks[:-1],breaks[1:])]); B=BSpline.design_matrix(x,t,3).toarray();
 M1=5*L*(1-x); M2=30*L*(np.maximum(1-x,0)-np.maximum(.9-x,0)); c=W*L*12/(E*b)*(.5*M1**2+.5*M2**2)
 def fun(r):
  h=20*(B@r); return np.sum(c/h**3), -60*B.T@(c/h**4)
 J0=fun(np.ones(n))[0]
 def f(r):
  j,g=fun(r); return j/J0,g/J0
 sol=minimize(f,np.ones(n),jac=True,method='SLSQP',bounds=[(.4,1.6)]*n,constraints=[{'type':'eq','fun':lambda r:a@r-1,'jac':lambda r:a}],options={'ftol':1e-13,'maxiter':2000})
 r=sol.x; h=20*(B@r); H=B.T@((12*400*c/h**5)[:,None]*B)/J0
 from scipy.linalg import null_space
 U=null_space(a[None,:]); eig=np.linalg.eigvalsh(U.T@H@U)
 H0=B.T@((12*400*c/(20**5))[:,None]*B)/J0; eig0=np.linalg.eigvalsh(U.T@H0@U)
 # KKT mapping
 def proj(z):
  lo=np.min((z-1.6)/a); hi=np.max((z-.4)/a)
  for _ in range(70):
   mid=(lo+hi)/2
   if a@np.clip(z-mid*a,.4,1.6)>1:lo=mid
   else:hi=mid
  return np.clip(z-(lo+hi)/2*a,.4,1.6)
 print(n, 'J0',J0,'J',fun(r)[0], 'reduction',1-sol.fun,'success',sol.success,'niter',sol.nit,'KKT',np.linalg.norm(r-proj(r-f(r)[1]),np.inf),'cond0',eig0[-1]/eig0[0],'condfinal',eig[-1]/eig[0], 'coeff',np.round(r*20,4))
 # compare scalar PGD vs 1.5*exact Hessian (state-response-only curvature), QP active-set
 def solveqp(H,g,r):
  l=.4-r; u=1.6-r; d=np.zeros(n); W=np.where(np.abs(l)<1e-10,-1,np.where(np.abs(u)<1e-10,1,0));
  for it in range(20*n):
   F=np.flatnonzero(W==0); A=np.flatnonzero(W!=0); q=g+H@d; v=np.zeros(n)
   if len(F)<1: raise RuntimeError('no free')
   hf=H[np.ix_(F,F)]; af=a[F]; z=np.linalg.solve(hf,np.column_stack([-q[F],af])); lam=(af@z[:,0])/(af@z[:,1]); v[F]=z[:,0]-lam*z[:,1]
   if np.linalg.norm(v,np.inf)<1e-10:
    qbar=q+lam*a; viol=W*qbar; viol[F]=-np.inf
    if len(A)==0 or np.max(viol)<1e-11: return d
    W[np.argmax(viol)]=0; continue
   al=np.full(n,np.inf); pos=v>1e-12; neg=v<-1e-12; al[pos]=(u[pos]-d[pos])/v[pos]; al[neg]=(l[neg]-d[neg])/v[neg]; j=np.argmin(al); step=max(0,min(1,al[j])); d+=step*v
   if step<1-1e-12: W[j]=1 if v[j]>0 else -1
  raise RuntimeError('QP loop')
 for method in ['PGD','BB-PGD','Newton']:
  r=np.ones(n); oldr=oldg=None; ev=0
  for k in range(20000):
   j,g=f(r); ev+=1; res=np.linalg.norm(r-proj(r-g),np.inf)
   if res<1e-7:break
   if method=='Newton':
    h=20*(B@r); H=1.5*B.T@((12*400*c/h**5)[:,None]*B)/J0; H+=1e-4*np.trace(H)/n*np.eye(n); d=solveqp(H,g,r)
   else:
    s=1.
    if method=='BB-PGD' and oldr is not None:
     dr=r-oldr; dg=g-oldg; s=np.clip(dr@dr/max(dr@dg,1e-30),1e-4,1e4)
    d=proj(r-s*g)-r
   alpha=1.; oldr=r.copy(); oldg=g.copy()
   while alpha>1e-12:
    new=r+alpha*d; j2=f(new)[0]; ev+=1
    if j2<=j+1e-4*alpha*(g@d)+1e-15: break
    alpha*=.5
   r=new
  print(method,k,ev,res,f(r)[0])

```
