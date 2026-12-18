# Experiment 1 — Verification of the Analytical Control Point Update System

**Course:** CSE/MATH 6644 — Numerical Linear Algebra  
**Application:** B-spline-based structural shape optimization  
**Test problem:** Cantilever beam  
**Status:** Implementation instructions; no experimental results are asserted.

## 1. Objective

Verify the formulation and numerical solution of the regularized approximate Newton system governing B-spline control point updates:

$$
\boxed{(2Q^TK^{-1}Q+\lambda I)\Delta\mathbf p=-\nabla J.}
$$

Reuse the existing cantilever geometry, Gmsh mesh, CalculiX structural analysis, and analytical sensitivity analysis. Assume the analytical first-order sensitivities are already functional. Do not reimplement them unless verification identifies an error.

The experiment must answer the following questions:

1. Does the analytical compliance gradient agree with central finite differences?
2. How accurately does the approximate Hessian represent the true Hessian?
3. Does the regularized update matrix satisfy the assumptions of conjugate gradient (CG)?
4. Does CG produce the same update as a direct solver?
5. Does matrix-free CG produce the same update as explicitly assembled CG?
6. Do the resulting control point updates improve the design and recover the known scalar benchmark optimum?

The primary purpose is **verification**, not demonstrating computational superiority. The small benchmark may favor a direct solver.

---

## 2. Cantilever test problem

Retain the existing benchmark. The following values are the working specifications from the preceding experiment plan; verify them against the current repository configuration and document any differences instead of silently changing a functioning test case.

| Parameter | Working specification |
|---|---:|
| Beam length | 300 mm |
| Initial beam height | 20 mm |
| Beam thickness | 2 mm |
| Young's modulus | 70,000 MPa |
| Poisson's ratio | 0.3 |
| Applied tip force | 5 N |
| B-spline degree | Bicubic |
| Initial control net | 4 × 4 |
| Permissible movement | Vertical only |
| Maximum movement | ±2 mm from baseline |
| Objective | Minimize compliance |
| Element type | C3D6, if used by existing sensitivity benchmark |

Use consistent units (N, mm, MPa), linear elasticity, small displacements, and a design-independent nodal load vector. Keep the constrained DOFs and their prescribed values fixed; the derivation assumes homogeneous essential boundary conditions.

### 2.1. Test Case A — Single design variable

Use the scalar parameterization in which opposite vertical movements increase the beam height symmetrically:

$$h(p)=20+2p,\qquad -2\le p\le 2.$$

For a uniformly thickened rectangular cantilever under a fixed transverse tip load, with no mass or volume penalty, the Euler–Bernoulli prediction is

$$I(p)=\frac{b h(p)^3}{12},\qquad J(p)=\frac{F^2L^3}{3EI(p)}.$$

Consequently, the beam-model compliance decreases monotonically with height and the predicted optimum is

$$\boxed{p^*=2\ \mathrm{mm}.}$$

This is a beam-theory reference for the specified uniform parameterization, not a proof of the optimum of an arbitrary finite-element model. Confirm that the existing scalar mapping actually changes height uniformly, rather than translating or bending the whole beam. Verify the discrete objective with a scalar sweep including both endpoints (for example, 21 evenly spaced points).

If the scalar parameter controls several original coordinates, use the chain rule. For a linear mapping $\mathbf c=\mathbf c_0+T p$, the scalar sensitivity is $K_p=\sum_i T_iK_{c_i}$.

### 2.2. Test Case B — Multiple design variables

Use the same initial geometry, but allow the eight control points in the two interior longitudinal columns of the 4 × 4 control net to move independently in the vertical direction. Keep both end columns fixed so the clamp and loaded end remain unchanged.

```text
clamped end                                    loaded end
   fixed       movable          movable          fixed
     o-----------p1---------------p5---------------o
     o-----------p2---------------p6---------------o
     o-----------p3---------------p7---------------o
     o-----------p4---------------p8---------------o
                      vertical movement only
```

$$\mathbf p=[p_1,\ldots,p_8]^T,\qquad -2\le p_i\le2.$$

The design variables are offsets from the initial control net, not absolute coordinates. Check mesh validity for all evaluated designs. This case is essential: a nonzero scalar SPD system is solved by CG in one iteration in exact arithmetic. Do not assume the global optimum of the eight-variable problem is known.

## 3. Required quantities and interface

At each design vector $\mathbf p$, expose the following from the current pipeline.

| Quantity | Description | Dimensions |
|---|---|---|
| $\mathbf p$ | Design vector | $n$ |
| $K$ | Reduced global stiffness matrix | $N\times N$ |
| $\mathbf u$ | Free structural displacement vector | $N$ |
| $\mathbf f$ | Free applied force vector | $N$ |
| $J$ | Compliance | Scalar |
| $\mathbf g$ | Analytical compliance gradient | $n$ |
| $K_i$ | Stiffness derivative w.r.t. $p_i$ | $N\times N$ |
| $Q$ | Sensitivity products $[K_1\mathbf u,\ldots,K_n\mathbf u]$ | $N\times n$ |

Here, $N$ is the number of free structural DOFs and $n$ is the number of design variables. It is sufficient to expose the products $K_i\mathbf u$; storing full derivative matrices is unnecessary.

- Keep element connectivity, element/node numbering, DOF ordering, material, quadrature, constraints, and force vector consistent throughout a derivative check.
- For perturbed designs, update mesh node coordinates using the existing differentiable B-spline mapping with fixed parametric coordinates and fixed topology; do not independently remesh.
- Ensure the assembled stiffness and its derivatives represent the same discretization as the displacement solve. If CalculiX uses internal transformations or differing integration conventions, reconcile them before proceeding.
- Verify the baseline structural residual $\|K\mathbf u-\mathbf f\|_2/\|\mathbf f\|_2$ and agreement between the displacement vectors from the existing solver and the exposed stiffness system. Account for output precision if reading CalculiX text results.
- Reuse a sparse direct factorization of $K$ for multiple right-hand sides at each geometry; never form $K^{-1}$ explicitly.
- Reject inverted or otherwise invalid elements. Record failures rather than hiding them.

If the current sensitivity implementation only returns scalar gradients, extend its assembly to expose $Q$ and the reduced stiffness matrix without changing the derivative formulation. These are necessary for Parts B–E.

---

# Part A — Verify the analytical gradient

## 4. Evaluate the existing analytical gradient

For design-independent loading,

$$K(\mathbf p)\mathbf u=\mathbf f,\qquad J(\mathbf p)=\mathbf f^T\mathbf u,$$

$$\boxed{g_i=-\mathbf u^TK_i\mathbf u.}$$

Use the existing sensitivity analysis as the analytical reference and store the objective and gradient for each design configuration.

## 5. Independently calculate central finite differences

For each design variable $p_i$, hold all other variables fixed and calculate

$$\boxed{g_i^{\mathrm{FD}}(h)=\frac{J(\mathbf p+h\mathbf e_i)-J(\mathbf p-h\mathbf e_i)}{2h}.}$$

Use perturbation sizes (mm):

$$h\in\{10^{-1},10^{-2},10^{-3},10^{-4},10^{-5},10^{-6}\}.$$

The sweep distinguishes truncation error from round-off and structural solver error. Central finite differences should show approximately second-order truncation error before numerical errors dominate, provided the discrete objective is smooth.

## 6. Quantify gradient error

$$E_g=\frac{\|\mathbf g-\mathbf g^{\mathrm{FD}}\|_2}{\|\mathbf g^{\mathrm{FD}}\|_2}.$$

Report per-component absolute errors as well, particularly for near-zero derivatives. If the reference norm vanishes, report absolute error rather than dividing by zero.

| Configuration | Case A | Case B |
|---|---|---|
| Initial | $p=0$ | $\mathbf p=\mathbf0$ |
| Perturbed 1 | $p=-1$ mm | Feasible nonzero design |
| Perturbed 2 | $p=1$ mm | Feasible nonzero design |
| Random interior | Seeded interior scalar | Seeded random interior vector |

Use a documented random seed, such as 42. Keep all central perturbations inside the permitted bounds and check mesh validity.

**Required output:** a log-log plot of $E_g$ versus $h$, with separate curves for each configuration, plus a table of the best observed error. An initial target is a minimum relative error below $10^{-5}$, subject to solver and output precision. Explain any failure to reach this target rather than adjusting it without justification.

---

# Part B — Construct and verify the Hessian

## 7. Assemble the approximate Hessian

For each design variable, compute

$$\mathbf q_i=K_i\mathbf u.$$

If the existing derivatives are element-based, assemble

$$\mathbf q_i=\sum_e L_e^T\frac{\partial K_e}{\partial p_i}\mathbf u_e,$$

where $L_e$ extracts the element DOFs from the global displacement vector (with consistent restriction to free DOFs).

Form

$$Q=[\mathbf q_1,\ldots,\mathbf q_n].$$

Factor the reduced $K$ once and solve the multiple-right-hand-side system

$$KZ=Q.$$

Then calculate

$$\boxed{\widetilde H=2Q^TZ=2Q^TK^{-1}Q.}$$

Verify the gradient independently from the sensitivity products:

$$\boxed{\mathbf g=-Q^T\mathbf u.}$$

Compare this result with the gradient from the existing sensitivity implementation. Record the residual of $KZ=Q$ as another assembly check.

## 8. Construct a finite-difference reference Hessian

Use central finite differences of the existing analytical gradient:

$$\boxed{H^{\mathrm{FD}}_{ij}(h)=\frac{g_i(\mathbf p+h\mathbf e_j)-g_i(\mathbf p-h\mathbf e_j)}{2h}.}$$

Each pair of perturbed gradient evaluations produces one complete column of the Hessian. Thus, only $2n$ gradient evaluations are required per perturbation size. Sweep the perturbation sizes from Part A, or a justified subset, and identify a range in which the reference Hessian is stable.

Measure the symmetry error of the raw finite-difference matrix. Retain the raw matrix for diagnostics; if a symmetric version is needed for eigenvalue analysis, use $(H^{\mathrm{FD}}+(H^{\mathrm{FD}})^T)/2$ and label it accordingly.

## 9. Compare the two Hessians

The exact compliance Hessian for fixed loading is

$$H_{ij}=2\mathbf u^TK_iK^{-1}K_j\mathbf u-\mathbf u^TK_{ij}\mathbf u,$$

where $K_{ij}=\partial^2K/(\partial p_i\partial p_j)$. This follows from differentiating equilibrium to obtain $K\mathbf u_{,j}=-K_j\mathbf u$ and differentiating $g_i=-\mathbf u^TK_i\mathbf u$.

The proposed approximation omits the second term. Calculate

$$E_H=\frac{\|\widetilde H-H^{\mathrm{FD}}\|_F}{\|H^{\mathrm{FD}}\|_F},\qquad R=H^{\mathrm{FD}}-\widetilde H.$$

If the reference norm is zero or negligible, use absolute error. The difference is not necessarily an implementation error: it estimates the omitted curvature contribution (plus finite-difference error). Unlike the gradient test, the approximate Hessian is not expected to converge to the reference Hessian as $h$ decreases.

**Required output:** heatmaps of $\widetilde H$, $H^{\mathrm{FD}}$, and $R$ using the same diverging color scale centered at zero; eigenvalue distributions for both Hessians; and the relative Hessian difference for each design. For the scalar case, use a numerical table instead of heatmaps if clearer.

---

# Part C — Verify the regularized control point update system

## 10. Construct the system

$$A=\widetilde H+\lambda I,\qquad \mathbf b=-\mathbf g,\qquad \boxed{A\Delta\mathbf p=\mathbf b.}$$

Scale regularization relative to the mean diagonal of the approximate Hessian:

$$s=\frac{\operatorname{tr}(\widetilde H)}{n},\qquad \lambda=\beta s,$$

$$\beta\in\{10^{-8},10^{-6},10^{-4},10^{-2},1\}.$$

If $s$ is numerically zero, investigate why and use a documented positive reference curvature scale with consistent units. Choose a fixed baseline $\beta$ (e.g., $10^{-4}$) for comparisons where regularization is not the independent variable.

## 11. Verify matrix properties

### 11.1. Symmetry

$$E_{\mathrm{sym}}=\frac{\|A-A^T\|_F}{\|A\|_F}.$$

A reasonable initial target is $E_{\mathrm{sym}}\le10^{-10}$. Investigate significant asymmetry rather than silently symmetrizing it. Round-off-level asymmetry may be removed before Cholesky and eigenvalue calculations, if recorded.

### 11.2. Positive definiteness

If $K$ is SPD,

$$\mathbf v^T\widetilde H\mathbf v=2(Q\mathbf v)^TK^{-1}(Q\mathbf v)\ge0.$$

Thus $\widetilde H$ is positive semidefinite, and adding $\lambda I$ with $\lambda>0$ yields an SPD matrix in exact arithmetic. This justifies CG.

Check the reduced structural matrix for symmetry and positive definiteness (e.g., suitable sparse factorization or smallest eigenvalue estimate). For the small update matrix, calculate its eigenvalues, verify that $\lambda_{\min}(A)>0$, and attempt a Cholesky factorization $A=LL^T$. If finite precision prevents positive definiteness at tiny regularization, record it as a result.

### 11.3. Conditioning

$$\boxed{\kappa_2(A)=\frac{\lambda_{\max}(A)}{\lambda_{\min}(A)}=\frac{\lambda_{\max}(\widetilde H)+\lambda}{\lambda_{\min}(\widetilde H)+\lambda}.}$$

Increasing regularization should improve conditioning (or leave it unchanged), but also changes the optimization step. Compare conditioning only for identical geometries and mappings.

**Required output:** condition number versus regularization plot, minimum/maximum eigenvalues, symmetry errors, and Cholesky success/failure flags.

---

# Part D — Compare direct and iterative solvers

## 12. Direct reference solution

Solve $A\Delta\mathbf p=\mathbf b$ by Cholesky factorization and two triangular solves. Do not explicitly invert $A$.

Record the update, true residual, factorization time, and triangular solve time.

## 13. Implement standalone conjugate gradient

Start from $\Delta\mathbf p_0=\mathbf0$ for each comparison. The routine should accept a matrix-vector function so the same implementation can be reused for the matrix-free case.

Core algorithm (illustrative Python; adapt to the repository):

```python
import numpy as np


def cg(matvec, b, tol=1e-8, maxiter=None):
    b = np.asarray(b, dtype=float)
    x = np.zeros_like(b)
    bnorm = np.linalg.norm(b)
    if bnorm == 0:
        return x, [x.copy()], [0.0], True
    if maxiter is None:
        maxiter = max(20, 10 * b.size)

    r = b.copy()  # x starts at zero
    d = r.copy()
    rr = r @ r
    iterates = [x.copy()]
    history = [np.linalg.norm(r) / bnorm]

    if history[-1] <= tol:
        return x, iterates, history, True

    for _ in range(maxiter):
        Ad = matvec(d)
        curvature = d @ Ad
        if not np.isfinite(curvature) or curvature <= 0:
            raise ArithmeticError("CG encountered nonpositive curvature")
        alpha = rr / curvature
        x = x + alpha * d
        r = r - alpha * Ad
        rr_new = r @ r
        iterates.append(x.copy())
        history.append(np.sqrt(rr_new) / bnorm)

        if history[-1] <= tol:
            # Independently check the true residual in floating point.
            r_true = b - matvec(x)
            if np.linalg.norm(r_true) / bnorm <= tol:
                return x, iterates, history, True
            # Restart if the recursive residual was overly optimistic.
            r = r_true
            d = r.copy()
            rr = r @ r
            continue

        d = r + (rr_new / rr) * d
        rr = rr_new

    converged = np.linalg.norm(b - matvec(x)) / bnorm <= tol
    return x, iterates, history, converged
```

Use tolerances $\tau\in\{10^{-4},10^{-6},10^{-8},10^{-10}\}$. Instrument all matrix-vector calls (including true-residual checks), iteration counts, and convergence status. Store iterates for error verification; for timing benchmarks, use identical instrumentation or disable unnecessary history consistently.

## 14. Verify CG against the reference

Calculate the relative solution error

$$E_{\Delta p}=\frac{\|\Delta\mathbf p_{\mathrm{CG}}-\Delta\mathbf p_{\mathrm{direct}}\|_2}{\|\Delta\mathbf p_{\mathrm{direct}}\|_2}$$

and true relative residual

$$E_r=\frac{\|\mathbf b-A\Delta\mathbf p_{\mathrm{CG}}\|_2}{\|\mathbf b\|_2}.$$

For zero reference norms, use absolute errors. Do not rely exclusively on the recursively calculated CG residual. Report nonconvergence explicitly. A small residual need not imply a small solution error for an ill-conditioned matrix.

### 14.1. Compare with theoretical convergence

For each CG iteration $m$, use the direct reference to compute

$$E_{A,m}=\frac{\|\Delta\mathbf p_m-\Delta\mathbf p_{\mathrm{direct}}\|_A}{\|\Delta\mathbf p_0-\Delta\mathbf p_{\mathrm{direct}}\|_A},\qquad \|\mathbf v\|_A=\sqrt{\mathbf v^TA\mathbf v}.$$

Compare against the exact-arithmetic bound

$$E_{A,m}\le 2\left(\frac{\sqrt{\kappa_2(A)}-1}{\sqrt{\kappa_2(A)}+1}\right)^m.$$

The bound applies to energy-norm error, not Euclidean residual. It may be pessimistic due to eigenvalue clustering, and finite precision can affect convergence. Treat the scalar case separately; CG should terminate in one iteration for a nonzero right-hand side in exact arithmetic.

**Required results table** (repeat for each design and regularization):

| Method | Iterations | True relative residual | Relative solution error | Runtime | Converged? |
|---|---:|---:|---:|---:|---|
| Cholesky | — | | Reference | | |
| CG, $10^{-4}$ | | | | | |
| CG, $10^{-6}$ | | | | | |
| CG, $10^{-8}$ | | | | | |
| CG, $10^{-10}$ | | | | | |

**Required plots:** true residual versus iteration, energy-norm error versus iteration with theoretical bound, and solution error versus requested tolerance. Generate true residual histories from stored iterates outside timed solver runs, or include the same diagnostic overhead for every method and report it.

---

# Part E — Verify the matrix-free formulation

## 15. Implement the matrix-free operator

Given an arbitrary $\mathbf v$,

$$\mathbf w=Q\mathbf v,\qquad K\mathbf z=\mathbf w,\qquad \boxed{A\mathbf v=2Q^T\mathbf z+\lambda\mathbf v.}$$

```python
def hessian_matvec(v, Q, solve_K, regularization):
    w = Q @ v
    z = solve_K(w)
    return 2.0 * (Q.T @ z) + regularization * v
```

`solve_K` must reuse one direct factorization per design rather than refactorizing for each multiplication. Direct inner solves isolate outer CG behavior; arbitrary inexact inner iterations may produce an operator that does not satisfy standard CG assumptions.

This implementation is matrix-free with respect to the update Hessian, not necessarily with respect to $K$ or $Q$.

## 16. Verify operator and solution equivalence

For at least ten reproducible random nonzero vectors, calculate

$$E_{\mathrm{matvec}}=\frac{\|A\mathbf v-A_{\mathrm{MF}}\mathbf v\|_2}{\|A\mathbf v\|_2}.$$

Expect agreement consistent with numerical precision and conditioning. Include the maximum and median errors. Repeat Part D using the matrix-free function and compare the solutions against explicit CG and Cholesky at the same $\lambda$ and tolerance.

| Method | Explicit Hessian? | Solver |
|---|---|---|
| Explicit direct | Yes | Cholesky |
| Explicit iterative | Yes | CG |
| Matrix-free iterative | No | CG |

Record setup time, solve time, total time, number of stiffness factorizations, number of stiffness right-hand-side solves, and number of matrix-vector products. Count a solve with $n$ right-hand sides as $n$ RHS solves and report the number of actual batched calls separately if useful.

For fair timing, use identical inputs and account for common setup and method-specific setup separately. If matrix-free regularization uses the exact mean diagonal $s$ computed from the explicit Hessian, disclose that its timing does not represent fully assembly-free setup; either charge the cost or use a common preselected dimensional $\lambda$ for the timing comparison. Repeat small timings multiple times, with warmup, and report median and variability rather than a single noisy measurement.

---

# Part F — Verify optimization behavior

## 17. Check descent

For nonzero gradient and an exact solution of the SPD system,

$$\mathbf g^T\Delta\mathbf p=-\mathbf g^TA^{-1}\mathbf g<0.$$

Check this numerically before updating the geometry. For inexact solves, verify it explicitly rather than assuming it. At a bound, descent of the raw direction does not necessarily imply descent of its projected displacement.

## 18. Apply bounded updates

Use the existing bound-constrained optimizer if suitable. Otherwise, use projected backtracking:

$$\mathbf p_{\mathrm{trial}}=\operatorname{clip}(\mathbf p_k+\alpha\Delta\mathbf p_k,\mathbf p_{\min},\mathbf p_{\max}),$$

$$\mathbf s=\mathbf p_{\mathrm{trial}}-\mathbf p_k.$$

Start with $\alpha=1$ and halve it after an unsuccessful trial. Reject invalid geometry or failed structural solves. Test descent with $\mathbf g^T\mathbf s$ and, for example, accept a feasible nonzero step satisfying

$$\mathbf g^T\mathbf s<0,\qquad J(\mathbf p_{\mathrm{trial}})\le J(\mathbf p_k)+c_1\mathbf g^T\mathbf s,$$

where $c_1=10^{-4}$. Set a maximum number of backtracking trials (e.g., 30). If the projected Newton-type direction fails, use a suitably scaled projected negative-gradient direction with the same acceptance rule; record each fallback. If neither succeeds, report failure or convergence according to the projected-gradient test, rather than accepting an increasing objective.

Clipping is not equivalent to exactly solving the bound-constrained quadratic subproblem. A full active-set or quadratic programming implementation is outside the required verification scope.

## 19. Compare predicted and actual objective changes

For the accepted displacement $\mathbf s$, evaluate the unregularized approximate quadratic model:

$$\Delta J_{\mathrm{pred}}=\mathbf g^T\mathbf s+\frac12\mathbf s^T\widetilde H\mathbf s,$$

$$\Delta J_{\mathrm{actual}}=J(\mathbf p_k+\mathbf s)-J(\mathbf p_k).$$

$$\rho=\frac{\Delta J_{\mathrm{actual}}}{\Delta J_{\mathrm{pred}}}.$$

Report $\rho$ only when the denominator is numerically meaningful; distinguish predicted increases from predicted decreases. For two negative changes:

| Ratio | Interpretation |
|---|---|
| $\rho\approx1$ | Accurate model prediction |
| $0<\rho<1$ | Model overpredicts improvement |
| $\rho>1$ | Model underpredicts improvement |
| $\rho<0$ | Predicted and actual changes have opposite signs |

The purpose is to assess the usefulness of the curvature approximation, even if it differs significantly from the exact Hessian. Regularization is used to compute the step; it is deliberately excluded from the objective prediction above.

## 20. Perform complete optimization runs

Start each run from the same geometry.

| Run | Optimization method | Update solver |
|---:|---|---|
| 1 | Projected gradient descent | None |
| 2 | Regularized approximate Newton | Cholesky |
| 3 | Regularized approximate Newton | Explicit CG |
| 4 | Regularized approximate Newton | Matrix-free CG |

Use identical geometry bounds, objective, discretization, stopping rule, and acceptance strategy. Use the same regularization strategy and CG tolerance (e.g., $10^{-8}$) for the relevant approximate Newton runs. Document the initial step scaling for gradient descent to provide a sensible baseline.

Record objective history, design vectors, projected-gradient norm, accepted step sizes, rejected trials, fallback events, number of FEA evaluations, stiffness solves, and cumulative runtime.

## 21. Define optimization convergence

At a constrained optimum the full gradient need not vanish. Use the projected gradient mapping

$$\mathbf g_{\mathrm{proj}}=\frac{\mathbf p-\operatorname{clip}(\mathbf p-\gamma\mathbf g,\mathbf p_{\min},\mathbf p_{\max})}{\gamma},$$

with fixed positive, appropriately scaled $\gamma$ (document its value and units). A possible initial criterion is

$$\frac{\|\mathbf g_{\mathrm{proj},k}\|_2}{\|\mathbf g_{\mathrm{proj},0}\|_2}\le10^{-6}.$$

If the initial projected gradient vanishes, the initial design is already first-order stationary for the box constraints. Also impose an absolute tolerance, maximum iteration count (e.g., 100), and monitor objective changes and control point movements. Do not label iteration-limit or line-search failure as convergence.

- **Case A:** compare the recovered optimum to $p^*=2$ mm and the discrete scalar sweep; report compliance and design error.
- **Case B:** compare final designs, objectives, constraint satisfaction, and stationarity across solvers. Agreement does not prove global optimality.

---

## 22. Recommended software organization

Keep the experiment separate from production code and call existing analysis/sensitivity functions through an adapter.

```text
experiments/
└── experiment_01/
    ├── README.md
    ├── config.yaml
    ├── run_experiment.py
    ├── test_cases.py
    ├── verify_gradient.py
    ├── construct_hessian.py
    ├── verify_hessian.py
    ├── verify_matrix_properties.py
    ├── conjugate_gradient.py
    ├── matrix_free_operator.py
    ├── compare_solvers.py
    ├── verify_optimization.py
    ├── generate_plots.py
    └── results/
        ├── data/
        ├── figures/
        └── summary.md
```

Suggested interface (adapt to the current repository):

```python
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp

@dataclass
class AnalysisResult:
    design_variables: np.ndarray
    stiffness_matrix: sp.spmatrix
    displacements: np.ndarray
    force_vector: np.ndarray
    compliance: float
    gradient: np.ndarray
    stiffness_sensitivity_products: np.ndarray  # Q, shape (N, n)
```

Suggested commands to implement and document in the README (not existing commands):

```bash
python experiments/experiment_01/run_experiment.py --case all
python experiments/experiment_01/generate_plots.py
```

Save raw arrays (including $A$, $Q$ where practical, reference and approximate Hessians, and design updates) in NPZ or sparse NPZ format. Save scalar metrics and iteration histories in CSV. Separate verification-only work from measured solver cost. Record hardware, language and library versions, Gmsh/CalculiX versions, random seed, mesh settings, solver options, and commands that regenerate every result.

## 23. Required figures and results

| Figure | Description | Purpose |
|---:|---|---|
| 1 | Initial geometry and control net | Define the benchmark |
| 2 | Gradient error vs FD perturbation size | Verify sensitivities |
| 3 | Approximate/FD Hessian and difference heatmaps | Assess curvature approximation |
| 4 | Hessian eigenvalue distributions | Investigate curvature |
| 5 | Condition number vs regularization | Quantify conditioning |
| 6 | CG residual vs iteration | Verify iterative convergence |
| 7 | CG energy-norm error and theoretical bound | Connect to course theory |
| 8 | Solution error vs CG tolerance | Quantify numerical accuracy |
| 9 | Predicted vs actual compliance change | Assess quadratic model |
| 10 | Compliance vs optimization iteration | Compare optimization methods |
| 11 | Compliance vs cumulative runtime | Compare computational efficiency |
| 12 | Initial and optimized geometries | Demonstrate engineering results |

Also produce a scalar objective sweep, a matrix-property table, a matrix-free equivalence table, and a solver timing/operation-count table. Use actual experimental data only. Do not invent convergence curves or claim unmeasured speedups.

## 24. Completion checklist

- [ ] Confirm existing cantilever configuration and design-variable mapping.
- [ ] Verify structural equilibrium and consistency of the exposed reduced stiffness matrix.
- [ ] Analytical gradient agrees with central finite differences.
- [ ] Gradient recovered from $Q$ agrees with existing sensitivity analysis.
- [ ] Finite-difference Hessian is stable with respect to perturbation size.
- [ ] Accuracy of approximate Hessian is quantified.
- [ ] Regularized update matrix is symmetric positive definite for the reported cases.
- [ ] Direct Cholesky reference solution is verified.
- [ ] CG converges to the direct solution within numerical tolerances, or failures are explained.
- [ ] CG convergence is compared against theoretical energy-norm bounds.
- [ ] Matrix-free operator agrees with explicitly assembled operator.
- [ ] Matrix-free and explicit CG produce consistent updates.
- [ ] Accepted optimization steps reduce compliance and satisfy geometry validity checks.
- [ ] Scalar optimization agrees with the known beam-theory optimum or discrete reference sweep.
- [ ] All final designs satisfy control point bounds.
- [ ] Runtime, iteration count, and stiffness solve count are recorded fairly.
- [ ] Raw results and figures are reproducible.
- [ ] Limitations and AI use are disclosed in the course report.

## 25. Scope, assumptions, and interpretation

The multivariable cantilever is the minimum useful test for the numerical linear algebra component. The scalar test verifies the engineering behavior and basic update formulation; it cannot establish CG scalability.

The formulation assumes linear elasticity, design-independent loading, fixed homogeneous constraints, an SPD reduced stiffness matrix, consistent mesh topology and DOF mapping, and compliance minimization. The Hessian approximation omits second-order stiffness derivatives and is not the exact Newton Hessian in general. A different objective, design-dependent load, or varying constraints would require modifications to the derivative equations.

The benchmark dimensions, proposed eight-variable case, numerical tolerances, seed, interfaces, and software layout are working specifications rather than verified facts about the latest repository. No code from the current repository has been inspected or executed in preparing these instructions. No results are asserted.

Once the verification is complete, proceed to larger control nets, matrix-free scalability, and preconditioning experiments. The key course contribution is the measured behavior of the iterative linear solver, not simply a reduction in structural compliance.
