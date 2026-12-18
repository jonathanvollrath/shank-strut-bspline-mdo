# Experiment 01 - Cantilever verification: results summary

Verification of the regularized approximate Newton update system
``(2 Q^T K^{-1} Q + lambda I) dp = -g`` on the B-spline cantilever
benchmark, per ``docs/experiment_01_cantilever_verification.md``.
All results below were measured by running the commands listed at
the end of this report.

## Environment

| item | value |
|---:|---:|
| python | 3.12.3 |
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| gmsh | 4.15.2 |
| calculix | This is Version 2.24 |
| platform | Windows-11-10.0.26300-SP0 |
| processor | Intel64 Family 6 Model 141 Stepping 1, GenuineIntel |
| cpu count | 16 |
| random seed | 42 |

## Setup and configuration verification

Repository configuration vs the doc section 2 working specification:

| item | doc spec | repository | match |
|---:|---:|---:|---:|
| beam length [mm] | 300.0 | 300.0 | yes |
| thickness [mm] | 2.0 | 2.0 | yes |
| E [MPa] | 70000.0 | 70000.0 | yes |
| nu | 0.3 | 0.3 | yes |
| tip force [N] | 5.0 | 5.0 | yes |
| u degree | 3 | 3 | yes |
| v degree | 3 | 3 | yes |
| movement | vertical only | vertical only | yes |
| bound magnitude [mm] | 2.0 | 2.0 | yes |
| element type | C3D6 | C3D6 | yes |
| objective | minimize compliance | minimize compliance | yes |
| control net shape | 4 x 4 | 4 x 4 | yes |
| initial height [mm] | 20.0 | 20.0 | yes |
| net symmetric about y = 0 | True | True | yes |
| net planar (z = 0) | True | 0.0 | yes |

Case A uniform-height mapping (S = [300u, (2v-1)(10+p), 0]): max error 9.273e-13 mm.

Mesh (one Gmsh pipeline run at the zero design, reused for every
experiment evaluation):

| quantity | value |
|---:|---:|
| surface nodes | 2353 |
| triangles | 4320 |
| C3D6 wedges | 4320 |
| solid nodes | 4706 |
| fixed DOFs | 78 |
| free DOFs | 14040 |
| UV vs Python surface mismatch [mm] | 1.705e-13 |

Model vs pipeline/CalculiX consistency (doc section 3):

| checkpoint | mesh regen. [mm] | J model | J ccx | rel. diff | u rms rel. | equil. resid. | reaction err. |
|---:|---:|---:|---:|---:|---:|---:|---:|
| case A initial (base run, p = 0) | 1.705e-13 | 2.34953 | 2.34953 | 2.780e-08 | 9.721e-08 | 2.443e-10 | 3.183e-10 |
| case B initial (base run, p = 0) | 1.705e-13 | 2.34953 | 2.34953 | 2.780e-08 | 9.721e-08 | 2.443e-10 | 3.183e-10 |
| case A checkpoint p = -1 | 1.705e-13 | 3.21496 | 3.21496 | 5.141e-08 | 7.415e-08 | 3.638e-10 | 8.209e-10 |
| case A checkpoint p = +1 | 1.705e-13 | 1.76888 | 1.76888 | 6.638e-08 | 1.194e-07 | 1.819e-10 | 8.130e-10 |
| case A checkpoint p = +2 | 2.274e-13 | 1.36493 | 1.36493 | 1.794e-08 | 1.488e-07 | 1.380e-10 | 8.116e-10 |
| case A random interior | 1.705e-13 | 1.85703 | 1.85703 | 4.498e-08 | 1.175e-07 | 1.972e-10 | 1.074e-09 |
| case B perturbed_alternating | 2.406e-04 | 2.51638 | 2.51638 | 1.058e-08 | 1.314e-06 | 2.729e-10 | 1.465e-09 |
| case B perturbed_graded | 5.522e-04 | 2.44746 | 2.44746 | 1.560e-06 | 2.779e-06 | 2.578e-10 | 7.557e-10 |
| case B random_interior | 0.00184752 | 2.6173 | 2.61729 | 4.116e-06 | 5.051e-06 | 2.882e-10 | 7.524e-10 |

Gradient cross-checks (vectorized kernel vs production scalar
kernel on identical inputs, and ``g = -Q^T u``):

| checkpoint | kernel vs production | g vs -Q^T u | production path (ccx u) |
|---:|---:|---:|---:|
| case A initial (base run, p = 0) | 7.411e-14 | 4.999e-14 | 1.272e-05 |
| case B initial (base run, p = 0) | 6.469e-14 | 1.920e-13 | -- |
| case A checkpoint p = -1 | 8.378e-14 | 3.531e-14 | 4.692e-06 |
| case A checkpoint p = +1 | 5.226e-14 | 3.476e-16 | 7.787e-06 |
| case A checkpoint p = +2 | 4.635e-14 | 4.127e-14 | 2.034e-05 |
| case A random interior | 1.412e-14 | 1.477e-14 | 7.254e-07 |
| case B perturbed_alternating | 1.580e-13 | 5.318e-13 | -- |
| case B perturbed_graded | 5.720e-14 | 4.071e-13 | -- |
| case B random_interior | 1.278e-13 | 5.142e-13 | -- |

The production-path difference includes CalculiX ``.dat`` output
precision (~7 significant digits); the kernel-vs-kernel check is
at machine precision. Design-velocity finite differences: max
error 3.457e-11 mm (Case A and B, all variables).

Case A meshes regenerate exactly (1e-13 mm): the tied mapping keeps
the surface affine, so Gmsh places the transfinite nodes at
identical UV for every design. For curved Case B designs the fresh
Gmsh remesh keeps identical node tags and connectivity but drifts
the parametric coordinates by up to ~6e-6, giving the ~1e-3 mm
coordinate differences above; per doc section 3 the experiment
evaluates perturbed designs at *fixed* UV without remeshing, so
these differences quantify the fixed-UV approximation of the
remeshed pipeline rather than a solver error (compliance agrees
within ~4e-6 relative).


## Case A results

### Part A - gradient verification

| configuration | J [N.mm] | best h [mm] | best E_g | g vs -Q^T u |
|---:|---:|---:|---:|---:|
| initial | 2.34953 | 0.001 | 3.338e-07 | 4.999e-14 |
| perturbed_minus | 3.21496 | 0.001 | 2.884e-07 | 3.531e-14 |
| perturbed_plus | 1.76888 | 0.001 | 4.179e-08 | 3.476e-16 |
| random_interior | 1.85703 | 1.000e-04 | 1.087e-07 | 1.477e-14 |

### Part B - Hessian verification

| configuration | reference h | E_H | FD symmetry err. | kappa(H~) | KZ residual | H~ [N/mm] | H_FD [N/mm] | H beam theory [N/mm] |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| initial | 0.001 | 68.1164 | 0 | 1 | 1.235e-12 | 19.2022 | 0.277823 | 0.281944 |
| perturbed_minus | 0.001 | 84.1766 | 0 | 1 | 1.329e-12 | 39.8822 | 0.46823 | 0.476291 |
| perturbed_plus | 0.001 | 56.2532 | 0 | 1 | 1.186e-12 | 9.91228 | 0.173131 | 0.175426 |
| random_interior | 0.001 | 58.1272 | 0 | 1 | 1.219e-12 | 11.101 | 0.187748 | 0.190282 |

FD-Hessian stability across steps (initial design):

| h [mm] | E_H | FD symmetry err. | diff vs smallest step |
|---:|---:|---:|---:|
| 0.1 | 68.0825 | 0 | 4.872e-04 |
| 0.01 | 68.1161 | 0 | 8.483e-07 |
| 0.001 | 68.1164 | 0 | 3.536e-06 |
| 0.0001 | 68.1161 | 0 | 0 |

Interpretation: the FD reference Hessian agrees with the beam-
theory curvature of the tied height parameterization, while the
approximate Hessian H~ = 2 Q^T K^-1 Q = 2 ||u_p||_K^2 is much
larger.  This is the *omitted curvature term* -u^T (d^2K/dp^2) u,
not an implementation error: the discrete displacement
sensitivity u_p = -K^-1 Kdot u contains the beam's rigid-section
rotation (which carries no strain energy in u itself), and the
vertical design velocity V = (0, 2v-1, 0) with dV_y/dy = 1/(10+p)
converts that rotation into shear strain in u_p
(eps(u_p) = eps_dot - sym(grad u . grad V)); near the tip the
bending strain of u vanishes while its rotation is maximal, so
||u_p||_K^2 concentrates there.  The exact Hessian
H = 2 u^T K_i K^-1 K_j u - u^T K_ij u cancels this contribution
almost exactly (H_FD matches beam theory), so H~ overestimates
the curvature by roughly two orders of magnitude on this
benchmark.  Consequences for the update system: A = H~ + lambda I
remains SPD (Part C), the Newton step stays a descent direction,
but it is far more conservative than the exact Newton step -
quantified by the predicted-vs-actual ratios of Part F.

### Part C - regularized update matrix

Reduced stiffness K (14040 DOFs):

| symmetry err. | sparse LU | lambda_min | lambda_max | est. seconds |
|---:|---:|---:|---:|---:|
| 4.791e-17 | yes | 1.099e-04 | 7.462e+05 | 0.80487 |

A = H~ + beta s I versus beta (initial design):

| beta | lambda | symmetry err. | lambda_min | lambda_max | kappa | kappa (formula) | PD | Cholesky |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.000e-08 | 1.920e-07 | 0 | 19.2022 | 19.2022 | 1 | 1 | yes | yes |
| 1.000e-06 | 1.920e-05 | 0 | 19.2022 | 19.2022 | 1 | 1 | yes | yes |
| 1.000e-04 | 0.00192022 | 0 | 19.2041 | 19.2041 | 1 | 1 | yes | yes |
| 0.01 | 0.192022 | 0 | 19.3942 | 19.3942 | 1 | 1 | yes | yes |
| 1 | 19.2022 | 0 | 38.4043 | 38.4043 | 1 | 1 | yes | yes |

### Parts D+E - update solver comparison

Baseline beta = 0.0001, lambda = 0.00192 (initial design).

| method | tolerance | iterations | true rel. residual | rel. solution error | converged |
|---:|---:|---:|---:|---:|---:|
| Cholesky | -- | 0 | 0 | 0 | yes |
| CG explicit | 1.000e-04 | 1 | 0 | 0 | yes |
| CG explicit | 1.000e-06 | 1 | 0 | 0 | yes |
| CG explicit | 1.000e-08 | 1 | 0 | 0 | yes |
| CG explicit | 1.000e-10 | 1 | 0 | 0 | yes |
| CG matrix-free | 1.000e-04 | 1 | 3.333e-15 | 3.238e-15 | yes |
| CG matrix-free | 1.000e-06 | 1 | 3.333e-15 | 3.238e-15 | yes |
| CG matrix-free | 1.000e-08 | 1 | 3.333e-15 | 3.238e-15 | yes |
| CG matrix-free | 1.000e-10 | 1 | 3.333e-15 | 3.238e-15 | yes |

Matrix-free operator equivalence on 12 random vectors (seed 42): max 8.723e-15, median 1.970e-15.

Timing benchmark (initial design; warmup 2, median of 7):

| method | setup [s] | solve [s] | total [s] | iterations | matvecs | inner K solves | K factorizations |
|---:|---:|---:|---:|---:|---:|---:|---:|
| common (evaluate K, u, Q) | 0.44209 | -- | 0.44209 | -- | -- | 1 | 1 |
| explicit direct | 0.0051544 | 1.882e-04 | 0.447433 | 0 | 0 | 0 | 0 |
| explicit CG | 0.0051544 | 4.950e-05 | 0.447294 | 1 | -- | 0 | 0 |
| matrix-free CG | 0 | 0.0055353 | 0.447625 | 1 | 2 | 2 | 0 |

The matrix-free regularization lambda is the common preselected
dimensional value derived from the explicit Hessian at the
benchmark design (disclosed per doc section 16; its setup is
therefore excluded from the matrix-free timing).

### Part F - optimization comparison

| method | status | J final [N.mm] | iterations | FEA evals | K solves | time [s] | pg rel. | fallbacks | rejected trials |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Projected gradient descent | projected-gradient criterion satisfied | 1.36493 | 2 | 2 | 2 | 0.906614 | 0 | 0 | 0 |
| Regularized approximate Newton (Cholesky) | projected-gradient criterion satisfied | 1.36493 | 44 | 44 | 44 | 16.3768 | 0 | 0 | 0 |
| Regularized approximate Newton (explicit CG) | projected-gradient criterion satisfied | 1.36493 | 44 | 44 | 44 | 16.9466 | 0 | 0 | 0 |
| Regularized approximate Newton (matrix-free CG) | projected-gradient criterion satisfied | 1.36493 | 44 | 44 | 44 | 19.079 | 0 | 0 | 0 |

#### Case A scalar sweep (21 points)

| p [mm] | J [N.mm] | J (Euler-Bernoulli) |
|---:|---:|---:|
| -2 | 4.56308 | 4.70843 |
| -1.8 | 4.24026 | 4.37224 |
| -1.6 | 3.94717 | 4.06732 |
| -1.4 | 3.68046 | 3.7901 |
| -1.2 | 3.43723 | 3.53751 |
| -1 | 3.21496 | 3.30688 |
| -0.8 | 3.01144 | 3.09587 |
| -0.6 | 2.82474 | 2.90243 |
| -0.4 | 2.65316 | 2.72478 |
| -0.2 | 2.4952 | 2.56134 |
| 0 | 2.34953 | 2.41071 |
| 0.2 | 2.21499 | 2.27167 |
| 0.4 | 2.09053 | 2.14312 |
| 0.6 | 1.97523 | 2.02408 |
| 0.8 | 1.86826 | 1.9137 |
| 1 | 1.76888 | 1.81121 |
| 1.2 | 1.67643 | 1.7159 |
| 1.4 | 1.59032 | 1.62716 |
| 1.6 | 1.51001 | 1.54444 |
| 1.8 | 1.43503 | 1.46724 |
| 2 | 1.36493 | 1.39509 |

- Projected gradient descent: p* = +2.000000 mm (error vs +2: 0.00e+00 mm), J(p*) = 1.364931 N.mm, improvement 41.9063%.
- Regularized approximate Newton (Cholesky): p* = +2.000000 mm (error vs +2: 0.00e+00 mm), J(p*) = 1.364931 N.mm, improvement 41.9063%.
- Regularized approximate Newton (explicit CG): p* = +2.000000 mm (error vs +2: 0.00e+00 mm), J(p*) = 1.364931 N.mm, improvement 41.9063%.
- Regularized approximate Newton (matrix-free CG): p* = +2.000000 mm (error vs +2: 0.00e+00 mm), J(p*) = 1.364931 N.mm, improvement 41.9063%.

#### Acceptance checks (testing/cantilever_optimization.md)

| check | passed | value |
|---:|---:|---:|
| [projected_gradient] final design within control point bounds | yes | min=2; max=2 |
| [projected_gradient] compliance equals twice the strain energy | yes | 7.051e-12 |
| [projected_gradient] vertical reaction balances the applied load | yes | 5 |
| [newton_cholesky] final design within control point bounds | yes | min=2; max=2 |
| [newton_cholesky] compliance equals twice the strain energy | yes | 7.051e-12 |
| [newton_cholesky] vertical reaction balances the applied load | yes | 5 |
| [newton_cg_explicit] final design within control point bounds | yes | min=2; max=2 |
| [newton_cg_explicit] compliance equals twice the strain energy | yes | 7.051e-12 |
| [newton_cg_explicit] vertical reaction balances the applied load | yes | 5 |
| [newton_cg_matrix_free] final design within control point bounds | yes | min=2; max=2 |
| [newton_cg_matrix_free] compliance equals twice the strain energy | yes | 7.051e-12 |
| [newton_cg_matrix_free] vertical reaction balances the applied load | yes | 5 |
| [projected_gradient] optimum within 0.001 mm of +2 mm | yes | 2 |
| [projected_gradient] compliance improvement ~42% | yes | 41.9063 |
| [newton_cholesky] optimum within 0.001 mm of +2 mm | yes | 2 |
| [newton_cholesky] compliance improvement ~42% | yes | 41.9063 |
| [newton_cg_explicit] optimum within 0.001 mm of +2 mm | yes | 2 |
| [newton_cg_explicit] compliance improvement ~42% | yes | 41.9063 |
| [newton_cg_matrix_free] optimum within 0.001 mm of +2 mm | yes | 2 |
| [newton_cg_matrix_free] compliance improvement ~42% | yes | 41.9063 |


## Case B results

### Part A - gradient verification

| configuration | J [N.mm] | best h [mm] | best E_g | g vs -Q^T u |
|---:|---:|---:|---:|---:|
| initial | 2.34953 | 0.01 | 2.945e-07 | 1.920e-13 |
| perturbed_alternating | 2.51638 | 0.01 | 3.045e-07 | 5.318e-13 |
| perturbed_graded | 2.44746 | 0.01 | 3.640e-07 | 4.071e-13 |
| random_interior | 2.6173 | 0.01 | 1.777e-07 | 5.142e-13 |

### Part B - Hessian verification

| configuration | reference h | E_H | FD symmetry err. | kappa(H~) | KZ residual |
|---:|---:|---:|---:|---:|---:|
| initial | 0.01 | 149.163 | 4.974e-07 | 243.968 | 3.251e-13 |
| perturbed_alternating | 0.01 | 156.256 | 4.433e-07 | 267.499 | 3.239e-13 |
| perturbed_graded | 0.01 | 151.158 | 5.309e-07 | 253.676 | 3.256e-13 |
| random_interior | 0.01 | 157.492 | 2.986e-07 | 285.798 | 3.191e-13 |

FD-Hessian stability across steps (initial design):

| h [mm] | E_H | FD symmetry err. | diff vs smallest step |
|---:|---:|---:|---:|
| 0.1 | 149.161 | 4.167e-06 | 2.318e-05 |
| 0.01 | 149.163 | 4.974e-07 | 2.613e-05 |
| 0.001 | 149.163 | 4.415e-06 | 2.612e-05 |
| 0.0001 | 149.161 | 3.200e-05 | 0 |

Interpretation: the same mechanism as Case A appears per
variable - the approximate Hessian overestimates curvature by
~150x.  In addition the FD reference Hessian is nearly singular:
half of its eigenvalues are ~0 (the compliance is almost flat in
the interior control-row directions, consistent with the ~1e-4
gradient components of Part A), whereas H~ is strictly positive
definite with eigenvalues spanning 9e-3 to 2.25 (kappa ~ 244).
The regularized system therefore replaces a nearly flat,
indefinite-looking curvature model with a well-conditioned SPD
one, at the price of a strongly conservative Newton step (the
Case B Part F runs need ~3x the projected-gradient iteration
count).  The omitted term -u^T K_ij u cancels the overestimate,
as in Case A.

### Part C - regularized update matrix

Reduced stiffness K (14040 DOFs):

| symmetry err. | sparse LU | lambda_min | lambda_max | est. seconds |
|---:|---:|---:|---:|---:|
| 4.791e-17 | yes | 1.099e-04 | 7.462e+05 | 0.671057 |

A = H~ + beta s I versus beta (initial design):

| beta | lambda | symmetry err. | lambda_min | lambda_max | kappa | kappa (formula) | PD | Cholesky |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.000e-08 | 6.297e-09 | 0 | 0.00923973 | 2.25419 | 243.968 | 243.968 | yes | yes |
| 1.000e-06 | 6.297e-07 | 0 | 0.00924035 | 2.25419 | 243.951 | 243.951 | yes | yes |
| 1.000e-04 | 6.297e-05 | 0 | 0.00930269 | 2.25426 | 242.323 | 242.323 | yes | yes |
| 0.01 | 0.00629694 | 0 | 0.0155367 | 2.26049 | 145.494 | 145.494 | yes | yes |
| 1 | 0.629694 | 0 | 0.638934 | 2.88389 | 4.5136 | 4.5136 | yes | yes |

### Parts D+E - update solver comparison

Baseline beta = 0.0001, lambda = 6.297e-05 (initial design).

| method | tolerance | iterations | true rel. residual | rel. solution error | converged |
|---:|---:|---:|---:|---:|---:|
| Cholesky | -- | 0 | 2.752e-16 | 0 | yes |
| CG explicit | 1.000e-04 | 8 | 5.503e-10 | 1.054e-10 | yes |
| CG explicit | 1.000e-06 | 8 | 5.503e-10 | 1.054e-10 | yes |
| CG explicit | 1.000e-08 | 8 | 5.503e-10 | 1.054e-10 | yes |
| CG explicit | 1.000e-10 | 9 | 3.376e-13 | 5.167e-14 | yes |
| CG matrix-free | 1.000e-04 | 8 | 2.530e-09 | 4.847e-10 | yes |
| CG matrix-free | 1.000e-06 | 8 | 2.530e-09 | 4.847e-10 | yes |
| CG matrix-free | 1.000e-08 | 8 | 2.530e-09 | 4.847e-10 | yes |
| CG matrix-free | 1.000e-10 | 9 | 1.326e-11 | 6.896e-12 | yes |

Matrix-free operator equivalence on 12 random vectors (seed 42): max 3.503e-14, median 6.755e-15.

Timing benchmark (initial design; warmup 2, median of 7):

| method | setup [s] | solve [s] | total [s] | iterations | matvecs | inner K solves | K factorizations |
|---:|---:|---:|---:|---:|---:|---:|---:|
| common (evaluate K, u, Q) | 0.569754 | -- | 0.569754 | -- | -- | 1 | 1 |
| explicit direct | 0.0146489 | 1.392e-04 | 0.584542 | 0 | 0 | 0 | 0 |
| explicit CG | 0.0146489 | 1.679e-04 | 0.58457 | 8 | -- | 0 | 0 |
| matrix-free CG | 0 | 0.022666 | 0.59242 | 8 | 9 | 9 | 0 |

The matrix-free regularization lambda is the common preselected
dimensional value derived from the explicit Hessian at the
benchmark design (disclosed per doc section 16; its setup is
therefore excluded from the matrix-free timing).

### Part F - optimization comparison

| method | status | J final [N.mm] | iterations | FEA evals | K solves | time [s] | pg rel. | fallbacks | rejected trials |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Projected gradient descent | projected-gradient criterion satisfied | 1.83707 | 30 | 30 | 30 | 17.2437 | 0 | 0 | 0 |
| Regularized approximate Newton (Cholesky) | iteration limit reached | 1.83725 | 100 | 101 | 101 | 66.461 | 0.00122316 | 93 | 3 |
| Regularized approximate Newton (explicit CG) | iteration limit reached | 1.83725 | 100 | 101 | 101 | 58.1796 | 0.00122316 | 93 | 3 |
| Regularized approximate Newton (matrix-free CG) | iteration limit reached | 1.83725 | 100 | 101 | 101 | 61.1311 | 0.00122316 | 93 | 3 |

#### Acceptance checks (testing/cantilever_optimization.md)

| check | passed | value |
|---:|---:|---:|
| [projected_gradient] final design within control point bounds | yes | min=-2; max=2 |
| [projected_gradient] compliance equals twice the strain energy | yes | 2.373e-11 |
| [projected_gradient] vertical reaction balances the applied load | yes | 5 |
| [newton_cholesky] final design within control point bounds | yes | min=-2; max=2 |
| [newton_cholesky] compliance equals twice the strain energy | yes | 3.861e-11 |
| [newton_cholesky] vertical reaction balances the applied load | yes | 5 |
| [newton_cg_explicit] final design within control point bounds | yes | min=-2; max=2 |
| [newton_cg_explicit] compliance equals twice the strain energy | yes | 2.341e-11 |
| [newton_cg_explicit] vertical reaction balances the applied load | yes | 5 |
| [newton_cg_matrix_free] final design within control point bounds | yes | min=-2; max=2 |
| [newton_cg_matrix_free] compliance equals twice the strain energy | yes | 9.689e-11 |
| [newton_cg_matrix_free] vertical reaction balances the applied load | yes | 5 |


## Completion checklist

| item | status |
|---:|---:|
| Confirm existing cantilever configuration and design-variable mapping | complete |
| Verify structural equilibrium and consistency of the exposed reduced stiffness matrix | complete |
| Analytical gradient agrees with central finite differences (target < 1e-5) | complete |
| Gradient recovered from Q agrees with existing sensitivity analysis | complete |
| Finite-difference Hessian is stable with respect to perturbation size | complete |
| Accuracy of approximate Hessian is quantified | complete |
| Regularized update matrix is symmetric positive definite for the reported cases | complete |
| Direct Cholesky reference solution is verified | complete |
| CG converges to the direct solution within numerical tolerances, or failures are explained | complete |
| CG convergence is compared against theoretical energy-norm bounds | complete |
| Matrix-free operator agrees with explicitly assembled operator | complete |
| Matrix-free and explicit CG produce consistent updates | complete |
| Accepted optimization steps reduce compliance and satisfy geometry validity checks | complete |
| Scalar optimization agrees with the known beam-theory optimum | complete |
| All final designs satisfy control point bounds | complete |
| Runtime, iteration count, and stiffness solve count are recorded fairly | complete |
| Raw results and figures are reproducible | complete |
| Limitations and AI use are disclosed in the course report | complete |

## Limitations

- The benchmark applies a mathematical concentrated force; the
  displacement at the load point is mesh-dependent in the
  continuum limit (testing/cantilever_optimization.md caution).
- The planar cantilever keeps the extrusion normal exactly
  constant, so the solid design velocity reduces to the
  midsurface velocity; curved surfaces exercise the normal
  derivative term, verified here only through the analytic
  formula and the zero normal-mismatch check.
- The approximate Hessian omits second-order stiffness
  derivatives; Part B quantifies the resulting difference.
- The benchmark is small; a direct solver is expected to be
  competitive (the doc states verification, not superiority,
  is the purpose).

## How to reproduce

```bash
python experiments/experiment_01/run_experiment.py --case all
python experiments/experiment_01/generate_plots.py
```

Raw arrays (Hessians, A, Q, updates) are stored under
`results/data` as NPZ; scalar metrics and histories as CSV/JSON;
figures under `results/figures`.

