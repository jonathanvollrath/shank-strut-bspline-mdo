# Experiment 02 — Fixed-volume, two-load B-spline tapered beam

Implementation of `docs/experiment_02_fixed_volume_tapered_beam.md`:
the intermediate benchmark between Experiment 01 (small box-constrained
cantilever) and Experiment 03 (2D thickness field, several load cases).
It determines when regularized Newton updates outperform projected
gradient descent on the existing analytical compliance-sensitivity
pipeline when material must be *redistributed* under an exact CAD
volume equality, two independent load cases and n = 12/24/48 coupled
B-spline depth coefficients.

The experiment reuses the production pipeline of `src/*` (same pattern
as experiment 01): the analytical C3D6 kernel
(`src/sensitivity/c3d6.py` — identical quadrature, constitutive matrix,
B matrix, node order), the CalculiX deck writers
(`src/fea/analysis_setup.py`, `constraints.py`, `nodal_loads.py`) and
solver (`src/fea/solver.py`), and the mesh .inp export
(`src/mesh/solid_mesh.py`).  Per doc section 5, the reference wedge
mesh is generated **deterministically** (structured grid with
checkerboard diagonals, z-extrusion with 1-4 layers — the production
OCC extrusion is single-layer), never remeshed during optimization, and
cross-checked against CalculiX at baseline, intermediate and final
designs.

## Design of the benchmark (doc sections 2-7)

- **Parameterization**: n longitudinal control rows x 4 transverse
  columns, degree 3/3, open-uniform knots with Greville x positions
  (exact `x(s) = L*s`); all four y coordinates of row i linked to one
  coefficient `r_i in [0.4, 1.6]` (depth 8..32 mm); `dP[i,j].y/dr[k] =
  h0*(j/3-0.5)*delta(i,k)`.
- **Constraint**: exact CAD volume `V = b*L*h0*(a.r) = 12000 mm^3`
  with `a_i = (U[i+4]-U[i])/4`; exact Euclidean projection onto
  `{l <= r <= u, a.r = 1}` by theta-bisection; equality error <= 1e-12,
  idempotence tested.
- **Loads**: case 1 (-5 N at x=300), case 2 (-30 N at x=300, +30 N at
  x=270), tributary-weight line distribution across z at y = 0,
  weights 0.5/0.5; one CalculiX deck per case; both states solved with
  one factorization.
- **Objective**: `J = sum_c w_c f_c^T u_c`, normalized `F = J/J0`
  (J0 = FEA compliance at r = ones, fixed per mesh).
- **Methods** (identical feasible start, mesh, gradient, stationarity
  metric, Armijo line search, budget): plain PGD (s = 1), spectral
  BB-PGD, and the feasible active-set QP with three reduced kernels
  (Cholesky / explicit CG / matrix-free CG on the Householder
  null-space of the equality); lambda = max(1e-4 trace/n, 1e-12) with
  the shared Rademacher probe policy (m = 16, seed 2026) and the
  matched-exact-lambda diagnostic.
- **Outputs**: per-run directories with `iterations.csv`,
  `linear_solves.csv`, `final_control_points.csv`, `final_mesh.inp`,
  `final_displacements.csv`, `summary.json`, `config_resolved.yaml`
  (doc section 11 layout, adapted to this repository).

## Layout

```text
experiments/experiment_02/
├── README.md                 this file
├── config.yaml               experiment parameters (budgets, seeds, sweeps)
├── run_experiment.py         driver: setup + verify + reference +
│                             production + meshconv + robustness +
│                             sweeps + plots + report
├── spec.py                   doc working specification + config checks
├── parameterization.py       linked B-spline control net, knots, a_i
├── reference_mesh.py         deterministic structured C3D6 wedge mesh
├── projection.py             exact Euclidean projection P_C + tests
├── model.py                  fixed-topology model (K, u_c, J, g, Q_c, H)
├── qp.py                     feasible active-set QP + null-space kernels
├── optimization.py           PGD / BB-PGD / Newton x3, line search, records
├── verification.py           doc section 8 tests 1-6
├── calculix.py               deck writing + ccx cross-checks
├── beam_reference.py         Euler-Bernoulli reference (doc section 9)
├── reference.py              appendix A standalone script (verbatim)
├── generate_plots.py         figures 1-12 (doc section 11)
├── report.py                 results/summary.md writer
├── common.py                 paths, config, IO helpers
├── gen/                      generated inputs (control nets, design maps,
│                             reference meshes)
└── results/
    ├── data/                 stage JSON/CSV/NPZ + ccx check runs
    ├── figures/              figures 1-12 (PNG)
    ├── runs/<mesh>/<n>/<seed>/<method>/   per-run outputs
    └── summary.md            measured results report
```

## Running

```bash
# full experiment (multi-hour; budgets per config.yaml)
python experiments/experiment_02/run_experiment.py --stage all

# selected stages / subsets
python experiments/experiment_02/run_experiment.py --stage setup,verify
python experiments/experiment_02/run_experiment.py --stage production --n 12
python experiments/experiment_02/run_experiment.py --stage report,plots

# debug-mesh smoke test (minutes)
python experiments/experiment_02/run_experiment.py --quick --stage all
```

Requirements: the repository venv (`numpy`, `scipy`, `pandas`,
`matplotlib`, `gmsh`, `PyYAML`) and the CalculiX executable configured
in `config/cantilever.yaml` (`solver.executable`) for the verification
cross-checks.  Production runs resume: each per-run output directory is
skipped when its `summary.json` exists.

## What is produced (doc sections 8-11)

| stage | content |
|---|---|
| setup | config verification vs doc spec; control nets / design maps / reference meshes |
| verify | doc §8 tests 1-6 (geometry, equilibrium, gradient FD, K_i FD, Hessian operators, 3-kernel comparison, directional curvature, projection/QP vs SLSQP) + CalculiX at baseline/intermediate |
| reference | doc §9 SLSQP optima + method update counts (n = 12/24/48) + appendix A script |
| production | 5 methods x n = 12/24/48 (standard/standard/fine mesh), per-run outputs, timing repeats, CalculiX at final designs |
| meshconv | standard vs fine at n = 12 (J, per-case compliance, directional derivative) |
| robustness | P_C(1 + 0.15 N(0,1)) seeds 2026-2028 + tip-heavy start, all methods |
| sweeps | matched-exact-lambda diagnostic, beta sweep, CG tolerance, Jacobi preconditioner |
| report/plots | results/summary.md + figures 1-12 |

## Headline outcome (see results/summary.md)

The approximate Newton curvature `H = 2 Q^T K^{-1} Q` is ~128x
conservative on the 3D FEA model (measured in doc §8.5), unlike the
1.5x of the statically determinate beam surrogate (§9) — the same
omitted `-u^T K_ij u` mechanism experiment 01 quantified.  Newton
updates therefore converge linearly and do **not** beat spectral
BB-PGD on this pipeline: measured update counts are 33 (BB-PGD) /
112 (PGD) / ~1800 (Newton variants) at n = 12 — the opposite of the
beam reference's 43 / 188 / 14.  All five methods converge to the same
optimum (J 2.0764 N.mm at n = 12, agreement ~1e-8 relative), every
sensitivity is verified against finite differences and CalculiX
(~1e-7), and the beam reference (§9) reproduces the doc's executed
numbers exactly.  The doc's success criteria (verified sensitivities,
method agreement, explained break-even) are met with that negative
Newton result reported rather than tuned away.

## Scope notes

- The executed production budgets are 2000 (the doc default; the
  Newton runs terminate naturally at ~1800 updates, below the budget)
  for n = 12 and reduced 800/150 for n = 24/48, uniform per n across
  methods, as a compute-feasibility deviation documented in the report;
  the Newton linear rate measured at n = 12 extrapolates to the
  budget-exhausted runs.
- All methods terminate near the double-precision noise floor of the
  FEA objective (projected residual ~1e-6) via Armijo line-search
  stalling, or by budget exhaustion; the 1e-5 / 1e-6 milestones are
  reported.
- Experiment code is a pure consumer of `src/*`; no production code
  was changed.
