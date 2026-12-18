# Experiment 03 — Multi-load, fixed-volume B-spline plate

Implementation of `docs/experiment_03_multiload_bspline_plate.md`: a
genuinely coupled two-dimensional thickness design — a cantilevered
plate 300 × 180 mm under three spatially distinct top-surface patch
loads, m × m linked B-spline thickness coefficients (n = m², 36 → 576)
under an exact CAD volume equality, with the midplane, footprint,
clamp and force vectors unchanged.  The experiment determines when the
regularized approximate Newton update — and particularly its
matrix-free CG implementation — becomes advantageous relative to PGD
and dense Newton solvers.

The experiment reuses experiment 02's pipeline directly (doc §12:
"Reuse Experiment 02's tested volume projection, feasible QP,
optimizer and line search"): `projection.py` and the feasible
active-set QP (`qp.py`) are imported from
`experiments/experiment_02/`, the production C3D6 kernel
(`src/sensitivity/c3d6.py`), CalculiX deck writers and solver of
`src/fea` and the `src/mesh` .inp export are reused unchanged.  The
deterministic structured wedge mesh (doc §4, patch-aligned 5/2.5 mm
in-plane spacing, z-layers with ζ ∈ [−0.5, 0.5]) is generated in
Python — the doc's sanctioned alternative — and cross-checked against
CalculiX at baseline, intermediate and final designs.

## Design of the benchmark (doc sections 2-6)

- **Parameterization**: degree-3/3 tensor-product net, open-uniform
  knots, Greville x/y positions; one coefficient `r[i,j] ∈
  [5/12, 2]` (thickness 5-24 mm) per pair of top/bottom control points
  (`P_top.z = +h0 r/2`, `P_bot.z = −h0 r/2`); row-major flattening
  `k = i·m_y + j` everywhere.
- **Constraint**: exact CAD volume `V = L·W·h0·(a·r) = 648,000 mm³`
  with `a[k] = a_x[i]·a_y[j]`; exp02's exact Euclidean projection.
- **Loads**: three patch loads (20 N total each, weights 0.5/0.3/0.2)
  integrated over the top-plane reference triangles (mesh aligned
  with all patch boundaries, so each patch triangle contributes
  `F·A_tri/(3·A_patch)` to its three nodes); one K factorization for
  all three state solves.
- **Objective**: `J = Σ_c w_c f_c^T u_c`, normalized `F = J/J0`.
- **Methods**: PGD, spectral BB-PGD, and the regularized approximate
  Newton subproblem with exp02's feasible active-set QP and three
  reduced kernels (Cholesky / explicit CG / matrix-free CG with the
  implicit Householder null-space); shared Rademacher trace policy
  (m = 16, seed 2026) plus the exact-trace diagnostic; common Armijo
  line search with the doc §6.5 rho diagnostic; 1e-7 residual stop,
  1e-4/1e-5/1e-6 milestones, step/evaluation/wall-time budgets.
- **Local support**: the products `Q_c[:, k] = K_k u_c` are computed
  in variable chunks restricted to the elements in each chunk's
  support (doc §5), verified equivalent to the per-variable reference
  to ~3e-15.

## Layout

```text
experiments/experiment_03/
├── README.md                 this file
├── config.yaml               experiment parameters (budgets, starts, sweeps)
├── run_experiment.py         driver: setup + verify + reference +
│                             production + multistart + meshconv +
│                             replay + sweeps + plots + report
├── spec.py                   doc working specification + config checks
├── parameterization.py       linked tensor-product thickness field
├── reference_mesh.py         deterministic plate wedge mesh + patch loads
├── model.py                  fixed-topology model (3 load cases,
│                             local-support chunked products)
├── optimization.py           5 methods, line search, rho, run outputs
├── verification.py           doc section 7 protocol (tests 1-6)
├── calculix.py               deck writing + ccx cross-checks
├── plate_reference.py        Kirchhoff-Love Ritz reference (doc §9)
├── reference.py              appendix A standalone script (verbatim)
├── replay.py                 doc §8C linear-solve-only kernel replay
├── generate_plots.py         figures (doc section 11)
├── report.py                 results/summary.md writer
├── common.py                 paths, config, IO (imports exp02's
│                             projection/QP via sys.path)
└── results/
    ├── data/                 stage JSON/CSV + ccx check runs
    ├── figures/              figures (PNG)
    ├── runs/<mesh>/m<m>/<seed>/<method>/   per-run outputs
    └── summary.md            measured results report
```

## Running

```bash
# full experiment (multi-hour; budgets per config.yaml; resumable)
python experiments/experiment_03/run_experiment.py --stage all

# selected stages / subsets
python experiments/experiment_03/run_experiment.py --stage setup,verify
python experiments/experiment_03/run_experiment.py --stage production --m 8
python experiments/experiment_03/run_experiment.py --stage replay
python experiments/experiment_03/run_experiment.py --stage report,plots

# debug-mesh smoke test
python experiments/experiment_03/run_experiment.py --quick --stage all
```

Requirements: the repository venv and the CalculiX executable from
`config/cantilever.yaml` for the verification cross-checks.  Each
per-run output directory is skipped when its `summary.json` exists, so
stages resume.

## What is produced (doc sections 7-11)

| stage | content |
|---|---|
| setup | config verification vs doc spec; control nets / design maps / reference meshes with patch-load checks |
| verify | doc §7 protocol: geometry, chunked-products equivalence, state solve (reflection + reactions), gradient FD, K_i FD, Hessian operators, Lanczos spectra, 3-kernel comparison, omitted-term diagnostic, projection/QP vs SLSQP, CalculiX cross-checks |
| reference | doc §9 Ritz plate reference (reproduces the executed numbers exactly) + appendix A script |
| production | 5 methods × m = 6/8 (standard mesh, uniform start), timing repeats, CalculiX at final designs |
| multistart | random + smooth asymmetric starts at m = 8 |
| meshconv | standard / fine / through-thickness refinement |
| replay | §8C linear-solve-only replay of the three kernels at m = 6/8/12/16 (setup vs solve, ≥3 repeats) |
| sweeps | exact-trace diagnostic, β sweep, CG tolerance sweep, trace-probe sweep, single-load control |
| report/plots | results/summary.md + figures |

## Headline outcome (see results/summary.md)

- **BB-PGD reaches the doc's 1e-7 stationarity stop** (2.6e-9 in 17
  updates at m = 6; 4.1e-8 in 95 updates at m = 8) with 58.3%/62.3%
  compliance reduction — matching the Ritz reference's 59.0%/62.9%.
  Plain PGD approaches the same optimum; Newton is ~337× conservative
  (omitted-term diagnostic, doc §7.4) and budget-capped.
- All five methods' final designs pass CalculiX cross-checks to ~1e-8
  with clamp reactions exactly matching the doc §3 table; baseline
  case 1/case 2 compliances agree by reflection to 1e-11.
- The three Newton kernels produce identical trajectories; the
  matrix-free kernel is ~1.75× slower in wall time (each Hessian
  matvec performs 3 structural solves).  The §8C replay (n up to 256)
  shows dense Cholesky setup growing 2 s → 14 s with sub-2 ms solves —
  the doc §8D break-even does not occur at these dimensions.

## Scope notes

- The executed production budgets (200/150 steps at m = 6/8, 3600 s
  wall-time limit, uniform across methods) are compute-feasibility
  deviations from the doc's 2000-step/7200 s defaults, which remain in
  `config.yaml`; the m = 12/16/24 design-dimension scaling is covered
  by the replay study, not full optimizations.
- Experiment code is a pure consumer of `src/*` plus experiment 02's
  `qp.py`/`projection.py`; no production code was changed.
