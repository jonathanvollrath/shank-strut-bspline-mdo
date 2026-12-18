# shank-strut-bspline-mdo

Parametric shape optimization of a shank strut using B-spline control-point
design variables, a Gmsh/CalculiX analysis pipeline and analytical compliance
sensitivities.

## Repository layout

| path | content |
|---|---|
| `src/` | production pipeline: B-spline geometry, Gmsh meshing, C3D6 extrusion, CalculiX deck/solver, analytical stiffness sensitivities |
| `config/` | scenario configurations (`config.yaml` = shank strut, `cantilever.yaml` = cantilever verification benchmark) |
| `data/user/` | control-point and hole CSV inputs |
| `docs/` | design documents, sensitivity implementation guide, experiment plans |
| `testing/` | cantilever verification driver (`run_cantilever.py`) and its report (`cantilever_optimization.md`) |
| `verification/` | kernel-level unit checks (C3D6 stiffness, design velocity) |
| `experiments/experiment_01/` | **Experiment 01**: cantilever verification of the regularized approximate Newton update system `(2 Q^T K^{-1} Q + lambda I) dp = -g`, comparing direct, CG and matrix-free update solvers and four bounded optimization methods. See `experiments/experiment_01/README.md` and `experiments/experiment_01/results/summary.md`. |
| `experiments/experiment_02/` | **Experiment 02**: fixed-volume, two-load B-spline tapered beam (n = 12/24/48 linked depth coefficients, exact CAD volume equality, five optimization methods with a feasible active-set QP and three reduced kernels), reusing the production C3D6 kernel, deck writers and CalculiX solver. See `experiments/experiment_02/README.md` and `experiments/experiment_02/results/summary.md`. |
| `experiments/experiment_03/` | **Experiment 03**: multi-load fixed-volume B-spline plate (m×m linked 2D thickness coefficients under three patch loads, exact CAD volume equality), reusing experiment 02's projection/feasible QP/line search and the production C3D6 kernel, with a linear-solve-only kernel replay across n = 36–256. See `experiments/experiment_03/README.md` and `experiments/experiment_03/results/summary.md`. |

## Quick start

```bash
# single cantilever design evaluation with acceptance report
python testing/run_cantilever.py --p 0

# analytical sensitivity validation (gradient vs FD of ccx runs)
python testing/run_cantilever.py --grad-check

# bounded optimization of the cantilever (L-BFGS-B, exact derivative)
python testing/run_cantilever.py --optimize

# Experiment 01 (all verification parts + optimization comparison, ~15 min)
python experiments/experiment_01/run_experiment.py --case all
python experiments/experiment_01/generate_plots.py

# Experiment 02 (fixed-volume tapered beam; multi-hour, resumable)
python experiments/experiment_02/run_experiment.py --stage all

# Experiment 03 (multi-load plate; multi-hour, resumable; --quick for
# a debug-mesh smoke test)
python experiments/experiment_03/run_experiment.py --stage all
```

See `experiments/experiment_01/results/summary.md`,
`experiments/experiment_02/results/summary.md` and
`experiments/experiment_03/results/summary.md` for the measured
results.
