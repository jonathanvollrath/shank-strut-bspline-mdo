"""Experiment 02 driver: fixed-volume, two-load B-spline cantilever.

Runs the stages of ``docs/experiment_02_fixed_volume_tapered_beam.md``:

- ``setup``: configuration verification against the doc specification,
  control-net / design-map / reference-mesh generation.
- ``verify``: the verification tests of doc section 8 (geometry,
  equilibrium, gradient FD, stiffness-derivative FD, Hessian operators,
  reduced-kernel comparison, directional Hessian, projection and QP vs
  SLSQP) plus independent CalculiX checks at baseline and intermediate
  designs.
- ``reference``: the standalone Euler-Bernoulli reference (doc section
  9 tables and the appendix A script).
- ``production``: the experiment matrix of doc section 10 (n = 12/24/48,
  five methods, baseline + robustness seeds, timing repeats, CalculiX
  check at final designs).
- ``meshconv``: mesh convergence at n = 12 (doc section 5).
- ``robustness``: random and tip-heavy starts (doc section 10).
- ``sweeps``: regularization / CG tolerance / preconditioner sweeps.
- ``report``: writes ``results/summary.md``.
- ``plots``: writes the figures of doc section 11.

Usage::

    python experiments/experiment_02/run_experiment.py --stage all
    python experiments/experiment_02/run_experiment.py --stage verify
    python experiments/experiment_02/run_experiment.py --stage production --n 12
    python experiments/experiment_02/run_experiment.py --stage report,plots
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

import common  # noqa: E402
from common import (  # noqa: E402
    DATA_DIR,
    GEN_DIR,
    RUNS_DIR,
    ensure_result_dirs,
    environment_info,
    jsonable,
    load_json,
    save_csv,
    save_json,
    save_json_at,
)

import spec  # noqa: E402
from spec import DOC_LOAD_CASES  # noqa: E402

from model import FixedMeshTaperedBeam  # noqa: E402
from parameterization import (  # noqa: E402
    TaperedBeamParameterization,
    initial_designs,
    make_parameterization,
)
from reference_mesh import build_reference_mesh  # noqa: E402

from beam_reference import (  # noqa: E402
    BeamModel,
    continuous_optimum,
    reference_optimization_counts,
    solve_reference_optimum,
)
from optimization import (  # noqa: E402
    METHODS,
    METHOD_TITLES,
    OptimizationOptions,
    run_optimization,
    write_run_outputs,
)
from verification import (  # noqa: E402
    compare_reduced_kernels,
    random_interior_feasible,
    tangent_directions,
    verify_directional_hessian,
    verify_equilibrium,
    verify_geometry,
    verify_gradient_fd,
    verify_hessian_operators,
    verify_qp_against_slsqp,
    verify_run_steps,
    verify_stiffness_derivative_fd,
)
from calculix import (  # noqa: E402
    case_check_rows,
    verify_design_with_calculix,
)

STAGES = (
    "setup", "verify", "reference", "production", "meshconv",
    "robustness", "sweeps", "report", "plots",
)


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def load_case_definitions(exp_config: dict) -> tuple[dict, ...]:
    loads = exp_config.get("loads", {}) or {}
    case2 = loads.get("case2_loads", "[-30 at x=300, +30 at x=270]")
    if isinstance(case2, str):
        case2_loads = ((300.0, -30.0), (270.0, 30.0))
    else:
        case2_loads = tuple(
            (float(pair[0]), float(pair[1])) for pair in case2
        )
    weights = [float(v) for v in loads.get("weights", [0.5, 0.5])]
    return (
        {"name": "case1", "loads": ((300.0, -5.0),), "weight": weights[0]},
        {"name": "case2", "loads": case2_loads, "weight": weights[1]},
    )


def build_parameterization(exp_config: dict, n: int
                           ) -> TaperedBeamParameterization:
    physics = exp_config.get("physics", {}) or {}
    lower, upper = physics.get("coefficient_bounds", [0.4, 1.6])
    return make_parameterization(
        n=n,
        length=float(physics.get("length_mm", 300.0)),
        h0=float(physics.get("initial_depth_mm", 20.0)),
        width=float(physics.get("width_mm", 2.0)),
        lower=float(lower),
        upper=float(upper),
    )


def build_mesh(exp_config: dict, level: str):
    mesh_config = exp_config.get("mesh", {}) or {}
    counts = mesh_config.get(level, spec.mesh_level_counts(level))
    nx, ny, n_z = (int(v) for v in counts)
    physics = exp_config.get("physics", {}) or {}
    return build_reference_mesh(
        level=level, nx=nx, ny=ny, n_z=n_z,
        length=float(physics.get("length_mm", 300.0)),
        width=float(physics.get("width_mm", 2.0)),
    )


def build_model(exp_config: dict, level: str, n: int
                ) -> FixedMeshTaperedBeam:
    physics = exp_config.get("physics", {}) or {}
    parameterization = build_parameterization(exp_config, n)
    mesh = build_mesh(exp_config, level)
    return FixedMeshTaperedBeam(
        parameterization=parameterization,
        mesh=mesh,
        load_cases=load_case_definitions(exp_config),
        youngs_modulus=float(physics.get("youngs_modulus_mpa", 70000.0)),
        poissons_ratio=float(physics.get("poissons_ratio", 0.3)),
    )


def optimization_options(exp_config: dict, n: int | None = None,
                         **overrides) -> OptimizationOptions:
    config = dict(exp_config.get("options", {}) or {})
    # Per-n executed budgets (compute-feasible deviation from the doc's
    # 2000-step default, documented in the report); the doc default
    # applies when no per-n entry exists.
    budgets = (exp_config.get("production", {}) or {}).get("budgets") or {}
    if n is not None and (n in budgets or str(n) in budgets):
        key = n if n in budgets else str(n)
        config["max_accepted_steps"] = int(budgets[key])
    config.update(overrides)
    from qp import QPOptions

    qp = QPOptions(
        cg_rel_tol=float(config.pop("cg_rel_tol", 1e-8)),
        cg_abs_tol=float(config.pop("cg_abs_tol", 1e-12)),
        preconditioner=str(config.pop("preconditioner", "none")),
    )
    return OptimizationOptions(
        beta=float(config.get("beta", 1e-4)),
        lambda_floor=float(config.get("lambda_floor", 1e-12)),
        trace_policy=str(config.get("trace_policy", "probe")),
        probe_count=int(config.get("probe_count", 16)),
        probe_seed=int(config.get("probe_seed", 2026)),
        armijo_c1=float(config.get("armijo_c1", 1e-4)),
        residual_tolerance=float(config.get("residual_tolerance", 1e-7)),
        equality_tolerance=float(config.get("equality_tolerance", 1e-10)),
        max_accepted_steps=int(config.get("max_accepted_steps", 2000)),
        max_objective_evaluations=int(
            config.get("max_objective_evaluations", 10000)
        ),
        qp=qp,
    )


# ---------------------------------------------------------------------------
# Setup stage
# ---------------------------------------------------------------------------

def run_setup(exp_config: dict) -> dict:
    print("\n" + "=" * 70)
    print("SETUP - configuration verification and input generation")
    print("=" * 70)

    started = time.perf_counter()
    checks = spec.verify_configuration(exp_config)
    for check in checks:
        status = "OK " if check["match"] else "DIFF"
        print(f"  [{status}] {check['item']}: doc {check['doc_spec']} / "
              f"repo {check['repo']}")

    production = exp_config.get("production", {}) or {}
    n_values = sorted({
        int(run["n"]) for run in production.get("runs", [])
    } or [12, 24, 48])

    # Control nets, design maps and reference meshes (doc section 11).
    ensure_result_dirs()
    inputs = {"control_points": {}, "design_maps": {}, "reference_meshes": {}}
    for n in n_values:
        parameterization = build_parameterization(exp_config, n)
        csv_path = parameterization.export_control_points_csv(
            GEN_DIR / f"control_points_n{n}.csv", np.ones(n)
        )
        map_path = parameterization.export_design_map_json(
            GEN_DIR / f"design_map_n{n}.json"
        )
        inputs["control_points"][n] = str(csv_path)
        inputs["design_maps"][n] = str(map_path)
        print(f"  n={n}: {csv_path.name}, {map_path.name}")

    mesh_levels = sorted({
        str(run["mesh"]) for run in production.get("runs", [])
    } or ["standard"])
    for level in mesh_levels:
        mesh = build_mesh(exp_config, level)
        path = GEN_DIR / f"reference_mesh_{level}.npz"
        np.savez_compressed(
            path,
            node_ids=mesh.node_ids, node_s=mesh.node_s,
            node_t=mesh.node_t, node_z=mesh.node_z,
            conn_rows=mesh.conn_rows, element_tags=mesh.element_tags,
            fixed_rows=mesh.fixed_rows,
        )
        inputs["reference_meshes"][level] = {
            "path": str(path),
            "nx": mesh.nx, "ny": mesh.ny, "n_z": mesh.n_z,
            "nodes": mesh.n_nodes, "wedges": mesh.n_elements,
            "nominal_wedges": spec.nominal_wedge_count(level),
            "min_orientation": mesh.verify_orientation(),
            "load_lines": {
                line.node_set: {
                    "x": line.x, "rows": line.rows.tolist(),
                    "weights": line.weights.tolist(),
                }
                for line in mesh.load_lines
            },
        }
        print(f"  mesh '{level}': {mesh.n_nodes} nodes, "
              f"{mesh.n_elements} wedges "
              f"(nominal {spec.nominal_wedge_count(level)})")

    data = {
        "environment": environment_info(),
        "configuration_checks": checks,
        "configuration_all_match": all(c["match"] for c in checks),
        "n_values": n_values,
        "mesh_levels": mesh_levels,
        "inputs": inputs,
        "seconds": time.perf_counter() - started,
    }
    save_json("setup_verification.json", jsonable(data))
    print(f"\n  setup completed in {data['seconds']:.1f} s")
    return data


# ---------------------------------------------------------------------------
# Verification stage (doc section 8)
# ---------------------------------------------------------------------------

def run_verify(exp_config: dict, ccx: bool = True) -> dict:
    print("\n" + "=" * 70)
    print("VERIFY - doc section 8 verification tests")
    print("=" * 70)

    started = time.perf_counter()
    verify_config = exp_config.get("verification", {}) or {}
    level = str(verify_config.get("mesh", "standard"))
    n = int(verify_config.get("n", 12))
    seed = int(exp_config.get("experiment", {}).get("seed", 2026))
    rng = np.random.default_rng(seed)

    model = build_model(exp_config, level, n)
    param = model.param
    print(f"  model: mesh '{level}' ({model.mesh.n_elements} wedges), "
          f"n = {n}, J0 = {model.J0:.6f} N.mm")

    # 1. Geometry, mapping, loads.
    geometry = verify_geometry(model, param, rng)
    print(f"  [1] geometry: partition {geometry['partition_of_unity_error']:.2e}, "
          f"surface exactness {geometry['surface_exactness_max_error_mm']:.2e} mm, "
          f"min Jacobian {min(v['min_jacobian'] for v in geometry['per_design'].values()):.3e}"
          f" -> {'PASS' if geometry['passed'] else 'FAIL'}")

    # 2. Equilibrium.
    equilibrium = verify_equilibrium(model, np.ones(n))
    print(f"  [2] equilibrium: symmetry {equilibrium['symmetry_error']:.2e}, "
          f"lambda_min {equilibrium['lambda_min']:.3e}, residuals "
          f"{max(v['residual_relative'] for v in equilibrium['per_case'].values()):.2e}"
          f" -> {'PASS' if equilibrium['passed'] else 'FAIL'}")

    # 3. Gradient FD in tangent directions.
    directions = tangent_directions(
        param, np.random.default_rng(seed),
        count=int(verify_config.get("tangent_directions", 5)),
    )
    designs = {
        "baseline": np.ones(n),
        "random_interior": random_interior_feasible(param, rng),
    }
    eps_values = tuple(
        float(v) for v in verify_config.get(
            "fd_eps", [1e-3, 1e-4, 1e-5, 1e-6, 1e-7])
    )
    gradient = verify_gradient_fd(model, param, designs, directions,
                                  eps_values)
    for label, config in gradient["configs"].items():
        print(f"  [3] gradient FD ({label}): best scaled error "
              f"{config['best_scaled_error']:.3e} at eps="
              f"{config['best_eps']:g}; kernel vs production "
              f"{config['kernel_vs_production_relative']:.3e}")

    # 3b. Stiffness derivative FD.
    k_check_variables = sorted({
        0, n // 3, 2 * n // 3, n - 1, int(rng.integers(1, n - 1)),
    })
    stiffness_fd = verify_stiffness_derivative_fd(
        model, np.ones(n), k_check_variables,
        eps=float(verify_config.get("stiffness_fd_eps", 1e-5)),
    )
    worst_k = max(v["relative_error"] for v in stiffness_fd.values())
    print(f"  [3b] K_i vs FD: worst relative error {worst_k:.3e}")

    # 4. Hessian operators and reduced kernels.
    hessian = verify_hessian_operators(
        model, param, np.ones(n), seed=seed,
        n_vectors=int(verify_config.get("hessian_check_vectors", 10)),
    )
    print(f"  [4] Hessian: explicit vs matrix-free "
          f"{hessian['max_matvec_relative_error']:.3e}, symmetry "
          f"{hessian['hessian_symmetry_error']:.2e}, lambda_min "
          f"{hessian['lambda_min_unregularized']:.3e}, kappa_reduced "
          f"{hessian['reduced_condition_number']:.1f}"
          f" -> {'PASS' if hessian['passed'] else 'FAIL'}")

    kernels_free = compare_reduced_kernels(model, param, np.ones(n))
    active_pair = (n - 1, n // 2) if n >= 8 else (n - 1,)
    kernels_active = compare_reduced_kernels(
        model, param, np.ones(n), active_indices=active_pair
    )
    print(f"  [4b] kernels (free set {kernels_free['n_free']}): "
          f"cholesky {kernels_free['cholesky_residual']:.2e}, CG explicit "
          f"{kernels_free['cg_explicit_residual']:.2e} "
          f"({kernels_free['cg_explicit_iterations']} it), CG matrix-free "
          f"{kernels_free['cg_matrix_free_residual']:.2e} "
          f"({kernels_free['cg_matrix_free_iterations']} it)")
    print(f"      kernels (active pair {active_pair}): "
          f"cholesky {kernels_active['cholesky_residual']:.2e}, CG explicit "
          f"{kernels_active['cg_explicit_residual']:.2e}, CG matrix-free "
          f"{kernels_active['cg_matrix_free_residual']:.2e}"
          f" -> {'PASS' if kernels_free['passed'] and kernels_active['passed'] else 'FAIL'}")

    # 5. Directional Hessian.
    best_eps = min(
        eps_values,
        key=lambda e: gradient["configs"]["baseline"]["per_eps"][
            f"{e:g}"
        ]["max_scaled_error"],
    )
    directional = verify_directional_hessian(
        model, param, np.ones(n), directions, eps=best_eps
    )
    ratios = [
        entry["ratio"] for entry in directional["directions"]
        if entry["ratio"] is not None
    ]
    print(f"  [5] directional Hessian (eps={best_eps:g}): mean "
          f"v.H.v / v.H_exact.v = "
          f"{np.mean(ratios) if ratios else float('nan'):.3f}")

    # 6. Projection and QP vs SLSQP.
    projection = __import__("verification").projection_verification(param)
    qp_slsqp = verify_qp_against_slsqp(
        param, np.random.default_rng(seed),
        n_problems=int(verify_config.get("qp_problems", 25)),
    )
    print(f"  [6] projection: equality "
          f"{projection['max_equality_error']:.2e}, idempotence "
          f"{projection['max_idempotence_error']:.2e}; QP vs SLSQP: "
          f"distance {qp_slsqp['max_solution_distance']:.2e}, "
          f"KKT {qp_slsqp['max_kkt_violation']:.2e}"
          f" -> {'PASS' if projection['passed'] and qp_slsqp['passed'] else 'FAIL'}")

    results = {
        "mesh_level": level,
        "n": n,
        "seed": seed,
        "J0": model.J0,
        "J0_cases": model.J0_cases.tolist(),
        "geometry": geometry,
        "equilibrium": equilibrium,
        "gradient": {
            label: {
                "best_eps": config["best_eps"],
                "best_scaled_error": config["best_scaled_error"],
                "kernel_vs_production_relative": (
                    config["kernel_vs_production_relative"]
                ),
                "per_eps": {
                    key: {
                        "max_absolute_error": entry["max_absolute_error"],
                        "max_scaled_error": entry["max_scaled_error"],
                    }
                    for key, entry in config["per_eps"].items()
                },
            }
            for label, config in gradient["configs"].items()
        },
        "stiffness_derivative_fd": stiffness_fd,
        "hessian": hessian,
        "kernels_free": kernels_free,
        "kernels_active": kernels_active,
        "directional_hessian": directional,
        "projection": projection,
        "qp_vs_slsqp": qp_slsqp,
    }

    # Independent CalculiX check at the baseline and an intermediate
    # design (doc section 5).
    ccx_rows = []
    if ccx:
        ccx_executable = spec.resolve_ccx_executable(exp_config)
        scenario = spec.scenario_config(exp_config, ccx_executable)
        ccx_dir = DATA_DIR / "ccx"
        intermediate = random_interior_feasible(param, rng, amplitude=0.3)

        for label, design in (
            ("baseline", np.ones(n)),
            ("intermediate", intermediate),
        ):
            checks = verify_design_with_calculix(
                model, design, label, ccx_dir / label, scenario
            )
            ccx_rows.extend(case_check_rows(checks, label))
            for check in checks:
                print(f"  [ccx] {label}/{check.case_name}: J model "
                      f"{check.J_model:.6f} vs ccx {check.J_calculix:.6f} "
                      f"(rel {check.J_relative_difference:.2e}), u rms "
                      f"{check.displacement_rms_relative:.2e}, reactions "
                      f"({check.reaction_sum[1]:+.3f} N, "
                      f"{check.reaction_moment_z:+.2f} N.mm; expected "
                      f"{check.expected_reaction_sum_y:+.1f} N, "
                      f"{check.expected_reaction_moment_z:+.1f} N.mm)")

        results["calculix"] = {
            "executable": ccx_executable,
            "rows": ccx_rows,
        }
        save_csv("verification_calculix.csv", ccx_rows)

    results["seconds"] = time.perf_counter() - started
    save_json("verification.json", jsonable(results))
    print(f"\n  verification completed in {results['seconds']:.1f} s")
    return results


# ---------------------------------------------------------------------------
# Reference stage (doc section 9)
# ---------------------------------------------------------------------------

def run_reference(exp_config: dict) -> dict:
    print("\n" + "=" * 70)
    print("REFERENCE - Euler-Bernoulli reference (doc section 9)")
    print("=" * 70)

    started = time.perf_counter()
    production = exp_config.get("production", {}) or {}
    n_values = sorted({
        int(run["n"]) for run in production.get("runs", [])
    } or [12, 24, 48])

    results = {"n_values": n_values, "optima": {}, "iterations": {},
               "continuous": continuous_optimum_summary()}

    for n in n_values:
        optimum = solve_reference_optimum(n)
        results["optima"][n] = optimum
        counts = reference_optimization_counts(n)
        results["iterations"][n] = counts
        print(f"  n={n}: J0={optimum['J0']:.6f}, J*={optimum['J_star']:.6f} "
              f"(reduction {100 * optimum['reduction']:.2f}%), cond "
              f"{optimum['cond_baseline']:.0f}, min coeff "
              f"{optimum['min_coefficient']:.4f} mm; updates "
              f"PGD {counts['pgd']['updates']}, BB {counts['bb_pgd']['updates']},"
              f" Newton {counts['newton_cholesky']['updates']}")

    # Appendix A standalone script (verbatim doc reference).
    script = EXPERIMENT_DIR / "reference.py"
    if script.exists():
        output_path = DATA_DIR / "reference_script_output.txt"
        try:
            process = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True, text=True, timeout=600,
                cwd=EXPERIMENT_DIR,
            )
            output_path.write_text(
                process.stdout + "\n--- stderr ---\n" + process.stderr,
                encoding="utf-8",
            )
            results["reference_script"] = {
                "path": str(script),
                "output": str(output_path),
                "returncode": process.returncode,
            }
            print(f"  appendix A script: returncode "
                  f"{process.returncode}, output -> {output_path.name}")
        except Exception as error:  # noqa: BLE001
            results["reference_script"] = {"error": repr(error)}

    results["seconds"] = time.perf_counter() - started
    save_json("beam_reference.json", jsonable(results))
    print(f"\n  reference completed in {results['seconds']:.1f} s")
    return results


def continuous_optimum_summary() -> dict:
    continuous = continuous_optimum()
    return {
        "J": continuous["J"],
        "J0_uniform": continuous["J0_uniform"],
        "volume": continuous["volume"],
        "clipped_fraction": continuous["clipped_fraction"],
    }


# ---------------------------------------------------------------------------
# Production stage (doc section 10)
# ---------------------------------------------------------------------------

def production_run_specs(exp_config: dict) -> list[dict]:
    production = exp_config.get("production", {}) or {}
    runs = production.get("runs", [
        {"n": 12, "mesh": "standard"},
        {"n": 24, "mesh": "standard"},
        {"n": 48, "mesh": "fine"},
    ])
    return [
        {"n": int(run["n"]), "mesh": str(run["mesh"])} for run in runs
    ]


def run_production(exp_config: dict, only_n: list[int] | None = None,
                   timing_repeats: int | None = None) -> dict:
    print("\n" + "=" * 70)
    print("PRODUCTION - experiment matrix (doc section 10)")
    print("=" * 70)

    started = time.perf_counter()
    production = exp_config.get("production", {}) or {}
    methods = [
        str(m) for m in production.get("methods", list(METHODS))
    ]
    timing_repeats_configured = int(production.get("timing_repeats", 3))
    if timing_repeats is not None:
        timing_repeats_configured = timing_repeats

    ccx_executable = spec.resolve_ccx_executable(exp_config)
    scenario = spec.scenario_config(exp_config, ccx_executable)

    results = {"runs": [], "records": {}, "timing": {},
               "raw_records": {}}
    run_specs = production_run_specs(exp_config)
    if only_n:
        run_specs = [s for s in run_specs if s["n"] in only_n]
        # Merge records of runs outside this selection from the saved
        # production.json so incremental invocations accumulate.
        previous = _load("production.json") if (
            DATA_DIR / "production.json"
        ).exists() else {}
        for record_key, summary in (previous.get("records") or {}).items():
            level, n_token, seed, method = record_key.split("/")
            if int(n_token.removeprefix("n")) not in only_n:
                summary.setdefault("budget", 2000)
                results["records"][record_key] = summary
                results["runs"].append({
                    "n": int(n_token.removeprefix("n")),
                    "mesh": level,
                    "seed_labels": [seed],
                    "merged": True,
                })
        if previous.get("timing_summary"):
            results["timing_summary"] = previous["timing_summary"]
        if previous.get("step_checks"):
            results["step_checks"] = previous["step_checks"]
        if previous.get("calculix_rows"):
            results["calculix_rows"] = previous["calculix_rows"]

    for spec_index, run_spec in enumerate(run_specs):
        n, level = run_spec["n"], run_spec["mesh"]
        param = build_parameterization(exp_config, n)
        designs = initial_designs(
            param, robustness_seeds=tuple(
                int(s) for s in
                (exp_config.get("robustness", {}) or {}).get(
                    "seeds", [2026, 2027, 2028])
            ),
        )

        for seed_label in ("ones",):
            r0 = designs[seed_label]
            for method in methods:
                path = common.run_dir(level, n, seed_label, method)
                marker = path / "summary.json"
                record_key = f"{level}/n{n}/{seed_label}/{method}"
                if marker.exists():
                    summary = load_json(marker)
                    summary["iterations"] = _load_iteration_rows(
                        path / "iterations.csv"
                    )
                    if summary.get("cg_iterations_total") is None:
                        summary["cg_iterations_total"] = sum(
                            int(float(row.get("cg_iterations") or 0))
                            for row in _load_iteration_rows(
                                path / "linear_solves.csv"
                            )
                        )
                    budgets_map = (
                        exp_config.get("production", {}) or {}
                    ).get("budgets") or {}
                    budget = budgets_map.get(n, budgets_map.get(str(n)))
                    summary["budget"] = int(budget) if budget else 2000
                    results["records"][record_key] = summary
                    print(f"  [cached] n={n} {method} ({seed_label})")
                    continue
                model = build_model(exp_config, level, n)
                options = optimization_options(exp_config, n=n)
                record = run_optimization(
                    model, param, method, options, r0=r0,
                    seed_label=seed_label,
                )
                write_run_outputs(
                    record, model, param, options, path, exp_config
                )
                summary = record.summary()
                summary["iterations"] = record.iterations
                summary["budget"] = options.max_accepted_steps
                results["records"][record_key] = summary
                results["raw_records"][record_key] = record
                print(f"  n={n} mesh={level} {METHOD_TITLES[method]}"
                      f" ({seed_label}, budget "
                      f"{options.max_accepted_steps}): "
                      f"{record.status}; J {record.initial_J:.4f} -> "
                      f"{record.final_J:.4f} N.mm "
                      f"({100 * (1 - record.final_J / record.initial_J):.2f}%),"
                      f" {record.accepted_steps} steps, "
                      f"{record.total_seconds:.1f} s, residual "
                      f"{record.final_residual:.2e}")

        results["runs"].append({"n": n, "mesh": level,
                                "seed_labels": ["ones"]})

    # Timing repeats (doc section 10): repeated short runs of every
    # method at the first run spec, median and range.
    timing_summary = _timing_benchmark(
        exp_config, timing_repeats_configured
    )
    results["timing_summary"] = timing_summary
    if timing_summary.get("entries"):
        print("  timing repeats (short-run wall time per method):")
        for key, entry in timing_summary["entries"].items():
            print(f"    {key}: median {entry['median_seconds']:.2f} s "
                  f"(range {entry['min_seconds']:.2f}-"
                  f"{entry['max_seconds']:.2f} s, {entry['repeats']} "
                  f"repeats of {entry['iterations']} iterations)")

    # Best feasible reference per (mesh, n, seed) and objective gaps.
    groups: dict[tuple, list] = {}
    for record_key, summary in results["records"].items():
        level, n_token, seed_label, method = record_key.split("/")
        groups.setdefault((level, n_token, seed_label), []).append(
            (record_key, summary)
        )
    for key, entries in groups.items():
        best = min(summary["F_final"] for _, summary in entries)
        for record_key, summary in entries:
            summary["best_reference_F"] = best
            summary["objective_gap"] = summary["F_final"] - best
            if summary.get("run_dir"):
                save_json_at(
                    Path(summary["run_dir"]) / "summary.json", summary
                )
    results.pop("timing", None)

    # Accepted-step checks (doc section 8.6), on this session's raw
    # records plus the saved iterations of cached runs.
    step_views = {}
    for record_key, summary in results["records"].items():
        raw = results["raw_records"].get(record_key)
        if raw is not None:
            step_views[record_key] = raw
        elif summary.get("iterations"):
            step_views[record_key] = _RecordView(summary["iterations"])
    results["step_checks"] = verify_run_steps(step_views)
    print(f"  accepted-step checks: max F increase "
          f"{results['step_checks']['max_F_increase']:.2e}, max equality "
          f"error {results['step_checks']['max_equality_error']:.2e}"
          f" -> {'PASS' if results['step_checks']['passed'] else 'FAIL'}")

    # Independent CalculiX check at final designs (doc section 5).
    ccx_rows = []
    checks_requested = production.get("ccx_checkpoints", ["final"])
    if "final" in checks_requested and results["records"]:
        model = None
        for record_key, summary in sorted(results["records"].items()):
            level, n_token, seed_label, method = record_key.split("/")
            if method not in ("newton_cholesky", "pgd") \
                    or seed_label != "ones":
                continue
            n = int(n_token.removeprefix("n"))
            if model is None or model.mesh.level != level \
                    or model.n_design != n:
                model = build_model(exp_config, level, n)
            r = np.asarray(summary["final_r"])
            label = f"final_{method}_n{n}"
            checks = verify_design_with_calculix(
                model, r, label, DATA_DIR / "ccx" / label, scenario
            )
            ccx_rows.extend(case_check_rows(checks, label))
            for check in checks:
                print(f"  [ccx] {label}/{check.case_name}: J rel "
                      f"{check.J_relative_difference:.2e}, reactions "
                      f"({check.reaction_sum[1]:+.3f} N, "
                      f"{check.reaction_moment_z:+.2f} N.mm)")
    if ccx_rows:
        save_csv("production_calculix.csv", ccx_rows)
        results["calculix_rows"] = ccx_rows

    for summary in results["records"].values():
        summary.pop("iterations", None)
    results.pop("raw_records", None)
    results["seconds"] = time.perf_counter() - started
    save_json("production.json", jsonable(results))
    print(f"\n  production completed in {results['seconds']:.1f} s")
    return results


class _RecordView:
    """Light adapter for saved iteration rows (verify_run_steps)."""

    def __init__(self, iterations: list[dict]):
        self.iterations = iterations


def _load_iteration_rows(path: Path) -> list[dict]:
    import csv

    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _load(name):
    return load_json(name) if (DATA_DIR / name).exists() else None


def _timing_benchmark(exp_config: dict, repeats: int) -> dict:
    """Repeated short runs of every method (doc section 10: "repeat
    timing at least three times; record median and range").

    Each repeat runs every method for a fixed small number of outer
    iterations from the baseline design on a fresh model (empty
    cache), so per-iteration wall time is measured without the full
    run cost.  The full-run wall times are reported alongside.
    """

    if repeats <= 0:
        return {"repeats": 0, "entries": {}}

    run_spec = production_run_specs(exp_config)[0]
    n, level = run_spec["n"], run_spec["mesh"]
    param = build_parameterization(exp_config, n)
    methods = [
        str(m) for m in
        exp_config.get("production", {}).get("methods", list(METHODS))
    ]
    iterations = int(
        exp_config.get("production", {}).get("timing_iterations", 10)
    )
    options = optimization_options(
        exp_config, n=n, max_accepted_steps=iterations,
        max_objective_evaluations=20 * iterations,
    )

    entries = {}
    for method in methods:
        seconds = []
        for _ in range(repeats):
            model = build_model(exp_config, level, n)
            record = run_optimization(model, param, method, options)
            seconds.append(record.total_seconds)
        entries[f"{level}/n{n}/{method}"] = {
            "repeats": repeats,
            "iterations": iterations,
            "median_seconds": float(np.median(seconds)),
            "min_seconds": float(np.min(seconds)),
            "max_seconds": float(np.max(seconds)),
            "seconds": seconds,
        }
    return {"repeats": repeats, "iterations": iterations,
            "entries": entries}


# ---------------------------------------------------------------------------
# Mesh convergence stage (doc section 5)
# ---------------------------------------------------------------------------

def run_meshconv(exp_config: dict) -> dict:
    print("\n" + "=" * 70)
    print("MESHCONV - mesh convergence at n = 12 (doc section 5)")
    print("=" * 70)

    started = time.perf_counter()
    n = 12
    levels = ["standard", "fine"]
    models = {}
    for level in levels:
        models[level] = build_model(exp_config, level, n)
        print(f"  {level}: {models[level].mesh.n_elements} wedges, "
              f"J0 = {models[level].J0:.6f} N.mm")

    # Designs: baseline + the final designs of the production runs
    # (any available), plus the beam-reference optimum.
    designs = {"baseline": np.ones(n)}
    if (DATA_DIR / "production.json").exists():
        records = load_json("production.json").get("records", {})
        for record_key, summary in sorted(records.items()):
            level, n_token, seed, method = record_key.split("/")
            if int(n_token.removeprefix("n")) == n and seed == "ones" \
                    and method in ("newton_cholesky", "pgd"):
                designs[f"final_{method}"] = np.asarray(summary["final_r"])
    if (DATA_DIR / "beam_reference.json").exists():
        reference = load_json("beam_reference.json")
        optimum = reference.get("optima", {}).get("12") or \
            reference.get("optima", {}).get(12)
        if optimum:
            designs["beam_optimum"] = np.asarray(optimum["r"])

    rows = []
    directions = tangent_directions(
        models["standard"].param, np.random.default_rng(2026), count=3,
    )
    for label, r in designs.items():
        evaluations = {}
        for level in levels:
            result = models[level].evaluate(r, products=True)
            evaluations[level] = {
                "J": float(result.compliance),
                "J_case1": float(result.compliance_cases[0]),
                "J_case2": float(result.compliance_cases[1]),
                "gradient": np.asarray(result.gradient),
                "mesh_volume": float(result.mesh_volume),
            }
        delta_J = (
            evaluations["fine"]["J"] - evaluations["standard"]["J"]
        ) / evaluations["standard"]["J"]
        dd_errors = [
            abs(
                float(evaluations["fine"]["gradient"] @ v)
                - float(evaluations["standard"]["gradient"] @ v)
            ) / max(
                1e-12, abs(float(evaluations["standard"]["gradient"] @ v))
            )
            for v in directions
        ]
        gv_scale = max(
            abs(float(evaluations["standard"]["gradient"] @ v))
            for v in directions
        )
        rows.append({
            "design": label,
            "J_standard": evaluations["standard"]["J"],
            "J_fine": evaluations["fine"]["J"],
            "J_relative_change": delta_J,
            "J_case1_standard": evaluations["standard"]["J_case1"],
            "J_case1_fine": evaluations["fine"]["J_case1"],
            "J_case2_standard": evaluations["standard"]["J_case2"],
            "J_case2_fine": evaluations["fine"]["J_case2"],
            "max_directional_derivative_relative_change": float(
                max(dd_errors)
            ),
            "max_directional_derivative_absolute_change": float(
                max(
                    abs(
                        float(evaluations["fine"]["gradient"] @ v)
                        - float(
                            evaluations["standard"]["gradient"] @ v
                        )
                    )
                    for v in directions
                )
            ),
            "max_abs_gv_standard": float(gv_scale),
            "mesh_volume_standard": evaluations["standard"][
                "mesh_volume"
            ],
            "mesh_volume_fine": evaluations["fine"]["mesh_volume"],
        })
        print(f"  {label}: J standard {evaluations['standard']['J']:.6f} "
              f"vs fine {evaluations['fine']['J']:.6f} "
              f"({100 * delta_J:+.3f}%), max dd change "
              f"{100 * max(dd_errors):+.3f}%")

    passed = all(
        abs(row["J_relative_change"]) < 0.02
        and row["max_directional_derivative_relative_change"] < 0.05
        for row in rows
    )
    results = {
        "n": n,
        "levels": levels,
        "rows": rows,
        "target": "J change < 2%, directional derivative < 5%",
        "passed": passed,
        "seconds": time.perf_counter() - started,
    }
    save_csv("mesh_convergence.csv", rows)
    save_json("mesh_convergence.json", jsonable(results))
    print(f"  target <2% J / <5% dd -> {'PASS' if passed else 'REVIEW'}")
    print(f"\n  meshconv completed in {results['seconds']:.1f} s")
    return results


# ---------------------------------------------------------------------------
# Robustness stage (doc section 10)
# ---------------------------------------------------------------------------

def run_robustness(exp_config: dict, only_n: list[int] | None = None
                   ) -> dict:
    print("\n" + "=" * 70)
    print("ROBUSTNESS - perturbed starts (doc section 10)")
    print("=" * 70)

    started = time.perf_counter()
    robustness = exp_config.get("robustness", {}) or {}
    n = int(robustness.get("n", 12))
    if only_n and n not in only_n:
        n = only_n[0]
    level = str(robustness.get("mesh", "standard"))
    methods = [
        str(m) for m in
        exp_config.get("production", {}).get("methods", list(METHODS))
    ]

    param = build_parameterization(exp_config, n)
    designs = initial_designs(param)
    start_labels = [label for label in designs if label != "ones"]

    results = {"n": n, "mesh": level, "starts": {}, "records": {}}
    for seed_label in start_labels:
        r0 = designs[seed_label]
        results["starts"][seed_label] = r0.tolist()
        for method in methods:
            path = common.run_dir(level, n, seed_label, method)
            marker = path / "summary.json"
            record_key = f"{level}/n{n}/{seed_label}/{method}"
            if marker.exists():
                results["records"][record_key] = load_json(marker)
                print(f"  [cached] {seed_label}/{method}")
                continue
            model = build_model(exp_config, level, n)
            options = optimization_options(
                exp_config, n=n,
                max_accepted_steps=int(robustness.get("budget", 150)),
                max_objective_evaluations=20 * int(
                    robustness.get("budget", 150)
                ),
            )
            record = run_optimization(
                model, param, method, options, r0=r0,
                seed_label=seed_label,
            )
            write_run_outputs(
                record, model, param, options, path, exp_config
            )
            results["records"][record_key] = record.summary()
            print(f"  {seed_label} {METHOD_TITLES[method]}: "
                  f"{record.status}; J {record.initial_J:.4f} -> "
                  f"{record.final_J:.4f} N.mm, "
                  f"{record.accepted_steps} steps, "
                  f"{record.total_seconds:.1f} s")

    # Agreement of methods started identically (doc section 10).
    agreement = {}
    by_start: dict[str, list] = {}
    for record_key, summary in results["records"].items():
        level_token, n_token, seed_label, method = record_key.split("/")
        by_start.setdefault(seed_label, []).append(summary)
    for seed_label, summaries in by_start.items():
        finals = [s["F_final"] for s in summaries]
        spread = max(finals) - min(finals)
        agreement[seed_label] = {
            "max_relative_compliance_difference": (
                spread / min(finals) if min(finals) > 0 else spread
            ),
            "F_finals": finals,
            "target_met": (spread / min(finals)) <= 1e-4
            if min(finals) > 0 else False,
        }
    results["agreement"] = agreement
    results["seconds"] = time.perf_counter() - started
    save_json("robustness.json", jsonable(results))
    print(f"\n  robustness completed in {results['seconds']:.1f} s")
    return results


# ---------------------------------------------------------------------------
# Sweeps stage (doc section 10)
# ---------------------------------------------------------------------------

def run_sweeps(exp_config: dict) -> dict:
    print("\n" + "=" * 70)
    print("SWEEPS - regularization / CG tolerance / preconditioner")
    print("=" * 70)

    started = time.perf_counter()
    sweeps = exp_config.get("sweeps", {}) or {}
    n = int(sweeps.get("n", 12))
    level = str(sweeps.get("mesh", "standard"))
    beta_values = [float(v) for v in sweeps.get(
        "beta_values", [1e-6, 1e-4, 1e-2])]
    cg_tolerances = [float(v) for v in sweeps.get(
        "cg_tolerances", [1e-3, 1e-5, 1e-8])]

    param = build_parameterization(exp_config, n)
    base_options = optimization_options(exp_config, n=n)
    sweep_budget = int(sweeps.get("budget", 150))
    base_options.max_accepted_steps = sweep_budget
    base_options.max_objective_evaluations = 20 * sweep_budget

    # (a) Matched-exact-lambda diagnostic (doc section 6).
    print("  (a) matched-exact-lambda diagnostic at the initial design")
    model = build_model(exp_config, level, n)
    diagnostic = _exact_lambda_diagnostic(model, param, base_options)

    # (b) beta sweep with Newton-Cholesky (one change at a time).
    beta_rows = []
    for beta in beta_values:
        model = build_model(exp_config, level, n)
        options = optimization_options(
            exp_config, n=n, beta=beta,
            max_accepted_steps=sweep_budget,
            max_objective_evaluations=20 * sweep_budget,
        )
        record = run_optimization(model, param, "newton_cholesky", options)
        beta_rows.append({
            "beta": beta,
            "status": record.status,
            "J_final": record.final_J,
            "F_final": record.final_F,
            "accepted_steps": record.accepted_steps,
            "residual": record.final_residual,
            "seconds": record.total_seconds,
        })
        print(f"  beta={beta:g}: {record.status}, J "
              f"{record.final_J:.6f}, {record.accepted_steps} steps, "
              f"{record.total_seconds:.1f} s")

    # CG tolerance sweep with both CG kernels.
    cg_rows = []
    for tolerance in cg_tolerances:
        for method in ("newton_cg_explicit", "newton_cg_matrix_free"):
            model = build_model(exp_config, level, n)
            options = optimization_options(
                exp_config, n=n, cg_rel_tol=tolerance,
                max_accepted_steps=sweep_budget,
                max_objective_evaluations=20 * sweep_budget,
            )
            record = run_optimization(model, param, method, options)
            cg_rows.append({
                "tolerance": tolerance,
                "method": method,
                "status": record.status,
                "J_final": record.final_J,
                "accepted_steps": record.accepted_steps,
                "residual": record.final_residual,
                "cg_total_iterations": sum(
                    row.get("cg_iterations") or 0
                    for row in record.linear_rows
                ),
                "seconds": record.total_seconds,
            })
            print(f"  cg tol={tolerance:g} {method}: "
                  f"{record.status}, J {record.final_J:.6f}, "
                  f"{record.accepted_steps} steps, "
                  f"{record.total_seconds:.1f} s")

    # Jacobi preconditioner comparison.
    precond_rows = []
    for precond in ("none", "jacobi"):
        for method in ("newton_cg_explicit", "newton_cg_matrix_free"):
            model = build_model(exp_config, level, n)
            options = optimization_options(
                exp_config, n=n, preconditioner=precond,
                max_accepted_steps=sweep_budget,
                max_objective_evaluations=20 * sweep_budget,
            )
            record = run_optimization(model, param, method, options)
            cg_iterations = sum(
                row.get("cg_iterations") or 0
                for row in record.linear_rows
            )
            precond_rows.append({
                "preconditioner": precond,
                "method": method,
                "status": record.status,
                "J_final": record.final_J,
                "accepted_steps": record.accepted_steps,
                "residual": record.final_residual,
                "cg_total_iterations": cg_iterations,
                "seconds": record.total_seconds,
            })
            print(f"  precond={precond} {method}: J "
                  f"{record.final_J:.6f}, {record.accepted_steps} steps, "
                  f"{cg_iterations} CG iters, {record.total_seconds:.1f} s")

    results = {
        "n": n,
        "mesh": level,
        "exact_lambda_diagnostic": diagnostic,
        "beta_sweep": beta_rows,
        "cg_tolerance_sweep": cg_rows,
        "preconditioner_sweep": precond_rows,
        "seconds": time.perf_counter() - started,
    }
    save_csv("sweep_beta.csv", beta_rows)
    save_csv("sweep_cg_tolerance.csv", cg_rows)
    save_csv("sweep_preconditioner.csv", precond_rows)
    save_json("sweeps.json", jsonable(results))
    print(f"\n  sweeps completed in {results['seconds']:.1f} s")
    return results


def _exact_lambda_diagnostic(model, param, options) -> dict:
    """Doc section 6 policy (a): exact-trace lambda, matrix-free trace
    cost timed and labelled, compared with the probe policy (b)."""

    from optimization import (
        probe_vectors,
        regularization_from_trace,
        trace_exact,
        trace_probe_estimate,
    )

    r = np.ones(param.n)
    hessian = model.explicit_hessian(r)
    H = hessian["H"]
    operator, _, _ = model.matrix_free_operator(r, 0.0)

    exact_explicit = trace_exact(H=H)
    exact_free = trace_exact(H_matvec=operator.matvec, n=param.n)
    probes = probe_vectors(
        param.n, options.probe_count, options.probe_seed
    )
    probe_explicit = trace_probe_estimate(H=H, probes=probes)
    probe_free = trace_probe_estimate(
        H_matvec=operator.matvec, probes=probes
    )

    diagnostic = {
        "trace_exact_value": exact_explicit["value"],
        "trace_exact_matrix_free": {
            "value": exact_free["value"],
            "matvecs": exact_free["matvecs"],
            "seconds": exact_free["seconds"],
            "relative_difference_vs_explicit": abs(
                exact_free["value"] - exact_explicit["value"]
            ) / abs(exact_explicit["value"]),
        },
        "trace_probe_value_explicit": probe_explicit["value"],
        "trace_probe_value_matrix_free": probe_free["value"],
        "trace_probe_relative_difference": abs(
            probe_free["value"] - probe_explicit["value"]
        ) / abs(probe_explicit["value"]),
        "probe_matvecs": probe_free["matvecs"],
        "probe_seconds_matrix_free": probe_free["seconds"],
        "lambda_exact": regularization_from_trace(
            exact_explicit["value"], param.n, options
        ),
        "lambda_probe": regularization_from_trace(
            probe_explicit["value"], param.n, options
        ),
    }
    print(f"    exact trace: {exact_explicit['value']:.6e} (explicit); "
          f"matrix-free {exact_free['value']:.6e} in "
          f"{exact_free['seconds']:.2f} s ({exact_free['matvecs']} "
          f"applications)")
    print(f"    probe estimate (m={options.probe_count}): explicit "
          f"{probe_explicit['value']:.6e}, matrix-free "
          f"{probe_free['value']:.6e} in {probe_free['seconds']:.2f} s; "
          f"lambda exact {diagnostic['lambda_exact']:.3e} vs probe "
          f"{diagnostic['lambda_probe']:.3e}")
    return diagnostic


# ---------------------------------------------------------------------------
# Report / plots
# ---------------------------------------------------------------------------

def run_report(exp_config: dict) -> None:
    from report import write_summary

    write_summary(exp_config)


def run_plots(exp_config: dict) -> None:
    from generate_plots import generate_all

    generate_all(exp_config)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", default="all",
        help=f"comma-separated stages from {','.join(STAGES)}",
    )
    parser.add_argument(
        "--n", default=None,
        help="restrict production/robustness to this n (comma separated)",
    )
    parser.add_argument(
        "--timing-repeats", default=None, type=int,
        help="override the production timing repeat count",
    )
    parser.add_argument(
        "--mesh-override", default=None,
        help="override the mesh level of all production runs",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="smoke test: debug mesh, reduced budgets",
    )
    args = parser.parse_args()

    exp_config = common.load_experiment_config()
    if args.quick:
        exp_config = _quick_config(exp_config)
    if args.mesh_override:
        for run in exp_config["production"]["runs"]:
            run["mesh"] = args.mesh_override

    stages = list(STAGES) if args.stage == "all" else [
        stage.strip() for stage in args.stage.split(",")
    ]
    invalid = [stage for stage in stages if stage not in STAGES]
    if invalid:
        raise SystemExit(f"Unknown stages: {invalid}")

    only_n = None
    if args.n:
        only_n = [int(v) for v in args.n.split(",")]

    common.ensure_result_dirs()
    started_all = time.perf_counter()

    if "setup" in stages:
        run_setup(exp_config)
    if "verify" in stages:
        run_verify(exp_config)
    if "reference" in stages:
        run_reference(exp_config)
    if "production" in stages:
        run_production(exp_config, only_n=only_n,
                       timing_repeats=args.timing_repeats)
    if "meshconv" in stages:
        run_meshconv(exp_config)
    if "robustness" in stages:
        run_robustness(exp_config, only_n=only_n)
    if "sweeps" in stages:
        run_sweeps(exp_config)
    if "plots" in stages:
        run_plots(exp_config)
    if "report" in stages:
        run_report(exp_config)

    print(f"\nTotal experiment time: "
          f"{time.perf_counter() - started_all:.1f} s")


def _quick_config(exp_config: dict) -> dict:
    """Debug-mesh smoke configuration."""

    import copy

    config = copy.deepcopy(exp_config)
    config["production"]["runs"] = [{"n": 12, "mesh": "debug"}]
    config["production"]["timing_repeats"] = 1
    config["verification"]["mesh"] = "debug"
    config["robustness"]["mesh"] = "debug"
    config["robustness"]["seeds"] = [2026]
    config["sweeps"]["mesh"] = "debug"
    config["sweeps"]["beta_values"] = [1e-4]
    config["sweeps"]["cg_tolerances"] = [1e-8]
    config["options"]["max_accepted_steps"] = 60
    config["options"]["max_objective_evaluations"] = 400
    return config


if __name__ == "__main__":
    main()
