"""Experiment 03 driver: multi-load, fixed-volume B-spline plate.

Runs the stages of ``docs/experiment_03_multiload_bspline_plate.md``:

- ``setup``: configuration verification against the doc specification,
  control-net / design-map / reference-mesh generation.
- ``verify``: the verification protocol of doc section 7 (geometry,
  state solve, sensitivities, Hessian operators, constraints, QP
  validation) plus CalculiX cross-checks.
- ``reference``: the Kirchhoff-Love Ritz plate reference (doc section 9
  and the appendix A script).
- ``production``: the experiment matrix of doc section 8A (m = 6/8/12/
  16, five methods, uniform start) with per-run outputs, CalculiX
  checks at final designs and the timing repeats.
- ``multistart``: alternate feasible starts at m = 8 (doc section 8A).
- ``meshconv``: standard / fine / through-thickness refinement (doc
  section 7.6).
- ``replay``: linear-solve-only replay of the three kernels (doc
  section 8C).
- ``sweeps``: beta / CG tolerance / trace-probe sensitivity studies
  and the single-load control (doc section 8B).
- ``report`` / ``plots``: results/summary.md and the figures of doc
  section 11.

Usage::

    python experiments/experiment_03/run_experiment.py --stage all
    python experiments/experiment_03/run_experiment.py --stage verify
    python experiments/experiment_03/run_experiment.py --stage production --m 8
    python experiments/experiment_03/run_experiment.py --stage report,plots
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

from model import FixedMeshPlate  # noqa: E402
from parameterization import (  # noqa: E402
    PlateParameterization,
    initial_designs,
    make_parameterization,
)
from reference_mesh import build_reference_mesh  # noqa: E402

from plate_reference import solve_reference  # noqa: E402
from optimization import (  # noqa: E402
    METHODS,
    METHOD_TITLES,
    OptimizationOptions,
    run_optimization,
    write_run_outputs,
)
from verification import (  # noqa: E402
    compare_reduced_kernels,
    lanczos_extreme_eigenvalues,
    random_interior_feasible,
    tangent_directions,
    verify_chunked_products,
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
    "setup", "verify", "reference", "production", "multistart",
    "meshconv", "replay", "sweeps", "report", "plots",
)


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def build_parameterization(exp_config: dict, m: int
                           ) -> PlateParameterization:
    physics = exp_config.get("physics", {}) or {}
    lower, upper = physics.get("coefficient_bounds",
                               [5.0 / 12.0, 2.0])
    return make_parameterization(
        m_x=int(m),
        m_y=int(m),
        length=float(physics.get("length_mm", 300.0)),
        width=float(physics.get("width_mm", 180.0)),
        h0=float(physics.get("initial_thickness_mm", 12.0)),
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
        width=float(physics.get("width_mm", 180.0)),
        load_cases=spec.load_case_definitions(exp_config),
    )


def build_model(exp_config: dict, level: str, m: int
                ) -> FixedMeshPlate:
    physics = exp_config.get("physics", {}) or {}
    parameterization = build_parameterization(exp_config, m)
    mesh = build_mesh(exp_config, level)
    return FixedMeshPlate(
        parameterization=parameterization,
        mesh=mesh,
        load_cases=spec.load_case_definitions(exp_config),
        youngs_modulus=float(physics.get("youngs_modulus_mpa", 70000.0)),
        poissons_ratio=float(physics.get("poissons_ratio", 0.3)),
    )


def optimization_options(exp_config: dict, m: int | None = None,
                         **overrides) -> OptimizationOptions:
    config = dict(exp_config.get("options", {}) or {})
    production = exp_config.get("production", {}) or {}
    budgets = production.get("budgets") or {}
    if m is not None and (m in budgets or str(m) in budgets):
        key = m if m in budgets else str(m)
        config["max_accepted_steps"] = int(budgets[key])
    if "wall_seconds" in production:
        config["max_wall_seconds"] = float(production["wall_seconds"])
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
        max_wall_seconds=float(config.get("max_wall_seconds", 7200.0)),
        qp=qp,
    )


def _load(name):
    return load_json(name) if (DATA_DIR / name).exists() else None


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
    m_values = sorted({
        int(run["m"]) for run in production.get("runs", [])
    } or [6, 8, 12, 16])

    ensure_result_dirs()
    inputs = {"control_points": {}, "design_maps": {},
              "reference_meshes": {}}
    for m in m_values:
        parameterization = build_parameterization(exp_config, m)
        csv_path = parameterization.export_control_points_csv(
            GEN_DIR / f"control_points_m{m}.csv", np.ones(parameterization.n)
        )
        map_path = parameterization.export_design_map_json(
            GEN_DIR / f"design_map_m{m}.json"
        )
        inputs["control_points"][m] = str(csv_path)
        inputs["design_maps"][m] = str(map_path)
        print(f"  m={m} (n={parameterization.n}): {csv_path.name}, "
              f"{map_path.name}")

    meshconv = exp_config.get("meshconv", {}) or {}
    levels = sorted(set(
        [str(run["mesh"]) for run in production.get("runs", [])]
        + [
            str(level) for level in
            (meshconv.get("levels") or ["standard", "fine"])
        ]
    ))
    for level in levels:
        mesh = build_mesh(exp_config, level)
        path = GEN_DIR / f"reference_mesh_{level}.npz"
        np.savez_compressed(
            path,
            node_ids=mesh.node_ids, node_s=mesh.node_s,
            node_t=mesh.node_t, node_zeta=mesh.node_zeta,
            conn_rows=mesh.conn_rows, element_tags=mesh.element_tags,
            fixed_rows=mesh.fixed_rows,
        )
        nominal = spec.nominal_counts(level)
        inputs["reference_meshes"][level] = {
            "path": str(path),
            "nx": mesh.nx, "ny": mesh.ny, "n_z": mesh.n_z,
            "nodes": mesh.n_nodes, "wedges": mesh.n_elements,
            "nominal_wedges": nominal[0], "nominal_nodes": nominal[1],
            "min_orientation": mesh.verify_orientation(),
            "patches": {
                patch.name: {
                    "area": patch.area,
                    "force_z": patch.force_z,
                    "loaded_nodes": int(
                        mesh.patch_rows[i][0].size
                    ),
                    "total_force_check": float(
                        mesh.patch_weights[i][0].sum()
                    ),
                }
                for i, patch in enumerate(mesh.patches)
            },
        }
        print(f"  mesh '{level}': {mesh.n_nodes} nodes, "
              f"{mesh.n_elements} wedges (nominal {nominal[0]}/"
              f"{nominal[1]})")

    data = {
        "environment": environment_info(),
        "configuration_checks": checks,
        "configuration_all_match": all(c["match"] for c in checks),
        "m_values": m_values,
        "mesh_levels": levels,
        "inputs": inputs,
        "seconds": time.perf_counter() - started,
    }
    save_json("setup_verification.json", jsonable(data))
    print(f"\n  setup completed in {data['seconds']:.1f} s")
    return data


# ---------------------------------------------------------------------------
# Verification stage (doc section 7)
# ---------------------------------------------------------------------------

def run_verify(exp_config: dict, ccx: bool = True) -> dict:
    print("\n" + "=" * 70)
    print("VERIFY - doc section 7 verification protocol")
    print("=" * 70)

    started = time.perf_counter()
    verify_config = exp_config.get("verification", {}) or {}
    level = str(verify_config.get("mesh", "standard"))
    m = int(verify_config.get("m", 6))
    seed = int(exp_config.get("experiment", {}).get("seed", 2026))
    rng = np.random.default_rng(seed)

    model = build_model(exp_config, level, m)
    param = model.param
    print(f"  model: mesh '{level}' ({model.mesh.n_elements} wedges), "
          f"m = {m} (n = {param.n}), J0 = {model.J0:.6f} N.mm")
    print(f"  J0 cases: {np.round(model.J0_cases, 6)} "
          f"(plate reference uniform J ~ 1.169 N.mm at 8 Ritz modes)")

    # 1. Geometry (doc 7.1).
    geometry = verify_geometry(model, param, rng)
    print(f"  [1] geometry: partition "
          f"{geometry['partition_of_unity_error']:.2e}, surface "
          f"exactness {geometry['surface_exactness_max_error_mm']:.2e} mm, "
          f"min Jacobian {min(v['min_jacobian'] for v in geometry['per_design'].values()):.3e}"
          f" -> {'PASS' if geometry['passed'] else 'FAIL'}")

    # Chunked vs reference products equivalence.
    chunked = verify_chunked_products(model, np.ones(param.n) + 0.05)
    print(f"  [1b] chunked products equivalence: "
          f"{chunked['relative_error']:.3e} "
          f"(chunk {chunked['chunk_size']}, {chunked['n_chunks']} chunks)"
          f" -> {'PASS' if chunked['passed'] else 'FAIL'}")

    # 2. State solve (doc 7.2).
    equilibrium = verify_equilibrium(model, np.ones(param.n))
    print(f"  [2] equilibrium: symmetry {equilibrium['symmetry_error']:.2e},"
          f" lambda_min {equilibrium['lambda_min']:.3e}, residuals "
          f"{max(v['residual_relative'] for v in equilibrium['per_case'].values()):.2e}"
          f" -> {'PASS' if equilibrium['passed'] else 'FAIL'}")
    if equilibrium.get("baseline_reflection"):
        reflection = equilibrium["baseline_reflection"]
        print(f"      baseline reflection J1 vs J2: "
              f"{reflection['J_case1']:.6f} / {reflection['J_case2']:.6f} "
              f"(rel {reflection['relative_difference']:.2e})")
    worst_moment = max(
        v["moment_error"] for v in
        equilibrium["reaction_checks"].values()
    )
    print(f"      clamp moment errors (max): {worst_moment:.3e} N.mm")

    # 3. Sensitivities (doc 7.3).
    directions = tangent_directions(
        param, np.random.default_rng(seed),
        count=int(verify_config.get("tangent_directions", 10)),
    )
    designs = {
        "uniform": np.ones(param.n),
        "asymmetric": random_interior_feasible(param, rng, amplitude=0.4),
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

    k_check_variables = sorted({
        0, param.n // 3, 2 * param.n // 3, param.n - 1,
        int(rng.integers(1, param.n - 1)),
    })
    stiffness_fd = verify_stiffness_derivative_fd(
        model, np.ones(param.n), k_check_variables,
        eps=float(verify_config.get("stiffness_fd_eps", 1e-5)),
    )
    worst_k = max(v["relative_error"] for v in stiffness_fd.values())
    print(f"  [3b] K_i u vs FD: worst relative error {worst_k:.3e}")

    # 4. Hessian (doc 7.4).
    hessian = verify_hessian_operators(
        model, param, np.ones(param.n), seed=seed,
        n_vectors=int(verify_config.get("hessian_check_vectors", 10)),
    )
    print(f"  [4] Hessian: explicit vs matrix-free "
          f"{hessian['max_matvec_relative_error']:.3e}, symmetry "
          f"{hessian['hessian_symmetry_error']:.2e}, kappa_reduced "
          f"{hessian['reduced_condition_number']:.1f}"
          f" -> {'PASS' if hessian['passed'] else 'FAIL'}")

    kernels_free = compare_reduced_kernels(model, param, np.ones(param.n))
    active_pair = (param.n - 1, param.n // 2)
    kernels_active = compare_reduced_kernels(
        model, param, np.ones(param.n), active_indices=active_pair
    )
    print(f"  [4b] kernels (free set {kernels_free['n_free']}): "
          f"chol {kernels_free['cholesky_residual']:.2e}, CG explicit "
          f"{kernels_free['cg_explicit_residual']:.2e} "
          f"({kernels_free['cg_explicit_iterations']} it), CG matrix-free "
          f"{kernels_free['cg_matrix_free_residual']:.2e} "
          f"({kernels_free['cg_matrix_free_iterations']} it)")
    print(f"      kernels (active pair): chol "
          f"{kernels_active['cholesky_residual']:.2e}, CG explicit "
          f"{kernels_active['cg_explicit_residual']:.2e}, CG matrix-free "
          f"{kernels_active['cg_matrix_free_residual']:.2e}"
          f" -> {'PASS' if kernels_free['passed'] and kernels_active['passed'] else 'FAIL'}")

    # Lanczos extreme eigenvalue estimates (doc 7.4).
    operator, _, _ = model.matrix_free_operator(np.ones(param.n), 0.0)
    lanczos = lanczos_extreme_eigenvalues(
        operator.matvec, param.n, iterations=60
    )
    print(f"  [4c] Lanczos H spectrum: lambda in "
          f"[{lanczos['lambda_min_estimate']:.3e}, "
          f"{lanczos['lambda_max_estimate']:.3e}] "
          f"(kappa {lanczos['condition_estimate']:.1f})")

    # 5. Directional exact Hessian (doc 7.4).
    best_eps = min(
        eps_values,
        key=lambda e: gradient["configs"]["uniform"]["per_eps"][
            f"{e:g}"
        ]["max_scaled_error"],
    )
    directional = verify_directional_hessian(
        model, param, np.ones(param.n), directions[:5], eps=best_eps
    )
    ratios = [
        entry["ratio"] for entry in directional["directions"]
        if entry["ratio"] is not None
    ]
    print(f"  [5] directional Hessian (eps={best_eps:g}): mean "
          f"v.H.v / v.H_exact.v = "
          f"{np.mean(ratios) if ratios else float('nan'):.2f}")

    # 6. Constraints (doc 7.5).
    projection = __import__("verification").projection_verification(param)
    qp_slsqp = verify_qp_against_slsqp(
        param, np.random.default_rng(seed),
        n_problems=int(verify_config.get("qp_problems", 15)),
    )
    print(f"  [6] projection: equality "
          f"{projection['max_equality_error']:.2e}, idempotence "
          f"{projection['max_idempotence_error']:.2e}; QP vs SLSQP: "
          f"distance {qp_slsqp['max_solution_distance']:.2e}, KKT "
          f"{qp_slsqp['max_kkt_violation']:.2e}"
          f" -> {'PASS' if projection['passed'] and qp_slsqp['passed'] else 'FAIL'}")

    results = {
        "mesh_level": level,
        "m": m,
        "n": param.n,
        "seed": seed,
        "J0": model.J0,
        "J0_cases": model.J0_cases.tolist(),
        "geometry": geometry,
        "chunked_products": chunked,
        "equilibrium": equilibrium,
        "gradient": {
            label: {
                "best_eps": config["best_eps"],
                "best_scaled_error": config["best_scaled_error"],
                "kernel_vs_production_relative": (
                    config["kernel_vs_production_relative"]
                ),
                "per_eps": config["per_eps"],
            }
            for label, config in gradient["configs"].items()
        },
        "stiffness_derivative_fd": stiffness_fd,
        "hessian": hessian,
        "lanczos": lanczos,
        "kernels_free": kernels_free,
        "kernels_active": kernels_active,
        "directional_hessian": directional,
        "projection": projection,
        "qp_vs_slsqp": qp_slsqp,
    }

    # CalculiX cross-check (doc 7.2, target < 1e-3 relative).
    ccx_rows = []
    if ccx:
        ccx_executable = spec.resolve_ccx_executable(exp_config)
        scenario = spec.scenario_config(exp_config, ccx_executable)
        ccx_dir = DATA_DIR / "ccx"
        intermediate = random_interior_feasible(param, rng, amplitude=0.4)
        for label, design in (
            ("baseline", np.ones(param.n)),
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
                      f"(Fz {check.reaction_sum[2]:+.2f} N, Mx "
                      f"{check.reaction_moment[0]:+.1f}, My "
                      f"{check.reaction_moment[1]:+.1f})")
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
    print("REFERENCE - Kirchhoff-Love Ritz plate reference (doc 9)")
    print("=" * 70)

    started = time.perf_counter()
    results = {"cases": {}}
    for m, modes in ((6, 6), (6, 8), (8, 8)):
        case = solve_reference(m, modes)
        results["cases"][f"m{m}_modes{modes}"] = case
        print(f"  m={m}, {modes} Ritz modes: uniform J "
              f"{case['J_uniform']:.6f} -> optimized "
              f"{case['J_optimized']:.6f} N.mm "
              f"({100 * case['reduction']:.2f}%), {case['niter']} SLSQP "
              f"iterations, thickness {case['min_thickness_mm']:.1f}-"
              f"{case['max_thickness_mm']:.1f} mm")
        print(f"      uniform cases "
              f"{np.round(case['J_uniform_cases'], 6)}")

    # Appendix A standalone script (verbatim doc reference).
    script = EXPERIMENT_DIR / "reference.py"
    if script.exists():
        output_path = DATA_DIR / "reference_script_output.txt"
        try:
            process = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True, text=True, timeout=900,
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
    save_json("plate_reference.json", jsonable(results))
    print(f"\n  reference completed in {results['seconds']:.1f} s")
    return results


# ---------------------------------------------------------------------------
# Production stage (doc section 8A)
# ---------------------------------------------------------------------------

def production_run_specs(exp_config: dict) -> list[dict]:
    production = exp_config.get("production", {}) or {}
    runs = production.get("runs", [
        {"m": 6, "mesh": "standard"},
        {"m": 8, "mesh": "standard"},
        {"m": 12, "mesh": "standard"},
        {"m": 16, "mesh": "standard"},
    ])
    return [
        {"m": int(run["m"]), "mesh": str(run["mesh"])} for run in runs
    ]


def run_production(exp_config: dict, only_m: list[int] | None = None
                   ) -> dict:
    print("\n" + "=" * 70)
    print("PRODUCTION - experiment matrix (doc section 8A)")
    print("=" * 70)

    started = time.perf_counter()
    production = exp_config.get("production", {}) or {}
    methods = [
        str(m) for m in production.get("methods", list(METHODS))
    ]
    ccx_executable = spec.resolve_ccx_executable(exp_config)
    scenario = spec.scenario_config(exp_config, ccx_executable)

    results = {"runs": [], "records": {}, "raw_records": {}}
    run_specs = production_run_specs(exp_config)
    if only_m:
        run_specs = [s for s in run_specs if s["m"] in only_m]
        previous = _load("production.json") or {}
        for record_key, summary in (previous.get("records") or {}).items():
            level, m_token, seed, method = record_key.split("/")
            if int(m_token.removeprefix("m")) not in only_m:
                summary.setdefault("budget", 2000)
                results["records"][record_key] = summary
                results["runs"].append({
                    "m": int(m_token.removeprefix("m")),
                    "mesh": level, "seed_labels": [seed],
                    "merged": True,
                })
        if previous.get("calculix_rows"):
            results["calculix_rows"] = previous["calculix_rows"]

    for run_spec in run_specs:
        m, level = run_spec["m"], run_spec["mesh"]
        param = build_parameterization(exp_config, m)
        designs = initial_designs(param)

        for seed_label in ("uniform",):
            r0 = designs[seed_label]
            for method in methods:
                path = common.run_dir(level, m, seed_label, method)
                marker = path / "summary.json"
                record_key = f"{level}/m{m}/{seed_label}/{method}"
                if marker.exists():
                    summary = load_json(marker)
                    if summary.get("cg_iterations_total") is None:
                        summary["cg_iterations_total"] = sum(
                            int(float(row.get("cg_iterations") or 0))
                            for row in _load_iteration_rows(
                                path / "linear_solves.csv"
                            )
                        )
                    budgets_map = production.get("budgets") or {}
                    budget = budgets_map.get(
                        m, budgets_map.get(str(m))
                    )
                    summary["budget"] = (
                        int(budget) if budget else 2000
                    )
                    results["records"][record_key] = summary
                    print(f"  [cached] m={m} {method} ({seed_label})")
                    continue
                model = build_model(exp_config, level, m)
                options = optimization_options(exp_config, m=m)
                record = run_optimization(
                    model, param, method, options, r0=r0,
                    seed_label=seed_label,
                )
                write_run_outputs(
                    record, model, param, options, path, exp_config
                )
                summary = record.summary()
                summary["iterations"] = record.iterations
                results["records"][record_key] = summary
                results["raw_records"][record_key] = record
                print(f"  m={m} mesh={level} {METHOD_TITLES[method]}"
                      f" ({seed_label}, budget "
                      f"{options.max_accepted_steps}, wall "
                      f"{options.max_wall_seconds:g}s): "
                      f"{record.status}; J {record.initial_J:.4f} -> "
                      f"{record.final_J:.4f} N.mm "
                      f"({100 * (1 - record.final_J / record.initial_J):.2f}%),"
                      f" {record.accepted_steps} steps, "
                      f"{record.total_seconds:.1f} s, residual "
                      f"{record.final_residual:.2e}")

        results["runs"].append({"m": m, "mesh": level,
                                "seed_labels": ["uniform"]})

    # Best feasible reference per (mesh, m, seed) and objective gaps.
    groups: dict[tuple, list] = {}
    for record_key, summary in results["records"].items():
        level, m_token, seed_label, method = record_key.split("/")
        groups.setdefault((level, m_token, seed_label), []).append(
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

    # Accepted-step checks (doc section 6.5).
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

    # Timing repeats (doc section 8): repeated short runs of every
    # method at the smallest run spec, median and range.
    timing = _timing_benchmark(exp_config)
    results["timing_summary"] = timing
    if timing.get("entries"):
        print("  timing repeats (short-run wall time per method):")
        for key, entry in timing["entries"].items():
            print(f"    {key}: median {entry['median_seconds']:.2f} s "
                  f"(range {entry['min_seconds']:.2f}-"
                  f"{entry['max_seconds']:.2f} s, {entry['repeats']} "
                  f"repeats of {entry['iterations']} iterations)")

    # Independent CalculiX check at final designs (doc section 7.2).
    ccx_rows = list(results.get("calculix_rows") or [])
    checked_labels = {row["checkpoint"] for row in ccx_rows}
    checks_requested = production.get("ccx_checkpoints", ["final"])
    if "final" in checks_requested and results["records"]:
        model = None
        for record_key, summary in sorted(results["records"].items()):
            level, m_token, seed_label, method = record_key.split("/")
            if method not in ("newton_cholesky", "pgd") \
                    or seed_label != "uniform":
                continue
            m = int(m_token.removeprefix("m"))
            label = f"final_{method}_m{m}"
            if label in checked_labels:
                continue
            if model is None or model.mesh.level != level \
                    or model.n_design != m * m:
                model = build_model(exp_config, level, m)
            r = np.asarray(summary["final_r"])
            checks = verify_design_with_calculix(
                model, r, label, DATA_DIR / "ccx" / label, scenario
            )
            ccx_rows.extend(case_check_rows(checks, label))
            for check in checks:
                print(f"  [ccx] {label}/{check.case_name}: J rel "
                      f"{check.J_relative_difference:.2e}, reactions "
                      f"(Fz {check.reaction_sum[2]:+.2f}, Mx "
                      f"{check.reaction_moment[0]:+.1f})")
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


def _timing_benchmark(exp_config: dict) -> dict:
    """Repeated short runs of every method (doc section 8 timing)."""

    run_spec = production_run_specs(exp_config)[0]
    m, level = run_spec["m"], run_spec["mesh"]
    param = build_parameterization(exp_config, m)
    methods = [
        str(method) for method in
        exp_config.get("production", {}).get("methods", list(METHODS))
    ]
    iterations = int(
        exp_config.get("production", {}).get("timing_iterations", 10)
    )
    options = optimization_options(
        exp_config, m=m, max_accepted_steps=iterations,
        max_objective_evaluations=20 * iterations,
        max_wall_seconds=3600.0,
    )

    entries = {}
    for method in methods:
        seconds = []
        for _ in range(3):
            model = build_model(exp_config, level, m)
            record = run_optimization(model, param, method, options)
            seconds.append(record.total_seconds)
        entries[f"{level}/m{m}/{method}"] = {
            "repeats": 3,
            "iterations": iterations,
            "median_seconds": float(np.median(seconds)),
            "min_seconds": float(np.min(seconds)),
            "max_seconds": float(np.max(seconds)),
            "seconds": seconds,
        }
    return {"iterations": iterations, "entries": entries}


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


# ---------------------------------------------------------------------------
# Multistart stage (doc section 8A)
# ---------------------------------------------------------------------------

def run_multistart(exp_config: dict) -> dict:
    print("\n" + "=" * 70)
    print("MULTISTART - alternate feasible starts (doc section 8A)")
    print("=" * 70)

    started = time.perf_counter()
    multistart = exp_config.get("multistart", {}) or {}
    m = int(multistart.get("m", 8))
    level = str(multistart.get("mesh", "standard"))
    methods = [
        str(method) for method in
        exp_config.get("production", {}).get("methods", list(METHODS))
    ]
    budget = int(multistart.get("budget", 150))
    wall = float(multistart.get("wall_seconds", 1800))

    param = build_parameterization(exp_config, m)
    designs = initial_designs(param)
    start_labels = [
        label for label in
        (multistart.get("starts") or
         ["rand2026", "rand2027", "rand2028", "smooth"])
    ]

    results = {"m": m, "mesh": level, "starts": {}, "records": {}}
    for seed_label in start_labels:
        if seed_label not in designs:
            continue
        r0 = designs[seed_label]
        results["starts"][seed_label] = r0.tolist()
        for method in methods:
            path = common.run_dir(level, m, seed_label, method)
            marker = path / "summary.json"
            record_key = f"{level}/m{m}/{seed_label}/{method}"
            if marker.exists():
                results["records"][record_key] = load_json(marker)
                print(f"  [cached] {seed_label}/{method}")
                continue
            model = build_model(exp_config, level, m)
            options = optimization_options(
                exp_config, m=m, max_accepted_steps=budget,
                max_objective_evaluations=20 * budget,
                max_wall_seconds=wall,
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

    # Nonconvexity note: different stationary designs may be valid
    # (doc section 8A); report per-start finals.
    by_start: dict[str, list] = {}
    for record_key, summary in results["records"].items():
        level_token, m_token, seed_label, method = record_key.split("/")
        by_start.setdefault(seed_label, []).append(summary)
    agreement = {}
    for seed_label, summaries in by_start.items():
        finals = [s["F_final"] for s in summaries]
        best = min(finals)
        agreement[seed_label] = {
            "best_F_final": best,
            "F_finals": finals,
            "spread_relative": (max(finals) - best) / best
            if best > 0 else None,
        }
    results["agreement"] = agreement
    results["seconds"] = time.perf_counter() - started
    save_json("multistart.json", jsonable(results))
    print(f"\n  multistart completed in {results['seconds']:.1f} s")
    return results


# ---------------------------------------------------------------------------
# Mesh convergence stage (doc section 7.6)
# ---------------------------------------------------------------------------

def run_meshconv(exp_config: dict) -> dict:
    print("\n" + "=" * 70)
    print("MESHCONV - standard / fine / thickness refinement (doc 7.6)")
    print("=" * 70)

    started = time.perf_counter()
    meshconv = exp_config.get("meshconv", {}) or {}
    m = int(meshconv.get("m", 6))
    levels = list(meshconv.get("levels", ["standard", "fine"]))

    models = {}
    for level in levels:
        models[level] = build_model(exp_config, level, m)
        print(f"  {level}: {models[level].mesh.n_elements} wedges, "
              f"J0 = {models[level].J0:.6f} N.mm")

    designs = {"uniform": np.ones(m * m)}
    production = _load("production.json") or {}
    records = production.get("records", {})
    for record_key, summary in sorted(records.items()):
        level, m_token, seed, method = record_key.split("/")
        if int(m_token.removeprefix("m")) == m and seed == "uniform" \
                and method in ("newton_cholesky", "pgd"):
            designs[f"final_{method}"] = np.asarray(summary["final_r"])
    reference = _load("plate_reference.json") or {}
    case = (reference.get("cases", {}).get(f"m{m}_modes8")
            or reference.get("cases", {}).get("m6_modes8"))
    if case:
        designs["plate_reference"] = np.asarray(case["r"])

    directions = tangent_directions(
        models[levels[0]].param, np.random.default_rng(2026), count=5,
    )
    rows = []
    for label, r in designs.items():
        evaluations = {}
        for level in levels:
            result = models[level].evaluate(r, products=True)
            evaluations[level] = {
                "J": float(result.compliance),
                "J_cases": result.compliance_cases.tolist(),
                "gradient": np.asarray(result.gradient),
                "mesh_volume": float(result.mesh_volume),
            }
        fine, coarse = levels[-1], levels[0]
        delta_J = (
            evaluations[fine]["J"] - evaluations[coarse]["J"]
        ) / evaluations[coarse]["J"]
        dd_errors = []
        for v in directions:
            coarse_dd = float(evaluations[coarse]["gradient"] @ v)
            fine_dd = float(evaluations[fine]["gradient"] @ v)
            dd_errors.append(
                abs(fine_dd - coarse_dd) / max(1e-12, abs(coarse_dd))
            )
        rows.append({
            "design": label,
            **{f"J_{level}": evaluations[level]["J"] for level in levels},
            "J_relative_change": delta_J,
            "max_directional_derivative_relative_change": float(
                max(dd_errors)
            ),
            "max_abs_gv_coarse": float(max(
                abs(float(evaluations[coarse]["gradient"] @ v))
                for v in directions
            )),
            **{
                f"mesh_volume_{level}": evaluations[level]["mesh_volume"]
                for level in levels
            },
        })
        values = " ".join(
            f"{level} {evaluations[level]['J']:.4f}" for level in levels
        )
        print(f"  {label}: J {values} ({100 * delta_J:+.2f}%), max dd "
              f"change {100 * max(dd_errors):+.2f}%")

    results = {
        "m": m,
        "levels": levels,
        "rows": rows,
        "target": "J change < 2%, directional derivative < 5%",
        "seconds": time.perf_counter() - started,
    }
    save_csv("mesh_convergence.csv", rows)
    save_json("mesh_convergence.json", jsonable(results))
    print(f"\n  meshconv completed in {results['seconds']:.1f} s")
    return results


# ---------------------------------------------------------------------------
# Replay stage (doc section 8C)
# ---------------------------------------------------------------------------

def run_replay(exp_config: dict) -> dict:
    print("\n" + "=" * 70)
    print("REPLAY - linear-solve-only kernel replay (doc section 8C)")
    print("=" * 70)

    from replay import run_replay as _replay

    started = time.perf_counter()
    replay_config = exp_config.get("replay", {}) or {}
    production = _load("production.json")
    results = _replay(
        exp_config,
        build_model_fn=lambda config, level, m: build_model(
            config, level, m
        ),
        build_param_fn=lambda config, m: build_parameterization(
            config, m
        ),
        production=production,
        ms=tuple(int(v) for v in replay_config.get(
            "ms", [6, 8, 12, 16])),
        repeats=int(replay_config.get("repeats", 3)),
    )
    results["seconds"] = time.perf_counter() - started
    rows = []
    for entry in results["replays"]:
        if "error" in entry:
            continue
        rows.append({
            "snapshot": entry["label"],
            "kernel": entry["kernel"],
            "reduced_dimension": entry["reduced_dimension"],
            "cg_iterations": entry["cg_iterations"],
            "residual": entry["residual"],
            "condition_estimate": entry["condition_estimate"],
            "setup_median_seconds": entry["setup_median_seconds"],
            "solve_median_seconds": entry["solve_median_seconds"],
            "hessian_rhs_columns": entry["hessian_rhs_columns"],
        })
    save_csv("replay.csv", rows)
    save_json("replay.json", jsonable(results))
    print(f"\n  replay completed in {results['seconds']:.1f} s")
    return results


# ---------------------------------------------------------------------------
# Sweeps stage (doc section 8B)
# ---------------------------------------------------------------------------

def run_sweeps(exp_config: dict) -> dict:
    print("\n" + "=" * 70)
    print("SWEEPS - Newton sensitivity studies (doc section 8B)")
    print("=" * 70)

    started = time.perf_counter()
    sweeps = exp_config.get("sweeps", {}) or {}
    m = int(sweeps.get("m", 8))
    level = str(sweeps.get("mesh", "standard"))
    budget = int(sweeps.get("budget", 100))
    beta_values = [float(v) for v in sweeps.get(
        "beta_values", [1e-6, 1e-4, 1e-2])]
    cg_tolerances = [float(v) for v in sweeps.get(
        "cg_tolerances", [1e-3, 1e-5, 1e-8])]
    probe_counts = [int(v) for v in sweeps.get(
        "trace_probe_counts", [8, 16, 32, 64])]

    param = build_parameterization(exp_config, m)
    results = {"m": m, "mesh": level}

    def _save_partial():
        save_json("sweeps.json", jsonable({
            **results,
            "beta_sweep": results.get("beta_sweep", []),
            "cg_tolerance_sweep": results.get("cg_tolerance_sweep", []),
            "trace_probe_sweep": results.get("trace_probe_sweep", []),
            "single_load_control": results.get("single_load_control"),
            "seconds": time.perf_counter() - started,
        }))

    # Fixed-beta exact-trace diagnostic at n = 36 (doc section 8B).
    print("  exact-trace diagnostic at m=6 (n=36)")
    diagnostic = {}
    small_model = build_model(exp_config, level, 6)
    small_param = build_parameterization(exp_config, 6)
    diagnostic = _exact_trace_diagnostic(small_model, small_param)
    for key, value in diagnostic.items():
        if isinstance(value, float):
            print(f"    {key}: {value:.4e}")

    def short_options(**overrides):
        return optimization_options(
            exp_config, m=m, max_accepted_steps=budget,
            max_objective_evaluations=20 * budget,
            max_wall_seconds=1800.0, **overrides,
        )

    beta_rows = results.setdefault("beta_sweep", [])
    for beta in beta_values:
        model = build_model(exp_config, level, m)
        record = run_optimization(
            model, param, "newton_cholesky", short_options(beta=beta)
        )
        beta_rows.append({
            "beta": beta, "status": record.status,
            "J_final": record.final_J, "F_final": record.final_F,
            "accepted_steps": record.accepted_steps,
            "residual": record.final_residual,
            "seconds": record.total_seconds,
        })
        print(f"  beta={beta:g}: {record.status}, J "
              f"{record.final_J:.4f}, {record.accepted_steps} steps, "
              f"{record.total_seconds:.1f} s")
        _save_partial()

    # CG tolerance sweep: both kernels at the extremes; the
    # matrix-free variant only at the matched tight tolerance (its
    # loose-tolerance runs are dominated by line-search failures).
    cg_rows = results.setdefault("cg_tolerance_sweep", [])
    cg_jobs = [("newton_cg_explicit", t) for t in cg_tolerances] + [
        ("newton_cg_matrix_free", max(cg_tolerances))
    ]
    for method, tolerance in cg_jobs:
            model = build_model(exp_config, level, m)
            record = run_optimization(
                model, param, method, short_options(
                    cg_rel_tol=tolerance
                )
            )
            _save_partial()
            cg_rows.append({
                "tolerance": tolerance, "method": method,
                "status": record.status, "J_final": record.final_J,
                "accepted_steps": record.accepted_steps,
                "residual": record.final_residual,
                "cg_total_iterations": sum(
                    row.get("cg_iterations") or 0
                    for row in record.linear_rows
                ),
                "seconds": record.total_seconds,
            })
            print(f"  cg tol={tolerance:g} {method}: J "
                  f"{record.final_J:.4f}, {record.accepted_steps} steps, "
                  f"{record.total_seconds:.1f} s")

    probe_rows = results.setdefault("trace_probe_sweep", [])
    for count in probe_counts:
        model = build_model(exp_config, level, m)
        record = run_optimization(
            model, param, "newton_cholesky",
            short_options(probe_count=count),
        )
        probe_rows.append({
            "probe_count": count, "status": record.status,
            "J_final": record.final_J,
            "lambda_first": (
                record.lambda_history[0]
                if record.lambda_history else None
            ),
            "accepted_steps": record.accepted_steps,
            "residual": record.final_residual,
            "seconds": record.total_seconds,
        })
        print(f"  probes={count}: J {record.final_J:.4f}, lambda "
              f"{record.lambda_history[0]:.3e}, "
              f"{record.accepted_steps} steps")
        _save_partial()

    # Single-load control (doc section 8B): only case 1, weight 1.
    single_load = None
    print("  single-load control (case 1 only, weight 1, m=8)")
    control_config = _single_load_config(exp_config)
    control_model = build_model(control_config, level, m)
    control_param = control_model.param
    record = run_optimization(
        control_model, control_param, "newton_cholesky",
        short_options(),
    )
    single_load = {
        "J0_case1_only": control_model.J0,
        "J_final": record.final_J,
        "F_final": record.final_F,
        "accepted_steps": record.accepted_steps,
        "residual": record.final_residual,
        "seconds": record.total_seconds,
        "status": record.status,
    }
    print(f"    J0 {control_model.J0:.4f} -> J {record.final_J:.4f} "
          f"({record.accepted_steps} steps, "
          f"{record.total_seconds:.1f} s)")
    _save_partial()

    results.update({
        "m": m,
        "mesh": level,
        "exact_trace_diagnostic": diagnostic,
        "seconds": time.perf_counter() - started,
    })
    save_csv("sweep_beta.csv", beta_rows)
    save_csv("sweep_cg_tolerance.csv", cg_rows)
    save_csv("sweep_trace_probes.csv", probe_rows)
    save_json("sweeps.json", jsonable(results))
    print(f"\n  sweeps completed in {results['seconds']:.1f} s")
    return results


def _single_load_config(exp_config: dict) -> dict:
    """Case-1-only control configuration (doc section 8B)."""

    import copy

    config = copy.deepcopy(exp_config)
    loads = config.get("loads", [])
    config["loads"] = [dict(loads[0])]
    config["loads"][0]["weight"] = 1.0
    return config


def _exact_trace_diagnostic(model, param) -> dict:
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
    probes = probe_vectors(param.n, 16, 2026)
    probe_explicit = trace_probe_estimate(H=H, probes=probes)
    probe_free = trace_probe_estimate(
        H_matvec=operator.matvec, probes=probes
    )
    options = OptimizationOptions()
    return {
        "trace_exact_value": exact_explicit["value"],
        "trace_exact_matrix_free_value": exact_free["value"],
        "trace_exact_matrix_free_seconds": exact_free["seconds"],
        "trace_probe_value_explicit": probe_explicit["value"],
        "trace_probe_value_matrix_free": probe_free["value"],
        "trace_probe_seconds_matrix_free": probe_free["seconds"],
        "lambda_exact": regularization_from_trace(
            exact_explicit["value"], param.n, options
        ),
        "lambda_probe": regularization_from_trace(
            probe_explicit["value"], param.n, options
        ),
    }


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
        "--m", default=None,
        help="restrict production/multistart to this m (comma separated)",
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

    only_m = None
    if args.m:
        only_m = [int(v) for v in args.m.split(",")]

    common.ensure_result_dirs()
    started_all = time.perf_counter()

    if "setup" in stages:
        run_setup(exp_config)
    if "verify" in stages:
        run_verify(exp_config)
    if "reference" in stages:
        run_reference(exp_config)
    if "production" in stages:
        run_production(exp_config, only_m=only_m)
    if "multistart" in stages:
        run_multistart(exp_config)
    if "meshconv" in stages:
        run_meshconv(exp_config)
    if "replay" in stages:
        run_replay(exp_config)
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
    config["production"]["runs"] = [{"m": 6, "mesh": "debug"}]
    config["production"]["budgets"] = {6: 30}
    config["production"]["wall_seconds"] = 600
    config["verification"]["mesh"] = "debug"
    config["multistart"]["m"] = 6
    config["multistart"]["mesh"] = "debug"
    config["multistart"]["starts"] = ["rand2026"]
    config["multistart"]["budget"] = 20
    config["meshconv"]["levels"] = ["debug", "standard"]
    config["replay"]["ms"] = [6]
    config["replay"]["repeats"] = 2
    config["sweeps"]["m"] = 6
    config["sweeps"]["mesh"] = "debug"
    config["sweeps"]["budget"] = 20
    config["sweeps"]["beta_values"] = [1e-4]
    config["sweeps"]["cg_tolerances"] = [1e-8]
    config["sweeps"]["trace_probe_counts"] = [16]
    return config


if __name__ == "__main__":
    main()
