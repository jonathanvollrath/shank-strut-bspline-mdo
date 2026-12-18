"""Experiment 01 driver: verification of the analytical control-point
update system on the cantilever benchmark.

Runs the stages of ``docs/experiment_01_cantilever_verification.md``:

- ``setup``: configuration verification against the doc section 2
  working specification, one Gmsh+CalculiX pipeline run at the zero
  design, CalculiX consistency verification at checkpoint designs
  (displacements/compliance/mesh regeneration/reactions), kernel
  cross-checks against the production sensitivity implementation and
  design-velocity finite differences.
- ``A``: analytical gradient vs central finite differences.
- ``B``: approximate Hessian vs finite-difference Hessian.
- ``C``: regularized update matrix properties (symmetry, positive
  definiteness, conditioning vs regularization).
- ``D``: direct (Cholesky) vs iterative (CG) update solvers.
- ``E``: matrix-free operator verification and fair solver timing.
- ``F``: bounded optimization runs comparing projected gradient descent
  and regularized approximate Newton with three update solvers.
- ``report``: writes ``results/summary.md``.

Usage::

    python experiments/experiment_01/run_experiment.py --case all
    python experiments/experiment_01/run_experiment.py --case B --stage A,B
    python experiments/experiment_01/generate_plots.py
"""
from __future__ import annotations

import argparse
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

import common  # noqa: E402  (after sys.path bootstrap)
from common import (  # noqa: E402
    CANTILEVER_CONFIG,
    DATA_DIR,
    environment_info,
    jsonable,
    load_json,
    markdown_table,
    save_csv,
    save_json,
    save_npz,
)

from src.geometry.parametrization import load_control_net_design_data  # noqa: E402
from src.pipeline import evaluate_design, gmsh_session  # noqa: E402
from src.settings import load_config, resolve_run_paths  # noqa: E402
from src.sensitivity.analysis import analytical_compliance_gradient  # noqa: E402
from src.sensitivity.compliance import compliance_gradient  # noqa: E402

from compare_solvers import (  # noqa: E402
    build_system,
    explicit_cg_runs,
    matrix_free_cg_runs,
    matrix_free_equivalence,
    solver_table_rows,
    timing_benchmark,
)
from conjugate_gradient import theoretical_bound  # noqa: E402
from construct_hessian import approximate_hessian, fd_hessian  # noqa: E402
from matrix_free_operator import make_matrix_free_operator  # noqa: E402
from model import FixedMeshCantilever, extract_mesh_data  # noqa: E402
from test_cases import (  # noqa: E402
    FrozenNetParameterization,
    configuration_designs,
    load_case,
    load_production_parameterization,
    verify_case_a_uniform_height,
    verify_configuration,
    verify_net_against_spec,
)
from verify_gradient import (  # noqa: E402
    gradient_csv_rows,
    verify_gradient,
)
from verify_hessian import (  # noqa: E402
    compare_hessians,
    hessian_csv_rows,
    stability_metrics,
)
from verify_matrix_properties import (  # noqa: E402
    matrix_property_rows,
    regularized_system,
    solve_direct_cholesky,
    structural_matrix_properties,
)
from verify_optimization import (  # noqa: E402
    METHOD_TITLES,
    OptimizationOptions,
    RUN_METHODS,
    beam_reference,
    run_optimization,
    scalar_sweep,
)

STAGES = ("setup", "A", "B", "C", "D", "E", "F", "report")
CASES = ("A", "B")


# ---------------------------------------------------------------------------
# Setup stage
# ---------------------------------------------------------------------------

def verify_against_pipeline(
        model: FixedMeshCantilever,
        case,
        design: np.ndarray,
        result,
        scenario_config: dict,
        production_gradient: np.ndarray | None = None) -> dict:
    """Consistency of the experiment model with one pipeline run.

    Checks (doc section 3): fixed-UV mesh regeneration vs the actual
    Gmsh extrusion, model vs CalculiX displacements and compliance,
    the equilibrium residual, reaction balance, the strain-energy
    identity, the vectorized kernel vs the production scalar kernel
    and (Case A) vs the full production sensitivity path.
    """

    p = np.asarray(design, dtype=float)
    node_ids = model.mesh.solid_node_ids

    # --- mesh regeneration (fixed UV, fixed topology) ---------------
    X_model = model.solid_coordinates(case.control_net(p))
    X_pipeline = np.stack([
        np.asarray(result.solid_mesh.points[int(node)], dtype=float)
        for node in node_ids
    ])
    node_ids_match = (
        set(int(n) for n in result.solid_mesh.points)
        == set(int(n) for n in node_ids)
    )
    mesh_mismatch = float(np.abs(X_model - X_pipeline).max())

    # --- model evaluation --------------------------------------------
    res = model.evaluate(p, products=True)
    J_model = res.compliance
    J_ccx = float(result.compliance)

    ccx_displacements = result.dat_results.get("U", "structure_nodes")
    U_ccx = np.stack([ccx_displacements[int(node)] for node in node_ids])
    U_model = res.full_displacements

    free_rows = np.ones(len(node_ids), dtype=bool)
    free_rows[np.unique(model.fixed_dofs // 3)] = False
    difference = np.abs(U_model - U_ccx)
    scale = float(np.abs(U_ccx).max())
    rms = float(np.sqrt(np.mean(np.sum(difference[free_rows] ** 2, axis=1))))
    rms_scale = float(np.sqrt(np.mean(np.sum(U_ccx[free_rows] ** 2, axis=1))))
    displacement_rms_relative = rms / rms_scale if rms_scale else 0.0
    displacement_max_relative = (
        float(difference.max() / scale) if scale else 0.0
    )

    # --- reactions -----------------------------------------------------
    reactions = model.reactions(p)
    fixed_rows = np.zeros(len(node_ids), dtype=bool)
    fixed_rows[np.unique(model.fixed_dofs // 3)] = True
    reaction_y = float(np.sum(reactions[fixed_rows, 1]))
    applied_y = float(np.sum(model.mesh.external_forces[:, 1]))

    # --- kernel cross-checks -------------------------------------------
    g_contraction = model.contraction_gradient(p)
    g_from_products = np.asarray(res.gradient, dtype=float)
    kernel_scale = max(
        float(np.linalg.norm(g_contraction)),
        float(np.linalg.norm(g_from_products)),
        1e-300,
    )
    products_vs_contraction = float(
        np.linalg.norm(g_from_products - g_contraction) / kernel_scale
    )

    # Production scalar-loop reference implementation on identical
    # inputs (validates the vectorized kernel itself).
    g_reference, _ = compliance_gradient(
        res.node_coordinates,
        res.full_displacements,
        model.mesh.conn_rows,
        model.mesh.D,
        model.design_velocity(p),
        method="contraction",
    )
    reference_scale = max(
        float(np.linalg.norm(g_reference)), 1e-300
    )
    contraction_vs_reference = float(
        np.linalg.norm(g_contraction - g_reference) / reference_scale
    )

    production_check = None
    if production_gradient is not None:
        production_check = {
            "gradient": np.asarray(production_gradient).tolist(),
            "relative_difference": float(
                np.linalg.norm(
                    np.asarray(production_gradient) - g_contraction
                ) / reference_scale
            ),
            "note": (
                "production path uses CalculiX .dat displacements "
                "(~7 significant digits output precision)"
            ),
        }

    energy_identity_error = (
        abs(J_model - 2.0 * res.strain_energy) / abs(J_model)
        if J_model else float("inf")
    )

    return {
        "design": p.tolist(),
        "pipeline_run_dir": str(result.paths.output_dir),
        "mesh_node_ids_match": bool(node_ids_match),
        "mesh_regeneration_max_abs_diff_mm": mesh_mismatch,
        "compliance_model": J_model,
        "compliance_calculix": J_ccx,
        "compliance_relative_difference": (
            abs(J_model - J_ccx) / abs(J_ccx)
        ),
        "displacement_rms_relative": displacement_rms_relative,
        "displacement_max_relative": displacement_max_relative,
        "equilibrium_residual_relative": res.residual_relative,
        "reaction_y_sum": reaction_y,
        "applied_y_sum": applied_y,
        "reaction_balance_error": abs(reaction_y + applied_y),
        "strain_energy_identity_error": energy_identity_error,
        "gradient_contraction": g_contraction.tolist(),
        "gradient_from_products": g_from_products.tolist(),
        "gradient_products_vs_contraction_relative": (
            products_vs_contraction
        ),
        "gradient_vectorized_vs_production_kernel_relative": (
            contraction_vs_reference
        ),
        "production_sensitivity_check": production_check,
    }


def velocity_fd_check(
        model: FixedMeshCantilever,
        case,
        step: float) -> dict:
    """Design velocity vs central FD of regenerated coordinates."""

    p0 = np.zeros(case.n_design)
    dXdp = model.design_velocity(p0)
    worst = 0.0
    per_variable = []
    for ell in range(case.n_design):
        p_plus = p0.copy()
        p_minus = p0.copy()
        p_plus[ell] += step
        p_minus[ell] -= step
        X_plus = model.solid_coordinates(case.control_net(p_plus))
        X_minus = model.solid_coordinates(case.control_net(p_minus))
        fd = (X_plus - X_minus) / (2.0 * step)
        error = float(np.abs(fd - dXdp[:, :, ell]).max())
        scale = max(float(np.abs(dXdp[:, :, ell]).max()), 1e-14)
        per_variable.append({
            "variable": case.design_labels[ell],
            "max_abs_error_mm": error,
            "relative_error": error / scale,
        })
        worst = max(worst, error)
    return {
        "step_mm": step,
        "max_abs_error_mm": worst,
        "per_variable": per_variable,
    }


def run_setup(
        exp_config: dict,
        scenario_config: dict,
        random_designs: dict[str, np.ndarray]) -> dict:
    """Setup stage: configuration checks + pipeline/model consistency."""

    print("\n" + "=" * 70)
    print("SETUP - configuration verification and CalculiX consistency")
    print("=" * 70)

    started = time.perf_counter()

    checks = verify_configuration(scenario_config)
    design_data = load_control_net_design_data(
        resolve_run_paths(CANTILEVER_CONFIG).control_points_csv
    )
    checks.extend(verify_net_against_spec(design_data))

    case_a = load_case("A", scenario_config,
                       resolve_run_paths(CANTILEVER_CONFIG).control_points_csv)
    case_b = load_case("B", scenario_config,
                       resolve_run_paths(CANTILEVER_CONFIG).control_points_csv)
    mapping_check = verify_case_a_uniform_height(case_a, scenario_config)

    for check in checks:
        status = "OK " if check["match"] else "DIFF"
        print(f"  [{status}] {check['item']}: doc {check['doc_spec']} / "
              f"repo {check['repo']}")
    print(f"  Case A uniform-height mapping: max error "
          f"{mapping_check['max_abs_error_mm']:.3e} mm "
          f"({'PASS' if mapping_check['uniform_height'] else 'FAIL'})")

    setup_config = exp_config.get("setup", {}) or {}
    checkpoints_a = [
        float(v) for v in
        setup_config.get("case_A_ccx_checkpoints", [-1.0, 1.0, 2.0])
    ]

    parameterization = load_production_parameterization(
        scenario_config, resolve_run_paths(CANTILEVER_CONFIG).control_points_csv
    )

    models: dict[str, FixedMeshCantilever] = {}
    checkpoints: list[dict] = []

    with gmsh_session(verbose=False):
        # Base pipeline run at the zero design (shared by both cases).
        paths = resolve_run_paths(CANTILEVER_CONFIG, "exp01_base")
        print(f"\n  pipeline base run (p = 0) -> {paths.output_dir}")
        base_result = evaluate_design(
            0.0, parameterization, scenario_config, paths
        )
        mesh = extract_mesh_data(base_result, scenario_config)
        models["A"] = FixedMeshCantilever(case_a, mesh, scenario_config)
        models["B"] = FixedMeshCantilever(case_b, mesh, scenario_config)

        print(f"  mesh: {len(mesh.solid_node_ids)} solid nodes, "
              f"{mesh.conn_rows.shape[0]} C3D6 wedges, "
              f"{mesh.fixed_dofs.size} fixed DOFs "
              f"({models['A'].n_free} free)")

        for case_name, case in (("A", case_a), ("B", case_b)):
            production = None
            if case_name == "A":
                production = analytical_compliance_gradient(
                    base_result, parameterization, scenario_config
                ).gradient
            checkpoints.append({
                "case": case_name,
                "label": f"case {case_name} initial (base run, p = 0)",
                **verify_against_pipeline(
                    models[case_name], case, np.zeros(case.n_design),
                    base_result, scenario_config,
                    production_gradient=production,
                ),
            })

        # Case A scalar checkpoint designs (production parameterization).
        for p in checkpoints_a:
            paths = resolve_run_paths(
                CANTILEVER_CONFIG, f"exp01_A_p{p:+.3f}"
            )
            print(f"  pipeline run (case A, p = {p:+g}) -> {paths.output_dir}")
            result = evaluate_design(p, parameterization, scenario_config, paths)
            production = analytical_compliance_gradient(
                result, parameterization, scenario_config
            ).gradient
            checkpoints.append({
                "case": "A",
                "label": f"case A checkpoint p = {p:+g}",
                **verify_against_pipeline(
                    models["A"], case_a, np.array([p]), result,
                    scenario_config, production_gradient=production,
                ),
            })

        # Case A random interior design.
        random_a = np.asarray(random_designs["A"], dtype=float).reshape(1)
        paths = resolve_run_paths(
            CANTILEVER_CONFIG, f"exp01_A_p{random_a[0]:+.3f}"
        )
        print(f"  pipeline run (case A, random p = {random_a[0]:+.4f})")
        result = evaluate_design(
            float(random_a[0]), parameterization, scenario_config, paths
        )
        production = analytical_compliance_gradient(
            result, parameterization, scenario_config
        ).gradient
        checkpoints.append({
            "case": "A",
            "label": "case A random interior",
            **verify_against_pipeline(
                models["A"], case_a, random_a, result, scenario_config,
                production_gradient=production,
            ),
        })

        # Case B checkpoint designs (frozen-net parameterization shim).
        b_checkpoints = {
            "perturbed_alternating": np.asarray(
                random_designs["B_alternating"], dtype=float
            ),
            "perturbed_graded": np.asarray(
                random_designs["B_graded"], dtype=float
            ),
            "random_interior": np.asarray(
                random_designs["B_random"], dtype=float
            ),
        }
        for label, design in b_checkpoints.items():
            paths = resolve_run_paths(CANTILEVER_CONFIG, f"exp01_B_{label}")
            print(f"  pipeline run (case B, {label}) -> {paths.output_dir}")
            frozen = FrozenNetParameterization(case_b, design)
            result = evaluate_design(0.0, frozen, scenario_config, paths)
            checkpoints.append({
                "case": "B",
                "label": f"case B {label}",
                **verify_against_pipeline(
                    models["B"], case_b, design, result, scenario_config,
                ),
            })

    # Design velocity finite differences (no pipeline needed).
    velocity_checks = {}
    for case_name, case in (("A", case_a), ("B", case_b)):
        velocity_checks[case_name] = velocity_fd_check(
            models[case_name], case,
            float(setup_config.get("velocity_fd_step", 1e-4)),
        )
        worst = velocity_checks[case_name]["max_abs_error_mm"]
        print(f"  design velocity FD check (case {case_name}): "
              f"max error {worst:.3e} mm")

    setup_data = {
        "environment": environment_info(),
        "configuration_checks": checks,
        "configuration_all_match": all(c["match"] for c in checks),
        "case_a_mapping": mapping_check,
        "mesh": {
            "solid_nodes": int(len(mesh.solid_node_ids)),
            "wedges": int(mesh.conn_rows.shape[0]),
            "fixed_dofs": int(mesh.fixed_dofs.size),
            "free_dofs": int(models["A"].n_free),
            "surface_nodes": int(len(mesh.surface_node_tags)),
            "triangles": int(mesh.triangle_rows.shape[0]),
            "uv_mismatch_mm": float(base_result.uv_max_mismatch),
        },
        "checkpoints": checkpoints,
        "velocity_checks": velocity_checks,
        "seconds": time.perf_counter() - started,
    }
    save_json("setup_verification.json", jsonable(setup_data))

    print(f"\n  setup completed in {setup_data['seconds']:.1f} s")

    return {
        "setup": setup_data,
        "mesh": mesh,
        "models": models,
        "cases": {"A": case_a, "B": case_b},
    }


# ---------------------------------------------------------------------------
# Part A
# ---------------------------------------------------------------------------

def run_part_a(
        case, model, designs, exp_config) -> dict:
    print("\n" + "-" * 70)
    print(f"PART A (case {case.name}) - analytical gradient vs central FD")
    print("-" * 70)

    started = time.perf_counter()
    fd_steps = [float(h) for h in exp_config["part_a"]["fd_steps"]]
    results = verify_gradient(case, model, designs, fd_steps)
    results["seconds"] = time.perf_counter() - started

    save_json(f"case{case.name}_gradient.json", jsonable(results))
    save_csv(f"case{case.name}_gradient.csv", gradient_csv_rows(results))

    for label, config in results["configs"].items():
        print(f"  {label}: best E_g = "
              f"{config['best']['relative_error']:.3e} at h = "
              f"{config['best']['h']:g} mm; "
              f"g vs -Q^T u: "
              f"{config['gradient_products_vs_contraction_relative_error']:.3e}"
        )
    print(f"  Part A (case {case.name}) completed in {results['seconds']:.1f} s")
    return results


# ---------------------------------------------------------------------------
# Part B
# ---------------------------------------------------------------------------

def run_part_b(
        case, model, designs, exp_config) -> dict:
    print("\n" + "-" * 70)
    print(f"PART B (case {case.name}) - approximate vs FD Hessian")
    print("-" * 70)

    started = time.perf_counter()
    steps = [float(h) for h in exp_config["part_b"]["fd_steps"]]

    results = {
        "case": case.name,
        "fd_steps": steps,
        "configs": {},
    }
    arrays: dict[str, np.ndarray] = {}
    eigen_rows: list[dict] = []

    for label, p in designs.items():
        p = np.asarray(p, dtype=float)
        hessian = approximate_hessian(case, model, p)
        H_approx = 0.5 * (hessian["H"] + hessian["H"].T)

        per_step = {}
        for h in steps:
            H_fd = fd_hessian(case, model, p, h)
            comparison = compare_hessians(H_approx, H_fd)
            per_step[f"{h:g}"] = {
                "relative_error": comparison["relative_error"],
                "absolute_error": comparison["absolute_error"],
                "fd_symmetry_error": comparison["fd_symmetry_error"],
                "H": H_fd,
                "comparison": comparison,
            }

        stability = stability_metrics(per_step)

        # Reference step: the FD step with the smallest symmetry error
        # (round-off noise breaks symmetry; truncation does not).  Ties
        # (e.g. the trivially symmetric 1x1 Case A matrix) are broken
        # toward the median step of the sweep.
        keys = list(per_step.keys())
        min_symmetry = min(
            per_step[key]["fd_symmetry_error"] for key in keys
        )
        tied = [
            key for key in keys
            if per_step[key]["fd_symmetry_error"] <= min_symmetry + 1e-12
        ]
        reference_key = tied[min(len(tied) // 2, len(tied) - 1)]
        comparison = per_step[reference_key]["comparison"]

        results["configs"][label] = {
            "p": p.tolist(),
            "compliance": hessian["compliance"],
            "KZ_solve_residual": hessian["solve_residual"],
            "hessian_symmetry_error": hessian["symmetry_error"],
            "reference_step": float(reference_key),
            "per_step": {
                key: {
                    "relative_error": entry["relative_error"],
                    "fd_symmetry_error": entry["fd_symmetry_error"],
                }
                for key, entry in per_step.items()
            },
            "stability": stability,
            "comparison": {
                key: value for key, value in comparison.items()
                if key != "R"
            },
        }
        if case.name == "A":
            # Beam-theory reference curvature of the tied height
            # parameterization: J ~ C/h^3 -> H = 48 J/h^2.
            p_scalar = float(p[0])
            height = 20.0 + 2.0 * p_scalar
            results["configs"][label]["beam_theory_hessian"] = (
                48.0 * hessian["compliance"] / height ** 2
            )
        arrays[f"H_approx_{label}"] = H_approx
        arrays[f"H_fd_{label}"] = per_step[reference_key]["H"]
        arrays[f"R_{label}"] = comparison["R"]
        eigen_rows.extend(
            hessian_csv_rows(case.name, label, comparison, reference_key)
        )
        print(f"  {label}: E_H = {comparison['relative_error']:.3e} "
              f"(h = {reference_key}), FD symmetry "
              f"{comparison['fd_symmetry_error']:.3e}, "
              f"KZ residual {hessian['solve_residual']:.3e}")

    save_npz(f"case{case.name}_hessians.npz", **arrays)
    results["seconds"] = time.perf_counter() - started
    save_json(f"case{case.name}_hessian.json", jsonable(results))
    save_csv(f"case{case.name}_hessian_eigenvalues.csv", eigen_rows)

    print(f"  Part B (case {case.name}) completed in {results['seconds']:.1f} s")
    return results


# ---------------------------------------------------------------------------
# Part C
# ---------------------------------------------------------------------------

def run_part_c(
        case, model, designs, exp_config) -> dict:
    print("\n" + "-" * 70)
    print(f"PART C (case {case.name}) - regularized update matrix properties")
    print("-" * 70)

    started = time.perf_counter()
    part_c = exp_config.get("part_c", {}) or {}
    beta_values = [float(b) for b in part_c.get(
        "beta_values", [1e-8, 1e-6, 1e-4, 1e-2, 1.0])]

    results = {"case": case.name, "beta_values": beta_values, "configs": {}}
    rows: list[dict] = []

    for label, p in designs.items():
        p = np.asarray(p, dtype=float)
        hessian = approximate_hessian(case, model, p)
        H = 0.5 * (hessian["H"] + hessian["H"].T)

        K = model.stiffness(p)
        structural = structural_matrix_properties(K)

        systems = [
            regularized_system(H, beta) for beta in beta_values
        ]
        rows.extend(matrix_property_rows(case.name, label, systems))

        results["configs"][label] = {
            "p": p.tolist(),
            "structural": structural,
            "systems": [
                {key: value for key, value in system.items() if key != "A"}
                for system in systems
            ],
        }
        baseline = next(
            s for s in systems
            if abs(s["beta"] - float(part_c.get("baseline_beta", 1e-4))) < 1e-18
        )
        print(f"  {label}: kappa(A) = {baseline['condition_number']:.3e} at "
              f"beta = {baseline['beta']:g}; lambda_min = "
              f"{baseline['lambda_min']:.3e}; Cholesky "
              f"{'OK' if baseline['cholesky_ok'] else 'FAILED'}")
        print(f"    K: symmetry {structural['symmetry_error']:.2e}, "
              f"lambda_min {structural['lambda_min']}, "
              f"lambda_max {structural['lambda_max']}")

    results["seconds"] = time.perf_counter() - started
    save_json(f"case{case.name}_matrix_properties.json", jsonable(results))
    save_csv(f"case{case.name}_matrix_properties.csv", rows)
    print(f"  Part C (case {case.name}) completed in {results['seconds']:.1f} s")
    return results


# ---------------------------------------------------------------------------
# Parts D and E
# ---------------------------------------------------------------------------

def run_part_d_e(
        case, model, designs, exp_config) -> dict:
    print("\n" + "-" * 70)
    print(f"PARTS D+E (case {case.name}) - direct / CG / matrix-free solvers")
    print("-" * 70)

    started = time.perf_counter()
    part_c = exp_config.get("part_c", {}) or {}
    part_d = exp_config.get("part_d", {}) or {}
    part_e = exp_config.get("part_e", {}) or {}

    beta = float(part_c.get("baseline_beta", 1e-4))
    beta_values = [float(b) for b in part_c.get(
        "beta_values", [1e-8, 1e-6, 1e-4, 1e-2, 1.0])]
    tolerances = [float(t) for t in part_d.get(
        "cg_tolerances", [1e-4, 1e-6, 1e-8, 1e-10])]
    baseline_tolerance = float(part_d.get("baseline_tolerance", 1e-8))

    results = {
        "case": case.name,
        "beta": beta,
        "beta_values": beta_values,
        "tolerances": tolerances,
        "baseline_tolerance": baseline_tolerance,
        "configs": {},
    }
    table_rows: list[dict] = []

    for label, p in designs.items():
        p = np.asarray(p, dtype=float)

        # Doc section 14: the required results table is repeated for
        # every design and every regularization.
        for beta_value in beta_values:
            system = build_system(case, model, p, beta_value)
            A = system["A"]
            b = system["b"]
            direct = solve_direct_cholesky(A, b)
            explicit_runs = explicit_cg_runs(A, b, direct["x"], tolerances)
            matrix_free_runs = matrix_free_cg_runs(
                A, b, direct["x"], system["Q"],
                model.factorization(p).solve,
                system["lambda"], tolerances,
            )
            table_rows.extend(solver_table_rows(
                case.name, label, beta_value, direct, explicit_runs,
                matrix_free_runs,
            ))

        # Detailed verification at the baseline regularization.
        system = build_system(case, model, p, beta)
        A = system["A"]
        b = system["b"]

        direct = solve_direct_cholesky(A, b)
        x_direct = direct["x"]

        explicit_runs = explicit_cg_runs(A, b, x_direct, tolerances)
        matrix_free_runs = matrix_free_cg_runs(
            A, b, x_direct, system["Q"], model.factorization(p).solve,
            system["lambda"], tolerances,
        )
        equivalence = matrix_free_equivalence(
            A, system["Q"], model.factorization(p).solve,
            system["lambda"],
            int(part_e.get("matvec_check_vectors", 12)),
            int(exp_config.get("experiment", {}).get("seed", 42)),
        )

        # Theoretical bound attached to the baseline-tolerance history.
        eigenvalues = np.linalg.eigvalsh(A)
        kappa = float(eigenvalues[-1] / eigenvalues[0])
        baseline_run = next(
            run for run in explicit_runs
            if abs(run["tolerance"] - baseline_tolerance) < 1e-24
        )
        baseline_run["condition_number"] = kappa
        baseline_run["theoretical_bound"] = [
            theoretical_bound(kappa, m)
            for m in range(len(baseline_run["energy_norm_history"]))
        ]

        results["configs"][label] = {
            "p": p.tolist(),
            "compliance": system["compliance"],
            "lambda": system["lambda"],
            "hessian_scale": system["scale"],
            "KZ_solve_residual": system["solve_residual"],
            "direct": {
                "factorization_seconds": direct["factorization_seconds"],
                "solve_seconds": direct["solve_seconds"],
                "true_relative_residual": direct["true_relative_residual"],
                "dp": x_direct.tolist(),
            },
            "condition_number": kappa,
            "explicit_runs": explicit_runs,
            "matrix_free_runs": matrix_free_runs,
            "matrix_free_equivalence": equivalence,
        }
        print(f"  {label}: kappa = {kappa:.3e}; matvec equivalence max "
              f"{equivalence['max_error']:.3e}; direct residual "
              f"{direct['true_relative_residual']:.3e}")
        for run in explicit_runs:
            print(f"    CG explicit tau={run['tolerance']:g}: "
                  f"{run['iterations']} iters, true residual "
                  f"{run['true_relative_residual']:.2e}, error "
                  f"{run['relative_solution_error']:.2e}, "
                  f"converged={run['converged']}")
        for run in matrix_free_runs:
            print(f"    CG matrix-free tau={run['tolerance']:g}: "
                  f"{run['iterations']} iters, true residual "
                  f"{run['true_relative_residual']:.2e}, error "
                  f"{run['relative_solution_error']:.2e}, "
                  f"converged={run['converged']}")

    # Fair timing benchmark at the initial design (doc section 16).
    timing = timing_benchmark(
        case, model, designs["initial"], beta, baseline_tolerance,
        int(part_e.get("timing_warmup", 2)),
        int(part_e.get("timing_repeats", 7)),
        int(exp_config.get("experiment", {}).get("seed", 42)),
    )
    results["timing"] = timing
    print(f"  timing (initial design, beta = {beta:g}, tau = "
          f"{baseline_tolerance:g}): direct "
          f"{timing['direct_total_timing']['median_seconds']:.4f} s, "
          f"explicit CG {timing['explicit_cg_timing']['median_seconds']:.4f} s "
          f"({timing['explicit_cg_iterations']} iters), matrix-free CG "
          f"{timing['matrix_free_timing']['median_seconds']:.4f} s "
          f"({timing['matrix_free_iterations']} iters)")

    # Raw arrays (doc section 22).
    initial_system = build_system(case, model, designs["initial"], beta)
    direct_initial = solve_direct_cholesky(
        initial_system["A"], initial_system["b"]
    )
    save_npz(
        f"case{case.name}_solver_system.npz",
        A=initial_system["A"],
        b=initial_system["b"],
        Q=initial_system["Q"],
        dp_direct=direct_initial["x"],
        gradient=initial_system["gradient"],
    )

    results["seconds"] = time.perf_counter() - started
    save_csv(f"case{case.name}_solver_comparison.csv", table_rows)
    save_json(f"case{case.name}_solvers.json", jsonable(results))
    print(f"  Parts D+E (case {case.name}) completed in "
          f"{results['seconds']:.1f} s")
    return results


# ---------------------------------------------------------------------------
# Part F
# ---------------------------------------------------------------------------

def run_part_f(
        case, model, exp_config, designs) -> dict:
    print("\n" + "-" * 70)
    print(f"PART F (case {case.name}) - optimization comparison")
    print("-" * 70)

    started = time.perf_counter()
    options = OptimizationOptions.from_experiment_config(exp_config)

    records = {}
    for method in RUN_METHODS:
        # Fresh model per run: identical mesh (shared MeshData) but an
        # empty evaluation cache, so every run pays its own FEA cost
        # and its counters/runtime reflect only its own work.
        run_model = FixedMeshCantilever(case, model.mesh, model.config)
        record = run_optimization(run_model, case, method, options)
        records[method] = record
        print(f"  {METHOD_TITLES[method]}: {record.status}; "
              f"J: {record.initial_objective:.6f} -> "
              f"{record.final_objective:.6f} N.mm; "
              f"{len(record.iterations)} iterations, "
              f"{record.total_seconds:.1f} s, "
              f"pg_rel {record.final_pg_relative:.3e}")

    results = {
        "case": case.name,
        "options": {
            "beta": options.beta,
            "cg_tolerance": options.cg_tolerance,
            "max_iterations": options.max_iterations,
            "armijo_c1": options.armijo_c1,
            "max_backtrack_trials": options.max_backtrack_trials,
            "pg_relative_tolerance": options.pg_relative_tolerance,
            "pg_absolute_tolerance": options.pg_absolute_tolerance,
            "projected_gradient_gamma": options.projected_gradient_gamma,
            "newton_initial_step": options.newton_initial_step,
            "pgd_initial_step_rule": options.pgd_initial_step_rule,
        },
        "records": {
            method: {
                "method": METHOD_TITLES[record.method],
                "status": record.status,
                "converged": record.converged,
                "initial_objective": record.initial_objective,
                "final_objective": record.final_objective,
                "final_p": record.final_p.tolist(),
                "iterations": record.iterations,
                "total_seconds": record.total_seconds,
                "model_stats": record.model_stats,
                "fallback_events": record.fallback_events,
                "rejected_trials": record.rejected_trials,
                "accepted_steps": record.accepted_steps,
                "final_pg_norm": record.final_pg_norm,
                "final_pg_relative": record.final_pg_relative,
            }
            for method, record in records.items()
        },
    }

    # Scalar sweep and beam-theory comparison (doc section 2.1/21).
    if case.name == "A":
        part_f = exp_config.get("part_f", {}) or {}
        sweep_model = FixedMeshCantilever(case, model.mesh, model.config)
        sweep = scalar_sweep(
            sweep_model, case, int(part_f.get("scalar_sweep_points", 21))
        )
        results["scalar_sweep"] = sweep
        best = min(sweep, key=lambda row: row["compliance"])
        results["scalar_sweep_summary"] = {
            "best_p": best["p"],
            "best_compliance": best["compliance"],
            "beam_theory_optimum_p": 2.0,
            "beam_theory_optimum_compliance": beam_reference(2.0)["compliance"],
        }
        save_csv(
            f"case{case.name}_sweep.csv",
            [{"p": row["p"], "compliance": row["compliance"],
              "strain_energy": row["strain_energy"],
              "compliance_eb": beam_reference(row["p"])["compliance"]}
             for row in sweep],
        )
        print(f"  scalar sweep: best p = {best['p']:+.4f} mm "
              f"(J = {best['compliance']:.6f} N.mm); "
              f"discrete optimum vs p* = +2: "
              f"{abs(best['p'] - 2.0):.2e} mm")

    # Acceptance checks from testing/cantilever_optimization.md section 7.
    results["acceptance_checks"] = acceptance_checks(
        case, FixedMeshCantilever(case, model.mesh, model.config),
        records, results,
    )
    for check in results["acceptance_checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        print(f"  [{status}] {check['description']}")

    results["seconds"] = time.perf_counter() - started
    save_json(f"case{case.name}_optimization.json", jsonable(results))
    print(f"  Part F (case {case.name}) completed in {results['seconds']:.1f} s")
    return results


def acceptance_checks(case, model, records, results) -> list[dict]:
    """Checks from testing/cantilever_optimization.md (section 7)."""

    checks = []
    lower, upper = case.bounds

    for method, record in records.items():
        p = np.asarray(record.final_p)
        within = bool(np.all(p >= lower - 1e-12) and np.all(p <= upper + 1e-12))
        checks.append({
            "description": (
                f"[{method}] final design within control point bounds"
            ),
            "passed": within,
            "value": {
                "min": float(p.min()), "max": float(p.max()),
            },
        })

        final = model.evaluate(p, derivatives=False)
        energy_error = (
            abs(final.compliance - 2.0 * final.strain_energy)
            / final.compliance
        )
        checks.append({
            "description": (
                f"[{method}] compliance equals twice the strain energy"
            ),
            "passed": energy_error < 1e-8,
            "value": energy_error,
        })

        reactions = model.reactions(p)
        fixed_rows = np.zeros(len(model.mesh.solid_node_ids), dtype=bool)
        fixed_rows[np.unique(model.fixed_dofs // 3)] = True
        reaction_y = float(np.sum(reactions[fixed_rows, 1]))
        checks.append({
            "description": (
                f"[{method}] vertical reaction balances the applied load"
            ),
            "passed": abs(reaction_y - 5.0) <= 1e-6,
            "value": reaction_y,
        })

    if case.name == "A":
        reference = results.get("scalar_sweep_summary")
        if reference:
            for method, record in records.items():
                p_star = float(record.final_p[0])
                checks.append({
                    "description": (
                        f"[{method}] optimum within 0.001 mm of +2 mm"
                    ),
                    "passed": abs(p_star - 2.0) <= 1e-3,
                    "value": p_star,
                })
                improvement = (
                    1.0 - record.final_objective / record.initial_objective
                ) * 100.0
                checks.append({
                    "description": (
                        f"[{method}] compliance improvement ~42%"
                    ),
                    "passed": 40.0 <= improvement <= 44.0,
                    "value": improvement,
                })
    return checks


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def write_summary(setup_data, part_results, exp_config) -> None:
    """Write results/summary.md (implementation in report.py)."""

    from report import write_summary as _write_summary

    _write_summary(setup_data, part_results, exp_config)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def load_saved_results(case_names: list[str]) -> tuple[dict, dict]:
    """Load setup data and per-case part results from results/data.

    Used by the ``report`` stage so the summary can be regenerated
    without re-running the experiment.
    """

    setup_data = load_json("setup_verification.json")
    part_map = {
        "A": "gradient",
        "B": "hessian",
        "C": "matrix_properties",
        "D_E": "solvers",
        "F": "optimization",
    }
    part_results = {}
    for case_name in case_names:
        case_results = {}
        for key, stem in part_map.items():
            path = DATA_DIR / f"case{case_name}_{stem}.json"
            if path.exists():
                case_results[key] = load_json(f"case{case_name}_{stem}.json")
        part_results[case_name] = case_results
    return setup_data, part_results


def run_experiment(case_names: list[str], stages: list[str]) -> None:
    exp_config = common.load_experiment_config()
    scenario_config = load_config(CANTILEVER_CONFIG)
    seed = int(exp_config.get("experiment", {}).get("seed", 42))
    rng = np.random.default_rng(seed)
    setup_config = exp_config.get("setup", {}) or {}
    lo, hi = (float(v) for v in
              setup_config.get("random_interior_bounds", [-1.5, 1.5]))

    # Pre-draw the random designs so every stage selection reproduces
    # the same designs (rng consumed in a fixed order).
    random_designs = {
        "A": np.array([rng.uniform(lo, hi)]),
        "B_alternating": None,
        "B_graded": None,
        "B_random": rng.uniform(lo, hi, 8),
    }
    checkpoints = setup_config.get("case_B_checkpoints", {}) or {}
    random_designs["B_alternating"] = np.asarray(
        checkpoints.get("alternating", [0.5, -0.5] * 4), dtype=float
    )
    random_designs["B_graded"] = np.asarray(
        checkpoints.get("graded", [0.8, 0.6, 0.4, 0.2, -0.2, -0.4, -0.6, -0.8]),
        dtype=float,
    )

    started_all = time.perf_counter()

    state = {}
    needs_models = any(s in stages for s in ("A", "B", "C", "D", "E", "F"))
    if "setup" in stages or needs_models:
        state = run_setup(exp_config, scenario_config, random_designs)
        setup_data = state["setup"]
    else:
        setup_data = load_json("setup_verification.json")

    part_results: dict[str, dict] = {}
    if needs_models:
        for case_name in case_names:
            case = state["cases"][case_name]
            model = state["models"][case_name]
            random_design = random_designs[
                "B_random" if case_name == "B" else case_name
            ]
            designs = configuration_designs(case, exp_config, random_design)
            case_results = {}

            if "A" in stages:
                case_results["A"] = run_part_a(
                    case, model, designs, exp_config
                )
            if "B" in stages:
                case_results["B"] = run_part_b(
                    case, model, designs, exp_config
                )
            if "C" in stages:
                case_results["C"] = run_part_c(
                    case, model, designs, exp_config
                )
            if "D" in stages or "E" in stages:
                case_results["D_E"] = run_part_d_e(
                    case, model, designs, exp_config
                )
            if "F" in stages:
                case_results["F"] = run_part_f(
                    case, model, exp_config, designs
                )

            part_results[case_name] = case_results

    if "report" in stages:
        if not part_results:
            setup_data, part_results = load_saved_results(case_names)
        write_summary(setup_data, part_results, exp_config)

    print(f"\nTotal experiment time: {time.perf_counter() - started_all:.1f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", default="all", choices=("all", "A", "B"),
        help="test case(s) to run (default: all)",
    )
    parser.add_argument(
        "--stage", default="all",
        help=(
            "comma-separated stages from "
            f"{','.join(STAGES)} (default: all)"
        ),
    )
    args = parser.parse_args()

    case_names = list(CASES) if args.case == "all" else [args.case]
    stages = list(STAGES) if args.stage == "all" else [
        stage.strip() for stage in args.stage.split(",")
    ]
    invalid = [stage for stage in stages if stage not in STAGES]
    if invalid:
        raise SystemExit(f"Unknown stages: {invalid}")

    common.ensure_result_dirs()
    run_experiment(case_names, stages)


if __name__ == "__main__":
    main()
