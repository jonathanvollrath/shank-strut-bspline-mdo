"""Cantilever verification driver.

Runs the pipeline end-to-end on the B-spline cantilever of
``testing/cantilever_optimization.md`` and checks the results against
the analytical Euler-Bernoulli reference and the executed benchmark
numbers documented there.

Modes:

- default / ``--p P``      single design evaluation and acceptance report
- ``--sweep A:B:S``        parameter sweep (default -2:2:0.5)
- ``--fd-check``           central finite-difference gradient check at ``--p``
- ``--grad-check``         analytical stiffness sensitivity validation at
                           ``--p``: C3D6 compliance gradient vs finite
                           differences of full CalculiX runs, node design
                           velocity vs mesh FD, strain-energy identity and
                           an independent sparse equilibrium check
- ``--optimize``           bounded L-BFGS-B optimization
                           (``--gradient analytical`` by default, the
                           md section 5/7 optimization method)
- ``--visualize``          additionally show the deformed shape (single mode)

Usage::

    python testing/run_cantilever.py --p 0
    python testing/run_cantilever.py --sweep=-2:2:0.5
    python testing/run_cantilever.py --fd-check
    python testing/run_cantilever.py --grad-check
    python testing/run_cantilever.py --optimize
    python testing/run_cantilever.py --optimize --gradient fd
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.geometry.parametrization import load_parameterization  # noqa: E402
from src.pipeline import DesignResult, evaluate_design, gmsh_session  # noqa: E402
from src.settings import CONFIG_PATH, load_config, resolve_run_paths  # noqa: E402

CANTILEVER_CONFIG = (
    PROJECT_ROOT / "config" / "cantilever.yaml"
)

# Physical reference of testing/cantilever_optimization.md section 1.
L = 300.0        # mm
H0 = 20.0        # mm, initial vertical depth
THICKNESS = 2.0  # mm
E_MODULUS = 70000.0  # MPa
FORCE = 5.0      # N

# Executed benchmark results (independent 2D CST solver, main 180x12
# mesh), testing/cantilever_optimization.md section 6.
BENCHMARK = {
    0.0: {"compliance": 2.359090307, "tip_uy": -0.471818061},
    2.0: {"compliance": 1.370318204, "tip_uy": -0.274063641},
    "dC_dp_at_0": -0.702625485,           # exact discrete derivative
    "dC_dp_fd_at_0": -0.702625318101,     # central FD, step 1e-3
    "compliance_reduction_pct": 41.91328,
    # md section 6 optimizer history (exact gradient, C/C0 objective).
    "optimizer_history": [
        {"p": 0.0, "compliance": 2.359090307},
        {"p": 0.297837, "compliance": 2.161617756},
        {"p": 2.0, "compliance": 1.370318204},
    ],
}


def beam_reference(p: float) -> dict:
    """Euler-Bernoulli cantilever reference values (md section 3)."""

    h = H0 + 2.0 * p
    inertia = THICKNESS * h ** 3 / 12.0
    tip_uy = -FORCE * L ** 3 / (3.0 * E_MODULUS * inertia)
    # C = f.u = (-F)(-F L^3 / (3 E I)) = F^2 L^3 / (3 E I)
    compliance = FORCE ** 2 * L ** 3 / (3.0 * E_MODULUS * inertia)
    dC_dp = -6.0 * compliance / h
    volume = L * h * THICKNESS
    return {
        "h": h,
        "inertia": inertia,
        "tip_uy": tip_uy,
        "compliance": compliance,
        "dC_dp": dC_dp,
        "volume": volume,
    }


def tip_uy(result: DesignResult) -> float:
    """Mean vertical displacement of the loaded (tip) nodes."""

    displacements = list(result.loaded_displacements.values())
    return float(np.mean([u[1] for u in displacements]))


def run_name_for(p: float, prefix: str = "") -> str:
    return f"{prefix}p{p:+.3f}"


def evaluate(
        p: float,
        parameterization,
        config: dict,
        prefix: str = "") -> DesignResult:
    paths = resolve_run_paths(CANTILEVER_CONFIG, run_name_for(p, prefix))
    print(f"\n=== Evaluating p = {p:+.6g} mm -> {paths.output_dir} ===")
    return evaluate_design(p, parameterization, config, paths)


def print_single_report(result: DesignResult) -> dict:
    stats = result.mesh_stats
    reference = beam_reference(result.p)

    uy = tip_uy(result)
    compliance = result.compliance

    reaction_y = (
        result.reaction_sums.get("root", (0.0, 0.0, 0.0))[1]
        if result.reaction_sums else 0.0
    )

    print("\n--- Mesh ---")
    print(f"  surface nodes: {stats.surface_nodes} (expected {stats.expected_nodes})")
    print(f"  triangles:     {stats.triangles} (expected {stats.expected_triangles})")
    print(f"  wedge nodes:   {stats.wedge_nodes}")
    print(f"  C3D6 wedges:   {stats.wedges}")
    print(f"  volume:        {stats.volume:.6g} mm^3 (EB: {reference['volume']:.6g})")
    print(f"  UV vs Python surface max mismatch: {result.uv_max_mismatch:.3e} mm")

    print("\n--- Solver ---")
    print(f"  job: {result.solver_run.job_name} in {result.solver_run.job_dir}")

    print("\n--- Results ---")
    for node, u in sorted(result.loaded_displacements.items()):
        print(f"  U(tip node {node}): [{u[0]:+.6e}, {u[1]:+.6e}, {u[2]:+.6e}] mm")
    print(f"  tip U2 (mean of loaded nodes): {uy:+.9f} mm")
    print(f"  compliance C = f.u:            {compliance:.9f} N.mm")
    print(f"  root reaction sum (y):         {reaction_y:+.6f} N")

    print("\n--- Reference comparison ---")
    print(f"  {'quantity':<28}{'pipeline':>16}{'EB theory':>16}{'rel. diff':>12}")
    for label, value, ref in (
        ("tip U2 [mm]", uy, reference["tip_uy"]),
        ("compliance [N.mm]", compliance, reference["compliance"]),
        ("volume [mm^3]", stats.volume, reference["volume"]),
    ):
        rel = (value - ref) / ref if ref else float("nan")
        print(f"  {label:<28}{value:>16.6f}{ref:>16.6f}{rel:>12.2%}")

    benchmark = BENCHMARK.get(round(result.p, 6))
    if benchmark:
        print("\n--- Benchmark comparison (md section 6, 2D CST) ---")
        rel_c = (compliance - benchmark["compliance"]) / benchmark["compliance"]
        rel_u = (uy - benchmark["tip_uy"]) / benchmark["tip_uy"]
        print(f"  compliance: {compliance:.6f} vs {benchmark['compliance']:.6f} ({rel_c:+.2%})")
        print(f"  tip U2:     {uy:.6f} vs {benchmark['tip_uy']:.6f} ({rel_u:+.2%})")

    print("\n--- Acceptance checks (md section 7) ---")
    checks = [
        ("mesh node/element counts match the 180x12 reference",
         stats.expected_nodes is not None
         and stats.surface_nodes == stats.expected_nodes
         and stats.triangles == stats.expected_triangles),
        ("root vertical reaction balances the load (+5 N)",
         abs(reaction_y - FORCE) <= 1e-4),
        ("tip U2 within 5% of Euler-Bernoulli",
         abs(uy - reference["tip_uy"]) <= 0.05 * abs(reference["tip_uy"])),
        ("compliance within 5% of Euler-Bernoulli",
         abs(compliance - reference["compliance"])
         <= 0.05 * abs(reference["compliance"])),
        ("volume matches L*h*t exactly (flat wedge mesh)",
         abs(stats.volume - reference["volume"]) <= 1e-6 * reference["volume"]),
    ]
    all_ok = True
    for description, passed in checks:
        status = "PASS" if passed else "FAIL"
        all_ok = all_ok and passed
        print(f"  [{status}] {description}")

    return {
        "p": result.p,
        "tip_uy": uy,
        "compliance": compliance,
        "reaction_y": reaction_y,
        "volume": stats.volume,
        "mesh": {
            "surface_nodes": stats.surface_nodes,
            "triangles": stats.triangles,
            "wedge_nodes": stats.wedge_nodes,
            "wedges": stats.wedges,
        },
        "reference": reference,
        "checks": [
            {"description": description, "passed": bool(passed)}
            for description, passed in checks
        ],
        "all_checks_passed": all_ok,
    }


def run_single(args, parameterization, config):
    with gmsh_session(verbose=False):
        result = evaluate(args.p, parameterization, config)
        summary = print_single_report(result)
        _maybe_visualize(args, result)
    _write_summary("single", summary)


def run_sweep(args, parameterization, config):
    start, stop, step = (float(v) for v in args.sweep.split(":"))
    count = int(round((stop - start) / step)) + 1
    values = [start + k * step for k in range(count)]

    results = []
    with gmsh_session(verbose=False):
        for p in values:
            results.append(evaluate(p, parameterization, config))

    print("\n=== Parameter sweep ===")
    header = (
        f"  {'p [mm]':>8}{'h [mm]':>9}{'C [N.mm]':>15}"
        f"{'C/C0':>10}{'C_EB':>12}{'rel(C)':>10}"
    )
    print(header)
    rows = []
    for result in results:
        reference = beam_reference(result.p)
        rel = (result.compliance - reference["compliance"]) / reference["compliance"]
        rows.append({
            "p": result.p,
            "h": reference["h"],
            "compliance": result.compliance,
            "tip_uy": tip_uy(result),
            "compliance_eb": reference["compliance"],
            "rel_diff_vs_eb": rel,
        })

    # Baseline for C/C0 is the p = 0 design (fall back to the first
    # sweep point); the md benchmark reduction is p = 0 -> p = +2.
    baseline_row = next(
        (row for row in rows if row["p"] == 0.0), rows[0]
    )
    optimum_row = max(rows, key=lambda row: row["p"])
    baseline = baseline_row["compliance"]

    for row in rows:
        row["C_over_C0"] = row["compliance"] / baseline
        print(
            f"  {row['p']:>8.2f}{row['h']:>9.2f}"
            f"{row['compliance']:>15.9f}{row['C_over_C0']:>10.5f}"
            f"{row['compliance_eb']:>12.6f}{row['rel_diff_vs_eb']:>10.2%}"
        )

    monotone = all(
        rows[k + 1]["compliance"] <= rows[k]["compliance"] + 1e-12
        for k in range(len(rows) - 1)
    )
    print(f"\n  compliance monotone decreasing over the sweep: {monotone}")

    reduction = (
        1.0 - optimum_row["compliance"] / baseline_row["compliance"]
    ) * 100.0
    print(
        f"  compliance reduction p={baseline_row['p']:g} -> "
        f"p={optimum_row['p']:g}: {reduction:.5f}% "
        f"(benchmark: {BENCHMARK['compliance_reduction_pct']}%)"
    )

    _write_summary("sweep", {
        "rows": rows,
        "monotone_decreasing": monotone,
        "compliance_reduction_pct": reduction,
    })


def run_fd_check(args, parameterization, config):
    optimization = config.get("optimization", {}) or {}
    step = float(optimization.get("fd_step", 1.0e-3))
    p = args.p

    with gmsh_session(verbose=False):
        base = evaluate(p, parameterization, config)
        plus = evaluate(p + step, parameterization, config, prefix="fdp")
        minus = evaluate(p - step, parameterization, config, prefix="fdm")

    derivative = (plus.compliance - minus.compliance) / (2.0 * step)
    reference = beam_reference(p)

    print("\n=== Central finite-difference gradient check ===")
    print(f"  step h = {step:g} mm at p = {p:g}")
    print(f"  C(p-h) = {minus.compliance:.9f} N.mm")
    print(f"  C(p)   = {base.compliance:.9f} N.mm")
    print(f"  C(p+h) = {plus.compliance:.9f} N.mm")
    print(f"  dC/dp (central FD) = {derivative:+.9f} N")
    print(f"  dC/dp (EB theory)  = {reference['dC_dp']:+.9f} N")
    print(f"  dC/dp (benchmark, 2D CST) = {BENCHMARK['dC_dp_at_0']:+.9f} N")

    _write_summary("fd_check", {
        "p": p,
        "step": step,
        "compliance": {
            "minus": minus.compliance,
            "base": base.compliance,
            "plus": plus.compliance,
        },
        "dC_dp_fd": derivative,
        "dC_dp_eb": reference["dC_dp"],
    })


def run_grad_check(args, parameterization, config):
    """Analytical stiffness-sensitivity validation of one design.

    The md's verification method (section 5/section 6 "gradient
    verification"), lifted to the C3D6 pipeline: compare the exact
    discrete compliance derivative

        dC/dp = -sum_e q_e^T (dK_e/dp) q_e

    against a central finite difference of full CalculiX runs, plus
    node-level, energy and independent-equilibrium cross-checks from
    docs/analytical_stiffness_sensitivity_C3D6.md section 10.
    """

    from src.sensitivity.analysis import (
        analytical_compliance_gradient,
        independent_equilibrium,
    )

    optimization = config.get("optimization", {}) or {}
    step = float(optimization.get("fd_step", 1.0e-3))
    p = args.p

    with gmsh_session(verbose=False):
        base = evaluate(p, parameterization, config)
        plus = evaluate(p + step, parameterization, config, prefix="gdp")
        minus = evaluate(p - step, parameterization, config, prefix="gdm")

        gradient_result = analytical_compliance_gradient(
            base, parameterization, config
        )
        equilibrium = independent_equilibrium(
            base, parameterization, config
        )

    gradient = float(gradient_result.gradient[0])
    derivative_fd = (plus.compliance - minus.compliance) / (2.0 * step)
    relative_error = (
        abs(gradient - derivative_fd) / abs(derivative_fd)
        if derivative_fd != 0.0 else float("inf")
    )

    # Node-level check: central FD of the regenerated mesh coordinates
    # (fixed node tags) vs the analytical design velocity.
    data = gradient_result.data
    node_ids = data.node_ids
    if (
        set(plus.solid_mesh.points) != set(minus.solid_mesh.points)
        or set(node_ids.tolist()) != set(plus.solid_mesh.points)
    ):
        raise RuntimeError(
            "Mesh node tags are not identical across the perturbed "
            "designs; the finite-difference comparison of node "
            "coordinates requires a fixed mesh topology."
        )
    fd_velocity = np.stack([
        (
            np.asarray(plus.solid_mesh.points[int(n)], dtype=float)
            - np.asarray(minus.solid_mesh.points[int(n)], dtype=float)
        ) / (2.0 * step)
        for n in node_ids
    ])
    analytical_velocity = data.dXdp[:, :, 0]
    velocity_scale = max(
        float(np.abs(fd_velocity).max()), 1e-14
    )
    node_derivative_error = (
        float(np.abs(fd_velocity - analytical_velocity).max()) / velocity_scale
    )

    reference = beam_reference(p)

    print("\n=== Analytical stiffness-sensitivity gradient check ===")
    print(f"  design p = {p:g}, central-difference step h = {step:g} mm")
    print(f"  C(p-h) = {minus.compliance:.9f} N.mm")
    print(f"  C(p)   = {base.compliance:.9f} N.mm")
    print(f"  C(p+h) = {plus.compliance:.9f} N.mm")

    print("\n--- Compliance gradient ---")
    print(f"  dC/dp (analytical, dC = -q^T dK/dp q) = {gradient:+.9f} N")
    print(f"  dC/dp (central FD of ccx runs)       = {derivative_fd:+.9f} N")
    print(f"  relative error                       = {relative_error:.3e}")
    print(f"  dC/dp (benchmark exact, 2D CST)      = {BENCHMARK['dC_dp_at_0']:+.9f} N")
    print(f"  dC/dp (benchmark FD, 2D CST)         = {BENCHMARK['dC_dp_fd_at_0']:+.9f} N")
    print(f"  dC/dp (EB theory)                    = {reference['dC_dp']:+.9f} N")

    print("\n--- Design velocity (mesh node derivatives) ---")
    print(f"  max |FD mesh coords - V + z n_dot| / scale = {node_derivative_error:.3e}")
    print(f"  mesh extrusion vs analytic normal (max)   = {data.normal_mismatch:.3e}")

    print("\n--- Strain energy identity (J = 2 U_strain) ---")
    print(f"  J (f.u from ccx)      = {gradient_result.compliance:.9f} N.mm")
    print(f"  2 U_strain (kernel)   = {2.0 * gradient_result.strain_energy:.9f} N.mm")
    print(f"  relative error        = {gradient_result.energy_identity_error:.3e}")

    print("\n--- Independent sparse equilibrium vs CalculiX ---")
    print(f"  C (python sparse)     = {equilibrium.compliance_python:.9f} N.mm")
    print(f"  C (calculix)          = {equilibrium.compliance_calculix:.9f} N.mm")
    print(f"  relative error        = {equilibrium.compliance_relative_error:.3e}")
    print(
        f"  displacement: max |du| = {equilibrium.displacement_max_abs_diff:.3e} mm, "
        f"max rel = {equilibrium.displacement_max_relative:.3e}, "
        f"rms rel = {equilibrium.displacement_rms_relative:.3e}"
    )

    print("\n--- Acceptance checks ---")
    checks = [
        ("analytical gradient vs FD of ccx runs (< 1e-3 relative)",
         relative_error < 1e-3),
        ("node design velocity vs mesh FD (< 1e-6 relative)",
         node_derivative_error < 1e-6),
        ("strain energy identity J = 2U (< 1e-3 relative)",
         gradient_result.energy_identity_error < 1e-3),
        ("sparse equilibrium compliance vs ccx (< 1e-3 relative)",
         equilibrium.compliance_relative_error < 1e-3),
        ("sparse equilibrium displacements vs ccx (rms < 1e-3 relative)",
         equilibrium.displacement_rms_relative < 1e-3),
    ]
    all_ok = True
    for description, passed in checks:
        status = "PASS" if passed else "FAIL"
        all_ok = all_ok and passed
        print(f"  [{status}] {description}")

    _write_summary("grad_check", {
        "p": p,
        "step": step,
        "compliance": {
            "minus": minus.compliance,
            "base": base.compliance,
            "plus": plus.compliance,
        },
        "dC_dp_analytical": gradient,
        "dC_dp_fd": derivative_fd,
        "relative_error": relative_error,
        "node_derivative_error": node_derivative_error,
        "normal_mismatch": data.normal_mismatch,
        "strain_energy": gradient_result.strain_energy,
        "energy_identity_error": gradient_result.energy_identity_error,
        "equilibrium": {
            "compliance_python": equilibrium.compliance_python,
            "compliance_calculix": equilibrium.compliance_calculix,
            "compliance_relative_error": equilibrium.compliance_relative_error,
            "displacement_rms_relative": equilibrium.displacement_rms_relative,
        },
        "checks": [
            {"description": description, "passed": bool(passed)}
            for description, passed in checks
        ],
        "all_checks_passed": all_ok,
    })


def run_optimize(args, parameterization, config):
    from scipy.optimize import minimize

    optimization = config.get("optimization", {}) or {}
    bounds = parameterization.bounds
    x0 = float(optimization.get("initial", 0.0))
    fd_step = float(optimization.get("fd_step", 1.0e-3))
    gradient_method = args.gradient

    if gradient_method == "analytical":
        from src.sensitivity.analysis import (
            analytical_compliance_gradient,
        )

    evaluation_count = 0
    history: list[dict] = []
    cache: dict = {"p": None, "result": None}

    def record(p: float, compliance: float, kind: str) -> None:
        history.append({"p": p, "compliance": compliance, "kind": kind})

    def attach_gradient(p: float, value: float) -> None:
        for entry in reversed(history):
            if entry["p"] == p and entry["kind"] == "objective":
                entry["dC_dp"] = value
                return

    with gmsh_session(verbose=False):
        baseline = evaluate(x0, parameterization, config)
        c0 = baseline.compliance
        evaluation_count += 1
        cache["p"], cache["result"] = x0, baseline
        record(x0, c0, "objective")

        def evaluate_cached(p: float, prefix: str | None = None):
            nonlocal evaluation_count
            if cache["p"] is None or cache["p"] != p:
                result = evaluate(
                    p, parameterization, config,
                    prefix=prefix or f"opt{evaluation_count:03d}_",
                )
                evaluation_count += 1
                cache["p"], cache["result"] = p, result
                record(p, result.compliance, "objective")
            return cache["result"]

        def objective(x):
            result = evaluate_cached(float(x[0]))
            return result.compliance / c0

        def gradient(x):
            p = float(x[0])
            if gradient_method == "analytical":
                # md section 5/7: exact discrete derivative
                # dC/dp = -q^T (dK/dp) q consumed directly by the
                # optimizer; one pipeline evaluation per gradient.
                result = evaluate_cached(p)
                gradient_result = analytical_compliance_gradient(
                    result, parameterization, config
                )
                attach_gradient(p, float(gradient_result.gradient[0]))
                return np.array(
                    [float(gradient_result.gradient[0]) / c0]
                )

            # Finite-difference gradient (verification path).
            p_plus = min(p + fd_step, bounds[1])
            p_minus = max(p - fd_step, bounds[0])
            plus = evaluate(
                p_plus, parameterization, config,
                prefix=f"opt{evaluation_count:03d}_fdp_",
            )
            minus = evaluate(
                p_minus, parameterization, config,
                prefix=f"opt{evaluation_count:03d}_fdm_",
            )
            evaluation_count += 2
            record(p_plus, plus.compliance, "fd")
            record(p_minus, minus.compliance, "fd")
            derivative = (
                (plus.compliance - minus.compliance)
                / (p_plus - p_minus)
            )
            attach_gradient(p, derivative)
            return np.array([derivative / c0])

        optimum = minimize(
            objective,
            x0=np.array([x0]),
            jac=gradient,
            bounds=[bounds],
            method="L-BFGS-B",
            options={"maxiter": 50, "maxfun": 200},
        )

    p_star = float(optimum.x[0])
    improvement = (1.0 - optimum.fun) * 100.0

    print("\n=== Optimization history ===")
    print(
        f"  {'evaluation':>10}{'kind':>12}{'p [mm]':>12}{'C [N.mm]':>16}"
        f"{'dC/dp [N]':>16}"
    )
    for k, entry in enumerate(history):
        gradient_text = (
            f"{entry['dC_dp']:>16.9f}" if "dC_dp" in entry else f"{'':>16}"
        )
        print(
            f"  {k + 1:>10}{entry['kind']:>12}{entry['p']:>12.6f}"
            f"{entry['compliance']:>16.9f}{gradient_text}"
        )

    benchmark_history = BENCHMARK["optimizer_history"]
    print("\n=== Benchmark comparison (md section 6 optimizer history) ===")
    print(f"  {'p pipeline':>14}{'C pipeline':>16}{'p benchmark':>14}{'C benchmark':>16}")
    for ours, theirs in zip(
        (e for e in history if e["kind"] == "objective"),
        benchmark_history,
    ):
        print(
            f"  {ours['p']:>14.6f}{ours['compliance']:>16.9f}"
            f"{theirs['p']:>14.6f}{theirs['compliance']:>16.9f}"
        )

    print("\n=== Optimization result ===")
    print(f"  status:   {optimum.message.decode() if isinstance(optimum.message, bytes) else optimum.message}")
    print(f"  success:  {optimum.success}")
    print(f"  p*:       {p_star:+.9f} mm (expected: +2.000000 at the upper bound)")
    print(f"  C(p*):    {optimum.fun * c0:.9f} N.mm")
    print(f"  improvement: {improvement:.5f}% (benchmark: {BENCHMARK['compliance_reduction_pct']}%)")

    _write_summary("optimization", {
        "x0": x0,
        "bounds": list(bounds),
        "gradient_method": gradient_method,
        "fd_step": fd_step,
        "p_star": p_star,
        "compliance_star": optimum.fun * c0,
        "improvement_pct": improvement,
        "success": bool(optimum.success),
        "history": history,
        "evaluations": evaluation_count,
        "benchmark": {
            "p_star": 2.0,
            "compliance_star": BENCHMARK[2.0]["compliance"],
            "improvement_pct": BENCHMARK["compliance_reduction_pct"],
        },
    })


def _maybe_visualize(args, result: DesignResult) -> None:
    if not args.visualize:
        return

    from src.fea.results import visualize_deformation

    visualize_deformation(result.solver_run.frd_file)


def _write_summary(mode: str, summary: dict) -> None:
    output = PROJECT_ROOT / "data" / "gen" / "cantilever" / f"{mode}_results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSummary written to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--p", type=float, default=0.0,
        help="design variable value for single / fd-check modes",
    )
    parser.add_argument(
        "--sweep", type=str, default=None,
        help="parameter sweep as START:STOP:STEP, e.g. -2:2:0.5",
    )
    parser.add_argument(
        "--fd-check", action="store_true",
        help="central finite-difference gradient check at --p",
    )
    parser.add_argument(
        "--grad-check", action="store_true",
        help="analytical C3D6 compliance gradient validation at --p "
             "(vs FD of ccx runs, node velocity, energy, sparse solve)",
    )
    parser.add_argument(
        "--optimize", action="store_true",
        help="bounded L-BFGS-B optimization",
    )
    parser.add_argument(
        "--gradient", choices=("analytical", "fd"), default="analytical",
        help="gradient used by --optimize: the exact discrete C3D6 "
             "derivative (default, md section 5/7) or finite differences",
    )
    parser.add_argument(
        "--visualize", action="store_true",
        help="show the deformed shape after a single evaluation",
    )
    args = parser.parse_args()

    if not CANTILEVER_CONFIG.exists():
        raise SystemExit(f"Missing scenario config: {CANTILEVER_CONFIG}")

    config = load_config(CANTILEVER_CONFIG)
    parameterization = load_parameterization(
        resolve_run_paths(CANTILEVER_CONFIG).control_points_csv, config
    )

    if args.optimize:
        run_optimize(args, parameterization, config)
    elif args.grad_check:
        run_grad_check(args, parameterization, config)
    elif args.fd_check:
        run_fd_check(args, parameterization, config)
    elif args.sweep:
        run_sweep(args, parameterization, config)
    else:
        run_single(args, parameterization, config)


if __name__ == "__main__":
    main()
