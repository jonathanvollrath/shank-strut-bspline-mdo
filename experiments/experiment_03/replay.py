"""Linear-solve-only replay (doc section 8C).

For selected design snapshots (baseline, mid-optimization, late
iteration) the *same* reduced Newton system is solved with each of the
three kernels (Cholesky / explicit CG / matrix-free CG), measuring
setup separately from solve, repeated with identical process/thread
state, reporting medians and ranges.  This isolates the linear algebra
from globalization and the active-set path.

Snapshot data (r, g, lambda, working set) is taken from the saved
production runs when available and otherwise from deterministic
designs; K factors and Q are reconstructed deterministically and their
cost is accounted (doc: "If serializing factors is not supported,
reconstruct them deterministically and account for their cost").

RHS accounting follows doc section 8D: the explicit route solves
L_c*n structural Hessian RHS (in blocks) to form H; matrix-free solves
L_c structural RHS per Hessian application; both are counted from the
model counters during the replay.
"""
from __future__ import annotations

import time

import numpy as np

from model import FixedMeshPlate
from parameterization import PlateParameterization
from optimization import (
    OptimizationOptions,
    probe_vectors,
    regularization_from_trace,
    trace_probe_estimate,
)
from qp import NullSpace, QPOptions, conjugate_gradient

import scipy.linalg as sla


def _snapshot_designs(
        param: PlateParameterization,
        production: dict,
        m: int) -> list[dict]:
    """Baseline / mid / late snapshot designs for one m.

    The late design is the final design of a saved production run; the
    mid design is the projected midpoint between the baseline and the
    final design (a representative intermediate, feasible by
    construction).  Deterministic nonuniform designs are used when no
    production run is available.
    """

    from projection import project_feasible

    snapshots = [{
        "label": "baseline",
        "r": np.ones(param.n),
    }]

    final_r = None
    for method in ("newton_cholesky", "pgd", "bb_pgd"):
        summary = (production or {}).get("records", {}).get(
            f"standard/m{m}/uniform/{method}"
        )
        if summary and summary.get("final_r"):
            final_r = np.asarray(summary["final_r"])
            snapshots.append({
                "label": f"late_{method}",
                "r": final_r,
            })
            snapshots.append({
                "label": "mid_projected",
                "r": project_feasible(
                    0.5 * (np.ones(param.n) + final_r),
                    param.volume_weight, param.lower, param.upper,
                ),
            })
            break

    if final_r is None:
        rng = np.random.default_rng(2026)
        xi, eta = np.meshgrid(
            param.greville_x, param.greville_y, indexing="ij"
        )
        z = 1.0 + 0.3 * np.sin(np.pi * xi) * np.cos(np.pi * eta)
        snapshots.append({
            "label": "smooth_nonuniform",
            "r": project_feasible(
                z.ravel(), param.volume_weight, param.lower,
                param.upper,
            ),
        })
    return snapshots


def _read_csv(path):
    import csv

    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def replay_system(
        model: FixedMeshPlate,
        param: PlateParameterization,
        r: np.ndarray,
        active_indices: tuple[int, ...] = ()) -> dict:
    """Build the replay system at one design: A, g, working set, rhs.

    The working set is either the given active indices (default: the
    bounds active at r) with a feasible d = 0 start.
    """

    n = param.n
    hessian = model.explicit_hessian(r)
    H = hessian["H"]
    options = OptimizationOptions()
    probes = probe_vectors(n, options.probe_count, options.probe_seed)
    trace = trace_probe_estimate(H=H, probes=probes)
    lam = regularization_from_trace(trace["value"], n, options)
    A = H + lam * np.eye(n)
    g = np.asarray(hessian["gradient"], dtype=float)

    if not active_indices:
        active_indices = tuple(np.flatnonzero(
            (r <= param.lower + 1e-9) | (r >= param.upper - 1e-9)
        ))
    W = np.zeros(n, dtype=np.int8)
    for i in active_indices:
        W[i] = -1 if r[i] <= param.lower + 1e-9 else 1
    free = np.flatnonzero(W == 0)
    a_F = param.volume_weight[free]
    null = NullSpace(a_F)
    rhs = -null.project(g[free])

    return {
        "A": A,
        "g": g,
        "lambda": lam,
        "free": free,
        "null": null,
        "rhs": rhs,
        "W": W,
        "H": H,
    }


def replay_kernel(
        model: FixedMeshPlate,
        param: PlateParameterization,
        r: np.ndarray,
        system: dict,
        kernel: str,
        repeats: int = 3) -> dict:
    """Solve the replay system with one kernel, timing setup/solve."""

    n = param.n
    free = system["free"]
    null = system["null"]
    rhs = system["rhs"]
    A = system["A"]
    lam = system["lambda"]
    qp_options = QPOptions()

    setup_seconds = []
    solve_seconds = []
    iterations = 0
    residual = None
    hessian_rhs_columns = 0
    solution = None

    for _ in range(repeats):
        model.reset_stats()
        started_setup = time.perf_counter()
        if kernel == "cg_matrix_free":
            operator, Q, _ = model.matrix_free_operator(r, lam)
            setup_done = time.perf_counter()
            matvec = operator.matvec

            def reduced(w, free=free, null=null):
                v_global = np.zeros(n)
                v_global[free] = null.apply(w)
                return null.project(matvec(v_global)[free])
        else:
            # Explicit H is already assembled in `system`; its setup
            # cost is the Hessian assembly accounted from the model.
            hessian = model.explicit_hessian(r)
            _ = hessian["H"]
            setup_done = time.perf_counter()
            U = null.matrix()
            A_FF = A[np.ix_(free, free)]
            M = U.T @ (A_FF @ U)
            M = 0.5 * (M + M.T)
            if kernel == "cholesky":
                matvec = None
            else:
                matvec = M.__matmul__

        setup_seconds.append(time.perf_counter() - started_setup)

        started_solve = time.perf_counter()
        if kernel == "cholesky":
            factor = sla.cho_factor(M)
            z = sla.cho_solve(factor, rhs)
            residual = float(
                np.linalg.norm(M @ z - rhs)
                / max(np.linalg.norm(rhs), 1e-300)
            )
            iterations = 0
        else:
            # The matrix-free kernel solves on the reduced space via
            # the implicit null-space operator; explicit CG uses the
            # assembled reduced matrix.
            solve_matvec = (
                reduced if kernel == "cg_matrix_free" else matvec
            )
            run = conjugate_gradient(
                solve_matvec, rhs,
                rel_tol=qp_options.cg_rel_tol,
                abs_tol=qp_options.cg_abs_tol,
                max_iterations=qp_options.cg_maxiter_factor * null.dim,
            )
            z = run.x
            iterations = run.iterations
            residual = run.residual
        solve_seconds.append(time.perf_counter() - started_solve)
        solution = z
        hessian_rhs_columns = model.counters.hessian_solve_columns

    return {
        "kernel": kernel,
        "reduced_dimension": int(null.dim),
        "n_free": int(free.size),
        "lambda": lam,
        "cg_iterations": int(iterations),
        "residual": residual,
        "setup_median_seconds": float(np.median(setup_seconds)),
        "setup_min_seconds": float(np.min(setup_seconds)),
        "setup_max_seconds": float(np.max(setup_seconds)),
        "solve_median_seconds": float(np.median(solve_seconds)),
        "solve_min_seconds": float(np.min(solve_seconds)),
        "solve_max_seconds": float(np.max(solve_seconds)),
        "hessian_rhs_columns": int(hessian_rhs_columns),
        "condition_estimate": (
            float(np.linalg.eigvalsh(M)[-1] / np.linalg.eigvalsh(M)[0])
            if kernel != "cg_matrix_free"
            else None
        ),
        "solution_norm": float(np.linalg.norm(solution))
        if solution is not None else None,
    }


def run_replay(
        exp_config: dict,
        build_model_fn,
        build_param_fn,
        production: dict | None = None,
        ms: tuple[int, ...] = (6, 8),
        repeats: int = 3) -> dict:
    """Doc section 8C replay across design dimensions."""

    results = {"snapshots": [], "replays": []}
    for m in ms:
        param = build_param_fn(exp_config, m)
        model = build_model_fn(exp_config, "standard", m)
        snapshots = _snapshot_designs(param, production, m)
        for snapshot in snapshots:
            r = snapshot["r"]
            label = f"m{m}/{snapshot['label']}"
            system = replay_system(model, param, r)
            results["snapshots"].append({
                "label": label,
                "r": r.tolist(),
                "lambda": system["lambda"],
                "n_active": int(
                    (system["W"] != 0).sum()
                ),
                "n_free": int(system["free"].size),
                "reduced_dimension": int(system["null"].dim),
            })
            # Cross-kernel agreement reference solution.
            reference = None
            for kernel in ("cholesky", "cg_explicit",
                           "cg_matrix_free"):
                try:
                    entry = replay_kernel(
                        model, param, r, system, kernel, repeats
                    )
                    entry["label"] = label
                    results["replays"].append(entry)
                    if kernel == "cholesky":
                        reference = entry
                except Exception as error:  # noqa: BLE001
                    results["replays"].append({
                        "label": label, "kernel": kernel,
                        "error": repr(error)[:200],
                    })
            if reference:
                print(f"  replay {label}: dim "
                      f"{reference['reduced_dimension']}, chol "
                      f"setup {reference['setup_median_seconds']:.2f}s "
                      f"solve {reference['solve_median_seconds']:.4f}s"
                      f" (kappa {reference['condition_estimate']:.1f})")
    return results
