"""Generate the required figures of experiment 02 (doc section 11).

Reads the raw results saved by ``run_experiment.py`` under
``results/data`` and ``results/runs`` and writes the figures under
``results/figures``.  No experiment computation happens here; every
curve comes from measured data.

Figure groups (doc section 11):
1. baseline/final shape overlaid with evaluated depth and control
   coefficients; 2. load-specific bending moments and compliance;
3. F versus outer iteration and wall time; 4. projected residual
   versus iterations, state RHS work and wall time; 5. eigenvalue
   spectra / condition numbers and inner CG residual; 6. stacked total
   runtime by phase.  Additional verification/sweep figures 7-12.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

import common  # noqa: E402
from common import DATA_DIR, FIGURES_DIR, RUNS_DIR, load_json  # noqa: E402

METHOD_COLORS = {
    "pgd": "tab:blue",
    "bb_pgd": "tab:orange",
    "newton_cholesky": "tab:red",
    "newton_cg_explicit": "tab:green",
    "newton_cg_matrix_free": "tab:purple",
}
METHOD_LABELS = {
    "pgd": "PGD",
    "bb_pgd": "BB-PGD",
    "newton_cholesky": "Newton-Chol.",
    "newton_cg_explicit": "Newton-CG",
    "newton_cg_matrix_free": "Newton-CG (MF)",
}


def _load(name):
    path = DATA_DIR / name
    return load_json(name) if path.exists() else None


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def _production_runs() -> dict[str, dict]:
    """{(level, n): {method: run_path}} from the saved summaries."""

    runs = {}
    if not RUNS_DIR.exists():
        return runs
    for path in RUNS_DIR.glob("*/*/ones/*/summary.json"):
        parts = path.parts
        level, n_token, method = parts[-5], parts[-4], parts[-2]
        n = int(n_token.removeprefix("n"))
        runs.setdefault((level, n), {})[method] = path.parent
    return runs


# ---------------------------------------------------------------------------
# Figure 1: geometry (baseline/final shape + depth + coefficients)
# ---------------------------------------------------------------------------

def fig01_geometry():
    production = _load("production.json")
    reference = _load("beam_reference.json")
    runs = _production_runs()
    if not runs:
        return

    groups = sorted(runs.keys(), key=lambda key: key[1])
    figure, axes = plt.subplots(
        len(groups), 2, figsize=(11, 3.1 * len(groups)), squeeze=False
    )
    for row, (level, n) in enumerate(groups):
        parameterization = _make_parameterization(n)
        s = np.linspace(0.0, 1.0, 300)
        x = 300.0 * s
        basis = parameterization.basis_at(s)

        ax = axes[row][0]
        ax.fill_between(x, -10, 10, color="0.88", label="baseline h0")
        for method, path in sorted(runs[(level, n)].items()):
            summary = load_json(str(path / "summary.json"))
            r = np.asarray(summary["final_r"])
            depth = parameterization.h0 * (basis @ r)
            ax.plot(x, depth, color=METHOD_COLORS[method], lw=1.4,
                    label=METHOD_LABELS[method])
            ax.plot(x, -depth, color=METHOD_COLORS[method], lw=1.4)
            greville = parameterization.greville
            ax.plot(
                300.0 * greville, parameterization.h0 * r, "o", ms=3.5,
                color=METHOD_COLORS[method], alpha=0.6,
            )
        ax.set_title(f"final shape, mesh '{level}', n = {n}")
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.legend(fontsize=7)

        ax = axes[row][1]
        ax.plot(x, np.zeros_like(x), color="0.6")
        for method, path in sorted(runs[(level, n)].items()):
            summary = load_json(str(path / "summary.json"))
            r = np.asarray(summary["final_r"])
            depth = parameterization.h0 * (basis @ r)
            ax.plot(x, depth, color=METHOD_COLORS[method], lw=1.4,
                    label=METHOD_LABELS[method])
            ax.plot(
                300.0 * parameterization.greville,
                parameterization.h0 * r, "o", ms=3.5,
                color=METHOD_COLORS[method], alpha=0.6,
            )
        optimum = (reference or {}).get("optima", {}).get(str(n)) or \
            (reference or {}).get("optima", {}).get(n)
        if optimum:
            r_beam = np.asarray(optimum["r"])
            ax.plot(x, parameterization.h0 * (basis @ r_beam), "k--",
                    lw=1.2, label="beam reference optimum")
            ax.plot(300.0 * parameterization.greville,
                    parameterization.h0 * r_beam, "ks", ms=3.0)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("h(x) [mm]")
        ax.set_title(f"evaluated depth and control coefficients, n = {n}")
        ax.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig01_geometry.png", dpi=150)
    plt.close(figure)


def _make_parameterization(n):
    from parameterization import make_parameterization

    return make_parameterization(n)


# ---------------------------------------------------------------------------
# Figure 2: moments and per-case compliance
# ---------------------------------------------------------------------------

def fig02_moments_compliance():
    from beam_reference import moments

    production = _load("production.json")
    runs = _production_runs()
    x = np.linspace(0.0, 300.0, 400)
    M1, M2 = moments(x)

    figure, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    axes[0].plot(x, M1, label="case 1: M1(x)")
    axes[0].plot(x, M2, label="case 2: M2(x)")
    axes[0].set_xlabel("x [mm]")
    axes[0].set_ylabel("bending moment [N.mm]")
    axes[0].set_title("load-specific bending moments")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Per-case compliance evolution from the n = 12 baseline runs.
    for (level, n), methods in sorted(
            runs.items(), key=lambda item: item[0][1]):
        if n != 12:
            continue
        for method, path in sorted(methods.items()):
            rows = _read_csv(path / "iterations.csv")
            J1 = [_float(row, "J_case1") for row in rows]
            J2 = [_float(row, "J_case2") for row in rows]
            iterations = [int(row["iteration"]) for row in rows]
            axes[1].plot(
                iterations, J1, color=METHOD_COLORS[method], lw=1.2,
                label=f"{METHOD_LABELS[method]} J1",
            )
            axes[2].plot(
                iterations, J2, color=METHOD_COLORS[method], lw=1.2,
                label=f"{METHOD_LABELS[method]} J2",
            )
    axes[1].set_xlabel("outer iteration")
    axes[1].set_ylabel("J_case1 [N.mm]")
    axes[1].set_title("case 1 compliance (n = 12)")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3)
    axes[2].set_xlabel("outer iteration")
    axes[2].set_ylabel("J_case2 [N.mm]")
    axes[2].set_title("case 2 compliance (n = 12)")
    axes[2].legend(fontsize=7)
    axes[2].grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig02_moments_compliance.png", dpi=150)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Figure 3: objective vs iteration / wall time
# ---------------------------------------------------------------------------

def fig03_objective():
    runs = _production_runs()
    if not runs:
        return
    groups = sorted(runs.keys(), key=lambda key: key[1])
    figure, axes = plt.subplots(
        len(groups), 2, figsize=(11, 3.0 * len(groups)), squeeze=False
    )
    for row, (level, n) in enumerate(groups):
        for method, path in sorted(runs[(level, n)].items()):
            rows = _read_csv(path / "iterations.csv")
            F = [_float(row, "F") for row in rows]
            iterations = [int(row["iteration"]) for row in rows]
            seconds = [_float(row, "cumulative_seconds") for row in rows]
            axes[row][0].plot(
                iterations, F, color=METHOD_COLORS[method], lw=1.3,
                label=METHOD_LABELS[method],
            )
            axes[row][1].plot(
                seconds, F, color=METHOD_COLORS[method], lw=1.3,
                label=METHOD_LABELS[method],
            )
        axes[row][0].set_title(
            f"F vs outer iteration (mesh '{level}', n = {n})")
        axes[row][0].set_xlabel("outer iteration")
        axes[row][0].set_ylabel("F = J / J0")
        axes[row][0].grid(alpha=0.3)
        axes[row][0].legend(fontsize=7)
        axes[row][1].set_title(f"F vs wall time (n = {n})")
        axes[row][1].set_xlabel("cumulative seconds")
        axes[row][1].set_ylabel("F = J / J0")
        axes[row][1].grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig03_objective.png", dpi=150)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Figure 4: projected residual
# ---------------------------------------------------------------------------

def fig04_residual():
    runs = _production_runs()
    if not runs:
        return
    groups = sorted(runs.keys(), key=lambda key: key[1])
    figure, axes = plt.subplots(
        len(groups), 3, figsize=(14, 3.0 * len(groups)), squeeze=False
    )
    for row, (level, n) in enumerate(groups):
        for method, path in sorted(runs[(level, n)].items()):
            rows = _read_csv(path / "iterations.csv")
            residual = [
                max(_float(row, "projected_residual") or 0.0, 1e-16)
                for row in rows
            ]
            iterations = [int(row["iteration"]) for row in rows]
            seconds = [_float(row, "cumulative_seconds") for row in rows]
            rhs = [
                (_float(row, "objective_evaluations") or 0)
                for row in rows
            ]
            axes[row][0].semilogy(
                iterations, residual, color=METHOD_COLORS[method],
                lw=1.2, label=METHOD_LABELS[method],
            )
            axes[row][1].semilogy(
                rhs, residual, color=METHOD_COLORS[method], lw=1.2,
            )
            axes[row][2].semilogy(
                seconds, residual, color=METHOD_COLORS[method], lw=1.2,
            )
        for column, xlabel in enumerate((
                "outer iteration", "objective evaluations (state work)",
                "cumulative seconds")):
            axes[row][column].set_xlabel(xlabel)
            axes[row][column].set_ylabel("projected residual")
            axes[row][column].axhline(1e-7, color="k", ls=":", lw=0.8)
            axes[row][column].axhline(1e-5, color="k", ls="--", lw=0.6)
            axes[row][column].grid(alpha=0.3)
        axes[row][0].set_title(
            f"projected residual (mesh '{level}', n = {n})")
        axes[row][0].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig04_residual.png", dpi=150)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Figure 5: spectra / condition numbers and inner CG residual
# ---------------------------------------------------------------------------

def fig05_spectra_cg():
    verify = _load("verification.json")
    sweeps = _load("sweeps.json")
    runs = _production_runs()
    figure, axes = plt.subplots(1, 3, figsize=(14, 3.6))

    if verify and verify.get("hessian"):
        hessian = verify["hessian"]
        axes[0].semilogy(
            np.abs(hessian["eigenvalues"]), "o-", ms=3,
            label="H (unregularized)",
        )
        axes[0].semilogy(
            np.abs(hessian["eigenvalues_regularized"]), "s-", ms=3,
            label=f"H + lambda I (lambda={hessian['lambda']:.2e})",
        )
        axes[0].set_xlabel("eigenvalue index")
        axes[0].set_ylabel("|eigenvalue|")
        axes[0].set_title("approximate Hessian spectrum (n = 12)")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.3)

    if sweeps and sweeps.get("exact_lambda_diagnostic"):
        pass

    # Inner CG residual histories from the n=12 Newton runs.
    for method in ("newton_cg_explicit", "newton_cg_matrix_free"):
        for (level, n), methods in sorted(
                runs.items(), key=lambda item: item[0][1]):
            if n != 12 or method not in methods:
                continue
            rows = _read_csv(methods[method] / "linear_solves.csv")
            histories = []
            current = []
            outer = None
            for row in rows:
                if row.get("outer_iteration") != outer:
                    if current:
                        histories.append(current)
                    current = []
                    outer = row.get("outer_iteration")
                value = _float(row, "cg_residual")
                if value:
                    current.append(value)
            if current:
                histories.append(current)
            for history in histories[:40]:
                axes[1].semilogy(
                    history, color=METHOD_COLORS[method], lw=0.8,
                    alpha=0.7,
                )
    axes[1].set_xlabel("inner CG iteration")
    axes[1].set_ylabel("relative residual")
    axes[1].set_title("inner CG residual histories (n = 12)")
    axes[1].grid(alpha=0.3)

    # Condition estimates per outer iteration (explicit kernels).
    for method in ("newton_cholesky", "newton_cg_explicit"):
        for (level, n), methods in sorted(
                runs.items(), key=lambda item: item[0][1]):
            if n != 12 or method not in methods:
                continue
            rows = _read_csv(methods[method] / "linear_solves.csv")
            x_values, y_values = [], []
            for row in rows:
                value = _float(row, "condition_estimate")
                if value:
                    x_values.append(int(row["outer_iteration"]))
                    y_values.append(value)
            if x_values:
                axes[2].semilogy(
                    x_values, y_values, "o", ms=2.5,
                    color=METHOD_COLORS[method], label=METHOD_LABELS[method],
                )
    axes[2].set_xlabel("outer iteration")
    axes[2].set_ylabel("reduced-system condition number")
    axes[2].set_title("reduced system conditioning (n = 12)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig05_spectra_cg.png", dpi=150)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Figure 6: stacked runtime by phase
# ---------------------------------------------------------------------------

def fig06_runtime():
    runs = _production_runs()
    if not runs:
        return
    groups = sorted(runs.keys(), key=lambda key: key[1])
    phases = (
        "mesh_morph", "stiffness_assembly", "factorization",
        "state_solves", "gradient_q", "hessian_solves",
        "hessian_assembly",
    )
    figure, axes = plt.subplots(
        1, len(groups), figsize=(4.2 * len(groups), 3.6), squeeze=False
    )
    for column, (level, n) in enumerate(groups):
        ax = axes[0][column]
        methods = sorted(runs[(level, n)])
        bottoms = np.zeros(len(methods))
        totals = []
        for method in methods:
            summary = load_json(
                str(runs[(level, n)][method] / "summary.json")
            )
            phase_times = summary.get("phase_times") or {}
            total = summary.get("total_seconds") or 0.0
            accounted = sum(phase_times.values())
            totals.append(max(total - accounted, 0.0))
        bottoms = bottoms + np.zeros(len(methods))
        bottoms_accum = np.zeros(len(methods))
        for phase in phases:
            values = []
            for method in methods:
                summary = load_json(
                    str(runs[(level, n)][method] / "summary.json")
                )
                phase_times = summary.get("phase_times") or {}
                values.append(phase_times.get(phase, 0.0))
            values = np.asarray(values)
            if values.max() > 0:
                ax.bar(
                    [METHOD_LABELS[m] for m in methods], values,
                    bottom=bottoms_accum, label=phase.replace("_", " "),
                    width=0.62,
                )
                bottoms_accum += values
        ax.bar(
            [METHOD_LABELS[m] for m in methods], totals,
            bottom=bottoms_accum, label="qp + optimizer overhead",
            width=0.62, color="0.75",
        )
        ax.set_title(f"runtime by phase (mesh '{level}', n = {n})")
        ax.set_ylabel("seconds")
        ax.tick_params(axis="x", rotation=30, labelsize=7)
        ax.legend(fontsize=6)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig06_runtime.png", dpi=150)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Verification figures 7-9
# ---------------------------------------------------------------------------

def fig07_fd_gradient():
    verify = _load("verification.json")
    if not verify or not verify.get("gradient"):
        return
    figure, ax = plt.subplots(figsize=(6.4, 4.0))
    for label, config in verify["gradient"].items():
        eps_values = sorted(
            float(key) for key in config["per_eps"]
        )
        errors = [
            config["per_eps"][f"{value:g}"]["max_scaled_error"]
            for value in eps_values
        ]
        ax.loglog(eps_values, errors, "o-",
                  label=f"{label} (best {config['best_scaled_error']:.1e})")
    ax.set_xlabel("finite-difference step eps")
    ax.set_ylabel("max scaled error |FD - g.v| / max(1, |g.v|)")
    ax.set_title("central FD of F in tangent directions (doc section 8.3)")
    ax.grid(alpha=0.3)
    ax.legend()
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig07_fd_gradient.png", dpi=150)
    plt.close(figure)


def fig08_curvature():
    verify = _load("verification.json")
    if not verify or not verify.get("directional_hessian"):
        return
    directional = verify["directional_hessian"]
    figure, ax = plt.subplots(figsize=(6.4, 4.0))
    labels = list(range(len(directional["directions"])))
    approx = [entry["vTHv_approx"] for entry in directional["directions"]]
    exact = [entry["vTHv_exact"] for entry in directional["directions"]]
    width = 0.38
    ax.bar(
        [value - width / 2 for value in labels], approx, width,
        label="v.H.v (approximate curvature)",
    )
    ax.bar(
        [value + width / 2 for value in labels], exact, width,
        label="v.H_exact.v (FD of gradients)",
    )
    ax.set_xlabel("tangent direction")
    ax.set_ylabel("directional curvature")
    ax.set_yscale("log")
    ax.set_title("approximate vs exact directional curvature (doc 8.5)")
    ax.legend()
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig08_curvature.png", dpi=150)
    plt.close(figure)


def fig09_mesh_convergence():
    meshconv = _load("mesh_convergence.json")
    if not meshconv:
        return
    figure, ax = plt.subplots(figsize=(6.4, 4.0))
    designs = [row["design"] for row in meshconv["rows"]]
    standard = [row["J_standard"] for row in meshconv["rows"]]
    fine = [row["J_fine"] for row in meshconv["rows"]]
    x_positions = np.arange(len(designs))
    ax.bar(x_positions - 0.2, standard, 0.4, label="standard mesh")
    ax.bar(x_positions + 0.2, fine, 0.4, label="fine mesh")
    ax.set_xticks(x_positions, designs, rotation=20, fontsize=8)
    ax.set_ylabel("J [N.mm]")
    ax.set_title("mesh convergence at n = 12 (doc section 5)")
    ax.legend()
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig09_mesh_convergence.png", dpi=150)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Figure 10: FEA vs beam reference depth; 11: robustness; 12: scaling
# ---------------------------------------------------------------------------

def fig10_beam_fea():
    reference = _load("beam_reference.json")
    runs = _production_runs()
    if not runs or not reference:
        return
    figure, ax = plt.subplots(figsize=(7.0, 4.2))
    s = np.linspace(0.0, 1.0, 300)
    x = 300.0 * s
    for (level, n), methods in sorted(
            runs.items(), key=lambda item: item[0][1]):
        if "newton_cholesky" not in methods:
            continue
        parameterization = _make_parameterization(n)
        summary = load_json(
            str(methods["newton_cholesky"] / "summary.json")
        )
        r = np.asarray(summary["final_r"])
        ax.plot(
            x, parameterization.h0 * (parameterization.basis_at(s) @ r),
            lw=1.5, label=f"FEA final (n={n}, PGD-equivalent optimum)",
        )
    from beam_reference import BeamModel

    for n in (12, 24, 48):
        optimum = reference["optima"].get(str(n)) or \
            reference["optima"].get(n)
        if not optimum:
            continue
        parameterization = _make_parameterization(n)
        r = np.asarray(optimum["r"])
        ax.plot(
            x, parameterization.h0 * (parameterization.basis_at(s) @ r),
            "k--", lw=1.0, alpha=0.7,
            label="beam reference" if n == 12 else None,
        )
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("h(x) [mm]")
    ax.set_title("FEA final depth vs Euler-Bernoulli reference")
    ax.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig10_beam_fea.png", dpi=150)
    plt.close(figure)


def fig11_robustness():
    robustness = _load("robustness.json")
    if not robustness:
        return
    records = robustness.get("records", {})
    starts = sorted({
        key.split("/")[2] for key in records
    })
    figure, ax = plt.subplots(figsize=(7.5, 4.0))
    width = 0.8 / len(starts)
    methods = sorted({
        key.split("/")[3] for key in records
    })
    for index, method in enumerate(methods):
        values = []
        labels = []
        for start in starts:
            key = (
                f"{robustness['mesh']}/n{robustness['n']}/{start}/"
                f"{method}"
            )
            summary = records.get(key)
            if summary:
                values.append(summary["F_final"])
                labels.append(start)
        ax.bar(
            [index + k * width for k in range(len(values))], values,
            width, color=METHOD_COLORS[method], alpha=0.85,
        )
    ax.set_xticks(
        [index + width * (len(starts) - 1) / 2 for index in
         range(len(methods))],
        [METHOD_LABELS.get(m, m) for m in methods],
        rotation=20, fontsize=8,
    )
    ax.set_ylabel("final F")
    ax.set_title(f"robustness: final F per start (n = {robustness['n']})")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig11_robustness.png", dpi=150)
    plt.close(figure)


def fig12_n_scaling():
    runs = _production_runs()
    if not runs:
        return
    figure, ax = plt.subplots(figsize=(7.0, 4.2))
    groups = sorted(runs.keys(), key=lambda key: key[1])
    for method in sorted({
            method for methods in runs.values() for method in methods
    }):
        ns, steps, seconds = [], [], []
        for level, n in groups:
            methods = runs[(level, n)]
            if method not in methods:
                continue
            summary = load_json(
                str(methods[method] / "summary.json")
            )
            ns.append(n)
            steps.append(summary["accepted_steps"])
            seconds.append(summary["total_seconds"])
        if ns:
            ax.plot(ns, steps, "o-", color=METHOD_COLORS[method],
                    label=f"{METHOD_LABELS[method]} updates")
    ax.set_xlabel("n (design variables)")
    ax.set_ylabel("accepted updates")
    ax.set_yscale("log")
    ax.set_title("outer updates vs n (FEA; beam reference: 188/509/999,"
                 " 43/45/42, 14/14/15)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig12_n_scaling.png", dpi=150)
    plt.close(figure)


FIGURES = (
    fig01_geometry, fig02_moments_compliance, fig03_objective,
    fig04_residual, fig05_spectra_cg, fig06_runtime, fig07_fd_gradient,
    fig08_curvature, fig09_mesh_convergence, fig10_beam_fea,
    fig11_robustness, fig12_n_scaling,
)


def generate_all(exp_config: dict | None = None) -> None:
    common.ensure_result_dirs()
    for figure in FIGURES:
        try:
            figure()
            print(f"  wrote {figure.__name__}")
        except Exception as error:  # noqa: BLE001 - keep going
            print(f"  [skip] {figure.__name__}: {error!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    generate_all()


if __name__ == "__main__":
    main()
