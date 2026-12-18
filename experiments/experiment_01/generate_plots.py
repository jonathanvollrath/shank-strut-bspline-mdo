"""Generate the required figures of experiment 01 (doc section 23).

Reads the raw results saved by ``run_experiment.py`` under
``results/data`` and writes figures 1-12 under ``results/figures``.
No experiment computation happens here; every curve comes from
measured data.

Usage::

    python experiments/experiment_01/generate_plots.py
    python experiments/experiment_01/generate_plots.py --cases A
"""
from __future__ import annotations

import argparse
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
from common import DATA_DIR, FIGURES_DIR, load_json, load_npz  # noqa: E402

from src.geometry.bspline_surface import BSplineSurface  # noqa: E402
from src.settings import load_config  # noqa: E402
from test_cases import load_case  # noqa: E402

CASES = ("A", "B")
CONFIG_LABELS = {
    "initial": "initial",
    "perturbed_minus": "perturbed p=-1",
    "perturbed_plus": "perturbed p=+1",
    "perturbed_alternating": "alternating",
    "perturbed_graded": "graded",
    "random_interior": "random interior",
}
METHOD_COLORS = {
    "projected_gradient": "tab:blue",
    "newton_cholesky": "tab:red",
    "newton_cg_explicit": "tab:green",
    "newton_cg_matrix_free": "tab:purple",
}
METHOD_SHORT = {
    "projected_gradient": "PGD",
    "newton_cholesky": "Newton-Cholesky",
    "newton_cg_explicit": "Newton-CG",
    "newton_cg_matrix_free": "Newton-CG (MF)",
}


def _surface_curves(case, design) -> dict[str, np.ndarray]:
    """Boundary curves of the B-spline surface at one design."""

    config = load_config(common.CANTILEVER_CONFIG)
    net = case.control_net(np.asarray(design, dtype=float))
    surface = BSplineSurface(
        ctrl_net=net,
        knot_u=np.asarray(
            config["geometry"]["surface_definition"]["knot_vector_u"]
        ),
        knot_v=np.asarray(
            config["geometry"]["surface_definition"]["knot_vector_v"]
        ),
        deg_u=int(config["geometry"]["surface_definition"]["u_degree"]),
        deg_v=int(config["geometry"]["surface_definition"]["v_degree"]),
    )
    u = np.linspace(0.0, 1.0, 121)
    v = np.linspace(0.0, 1.0, 21)

    curves = {}
    for name, vv in (("bottom", np.zeros_like(u)), ("top", np.ones_like(u))):
        points = np.einsum(
            "ki,kj,ijc->kc",
            surface.basis_u(u).toarray(),
            surface.basis_v(vv).toarray(),
            net,
        )
        curves[name] = points
    for name, uu in (("root", np.zeros_like(v)), ("tip", np.ones_like(v))):
        points = np.einsum(
            "ki,kj,ijc->kc",
            surface.basis_u(uu).toarray(),
            surface.basis_v(v).toarray(),
            net,
        )
        curves[name] = points
    return curves


def fig01_initial_geometry() -> None:
    config = load_config(common.CANTILEVER_CONFIG)
    case = load_case(
        "A", config, common.resolve_control_points_csv()
    )
    curves = _surface_curves(case, np.zeros(1))

    fig, ax = plt.subplots(figsize=(9, 3.4), constrained_layout=True)
    for name in ("bottom", "top", "root", "tip"):
        ax.plot(
            curves[name][:, 0], curves[name][:, 1],
            color="0.3", lw=1.6, label="beam outline" if name == "bottom"
            else None,
        )

    net = case.baseline_net
    movable_b = np.zeros(net.shape[:2], dtype=bool)
    for i in (1, 2):
        for j in range(4):
            movable_b[i, j] = True
    for i in range(net.shape[0]):
        ax.plot(
            net[i, :, 0], net[i, :, 1], "k--", lw=0.7, alpha=0.5,
            label="control net" if i == 0 else None,
        )
    for j in range(net.shape[1]):
        ax.plot(
            net[:, j, 0], net[:, j, 1], "k--", lw=0.7, alpha=0.5,
        )
    ax.plot(
        net[..., 0].ravel(), net[..., 1].ravel(), "ko", ms=4,
        label="control points (Case A tied)",
    )
    ax.plot(
        net[..., 0][movable_b], net[..., 1][movable_b], "s",
        color="tab:red", ms=8, mfc="none", mew=1.4,
        label="Case B movable points",
    )
    ax.plot(300, 0, "v", color="tab:orange", ms=9, label="tip load (5 N)")
    ax.annotate("clamped root (x = 0)", (0, -10), (40, -15),
                fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title("Figure 1: initial geometry, control net and load "
                 "(h = 20 mm, L = 300 mm, t = 2 mm)")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    ax.set_xlim(-15, 320)
    ax.set_ylim(-17.5, 15)
    ax.text(1.0, 1.03, "vertical scale stretched for visibility",
            transform=ax.transAxes, ha="right", fontsize=7, color="0.4")
    fig.savefig(FIGURES_DIR / "fig01_initial_geometry.png", dpi=150)
    plt.close(fig)


def fig02_gradient_error() -> None:
    fig, axes = plt.subplots(
        1, len(CASES), figsize=(9, 3.6), constrained_layout=True
    )
    for ax, case_name in zip(axes, CASES, strict=True):
        data = load_json(f"case{case_name}_gradient.json")
        for label, config in data["configs"].items():
            steps = sorted(
                (float(k) for k in config["per_step"]), reverse=True
            )
            errors = [
                config["per_step"][f"{h:g}"]["relative_error"]
                for h in steps
            ]
            ax.loglog(
                steps, errors, "o-", ms=4,
                label=CONFIG_LABELS.get(label, label),
            )
        ax.axhline(1e-5, color="0.5", ls=":", lw=1)
        ax.text(1.2e-6, 1.3e-5, "target 1e-5", fontsize=7, color="0.4")
        ax.set_xlabel("finite-difference step h [mm]")
        ax.set_title(f"Case {case_name}")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("relative gradient error E_g")
    axes[0].legend(fontsize=7)
    fig.suptitle(
        "Figure 2: analytical gradient vs central finite differences"
    )
    fig.savefig(FIGURES_DIR / "fig02_gradient_error.png", dpi=150)
    plt.close(fig)


def fig03_hessian_heatmaps() -> None:
    data = load_npz("caseB_hessians.npz")
    H = data["H_approx_initial"]
    Hfd = data["H_fd_initial"]
    R = data["R_initial"]
    scale = max(np.abs(H).max(), np.abs(Hfd).max())

    fig, axes = plt.subplots(
        1, 3, figsize=(10.5, 3.4), constrained_layout=True
    )
    for ax, matrix, title in (
        (axes[0], H, "H~ = 2 Q^T K$^{-1}$ Q"),
        (axes[1], Hfd, "H_FD (h = 0.01 mm)"),
        (axes[2], R, "R = H_FD - H~"),
    ):
        image = ax.imshow(
            matrix, cmap="RdBu_r", vmin=-scale, vmax=scale,
        )
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.set_xticklabels(
            [f"cp({i},{j})" for i in (1, 2) for j in range(4)],
            rotation=60, fontsize=6,
        )
        ax.set_yticklabels(
            [f"cp({i},{j})" for i in (1, 2) for j in range(4)],
            fontsize=6,
        )
    fig.colorbar(image, ax=axes, shrink=0.9, label="entry value [N/mm]")
    fig.suptitle(
        "Figure 3: Case B approximate / FD Hessian and difference "
        "(initial design, common diverging scale)"
    )
    fig.savefig(FIGURES_DIR / "fig03_hessian_heatmaps.png", dpi=150)
    plt.close(fig)


def fig04_hessian_eigenvalues() -> None:
    fig, axes = plt.subplots(
        1, 2, figsize=(9, 3.4), constrained_layout=True
    )
    for ax, case_name in zip(axes, CASES, strict=True):
        data = load_json(f"case{case_name}_hessian.json")
        comparison = data["configs"]["initial"]["comparison"]
        approx = np.asarray(comparison["eigenvalues_approx"])
        fd = np.asarray(comparison["eigenvalues_fd_symmetrized"])
        index = np.arange(len(approx))
        ax.axhline(0, color="0.5", lw=0.8)
        ax.plot(index, approx, "o", ms=6, label="H~ (approximate)")
        ax.plot(index, fd, "x", ms=7, label="H_FD (symmetrized)")
        ax.set_yscale("symlog", linthresh=1e-6)
        ax.set_xlabel("eigenvalue index (sorted)")
        ax.set_title(f"Case {case_name} (initial design)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("eigenvalue [N/mm]")
    fig.suptitle("Figure 4: Hessian eigenvalue distributions")
    fig.savefig(FIGURES_DIR / "fig04_hessian_eigenvalues.png", dpi=150)
    plt.close(fig)


def fig05_condition_number() -> None:
    fig, axes = plt.subplots(
        1, len(CASES), figsize=(9, 3.4), constrained_layout=True
    )
    for ax, case_name in zip(axes, CASES, strict=True):
        data = load_json(f"case{case_name}_matrix_properties.json")
        for label, config in data["configs"].items():
            betas = [system["beta"] for system in config["systems"]]
            kappas = [
                system["condition_number"] for system in config["systems"]
            ]
            ax.loglog(
                betas, kappas, "o-",
                label=CONFIG_LABELS.get(label, label),
            )
        ax.set_xlabel("regularization multiplier beta")
        ax.set_title(f"Case {case_name}")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("kappa_2(A)")
    axes[0].legend(fontsize=7)
    fig.suptitle(
        "Figure 5: condition number of A = H~ + beta s I vs regularization"
    )
    fig.savefig(FIGURES_DIR / "fig05_condition_number.png", dpi=150)
    plt.close(fig)


def fig06_cg_residual() -> None:
    data = load_json("caseB_solvers.json")
    initial = data["configs"]["initial"]

    fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    for run in initial["explicit_runs"]:
        history = run["recursive_history"]
        ax.semilogy(
            range(len(history)), history, "o-", ms=3,
            label=f"CG explicit, tau={run['tolerance']:g}",
        )
    baseline = next(
        run for run in initial["matrix_free_runs"]
        if abs(run["tolerance"] - data["baseline_tolerance"]) < 1e-24
    )
    history = baseline["recursive_history"]
    ax.semilogy(
        range(len(history)), history, "s--", ms=4,
        label=f"CG matrix-free, tau={baseline['tolerance']:g}",
    )
    ax.set_xlabel("CG iteration")
    ax.set_ylabel("relative residual (recursive)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(
        "Figure 6: CG residual vs iteration (Case B initial design, "
        f"beta = {data['beta']:g})"
    )
    fig.savefig(FIGURES_DIR / "fig06_cg_residual.png", dpi=150)
    plt.close(fig)


def fig07_cg_energy_bound() -> None:
    data = load_json("caseB_solvers.json")
    run = next(
        run for run in data["configs"]["initial"]["explicit_runs"]
        if abs(run["tolerance"] - data["baseline_tolerance"]) < 1e-24
    )
    energy = run["energy_norm_history"]
    bound = run["theoretical_bound"]

    fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    m = np.arange(len(energy))
    ax.semilogy(m, energy, "o-", ms=4, label="measured energy-norm error")
    ax.semilogy(m, bound, "k--", label="theoretical bound "
               r"$2\left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^m$")
    ax.set_xlabel("CG iteration m")
    ax.set_ylabel(r"$E_{A,m}$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    ax.set_title(
        "Figure 7: CG energy-norm error vs theoretical bound "
        f"(Case B, kappa = {run['condition_number']:.1f})"
    )
    fig.savefig(FIGURES_DIR / "fig07_cg_energy_bound.png", dpi=150)
    plt.close(fig)


def fig08_solution_error_vs_tolerance() -> None:
    fig, axes = plt.subplots(
        1, len(CASES), figsize=(9, 3.4), constrained_layout=True
    )
    for ax, case_name in zip(axes, CASES, strict=True):
        data = load_json(f"case{case_name}_solvers.json")
        for key, label in (
            ("explicit_runs", "CG explicit"),
            ("matrix_free_runs", "CG matrix-free"),
        ):
            runs = data["configs"]["initial"][key]
            tolerances = [run["tolerance"] for run in runs]
            errors = [run["relative_solution_error"] for run in runs]
            ax.loglog(
                tolerances, errors, "o-", ms=5, label=label,
            )
        ax.set_xlabel("requested CG tolerance tau")
        ax.set_title(f"Case {case_name}")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("relative solution error")
    axes[0].legend(fontsize=8)
    fig.suptitle(
        "Figure 8: CG solution error vs requested tolerance "
        "(initial design)"
    )
    fig.savefig(FIGURES_DIR / "fig08_solution_error_vs_tolerance.png",
                dpi=150)
    plt.close(fig)


def _iteration_series(record: dict) -> tuple[list, list, list]:
    """Objective, cumulative seconds and iteration index of one run."""

    iterations = [
        entry for entry in record["iterations"]
        if "J_new" in entry and entry.get("accepted")
    ]
    objective = [record["initial_objective"]] + [
        entry["J_new"] for entry in iterations
    ]
    elapsed = [0.0] + [
        entry.get("elapsed", 0.0) for entry in iterations
    ]
    index = list(range(len(objective)))
    return index, objective, elapsed


def fig09_predicted_vs_actual() -> None:
    fig, axes = plt.subplots(
        1, len(CASES), figsize=(9, 4), constrained_layout=True
    )
    for ax, case_name in zip(axes, CASES, strict=True):
        data = load_json(f"case{case_name}_optimization.json")
        plotted = False
        for method, record in data["records"].items():
            if "newton" not in method:
                continue
            predicted, actual = [], []
            for entry in record["iterations"]:
                if entry.get("dJ_predicted") is None:
                    continue
                if entry["dJ_predicted"] < 0:
                    predicted.append(entry["dJ_predicted"])
                    actual.append(entry["dJ_actual"])
            if not predicted:
                continue
            ax.loglog(
                np.abs(predicted), np.abs(actual), "o", ms=4,
                color=METHOD_COLORS[method],
                label=METHOD_SHORT.get(method, method),
            )
            plotted = True
        if plotted:
            lims = [
                min(ax.get_xlim()[0], ax.get_ylim()[0]),
                max(ax.get_xlim()[1], ax.get_ylim()[1]),
            ]
            ax.loglog(lims, lims, "k--", lw=0.8, label="perfect prediction")
        ax.set_xlabel("|predicted dJ| (unregularized model) [N.mm]")
        ax.set_title(f"Case {case_name}")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("|actual dJ| [N.mm]")
    fig.suptitle(
        "Figure 9: predicted vs actual compliance change per accepted "
        "Newton step (rho = actual/predicted < 1 means the model "
        "overpredicts the improvement)"
    )
    fig.savefig(FIGURES_DIR / "fig09_predicted_vs_actual.png", dpi=150)
    plt.close(fig)


def fig10_compliance_vs_iteration() -> None:
    fig, axes = plt.subplots(
        1, len(CASES), figsize=(9, 3.8), constrained_layout=True
    )
    for ax, case_name in zip(axes, CASES, strict=True):
        data = load_json(f"case{case_name}_optimization.json")
        if "scalar_sweep" in data:
            sweep = data["scalar_sweep"]
            ax.plot(
                [row["p"] for row in sweep],
                [row["compliance"] for row in sweep],
                color="0.7", lw=1, label="scalar sweep J(p)",
            )
        for method, record in data["records"].items():
            index, objective, _ = _iteration_series(record)
            ax.plot(
                index, objective, "o-", ms=3,
                color=METHOD_COLORS[method],
                label=METHOD_SHORT.get(method, method),
            )
        ax.set_xlabel("accepted optimization iteration")
        ax.set_ylabel("compliance J [N.mm]")
        ax.set_title(f"Case {case_name}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Figure 10: compliance vs optimization iteration")
    fig.savefig(FIGURES_DIR / "fig10_compliance_vs_iteration.png", dpi=150)
    plt.close(fig)


def fig11_compliance_vs_runtime() -> None:
    fig, axes = plt.subplots(
        1, len(CASES), figsize=(9, 3.8), constrained_layout=True
    )
    for ax, case_name in zip(axes, CASES, strict=True):
        data = load_json(f"case{case_name}_optimization.json")
        for method, record in data["records"].items():
            _, objective, elapsed = _iteration_series(record)
            ax.plot(
                elapsed, objective, "o-", ms=3,
                color=METHOD_COLORS[method],
                label=METHOD_SHORT.get(method, method),
            )
        ax.set_xlabel("cumulative runtime [s]")
        ax.set_ylabel("compliance J [N.mm]")
        ax.set_title(f"Case {case_name}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Figure 11: compliance vs cumulative runtime "
        "(fresh model per run)"
    )
    fig.savefig(FIGURES_DIR / "fig11_compliance_vs_runtime.png", dpi=150)
    plt.close(fig)


def fig12_optimized_geometry() -> None:
    config = load_config(common.CANTILEVER_CONFIG)
    fig, axes = plt.subplots(
        2, 1, figsize=(10, 6.2), constrained_layout=True
    )
    for ax, case_name in zip(axes, CASES, strict=True):
        case = load_case(
            case_name, config, common.resolve_control_points_csv()
        )
        data = load_json(f"case{case_name}_optimization.json")
        best_method = max(
            data["records"].values(), key=lambda r: -r["final_objective"]
        )
        final_p = np.asarray(best_method["final_p"], dtype=float)

        initial = _surface_curves(case, np.zeros(case.n_design))
        optimized = _surface_curves(case, final_p)
        for curves, style, label in (
            (initial, dict(color="0.4", lw=1.4), "initial"),
            (optimized, dict(color="tab:red", lw=2.0), "optimized"),
        ):
            ax.plot(
                curves["bottom"][:, 0], curves["bottom"][:, 1],
                label=label, **style,
            )
            ax.plot(
                curves["top"][:, 0], curves["top"][:, 1], **style
            )
            ax.plot(
                curves["root"][:, 0], curves["root"][:, 1], **style
            )
            ax.plot(
                curves["tip"][:, 0], curves["tip"][:, 1], **style
            )

        net = case.control_net(final_p)
        baseline_net = case.control_net(np.zeros(case.n_design))
        ax.plot(
            baseline_net[..., 0].ravel(), baseline_net[..., 1].ravel(),
            "o", color="0.4", ms=4, label="initial control net",
        )
        ax.plot(
            net[..., 0].ravel(), net[..., 1].ravel(), "x",
            color="tab:red", ms=6, mew=1.6,
            label="optimized control net",
        )
        ax.plot(300, 0, "v", color="tab:orange", ms=8)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.set_title(
            f"Case {case_name}: J "
            f"{best_method['initial_objective']:.4f} -> "
            f"{best_method['final_objective']:.4f} N.mm "
            f"({best_method['method']})"
        )
        ax.legend(fontsize=8, loc="lower right")
        ax.set_xlim(-15, 320)
        ax.set_ylim(-16, 16)
        ax.text(1.0, 1.04, "vertical scale stretched for visibility",
                transform=ax.transAxes, ha="right", fontsize=7, color="0.4")
    fig.suptitle(
        "Figure 12: initial and optimized geometries "
        "(best final objective per case)"
    )
    fig.savefig(FIGURES_DIR / "fig12_optimized_geometry.png", dpi=150)
    plt.close(fig)


FIGURES = (
    ("fig01_initial_geometry", fig01_initial_geometry, ()),
    ("fig02_gradient_error", fig02_gradient_error, ()),
    ("fig03_hessian_heatmaps", fig03_hessian_heatmaps, ()),
    ("fig04_hessian_eigenvalues", fig04_hessian_eigenvalues, ()),
    ("fig05_condition_number", fig05_condition_number, ()),
    ("fig06_cg_residual", fig06_cg_residual, ("B",)),
    ("fig07_cg_energy_bound", fig07_cg_energy_bound, ("B",)),
    ("fig08_solution_error_vs_tolerance",
     fig08_solution_error_vs_tolerance, ()),
    ("fig09_predicted_vs_actual", fig09_predicted_vs_actual, ()),
    ("fig10_compliance_vs_iteration", fig10_compliance_vs_iteration, ()),
    ("fig11_compliance_vs_runtime", fig11_compliance_vs_runtime, ()),
    ("fig12_optimized_geometry", fig12_optimized_geometry, ()),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="AB", help="cases to plot")
    args = parser.parse_args()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    generated = []
    for name, function, _ in FIGURES:
        try:
            function()
            generated.append(name)
            print(f"  wrote {name}.png")
        except FileNotFoundError as error:
            print(f"  skipped {name}: {error}")
    print(f"\n{len(generated)} figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
