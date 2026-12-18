"""Generate the required figures of experiment 03 (doc section 11).

Reads the raw results saved by ``run_experiment.py`` under
``results/data`` and ``results/runs`` and writes figures under
``results/figures``.  No experiment computation happens here; every
curve comes from measured data.

Figure groups (doc section 11): 1. baseline and optimized top/bottom
surfaces with plan-view thickness contours, patch and clamp outlines
and the active bound mask; 2. per-case compliance histories; 3.
objective and stationarity residual vs iterations / RHS / wall time;
4. wall time to tolerance vs m and phase costs; 5. CG iterations,
conditioning and rho diagnostics; 6. multiple-start finals.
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

PATCHES = ((250, 280, 20, 50), (250, 280, 130, 160),
           (140, 180, 95, 145))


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


def _production_runs() -> dict[tuple, dict]:
    runs = {}
    if not RUNS_DIR.exists():
        return runs
    for path in RUNS_DIR.glob("*/*/*/*/summary.json"):
        parts = path.parts
        level, m_token, method = parts[-5], parts[-4], parts[-2]
        m = int(m_token.removeprefix("m"))
        runs.setdefault((level, m), {})[method] = path.parent
    return runs


def _make_parameterization(m):
    from parameterization import make_parameterization

    return make_parameterization(m)


def _thickness_grid(param, r, points=120):
    s = np.linspace(0.0, 1.0, points)
    t = np.linspace(0.0, 1.0, int(points * 0.6))
    ss, tt = np.meshgrid(s, t)
    thickness = param.thickness(ss.ravel(), tt.ravel(), r)
    return 300.0 * ss, 180.0 * tt, thickness.reshape(ss.shape)


def _draw_outlines(ax):
    for index, (x0, x1, y0, y1) in enumerate(PATCHES):
        rect = plt.Rectangle(
            (x0, y0), x1 - x0, y1 - y0, fill=False,
            edgecolor="k", ls="--", lw=1.0,
        )
        ax.add_patch(rect)
        ax.text(0.5 * (x0 + x1), 0.5 * (y0 + y1), f"L{index + 1}",
                ha="center", va="center", fontsize=8)
    ax.axvline(0.0, color="k", lw=2.0)


# ---------------------------------------------------------------------------
# Figure 1: thickness fields
# ---------------------------------------------------------------------------

def fig01_thickness():
    runs = _production_runs()
    reference = _load("plate_reference.json")
    if not runs:
        return
    groups = sorted(runs.keys(), key=lambda key: key[1])
    figure, axes = plt.subplots(
        len(groups) + 1, 3, figsize=(13, 3.2 * (len(groups) + 1)),
        squeeze=False,
    )

    # Row 0: baseline and the plate reference candidate.
    param = _make_parameterization(groups[0][1])
    x, y, thickness = _thickness_grid(param, np.ones(param.n))
    field = axes[0][0].contourf(x, y, thickness, levels=20,
                                cmap="viridis")
    axes[0][0].set_title(f"baseline thickness h0 = 12 mm")
    _draw_outlines(axes[0][0])
    figure.colorbar(field, ax=axes[0][0], label="h [mm]")
    case = (reference or {}).get("cases", {}).get(
        f"m{groups[0][1]}_modes8"
    ) or (reference or {}).get("cases", {}).get("m6_modes8")
    if case:
        r_ref = np.asarray(case["r"])
        if r_ref.size == param.n:
            x, y, thickness = _thickness_grid(param, r_ref)
            field = axes[0][1].contourf(x, y, thickness, levels=20,
                                        cmap="viridis")
            axes[0][1].set_title("plate reference candidate (Ritz)")
            _draw_outlines(axes[0][1])
            figure.colorbar(field, ax=axes[0][1], label="h [mm]")
    axes[0][2].axis("off")

    # Rows 1..: final thickness per method (plan view + coefficients).
    for row, (level, m) in enumerate(groups, start=1):
        param = _make_parameterization(m)
        for column, method in enumerate(
                ("bb_pgd", "newton_cholesky", "pgd")):
            path = runs[(level, m)].get(method)
            if path is None:
                axes[row][column].axis("off")
                continue
            summary = load_json(str(path / "summary.json"))
            r = np.asarray(summary["final_r"])
            x, y, thickness = _thickness_grid(param, r)
            field = axes[row][column].contourf(
                x, y, thickness, levels=20, cmap="viridis"
            )
            axes[row][column].set_title(
                f"{METHOD_LABELS[method]} final, m = {m} "
                f"(J {summary['J_final']:.2f} N.mm)"
            )
            _draw_outlines(axes[row][column])
            figure.colorbar(field, ax=axes[row][column], label="h [mm]")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig01_thickness.png", dpi=150)
    plt.close(figure)


def fig01b_thickness_sections():
    """Top/bottom surface sections and the active bound mask."""
    runs = _production_runs()
    if not runs:
        return
    groups = sorted(runs.keys(), key=lambda key: key[1])
    figure, axes = plt.subplots(
        len(groups), 2, figsize=(11, 2.8 * len(groups)), squeeze=False
    )
    s = np.linspace(0.0, 1.0, 200)
    for row, (level, m) in enumerate(groups):
        param = _make_parameterization(m)
        for column, method in enumerate(("bb_pgd", "newton_cholesky")):
            path = runs[(level, m)].get(method)
            if path is None:
                continue
            summary = load_json(str(path / "summary.json"))
            r = np.asarray(summary["final_r"])
            t_mid = 0.5
            thickness = param.thickness(s, np.full_like(s, t_mid), r)
            axes[row][column].fill_between(
                300.0 * s, -0.5 * thickness, 0.5 * thickness,
                alpha=0.35, color="0.6",
            )
            axes[row][column].plot(
                300.0 * s, 0.5 * thickness, lw=1.5,
                color=METHOD_COLORS[method],
                label=f"{METHOD_LABELS[method]} top",
            )
            axes[row][column].plot(
                300.0 * s, -0.5 * thickness, lw=1.5,
                color=METHOD_COLORS[method],
            )
            axes[row][column].set_xlabel("x [mm] (section y = W/2)")
            axes[row][column].set_ylabel("z [mm]")
            axes[row][column].set_title(
                f"top/bottom surfaces, m = {m}"
            )
            axes[row][column].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig01b_sections.png", dpi=150)
    plt.close(figure)


def fig01c_active_mask():
    runs = _production_runs()
    if not runs:
        return
    groups = sorted(runs.keys(), key=lambda key: key[1])
    figure, axes = plt.subplots(
        1, len(groups), figsize=(3.4 * len(groups), 3.0),
        squeeze=False,
    )
    for column, (level, m) in enumerate(groups):
        param = _make_parameterization(m)
        path = runs[(level, m)].get("bb_pgd")
        if path is None:
            continue
        summary = load_json(str(path / "summary.json"))
        r = np.asarray(summary["final_r"]).reshape(m, m) * param.h0
        mask = np.zeros_like(r, dtype=float)
        mask[r <= param.lower + 1e-9] = -1.0
        mask[r >= param.upper - 1e-9] = +1.0
        axes[0][column].imshow(
            mask.T, origin="lower", cmap="coolwarm", vmin=-1, vmax=1,
            extent=(0, 300, 0, 180),
        )
        axes[0][column].set_title(f"active bounds, m = {m}")
        axes[0][column].set_xlabel("x [mm]")
        axes[0][column].set_ylabel("y [mm]")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig01c_active_mask.png", dpi=150)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Figure 2: per-case compliance histories
# ---------------------------------------------------------------------------

def fig02_case_compliances():
    runs = _production_runs()
    if not runs:
        return
    groups = sorted(runs.keys(), key=lambda key: key[1])
    figure, axes = plt.subplots(
        1, 3, figsize=(13, 3.4), squeeze=False
    )
    for level, m in groups[:1]:
        for method, path in sorted(runs[(level, m)].items()):
            rows = _read_csv(path / "iterations.csv")
            iterations = [int(row["iteration"]) for row in rows]
            for c in range(3):
                Jc = [_float(row, f"J_case{c + 1}") for row in rows]
                axes[0][c].plot(
                    iterations, Jc, lw=1.2,
                    color=METHOD_COLORS[method],
                    label=METHOD_LABELS[method],
                )
    for c in range(3):
        axes[0][c].set_xlabel("outer iteration")
        axes[0][c].set_ylabel(f"J_case{c + 1} [N.mm]")
        axes[0][c].set_title(f"case {c + 1} compliance (m = "
                             f"{groups[0][1]})")
        axes[0][c].legend(fontsize=7)
        axes[0][c].grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig02_case_compliances.png", dpi=150)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Figure 3: objective / residual vs iterations, RHS and wall time
# ---------------------------------------------------------------------------

def fig03_objective_residual():
    runs = _production_runs()
    if not runs:
        return
    groups = sorted(runs.keys(), key=lambda key: key[1])
    figure, axes = plt.subplots(
        len(groups), 3, figsize=(13, 3.0 * len(groups)), squeeze=False
    )
    for row, (level, m) in enumerate(groups):
        for method, path in sorted(runs[(level, m)].items()):
            rows = _read_csv(path / "iterations.csv")
            iterations = [int(row["iteration"]) for row in rows]
            F = [_float(row, "F") for row in rows]
            residual = [
                max(_float(row, "projected_residual") or 0.0, 1e-16)
                for row in rows
            ]
            rhs = [
                _float(row, "objective_evaluations") or 0
                for row in rows
            ]
            seconds = [_float(row, "cumulative_seconds") for row in rows]
            axes[row][0].plot(iterations, F, lw=1.2,
                              color=METHOD_COLORS[method],
                              label=METHOD_LABELS[method])
            axes[row][1].semilogy(rhs, residual, lw=1.2,
                                  color=METHOD_COLORS[method])
            axes[row][2].semilogy(seconds, residual, lw=1.2,
                                  color=METHOD_COLORS[method])
        axes[row][0].set_title(
            f"F vs outer iteration (m = {m})")
        axes[row][0].set_xlabel("outer iteration")
        axes[row][0].set_ylabel("F = J / J0")
        axes[row][0].legend(fontsize=7)
        axes[row][0].grid(alpha=0.3)
        axes[row][1].set_xlabel("objective evaluations (state work)")
        axes[row][1].set_ylabel("projected residual")
        axes[row][1].grid(alpha=0.3)
        axes[row][2].set_xlabel("cumulative seconds")
        axes[row][2].set_ylabel("projected residual")
        axes[row][2].grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig03_objective_residual.png",
                   dpi=150)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Figure 4: wall time to tolerance vs m and phase costs
# ---------------------------------------------------------------------------

def fig04_scaling_phases():
    production = _load("production.json")
    runs = _production_runs()
    if not production and not runs:
        return
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.0))

    records = (production or {}).get("records", {})
    methods = sorted({key.split("/")[3] for key in records})
    for method in methods:
        ms, seconds, steps = [], [], []
        for key, summary in sorted(
                records.items(),
                key=lambda item: int(
                    item[0].split("/")[1].removeprefix("m"))):
            level, m_token, seed, m = key.split("/")
            if m != method or seed != "uniform":
                continue
            ms.append(int(m_token.removeprefix("m")))
            seconds.append(summary["total_seconds"])
            steps.append(summary["accepted_steps"])
        if ms:
            axes[0].plot(ms, seconds, "o-",
                         color=METHOD_COLORS[method],
                         label=METHOD_LABELS[method])

    axes[0].set_xlabel("m (design net; n = m^2)")
    axes[0].set_ylabel("total wall seconds")
    axes[0].set_yscale("log")
    axes[0].set_title("total wall time vs design dimension")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7)

    phases = (
        "mesh_morph", "stiffness_assembly", "factorization",
        "state_solves", "gradient_q", "hessian_solves",
        "hessian_assembly",
    )
    groups = sorted(runs.keys(), key=lambda key: key[1])
    if groups:
        level, m = groups[0]
        methods_present = sorted(runs[(level, m)])
        bottoms = np.zeros(len(methods_present))
        totals = []
        for method in methods_present:
            summary = load_json(
                str(runs[(level, m)][method] / "summary.json")
            )
            phase_times = summary.get("phase_times") or {}
            total = summary.get("total_seconds") or 0.0
            totals.append(max(total - sum(phase_times.values()), 0.0))
        bottoms = np.zeros(len(methods_present))
        for phase in phases:
            values = []
            for method in methods_present:
                summary = load_json(
                    str(runs[(level, m)][method] / "summary.json")
                )
                phase_times = summary.get("phase_times") or {}
                values.append(phase_times.get(phase, 0.0))
            values = np.asarray(values)
            if values.max() > 0:
                axes[1].bar(
                    [METHOD_LABELS[m] for m in methods_present], values,
                    bottom=bottoms, label=phase.replace("_", " "),
                    width=0.62,
                )
                bottoms += values
        axes[1].bar(
            [METHOD_LABELS[m] for m in methods_present], totals,
            bottom=bottoms, label="qp + optimizer overhead",
            width=0.62, color="0.75",
        )
        axes[1].set_title(f"runtime by phase (m = {m})")
        axes[1].set_ylabel("seconds")
        axes[1].tick_params(axis="x", rotation=30, labelsize=7)
        axes[1].legend(fontsize=6)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig04_scaling_phases.png", dpi=150)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Figure 5: CG iterations / conditioning / rho
# ---------------------------------------------------------------------------

def fig05_kernel_diagnostics():
    runs = _production_runs()
    replay = _load("replay.json")
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.6))

    # CG iterations vs outer iteration (n = 64 runs).
    for method in ("newton_cg_explicit", "newton_cg_matrix_free"):
        for (level, m), methods in sorted(
                runs.items(), key=lambda item: item[0][1]):
            if m != 8 or method not in methods:
                continue
            rows = _read_csv(methods[method] / "linear_solves.csv")
            x_values, y_values = [], []
            for row in rows:
                value = _float(row, "cg_iterations")
                if value:
                    x_values.append(int(row["outer_iteration"]))
                    y_values.append(value)
            if x_values:
                axes[0].plot(
                    x_values, y_values, "o", ms=2.0,
                    color=METHOD_COLORS[method],
                    label=METHOD_LABELS[method],
                )
    axes[0].set_xlabel("outer iteration")
    axes[0].set_ylabel("inner CG iterations")
    axes[0].set_title("inner CG iterations (m = 8)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # rho (actual/predicted) vs iteration.
    for (level, m), methods in sorted(
            runs.items(), key=lambda item: item[0][1]):
        if m != 8:
            continue
        for method in ("newton_cholesky",):
            if method not in methods:
                continue
            rows = _read_csv(methods[method] / "iterations.csv")
            iterations = []
            rhos = []
            for row in rows:
                rho = _float(row, "rho")
                if rho is not None:
                    iterations.append(int(row["iteration"]))
                    rhos.append(rho)
            if iterations:
                axes[1].plot(iterations, rhos, ".", ms=3,
                             color=METHOD_COLORS[method])
                axes[1].axhline(1.0, color="k", ls=":", lw=0.8)
    axes[1].set_xlabel("outer iteration")
    axes[1].set_ylabel("rho (actual / predicted)")
    axes[1].set_title("model agreement rho (Newton-Cholesky, m = 8)")
    axes[1].grid(alpha=0.3)

    # Replay setup/solve by kernel vs dimension.
    if replay and replay.get("replays"):
        kernels = ("cholesky", "cg_explicit", "cg_matrix_free")
        for kernel in kernels:
            dims, setups, solves = [], [], []
            for entry in replay["replays"]:
                if entry.get("kernel") != kernel:
                    continue
                dims.append(entry["reduced_dimension"])
                setups.append(entry["setup_median_seconds"])
                solves.append(entry["solve_median_seconds"])
            if dims:
                axes[2].plot(
                    dims, [s + v for s, v in zip(setups, solves)], "o",
                    ms=4, color={
                        "cholesky": "tab:red",
                        "cg_explicit": "tab:green",
                        "cg_matrix_free": "tab:purple",
                    }[kernel],
                    label={
                        "cholesky": "Cholesky",
                        "cg_explicit": "CG explicit",
                        "cg_matrix_free": "CG matrix-free",
                    }[kernel],
                )
        axes[2].set_xlabel("reduced dimension")
        axes[2].set_ylabel("setup + solve [s]")
        axes[2].set_yscale("log")
        axes[2].set_title("replay: setup+solve vs dimension")
        axes[2].legend(fontsize=8)
        axes[2].grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig05_kernel_diagnostics.png",
                   dpi=150)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Figures 6-9: verification, meshconv, multistart, FD errors
# ---------------------------------------------------------------------------

def fig06_fd_gradient():
    verify = _load("verification.json")
    if not verify or not verify.get("gradient"):
        return
    figure, ax = plt.subplots(figsize=(6.4, 4.0))
    for label, config in verify["gradient"].items():
        eps_values = sorted(float(key) for key in config["per_eps"])
        errors = [
            config["per_eps"][f"{value:g}"]["max_scaled_error"]
            for value in eps_values
        ]
        ax.loglog(eps_values, errors, "o-",
                  label=f"{label} (best {config['best_scaled_error']:.1e})")
    ax.set_xlabel("finite-difference step eps")
    ax.set_ylabel("max scaled error")
    ax.set_title("central FD of F in tangent directions (doc 7.3)")
    ax.grid(alpha=0.3)
    ax.legend()
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig06_fd_gradient.png", dpi=150)
    plt.close(figure)


def fig07_mesh_convergence():
    meshconv = _load("mesh_convergence.json")
    if not meshconv:
        return
    levels = meshconv["levels"]
    figure, ax = plt.subplots(figsize=(6.4, 4.0))
    designs = [row["design"] for row in meshconv["rows"]]
    x_positions = np.arange(len(designs))
    width = 0.8 / len(levels)
    for index, level in enumerate(levels):
        values = [row[f"J_{level}"] for row in meshconv["rows"]]
        ax.bar(x_positions + (index - len(levels) / 2 + 0.5) * width,
               values, width, label=f"{level} mesh")
    ax.set_xticks(x_positions, designs, rotation=20, fontsize=8)
    ax.set_ylabel("J [N.mm]")
    ax.set_title(f"mesh convergence at m = {meshconv['m']} (doc 7.6)")
    ax.legend()
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig07_mesh_convergence.png", dpi=150)
    plt.close(figure)


def fig08_multistart():
    multistart = _load("multistart.json")
    if not multistart:
        return
    records = multistart.get("records", {})
    starts = sorted({key.split("/")[2] for key in records})
    methods = sorted({key.split("/")[3] for key in records})
    figure, ax = plt.subplots(figsize=(8.0, 4.0))
    width = 0.8 / len(methods)
    for index, method in enumerate(methods):
        values = []
        for start in starts:
            key = (f"{multistart['mesh']}/m{multistart['m']}/{start}/"
                   f"{method}")
            summary = records.get(key)
            values.append(
                summary["F_final"] if summary else float("nan")
            )
        ax.bar(
            [i + (index - len(methods) / 2 + 0.5) * width
             for i in range(len(starts))],
            values, width, color=METHOD_COLORS.get(method, "0.7"),
            label=METHOD_LABELS.get(method, method),
        )
    ax.set_xticks(range(len(starts)), starts, rotation=15, fontsize=8)
    ax.set_ylabel("final F")
    ax.set_title(
        f"multiple starts: final F (m = {multistart['m']})"
    )
    ax.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig08_multistart.png", dpi=150)
    plt.close(figure)


def fig09_plate_reference():
    reference = _load("plate_reference.json")
    runs = _production_runs()
    if not reference:
        return
    cases = sorted(reference["cases"].items())
    figure, axes = plt.subplots(
        1, len(cases), figsize=(4.0 * len(cases), 4.2), squeeze=False
    )
    for index, (key, case) in enumerate(cases):
        m = int(key.split("_")[0].removeprefix("m"))
        r = np.asarray(case["r"]).reshape(m, m) * 12.0
        field = axes[0][index].imshow(
            r.T, origin="lower", cmap="viridis",
            extent=(0, 300, 0, 180), aspect="auto",
        )
        axes[0][index].set_title(
            f"Ritz candidate {key} "
            f"(J {case['J_optimized']:.3f} N.mm)"
        )
        axes[0][index].set_xlabel("x [mm]")
        axes[0][index].set_ylabel("y [mm]")
        figure.colorbar(field, ax=axes[0][index], label="h [mm]")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "fig09_plate_reference.png", dpi=150)
    plt.close(figure)


FIGURES = (
    fig01_thickness, fig01b_thickness_sections, fig01c_active_mask,
    fig02_case_compliances, fig03_objective_residual,
    fig04_scaling_phases, fig05_kernel_diagnostics, fig06_fd_gradient,
    fig07_mesh_convergence, fig08_multistart, fig09_plate_reference,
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
