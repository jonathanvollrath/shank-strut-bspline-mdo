"""Part A - verify the analytical gradient (doc sections 4-6).

For each configuration design (doc section 6 table) and each finite-
difference step, the central difference of the compliance objective is
compared with the analytical gradient (the contraction method of the
existing sensitivity implementation) and with the gradient recovered
from the sensitivity products (``g = -Q^T u``, doc section 7).
"""
from __future__ import annotations

import numpy as np

from model import FixedMeshCantilever
from test_cases import CaseSpec


def verify_gradient(
        case: CaseSpec,
        model: FixedMeshCantilever,
        designs: dict[str, np.ndarray],
        fd_steps: list[float]) -> dict:
    """Central finite-difference verification of the analytical gradient."""

    results = {
        "case": case.name,
        "n_design": case.n_design,
        "fd_steps": [float(h) for h in fd_steps],
        "configs": {},
    }

    for label, p in designs.items():
        p = np.asarray(p, dtype=float)
        base = model.evaluate(p, products=True)
        g_analytical = model.contraction_gradient(p)
        g_from_products = base.gradient  # -Q^T u (computed with Q)

        # g = -Q^T u vs the contraction method (doc section 7).
        scale = max(
            float(np.linalg.norm(g_analytical)),
            float(np.linalg.norm(g_from_products)),
            1e-300,
        )
        q_gradient_error = float(
            np.linalg.norm(g_from_products - g_analytical) / scale
        )

        config_result = {
            "p": p.tolist(),
            "compliance": base.compliance,
            "gradient_analytical": g_analytical.tolist(),
            "gradient_from_products": g_from_products.tolist(),
            "gradient_products_vs_contraction_relative_error": (
                q_gradient_error
            ),
            "per_step": {},
        }

        for h in fd_steps:
            g_fd = np.zeros(case.n_design)
            valid = True
            for i in range(case.n_design):
                p_plus = p.copy()
                p_minus = p.copy()
                p_plus[i] += h
                p_minus[i] -= h
                case.check_bounds(p_plus)
                case.check_bounds(p_minus)
                plus = model.evaluate(p_plus, derivatives=False)
                minus = model.evaluate(p_minus, derivatives=False)
                g_fd[i] = (plus.compliance - minus.compliance) / (2.0 * h)

            norm_fd = float(np.linalg.norm(g_fd))
            absolute_error = float(np.linalg.norm(g_analytical - g_fd))
            relative_error = (
                absolute_error / norm_fd if norm_fd > 0 else absolute_error
            )
            config_result["per_step"][f"{h:g}"] = {
                "fd_gradient": g_fd.tolist(),
                "relative_error": relative_error,
                "absolute_error": absolute_error,
                "component_absolute_errors": np.abs(
                    g_analytical - g_fd
                ).tolist(),
                "valid": valid,
            }

        best_step = min(
            fd_steps,
            key=lambda h: config_result["per_step"][f"{h:g}"]["relative_error"],
        )
        config_result["best"] = {
            "h": best_step,
            "relative_error": config_result["per_step"][f"{best_step:g}"][
                "relative_error"
            ],
        }
        results["configs"][label] = config_result

    return results


def gradient_csv_rows(results: dict) -> list[dict]:
    rows = []
    for label, config in results["configs"].items():
        for step, entry in config["per_step"].items():
            rows.append({
                "case": results["case"],
                "config": label,
                "h": float(step),
                "relative_error": entry["relative_error"],
                "absolute_error": entry["absolute_error"],
            })
    return rows


def gradient_summary_lines(results: dict) -> list[str]:
    lines = [
        f"### Case {results['case']} - gradient verification",
        "",
        "| configuration | J [N.mm] | best h [mm] | best E_g | "
        "g vs -Q^T u |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, config in results["configs"].items():
        lines.append(
            f"| {label} | {config['compliance']:.9f} | "
            f"{config['best']['h']:g} | "
            f"{config['best']['relative_error']:.3e} | "
            f"{config['gradient_products_vs_contraction_relative_error']:.3e} |"
        )
    return lines
