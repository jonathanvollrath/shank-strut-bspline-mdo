"""Working specification of ``docs/experiment_02_fixed_volume_
tapered_beam.md`` sections 2-3, verified against the experiment
configuration in the setup stage (experiment 01 pattern).

All dimensions are mm, forces N, stresses MPa, compliance N.mm.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

# Doc section 2 table.
DOC_SPEC = {
    "length_mm": 300.0,
    "initial_depth_mm": 20.0,
    "width_mm": 2.0,
    "youngs_modulus_mpa": 70000.0,
    "poissons_ratio": 0.30,
    "depth_coefficient_bounds": (0.4, 1.6),
    "depth_bounds_mm": (8.0, 32.0),
    "reference_volume_mm3": 12000.0,
    "optional_density_kg_mm3": 2.70e-6,
    "u_degree": 3,
    "v_degree": 3,
    "transverse_control_columns": 4,
}

# Doc section 3 loads: (x position [mm], total force [N]) pairs.
DOC_LOAD_CASES = (
    {"name": "case1", "loads": ((300.0, -5.0),), "weight": 0.5},
    {
        "name": "case2",
        "loads": ((300.0, -30.0), (270.0, +30.0)),
        "weight": 0.5,
    },
)

# Doc section 5 mesh sequence: level -> (nx, ny, z layers).
DOC_MESH_LEVELS = {
    "debug": (60, 8, 1),
    "standard": (120, 12, 2),
    "fine": (240, 24, 2),
    "thickness_check": (240, 24, 4),
}

# Calculated load resultants and clamp moments (doc section 3).
EXPECTED_RESULTANTS = {
    "case1": {"fy": -5.0, "mz": -1500.0},
    "case2": {"fy": 0.0, "mz": -900.0},
}


def mesh_level_counts(level: str) -> tuple[int, int, int]:
    if level not in DOC_MESH_LEVELS:
        raise ValueError(
            f"Unknown mesh level '{level}'; available: "
            f"{sorted(DOC_MESH_LEVELS)}."
        )
    return DOC_MESH_LEVELS[level]


def nominal_wedge_count(level: str) -> int:
    nx, ny, nz = mesh_level_counts(level)
    return 2 * nx * ny * nz


def scenario_config(exp_config: dict, ccx_executable: str) -> dict:
    """Scenario configuration dict for the src deck writers / solver.

    Same structure as ``config/cantilever.yaml`` so the production
    ``src.fea`` deck writers (analysis setup, step, constraints, point
    loads) and ``src.fea.solver.run_analysis`` are reused unchanged.
    """

    material = exp_config.get("scenario", {}).get("material", {}) or {}
    return {
        "project": {
            "name": "exp02-tapered-beam",
            "heading": (
                "Experiment 02 fixed-volume tapered beam verification"
            ),
        },
        "analysis": {
            "material": {
                "name": str(material.get("name", "ALUMINUM")),
                "youngs_modulus": DOC_SPEC["youngs_modulus_mpa"],
                "poissons_ratio": DOC_SPEC["poissons_ratio"],
                "density": 2.7e-9,  # tonne/mm^3 in the mm-N-MPa system
            },
            "output_requests": {
                "node_file": ["U"],
                "el_file": [],
                "node_print": [
                    {"nset": "structure_nodes", "variables": ["U"]},
                    {"nset": "root", "variables": ["RF"]},
                    {"nset": "load_x300", "variables": ["U"]},
                    {"nset": "load_x270", "variables": ["U"]},
                ],
            },
        },
        "solver": {
            "name": "CalculiX (ccx)",
            "executable": ccx_executable,
            "timeout": float(
                exp_config.get("scenario", {}).get("ccx_timeout", 600)
            ),
        },
    }


def resolve_ccx_executable(exp_config: dict) -> str:
    """The CalculiX executable: experiment config override or the
    cantilever scenario's solver setting (same installation)."""

    override = (exp_config.get("scenario", {}) or {}).get("ccx_executable")
    if override:
        return str(override)

    from src.settings import load_config

    cantilever = load_config(
        Path(__file__).resolve().parents[2] / "config" / "cantilever.yaml"
    )
    return str(cantilever["solver"]["executable"])


def verify_configuration(exp_config: dict) -> list[dict]:
    """Compare the experiment configuration with the doc specification."""

    physics = exp_config.get("physics", {}) or {}
    loads = exp_config.get("loads", {}) or {}
    mesh = exp_config.get("mesh", {}) or {}

    checks: list[tuple[str, object, object]] = [
        ("length L [mm]", DOC_SPEC["length_mm"],
         float(physics.get("length_mm", DOC_SPEC["length_mm"]))),
        ("initial depth h0 [mm]", DOC_SPEC["initial_depth_mm"],
         float(physics.get("initial_depth_mm", 20.0))),
        ("width b [mm]", DOC_SPEC["width_mm"],
         float(physics.get("width_mm", 2.0))),
        ("E [MPa]", DOC_SPEC["youngs_modulus_mpa"],
         float(physics.get("youngs_modulus_mpa", 70000.0))),
        ("nu", DOC_SPEC["poissons_ratio"],
         float(physics.get("poissons_ratio", 0.3))),
        ("coefficient bounds", DOC_SPEC["depth_coefficient_bounds"],
         tuple(float(v) for v in physics.get(
             "coefficient_bounds", [0.4, 1.6]))),
        ("reference volume [mm^3]", DOC_SPEC["reference_volume_mm3"],
         float(physics.get("reference_volume_mm3", 12000.0))),
        ("u degree", DOC_SPEC["u_degree"], int(physics.get("u_degree", 3))),
        ("v degree", DOC_SPEC["v_degree"], int(physics.get("v_degree", 3))),
        ("transverse columns", DOC_SPEC["transverse_control_columns"],
         int(physics.get("transverse_control_columns", 4))),
        ("case 1 force [N]", -5.0, float(loads.get("case1_total", -5.0))),
        ("case 2 forces [N]", ((300.0, -30.0), (270.0, 30.0)),
         _case2_loads(loads)),
        ("load weights", (0.5, 0.5),
         tuple(float(v) for v in loads.get("weights", [0.5, 0.5]))),
    ]

    for level, (nx, ny, nz) in DOC_MESH_LEVELS.items():
        configured = mesh.get(level, [nx, ny, nz])
        checks.append((
            f"mesh '{level}' (nx, ny, z layers)",
            (nx, ny, nz),
            tuple(int(v) for v in configured),
        ))

    return [
        {
            "item": label,
            "doc_spec": spec_value,
            "repo": repo_value,
            "match": _values_match(spec_value, repo_value),
        }
        for label, spec_value, repo_value in checks
    ]


def _case2_loads(loads: dict) -> tuple:
    case2 = loads.get("case2_loads", [[300.0, -30.0], [270.0, 30.0]])
    if isinstance(case2, str):
        return ((300.0, -30.0), (270.0, 30.0))
    return tuple(
        (float(pair[0]), float(pair[1])) for pair in case2
    )


def _values_match(spec: object, repo: object) -> bool:
    if isinstance(spec, (int, float)) and isinstance(
            repo, (int, float, np.floating)):
        return abs(float(spec) - float(repo)) <= 1e-12
    if isinstance(spec, tuple) and isinstance(repo, tuple):
        return len(spec) == len(repo) and all(
            _values_match(a, b) for a, b in zip(spec, repo)
        )
    return str(spec).strip().lower() == str(repo).strip().lower()


def load_scenario_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)
