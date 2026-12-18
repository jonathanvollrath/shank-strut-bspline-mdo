"""Working specification of
``docs/experiment_03_multiload_bspline_plate.md`` sections 2-4,
verified against the experiment configuration in the setup stage.

Units: mm, N, MPa, N.mm.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# Doc section 2 table.
DOC_SPEC = {
    "length_mm": 300.0,
    "width_mm": 180.0,
    "initial_thickness_mm": 12.0,
    "coefficient_bounds": (5.0 / 12.0, 2.0),     # thickness 5..24 mm
    "thickness_bounds_mm": (5.0, 24.0),
    "youngs_modulus_mpa": 70000.0,
    "poissons_ratio": 0.30,
    "exact_initial_volume_mm3": 648000.0,
    "optional_density_kg_mm3": 2.70e-6,
    "degree_x": 3,
    "degree_y": 3,
}

# Doc section 3: rectangular top-surface patch loads (x0, x1, y0, y1,
# total force in z, objective weight).
DOC_LOAD_CASES = (
    {"name": "case1", "patch": (250.0, 280.0, 20.0, 50.0),
     "force_z": -20.0, "weight": 0.5},
    {"name": "case2", "patch": (250.0, 280.0, 130.0, 160.0),
     "force_z": -20.0, "weight": 0.3},
    {"name": "case3", "patch": (140.0, 180.0, 95.0, 145.0),
     "force_z": -20.0, "weight": 0.2},
)

# Doc section 4 mesh sequence: level -> (nx, ny, z layers).
DOC_MESH_LEVELS = {
    "debug": (60, 36, 2),
    "standard": (60, 36, 4),
    "fine": (120, 72, 4),
    "thickness_check": (120, 72, 8),
}

# Doc section 8A control-net stages.
DOC_STAGES = (6, 8, 12, 16, 24)

# Doc section 3 independent reaction checks (origin at x=y=z=0).
EXPECTED_REACTIONS = {
    "case1": {"fz": 20.0, "mx": 700.0, "my": -5300.0},
    "case2": {"fz": 20.0, "mx": 2900.0, "my": -5300.0},
    "case3": {"fz": 20.0, "mx": 2400.0, "my": -3200.0},
}


def mesh_level_counts(level: str) -> tuple[int, int, int]:
    if level not in DOC_MESH_LEVELS:
        raise ValueError(
            f"Unknown mesh level '{level}'; available: "
            f"{sorted(DOC_MESH_LEVELS)}."
        )
    return DOC_MESH_LEVELS[level]


def nominal_counts(level: str) -> tuple[int, int]:
    """(wedges, nodes) of the structured grid (doc section 4 table)."""

    nx, ny, n_z = mesh_level_counts(level)
    wedges = 2 * nx * ny * n_z
    nodes = (nx + 1) * (ny + 1) * (n_z + 1)
    return wedges, nodes


def scenario_config(exp_config: dict, ccx_executable: str) -> dict:
    """Scenario configuration dict for the src deck writers / solver.

    Same structure as ``config/cantilever.yaml`` so the production
    ``src.fea`` deck writers and ``src.fea.solver.run_analysis`` are
    reused unchanged.
    """

    material = exp_config.get("scenario", {}).get("material", {}) or {}
    return {
        "project": {
            "name": "exp03-multiload-plate",
            "heading": (
                "Experiment 03 multi-load fixed-volume plate verification"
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
                    {"nset": "load_patch_case1", "variables": ["U"]},
                    {"nset": "load_patch_case2", "variables": ["U"]},
                    {"nset": "load_patch_case3", "variables": ["U"]},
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


def load_case_definitions(exp_config: dict) -> tuple[dict, ...]:
    """The three patch load cases from the experiment config."""

    loads = exp_config.get("loads", []) or []
    if not loads:
        return DOC_LOAD_CASES
    cases = []
    for index, case in enumerate(loads):
        cases.append({
            "name": str(case.get("name", f"case{index + 1}")),
            "patch": tuple(float(v) for v in case["patch"]),
            "force_z": float(case.get("force_z", -20.0)),
            "weight": float(case.get("weight", 0.0)),
        })
    return tuple(cases)


def verify_configuration(exp_config: dict) -> list[dict]:
    """Compare the experiment configuration with the doc spec."""

    physics = exp_config.get("physics", {}) or {}
    mesh = exp_config.get("mesh", {}) or {}
    loads = exp_config.get("loads", []) or []

    checks: list[tuple[str, object, object]] = [
        ("length L [mm]", DOC_SPEC["length_mm"],
         float(physics.get("length_mm", 300.0))),
        ("width W [mm]", DOC_SPEC["width_mm"],
         float(physics.get("width_mm", 180.0))),
        ("initial thickness h0 [mm]", DOC_SPEC["initial_thickness_mm"],
         float(physics.get("initial_thickness_mm", 12.0))),
        ("E [MPa]", DOC_SPEC["youngs_modulus_mpa"],
         float(physics.get("youngs_modulus_mpa", 70000.0))),
        ("nu", DOC_SPEC["poissons_ratio"],
         float(physics.get("poissons_ratio", 0.3))),
        ("coefficient bounds", DOC_SPEC["coefficient_bounds"],
         tuple(float(v) for v in physics.get(
             "coefficient_bounds", [5 / 12, 2.0]))),
        ("exact initial volume [mm^3]", DOC_SPEC["exact_initial_volume_mm3"],
         float(physics.get("reference_volume_mm3", 648000.0))),
        ("degree (x, y)", (3, 3),
         (int(physics.get("degree_x", 3)), int(physics.get("degree_y", 3)))),
    ]

    for index, case in enumerate(DOC_LOAD_CASES):
        configured = loads[index] if index < len(loads) else {}
        patch = tuple(
            float(v) for v in configured.get("patch", case["patch"])
        )
        checks.append((
            f"{case['name']} patch / force / weight",
            (case["patch"], case["force_z"], case["weight"]),
            (patch, float(configured.get("force_z", case["force_z"])),
             float(configured.get("weight", case["weight"]))),
        ))

    for level, (nx, ny, n_z) in DOC_MESH_LEVELS.items():
        configured = mesh.get(level, [nx, ny, n_z])
        checks.append((
            f"mesh '{level}' (nx, ny, z layers)",
            (nx, ny, n_z),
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


def _values_match(spec: object, repo: object) -> bool:
    if isinstance(spec, (int, float)) and isinstance(
            repo, (int, float, np.floating)):
        return abs(float(spec) - float(repo)) <= 1e-12
    if isinstance(spec, tuple) and isinstance(repo, tuple):
        return len(spec) == len(repo) and all(
            _values_match(a, b) for a, b in zip(spec, repo)
        )
    return str(spec).strip().lower() == str(repo).strip().lower()
