"""Shared utilities for experiment 01.

Path management, experiment configuration loading and result
serialization (NPZ / CSV / JSON), kept separate from the production
pipeline code as required by
``docs/experiment_01_cantilever_verification.md`` section 22.
"""
from __future__ import annotations

import csv
import json
import platform
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXPERIMENT_DIR / "results"
DATA_DIR = RESULTS_DIR / "data"
FIGURES_DIR = RESULTS_DIR / "figures"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CANTILEVER_CONFIG = PROJECT_ROOT / "config" / "cantilever.yaml"
EXPERIMENT_CONFIG = EXPERIMENT_DIR / "config.yaml"


def load_experiment_config(path: Path = EXPERIMENT_CONFIG) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def ensure_result_dirs() -> None:
    for directory in (DATA_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def results_path(filename: str) -> Path:
    ensure_result_dirs()
    return DATA_DIR / filename


def resolve_control_points_csv() -> Path:
    """Control-point CSV of the cantilever scenario."""

    from src.settings import resolve_run_paths

    return resolve_run_paths(CANTILEVER_CONFIG).control_points_csv


def figures_path(filename: str) -> Path:
    ensure_result_dirs()
    return FIGURES_DIR / filename


def save_json(filename: str, payload: Any) -> Path:
    path = results_path(filename)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_json(filename: str) -> Any:
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))


def save_npz(filename: str, **arrays: np.ndarray) -> Path:
    path = results_path(filename)
    np.savez_compressed(path, **arrays)
    return path


def load_npz(filename: str) -> dict[str, np.ndarray]:
    with np.load(DATA_DIR / filename) as data:
        return {key: data[key] for key in data.files}


def save_csv(
        filename: str,
        rows: Sequence[dict[str, Any]],
        fieldnames: Iterable[str] | None = None) -> Path | None:
    if not rows:
        return None
    path = results_path(filename)
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def fmt(value: Any, digits: int = 6) -> str:
    """Format a float (or bool/str/dict) compactly for markdown tables."""

    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, str):
        return value
    if value is None:
        return "--"
    if isinstance(value, dict):
        return "; ".join(f"{key}={fmt(item, digits)}" for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(fmt(item, digits) for item in value) + "]"
    value = float(value)
    if value == 0.0:
        return "0"
    if not np.isfinite(value):
        return str(value)
    if abs(value) >= 1e5 or abs(value) < 1e-3:
        return f"{value:.3e}"
    return f"{value:.{digits}g}"


def markdown_table(
        headers: Sequence[str],
        rows: Sequence[Sequence[Any]],
        digits: int = 6) -> str:
    """Render a markdown table with formatted entries."""

    lines = ["| " + " | ".join(str(header) for header in headers) + " |"]
    lines.append("|" + "|".join("---:" for _ in headers) + "|")
    for row in rows:
        lines.append(
            "| " + " | ".join(fmt(entry, digits) for entry in row) + " |"
        )
    return "\n".join(lines)


def environment_info() -> dict[str, Any]:
    """Record hardware, language and library versions (doc section 22)."""

    import scipy

    from src.settings import load_config

    config = load_config(CANTILEVER_CONFIG)
    executable = str(config["solver"]["executable"])
    ccx_version = "unknown"
    try:
        import subprocess

        process = subprocess.run(
            [executable, "-v"], capture_output=True, text=True, timeout=30
        )
        for line in (process.stdout + process.stderr).splitlines():
            line = line.strip()
            if line.lower().startswith("this is version"):
                ccx_version = line
                break
        else:
            ccx_version = (process.stdout + process.stderr).strip()[:80]
    except Exception:  # noqa: BLE001 - version probe is best-effort
        pass

    import gmsh  # noqa: PLC0415 - imported after sys.path bootstrap

    try:
        gmsh.initialize()
        gmsh_version = str(gmsh.option.getString("General.Version"))
        gmsh.finalize()
    except Exception:  # noqa: BLE001 - version probe is best-effort
        gmsh_version = "unknown"

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "gmsh": gmsh_version,
        "calculix": ccx_version,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os_cpu_count(),
    }


def os_cpu_count() -> int:
    import os

    return os.cpu_count() or 1


def jsonable(payload: Any) -> Any:
    """Convert numpy scalars/arrays in a structure into plain Python."""

    if isinstance(payload, dict):
        return {key: jsonable(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [jsonable(value) for value in payload]
    if isinstance(payload, np.ndarray):
        return payload.tolist()
    if isinstance(payload, (np.floating, np.integer, np.bool_)):
        return payload.item()
    return payload
