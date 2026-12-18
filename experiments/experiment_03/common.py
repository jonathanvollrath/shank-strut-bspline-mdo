"""Shared utilities for experiment 03.

Path management, experiment configuration loading and result
serialization, mirroring the layout of experiments 01/02 so the three
experiments can be compared directly.  The tested volume projection
and feasible active-set QP of experiment 02 are imported from its
directory (doc section 12: "Reuse Experiment 02's tested volume
projection, feasible QP, optimizer and line search").
"""
from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
EXPERIMENT_02_DIR = EXPERIMENT_DIR.parent / "experiment_02"
RESULTS_DIR = EXPERIMENT_DIR / "results"
DATA_DIR = RESULTS_DIR / "data"
FIGURES_DIR = RESULTS_DIR / "figures"
RUNS_DIR = RESULTS_DIR / "runs"
GEN_DIR = EXPERIMENT_DIR / "gen"

# experiment_03's own modules resolve first; experiment_02's leaf
# modules (qp.py, projection.py - no local imports) resolve after.
# Entries are removed and re-inserted so the order is deterministic
# regardless of prior sys.path state.
for _path in (str(PROJECT_ROOT), str(EXPERIMENT_02_DIR),
              str(EXPERIMENT_DIR)):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

CANTILEVER_CONFIG = PROJECT_ROOT / "config" / "cantilever.yaml"
EXPERIMENT_CONFIG = EXPERIMENT_DIR / "config.yaml"


def load_experiment_config(path: Path = EXPERIMENT_CONFIG) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def ensure_result_dirs() -> None:
    for directory in (DATA_DIR, FIGURES_DIR, RUNS_DIR, GEN_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def results_path(filename: str) -> Path:
    ensure_result_dirs()
    return DATA_DIR / filename


def figures_path(filename: str) -> Path:
    ensure_result_dirs()
    return FIGURES_DIR / filename


def run_dir(mesh: str, m: int, seed: str, method: str) -> Path:
    """Per-run output directory, doc section 11 layout.

    ``results/runs/<mesh>/m<m>/<seed>/<method>/``
    """

    path = RUNS_DIR / str(mesh) / f"m{m}" / str(seed) / str(method)
    path.mkdir(parents=True, exist_ok=True)
    (path / "figures").mkdir(parents=True, exist_ok=True)
    return path


def save_json(filename: str, payload: Any) -> Path:
    path = results_path(filename)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_json(filename: str) -> Any:
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))


def save_json_at(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def save_csv(
        filename: str | Path,
        rows: Sequence[dict[str, Any]],
        fieldnames: Iterable[str] | None = None) -> Path | None:
    if not rows:
        return None
    path = Path(filename)
    if path.parent != DATA_DIR:
        path.parent.mkdir(parents=True, exist_ok=True)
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
        return "; ".join(
            f"{key}={fmt(item, digits)}" for key, item in value.items()
        )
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


def os_cpu_count() -> int:
    import os

    return os.cpu_count() or 1


def peak_rss_mb() -> float | None:
    """Best-effort peak resident set size of this process [MB]."""

    try:  # pragma: no cover - platform specific
        import psutil  # type: ignore

        return float(
            psutil.Process().memory_full_info().peak_wset / 1e6
        ) if sys.platform == "win32" else float(
            psutil.Process().memory_info().rss / 1e6
        )
    except Exception:
        pass
    try:  # pragma: no cover - platform specific
        import ctypes

        if sys.platform != "win32":
            return None

        class _Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        psapi = ctypes.WinDLL("psapi")
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_Counters),
            ctypes.c_uint32,
        ]
        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb
        )
        if ok:
            return float(counters.PeakWorkingSetSize / 1e6)
    except Exception:
        pass
    return None


def environment_info() -> dict[str, Any]:
    """Record hardware, language and library versions (doc section 11)."""

    import scipy

    from src.settings import load_config

    config = load_config(CANTILEVER_CONFIG)
    executable = str(config["solver"]["executable"])
    ccx_version = "unknown"
    try:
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

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "calculix": ccx_version,
        "calculix_executable": executable,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os_cpu_count(),
    }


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


class PhaseTimer:
    """Cumulative wall-time accounting per phase (doc section 11)."""

    def __init__(self):
        self.times: dict[str, float] = {}

    @contextmanager
    def phase(self, key: str):
        started = _perf_counter()
        try:
            yield
        finally:
            self.times[key] = self.times.get(key, 0.0) + (
                _perf_counter() - started
            )

    def as_dict(self) -> dict[str, float]:
        return {key: float(value) for key, value in self.times.items()}


def _perf_counter() -> float:
    import time

    return time.perf_counter()
