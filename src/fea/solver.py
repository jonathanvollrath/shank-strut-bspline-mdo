import shutil
import subprocess
from pathlib import Path
from dataclasses import dataclass

from src.settings import ANALYSIS_DEF_INP_FILE, load_config


class SolverError(RuntimeError):
    """Raised when a solver run fails or reports errors."""


class SolverNotFoundError(SolverError):
    """Raised when the configured solver executable cannot be found."""


@dataclass(frozen=True)
class SolverRun:
    """Record of a completed solver run for one analysis deck."""

    job_name: str
    job_dir: Path
    returncode: int
    stdout: str
    stderr: str
    frd_file: Path
    dat_file: Path
    sta_file: Path


def resolve_executable(executable: str) -> str:
    """Resolve the solver executable to a runnable path.

    Accepts either a full path to the executable or a bare name that
    is looked up on the PATH.
    """

    candidate = Path(executable)
    if candidate.exists():
        return str(candidate.resolve())

    resolved = shutil.which(executable)
    if resolved:
        return resolved

    raise SolverNotFoundError(
        f"Solver executable '{executable}' not found. Install CalculiX "
        "(ccx) and set solver.executable in config/config.yaml to the "
        "executable name or its full path."
    )


def run_analysis(
    inp_path: str | Path = ANALYSIS_DEF_INP_FILE,
    config=load_config(),
) -> SolverRun:
    """Run a single CalculiX analysis on the generated deck.

    The solver is invoked as ``ccx <job name>`` in the deck's directory.
    CalculiX return codes are not reliable on all builds, so success is
    validated from the .sta file ("Job finished") and the .dat file and
    solver output (no ``*ERROR`` entries) instead.
    """

    solver_config = config["solver"]
    executable = resolve_executable(solver_config["executable"])
    timeout = float(solver_config.get("timeout", 600))

    inp_path = Path(inp_path)
    job_name = inp_path.stem
    job_dir = inp_path.parent

    try:
        process = subprocess.run(
            [executable, job_name],
            cwd=job_dir,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise SolverError(
            f"CalculiX run for job '{job_name}' exceeded the timeout of "
            f"{timeout:g} s."
        ) from exc

    frd_file = job_dir / f"{job_name}.frd"
    dat_file = job_dir / f"{job_name}.dat"
    sta_file = job_dir / f"{job_name}.sta"

    dat_text = dat_file.read_text(errors="replace") if dat_file.exists() else ""
    sta_text = sta_file.read_text(errors="replace") if sta_file.exists() else ""

    error_lines = [
        line.strip()
        for line in (dat_text + "\n" + process.stdout).splitlines()
        if line.strip().upper().startswith("*ERROR")
    ]

    # Depending on the build, ccx reports completion in the .sta file
    # or only on stdout.
    finished = (
        "Job finished" in sta_text
        or "Job finished" in process.stdout
    )

    if not finished or error_lines:
        details = (
            "\n".join(error_lines)
            if error_lines
            else "no 'Job finished' entry found in the .sta file."
        )
        raise SolverError(
            f"CalculiX run failed for job '{job_name}'.\n"
            f"Details: {details}\n"
            f"--- solver stdout (tail) ---\n{process.stdout[-2000:]}\n"
            f"--- solver stderr (tail) ---\n{process.stderr[-2000:]}"
        )

    if not frd_file.exists():
        raise SolverError(
            f"CalculiX reported success for job '{job_name}' but wrote no "
            f"results file: {frd_file}"
        )

    print(
        f"Solver finished job '{job_name}' "
        f"(returncode {process.returncode})."
    )

    return SolverRun(
        job_name=job_name,
        job_dir=job_dir,
        returncode=process.returncode,
        stdout=process.stdout,
        stderr=process.stderr,
        frd_file=frd_file,
        dat_file=dat_file,
        sta_file=sta_file,
    )
