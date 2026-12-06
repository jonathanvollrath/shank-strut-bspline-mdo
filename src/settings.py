from pathlib import Path
from dataclasses import dataclass
import yaml

# Path to project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Path to configuration file
CONFIG_PATH = PROJECT_ROOT / 'config' / 'config.yaml'

# Path to control points CSV file
CONTROL_POINTS_CSV = PROJECT_ROOT / 'data' / 'user' / 'control_points.csv'

# Path to holes CSV file
HOLES_CSV_PATH = PROJECT_ROOT / 'data' / 'user' / 'holes.csv'

# Path to mesh file
MESH_MSH_FILE = PROJECT_ROOT / 'data' / 'gen' / 'shank_strut.msh'
MESH_INP_FILE = PROJECT_ROOT / 'data' / 'gen' / 'shank_strut_mesh.inp'
ANALYSIS_DEF_INP_FILE = PROJECT_ROOT / 'data' / 'gen' / 'shank_strut_analysis.inp'

# Function to load default config path to external file
def load_config(config_path=CONFIG_PATH):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

@dataclass(frozen=True)
class RunPaths:
    """Resolved file locations for one pipeline run.

    A run couples a scenario configuration (control points, holes,
    material, loads, solver) with an output location. When ``run_name``
    is None the default (shank strut) output locations are used so the
    existing pipeline behavior is preserved exactly.
    """

    config_path: Path
    control_points_csv: Path
    holes_csv: Path | None
    output_dir: Path
    mesh_inp_file: Path
    analysis_inp_file: Path

def resolve_run_paths(
        config_path: str | Path = CONFIG_PATH,
        run_name: str | None = None) -> RunPaths:
    """Resolve the file locations for one scenario run.

    Scenario inputs are read from the configuration: ``geometry.
    control_points_csv`` and ``geometry.holes_csv`` are interpreted
    relative to the project root. When the keys are absent the shank
    strut defaults are used, so legacy configurations continue to
    resolve to the same files. An explicit ``holes_csv: null`` disables
    holes for the scenario.

    When ``run_name`` is given, per-run outputs are written to
    ``data/gen/<config stem>/<run_name>/`` so repeated designs (sweeps,
    optimizer iterations) never clobber each other. ``run_name=None``
    selects the default shank strut output locations.
    """

    config_path = Path(config_path)
    config = load_config(config_path)
    geometry = config.get("geometry", {}) or {}

    control_points_key = geometry.get("control_points_csv")
    control_points_csv = (
        PROJECT_ROOT / control_points_key
        if control_points_key
        else CONTROL_POINTS_CSV
    )

    if "holes_csv" in geometry:
        holes_value = geometry["holes_csv"]
        holes_csv = PROJECT_ROOT / holes_value if holes_value else None
    else:
        holes_csv = HOLES_CSV_PATH

    if run_name is None:
        output_dir = MESH_INP_FILE.parent
        mesh_inp_file = MESH_INP_FILE
        analysis_inp_file = ANALYSIS_DEF_INP_FILE
    else:
        scenario = config_path.stem
        output_dir = PROJECT_ROOT / "data" / "gen" / scenario / run_name
        mesh_inp_file = output_dir / "mesh.inp"
        analysis_inp_file = output_dir / "analysis.inp"

    return RunPaths(
        config_path=config_path,
        control_points_csv=Path(control_points_csv),
        holes_csv=holes_csv,
        output_dir=Path(output_dir),
        mesh_inp_file=Path(mesh_inp_file),
        analysis_inp_file=Path(analysis_inp_file),
    )