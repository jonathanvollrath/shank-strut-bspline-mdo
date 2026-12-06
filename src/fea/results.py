from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pyvista as pv


@dataclass(frozen=True)
class AnalysisResults:
    """Scalar metrics extracted from one solver run.

    Node numbers below refer to nodes of the generated C3D6 wedge
    mesh: bottom nodes keep the 2D mesh node numbers and top nodes
    are the 2D node numbers plus the wedge mesh node number offset.
    """

    frd_file: Path
    vtu_file: Path
    num_nodes: int
    num_cells: int
    max_deflection: float
    max_deflection_node: int
    displacement_at_max: np.ndarray
    max_von_mises: float | None
    max_von_mises_node: int | None


def _find_data_key(data, candidates: set[str]) -> str | None:
    """Find the first data key matching any candidate (case-insensitive)."""

    for key in data:
        if key.strip().lower() in candidates:
            return key
    return None


def _normalize_frd_line_endings(frd_path: Path) -> None:
    """Rewrite CRLF line endings in a .frd file as LF.

    Some Windows builds of CalculiX write .frd files with CRLF endings,
    which the ccx2paraview reader does not handle correctly (its
    seek-back arithmetic assumes LF endings).
    """

    data = frd_path.read_bytes()
    if b"\r\n" in data:
        frd_path.write_bytes(data.replace(b"\r\n", b"\n"))


def convert_frd_to_vtu(frd_path: str | Path) -> Path:
    """Convert a CalculiX .frd results file to .vtu using ccx2paraview."""

    from ccx2paraview import Converter

    frd_path = Path(frd_path)
    _normalize_frd_line_endings(frd_path)

    vtu_path = frd_path.with_suffix(".vtu")
    Converter(str(frd_path), ["vtu"]).run()

    if not vtu_path.exists():
        raise RuntimeError(
            f"ccx2paraview did not produce the expected results file: {vtu_path}"
        )

    return vtu_path


def von_mises_stress(stress: np.ndarray) -> np.ndarray:
    """Compute von Mises stress from (n, 6) [sxx, syy, szz, sxy, syz, sxz]."""

    if stress.ndim != 2 or stress.shape[1] < 6:
        raise ValueError(
            f"Stress data must have shape (n, 6), got {stress.shape}."
        )

    sxx, syy, szz = stress[:, 0], stress[:, 1], stress[:, 2]
    sxy, syz, sxz = stress[:, 3], stress[:, 4], stress[:, 5]

    return np.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * (sxy**2 + syz**2 + sxz**2)
    )


def extract_results(
    frd_path: str | Path,
    vtu_path: str | Path | None = None,
) -> AnalysisResults:
    """Extract displacement and stress metrics from a CalculiX run.

    The .frd file is converted to .vtu first (unless a vtu path is
    given). Displacements are in mm and stresses in MPa (model units).
    The max von Mises stress is computed here from the stress components
    rather than taken from the converter's derived array.
    """
    frd_path = Path(frd_path)
    if vtu_path is None:
        vtu_path = convert_frd_to_vtu(frd_path)
    vtu_path = Path(vtu_path)

    grid = pv.read(str(vtu_path))

    disp_key = _find_data_key(grid.point_data, {"u", "disp"})
    if disp_key is None:
        raise ValueError(
            f"No displacement data found in {vtu_path}. "
            f"Available point data: {list(grid.point_data)}."
        )
    displacement = np.asarray(grid.point_data[disp_key], dtype=float)

    magnitudes = np.linalg.norm(displacement, axis=1)
    max_deflection_node = int(np.argmax(magnitudes))

    max_von_mises: float | None = None
    max_von_mises_node: int | None = None

    stress_key = _find_data_key(grid.point_data, {"s", "stress"})
    if stress_key is not None:
        stress = np.asarray(grid.point_data[stress_key], dtype=float)
        mises = von_mises_stress(stress)
        max_von_mises_node = int(np.argmax(mises))
        max_von_mises = float(mises[max_von_mises_node])
    else:
        mises_key = _find_data_key(grid.point_data, {"s_mises", "mises"})
        if mises_key is not None:
            mises = np.ravel(
                np.asarray(grid.point_data[mises_key], dtype=float)
            )
            max_von_mises_node = int(np.argmax(mises))
            max_von_mises = float(mises[max_von_mises_node])

    return AnalysisResults(
        frd_file=frd_path,
        vtu_file=vtu_path,
        num_nodes=int(grid.n_points),
        num_cells=int(grid.n_cells),
        max_deflection=float(magnitudes[max_deflection_node]),
        max_deflection_node=max_deflection_node,
        displacement_at_max=displacement[max_deflection_node].copy(),
        max_von_mises=max_von_mises,
        max_von_mises_node=max_von_mises_node,
    )


def visualize_deformation(
    vtu_path: str | Path,
    displacement_scale: float = 20.0,
) -> None:
    """Plot the undeformed shape and the scaled deformed shape."""

    grid = pv.read(str(vtu_path))

    disp_key = _find_data_key(grid.point_data, {"u", "disp"})
    if disp_key is None:
        raise ValueError(
            f"No displacement data found in {vtu_path}. "
            f"Available point data: {list(grid.point_data)}."
        )

    displacement = np.asarray(grid.point_data[disp_key], dtype=float)
    grid["displacement"] = displacement
    grid["displacement_magnitude"] = np.linalg.norm(displacement, axis=1)

    warped = grid.warp_by_vector("displacement", factor=displacement_scale)

    plotter = pv.Plotter(title="Shank strut static analysis - deformed shape")
    plotter.add_mesh(
        grid,
        style="wireframe",
        color="gray",
        opacity=0.35,
        label="undeformed",
    )
    plotter.add_mesh(
        warped,
        scalars="displacement_magnitude",
        cmap="viridis",
        label=f"deformed (scale x{displacement_scale:g})",
    )
    plotter.add_legend()
    plotter.show()
