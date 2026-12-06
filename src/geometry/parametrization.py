"""Tied control-point design-variable parameterization.

Implements the design-variable mapping for the cantilever verification
case (``testing/cantilever_optimization.md`` section 2): every control
point moves only vertically, tied to a single scalar ``p`` through

    y_ij(p) = y_ij(0) + (2 j / (n_v - 1) - 1) * p    (design points only)

The rule reproduces the control-point table of the test document
exactly for a 4x4 net (dy/dp = -1, -1/3, +1/3, +1 for j = 0..3).

This module is also the natural home for the design-variable records
required by the analytical stiffness sensitivity work
(``docs/analytical_stiffness_sensitivity_C3D6.md`` sections 3.2 and
4.2): the design mask and per-point sensitivity ``dP/dp`` are the
design-velocity inputs of that specification, and the CSV loader keeps
the ``is_design_var`` metadata that the plain control-net importer
discards.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LINEAR_RAMP_V = "linear_ramp_v"

_TRUE_VALUES = {"true", "t", "yes", "y", "1"}
_FALSE_VALUES = {"false", "f", "no", "n", "0"}


def _parse_design_flag(value) -> bool:
    text = str(value).strip().lower()
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    raise ValueError(f"Invalid is_design_var entry: {value!r}")


@dataclass(frozen=True)
class ControlNetDesignData:
    """Control net plus the design metadata kept from the CSV."""

    surface_id: str
    ctrl_net: np.ndarray   # (n_u, n_v, 3) baseline coordinates
    is_design: np.ndarray  # (n_u, n_v) bool, membership in the tied design
    point_ids: np.ndarray  # (n_u, n_v) object, unique identifiers
    u_tags: np.ndarray     # (n_u, n_v) object, optional labels
    v_tags: np.ndarray     # (n_u, n_v) object, optional labels


def load_control_net_design_data(
        csv_path: str | Path) -> ControlNetDesignData:
    """Load a control-point CSV, keeping the design-variable metadata."""

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    required_columns = {"u_index", "v_index", "x", "y", "z", "is_design_var"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required control point columns: {sorted(missing)}"
        )

    surface_id = (
        str(df["surface_id"].iloc[0]).strip()
        if "surface_id" in df.columns
        else "surface"
    )

    u_index = df["u_index"].to_numpy(dtype=int)
    v_index = df["v_index"].to_numpy(dtype=int)
    n_u = int(np.unique(u_index).size)
    n_v = int(np.unique(v_index).size)

    ctrl_net = np.full((n_u, n_v, 3), np.nan)
    is_design = np.zeros((n_u, n_v), dtype=bool)
    point_ids = np.empty((n_u, n_v), dtype=object)
    u_tags = np.empty((n_u, n_v), dtype=object)
    v_tags = np.empty((n_u, n_v), dtype=object)

    for row_i, (i, j) in enumerate(zip(u_index, v_index, strict=True)):
        if not (0 <= i < n_u and 0 <= j < n_v):
            raise ValueError(
                f"Control point index ({i}, {j}) outside the net shape "
                f"({n_u}, {n_v})."
            )
        if not np.isnan(ctrl_net[i, j, 0]):
            raise ValueError(
                f"Duplicate control point for indices (u={i}, v={j})."
            )
        ctrl_net[i, j] = df[["x", "y", "z"]].iloc[row_i].to_numpy(dtype=float)
        is_design[i, j] = _parse_design_flag(df["is_design_var"].iloc[row_i])

        point_id = (
            df["point_id"].iloc[row_i]
            if "point_id" in df.columns
            else f"cp_u{i:02d}_v{j:02d}"
        )
        point_ids[i, j] = str(point_id)

        u_tags[i, j] = (
            "" if "u_tag" not in df.columns or pd.isna(df["u_tag"].iloc[row_i])
            else str(df["u_tag"].iloc[row_i])
        )
        v_tags[i, j] = (
            "" if "v_tag" not in df.columns or pd.isna(df["v_tag"].iloc[row_i])
            else str(df["v_tag"].iloc[row_i])
        )

    if np.isnan(ctrl_net).any():
        raise ValueError(
            "Incomplete control net: the CSV does not define every "
            f"(u_index, v_index) pair of the {n_u}x{n_v} net."
        )

    return ControlNetDesignData(
        surface_id=surface_id,
        ctrl_net=ctrl_net,
        is_design=is_design,
        point_ids=point_ids,
        u_tags=u_tags,
        v_tags=v_tags,
    )


@dataclass(frozen=True)
class TiedParameterization:
    """Scalar design variable tied to control-point coordinates.

    ``dP_dp`` holds d(axis coordinate)/dp per control point and is zero
    for non-design points, so ``evaluate`` only moves points that are
    part of the tied design.
    """

    variable: str
    axis: str
    bounds: tuple[float, float]
    design: ControlNetDesignData
    dP_dp: np.ndarray  # (n_u, n_v)

    def evaluate(self, p: float) -> np.ndarray:
        """Control net for the design variable value ``p``."""

        net = self.design.ctrl_net.copy()
        if self.axis == "y":
            net[..., 1] = net[..., 1] + self.dP_dp * float(p)
        else:
            raise NotImplementedError(
                f"Parameterization axis '{self.axis}' is not supported; "
                "only 'y' is implemented."
            )
        return net


def load_parameterization(
        csv_path: str | Path,
        config: dict) -> TiedParameterization:
    """Build the tied parameterization from a CSV and scenario config."""

    optimization = config.get("optimization", {}) or {}
    parameterization = optimization.get("parameterization", {}) or {}

    variable = str(parameterization.get("variable", "p"))
    axis = str(parameterization.get("axis", "y"))
    rule = str(parameterization.get("rule", LINEAR_RAMP_V))
    bounds = tuple(float(b) for b in optimization.get("bounds", (-2.0, 2.0)))

    if len(bounds) != 2 or bounds[0] >= bounds[1]:
        raise ValueError(
            f"Invalid design variable bounds: {bounds}; expected "
            "(lower, upper) with lower < upper."
        )

    design = load_control_net_design_data(csv_path)

    if axis != "y":
        raise NotImplementedError(
            f"Parameterization axis '{axis}' is not supported; only 'y' "
            "is implemented."
        )

    n_u, n_v = design.ctrl_net.shape[0], design.ctrl_net.shape[1]

    if rule == LINEAR_RAMP_V:
        if n_v < 2:
            raise ValueError(
                "linear_ramp_v requires at least two control point rows "
                "in the v direction."
            )
        ramp = 2.0 * np.arange(n_v, dtype=float) / (n_v - 1) - 1.0
        dP_dp = design.is_design.astype(float) * ramp[np.newaxis, :]
    else:
        raise ValueError(
            f"Unknown parameterization rule '{rule}'; available rules: "
            f"[{LINEAR_RAMP_V}]."
        )

    return TiedParameterization(
        variable=variable,
        axis=axis,
        bounds=bounds,
        design=design,
        dP_dp=dP_dp,
    )


def export_control_net_csv(
        parameterization: TiedParameterization,
        ctrl_net: np.ndarray,
        csv_path: str | Path) -> None:
    """Write a control net in the shank-strut CSV column format."""

    design = parameterization.design
    n_u, n_v = design.ctrl_net.shape[:2]

    lines = [
        "surface_id,u_index,v_index,point_id,x,y,z,is_design_var,u_tag,v_tag"
    ]
    for i in range(n_u):
        for j in range(n_v):
            x, y, z = ctrl_net[i, j]
            lines.append(
                f"{design.surface_id},{i},{j},{design.point_ids[i, j]},"
                f"{x:.12g},{y:.12g},{z:.12g},"
                f"{'true' if design.is_design[i, j] else 'false'},"
                f"{design.u_tags[i, j]},{design.v_tags[i, j]}"
            )

    Path(csv_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
