import re
from pathlib import Path
from dataclasses import dataclass

from src.fea.physical_grouping import GmshPhysicalGroups
from src.settings import ANALYSIS_DEF_INP_FILE, load_config

@dataclass(frozen=True)
class BoundaryConstraint:
    name: str
    node_group: str
    dofs: tuple[int, ...]

def group_dofs_into_ranges(dofs: tuple[int, ...]) -> list[tuple[int, int]]:
    """Group sorted DOF numbers into inclusive (first, last) ranges."""

    sorted_dofs = sorted(set(dofs))
    ranges: list[tuple[int, int]] = []
    start = previous = sorted_dofs[0]

    for dof in sorted_dofs[1:]:
        if dof == previous + 1:
            previous = dof
        else:
            ranges.append((start, previous))
            start = previous = dof

    ranges.append((start, previous))
    return ranges

def configure_constraints(
    physical_groups: GmshPhysicalGroups,
    config=load_config(),
) -> list[BoundaryConstraint]:
    """Build the boundary constraints defined in the config file.

    Each entry under analysis.constraints names a node group (which
    must match a physical group, i.e. an NSET in the exported mesh)
    and the DOFs to fix.
    """

    constraints_config = config["analysis"]["constraints"]

    known_groups = {
        physical_groups.structure.name,
        physical_groups.symmetry.name,
        *(group.name for group in physical_groups.holes_by_id.values()),
    }
    if physical_groups.all_holes is not None:
        known_groups.add(physical_groups.all_holes.name)

    boundary_constraints: list[BoundaryConstraint] = []

    for name, constraint_data in constraints_config.items():

        node_group = constraint_data["node_group"]

        if node_group not in known_groups:
            raise ValueError(
                f"Node group '{node_group}' for constraint '{name}' does not "
                f"match any physical group in the model. Available groups: "
                f"{sorted(known_groups)}."
            )

        dofs = tuple(int(dof) for dof in constraint_data["dofs"])

        if not dofs or any(dof < 1 or dof > 6 for dof in dofs):
            raise ValueError(
                f"Constraint '{name}' has invalid DOFs {dofs}. DOFs must be "
                "integers between 1 and 6."
            )

        boundary_constraints.append(
            BoundaryConstraint(
                name=name,
                node_group=node_group,
                dofs=dofs,
            )
        )

    return boundary_constraints

def write_constraints(
    boundary_constraints: list[BoundaryConstraint],
    inp_path: str | Path = ANALYSIS_DEF_INP_FILE,
) -> None:
    """Write the generated constraints block into the analysis deck.

    Boundary conditions are history data in CalculiX and must appear
    inside the *STEP ... *END STEP block (the step writer leaves a
    constraints placeholder there for this block to replace).
    """

    inp_path = Path(inp_path)
    text = inp_path.read_text()

    constraint_cards = ""
    for constraint in boundary_constraints:
        constraint_cards += (
            f"** {constraint.name.upper()} CONSTRAINTS\n"
            "*BOUNDARY\n"
        )
        for first, last in group_dofs_into_ranges(constraint.dofs):
            constraint_cards += f"{constraint.node_group}, {first}, {last}\n"
        constraint_cards += "\n"

    generated_block = f"""\
** --------------------------------------------------
** BEGIN GENERATED CONSTRAINTS
** --------------------------------------------------
{constraint_cards.rstrip()}

** --------------------------------------------------
** END GENERATED CONSTRAINTS
** --------------------------------------------------
    """

    block_pattern = re.compile(
        r"\*\* --------------------------------------------------\s*"
        r"\*\* BEGIN GENERATED CONSTRAINTS.*?"
        r"\*\* END GENERATED CONSTRAINTS\s*"
        r"\*\* --------------------------------------------------\s*",
        flags=re.DOTALL,
    )

    if block_pattern.search(text):
        text = block_pattern.sub(
            generated_block.rstrip() + "\n\n",
            text,
            count=1
        )
    else:
        # Boundary conditions are history data: insert directly after
        # *STATIC when a step exists (the step writer normally leaves a
        # constraints placeholder inside the step for this block to
        # replace).
        static_match = re.search(
            r"(?im)^\s*\*STATIC\b[^\n]*\n",
            text,
        )

        if static_match:
            insert_index = static_match.end()

            text = (
                text[:insert_index]
                + generated_block.rstrip()
                + "\n"
                + text[insert_index:].lstrip()
            )
        else:
            text = (
                text.rstrip()
                + "\n\n"
                + generated_block.rstrip()
            )

    inp_path.write_text(text.rstrip() + "\n", encoding="utf-8")
