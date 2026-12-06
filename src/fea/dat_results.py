"""Parse CalculiX ``.dat`` ``*NODE PRINT`` output, keyed by node number.

This is the standardized results path for the optimization loop and the
analytical stiffness sensitivity work
(``docs/analytical_stiffness_sensitivity_C3D6.md`` section 5.3):
``*NODE PRINT, NSET=...`` writes nodal data to the ``.dat`` file with
explicit node numbers, which the wedge mesh keeps identical to the 2D
mesh node numbers (bottom) and 2D + offset (top).

The parser is deliberately robust to the exact .dat header wording of
different CalculiX builds: any line containing ``for set <NAME>``
closes the current block; if that line also names a known quantity
(``displacement(s)`` -> ``U``, ``force(s)`` -> ``RF``), a new block is
opened.  Data rows are lines whose first token parses as an integer
node number followed by floats; everything else (column headers,
blank lines, unrelated sections) is skipped.  When the same
quantity/set combination appears more than once (e.g. per increment),
the last block is returned.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Quantity keyword -> canonical output name.  Checked in order.
_QUANTITY_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("displacement", "U"),
    ("force", "RF"),
)

_HEADER_FOR_SET = re.compile(r"for\s+set\s+(\S+)", re.IGNORECASE)


@dataclass(frozen=True)
class NodePrintBlock:
    """One parsed *NODE PRINT block."""

    quantity: str  # canonical name, e.g. "U" or "RF"
    nset: str      # lowercased set name
    values: dict[int, np.ndarray]  # node number -> components


@dataclass(frozen=True)
class DatResults:
    """All *NODE PRINT blocks of one solver run."""

    blocks: tuple[NodePrintBlock, ...]

    def get(self, quantity: str, nset: str) -> dict[int, np.ndarray]:
        """Values of the last block matching quantity and set name."""

        quantity = quantity.upper()
        nset = str(nset).strip().lower()

        matched: NodePrintBlock | None = None
        for block in self.blocks:
            if block.quantity == quantity and block.nset == nset:
                matched = block

        if matched is None:
            available = [
                (block.quantity, block.nset) for block in self.blocks
            ]
            raise KeyError(
                f"No '{quantity}' block for node set '{nset}' in the .dat "
                f"file. Available blocks: {available}."
            )

        return matched.values


def read_dat_results(dat_path: str | Path) -> DatResults:
    """Parse the *NODE PRINT blocks of a CalculiX .dat file."""

    text = Path(dat_path).read_text(errors="replace")

    blocks: list[NodePrintBlock] = []
    current: NodePrintBlock | None = None

    for line in text.splitlines():
        header_match = _HEADER_FOR_SET.search(line)
        if header_match:
            if current is not None:
                blocks.append(current)
                current = None

            quantity = None
            lowered = line.lower()
            for keyword, name in _QUANTITY_KEYWORDS:
                if keyword in lowered:
                    quantity = name
                    break

            if quantity is not None:
                current = NodePrintBlock(
                    quantity=quantity,
                    nset=header_match.group(1).strip().lower(),
                    values={},
                )
            continue

        if current is None:
            continue

        tokens = line.split()
        if not tokens:
            continue

        try:
            node = int(tokens[0])
            values = [float(token) for token in tokens[1:]]
        except ValueError:
            # Column header or other non-data line.
            continue

        if not values:
            continue

        current.values[node] = np.asarray(values, dtype=float)

    if current is not None:
        blocks.append(current)

    return DatResults(blocks=tuple(blocks))


def reaction_sum(
        dat_results: DatResults,
        nset: str,
        component: int = 1) -> float:
    """Sum one component (1=x, 2=y, 3=z) of the RF values of a set."""

    values = dat_results.get("RF", nset)
    return float(sum(v[component - 1] for v in values.values()))
