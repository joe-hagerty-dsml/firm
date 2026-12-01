"""Site -> plant -> zone -> ISO aggregation structure.

Forecasts made independently at each level disagree with each other. The
summing matrix defined here is what later makes them coherent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Hierarchy:
    """A two-level-or-deeper aggregation defined by parent assignments.

    Parameters
    ----------
    leaves:
        Names of bottom-level series (individual sites).
    parents:
        Mapping of aggregate name -> list of leaf names it sums.
    """

    leaves: list[str]
    parents: dict[str, list[str]]

    def __post_init__(self) -> None:
        unknown = {c for kids in self.parents.values() for c in kids} - set(self.leaves)
        if unknown:
            raise ValueError(f"parents reference unknown leaves: {sorted(unknown)}")

    @property
    def names(self) -> list[str]:
        """Aggregates first, then leaves - the row order of ``S``."""
        return list(self.parents) + self.leaves

    def summing_matrix(self) -> np.ndarray:
        """``S`` such that ``all_levels = S @ leaf_values``."""
        n_leaf = len(self.leaves)
        pos = {name: i for i, name in enumerate(self.leaves)}
        rows = []
        for kids in self.parents.values():
            row = np.zeros(n_leaf)
            for kid in kids:
                row[pos[kid]] = 1.0
            rows.append(row)
        return np.vstack([np.array(rows).reshape(-1, n_leaf), np.eye(n_leaf)])
