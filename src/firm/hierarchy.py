"""Aggregation structure: site -> plant -> zone -> ISO, and crossed groupings.

Forecasts made independently at each level of a fleet disagree with each other.
The site models sum to one number, the zone model says another, and the ISO
model says a third. Someone then has to decide which to act on, and in practice
that decision gets made differently by every downstream consumer - the trader
uses the zone number, the scheduler uses the site numbers, and the resulting
positions do not net.

Coherence is the constraint that removes the choice: every aggregate equals the
sum of its parts, by construction, so there is exactly one forecast of the
fleet. This module encodes the structure that makes the constraint expressible
as linear algebra, and :mod:`firm.reconcile` enforces it.

Two structures matter in practice, and both are representable here:

**Hierarchical.** Each series has one parent. A site belongs to one plant,
which sits in one zone, which belongs to one ISO. Build these with
:meth:`Hierarchy.from_paths`.

**Grouped (crossed).** Series aggregate several ways at once - by zone *and* by
technology *and* by interconnection queue status - and the groupings are not
nested. A wind site is in both "ERCOT West" and "all wind", and neither
contains the other. Build these with :meth:`Hierarchy.grouped`.

The distinction is not cosmetic. A grouped structure has aggregates that no
single ordering of levels can produce, so code that assumes a tree quietly
drops constraints. Everything below treats the structure as a column space
rather than a tree, which handles both.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Hierarchy"]


@dataclass
class Hierarchy:
    """An aggregation structure defined by parent-to-children assignments.

    Parameters
    ----------
    leaves:
        Names of bottom-level series - the individual sites. These are the only
        series that are forecast independently in a bottom-up workflow, and the
        only ones whose values determine every other series.
    parents:
        Mapping of aggregate name to the list of names it sums. Children may be
        leaves *or other aggregates*, so a four-level fleet is expressed by
        chaining: plants list sites, zones list plants, the ISO lists zones.
    capacity:
        Optional nameplate rating per leaf, in megawatts. Carried rather than
        required, because almost every diagnostic worth reporting on a
        renewable fleet is per-unit: a 40 MW error at a 2 GW zone and a 40 MW
        error at a 50 MW site are not the same event, and raw megawatt metrics
        rank the fleet by size instead of by skill.

    Examples
    --------
    >>> h = Hierarchy(
    ...     leaves=["s1", "s2", "s3"],
    ...     parents={"north": ["s1", "s2"], "south": ["s3"]},
    ... )
    >>> h.summing_matrix().shape
    (5, 3)

    Chained, for a deeper fleet:

    >>> deep = Hierarchy(
    ...     leaves=["s1", "s2", "s3"],
    ...     parents={
    ...         "iso": ["north", "south"],
    ...         "north": ["s1", "s2"],
    ...         "south": ["s3"],
    ...     },
    ... )
    >>> deep.level_of("iso"), deep.level_of("north"), deep.level_of("s1")
    (2, 1, 0)
    """

    leaves: list[str]
    parents: dict[str, list[str]]
    capacity: dict[str, float] | None = None
    _members: dict[str, tuple[int, ...]] = field(default_factory=dict, init=False, repr=False)
    _levels: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _order: dict[str, int] = field(default_factory=dict, init=False, repr=False)

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        if len(set(self.leaves)) != len(self.leaves):
            dupes = sorted({n for n in self.leaves if self.leaves.count(n) > 1})
            raise ValueError(f"duplicate leaf names: {dupes}")
        clash = set(self.leaves) & set(self.parents)
        if clash:
            raise ValueError(
                f"names used as both leaf and aggregate: {sorted(clash)}; an aggregate that "
                "is also a leaf would appear twice in S and make the structure singular"
            )

        known = set(self.leaves) | set(self.parents)
        unknown = {c for kids in self.parents.values() for c in kids} - known
        if unknown:
            raise ValueError(f"parents reference unknown series: {sorted(unknown)}")
        for name, kids in self.parents.items():
            if not kids:
                raise ValueError(f"aggregate {name!r} has no children")
            if name in kids:
                raise ValueError(f"aggregate {name!r} lists itself as a child")

        self._resolve()

    def _resolve(self) -> None:
        """Expand every aggregate to its leaf membership, detecting cycles.

        Depth-first with an explicit in-progress set. A cycle in the parent map
        is not a hypothetical: it is what a mis-specified configuration file
        looks like, and without this check it surfaces as a stack overflow
        thousands of frames deep.
        """
        pos = {name: i for i, name in enumerate(self.leaves)}
        members: dict[str, tuple[int, ...]] = {n: (i,) for n, i in pos.items()}
        levels: dict[str, int] = dict.fromkeys(self.leaves, 0)
        visiting: set[str] = set()

        def resolve(name: str) -> tuple[int, ...]:
            if name in members:
                return members[name]
            if name in visiting:
                raise ValueError(f"cycle in the parent map at {name!r}")
            visiting.add(name)
            idx: set[int] = set()
            depth = 0
            for kid in self.parents[name]:
                idx.update(resolve(kid))
                depth = max(depth, levels[kid] + 1)
            visiting.discard(name)
            members[name] = tuple(sorted(idx))
            levels[name] = depth
            return members[name]

        for name in self.parents:
            resolve(name)
        self._members, self._levels = members, levels

        # Row order is fixed here, once: aggregates deepest-first (so a
        # printed vector reads top-down), stable within a level, then leaves.
        declared = {name: i for i, name in enumerate(self.parents)}
        aggregates = sorted(self.parents, key=lambda n: (-levels[n], declared[n]))
        self._order = {name: i for i, name in enumerate([*aggregates, *self.leaves])}

    @classmethod
    def from_paths(
        cls,
        paths: Mapping[str, Sequence[str]],
        *,
        capacity: Mapping[str, float] | None = None,
        separator: str = "/",
    ) -> Hierarchy:
        """Build a nested hierarchy from one ancestry path per leaf.

        ``paths`` maps each leaf to its ancestors from the top down, which is
        how fleet metadata actually arrives - a row per site with columns for
        ISO, zone and plant.

        >>> h = Hierarchy.from_paths({
        ...     "s1": ["ERCOT", "West", "Roscoe"],
        ...     "s2": ["ERCOT", "West", "Roscoe"],
        ...     "s3": ["ERCOT", "South", "Papalote"],
        ... })
        >>> h.n_series, h.n_leaves
        (8, 3)
        >>> h.level_names(3)
        ['ERCOT']

        Ancestor names are qualified by their own path, so two plants named
        "Unit 1" under different zones stay distinct. Without that, the
        structure silently merges them and a reconciled forecast redistributes
        output between unrelated assets.
        """
        parents: dict[str, list[str]] = {}
        for leaf, ancestry in paths.items():
            if not ancestry:
                raise ValueError(f"leaf {leaf!r} has an empty ancestry path")
            qualified = [separator.join(ancestry[: i + 1]) for i in range(len(ancestry))]
            chain = [*qualified, leaf]
            for parent, child in zip(chain[:-1], chain[1:], strict=True):
                kids = parents.setdefault(parent, [])
                if child not in kids:
                    kids.append(child)

        # Roots first so ``names`` reads top-down; stable within a level.
        depth_of = {name: name.count(separator) for name in parents}
        ordered = dict(sorted(parents.items(), key=lambda kv: (depth_of[kv[0]], kv[0])))
        return cls(
            leaves=list(paths),
            parents=ordered,
            capacity=dict(capacity) if capacity else None,
        )

    @classmethod
    def grouped(
        cls,
        attributes: Mapping[str, Mapping[str, str]],
        *,
        capacity: Mapping[str, float] | None = None,
        total: str | None = "total",
    ) -> Hierarchy:
        """Build a crossed (grouped) structure from leaf attributes.

        ``attributes`` maps each leaf to a dict of attribute name to value -
        ``{"s1": {"zone": "West", "tech": "wind"}}``. One aggregate is created
        per attribute value, plus an optional grand total.

        >>> h = Hierarchy.grouped({
        ...     "s1": {"zone": "West", "tech": "wind"},
        ...     "s2": {"zone": "West", "tech": "solar"},
        ...     "s3": {"zone": "South", "tech": "solar"},
        ... })
        >>> sorted(n for n in h.aggregates if n.startswith("tech="))
        ['tech=solar', 'tech=wind']

        These aggregates are not nested - ``zone=West`` and ``tech=solar``
        overlap at ``s2`` and neither contains the other - so the structure is
        a column space, not a tree. Reconciliation handles it unchanged;
        anything that walks parent links will not.
        """
        leaves = list(attributes)
        keys: list[str] = []
        for attrs in attributes.values():
            for k in attrs:
                if k not in keys:
                    keys.append(k)

        parents: dict[str, list[str]] = {}
        if total:
            parents[total] = list(leaves)
        for key in keys:
            values: list[str] = []
            for attrs in attributes.values():
                v = attrs.get(key)
                if v is not None and v not in values:
                    values.append(v)
            for value in values:
                name = f"{key}={value}"
                parents[name] = [lf for lf, a in attributes.items() if a.get(key) == value]
        return cls(
            leaves=leaves,
            parents=parents,
            capacity=dict(capacity) if capacity else None,
        )

    # ------------------------------------------------------------------
    # structure
    # ------------------------------------------------------------------
    @property
    def aggregates(self) -> list[str]:
        """Aggregate names, deepest level first, stable within a level."""
        return self.names[: len(self.parents)]

    @property
    def names(self) -> list[str]:
        """Aggregates then leaves - the row order of ``S``, and of everything
        this package takes or returns as a per-series vector."""
        return list(self._order)

    @property
    def n_series(self) -> int:
        return len(self.parents) + len(self.leaves)

    @property
    def n_leaves(self) -> int:
        return len(self.leaves)

    @property
    def depth(self) -> int:
        """Levels above the leaves. ``1`` for a flat two-level structure."""
        return max(self._levels.values(), default=0)

    def level_of(self, name: str) -> int:
        """``0`` for a leaf, ``1`` for a parent of leaves, and so on."""
        if name not in self._levels:
            raise KeyError(f"unknown series {name!r}")
        return self._levels[name]

    def level_names(self, level: int) -> list[str]:
        """Every series at one level, in ``names`` order."""
        return [n for n in self.names if self._levels[n] == level]

    def members(self, name: str) -> list[str]:
        """The leaves beneath ``name``. A leaf is its own only member."""
        if name not in self._members:
            raise KeyError(f"unknown series {name!r}")
        return [self.leaves[i] for i in self._members[name]]

    def index_of(self, name: str) -> int:
        """Row index of ``name`` in ``S`` and in every per-series vector."""
        if name not in self._order:
            raise KeyError(f"unknown series {name!r}")
        return self._order[name]

    # ------------------------------------------------------------------
    # matrices and values
    # ------------------------------------------------------------------
    def summing_matrix(self) -> np.ndarray:
        """``S`` such that ``all_series = S @ leaf_values``.

        Shape ``(n_series, n_leaves)``, rows in :attr:`names` order. Built once
        from resolved leaf membership, so chained and crossed structures cost
        the same as a flat one.
        """
        n_leaf = len(self.leaves)
        S = np.zeros((self.n_series, n_leaf))
        for row, name in enumerate(self.names):
            S[row, list(self._members[name])] = 1.0
        return S

    def aggregate(self, leaf_values: np.ndarray) -> np.ndarray:
        """Expand leaf values to every series. Accepts ``(n_leaves,)`` or
        ``(..., n_leaves)``, so a whole ensemble or horizon passes through in
        one call."""
        v = np.asarray(leaf_values, dtype=float)
        if v.shape[-1] != len(self.leaves):
            raise ValueError(f"expected {len(self.leaves)} leaf values, got {v.shape[-1]}")
        return v @ self.summing_matrix().T

    def capacity_vector(self) -> np.ndarray:
        """Nameplate capacity for every series, aggregates summed from leaves.

        Raises if capacity was not supplied, rather than defaulting to ones:
        a per-unit metric computed against a fabricated denominator is worse
        than no per-unit metric, because it looks dimensionless and is not.
        """
        if not self.capacity:
            raise ValueError("no capacity supplied; pass capacity= to Hierarchy")
        missing = set(self.leaves) - set(self.capacity)
        if missing:
            raise ValueError(f"capacity missing for leaves: {sorted(missing)}")
        leaf_mw = np.array([float(self.capacity[lf]) for lf in self.leaves])
        return self.summing_matrix() @ leaf_mw

    def coherence_error(self, y: np.ndarray) -> dict[str, float]:
        """Per-aggregate violation of its own summing constraint.

        The diagnostic to reach for when reconciliation "does nothing": if
        these are already zero, the base forecasts were coherent to begin with
        - usually because they were all generated bottom-up - and no
        reconciliation method can improve on them.
        """
        y = np.asarray(y, dtype=float)
        if y.shape[0] != self.n_series:
            raise ValueError(f"expected {self.n_series} values, got {y.shape[0]}")
        idx = self._order
        return {
            name: float(y[idx[name]] - sum(y[idx[m]] for m in self.members(name)))
            for name in self.aggregates
        }

    def describe(self) -> str:
        """A human-readable summary, for logs and notebook sanity checks."""
        lines = [
            f"Hierarchy: {self.n_series} series ({self.n_leaves} leaves, "
            f"{len(self.parents)} aggregates), depth {self.depth}"
        ]
        for level in range(self.depth, -1, -1):
            at = self.level_names(level)
            label = "leaves" if level == 0 else f"level {level}"
            shown = ", ".join(at[:6]) + (", ..." if len(at) > 6 else "")
            lines.append(f"  {label:>8}: {len(at):>4}  {shown}")
        if self.capacity:
            total = sum(self.capacity.values())
            lines.append(f"  capacity: {total:,.1f} MW nameplate")
        return "\n".join(lines)

    def __len__(self) -> int:
        return self.n_series

    def __contains__(self, name: object) -> bool:
        return name in self._levels
