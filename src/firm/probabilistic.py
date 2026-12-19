"""Coherent *probabilistic* forecasts, which is a stronger claim than coherent means.

Reconciling point forecasts is a solved problem with a clean theory. Reconciling
distributions is where the subject gets interesting, and where most
implementations quietly cheat.

The cheat is to reconcile the quantiles. It is tempting because the quantiles
are what a forecast is usually stored as, and the arithmetic goes through
without complaint. But **quantiles are not additive**. The 90th percentile of a
zone is not the sum of the 90th percentiles of its sites, because the sites do
not all reach their own 90th percentile in the same hour - that would require
perfect dependence. Summing them produces an interval far too wide at the
aggregate, and the numbers it produces are the quantiles of no joint
distribution at all. They cannot be sampled from, cannot be scored honestly,
and cannot be used in an optimization that needs a scenario tree.

What is additive is a *draw*. If every site's output in a particular simulated
future is known, the zone's output in that future is their sum. So the
construction used here is:

1. Generate an ensemble per series, by whatever method - analog ensembles at
   the sites, a different model at the zones. They need not agree.
2. Project each draw onto the coherent subspace, using the same :math:`P = SG`
   that reconciles point forecasts.
3. Treat the projected sample as the predictive distribution.

Quantiles taken from the result afterwards are coherent *because* they came
from a coherent joint distribution, rather than by having been forced to add
up. The dependence structure is inherited from the ensembles, which is why the
draws must be aligned across series - draw :math:`k` at a site and draw
:math:`k` at its zone must describe the same weather. Shuffling the draws
independently per series destroys exactly the information this relies on and
produces an aggregate distribution that is too narrow.

References
----------
Panagiotelis, A., Gamakumara, P., Athanasopoulos, G., & Hyndman, R. J. (2023).
Probabilistic forecast reconciliation: properties, evaluation and score
optimisation. *European Journal of Operational Research*, 306(2), 693-706.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from filt import crps_ensemble

from firm.hierarchy import Hierarchy
from firm.reconcile import METHODS, projection_matrix

__all__ = [
    "reconcile_ensembles",
    "EnsembleScore",
    "ProbabilisticStudy",
    "score_ensembles",
    "probabilistic_study",
]


def _check_ensembles(hierarchy: Hierarchy, ensembles: np.ndarray) -> np.ndarray:
    e = np.asarray(ensembles, dtype=float)
    if e.ndim != 3:
        raise ValueError(
            "ensembles must be (n_draws, n_periods, n_series); for a single period pass "
            "shape (n_draws, 1, n_series)"
        )
    if e.shape[2] != hierarchy.n_series:
        raise ValueError(
            f"expected {hierarchy.n_series} series in Hierarchy.names order, got {e.shape[2]}"
        )
    if e.shape[0] < 2:
        raise ValueError("a probabilistic forecast needs at least two draws")
    return e


def reconcile_ensembles(
    hierarchy: Hierarchy,
    ensembles: np.ndarray,
    *,
    method: str = "mint_shrink",
    residuals: np.ndarray | None = None,
) -> np.ndarray:
    """Project every draw onto the coherent subspace.

    Parameters
    ----------
    ensembles:
        ``(n_draws, n_periods, n_series)``, in :attr:`Hierarchy.names` order.
        Draw ``k`` must mean the same scenario in every series - see the module
        docstring on why.
    method, residuals:
        As :func:`firm.reconcile.reconcile`.

    Returns
    -------
    numpy.ndarray
        Same shape, coherent in every draw and therefore in every quantile
        derived from it.

    Notes
    -----
    One matrix product over the whole array, not a loop over draws or periods.
    At 500 draws, a year of hourly data and 50 series this is about 200 million
    multiply-adds - under a second - whereas the obvious loop takes minutes and
    recomputes the same pseudo-inverse 4.4 million times.
    """
    e = _check_ensembles(hierarchy, ensembles)
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    P = projection_matrix(hierarchy.summing_matrix(), method=method, residuals=residuals)
    return e @ P.T


@dataclass(frozen=True)
class EnsembleScore:
    """Probabilistic accuracy at one level of the hierarchy."""

    level: int
    n_series: int
    crps: float
    coverage_80: float
    width_80: float
    skill_vs_base: float = 0.0

    @property
    def coverage_gap(self) -> float:
        """Signed shortfall of the nominal 80% interval, in percentage points.

        Negative is overconfident. This is the number that decides whether a
        coherent forecast is usable: reconciliation can improve CRPS while
        tightening the intervals past what the errors justify, and a forecast
        that is sharper and no longer calibrated is not an improvement for
        anything downstream that sizes a reserve from it.
        """
        return 100.0 * (self.coverage_80 - 0.80)


@dataclass(frozen=True)
class ProbabilisticStudy:
    """Probabilistic scores for the base ensembles and each reconciliation."""

    hierarchy: Hierarchy
    base: dict[int, EnsembleScore]
    scores: dict[str, dict[int, EnsembleScore]]
    coherence_before: float
    """Mean absolute summing-constraint violation of the base ensembles'
    mean draw, averaged over aggregates and periods.

    Non-zero is the premise of the exercise - if it is zero, the ensembles
    were already coherent and nothing here applies. It is the mean rather
    than the worst case, and it is measured on the mean draw rather than on
    every draw, because the figure is a sanity check on whether there is
    anything to reconcile and not a bound on the incoherence."""

    def table(self) -> str:
        levels = sorted(self.base, reverse=True)
        header = f"{'method':<14}{'CRPS':>9}{'skill':>8}{'cov80':>8}{'width80':>9}" + "".join(
            f"{('L' + str(lv)) if lv else 'leaf':>9}" for lv in levels
        )
        lines = [
            f"Probabilistic reconciliation: {self.hierarchy.n_series} series",
            f"base ensembles violate coherence by {self.coherence_before:,.1f} MW on average",
            "",
            header,
            "-" * len(header),
        ]

        def row(name: str, scores: dict[int, EnsembleScore]) -> str:
            overall = float(np.mean([s.crps for s in scores.values()]))
            top = scores[levels[0]]
            skill = (
                "-"
                if name == "base"
                else f"{100 * (1 - overall / np.mean([s.crps for s in self.base.values()])):>6.1f}%"
            )
            return (
                f"{name:<14}{overall:>9.3f}{skill:>8}{100 * top.coverage_80:>7.1f}%"
                f"{top.width_80:>9.1f}" + "".join(f"{scores[lv].crps:>9.3f}" for lv in levels)
            )

        lines.append(row("base", self.base))
        for name, scores in self.scores.items():
            lines.append(row(name, scores))
        lines += [
            "-" * len(header),
            "CRPS in MW, averaged within a level then across levels so no level dominates.",
            "cov80 and width80 are the fleet-total interval - the series a reserve is sized from.",
        ]
        return "\n".join(lines)


def score_ensembles(
    hierarchy: Hierarchy,
    truth: np.ndarray,
    ensembles: np.ndarray,
    *,
    reference: dict[int, EnsembleScore] | None = None,
) -> dict[int, EnsembleScore]:
    """CRPS, 80% coverage and 80% width, broken out by level.

    CRPS is averaged within a level and the levels are reported separately
    rather than pooled. Pooling would weight the result by how many series each
    level has, which on a wide fleet means the leaves decide the answer - and
    the leaves are the level reconciliation changes least.
    """
    e = _check_ensembles(hierarchy, ensembles)
    y = np.asarray(truth, dtype=float)
    if y.shape != e.shape[1:]:
        raise ValueError(f"truth {y.shape} must match ensembles {e.shape[1:]}")

    levels = np.array([hierarchy.level_of(n) for n in hierarchy.names])
    lo, hi = np.quantile(e, [0.1, 0.9], axis=0)
    inside = (y >= lo) & (y <= hi)
    width = hi - lo

    out: dict[int, EnsembleScore] = {}
    for lvl in sorted(set(levels.tolist()), reverse=True):
        cols = np.flatnonzero(levels == lvl)
        crps = float(np.mean([crps_ensemble(y[:, j], e[:, :, j]) for j in cols]))
        prior = None if reference is None else reference.get(lvl)
        out[lvl] = EnsembleScore(
            level=lvl,
            n_series=cols.size,
            crps=crps,
            coverage_80=float(inside[:, cols].mean()),
            width_80=float(width[:, cols].mean()),
            skill_vs_base=0.0 if prior is None or prior.crps <= 0 else 1.0 - crps / prior.crps,
        )
    return out


def probabilistic_study(
    hierarchy: Hierarchy,
    truth: np.ndarray,
    ensembles: np.ndarray,
    residuals: np.ndarray,
    *,
    methods: tuple[str, ...] = METHODS,
) -> ProbabilisticStudy:
    """Score the base ensembles and every reconciliation of them.

    Parameters
    ----------
    truth:
        ``(n_periods, n_series)`` realized values over the scored window.
    ensembles:
        ``(n_draws, n_periods, n_series)`` base ensembles over the same window.
    residuals:
        Base-forecast residuals from a window *before* the scored one, for the
        methods that need a covariance. Passing residuals that overlap the
        scored window is leakage and inflates MinT specifically.
    """
    e = _check_ensembles(hierarchy, ensembles)
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown methods: {sorted(unknown)}")

    base_scores = score_ensembles(hierarchy, truth, e)

    # How incoherent are the base ensembles? Reported rather than assumed,
    # because reconciliation of already-coherent ensembles is a no-op and the
    # table would then show five identical rows with no explanation.
    mean_draw = e.mean(axis=0)
    violations = [
        abs(v)
        for t in range(mean_draw.shape[0])
        for v in hierarchy.coherence_error(mean_draw[t]).values()
    ]
    coherence_before = float(np.mean(violations)) if violations else 0.0

    scores = {
        method: score_ensembles(
            hierarchy,
            truth,
            reconcile_ensembles(hierarchy, e, method=method, residuals=residuals),
            reference=base_scores,
        )
        for method in methods
    }
    return ProbabilisticStudy(
        hierarchy=hierarchy,
        base=base_scores,
        scores=scores,
        coherence_before=coherence_before,
    )
