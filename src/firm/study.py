"""Backtesting the reconciliation ladder, level by level.

A single number cannot decide between reconciliation methods, because the
methods do not differ uniformly across a hierarchy. Bottom-up is competitive at
the leaves and badly wrong at the top. Weighting by structure helps the middle
levels and hurts the top when site errors are correlated. Only a per-level
comparison makes the trade visible, and only an out-of-sample one is worth
anything at all.

So this module insists on two things:

**A chronological split.** The reconciliation matrix is estimated on the
training window and applied, unchanged, to the test window. Estimating the
error covariance on the same periods you then score is the single most common
way MinT is reported as better than it is - it is fitting the noise it is
asked to down-weight.

**Per-level metrics.** Every result is broken out by level, with the skill
against the unreconciled base forecast alongside. A method that improves the
fleet total by 20% while degrading every site is a real outcome, and it is
invisible in an average over series.

One finding from running this on simulated fleets is worth stating up front,
because it is the reason the package ships a ladder rather than a
recommendation. **MinT's advantage is conditional on having enough data to
estimate the covariance.** On a twenty-two series hierarchy with two months of
hourly history it wins at every level, on every seed tried. On an eight-series
hierarchy with forty days it wins less than half the time, and OLS - which
estimates nothing at all - is competitive. The covariance has
:math:`n(n+1)/2` parameters and the shrinkage estimator can only do so much
with a short window. Both regimes are in the test suite.

The practical reading: run the study on your own hierarchy and window before
choosing. The answer depends on the shape of your fleet, and anyone who tells
you MinT is always best has not checked on a small one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from firm.hierarchy import Hierarchy
from firm.reconcile import METHODS, projection_matrix, shrink_covariance

__all__ = ["LevelScore", "MethodScore", "ReconciliationStudy", "reconciliation_study"]


@dataclass(frozen=True)
class LevelScore:
    """Accuracy at one level of the hierarchy."""

    level: int
    n_series: int
    rmse: float
    mae: float
    bias: float
    skill_vs_base: float
    """Fractional RMSE reduction against the unreconciled base forecast.
    Positive is better; negative means reconciliation made this level worse,
    which is a legitimate and common outcome at the leaves."""
    nrmse: float | None = None
    """RMSE as a fraction of the level's *mean* series nameplate capacity,
    when capacity is known. The only metric comparable across levels - raw
    RMSE necessarily grows with the size of what is being forecast."""


@dataclass(frozen=True)
class MethodScore:
    """One reconciliation method, scored overall and by level."""

    method: str
    rmse: float
    mae: float
    skill_vs_base: float
    by_level: dict[int, LevelScore]
    shrinkage: float | None = None
    """Estimated shrinkage intensity, for ``mint_shrink`` only. Near 1 means
    the off-diagonal covariance contributed nothing - either it was not
    identifiable in this training window or the errors really are close to
    independent - and MinT has degenerated into weighting by variance. Its
    row in the table should then be read as a second ``wls_var``, not as
    evidence about the full covariance."""


@dataclass(frozen=True)
class ReconciliationStudy:
    """The full comparison, with the data needed to inspect any of it."""

    hierarchy: Hierarchy
    scores: dict[str, MethodScore]
    base: MethodScore
    reconciled: dict[str, np.ndarray]
    """Test-window reconciled forecasts per method, ``(n_test, n_series)``."""
    test: slice
    n_train: int

    def best(self, *, level: int | None = None, metric: str = "rmse") -> str:
        """Name of the lowest-error method, optionally at one level.

        ``"base"`` is in the running. Reconciliation is not guaranteed to
        help - the module docstring says so at length, and on a small
        hierarchy with a short window it frequently does not - so a ranking
        that can only ever return a reconciliation will name a winner that
        lost to doing nothing, which is the one result a reader most needs to
        see.

        ``level=None`` ranks on the whole hierarchy, which weights the levels
        by how many series each has - so a wide fleet is effectively ranked on
        its leaves. Pass an explicit level when a particular one is what the
        decision depends on, which it usually is.
        """
        if metric not in ("rmse", "mae"):
            raise ValueError("metric must be 'rmse' or 'mae'")
        candidates = {"base": self.base, **self.scores}

        def key(name: str) -> float:
            score = candidates[name]
            if level is None:
                return score.rmse if metric == "rmse" else score.mae
            lvl = score.by_level[level]
            return lvl.rmse if metric == "rmse" else lvl.mae

        return min(candidates, key=key)

    def table(self) -> str:
        """A per-level comparison, laid out to be read rather than parsed."""
        levels = sorted({lvl for s in self.scores.values() for lvl in s.by_level}, reverse=True)
        header = f"{'method':<14}{'RMSE':>9}{'skill':>8}" + "".join(
            f"{('L' + str(lv)) if lv else 'leaf':>10}" for lv in levels
        )
        lines = [
            f"Reconciliation study: {self.hierarchy.n_series} series, "
            f"{self.n_train} train / {self.test.stop - self.test.start} test periods",
            "",
            header,
            "-" * len(header),
            f"{'base':<14}{self.base.rmse:>9.2f}{'-':>8}"
            + "".join(f"{self.base.by_level[lv].rmse:>10.2f}" for lv in levels),
        ]
        for name, score in self.scores.items():
            lines.append(
                f"{name:<14}{score.rmse:>9.2f}{100 * score.skill_vs_base:>7.1f}%"
                + "".join(f"{score.by_level[lv].rmse:>10.2f}" for lv in levels)
            )
        lines += [
            "-" * len(header),
            "RMSE in MW; skill is the reduction against the unreconciled base forecast.",
            f"Level columns are RMSE at that level (L{levels[0]} is the fleet total).",
        ]
        mint = self.scores.get("mint_shrink")
        if mint is not None and mint.shrinkage is not None:
            lines.append(f"MinT shrinkage intensity: {mint.shrinkage:.3f}")
        lines.append(f"Best overall: {self.best()}; best at the top: {self.best(level=levels[0])}")
        return "\n".join(lines)


def _score(
    hierarchy: Hierarchy,
    truth: np.ndarray,
    forecast: np.ndarray,
    base_rmse_by_level: dict[int, float] | None,
    capacity: np.ndarray | None,
    method: str,
    shrinkage: float | None = None,
) -> MethodScore:
    error = truth - forecast
    levels = np.array([hierarchy.level_of(n) for n in hierarchy.names])

    by_level: dict[int, LevelScore] = {}
    for lvl in sorted(set(levels.tolist()), reverse=True):
        mask = levels == lvl
        e = error[:, mask]
        rmse = float(np.sqrt((e**2).mean()))
        nrmse = None
        if capacity is not None:
            # Mean nameplate across the level's series, matching the RMSE,
            # which is itself pooled across them. Dividing a per-series RMS
            # by the level's *summed* capacity would mix a per-series
            # numerator with a fleet-wide denominator.
            mw = float(capacity[mask].mean())
            nrmse = rmse / mw if mw > 0 else None
        prior = None if base_rmse_by_level is None else base_rmse_by_level.get(lvl)
        by_level[lvl] = LevelScore(
            level=lvl,
            n_series=int(mask.sum()),
            rmse=rmse,
            mae=float(np.abs(e).mean()),
            bias=float(e.mean()),
            skill_vs_base=0.0 if not prior else 1.0 - rmse / prior,
            nrmse=nrmse,
        )

    overall_rmse = float(np.sqrt((error**2).mean()))
    base_overall = None if base_rmse_by_level is None else base_rmse_by_level.get(-1)
    return MethodScore(
        method=method,
        rmse=overall_rmse,
        mae=float(np.abs(error).mean()),
        skill_vs_base=0.0 if not base_overall else 1.0 - overall_rmse / base_overall,
        by_level=by_level,
        shrinkage=shrinkage,
    )


def reconciliation_study(
    hierarchy: Hierarchy,
    truth: np.ndarray,
    base: np.ndarray,
    *,
    methods: tuple[str, ...] = METHODS,
    train: float = 0.7,
) -> ReconciliationStudy:
    """Compare reconciliation methods out of sample, level by level.

    Parameters
    ----------
    hierarchy:
        The structure. Column order of ``truth`` and ``base`` must match
        :attr:`Hierarchy.names`.
    truth:
        Realized values, ``(n_periods, n_series)``.
    base:
        Unreconciled base forecasts, same shape. Need not be coherent - if
        they already are, every method returns them unchanged and the study
        correctly reports no differences.
    methods:
        Which rungs of the ladder to run. Defaults to all of them.
    train:
        Fraction of periods used to estimate the error covariance. The
        remainder is scored. Chronological, never shuffled.

    Returns
    -------
    ReconciliationStudy
        Scores per method and per level, plus the reconciled test-window
        forecasts for further analysis.

    Notes
    -----
    Each method is applied as a single matrix product over the whole test
    window rather than period by period, which is both how it should be
    deployed and about two orders of magnitude faster.
    """
    truth = np.asarray(truth, dtype=float)
    base = np.asarray(base, dtype=float)
    if truth.shape != base.shape:
        raise ValueError(f"truth {truth.shape} and base {base.shape} must match")
    if truth.ndim != 2 or truth.shape[1] != hierarchy.n_series:
        raise ValueError(
            f"expected (n_periods, {hierarchy.n_series}) arrays in Hierarchy.names order, "
            f"got {truth.shape}"
        )
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown methods: {sorted(unknown)}")
    if not 0.0 < train < 1.0:
        raise ValueError("train fraction must lie in (0, 1)")

    n = truth.shape[0]
    cut = int(round(train * n))
    if cut < 10 or n - cut < 10:
        raise ValueError("need at least ten periods on each side of the split")
    fit, test = slice(0, cut), slice(cut, n)

    # Residuals from the training window only. Using the test window here
    # would be leakage, and would flatter MinT specifically.
    residuals = (truth - base)[fit]

    S = hierarchy.summing_matrix()
    try:
        capacity = hierarchy.capacity_vector()
    except ValueError:
        capacity = None

    base_score = _score(hierarchy, truth[test], base[test], None, capacity, "base")
    reference = {lvl: s.rmse for lvl, s in base_score.by_level.items()}
    reference[-1] = base_score.rmse

    scores: dict[str, MethodScore] = {}
    reconciled: dict[str, np.ndarray] = {}
    for method in methods:
        P = projection_matrix(S, method=method, residuals=residuals)
        fc = base[test] @ P.T
        shrinkage = shrink_covariance(residuals)[1] if method == "mint_shrink" else None
        reconciled[method] = fc
        scores[method] = _score(hierarchy, truth[test], fc, reference, capacity, method, shrinkage)

    return ReconciliationStudy(
        hierarchy=hierarchy,
        scores=scores,
        base=base_score,
        reconciled=reconciled,
        test=test,
        n_train=cut,
    )
