"""Analog ensemble - the method that gets renewable uncertainty right.

The idea, from Delle Monache et al. (2013), is almost embarrassingly direct.
To forecast tomorrow at 14:00, search the historical record for the occasions
when the weather forecast looked most like tomorrow's forecast for 14:00, and
use what actually happened on those occasions as the ensemble.

What makes it work is not the search - it is what the search inherits. The
ensemble members are *observations*, so:

- **The output is physically possible by construction.** No member is negative,
  none exceeds nameplate, and none puts a solar site at 40 MW at midnight.
  Every parametric method has to be taught these bounds, and a Gaussian
  interval around a 2 MW forecast at a 200 MW site violates all three.
- **The error distribution is conditional, for free.** On a steep part of the
  power curve the analogs disagree violently and the interval is wide; on the
  rated plateau they agree and it is narrow. This heteroscedasticity is
  something a quantile model must be given predictors to learn, and the analog
  ensemble gets it from the physics without being told.
- **It is calibrated out of the box.** If the analogs are genuinely
  exchangeable with the case at hand, the observation is exchangeable with
  them, which is exactly the condition for a flat rank histogram. In practice
  it is slightly overconfident at small ``n_members`` and the PIT histogram
  shows it; :mod:`firm.calibration` is the tool for checking rather than
  assuming.

The method's weakness is equally structural: it cannot forecast an event with
no historical precedent. A record-setting ramp has no analogs, so the ensemble
is drawn from the next-most-extreme days and is too narrow precisely when it
matters most. Blending with a parametric tail - :mod:`filt.evt` fits the
generalized Pareto for this - is the standard remedy, and the honest framing is
that the analog ensemble is excellent interpolation and no extrapolation at
all.

References
----------
Delle Monache, L., Eckel, F. A., Rife, D. L., Nagarajan, B., & Searight, K.
(2013). Probabilistic weather prediction with an analog ensemble. *Monthly
Weather Review*, 141(10), 3498-3516.

Alessandrini, S., Delle Monache, L., Sperati, S., & Nissen, J. N. (2015). A
novel application of an analog ensemble for short-term wind power forecasting.
*Renewable Energy*, 76, 768-781.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from filt import ScenarioSet

__all__ = ["AnalogEnsemble"]


@dataclass
class AnalogEnsemble:
    """Probabilistic forecasts from historical analogs of the predictors.

    Parameters
    ----------
    n_members:
        Number of analogs retained per forecast - the ensemble size. Small
        values are sharp and overconfident; large values dilute the match
        quality until the ensemble drifts toward climatology. Twenty to fifty
        is the usual range, and the trade is visible by running
        :func:`firm.calibration.calibration_report` at a few values rather
        than by argument.
    window:
        Half-width, in periods, of the trend window used in the metric. With
        ``window=1`` a candidate is scored on its own predictors *and* the
        period either side, so a forecast that is right at the target hour but
        arrives on a rising trend is not matched to one on a falling trend.
        This is the detail that separates the analog ensemble from nearest
        neighbors on a single time step, and it matters most for ramps.
    weights:
        Per-predictor weights. ``None`` weights every predictor equally after
        standardization, which is the right default; supply weights when some
        predictors are known to be more informative, or fit them with
        :meth:`fit_weights`.
    match_hour:
        Restrict candidates to the same hour of day. Essential for solar,
        where a cloudy noon and a clear 18:00 can have identical irradiance
        predictors and entirely different meaning for the next hour. Costs
        nothing but a factor of 24 in candidate pool size.
    seed:
        Used only for tie-breaking and for the optional jitter in
        :meth:`predict`, so results are reproducible.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> hours = np.tile(np.arange(24), 80)
    >>> speed = 9 + 3 * rng.standard_normal(hours.size)
    >>> power = np.clip(120 / (1 + np.exp(-(speed - 9) / 1.8)), 0, None)
    >>> model = AnalogEnsemble(n_members=20).fit(
    ...     predictors=speed[:, None], observed=power, hours=hours
    ... )
    >>> fc = model.predict(predictors=speed[:48, None], hours=hours[:48])
    >>> fc.values.shape
    (20, 48)
    """

    n_members: int = 25
    window: int = 1
    weights: np.ndarray | None = None
    match_hour: bool = True
    seed: int = 0

    _predictors: np.ndarray = field(default=None, init=False, repr=False)  # type: ignore[assignment]
    _observed: np.ndarray = field(default=None, init=False, repr=False)  # type: ignore[assignment]
    _hours: np.ndarray | None = field(default=None, init=False, repr=False)
    _scale: np.ndarray = field(default=None, init=False, repr=False)  # type: ignore[assignment]
    _weights: np.ndarray = field(default=None, init=False, repr=False)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.n_members < 2:
            raise ValueError("n_members must be at least 2 for a probabilistic forecast")
        if self.window < 0:
            raise ValueError("window cannot be negative")

    # ------------------------------------------------------------------
    def fit(
        self,
        predictors: np.ndarray,
        observed: np.ndarray,
        hours: np.ndarray | None = None,
    ) -> AnalogEnsemble:
        """Store the historical archive and the standardization it implies.

        There is no optimization here - the archive *is* the model. What is
        estimated is the per-predictor scale used by the metric, computed as a
        robust spread rather than a standard deviation: a single bad NWP field
        in the archive otherwise inflates the scale of that predictor and
        quietly removes it from the distance calculation.
        """
        X = np.atleast_2d(np.asarray(predictors, dtype=float))
        if X.shape[0] == 1 and X.shape[1] != 1:
            X = X.T
        y = np.asarray(observed, dtype=float).ravel()
        if X.shape[0] != y.size:
            raise ValueError(f"predictors have {X.shape[0]} rows but {y.size} observations")
        if y.size < 4 * self.n_members:
            raise ValueError(
                f"archive of {y.size} periods is too short for {self.n_members} analogs; "
                "allow at least four candidates per member"
            )
        if self.match_hour and hours is None:
            raise ValueError("match_hour=True needs the hour of each archive period")

        # Robust scale: interquartile range, with a std fallback for a
        # predictor that is constant over most of the archive.
        q1, q3 = np.percentile(X, [25, 75], axis=0)
        scale = (q3 - q1) / 1.349
        fallback = X.std(axis=0, ddof=1)
        scale = np.where(scale > 1e-12, scale, np.where(fallback > 1e-12, fallback, 1.0))

        if self.weights is None:
            w = np.ones(X.shape[1])
        else:
            w = np.asarray(self.weights, dtype=float).ravel()
            if w.size != X.shape[1]:
                raise ValueError(f"expected {X.shape[1]} weights, got {w.size}")
            if np.any(w < 0):
                raise ValueError("weights must be non-negative")
            if w.sum() <= 0:
                raise ValueError("weights cannot all be zero")

        self._predictors = X
        self._observed = y
        self._hours = None if hours is None else np.asarray(hours, dtype=int).ravel()
        self._scale = scale
        self._weights = w / w.sum() * w.size
        return self

    # ------------------------------------------------------------------
    def _distance(self, target: np.ndarray, t_index: int, n_target: int) -> np.ndarray:
        """Weighted trend-window distance from one target period to the archive.

        .. math::

            d_t^2 = \\sum_{v} \\frac{w_v}{\\sigma_v^2}
                    \\sum_{j=-w}^{w} \\big(f_{v,t+j} - a_{v,t'+j}\\big)^2

        Boundary periods use the lags that exist on both sides rather than
        padding, so the first and last hours of an archive are matched on less
        information instead of on invented values.
        """
        A = self._predictors
        n_archive = A.shape[0]
        offsets = range(-self.window, self.window + 1)
        d2 = np.zeros(n_archive)
        used = 0
        for j in offsets:
            ti = t_index + j
            if ti < 0 or ti >= n_target:
                continue
            lo, hi = max(0, -j), min(n_archive, n_archive - j)
            diff = (A[lo + j : hi + j] - target[ti]) / self._scale
            contribution = np.full(n_archive, np.inf)
            contribution[lo:hi] = ((diff**2) * self._weights).sum(axis=1)
            d2 = d2 + contribution
            used += 1
        if used == 0:  # pragma: no cover - window=0 always uses the center lag
            raise RuntimeError("no usable lags in the trend window")
        return d2 / used

    def predict(
        self,
        predictors: np.ndarray,
        hours: np.ndarray | None = None,
        index: np.ndarray | None = None,
        *,
        unit: str = "MW",
        exclude: np.ndarray | None = None,
    ) -> ScenarioSet:
        """Analog ensemble for each target period. Shape ``(n_members, n_periods)``.

        Parameters
        ----------
        exclude:
            Boolean mask over the archive marking periods that must not be
            used as analogs. The reason this parameter exists is leakage: when
            the target periods are themselves part of the archive - as they
            are in any in-sample diagnostic - the nearest analog is the target
            itself at distance zero, so the ensemble contains the answer.

            How badly that flatters the score depends on what share of the
            ensemble the self-match is: with three members it halves the CRPS,
            with thirty it takes about a tenth off - still wrong, and much
            harder to notice. Pass the test-window mask here, or fit on the
            training window only.
        """
        if self._predictors is None:
            raise RuntimeError("call fit() first")
        X = np.atleast_2d(np.asarray(predictors, dtype=float))
        if X.shape[0] == 1 and X.shape[1] != 1:
            X = X.T
        if X.shape[1] != self._predictors.shape[1]:
            raise ValueError(f"expected {self._predictors.shape[1]} predictors, got {X.shape[1]}")
        n_target = X.shape[0]
        if self.match_hour:
            if hours is None:
                raise ValueError("match_hour=True needs the hour of each target period")
            target_hours = np.asarray(hours, dtype=int).ravel()
            if target_hours.size != n_target:
                raise ValueError("hours must align with the target periods")

        blocked = np.zeros(self._observed.size, dtype=bool)
        if exclude is not None:
            blocked = np.asarray(exclude, dtype=bool).ravel()
            if blocked.size != self._observed.size:
                raise ValueError("exclude must be a mask over the archive")

        out = np.empty((self.n_members, n_target))
        for t in range(n_target):
            d2 = self._distance(X, t, n_target)
            if self.match_hour:
                d2 = np.where(self._hours == target_hours[t], d2, np.inf)
            d2 = np.where(blocked, np.inf, d2)

            finite = np.isfinite(d2)
            if finite.sum() < self.n_members:
                raise ValueError(
                    f"period {t} has only {int(finite.sum())} admissible analogs for "
                    f"{self.n_members} members; shorten the archive restriction, widen "
                    "match_hour, or reduce n_members"
                )
            pick = np.argpartition(d2, self.n_members - 1)[: self.n_members]
            out[:, t] = self._observed[pick]

        idx = np.arange(n_target) if index is None else np.asarray(index)
        return ScenarioSet(
            out,
            idx,
            unit,
            {
                "model": "analog_ensemble",
                "n_members": float(self.n_members),
                "window": float(self.window),
                "archive_periods": float(self._observed.size),
            },
        )

    # ------------------------------------------------------------------
    def fit_weights(
        self,
        predictors: np.ndarray,
        observed: np.ndarray,
        hours: np.ndarray | None = None,
        *,
        candidates: np.ndarray | None = None,
        folds: int = 3,
    ) -> AnalogEnsemble:
        """Choose per-predictor weights by cross-validated CRPS.

        A brute-force search over a simplex grid, scored by CRPS on held-out
        folds. Crude, and deliberately so: the published alternatives are a
        greedy forward search or a continuous optimizer, both of which
        overfit the weight vector on the archive lengths typical of a single
        site's history. With three or four predictors the grid is small enough
        to search exhaustively, which removes the optimizer as a source of
        variance.

        Chronological folds, so a weight vector cannot be selected on its
        ability to interpolate between neighboring hours.
        """
        from filt import crps_ensemble

        X = np.atleast_2d(np.asarray(predictors, dtype=float))
        if X.shape[0] == 1 and X.shape[1] != 1:
            X = X.T
        n_pred = X.shape[1]
        if n_pred == 1:
            self.weights = np.ones(1)
            return self.fit(X, observed, hours)
        if folds < 2:
            raise ValueError("need at least two folds")

        grid = _weight_grid(n_pred) if candidates is None else np.atleast_2d(candidates)
        y = np.asarray(observed, dtype=float).ravel()
        h = None if hours is None else np.asarray(hours, dtype=int).ravel()
        n = y.size
        bounds = np.linspace(0, n, folds + 1, dtype=int)

        best_w, best_score = grid[0], np.inf
        for w in grid:
            scores = []
            for k in range(folds):
                lo, hi = bounds[k], bounds[k + 1]
                train = np.ones(n, dtype=bool)
                train[lo:hi] = False
                if train.sum() < 4 * self.n_members:
                    continue
                trial = AnalogEnsemble(
                    n_members=self.n_members,
                    window=self.window,
                    weights=w,
                    match_hour=self.match_hour,
                    seed=self.seed,
                ).fit(X, y, h)
                fc = trial.predict(X[lo:hi], None if h is None else h[lo:hi], exclude=~train)
                scores.append(crps_ensemble(y[lo:hi], fc.values))
            if scores:
                score = float(np.mean(scores))
                if score < best_score:
                    best_w, best_score = w, score

        self.weights = best_w
        return self.fit(X, y, h)


def _weight_grid(n_pred: int, step: int = 4) -> np.ndarray:
    """Simplex grid of non-negative weights summing to ``step``.

    ``step=4`` over three predictors gives fifteen candidates - coarse enough
    to search instantly and fine enough to separate "this predictor matters"
    from "this one does not", which is all the weights are being asked to say.
    """
    from itertools import product

    grid = [
        np.array(combo, dtype=float)
        for combo in product(range(step + 1), repeat=n_pred)
        if sum(combo) == step
    ]
    return np.vstack(grid)
