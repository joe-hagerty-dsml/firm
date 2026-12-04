"""Calibration diagnostics - whether a probabilistic forecast means anything.

A sharp forecast and a calibrated forecast are different things, and only one
of them can be faked. Sharpness is a property of the forecast alone: narrow the
intervals and it improves. Calibration is a property of the forecast *against
the outcomes*: an 80% interval must contain the outcome 80% of the time, and no
amount of modeling effort can make a miscalibrated forecast look calibrated
without making it correct.

This is why a single aggregate score is not enough. CRPS rewards both
properties at once, which is exactly what you want for ranking models and
exactly what you do not want for diagnosing one: a model can post a competitive
CRPS while being systematically overconfident, and the score will not say so.
The decomposition and the diagnostics here separate the two:

================================  =================================================
:func:`coverage_by_level`         are the nominal intervals the right width?
:func:`reliability_curve`         at which quantiles does calibration break?
:func:`pit_values`                is the whole predictive distribution right?
:func:`crps_decomposition`        how much of the score is miscalibration?
:func:`sharpness`                 how narrow is it, given that it is honest?
================================  =================================================

The intended order of use is top to bottom. Coverage tells you *that* something
is wrong, the reliability curve and the PIT histogram tell you *where*, and the
CRPS decomposition tells you how much of the score you would recover by fixing
it rather than by building a better model.

References
----------
Hersbach, H. (2000). Decomposition of the continuous ranked probability score
for ensemble prediction systems. *Weather and Forecasting*, 15(5), 559-570.

Gneiting, T., Balabdaoui, F., & Raftery, A. E. (2007). Probabilistic forecasts,
calibration and sharpness. *JRSS-B*, 69(2), 243-268.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "pit_values",
    "pit_histogram",
    "pit_shape",
    "reliability_curve",
    "coverage_by_level",
    "sharpness",
    "interval_score",
    "crps_decomposition",
    "CRPSDecomposition",
    "CalibrationReport",
    "calibration_report",
]


def _as_ensemble(ensemble: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e = np.asarray(ensemble, dtype=float)
    y = np.asarray(observed, dtype=float).ravel()
    if e.ndim != 2:
        raise ValueError("ensemble must be (n_members, n_periods)")
    if e.shape[1] != y.size:
        raise ValueError(f"ensemble has {e.shape[1]} periods but {y.size} observations")
    if e.shape[0] < 2:
        raise ValueError("calibration diagnostics need at least two ensemble members")
    return e, y


# ----------------------------------------------------------------------
# probability integral transform
# ----------------------------------------------------------------------
def pit_values(
    ensemble: np.ndarray,
    observed: np.ndarray,
    *,
    randomize: bool = True,
    seed: int = 0,
) -> np.ndarray:
    """Probability integral transform of each observation under its forecast.

    If the forecast distribution is the one the observation was drawn from,
    :math:`F(y)` is uniform on :math:`[0, 1]` - a statement that holds for any
    distribution shape, which is what makes the PIT the single most general
    calibration check available.

    A finite ensemble makes :math:`F` a step function, so the raw PIT can only
    take :math:`m+1` values and is *never* uniform, however good the forecast
    is. Reading a histogram of it as miscalibration is the classic mistake:
    small ensembles look bad automatically. The fix, on by default, is the
    randomized PIT - place the observation uniformly inside the rank bin it
    falls in,

    .. math:: u = \\frac{k + V(t + 1)}{m + 1}, \\quad V \\sim U(0, 1)

    where :math:`k` members fall strictly below the observation and :math:`t`
    tie with it. The denominator is :math:`m+1`, not :math:`m`, because
    :math:`m` members cut the line into :math:`m+1` intervals and the
    observation can land in any of them - including above every member, which
    is the case a :math:`1/m` scaling pushes past 1 and loses. Under
    calibration the rank is uniform on :math:`\\{0, \\dots, m\\}`, so
    :math:`u` is exactly uniform on :math:`(0, 1)` for any ensemble size.

    With ``randomize=False`` the observation is placed at the midpoint of its
    bin instead, which is deterministic and still lies in :math:`(0, 1)` - use
    it when a reproducible value per case matters more than exact uniformity.
    """
    e, y = _as_ensemble(ensemble, observed)
    m = e.shape[0]
    below = (e < y[None, :]).sum(axis=0).astype(float)
    ties = (e == y[None, :]).sum(axis=0).astype(float)

    if not randomize:
        return (below + 0.5 * (ties + 1.0)) / (m + 1.0)

    rng = np.random.default_rng(seed)
    return (below + rng.random(y.size) * (ties + 1.0)) / (m + 1.0)


def pit_histogram(
    ensemble: np.ndarray,
    observed: np.ndarray,
    *,
    bins: int = 10,
    randomize: bool = True,
    seed: int = 0,
) -> dict[str, np.ndarray | float]:
    """Binned PIT, with the uniform reference and a chi-square statistic.

    The *shape* is the diagnosis, and the three shapes that occur are:

    - **U-shaped** - too many observations in the outer bins. The forecast is
      overconfident; intervals are too narrow. Overwhelmingly the most common
      failure, because fitting a model on its own training data understates the
      variance of everything it did not see.
    - **Hump-shaped** - mass piled in the middle. Underconfident, intervals
      too wide. Usually a deliberately inflated ensemble, or a climatology
      used where a conditional forecast was needed.
    - **Sloped** - bias. The forecast is centered in the wrong place, and the
      sign of the slope says which way.

    Returns the bin frequencies, the uniform expectation, and
    ``chi_square``/``p_value`` for the formal goodness-of-fit test. Use the
    test to resist reading noise in a short sample as structure - with 200
    observations in 10 bins, deviations of a few percent per bin are routine.
    """
    if bins < 2:
        raise ValueError("bins must be at least 2")
    u = pit_values(ensemble, observed, randomize=randomize, seed=seed)
    # A value outside the unit interval would be silently dropped by the
    # range argument, which is how a scaling error in the PIT turns into a
    # histogram that looks like bias. Fail loudly instead.
    if u.min() < 0.0 or u.max() > 1.0:
        raise AssertionError(f"PIT values outside [0, 1]: [{u.min():.4f}, {u.max():.4f}]")
    counts, edges = np.histogram(u, bins=bins, range=(0.0, 1.0))
    n = u.size
    expected = n / bins
    chi2 = float(((counts - expected) ** 2 / expected).sum())

    try:
        from scipy import stats

        p = float(stats.chi2.sf(chi2, df=bins - 1))
    except ImportError:  # pragma: no cover - scipy is a hard dependency in practice
        p = float("nan")

    return {
        "edges": edges,
        "counts": counts,
        "frequency": counts / n,
        "expected_frequency": np.full(bins, 1.0 / bins),
        "chi_square": chi2,
        "p_value": p,
        "n": float(n),
    }


def pit_shape(histogram: dict[str, np.ndarray | float], *, alpha: float = 0.05) -> str:
    """Classify a PIT histogram in words, or declare it uniform.

    Two standardized statistics do the work, both computed against the
    uniform null:

    - **Location.** :math:`\\bar u - 1/2`, with standard error
      :math:`\\sqrt{1/12n}`. A significant value is bias - the forecast is
      centered in the wrong place.
    - **Dispersion.** :math:`s^2_u - 1/12`, with standard error
      :math:`\\sqrt{1/180n}` from the second and fourth central moments of the
      uniform. Positive is a U-shape (overconfident, intervals too narrow);
      negative is a hump (underconfident).

    Whichever deviation is larger in standard-error units names the failure,
    because the two are not exclusive and a forecast can be both biased and
    overconfident. Returns ``"calibrated..."`` when the chi-square test does
    not reject.
    """
    n = float(histogram["n"])
    p_value = float(histogram["p_value"])
    freq = np.asarray(histogram["frequency"], dtype=float)
    edges = np.asarray(histogram["edges"], dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])

    if not np.isnan(p_value) and p_value > alpha:
        return f"calibrated (PIT chi-square p = {p_value:.3f}, n = {int(n)})"

    mean_u = float((freq * centers).sum())
    var_u = float((freq * (centers - mean_u) ** 2).sum())
    z_loc = (mean_u - 0.5) / np.sqrt(1.0 / (12.0 * max(n, 1.0)))
    z_disp = (var_u - 1.0 / 12.0) / np.sqrt(1.0 / (180.0 * max(n, 1.0)))

    if abs(z_disp) >= abs(z_loc):
        if z_disp > 0:
            return f"overconfident (U-shaped PIT, z = {z_disp:+.1f}): intervals too narrow"
        return f"underconfident (hump-shaped PIT, z = {z_disp:+.1f}): intervals too wide"
    direction = "high" if z_loc > 0 else "low"
    return f"biased {direction} (PIT mean {mean_u:.3f}, z = {z_loc:+.1f})"


# ----------------------------------------------------------------------
# quantile-level calibration
# ----------------------------------------------------------------------
def reliability_curve(
    ensemble: np.ndarray,
    observed: np.ndarray,
    *,
    levels: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Nominal against empirical exceedance probability, level by level.

    For each nominal quantile :math:`\\tau`, the fraction of observations at or
    below the forecast :math:`\\tau`-quantile. Perfect calibration is the
    45-degree line; the signed gap says which tail is wrong, which the PIT
    histogram shows but does not quantify.

    The asymmetry matters operationally. A renewable forecast that is
    calibrated in the middle and overconfident in the upper tail will meet its
    80% coverage target and still blow through its curtailment risk limit,
    because the limit is set at the 99th percentile.
    """
    e, y = _as_ensemble(ensemble, observed)
    taus = (
        np.asarray(levels, dtype=float)
        if levels is not None
        else np.array([0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    )
    if taus.min() <= 0 or taus.max() >= 1:
        raise ValueError("levels must lie strictly inside (0, 1)")

    q = np.quantile(e, taus, axis=0)  # (n_levels, n_periods)
    empirical = (y[None, :] <= q).mean(axis=1)
    return {
        "nominal": taus,
        "empirical": empirical,
        "gap": empirical - taus,
    }


def coverage_by_level(
    ensemble: np.ndarray,
    observed: np.ndarray,
    *,
    levels: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95),
) -> dict[float, dict[str, float]]:
    """Empirical coverage and mean width of central prediction intervals.

    Reported together on purpose. Coverage alone cannot be improved and cannot
    be gamed - widen the interval until it hits nominal and the width column
    records what that cost. A model reaching 90% coverage with half the width
    of another is strictly better; one reaching it by tripling the width has
    bought the number, not earned it.
    """
    e, y = _as_ensemble(ensemble, observed)
    out: dict[float, dict[str, float]] = {}
    for level in levels:
        if not 0.0 < level < 1.0:
            raise ValueError(f"level {level} must lie in (0, 1)")
        alpha = 1.0 - level
        lo, hi = np.quantile(e, [alpha / 2, 1.0 - alpha / 2], axis=0)
        out[level] = {
            "nominal": float(level),
            "empirical": float(np.mean((y >= lo) & (y <= hi))),
            "gap": float(np.mean((y >= lo) & (y <= hi)) - level),
            "mean_width": float(np.mean(hi - lo)),
            "interval_score": interval_score(y, lo, hi, level),
        }
    return out


def sharpness(ensemble: np.ndarray, *, level: float = 0.8) -> float:
    """Mean width of the central interval at ``level``.

    Meaningless on its own - the sharpest forecast is a constant - and
    reportable only beside a coverage figure.
    """
    e = np.asarray(ensemble, dtype=float)
    if e.ndim != 2:
        raise ValueError("ensemble must be (n_members, n_periods)")
    alpha = 1.0 - level
    lo, hi = np.quantile(e, [alpha / 2, 1.0 - alpha / 2], axis=0)
    return float(np.mean(hi - lo))


def interval_score(
    observed: np.ndarray, lower: np.ndarray, upper: np.ndarray, level: float
) -> float:
    """Winkler interval score - the proper score for an interval forecast.

    .. math::

        S = (u - l) + \\frac{2}{\\alpha}(l - y)\\mathbf{1}\\{y < l\\}
                    + \\frac{2}{\\alpha}(y - u)\\mathbf{1}\\{y > u\\}

    Width plus a penalty for each miss, scaled so that the expected score is
    minimized by the true :math:`\\alpha/2` and :math:`1-\\alpha/2` quantiles.
    Lower is better. Being proper is what makes it usable as an objective:
    unlike "coverage closest to nominal", it cannot be optimized by widening.
    """
    y = np.asarray(observed, dtype=float).ravel()
    lo = np.asarray(lower, dtype=float).ravel()
    hi = np.asarray(upper, dtype=float).ravel()
    if not (y.size == lo.size == hi.size):
        raise ValueError("observed, lower and upper must be the same length")
    alpha = 1.0 - level
    penalty = (2.0 / alpha) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))
    return float(np.mean(hi - lo + penalty))


# ----------------------------------------------------------------------
# CRPS decomposition
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class CRPSDecomposition:
    """Hersbach decomposition of ensemble CRPS.

    ``crps = reliability + potential_crps`` exactly, and
    ``potential_crps = uncertainty - resolution``, so

    .. math:: \\mathrm{CRPS} = \\mathrm{Reli} - \\mathrm{Resol} + \\mathrm{Unc}

    Reading the three terms:

    ``reliability``
        The part of the score caused purely by miscalibration. It is
        non-negative and it is *free to remove* - a post-hoc recalibration on
        held-out data recovers it without touching the model. A large value
        here means the next hour is better spent on calibration than on
        features.
    ``resolution``
        How much the forecast improves on climatology by varying with
        conditions. This is the only term that requires a better model, and
        the only one that cannot be recovered by post-processing.
    ``uncertainty``
        The CRPS of the climatological distribution of the outcomes. A
        property of the data, not the forecast, so it is the denominator that
        makes skill comparable across sites: 4 MW of CRPS is excellent at a
        volatile site and poor at a steady one.
    """

    crps: float
    reliability: float
    potential_crps: float
    resolution: float
    uncertainty: float
    n_members: int
    n_cases: int

    @property
    def skill(self) -> float:
        """CRPS skill score against climatology, in :math:`(-\\infty, 1]`."""
        return 1.0 - self.crps / self.uncertainty if self.uncertainty > 0 else float("nan")

    @property
    def reliability_share(self) -> float:
        """Fraction of the score attributable to miscalibration."""
        return self.reliability / self.crps if self.crps > 0 else 0.0

    def table(self) -> str:
        return "\n".join(
            [
                f"CRPS            {self.crps:10.4f}",
                f"  reliability   {self.reliability:10.4f}   "
                f"({100 * self.reliability_share:.1f}% of score, removable by recalibration)",
                f"  potential     {self.potential_crps:10.4f}",
                f"resolution      {self.resolution:10.4f}",
                f"uncertainty     {self.uncertainty:10.4f}   (climatological CRPS)",
                f"skill           {self.skill:10.4f}",
                f"ensemble        {self.n_members:10d} members, {self.n_cases} cases",
            ]
        )


def crps_decomposition(ensemble: np.ndarray, observed: np.ndarray) -> CRPSDecomposition:
    """Split ensemble CRPS into reliability, resolution and uncertainty.

    Follows Hersbach (2000). The ensemble is sorted per case into :math:`m+1`
    intervals; for each interval the mean width contributed when the
    observation lies above it (:math:`\\bar\\alpha_i`) and below it
    (:math:`\\bar\\beta_i`) is accumulated. Then with
    :math:`g_i = \\bar\\alpha_i + \\bar\\beta_i`, observed frequency
    :math:`o_i = \\bar\\beta_i / g_i` and nominal :math:`p_i = i/m`,

    .. math::

        \\mathrm{Reli} = \\sum_i g_i (o_i - p_i)^2, \\qquad
        \\mathrm{CRPS}_{\\text{pot}} = \\sum_i g_i o_i (1 - o_i)

    The two outer intervals are unbounded, so their widths are defined only
    through the cases that actually fall outside the ensemble; when no case
    does, they contribute nothing. This is why the decomposition needs a
    reasonable number of cases to be stable - with 20 cases and 50 members the
    outer intervals are estimated from at most a handful of events.

    ``uncertainty`` is the CRPS of the climatological forecast, computed as the
    mean pairwise absolute difference of the observations over two, which is
    the CRPS of the empirical distribution of ``observed`` against itself.
    """
    e, y = _as_ensemble(ensemble, observed)
    m, n = e.shape
    x = np.sort(e, axis=0)

    # Interior intervals, i = 1 .. m-1, between members i and i+1.
    lower, upper = x[:-1, :], x[1:, :]
    width = upper - lower
    above = y[None, :] >= upper
    below = y[None, :] <= lower
    inside = ~(above | below)

    alpha = np.where(above, width, 0.0) + np.where(inside, y[None, :] - lower, 0.0)
    beta = np.where(below, width, 0.0) + np.where(inside, upper - y[None, :], 0.0)

    alpha_bar = alpha.mean(axis=1)  # length m-1, index i = 1..m-1
    beta_bar = beta.mean(axis=1)

    # Outer intervals: i = 0 (below the lowest member) and i = m (above the
    # highest). Only one of alpha/beta can be non-zero for each.
    beta_0 = float(np.mean(np.maximum(x[0, :] - y, 0.0)))
    alpha_m = float(np.mean(np.maximum(y - x[-1, :], 0.0)))
    o_0 = float(np.mean(y < x[0, :]))
    o_m = float(np.mean(y > x[-1, :]))

    p = np.arange(1, m) / m
    g = alpha_bar + beta_bar
    with np.errstate(divide="ignore", invalid="ignore"):
        o = np.where(g > 0, beta_bar / np.maximum(g, 1e-300), 0.0)

    reliability = float((g * (o - p) ** 2).sum())
    potential = float((g * o * (1.0 - o)).sum())

    # i = 0: nominal p_0 = 0, so the reliability term is g_0 * o_0^2 with
    # g_0 = beta_0 / o_0; the algebra collapses to beta_0 * o_0, and likewise
    # at the top. Written in the collapsed form to avoid dividing by a
    # frequency that is legitimately zero.
    if o_0 > 0:
        reliability += beta_0 * o_0
        potential += beta_0 * (1.0 - o_0)
    if o_m > 0:
        reliability += alpha_m * o_m
        potential += alpha_m * (1.0 - o_m)

    crps = reliability + potential

    # Climatological CRPS: mean pairwise |y_i - y_j| / 2, via the order
    # statistic identity rather than the O(n^2) double sum.
    ys = np.sort(y)
    k = np.arange(1, n + 1)
    pairwise = float(2.0 * ((2 * k - n - 1) * ys).sum() / (n * n))
    uncertainty = 0.5 * pairwise

    return CRPSDecomposition(
        crps=crps,
        reliability=reliability,
        potential_crps=potential,
        resolution=uncertainty - potential,
        uncertainty=uncertainty,
        n_members=m,
        n_cases=n,
    )


# ----------------------------------------------------------------------
# one-call report
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class CalibrationReport:
    """Everything above, computed once, for one forecast-outcome pair."""

    decomposition: CRPSDecomposition
    coverage: dict[float, dict[str, float]]
    reliability: dict[str, np.ndarray]
    pit: dict[str, np.ndarray | float]

    def verdict(self) -> str:
        """A one-line reading of the diagnostics, in plain words.

        Gated on the PIT goodness-of-fit test rather than on a single coverage
        gap. That ordering is deliberate: with a few hundred cases, one
        interval missing nominal by three percentage points is routine
        sampling noise, and a diagnostic that calls every forecast broken gets
        switched off. The shape classification runs only once the omnibus test
        has rejected uniformity, and then it names *which* failure it is.
        """
        shape = pit_shape(self.pit)
        share = self.decomposition.reliability_share
        return (
            f"{shape}; {100 * share:.1f}% of CRPS is reliability, "
            f"skill {self.decomposition.skill:.3f}"
        )

    def table(self) -> str:
        lines = [self.decomposition.table(), "", "coverage:"]
        for level, c in self.coverage.items():
            lines.append(
                f"  {100 * level:4.0f}%  empirical {100 * c['empirical']:5.1f}%  "
                f"gap {100 * c['gap']:+5.1f} pp  width {c['mean_width']:8.2f}  "
                f"winkler {c['interval_score']:8.2f}"
            )
        lines += [
            "",
            f"PIT chi-square {self.pit['chi_square']:.2f} (p = {self.pit['p_value']:.3f})",
            "",
            self.verdict(),
        ]
        return "\n".join(lines)


def calibration_report(
    ensemble: np.ndarray,
    observed: np.ndarray,
    *,
    levels: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95),
    bins: int = 10,
    seed: int = 0,
) -> CalibrationReport:
    """Run every diagnostic in this module on one forecast-outcome pair."""
    return CalibrationReport(
        decomposition=crps_decomposition(ensemble, observed),
        coverage=coverage_by_level(ensemble, observed, levels=levels),
        reliability=reliability_curve(ensemble, observed),
        pit=pit_histogram(ensemble, observed, bins=bins, seed=seed),
    )
