"""Calibration tests.

Each diagnostic is checked against a forecast whose failure mode is known by
construction, which is the only way to be sure it detects what it claims to -
a diagnostic that fires on everything is as useless as one that fires on
nothing.
"""

import numpy as np
import pytest
from filt import crps_ensemble

from firm.calibration import (
    calibration_report,
    coverage_by_level,
    crps_decomposition,
    interval_score,
    pit_histogram,
    pit_shape,
    pit_values,
    reliability_curve,
    sharpness,
)

N, M = 2000, 51


def forecasts(seed: int = 0):
    """Four ensembles over the same outcomes, each with a known defect."""
    rng = np.random.default_rng(seed)
    truth = rng.normal(0.0, 1.0, N)
    observed = truth + rng.normal(0.0, 1.0, N)
    return observed, {
        "calibrated": truth[None, :] + rng.normal(0.0, 1.0, (M, N)),
        "overconfident": truth[None, :] + rng.normal(0.0, 0.3, (M, N)),
        "underconfident": truth[None, :] + rng.normal(0.0, 2.5, (M, N)),
        "biased": truth[None, :] - 1.2 + rng.normal(0.0, 1.0, (M, N)),
    }


# ----------------------------------------------------------------------
# PIT
# ----------------------------------------------------------------------
def test_randomized_pit_stays_inside_the_unit_interval():
    """The m+1 scaling, asserted.

    Dividing by the ensemble size instead of the number of intervals pushes
    every case above the top member past 1, where a histogram over (0, 1)
    silently discards it - and an overconfident forecast then reads as biased
    low, because only its upper outliers disappear.
    """
    observed, ens = forecasts()
    for name, e in ens.items():
        u = pit_values(e, observed)
        assert u.min() > 0.0, name
        assert u.max() < 1.0, name


def test_randomized_pit_is_uniform_for_a_calibrated_forecast():
    observed, ens = forecasts()
    u = pit_values(ens["calibrated"], observed)
    assert u.mean() == pytest.approx(0.5, abs=0.02)
    assert u.var() == pytest.approx(1.0 / 12.0, abs=0.004)


def test_deterministic_pit_is_reproducible_and_bounded():
    observed, ens = forecasts()
    a = pit_values(ens["calibrated"], observed, randomize=False)
    b = pit_values(ens["calibrated"], observed, randomize=False)
    np.testing.assert_array_equal(a, b)
    assert a.min() > 0.0 and a.max() < 1.0


def test_pit_shape_names_each_failure_mode():
    observed, ens = forecasts()
    verdicts = {name: pit_shape(pit_histogram(e, observed)) for name, e in ens.items()}
    assert verdicts["calibrated"].startswith("calibrated")
    assert "overconfident" in verdicts["overconfident"]
    assert "underconfident" in verdicts["underconfident"]
    assert "biased" in verdicts["biased"]


def test_pit_histogram_rejects_a_degenerate_bin_count():
    observed, ens = forecasts()
    with pytest.raises(ValueError, match="at least 2"):
        pit_histogram(ens["calibrated"], observed, bins=1)


# ----------------------------------------------------------------------
# coverage, sharpness, interval score
# ----------------------------------------------------------------------
def test_coverage_is_near_nominal_only_for_the_calibrated_forecast():
    observed, ens = forecasts()
    good = coverage_by_level(ens["calibrated"], observed, levels=(0.8,))[0.8]
    bad = coverage_by_level(ens["overconfident"], observed, levels=(0.8,))[0.8]
    assert abs(good["gap"]) < 0.04
    assert bad["gap"] < -0.3


def test_narrowing_the_interval_improves_sharpness_and_worsens_the_score():
    """Sharpness is gameable; the Winkler score is not.

    This is why the two are always reported together, and why the proper score
    is the one an objective function may use.
    """
    observed, ens = forecasts()
    assert sharpness(ens["overconfident"]) < sharpness(ens["calibrated"])
    good = coverage_by_level(ens["calibrated"], observed, levels=(0.8,))[0.8]
    bad = coverage_by_level(ens["overconfident"], observed, levels=(0.8,))[0.8]
    assert bad["interval_score"] > good["interval_score"]


def test_interval_score_is_minimized_at_the_true_quantiles():
    rng = np.random.default_rng(1)
    y = rng.normal(0.0, 1.0, 20000)
    level = 0.8
    true_half = 1.2815515655446004  # the 90th percentile of a standard normal
    best = interval_score(y, np.full(y.size, -true_half), np.full(y.size, true_half), level)
    for half in (0.6, 0.9, 1.7, 2.4):
        worse = interval_score(y, np.full(y.size, -half), np.full(y.size, half), level)
        assert worse > best


def test_reliability_curve_is_the_identity_when_calibrated():
    observed, ens = forecasts()
    curve = reliability_curve(ens["calibrated"], observed)
    assert np.abs(curve["gap"]).max() < 0.05


def test_reliability_curve_rejects_levels_outside_the_open_interval():
    observed, ens = forecasts()
    with pytest.raises(ValueError, match="strictly inside"):
        reliability_curve(ens["calibrated"], observed, levels=np.array([0.0, 0.5]))


# ----------------------------------------------------------------------
# CRPS decomposition
# ----------------------------------------------------------------------
def test_decomposition_sums_exactly_to_the_crps():
    """Reli + CRPS_pot = CRPS, to floating point.

    The identity is what makes the decomposition a decomposition rather than
    an approximation, and it is checked against an independent CRPS
    implementation so an error in either is caught.
    """
    observed, ens = forecasts()
    for name, e in ens.items():
        d = crps_decomposition(e, observed)
        assert d.reliability + d.potential_crps == pytest.approx(d.crps, rel=1e-10), name
        assert d.crps == pytest.approx(crps_ensemble(observed, e), rel=1e-10), name


def test_decomposition_identity_holds_for_resolution_and_uncertainty():
    observed, ens = forecasts()
    d = crps_decomposition(ens["calibrated"], observed)
    assert d.crps == pytest.approx(d.reliability - d.resolution + d.uncertainty, rel=1e-10)


def test_reliability_term_is_small_when_calibrated_and_large_when_not():
    observed, ens = forecasts()
    good = crps_decomposition(ens["calibrated"], observed)
    bad = crps_decomposition(ens["biased"], observed)
    assert good.reliability_share < 0.02
    assert bad.reliability_share > 0.3


def test_reliability_is_non_negative():
    observed, ens = forecasts()
    for name, e in ens.items():
        assert crps_decomposition(e, observed).reliability >= 0.0, name


def test_skill_against_climatology_is_positive_only_for_a_useful_forecast():
    observed, ens = forecasts()
    assert crps_decomposition(ens["calibrated"], observed).skill > 0.2
    # A badly biased forecast is worse than climatology, and says so.
    assert crps_decomposition(ens["biased"], observed).skill < 0.0


def test_uncertainty_equals_the_climatological_crps():
    """The uncertainty term must be the CRPS of the empirical distribution of
    the outcomes against itself, which is computable independently."""
    observed, _ = forecasts()
    # The climatological forecast: every period's ensemble is the whole
    # historical sample, so column j holds all N observations.
    climatological = np.tile(observed[:, None], (1, observed.size))
    clim = crps_ensemble(observed, climatological)
    d = crps_decomposition(climatological, observed)
    assert d.uncertainty == pytest.approx(clim, rel=1e-6)
    # And a climatological forecast has, by definition, no resolution.
    assert d.resolution == pytest.approx(0.0, abs=1e-6 * d.uncertainty)


# ----------------------------------------------------------------------
# validation and the combined report
# ----------------------------------------------------------------------
def test_rejects_a_single_member_ensemble():
    with pytest.raises(ValueError, match="at least two ensemble members"):
        crps_decomposition(np.zeros((1, 10)), np.zeros(10))


def test_rejects_misaligned_shapes():
    with pytest.raises(ValueError, match="periods"):
        crps_decomposition(np.zeros((5, 10)), np.zeros(9))


def test_rejects_a_one_dimensional_ensemble():
    with pytest.raises(ValueError, match=r"\(n_members, n_periods\)"):
        crps_decomposition(np.zeros(10), np.zeros(10))


def test_report_table_renders_and_verdict_matches_the_defect():
    observed, ens = forecasts()
    report = calibration_report(ens["overconfident"], observed)
    text = report.table()
    assert "CRPS" in text and "coverage" in text and "PIT" in text
    assert "overconfident" in report.verdict()
