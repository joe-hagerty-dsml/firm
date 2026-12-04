"""Model tests - the analog ensemble, and the baseline it must beat."""

import numpy as np
import pytest
from filt import crps_ensemble

from firm.calibration import calibration_report
from firm.models import AnalogEnsemble, HourlyClimatology


def wind_archive(n_days: int = 200, seed: int = 0):
    """A persistent wind resource, its power output, and an NWP forecast of it."""
    rng = np.random.default_rng(seed)
    n = 24 * n_days
    hours = np.arange(n) % 24
    latent = np.empty(n)
    v = 0.0
    for t in range(n):
        v = 0.93 * v + np.sqrt(1 - 0.93**2) * rng.standard_normal()
        latent[t] = v
    speed = 9.0 + 3.0 * latent + 0.8 * np.sin(2 * np.pi * hours / 24)
    power = np.where(speed < 3.0, 0.0, 150.0 / (1.0 + np.exp(-(speed - 9.0) / 1.8)))
    forecast_speed = speed + 0.9 * rng.standard_normal(n)
    return hours, forecast_speed, power


# ----------------------------------------------------------------------
# climatology baseline
# ----------------------------------------------------------------------
def test_climatology_ensemble_shape_and_unit():
    hours, _, power = wind_archive(60)
    fc = HourlyClimatology().fit(power, hours).predict(np.arange(24), np.arange(24), 64)
    assert fc.values.shape == (64, 24)
    assert fc.unit == "MW"


def test_climatology_night_hours_stay_at_zero():
    hours = np.tile(np.arange(24), 40)
    y = np.where((hours >= 7) & (hours <= 19), 40.0, 0.0)
    fc = HourlyClimatology().fit(y, hours).predict(np.array([2, 3]), np.arange(2), 10)
    assert fc.values.max() == 0.0


def test_climatology_rejects_an_unseen_hour():
    model = HourlyClimatology().fit(np.array([1.0, 2.0, 3.0]), np.array([1, 1, 2]))
    with pytest.raises(ValueError, match="no training observations"):
        model.predict(np.array([5]), np.arange(1))


# ----------------------------------------------------------------------
# analog ensemble
# ----------------------------------------------------------------------
def test_analog_beats_climatology_by_a_wide_margin():
    hours, speed, power = wind_archive(200)
    n = power.size
    cut = 24 * 150
    held_out = np.zeros(n, dtype=bool)
    held_out[cut:] = True

    analog = AnalogEnsemble(n_members=25).fit(speed[:, None], power, hours)
    fc = analog.predict(speed[cut:, None], hours[cut:], exclude=held_out)
    clim = HourlyClimatology().fit(power[:cut], hours[:cut])
    fc_clim = clim.predict(hours[cut:], np.arange(n - cut), n_scenarios=100)

    analog_crps = crps_ensemble(power[cut:], fc.values)
    clim_crps = crps_ensemble(power[cut:], fc_clim.values)
    assert analog_crps < 0.5 * clim_crps


def test_analog_members_are_always_physically_possible():
    """Every member is an observation, so no member can be impossible.

    The property that distinguishes the analog ensemble from a parametric
    interval, which will happily put mass below zero at a site that is off.
    """
    hours, speed, power = wind_archive(150)
    analog = AnalogEnsemble(n_members=20).fit(speed[:, None], power, hours)
    fc = analog.predict(speed[:200, None], hours[:200])
    assert fc.values.min() >= power.min()
    assert fc.values.max() <= power.max()
    assert np.isin(fc.values, power).all()


def test_analog_spread_is_wider_in_the_steep_part_of_the_power_curve():
    """Conditional heteroscedasticity, inherited rather than modeled.

    Around 9 m/s a 1 m/s speed error is a 30% output error; at 15 m/s it is
    nothing, because the turbine is already at rated. A parametric model must
    be given predictors to learn this. The analogs get it from physics.
    """
    hours, speed, power = wind_archive(250)
    analog = AnalogEnsemble(n_members=25, match_hour=False).fit(speed[:, None], power, hours)
    steep = np.array([9.0] * 40)
    rated = np.array([16.0] * 40)
    spread_steep = analog.predict(steep[:, None]).values.std(axis=0).mean()
    spread_rated = analog.predict(rated[:, None]).values.std(axis=0).mean()
    assert spread_steep > 3.0 * spread_rated


def test_analog_is_roughly_calibrated_out_of_sample():
    hours, speed, power = wind_archive(220)
    cut = 24 * 170
    held_out = np.zeros(power.size, dtype=bool)
    held_out[cut:] = True
    analog = AnalogEnsemble(n_members=30).fit(speed[:, None], power, hours)
    fc = analog.predict(speed[cut:, None], hours[cut:], exclude=held_out)
    report = calibration_report(fc.values, power[cut:])
    assert abs(report.coverage[0.9]["gap"]) < 0.08
    assert report.decomposition.reliability_share < 0.10


def test_excluding_the_target_window_removes_the_leak():
    """Self-matching is the leak this parameter exists to stop.

    Without ``exclude``, the nearest analog of a period inside the archive is
    the period itself at distance zero, so the ensemble is centered on the
    answer and the skill is fictional.
    """
    hours, speed, power = wind_archive(150)
    analog = AnalogEnsemble(n_members=10).fit(speed[:, None], power, hours)
    window = slice(24 * 100, 24 * 110)
    mask = np.zeros(power.size, dtype=bool)
    mask[window] = True

    leaky = analog.predict(speed[window, None], hours[window])
    honest = analog.predict(speed[window, None], hours[window], exclude=mask)
    assert crps_ensemble(power[window], leaky.values) < crps_ensemble(power[window], honest.values)


def test_trend_window_distinguishes_rising_from_falling():
    """What makes it an analog ensemble rather than nearest neighbors.

    Two periods with the same predictor value but opposite trends should not
    be matched to each other, and widening the window is what prevents it.
    """
    hours, speed, power = wind_archive(200)
    cut = 24 * 150
    mask = np.zeros(power.size, dtype=bool)
    mask[cut:] = True
    scores = {}
    for window in (0, 2):
        model = AnalogEnsemble(n_members=25, window=window).fit(speed[:, None], power, hours)
        fc = model.predict(speed[cut:, None], hours[cut:], exclude=mask)
        scores[window] = crps_ensemble(power[cut:], fc.values)
    assert scores[2] < scores[0]


def test_analog_rejects_a_single_member_request():
    with pytest.raises(ValueError, match="at least 2"):
        AnalogEnsemble(n_members=1)


def test_analog_rejects_an_archive_too_short_for_the_ensemble_size():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="too short"):
        AnalogEnsemble(n_members=25, match_hour=False).fit(
            rng.standard_normal((40, 1)), rng.standard_normal(40)
        )


def test_analog_requires_hours_when_matching_on_them():
    hours, speed, power = wind_archive(100)
    with pytest.raises(ValueError, match="needs the hour"):
        AnalogEnsemble().fit(speed[:, None], power)


def test_analog_reports_when_too_few_analogs_are_admissible():
    hours, speed, power = wind_archive(100)
    model = AnalogEnsemble(n_members=25).fit(speed[:, None], power, hours)
    blocked = np.ones(power.size, dtype=bool)
    blocked[:10] = False
    with pytest.raises(ValueError, match="admissible analogs"):
        model.predict(speed[:5, None], hours[:5], exclude=blocked)


def test_analog_rejects_a_predictor_count_mismatch():
    hours, speed, power = wind_archive(100)
    model = AnalogEnsemble(n_members=10).fit(speed[:, None], power, hours)
    with pytest.raises(ValueError, match="expected 1 predictors"):
        model.predict(np.column_stack([speed[:10], speed[:10]]), hours[:10])


def test_fit_weights_selects_the_informative_predictor():
    """Given one real predictor and one pure noise column, the search must
    put its weight on the real one."""
    hours, speed, power = wind_archive(120)
    rng = np.random.default_rng(5)
    noise = rng.standard_normal(power.size) * speed.std()
    X = np.column_stack([speed, noise])
    model = AnalogEnsemble(n_members=15, match_hour=False).fit_weights(X, power, hours, folds=2)
    assert model.weights is not None
    assert model.weights[0] > model.weights[1]


def test_predict_metadata_records_the_configuration():
    hours, speed, power = wind_archive(100)
    fc = (
        AnalogEnsemble(n_members=12, window=2)
        .fit(speed[:, None], power, hours)
        .predict(speed[:48, None], hours[:48])
    )
    assert fc.meta["model"] == "analog_ensemble"
    assert fc.meta["n_members"] == 12.0
    assert fc.meta["window"] == 2.0
