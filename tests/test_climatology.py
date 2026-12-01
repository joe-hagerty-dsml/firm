import numpy as np
import pytest

from firm.models.climatology import HourlyClimatology


def test_ensemble_shape_and_support():
    rng = np.random.default_rng(0)
    hours = np.tile(np.arange(24), 50)
    y = 50 * np.sin(np.pi * hours / 24).clip(0) + rng.normal(0, 1, size=hours.size)
    model = HourlyClimatology().fit(y, hours)
    fc = model.predict(np.arange(24), np.arange(24), n_scenarios=64)
    assert fc.values.shape == (64, 24)
    assert fc.unit == "MW"


def test_night_hours_stay_near_zero():
    hours = np.tile(np.arange(24), 40)
    y = np.where((hours >= 7) & (hours <= 19), 40.0, 0.0)
    fc = HourlyClimatology().fit(y, hours).predict(np.array([2, 3]), np.arange(2), n_scenarios=10)
    assert fc.values.max() == 0.0


def test_unseen_hour_raises():
    hours = np.array([1, 1, 2])
    model = HourlyClimatology().fit(np.array([1.0, 2.0, 3.0]), hours)
    with pytest.raises(ValueError):
        model.predict(np.array([5]), np.arange(1))
