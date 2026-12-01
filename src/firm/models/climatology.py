"""Climatology baseline - the honest floor for generation forecasting."""

from __future__ import annotations

import numpy as np
from filt import ScenarioSet


class HourlyClimatology:
    """Empirical distribution of output by hour of day.

    Produces a genuine ensemble (resampled historical analogues) rather than a
    point forecast, so it can be scored with CRPS alongside everything else.
    """

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self._by_hour: dict[int, np.ndarray] = {}

    def fit(self, y: np.ndarray, hours: np.ndarray) -> HourlyClimatology:
        y = np.asarray(y, dtype=float)
        hours = np.asarray(hours, dtype=int)
        if len(y) != len(hours):
            raise ValueError("y and hours must align")
        self._by_hour = {h: y[hours == h] for h in np.unique(hours)}
        return self

    def predict(self, hours: np.ndarray, index: np.ndarray, n_scenarios: int = 100) -> ScenarioSet:
        if not self._by_hour:
            raise RuntimeError("call fit() first")
        rng = np.random.default_rng(self.seed)
        hours = np.asarray(hours, dtype=int)
        draws = np.empty((n_scenarios, len(hours)))
        for j, h in enumerate(hours):
            pool = self._by_hour.get(int(h))
            if pool is None or pool.size == 0:
                raise ValueError(f"no training observations for hour {h}")
            draws[:, j] = rng.choice(pool, size=n_scenarios)
        return ScenarioSet(draws, index, "MW", {"model": "hourly_climatology"})
