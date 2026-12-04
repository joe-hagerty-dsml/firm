"""Forecasting models, from the honest floor upward.

:class:`HourlyClimatology` is the baseline every result must be reported
against - a model that cannot beat the empirical distribution by hour of day
has not demonstrated anything. :class:`AnalogEnsemble` is the production
method: historical analogs of the predictors, which inherit physical bounds and
conditional spread from the observations themselves.
"""

from firm.models.analog import AnalogEnsemble
from firm.models.climatology import HourlyClimatology

__all__ = ["HourlyClimatology", "AnalogEnsemble"]
