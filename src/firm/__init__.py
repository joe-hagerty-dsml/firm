"""firm - probabilistic renewable generation forecasting with coherent hierarchies.

A fleet forecast is not one forecast. It is a site forecast for the scheduler,
a zone forecast for the trader, and an ISO forecast for the reserve study, and
unless they add up, those three people are acting on three different views of
the same fleet. This package makes them add up, and does it in the way that
also makes them more accurate.

The pieces, in the order they are used:

===========================  ====================================================
:class:`Hierarchy`           the aggregation structure - nested or crossed
:mod:`firm.reconcile`        the reconciliation ladder, bottom-up through MinT
:mod:`firm.probabilistic`    coherent *distributions*, by reconciling draws
:mod:`firm.calibration`      whether the distributions mean anything
:mod:`firm.study`            out-of-sample comparison, level by level
:mod:`firm.models`           baselines and the analog ensemble
:mod:`firm.simulate`         a correlated fleet to test any of this against
:mod:`firm.viz`              fleet maps, via ``plat``
===========================  ====================================================
"""

from firm.calibration import CalibrationReport, calibration_report, crps_decomposition
from firm.hierarchy import Hierarchy
from firm.probabilistic import probabilistic_study, reconcile_ensembles
from firm.reconcile import (
    bottom_up,
    mint_reconcile,
    ols_reconcile,
    projection_matrix,
    reconcile,
    reconcile_paths,
    shrink_covariance,
)
from firm.simulate import simulate_fleet
from firm.study import reconciliation_study

__version__ = "0.2.0"
__all__ = [
    "Hierarchy",
    "bottom_up",
    "ols_reconcile",
    "mint_reconcile",
    "reconcile",
    "reconcile_paths",
    "projection_matrix",
    "shrink_covariance",
    "reconcile_ensembles",
    "probabilistic_study",
    "reconciliation_study",
    "calibration_report",
    "crps_decomposition",
    "CalibrationReport",
    "simulate_fleet",
]
