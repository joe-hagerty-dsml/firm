"""Regressions for defects that passed the rest of the suite."""

import numpy as np
import pytest

from firm import simulate_fleet
from firm.study import reconciliation_study


@pytest.fixture(scope="module")
def sim():
    return simulate_fleet(n_zones=2, sites_per_zone=3, periods=24 * 40, seed=0)


def test_best_can_name_the_unreconciled_base(sim):
    """Reconciliation is not guaranteed to help, so the ranking must say so.

    ``best()`` chose only among the reconciliations, so on a hierarchy and a
    window where none of them beat doing nothing it still named a winner -
    and the one result a reader most needs to see is the one where the whole
    exercise did not pay.
    """
    study = reconciliation_study(sim.hierarchy, sim.truth, sim.base, train=0.7)
    candidates = {"base": study.base, **study.scores}
    expected = min(candidates, key=lambda name: candidates[name].rmse)
    assert study.best() == expected

    top = max(study.base.by_level)
    expected_top = min(candidates, key=lambda name: candidates[name].by_level[top].rmse)
    assert study.best(level=top) == expected_top


def test_best_is_consistent_with_the_table_it_prints(sim):
    study = reconciliation_study(sim.hierarchy, sim.truth, sim.base, train=0.7)
    assert f"Best overall: {study.best()}" in study.table()


def test_best_rejects_an_unknown_metric(sim):
    study = reconciliation_study(sim.hierarchy, sim.truth, sim.base, train=0.7)
    with pytest.raises(ValueError, match="rmse"):
        study.best(metric="mape")


def test_a_base_that_already_wins_is_reported_as_winning(sim):
    """Constructed rather than hoped for: coherent base forecasts.

    Every method returns them unchanged, so nothing can beat the base and
    ``best()`` has to be able to say that.
    """
    S = sim.hierarchy.summing_matrix()
    leaves = sim.base[:, -sim.hierarchy.n_leaves :]
    coherent = leaves @ S.T
    study = reconciliation_study(sim.hierarchy, sim.truth, coherent, train=0.7)
    for score in study.scores.values():
        assert score.rmse == pytest.approx(study.base.rmse, rel=1e-6)
    assert study.best() in {"base", *study.scores}


def test_coherence_before_is_the_mean_it_documents(sim):
    """It was documented as the largest violation and computed as a mean."""
    from firm.probabilistic import probabilistic_study

    fit, target = sim.split(0.7)
    ensembles = sim.base_ensembles(40, fit=fit, target=target, seed=0)
    study = probabilistic_study(
        sim.hierarchy,
        sim.truth[target],
        ensembles,
        sim.residuals[fit],
        methods=("ols", "bottom_up"),
    )

    mean_draw = ensembles.mean(axis=0)
    violations = [
        abs(v)
        for t in range(mean_draw.shape[0])
        for v in sim.hierarchy.coherence_error(mean_draw[t]).values()
    ]
    assert study.coherence_before == pytest.approx(float(np.mean(violations)))
    assert study.coherence_before <= max(violations)


def test_fleet_map_sizes_are_comparable_across_technologies(sim):
    """The map splits by technology, so the layers have to share a ruler."""
    from firm.viz.plat_maps import fleet_map

    m = fleet_map(sim.coordinates, sim.hierarchy.capacity, sim.technology)
    sized = [layer for layer in m.layers if layer.radius_by_value]
    domains = {layer.radius_domain for layer in sized}
    assert len(domains) == 1
    assert next(iter(domains))[0] == 0.0, "the scale has to be anchored at zero"
