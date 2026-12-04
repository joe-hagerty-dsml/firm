"""Study tests, including the regime claims the documentation makes.

The documentation asserts that each method is right somewhere. These tests hold
it to that, so a change which makes MinT look good everywhere - usually by
accidentally making the simulator degenerate - fails the build.
"""

import numpy as np
import pytest

from firm.probabilistic import probabilistic_study, reconcile_ensembles, score_ensembles
from firm.simulate import simulate_fleet
from firm.study import reconciliation_study

SMALL = dict(n_zones=2, sites_per_zone=3, periods=24 * 40)
MID = dict(n_zones=3, sites_per_zone=4, periods=24 * 60)


def test_simulated_truth_is_coherent_and_base_is_not():
    sim = simulate_fleet(seed=0, **SMALL)
    assert max(abs(v) for v in sim.hierarchy.coherence_error(sim.truth[0]).values()) < 1e-9
    assert max(abs(v) for v in sim.hierarchy.coherence_error(sim.base[0]).values()) > 1.0


def test_output_respects_physical_bounds():
    sim = simulate_fleet(seed=1, **SMALL)
    cap = sim.hierarchy.capacity_vector()
    assert sim.truth.min() >= 0.0
    assert (sim.truth <= cap[None, :] + 1e-6).all()
    assert sim.base.min() >= 0.0


def test_solar_output_is_exactly_zero_at_night():
    sim = simulate_fleet(seed=2, solar_share=1.0, **SMALL)
    night = np.isin(sim.hours, [0, 1, 2, 3, 23])
    leaves = sim.truth[:, -sim.hierarchy.n_leaves :]
    assert leaves[night].max() == 0.0


def test_site_errors_are_spatially_correlated_when_the_field_is():
    """The premise of the whole package, checked rather than asserted."""
    correlated = simulate_fleet(seed=3, correlation_km=200.0, **SMALL)
    independent = simulate_fleet(seed=3, correlation_km=0.0, **SMALL)

    def mean_leaf_correlation(sim):
        r = sim.residuals[:, -sim.hierarchy.n_leaves :]
        c = np.corrcoef(r.T)
        off = ~np.eye(c.shape[0], dtype=bool)
        return float(c[off].mean())

    assert mean_leaf_correlation(correlated) > mean_leaf_correlation(independent)
    assert mean_leaf_correlation(independent) < 0.15


def test_simulator_rejects_a_degenerate_aggregate_error_share():
    with pytest.raises(ValueError, match="strictly inside"):
        simulate_fleet(aggregate_error_share=0.0, **SMALL)


def test_split_is_chronological():
    sim = simulate_fleet(seed=4, **SMALL)
    train, test = sim.split(0.7)
    assert train.stop == test.start
    assert test.stop == sim.truth.shape[0]


# ----------------------------------------------------------------------
# point reconciliation study
# ----------------------------------------------------------------------
def test_mint_wins_on_a_correlated_fleet_at_every_level():
    sim = simulate_fleet(seed=5, **MID)
    study = reconciliation_study(sim.hierarchy, sim.truth, sim.base)
    assert study.best() == "mint_shrink"
    assert study.best(level=sim.hierarchy.depth) == "mint_shrink"
    assert study.scores["mint_shrink"].skill_vs_base > 0.1


def test_mint_needs_enough_data_to_earn_its_advantage():
    """The caveat on MinT, pinned down so it cannot be quietly dropped.

    MinT estimates an n-by-n covariance. On a twenty-two series hierarchy with
    two months of history it wins on every seed tried; on an eight-series
    hierarchy with forty days it wins less than half the time, because the
    covariance estimate is then noisier than the structure it is correcting
    and OLS - which estimates nothing - is competitive.

    This is the reason the ladder exists rather than a single recommended
    method, and the reason :meth:`ReconciliationStudy.table` prints the
    shrinkage intensity next to the scores.
    """

    def mint_wins(cfg):
        return sum(
            reconciliation_study(
                (sim := simulate_fleet(seed=s, **cfg)).hierarchy, sim.truth, sim.base
            ).best()
            == "mint_shrink"
            for s in range(8)
        )

    assert mint_wins(MID) == 8
    assert mint_wins(SMALL) < 6


def test_bottom_up_is_catastrophic_at_the_top_when_aggregate_models_are_informative():
    """The result that motivates reconciliation at all.

    Bottom-up discards the aggregate forecasts. When those forecasts are the
    good ones - which they are, because idiosyncratic site noise cancels in a
    sum - discarding them is expensive, and the cost lands entirely at the top
    of the hierarchy.
    """
    sim = simulate_fleet(seed=6, aggregate_error_share=0.4, **SMALL)
    study = reconciliation_study(sim.hierarchy, sim.truth, sim.base)
    top = sim.hierarchy.depth
    assert study.scores["bottom_up"].by_level[top].rmse > 1.5 * study.base.by_level[top].rmse
    # And it leaves the leaves untouched, by construction.
    np.testing.assert_allclose(
        study.scores["bottom_up"].by_level[0].rmse, study.base.by_level[0].rmse, rtol=1e-9
    )


def test_bottom_up_becomes_the_best_method_when_aggregate_models_add_nothing():
    """The regime where bottom-up is right, which the docs claim exists."""
    sim = simulate_fleet(seed=7, aggregate_error_share=0.98, **SMALL)
    study = reconciliation_study(sim.hierarchy, sim.truth, sim.base)
    assert study.scores["bottom_up"].skill_vs_base > 0.3
    assert study.scores["bottom_up"].rmse < study.scores["ols"].rmse


def test_structural_weighting_closes_the_gap_when_errors_are_independent():
    """wls_struct assumes independent leaf errors. Make that true and it works."""
    independent = simulate_fleet(seed=8, correlation_km=0.0, **MID)
    correlated = simulate_fleet(seed=8, correlation_km=250.0, **MID)

    def relative_gap(sim):
        s = reconciliation_study(sim.hierarchy, sim.truth, sim.base).scores
        return s["wls_struct"].rmse / s["mint_shrink"].rmse

    assert relative_gap(independent) < relative_gap(correlated)


def test_every_method_produces_coherent_test_window_forecasts():
    sim = simulate_fleet(seed=9, **SMALL)
    study = reconciliation_study(sim.hierarchy, sim.truth, sim.base)
    for method, fc in study.reconciled.items():
        worst = max(abs(v) for v in sim.hierarchy.coherence_error(fc[0]).values())
        assert worst < 1e-8, method


def test_study_reports_capacity_normalized_error_when_capacity_is_known():
    sim = simulate_fleet(seed=10, **SMALL)
    study = reconciliation_study(sim.hierarchy, sim.truth, sim.base)
    for score in study.scores["mint_shrink"].by_level.values():
        assert score.nrmse is not None
        assert 0.0 < score.nrmse < 1.0


def test_study_table_renders():
    sim = simulate_fleet(seed=11, **SMALL)
    text = reconciliation_study(sim.hierarchy, sim.truth, sim.base).table()
    assert "mint_shrink" in text and "skill" in text and "shrinkage" in text


def test_study_rejects_a_shape_mismatch():
    sim = simulate_fleet(seed=12, **SMALL)
    with pytest.raises(ValueError, match="Hierarchy.names order"):
        reconciliation_study(sim.hierarchy, sim.truth[:, :-1], sim.base[:, :-1])


def test_study_rejects_an_unknown_method():
    sim = simulate_fleet(seed=13, **SMALL)
    with pytest.raises(ValueError, match="unknown methods"):
        reconciliation_study(sim.hierarchy, sim.truth, sim.base, methods=("ols", "voodoo"))


# ----------------------------------------------------------------------
# probabilistic reconciliation
# ----------------------------------------------------------------------
def test_reconciled_ensembles_are_coherent_in_every_draw():
    sim = simulate_fleet(seed=14, **SMALL)
    fit, test = sim.split(0.7)
    ens = sim.base_ensembles(40, fit=fit, target=test, seed=0)
    rec = reconcile_ensembles(sim.hierarchy, ens, residuals=sim.residuals[fit])
    for k in range(0, rec.shape[0], 9):
        worst = max(abs(v) for v in sim.hierarchy.coherence_error(rec[k, 0]).values())
        assert worst < 1e-8


def test_reconciling_draws_improves_crps_without_losing_coverage():
    """The headline probabilistic result, and the caveat beside it.

    MinT must improve CRPS *and* keep the top-level interval honest. The
    methods that ignore the covariance buy their sharpness by becoming
    overconfident, which a CRPS-only comparison would reward.
    """
    sim = simulate_fleet(seed=15, n_zones=3, sites_per_zone=4, periods=24 * 60)
    fit, test = sim.split(0.7)
    ens = sim.base_ensembles(120, fit=fit, target=test, seed=1)
    study = probabilistic_study(sim.hierarchy, sim.truth[test], ens, sim.residuals[fit])

    top = sim.hierarchy.depth
    mint = study.scores["mint_shrink"][top]
    base = study.base[top]
    assert mint.crps < base.crps
    assert mint.width_80 < base.width_80  # sharper
    assert abs(mint.coverage_gap) <= abs(base.coverage_gap) + 2.0  # and no less honest


def test_independent_resampling_would_understate_aggregate_spread():
    """Why the ensemble bootstrap resamples whole error vectors.

    Shuffling each series' draws independently destroys the cross-series
    dependence. The aggregate distribution then comes out far too narrow,
    because independent site errors cancel in the sum and correlated ones do
    not. This is the error the aligned bootstrap exists to avoid.
    """
    sim = simulate_fleet(seed=16, **MID)
    hier = sim.hierarchy
    fit, test = sim.split(0.7)
    aligned = sim.base_ensembles(200, fit=fit, target=test, seed=2)

    # Shuffle each leaf's draws independently, breaking the alignment while
    # leaving every leaf's own marginal distribution untouched.
    rng = np.random.default_rng(0)
    leaves = aligned[:, :, -hier.n_leaves :].copy()
    for j in range(leaves.shape[2]):
        leaves[:, :, j] = leaves[rng.permutation(leaves.shape[0]), :, j]

    # The comparison has to be on the *aggregate*, re-summed from the leaves.
    # A permutation cannot change a single series' marginal spread, so only
    # the sum reveals what was lost.
    weights = hier.summing_matrix()[hier.index_of(hier.names[0])]
    spread_aligned = float(np.std(aligned[:, :, -hier.n_leaves :] @ weights, axis=0).mean())
    spread_shuffled = float(np.std(leaves @ weights, axis=0).mean())
    assert spread_shuffled < 0.9 * spread_aligned


def test_score_ensembles_rejects_a_two_dimensional_array():
    sim = simulate_fleet(seed=17, **SMALL)
    with pytest.raises(ValueError, match="n_draws, n_periods, n_series"):
        score_ensembles(sim.hierarchy, sim.truth, sim.base)


def test_probabilistic_table_renders_and_reports_the_incoherence():
    sim = simulate_fleet(seed=18, **SMALL)
    fit, test = sim.split(0.7)
    ens = sim.base_ensembles(30, fit=fit, target=test, seed=3)
    study = probabilistic_study(sim.hierarchy, sim.truth[test], ens, sim.residuals[fit])
    assert study.coherence_before > 1.0
    assert "mint_shrink" in study.table()
