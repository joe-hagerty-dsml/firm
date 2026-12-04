"""Reconciliation tests.

The structural properties are asserted directly rather than inferred from
accuracy, because a sign error in G leaves the output plausible-looking and
still coherent - it is only the unbiasedness and idempotence identities that
catch it.
"""

import numpy as np
import pytest

from firm.hierarchy import Hierarchy
from firm.reconcile import (
    METHODS,
    is_coherent,
    projection_matrix,
    reconcile,
    reconcile_paths,
    reconciliation_matrix,
    shrink_covariance,
)


def h():
    return Hierarchy.from_paths(
        {
            "s1": ["ISO", "north"],
            "s2": ["ISO", "north"],
            "s3": ["ISO", "south"],
            "s4": ["ISO", "south"],
        }
    )


def residuals(seed: int = 0, n: int = 400, rho: float = 0.6) -> np.ndarray:
    """Correlated leaf errors, aggregated consistently, plus aggregate noise."""
    rng = np.random.default_rng(seed)
    S = h().summing_matrix()
    common = rng.standard_normal((n, 1))
    leaf = rho * common + np.sqrt(1 - rho**2) * rng.standard_normal((n, 4))
    out = leaf @ S.T
    out[:, :3] += 0.4 * rng.standard_normal((n, 3))  # aggregate model's own error
    return out


# ----------------------------------------------------------------------
# structural identities
# ----------------------------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_projection_is_idempotent(method):
    P = projection_matrix(h().summing_matrix(), method=method, residuals=residuals())
    np.testing.assert_allclose(P @ P, P, atol=1e-9)


@pytest.mark.parametrize("method", METHODS)
def test_projection_preserves_coherent_vectors(method):
    """P S = S: an already-coherent forecast must come back unchanged.

    This is the unbiasedness condition - if the base forecasts are unbiased,
    the reconciled ones are too - and it is the property that distinguishes a
    reconciliation from an arbitrary linear smoother.
    """
    S = h().summing_matrix()
    P = projection_matrix(S, method=method, residuals=residuals())
    np.testing.assert_allclose(P @ S, S, atol=1e-9)


@pytest.mark.parametrize("method", METHODS)
def test_output_is_coherent(method):
    hier = h()
    rng = np.random.default_rng(1)
    base = rng.uniform(5.0, 50.0, hier.n_series)
    rec = reconcile(hier.summing_matrix(), base, method=method, residuals=residuals())
    assert is_coherent(hier.summing_matrix(), rec)
    for name, violation in hier.coherence_error(rec).items():
        assert violation == pytest.approx(0.0, abs=1e-9), name


def test_ols_is_the_orthogonal_projection():
    """OLS must be the *closest* coherent vector in Euclidean distance."""
    S = h().summing_matrix()
    rng = np.random.default_rng(2)
    base = rng.standard_normal(S.shape[0]) * 10 + 30
    rec = reconcile(S, base, method="ols")
    d = np.linalg.norm(base - rec)
    # Any other coherent vector must be at least as far away.
    for _ in range(200):
        other = S @ (rng.standard_normal(S.shape[1]) * 5 + base[-4:] / 1.0)
        assert np.linalg.norm(base - other) >= d - 1e-9


def test_reconciliation_matrix_rejects_mismatched_weights():
    S = h().summing_matrix()
    with pytest.raises(ValueError, match="to match S"):
        reconciliation_matrix(S, np.eye(3))


def test_unknown_method_is_rejected():
    S = h().summing_matrix()
    with pytest.raises(ValueError, match="method must be one of"):
        reconcile(S, np.ones(S.shape[0]), method="magic")


def test_methods_needing_residuals_refuse_to_degrade_silently():
    S = h().summing_matrix()
    for method in ("wls_var", "mint_shrink"):
        with pytest.raises(ValueError, match="needs in-sample residuals"):
            reconcile(S, np.ones(S.shape[0]), method=method)


def test_wrong_length_base_is_rejected():
    S = h().summing_matrix()
    with pytest.raises(ValueError, match="expected 7 base forecasts"):
        reconcile(S, np.ones(4), method="ols")


# ----------------------------------------------------------------------
# shrinkage
# ----------------------------------------------------------------------
def test_shrinkage_discards_off_diagonals_that_carry_no_signal():
    """Independent errors must shrink to the diagonal.

    This is the estimator refusing to trust off-diagonals that are
    indistinguishable from noise, and it is the behavior that makes MinT safe
    to run on a short history instead of catastrophic. Averaged over seeds
    because a single draw of 42 off-diagonal entries at T = 8 is itself
    extremely noisy - the point is the expected behavior, not one sample.
    """
    lams = [
        shrink_covariance(np.random.default_rng(s).standard_normal((8, 7)))[1] for s in range(50)
    ]
    assert float(np.mean(lams)) > 0.8


def test_shrinkage_falls_as_the_sample_grows():
    """The identification story, stated as a monotonicity.

    The same process measured on a short and a long window: the short one
    shrinks harder, because the same off-diagonals carry more estimation
    variance there.

    Worth noting what the numbers are *not*. On hierarchical error data even
    twelve observations give a modest intensity, because a parent's error and
    its children's errors are correlated structurally - the parent is close to
    their sum - and a structural correlation is identifiable almost
    immediately. MinT therefore rarely degenerates to ``wls_var`` on a real
    hierarchy; the near-one intensities appear with genuinely unrelated
    series, which the test above covers.
    """
    _, short = shrink_covariance(residuals(seed=11, n=12))
    _, long = shrink_covariance(residuals(seed=11, n=4000))
    assert short > long
    assert long < 0.1


def test_shrinkage_goes_to_zero_when_correlations_are_well_determined():
    _, lam = shrink_covariance(residuals(n=4000))
    assert lam < 0.1


def test_shrunk_covariance_is_positive_definite():
    W, _ = shrink_covariance(residuals(n=12))
    assert np.all(np.linalg.eigvalsh(W) > 0)


def test_shrinkage_rejects_a_sample_too_short_to_estimate_anything():
    with pytest.raises(ValueError, match="at least three"):
        shrink_covariance(np.zeros((2, 4)))


def test_shrinkage_rejects_wrong_dimensionality():
    with pytest.raises(ValueError, match="n_observations, n_series"):
        shrink_covariance(np.zeros(10))


# ----------------------------------------------------------------------
# MinT optimality
# ----------------------------------------------------------------------
def test_mint_beats_ols_on_trace_mse_with_correlated_errors():
    """The theorem, checked by simulation.

    MinT minimizes the trace of the reconciled error covariance among unbiased
    coherent forecasts. With correlated, heteroscedastic errors it must
    therefore beat OLS, which weights every series equally. If this fails,
    either the covariance estimate or the G formula is wrong.
    """
    hier = h()
    S = hier.summing_matrix()
    train, test = residuals(seed=4, n=600), residuals(seed=5, n=600)
    truth = np.zeros(S.shape[0])  # errors are deviations from a zero truth

    P_ols = projection_matrix(S, method="ols")
    P_mint = projection_matrix(S, method="mint_shrink", residuals=train)
    mse_ols = float((((test @ P_ols.T) - truth) ** 2).mean())
    mse_mint = float((((test @ P_mint.T) - truth) ** 2).mean())
    assert mse_mint < mse_ols


def test_mint_reduces_to_wls_var_when_errors_are_independent():
    """With a diagonal covariance there is nothing for MinT to exploit."""
    rng = np.random.default_rng(6)
    S = h().summing_matrix()
    indep = rng.standard_normal((5000, S.shape[0])) * np.array([3, 2, 2, 1, 1, 1, 1])
    P_mint = projection_matrix(S, method="mint_shrink", residuals=indep)
    P_wls = projection_matrix(S, method="wls_var", residuals=indep)
    np.testing.assert_allclose(P_mint, P_wls, atol=0.05)


# ----------------------------------------------------------------------
# path reconciliation
# ----------------------------------------------------------------------
def test_reconcile_paths_makes_every_draw_coherent():
    hier = h()
    rng = np.random.default_rng(7)
    paths = rng.uniform(1.0, 30.0, (500, hier.n_series))
    rec = reconcile_paths(hier.summing_matrix(), paths, residuals=residuals())
    for draw in rec[::50]:
        assert is_coherent(hier.summing_matrix(), draw)


def test_reconciled_quantiles_are_coherent_but_summed_quantiles_are_not():
    """The point of reconciling draws rather than quantiles.

    The summed 90th percentile of the leaves overstates the aggregate's 90th
    percentile, because the leaves do not peak together. Reconciling draws and
    then taking the quantile gets it right; adding the quantiles does not.
    """
    hier = h()
    S = hier.summing_matrix()
    rng = np.random.default_rng(8)
    leaf_draws = rng.normal(20.0, 5.0, (4000, 4))
    paths = leaf_draws @ S.T
    paths[:, :3] += rng.normal(0.0, 3.0, (4000, 3))  # incoherent aggregates

    rec = reconcile_paths(S, paths, method="ols")
    q90 = np.quantile(rec, 0.9, axis=0)
    top = hier.index_of("ISO")

    summed_leaf_q90 = q90[-4:].sum()
    assert q90[top] < summed_leaf_q90 * 0.95  # strictly and substantially narrower
    # And the coherent joint still reproduces the aggregate exactly, draw by draw.
    np.testing.assert_allclose(rec[:, top], rec[:, -4:].sum(axis=1), atol=1e-9)


def test_reconcile_paths_rejects_wrong_orientation():
    S = h().summing_matrix()
    with pytest.raises(ValueError, match="series per draw"):
        reconcile_paths(S, np.zeros((100, 3)), method="ols")


def test_bottom_up_paths_match_bottom_up_points():
    S = h().summing_matrix()
    rng = np.random.default_rng(9)
    paths = rng.uniform(1.0, 10.0, (50, S.shape[0]))
    rec = reconcile_paths(S, paths, method="bottom_up")
    expected = np.vstack([reconcile(S, p, method="bottom_up") for p in paths])
    np.testing.assert_allclose(rec, expected)


# ----------------------------------------------------------------------
# the vectorized path must equal the loop
# ----------------------------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_matrix_form_matches_per_period_calls(method):
    hier = h()
    S = hier.summing_matrix()
    res = residuals()
    rng = np.random.default_rng(10)
    base = rng.uniform(5.0, 40.0, (30, hier.n_series))
    P = projection_matrix(S, method=method, residuals=res)
    looped = np.vstack([reconcile(S, row, method=method, residuals=res) for row in base])
    np.testing.assert_allclose(base @ P.T, looped, atol=1e-9)
