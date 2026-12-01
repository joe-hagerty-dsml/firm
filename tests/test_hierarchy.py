import numpy as np
import pytest

from firm.hierarchy import Hierarchy
from firm.reconcile import bottom_up, ols_reconcile


def h():
    return Hierarchy(
        leaves=["site_a", "site_b", "site_c"],
        parents={"zone_north": ["site_a", "site_b"], "zone_south": ["site_c"]},
    )


def test_rejects_unknown_leaf():
    with pytest.raises(ValueError):
        Hierarchy(leaves=["a"], parents={"z": ["a", "ghost"]})


def test_summing_matrix_shape_and_sums():
    S = h().summing_matrix()
    assert S.shape == (5, 3)
    leaf = np.array([1.0, 2.0, 4.0])
    np.testing.assert_allclose(bottom_up(S, leaf), [3.0, 4.0, 1.0, 2.0, 4.0])


def test_ols_reconciliation_restores_coherence():
    S = h().summing_matrix()
    incoherent = np.array([10.0, 4.0, 1.0, 2.0, 4.0])  # north says 10, leaves say 3
    rec = ols_reconcile(S, incoherent)
    np.testing.assert_allclose(rec[0], rec[2] + rec[3], atol=1e-9)
    np.testing.assert_allclose(rec[1], rec[4], atol=1e-9)


def test_reconciliation_is_idempotent():
    S = h().summing_matrix()
    y = np.array([3.0, 4.0, 1.0, 2.0, 4.0])
    np.testing.assert_allclose(ols_reconcile(S, ols_reconcile(S, y)), ols_reconcile(S, y))


def test_reconciliation_matches_across_backends():
    """Hierarchy projection must give identical answers on every backend."""
    from filt import backend as bk

    S = h().summing_matrix()
    y = np.array([10.0, 4.0, 1.0, 2.0, 4.0])
    ref = ols_reconcile(S, y)
    for name in bk.available_backends():
        with bk.use_backend(name):
            np.testing.assert_allclose(ols_reconcile(S, y), ref, rtol=1e-9, atol=1e-9)
