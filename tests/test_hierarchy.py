"""Structure tests. If S is wrong, everything downstream is wrong quietly."""

import numpy as np
import pytest

from firm.hierarchy import Hierarchy
from firm.reconcile import bottom_up, ols_reconcile


def flat():
    return Hierarchy(
        leaves=["site_a", "site_b", "site_c"],
        parents={"zone_north": ["site_a", "site_b"], "zone_south": ["site_c"]},
    )


def nested():
    return Hierarchy.from_paths(
        {
            "s1": ["ISO", "north", "plant_a"],
            "s2": ["ISO", "north", "plant_a"],
            "s3": ["ISO", "north", "plant_b"],
            "s4": ["ISO", "south", "plant_c"],
        },
        capacity={"s1": 100.0, "s2": 50.0, "s3": 75.0, "s4": 200.0},
    )


# ----------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------
def test_rejects_unknown_leaf():
    with pytest.raises(ValueError, match="unknown series"):
        Hierarchy(leaves=["a"], parents={"z": ["a", "ghost"]})


def test_rejects_duplicate_leaves():
    with pytest.raises(ValueError, match="duplicate leaf"):
        Hierarchy(leaves=["a", "a"], parents={"z": ["a"]})


def test_rejects_name_used_as_both_leaf_and_aggregate():
    with pytest.raises(ValueError, match="both leaf and aggregate"):
        Hierarchy(leaves=["a", "z"], parents={"z": ["a"]})


def test_rejects_empty_aggregate():
    with pytest.raises(ValueError, match="no children"):
        Hierarchy(leaves=["a"], parents={"z": []})


def test_rejects_cycle():
    with pytest.raises(ValueError, match="cycle"):
        Hierarchy(leaves=["a"], parents={"x": ["y"], "y": ["x", "a"]})


def test_rejects_self_reference():
    with pytest.raises(ValueError, match="lists itself"):
        Hierarchy(leaves=["a"], parents={"z": ["z", "a"]})


# ----------------------------------------------------------------------
# flat structure - the v0.1 contract, unchanged
# ----------------------------------------------------------------------
def test_summing_matrix_shape_and_sums():
    S = flat().summing_matrix()
    assert S.shape == (5, 3)
    leaf = np.array([1.0, 2.0, 4.0])
    np.testing.assert_allclose(bottom_up(S, leaf), [3.0, 4.0, 1.0, 2.0, 4.0])


def test_names_order_is_aggregates_then_leaves():
    assert flat().names == ["zone_north", "zone_south", "site_a", "site_b", "site_c"]


# ----------------------------------------------------------------------
# nested structure
# ----------------------------------------------------------------------
def test_from_paths_builds_every_level():
    h = nested()
    assert h.depth == 3
    assert h.level_names(3) == ["ISO"]
    assert h.level_names(2) == ["ISO/north", "ISO/south"]
    assert len(h.level_names(1)) == 3
    assert h.n_leaves == 4
    assert h.n_series == 4 + 1 + 2 + 3


def test_from_paths_qualifies_names_so_repeated_plant_names_stay_distinct():
    h = Hierarchy.from_paths({"a": ["ISO", "north", "unit_1"], "b": ["ISO", "south", "unit_1"]})
    # Two plants both called unit_1 must not be merged into one series.
    units = [n for n in h.aggregates if n.endswith("unit_1")]
    assert len(units) == 2
    assert h.members(units[0]) != h.members(units[1])


def test_nested_aggregation_is_transitive():
    h = nested()
    leaf = np.array([10.0, 20.0, 30.0, 40.0])
    full = h.aggregate(leaf)
    idx = {n: i for i, n in enumerate(h.names)}
    assert full[idx["ISO"]] == pytest.approx(100.0)
    assert full[idx["ISO/north"]] == pytest.approx(60.0)
    assert full[idx["ISO/north/plant_a"]] == pytest.approx(30.0)


def test_aggregate_handles_stacked_input():
    h = nested()
    leaves = np.array([[10.0, 20.0, 30.0, 40.0], [1.0, 2.0, 3.0, 4.0]])
    out = h.aggregate(leaves)
    assert out.shape == (2, h.n_series)
    np.testing.assert_allclose(out[1], h.aggregate(leaves[1]))


def test_capacity_vector_sums_upward():
    h = nested()
    cap = h.capacity_vector()
    assert cap[h.index_of("ISO")] == pytest.approx(425.0)
    assert cap[h.index_of("ISO/south")] == pytest.approx(200.0)


def test_capacity_vector_refuses_to_invent_a_denominator():
    h = Hierarchy(leaves=["a"], parents={"z": ["a"]})
    with pytest.raises(ValueError, match="no capacity"):
        h.capacity_vector()


def test_coherence_error_detects_and_locates_the_violation():
    h = flat()
    y = np.array([10.0, 4.0, 1.0, 2.0, 4.0])  # north claims 10, its leaves sum to 3
    err = h.coherence_error(y)
    assert err["zone_north"] == pytest.approx(7.0)
    assert err["zone_south"] == pytest.approx(0.0)


# ----------------------------------------------------------------------
# grouped (crossed) structure
# ----------------------------------------------------------------------
def test_grouped_structure_is_not_a_tree():
    h = Hierarchy.grouped(
        {
            "s1": {"zone": "west", "tech": "wind"},
            "s2": {"zone": "west", "tech": "solar"},
            "s3": {"zone": "east", "tech": "solar"},
        }
    )
    west, solar = set(h.members("zone=west")), set(h.members("tech=solar"))
    # They overlap at s2 and neither contains the other - the defining property
    # of a crossed structure, and what rules out any parent-link traversal.
    assert west & solar == {"s2"}
    assert not west <= solar and not solar <= west


def test_grouped_reconciliation_satisfies_every_crossed_constraint():
    h = Hierarchy.grouped(
        {
            "s1": {"zone": "west", "tech": "wind"},
            "s2": {"zone": "west", "tech": "solar"},
            "s3": {"zone": "east", "tech": "solar"},
        }
    )
    rng = np.random.default_rng(0)
    y = rng.uniform(1.0, 20.0, h.n_series)
    rec = ols_reconcile(h.summing_matrix(), y)
    for name, violation in h.coherence_error(rec).items():
        assert violation == pytest.approx(0.0, abs=1e-9), name


# ----------------------------------------------------------------------
# reconciliation contract carried over from v0.1
# ----------------------------------------------------------------------
def test_ols_reconciliation_restores_coherence():
    S = flat().summing_matrix()
    incoherent = np.array([10.0, 4.0, 1.0, 2.0, 4.0])
    rec = ols_reconcile(S, incoherent)
    np.testing.assert_allclose(rec[0], rec[2] + rec[3], atol=1e-9)
    np.testing.assert_allclose(rec[1], rec[4], atol=1e-9)


def test_reconciliation_is_idempotent():
    S = flat().summing_matrix()
    y = np.array([3.0, 4.0, 1.0, 2.0, 4.0])
    once = ols_reconcile(S, y)
    np.testing.assert_allclose(ols_reconcile(S, once), once)


def test_reconciliation_matches_across_backends():
    """Hierarchy projection must give identical answers on every backend."""
    from filt import backend as bk

    S = flat().summing_matrix()
    y = np.array([10.0, 4.0, 1.0, 2.0, 4.0])
    ref = ols_reconcile(S, y)
    for name in bk.available_backends():
        with bk.use_backend(name):
            np.testing.assert_allclose(ols_reconcile(S, y), ref, rtol=1e-9, atol=1e-9)


def test_index_of_and_membership_round_trip():
    h = nested()
    for i, name in enumerate(h.names):
        assert h.index_of(name) == i
        assert name in h
    with pytest.raises(KeyError):
        h.index_of("not_a_series")


def test_describe_reports_every_level():
    text = nested().describe()
    assert "depth 3" in text
    assert "425.0 MW" in text
