"""Fleet map tests.

Skipped wholesale when ``plat`` is absent, because the mapping layer is an
optional extra and the numerical API must install and test without it.
"""

import numpy as np
import pytest

from firm.simulate import simulate_fleet

plat = pytest.importorskip("plat", reason="fleet maps need the viz extra")

from firm.viz import adjustment_map, error_map, fleet_map, skill_map  # noqa: E402

SMALL = dict(n_zones=2, sites_per_zone=3, periods=24 * 40)


@pytest.fixture(scope="module")
def sim():
    return simulate_fleet(seed=0, **SMALL)


@pytest.fixture(scope="module")
def site_values(sim):
    rng = np.random.default_rng(0)
    leaves = sim.hierarchy.leaves
    return {
        "error": {n: float(rng.uniform(2.0, 30.0)) for n in leaves},
        "skill": {n: float(rng.uniform(-0.2, 0.6)) for n in leaves},
        "adjustment": {n: float(rng.normal(0.0, 4.0)) for n in leaves},
    }


def test_fleet_map_renders_a_layer_per_technology(sim):
    m = fleet_map(sim.coordinates, sim.hierarchy.capacity, sim.technology)
    labels = {layer.name.split(" ")[0] for layer in m.layers}
    assert labels <= {"wind", "solar"}
    assert "MW nameplate" in m.subtitle
    assert "<html" in m.to_html().lower()


def test_fleet_map_sizes_by_area_not_by_radius(sim):
    """Marker *area* must be affine in capacity, not radius.

    Scaling the radius by value quadruples the ink for a doubled value, which
    exaggerates the largest asset - the most common quantitative error in a
    bubble map. ``plat`` scales the square root of a value rescaled onto
    ``[0.25, 1]``, so area is affine in capacity with a floor that keeps the
    smallest site visible; the floor is why the radius ratio tops out at 2
    rather than tracking the capacity ratio.
    """
    m = fleet_map(sim.coordinates, sim.hierarchy.capacity, sim.technology)
    layer = max(m.layers, key=lambda lyr: len(lyr.frame))
    values = np.asarray(layer.frame.values, dtype=float)
    area = np.asarray(layer.radii(), dtype=float) ** 2
    assert len(values) >= 2

    order = np.argsort(values)
    assert np.all(np.diff(area[order]) >= -1e-6)  # monotone in capacity

    # Affine: area = a + b * value, so the correlation is exactly one.
    if np.ptp(values) > 0:
        assert abs(np.corrcoef(values, area)[0, 1] - 1.0) < 1e-9
        assert area.max() / area.min() == pytest.approx(4.0, rel=1e-5)


def test_error_map_normalizes_by_capacity_when_given_it(sim, site_values):
    absolute = error_map(sim.coordinates, site_values["error"])
    relative = error_map(sim.coordinates, site_values["error"], capacity=sim.hierarchy.capacity)
    assert "MW" in absolute.layers[0].name
    assert "% of nameplate" in relative.layers[0].name
    # The per-unit values must differ from the raw ones, not merely be relabelled.
    assert not np.allclose(absolute.layers[0].frame.values, relative.layers[0].frame.values)


def test_error_map_rejects_a_non_positive_capacity(sim, site_values):
    bad = dict(sim.hierarchy.capacity)
    bad[sim.hierarchy.leaves[0]] = 0.0
    with pytest.raises(ValueError, match="must be positive"):
        error_map(sim.coordinates, site_values["error"], capacity=bad)


def test_skill_map_is_symmetric_about_zero(sim, site_values):
    m = skill_map(sim.coordinates, site_values["skill"])
    lo, hi = m.layers[0].scale.domain
    assert lo == pytest.approx(-hi)
    assert "beat climatology" in m.subtitle


def test_adjustment_map_reports_the_net_shift(sim, site_values):
    m = adjustment_map(sim.coordinates, site_values["adjustment"])
    assert "net" in m.subtitle
    lo, hi = m.layers[0].scale.domain
    assert lo == pytest.approx(-hi)


def test_every_map_carries_a_legend(sim, site_values):
    """A shaded map without a scale is decoration. The ``Map.add`` helper only
    auto-legends hex layers, so point maps must add theirs explicitly."""
    maps = [
        error_map(sim.coordinates, site_values["error"]),
        skill_map(sim.coordinates, site_values["skill"]),
        adjustment_map(sim.coordinates, site_values["adjustment"]),
    ]
    for m in maps:
        assert m.legends, m.title
        assert m.legends[0].stops


def test_maps_render_in_both_modes_and_on_the_fallback(sim, site_values):
    for mode in ("light", "dark"):
        for renderer in ("deck", "auto"):
            html = error_map(
                sim.coordinates, site_values["error"], mode=mode, renderer=renderer
            ).to_html()
            assert len(html) > 1000


def test_missing_coordinates_are_reported_by_name(sim, site_values):
    partial = {k: v for k, v in sim.coordinates.items() if k != sim.hierarchy.leaves[0]}
    with pytest.raises(ValueError, match="no coordinates for"):
        error_map(partial, site_values["error"])
