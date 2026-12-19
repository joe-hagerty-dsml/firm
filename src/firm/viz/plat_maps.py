"""Fleet maps, drawn with :mod:`plat`.

A hierarchical forecast is a geographic object whether or not it is drawn as
one. The hierarchy came from geography - sites inside zones inside an ISO - the
error correlation that makes reconciliation work is a function of distance, and
the adjustment reconciliation applies is distributed across space. A table of
twenty-two series hides all of that; a map does not.

Four maps, each answering a question a table answers badly:

:func:`fleet_map`
    What is in the fleet and where? Capacity by area, technology by color.
:func:`error_map`
    Where is the forecast weak? Per-unit error, so sites are comparable.
:func:`skill_map`
    Where does the model beat climatology, and where does it not?
:func:`adjustment_map`
    Where did reconciliation move the forecast, and in which direction? This
    is the one with no table equivalent: it shows the aggregate information
    being pushed down into specific sites, and a cluster of same-signed
    adjustments is usually a missing predictor at the zone level rather than a
    problem with the reconciliation.

Every function returns a :class:`plat.Map`, unrendered, so callers can add
layers, switch to the Leaflet fallback, or change the palette before saving.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

__all__ = ["fleet_map", "error_map", "skill_map", "adjustment_map"]

_SUBTITLE = "firm - hierarchical renewable forecasting"


def _require_plat():
    try:
        import plat
    except ImportError as exc:  # pragma: no cover - exercised by the extras test
        raise ImportError(
            "fleet maps need the mapping extra: pip install 'firm[viz]' (which installs "
            "plat). The numerical API has no plotting dependency, so this is the only "
            "feature that needs it."
        ) from exc
    return plat


def _coord_arrays(
    coordinates: Mapping[str, tuple[float, float]], names: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    missing = [n for n in names if n not in coordinates]
    if missing:
        raise ValueError(f"no coordinates for: {missing[:5]}")
    lon = np.array([coordinates[n][0] for n in names], dtype=float)
    lat = np.array([coordinates[n][1] for n in names], dtype=float)
    return lon, lat


def _ordered(values: Mapping[str, float]) -> tuple[list[str], np.ndarray]:
    names = list(values)
    return names, np.array([float(values[n]) for n in names], dtype=float)


def fleet_map(
    coordinates: Mapping[str, tuple[float, float]],
    capacity: Mapping[str, float],
    technology: Mapping[str, str] | None = None,
    *,
    title: str = "Fleet",
    mode: str = "light",
    renderer: str = "auto",
):
    """Sites positioned, sized by nameplate capacity, split by technology.

    Capacity drives marker *area* rather than radius, so a 200 MW site reads
    as twice the ink of a 100 MW one instead of four times. Getting that
    backwards is the most common quantitative error in a bubble map and it
    systematically exaggerates the largest asset.

    Technology becomes a separate layer rather than a color ramp, because wind
    and solar are a category, not a magnitude, and a sequential scale over them
    implies an ordering that does not exist. Splitting into layers is also why
    every layer is given the *same* ``radius_domain``: sized against its own
    layer each technology would get its own scale, and a 150 MW solar site
    would draw the same ink as a 60 MW wind site. Comparing wind against solar
    siting is most of what this map is for, so the two have to share a ruler.
    """
    plat = _require_plat()
    names, mw = _ordered(capacity)
    lon, lat = _coord_arrays(coordinates, names)
    total = float(mw.sum())

    m = plat.Map(
        title=title,
        subtitle=f"{len(names)} sites, {total:,.0f} MW nameplate",
        mode=mode,
        renderer=renderer,
    )

    groups: dict[str, np.ndarray] = {}
    if technology is None:
        groups["sites"] = np.ones(len(names), dtype=bool)
    else:
        for tech in sorted({technology.get(n, "unknown") for n in names}):
            groups[tech] = np.array([technology.get(n, "unknown") == tech for n in names])

    # One ruler for every layer, anchored at zero. Without it each technology
    # is sized against its own maximum and the areas stop being comparable
    # across exactly the split this map draws.
    domain = (0.0, float(mw.max()) if mw.size else 1.0)

    for i, (label, mask) in enumerate(groups.items()):
        if not mask.any():
            continue
        frame = plat.PointFrame(lon=lon[mask], lat=lat[mask], values=mw[mask])
        share = 100.0 * mw[mask].sum() / total if total > 0 else 0.0
        m.add(
            plat.PointLayer(
                name=f"{label} ({mw[mask].sum():,.0f} MW, {share:.0f}%)",
                frame=frame,
                color=plat.categorical(i, mode=mode),
                radius_m=9_000.0,
                radius_by_value=True,
                radius_domain=domain,
            )
        )
    return m


def error_map(
    coordinates: Mapping[str, tuple[float, float]],
    error: Mapping[str, float],
    *,
    capacity: Mapping[str, float] | None = None,
    title: str = "Forecast error by site",
    unit: str = "MW",
    mode: str = "light",
    renderer: str = "auto",
):
    """Per-site forecast error, normalized by capacity when it is available.

    Pass ``capacity`` and the map shows error as a percentage of nameplate,
    which is the only form in which sites are comparable. Without it the map
    ranks the fleet by size: the largest site has the largest megawatt error
    almost regardless of how well it is forecast, and the reader concludes the
    model is worst exactly where the most capacity is.
    """
    plat = _require_plat()
    names, err = _ordered(error)
    lon, lat = _coord_arrays(coordinates, names)

    if capacity is not None:
        mw = np.array([float(capacity[n]) for n in names])
        if np.any(mw <= 0):
            raise ValueError("capacities must be positive to normalize error")
        values = 100.0 * err / mw
        label, value_unit = "Error, % of nameplate", "%"
    else:
        values = err
        label, value_unit = f"Error ({unit})", unit

    scale = plat.sequential((float(values.min()), float(values.max())), mode=mode)
    m = plat.Map(
        title=title,
        subtitle=f"{_SUBTITLE} - mean {values.mean():.1f}{value_unit} across {len(names)} sites",
        mode=mode,
        renderer=renderer,
    )
    m.add(
        plat.PointLayer(
            name=label,
            frame=plat.PointFrame(lon=lon, lat=lat, values=values),
            scale=scale,
            radius_m=11_000.0,
        )
    )
    m.legends.append(plat.Legend.from_scale(label, scale, value_unit))
    return m


def skill_map(
    coordinates: Mapping[str, tuple[float, float]],
    skill: Mapping[str, float],
    *,
    title: str = "CRPS skill against climatology",
    mode: str = "light",
    renderer: str = "auto",
):
    """Per-site skill score on a diverging scale centered at zero.

    Zero is the meaningful midpoint - it is the climatological baseline - so
    the scale is diverging and symmetric about it. A sequential scale here
    would place the visual break at the middle of the observed range, which
    moves as sites are added and lets a fleet with no skill anywhere still
    look half green.
    """
    plat = _require_plat()
    names, values = _ordered(skill)
    lon, lat = _coord_arrays(coordinates, names)

    span = float(max(0.05, np.abs(values).max()))
    scale = plat.diverging((-span, span), mode=mode)
    n_positive = int((values > 0).sum())
    m = plat.Map(
        title=title,
        subtitle=f"{n_positive} of {len(names)} sites beat climatology",
        mode=mode,
        renderer=renderer,
    )
    m.add(
        plat.PointLayer(
            name="CRPS skill",
            frame=plat.PointFrame(lon=lon, lat=lat, values=values),
            scale=scale,
            radius_m=11_000.0,
        )
    )
    m.legends.append(plat.Legend.from_scale("CRPS skill", scale, ""))
    return m


def adjustment_map(
    coordinates: Mapping[str, tuple[float, float]],
    adjustment: Mapping[str, float],
    *,
    method: str = "mint_shrink",
    unit: str = "MW",
    mode: str = "light",
    renderer: str = "auto",
):
    """Mean signed adjustment reconciliation applied at each site.

    Reconciled minus base, averaged over the test window. Reading it:

    - **Scattered signs** are what coherence costs - the aggregate constraint
      has to be absorbed somewhere, and spreading it thinly across sites is
      the projection doing its job.
    - **A spatially coherent block of one sign** is a finding. It means the
      aggregate forecast persistently disagrees with those sites in one
      direction, which is a missing zone-level predictor - a transmission
      constraint, a curtailment regime, a met tower that moved - not a
      reconciliation artifact. Reconciliation is making the forecast better
      *and* telling you where the base model is wrong.
    - **Near-zero everywhere with a large aggregate correction** means the
      correction went to a few sites. Compare against :func:`error_map`: if it
      landed on the sites with the largest error variance, the weighting is
      behaving as intended.
    """
    plat = _require_plat()
    names, values = _ordered(adjustment)
    lon, lat = _coord_arrays(coordinates, names)

    span = float(max(np.abs(values).max(), 1e-6))
    scale = plat.diverging((-span, span), mode=mode)
    net = float(values.sum())
    m = plat.Map(
        title=f"Reconciliation adjustment ({method})",
        subtitle=f"mean reconciled minus base, net {net:+,.1f} {unit} across the fleet",
        mode=mode,
        renderer=renderer,
    )
    m.add(
        plat.PointLayer(
            name=f"Adjustment ({unit})",
            frame=plat.PointFrame(lon=lon, lat=lat, values=values),
            scale=scale,
            radius_m=11_000.0,
        )
    )
    m.legends.append(plat.Legend.from_scale(f"Adjustment ({unit})", scale, unit))
    return m
