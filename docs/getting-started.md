# Getting started

Coherent, probabilistic generation forecasts in five minutes.

## Install

```bash
pip install git+https://github.com/joe-hagerty-dsml/firm.git
```

Development:

```bash
git clone https://github.com/joe-hagerty-dsml/firm.git
cd firm && python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" && pytest -q
```

Requires Python 3.11+, NumPy and [`filt`](https://github.com/joe-hagerty-dsml/filt).

## The problem, in one example

```python
import numpy as np
from firm.hierarchy import Hierarchy
from firm.reconcile import ols_reconcile

h = Hierarchy(
    leaves=["site_a", "site_b", "site_c"],
    parents={"zone_north": ["site_a", "site_b"], "zone_south": ["site_c"]},
)
S = h.summing_matrix()
print(h.names)    # ['zone_north', 'zone_south', 'site_a', 'site_b', 'site_c']

# forecasts made independently per level - and they disagree
base = np.array([10.0,   4.0,   1.0,   2.0,   4.0])
#              zone_n  zone_s  site_a site_b site_c
#              zone_north says 10, but its sites total 3

reconciled = ols_reconcile(S, base)
print(reconciled.round(3))
print(reconciled[0], "==", reconciled[2] + reconciled[3])   # coherent
```

A zone forecast that disagrees with its own sites cannot be dispatched,
hedged, or settled against. Reconciliation projects the base forecasts onto
the nearest coherent set.

## A probabilistic baseline

```python
from firm.models.climatology import HourlyClimatology

hours = np.tile(np.arange(24), 60)
output = np.where((hours >= 7) & (hours <= 19), 40.0, 0.0)
output = output + np.random.default_rng(0).normal(0, 3, hours.size).clip(0)

model = HourlyClimatology().fit(output, hours)
fc = model.predict(hours=np.arange(24), index=np.arange(24), n_scenarios=200)

fc.values.shape        # (200, 24) - a genuine ensemble, not a point forecast
fc.quantile([0.1, 0.9])
```

Climatology is the floor a real model must clear. It also encodes something a
Gaussian model will violate: solar output is exactly zero at night, and the
ensemble reproduces that.

## Scoring it

```python
from filt.scoring import crps_ensemble
print(crps_ensemble(truth_24h, fc.values))     # MW, lower is better
```

## Running at scale

Reconciliation is a dense projection — three matrix products and a
pseudo-inverse — so it inherits `filt`'s backends. A real ISO hierarchy has
thousands of leaves:

```python
from filt import backend as bk
bk.set_backend("torch", device="cuda")
reconciled = ols_reconcile(S, base)     # identical results, more hardware
```

Agreement across every installed backend is asserted in the test suite.

## Where to go next

| If you want to… | Read |
|---|---|
| Use the full API | [User guide](user-guide.md) |
| Check the mathematics | [Mathematical reference](theory.md) |
| Understand the design | [Architecture](ARCHITECTURE.md) |
| Verify behaviour yourself | [User acceptance tests](uat.md) |
