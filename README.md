# firm

**Renewable generation forecasts that are probabilistic, calibrated, and
coherent from site to ISO.**

[![ci](https://github.com/joe-hagerty-dsml/firm/actions/workflows/ci.yml/badge.svg)](https://github.com/joe-hagerty-dsml/firm/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![license](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![code style](https://img.shields.io/badge/style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

A fleet forecast is not one forecast. It is a site forecast for the scheduler,
a zone forecast for the trader, and an ISO forecast for the reserve study, and
unless they add up, those three people are acting on three different views of
the same fleet. `firm` makes them add up — and does it in the way that also
makes them more accurate.

## Install

```bash
pip install git+https://github.com/joe-hagerty-dsml/firm.git
```

## Quickstart

```python
import numpy as np
from firm import Hierarchy, simulate_fleet
from firm.study import reconciliation_study

sim = simulate_fleet(n_zones=3, sites_per_zone=4, periods=24 * 90, seed=0)
print(reconciliation_study(sim.hierarchy, sim.truth, sim.base).table())
```

```
method             RMSE   skill        L3        L2        L1      leaf
-----------------------------------------------------------------------
base              47.19       -     72.47     67.39     54.82     31.74
bottom_up         63.13  -33.8%    159.49     92.34     63.98     31.74
ols               40.14   14.9%     70.89     58.10     44.58     26.40
wls_struct        44.15    6.4%     93.27     65.10     46.80     26.35
wls_var           42.20   10.6%     87.06     64.57     44.54     24.47
mint_shrink       34.91   26.0%     57.56     54.22     37.54     22.79
```

Minimum-trace reconciliation is 26% more accurate than the unreconciled base
forecast, at every level of the hierarchy. Bottom-up — summing the sites and
discarding the aggregate models, which is what most fleets do — is 2.2× worse
than doing nothing at the top.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/reconciliation-ladder-dark.svg">
  <img alt="Grouped bars of out-of-sample RMSE by hierarchy level for the base forecast and five reconciliation methods. MinT is lowest at every level; bottom-up is more than twice the base error at the top level and identical to it at the sites." src="docs/figures/reconciliation-ladder-light.svg">
</picture>

## What is here

| | |
|---|---|
| **Structures** | Nested (`from_paths`) and crossed (`grouped`) hierarchies, treated as column spaces rather than trees so both work unchanged |
| **The ladder** | Bottom-up, OLS, WLS-struct, WLS-var and MinT with Schäfer–Strimmer shrinkage, behind one `reconcile` call |
| **Probabilistic** | Coherent *distributions*, built by projecting draws — because quantiles are not additive, and summing them overstates a fleet's p99 by 14% on CAISO's renewables and 25% on the simulated fleet here. The size is a property of the fleet's dependence, not a constant |
| **Calibration** | Randomized PIT, reliability curve, coverage, Winkler score and the Hersbach CRPS decomposition, so sharpness and honesty are reported separately |
| **Evaluation** | `reconciliation_study` and `probabilistic_study`, chronologically split and broken out by level |
| **Models** | Hourly climatology as the floor, and an analog ensemble whose members are observations — physically possible by construction, heteroscedastic for free |
| **Maps** | Fleet, error, skill and reconciliation-adjustment maps through [`plat`](https://github.com/joe-hagerty-dsml/plat) |

## Three things the documentation is honest about

**MinT is not free.** It estimates an $n \times n$ covariance. On 22 series
with two months of history it wins on every seed tried; on 8 series with forty
days it wins less than half the time, and OLS — which estimates nothing — is
competitive. Run `reconciliation_study` on your own fleet before choosing.

**Every method is right somewhere.** Bottom-up is catastrophic when the
aggregate models are informative and the best method on the board when they
are not. The crossover is measured, not asserted.

**Reconciliation sharpens the lower levels past what the errors justify.** It
narrows the plant-level 80% interval by a third and drops its coverage from
81% to 73%. Anything sizing a site-level reserve from a reconciled interval
should check its own coverage first.

## Documentation

| Document | Covers |
|---|---|
| [Getting started](docs/getting-started.md) | Install, build a hierarchy, reconcile |
| [User guide](docs/user-guide.md) | Every public API, and the parts that are easy to misuse |
| [Mathematical reference](docs/theory.md) | Coherence, the reconciliation ladder, calibration theory, measured results |
| [Architecture](docs/ARCHITECTURE.md) | Module boundaries and design rationale |
| [Acceptance tests](docs/uat.md) | Scenarios traced to automated tests |
| [Development lifecycle](docs/sdlc.md) | Branching, verification, release policy |
| [Roadmap](docs/ROADMAP.md) | What is planned and in what order |
| [Contributing](CONTRIBUTING.md) | Development setup and the three gates |
| [Changelog](CHANGELOG.md) | Version history |

Runnable notebooks:

1. [Forecasts that add up](examples/notebooks/01_coherent_forecasts.ipynb) — the summing matrix, breaking coherence, repairing it
2. [Choosing a reconciliation method](examples/notebooks/02_choosing_a_reconciliation_method.ipynb) — the ladder compared, the regimes where each wins, what MinT costs
3. [Coherent probabilistic forecasts](examples/notebooks/03_coherent_probabilistic_forecasts.ipynb) — why quantiles do not add, reconciling draws, calibration

## The suite

Libraries that compose, with shared numerics underneath and shared cartography
alongside:

```
        filt ──────────────┬──────────────┐
   (numerics, backends)    │              │
                        nodal           firm ◀─── plat
                   (price scenarios) (generation      (maps)
                           │          scenarios)        │
                           └──────┬───────┘             │
                                  ▼                     │
                                 arb                    │
                        (storage dispatch)              │
                                                        │
        hzrd ─────────────▶ rsk ◀───────────────────────┘
   (hazard indices)    (asset & portfolio risk)
```

| Repository | Role |
|---|---|
| [`filt`](https://github.com/joe-hagerty-dsml/filt) | state-space filtering, scoring rules, tail estimation, array backends |
| [`nodal`](https://github.com/joe-hagerty-dsml/nodal) | multi-ISO price forecasting and benchmark harness |
| [`firm`](https://github.com/joe-hagerty-dsml/firm) | coherent probabilistic renewable generation forecasting |
| [`arb`](https://github.com/joe-hagerty-dsml/arb) | degradation-aware battery dispatch and capture-rate backtests |
| [`hzrd`](https://github.com/joe-hagerty-dsml/hzrd) | physics-first spatio-temporal hazard modeling |
| [`rsk`](https://github.com/joe-hagerty-dsml/rsk) | actuarial risk, capital and allocation for energy assets |
| [`plat`](https://github.com/joe-hagerty-dsml/plat) | GPU-rendered maps for H3-keyed and point geospatial data |

## License

MIT — see [LICENSE](LICENSE).
