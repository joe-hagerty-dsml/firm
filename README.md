# firm

**Renewable generation forecasts that are probabilistic, calibrated, and
coherent from site to ISO.**

[![ci](https://github.com/joe-hagerty-dsml/firm/actions/workflows/ci.yml/badge.svg)](https://github.com/joe-hagerty-dsml/firm/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![license](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![code style](https://img.shields.io/badge/style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

A portfolio forecast whose parts disagree with its whole cannot be dispatched
or hedged against. `firm` treats coherence as a first-class requirement:
forecasts are produced per level, then reconciled onto the coherent subspace.

## Install

```bash
pip install git+https://github.com/joe-hagerty-dsml/firm.git
```

## Quickstart

```python
import numpy as np
from firm.hierarchy import Hierarchy
from firm.reconcile import ols_reconcile

h = Hierarchy(
    leaves=["site_a", "site_b", "site_c"],
    parents={"zone_north": ["site_a", "site_b"], "zone_south": ["site_c"]},
)
S = h.summing_matrix()

base = np.array([10.0, 4.0, 1.0, 2.0, 4.0])   # zone_north says 10, its sites say 3
rec = ols_reconcile(S, base)
assert np.isclose(rec[0], rec[2] + rec[3])     # coherent
```

## Why coherence, and why probabilistic

Reconciliation is not only cosmetic. Projecting onto the coherent subspace
removes the error component orthogonal to it, so reconciled forecasts are
typically *more* accurate than the base forecasts they came from —
information flows both ways, and a well-forecast aggregate corrects its noisy
children.

Everything is probabilistic end to end because the downstream consumer —
storage dispatch in [`arb`](https://github.com/joe-hagerty-dsml/arb) — optimises over
scenarios, not conditional means. Quantiles are not additive, so coherent
probabilistic forecasting means reconciling *sample paths*; `ScenarioSet`
carries paths rather than summary quantiles precisely so that stays possible.

## Documentation

| Document | Covers |
|---|---|
| [Getting started](docs/getting-started.md) | Install, build a hierarchy, reconcile |
| [User guide](docs/user-guide.md) | Hierarchies, reconciliation, models |
| [Mathematical reference](docs/theory.md) | Coherence, projection, reconciliation theory |
| [Architecture](docs/ARCHITECTURE.md) | Module boundaries and design rationale |
| [Acceptance tests](docs/uat.md) | Scenarios traced to automated tests |
| [Development lifecycle](docs/sdlc.md) | Branching, verification, release policy |
| [Roadmap](docs/ROADMAP.md) | What is planned and in what order |
| [Contributing](CONTRIBUTING.md) | Development setup and the three gates |
| [Changelog](CHANGELOG.md) | Version history |

Runnable: [`01_coherent_forecasts.ipynb`](examples/notebooks/01_coherent_forecasts.ipynb)

## The suite

Four libraries that compose, plus two that feed them:

```
        filt ──────────────┬──────────────┐
   (numerics, backends)    │              │
                        nodal           firm
                   (price scenarios) (generation scenarios)
                           └──────┬───────┘
                                  ▼
                                 arb
                        (storage dispatch)

        hzrd ─────────────▶ rsk
   (hazard indices)    (asset & portfolio risk)
```

| Repository | Role |
|---|---|
| [`filt`](https://github.com/joe-hagerty-dsml/filt) | state-space filtering, scoring rules, tail estimation, array backends |
| [`nodal`](https://github.com/joe-hagerty-dsml/nodal) | multi-ISO price forecasting and benchmark harness |
| [`firm`](https://github.com/joe-hagerty-dsml/firm) | coherent probabilistic renewable generation forecasting |
| [`arb`](https://github.com/joe-hagerty-dsml/arb) | degradation-aware battery dispatch and capture-rate backtests |
| [`hzrd`](https://github.com/joe-hagerty-dsml/hzrd) | physics-first spatio-temporal hazard modelling |
| [`rsk`](https://github.com/joe-hagerty-dsml/rsk) | actuarial risk, capital and allocation for energy assets |

## License

MIT — see [LICENSE](LICENSE).
