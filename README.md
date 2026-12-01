# firm

**Wind and solar generation forecasts that are probabilistic, calibrated, and coherent from site to ISO.**

A portfolio forecast whose parts disagree with its whole cannot be dispatched or
hedged against. `firm` treats coherence as a first-class requirement: forecasts are
produced per level and then reconciled onto the coherent subspace.

Everything is probabilistic end to end, because the downstream consumer - storage
dispatch in [`arb`](https://github.com/joe-hagerty-dsml/arb) - needs scenarios, not
conditional means.

## Status

**v0.1 scaffold.** Hierarchy definition, summing matrix, bottom-up and OLS reconciliation, and a climatology ensemble baseline are implemented. NWP features and MinT are next.

## Install

```bash
git clone https://github.com/joe-hagerty-dsml/firm.git
cd firm
pip install -e ".[dev]"
```

## Quickstart

```python
import numpy as np
from firm.hierarchy import Hierarchy
from firm.reconcile import ols_reconcile

h = Hierarchy(leaves=["site_a", "site_b", "site_c"],
              parents={"zone_north": ["site_a", "site_b"], "zone_south": ["site_c"]})
S = h.summing_matrix()
reconciled = ols_reconcile(S, np.array([10.0, 4.0, 1.0, 2.0, 4.0]))
```

## Scale

Reconciliation is a dense projection, so it inherits `filt`'s backend layer:

```python
from filt import backend as bk
bk.set_backend("torch", device="cuda")   # thousands of sites, one ISO
```

Correctness is pinned across every installed backend in the tests.

## Design

Hierarchy and reconciliation are the centerpiece; models are swappable behind the `ScenarioSet` contract. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md). Next: WIND Toolkit / NSRDB loaders, HRRR features, MinT reconciliation, calibration suite.

## Suite

Part of a four-repo stack: [`filt`](https://github.com/joe-hagerty-dsml/filt) (methods core) ->
[`nodal`](https://github.com/joe-hagerty-dsml/nodal) (price forecasting) /
[`firm`](https://github.com/joe-hagerty-dsml/firm) (generation forecasting) ->
[`arb`](https://github.com/joe-hagerty-dsml/arb) (storage dispatch).

## License

MIT - see [LICENSE](LICENSE).
