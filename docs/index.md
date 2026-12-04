# `firm` documentation

**Renewable generation forecasts that are probabilistic, calibrated, and
coherent from site to ISO.**

| Document | What it covers |
|---|---|
| [Getting started](getting-started.md) | Install, build a hierarchy, reconcile, check calibration |
| [User guide](user-guide.md) | Every public API, and the parts that are easy to misuse |
| [Mathematical reference](theory.md) | Coherence, the reconciliation ladder, calibration theory, and the measured results |
| [User acceptance tests](uat.md) | Thirty-three scenarios, each traced to an automated test |
| [Development lifecycle](sdlc.md) | Branching, verification, release policy |
| [Architecture](ARCHITECTURE.md) | Module boundaries and design rationale |
| [Roadmap](ROADMAP.md) | What is planned, and what is deliberately not |

Runnable notebooks:

1. [Forecasts that add up](../examples/notebooks/01_coherent_forecasts.ipynb)
2. [Choosing a reconciliation method](../examples/notebooks/02_choosing_a_reconciliation_method.ipynb)
3. [Coherent probabilistic forecasts](../examples/notebooks/03_coherent_probabilistic_forecasts.ipynb)

## Reading order

If you are **evaluating whether this is useful**, read the measured results in
[theory §5](theory.md#5-what-the-methods-actually-do) — the ladder compared
level by level, the regimes where each method wins, and the caveat about what
reconciliation does to coverage below the top of the hierarchy.

If you are **about to use it**, read [getting started](getting-started.md),
then the three subsections of the user guide that cover the mistakes that
actually happen: residual windows (§2.2), reconciling draws rather than
quantiles (§3.1), and the analog ensemble's `exclude` mask (§5.2).

If you are **checking the mathematics**, [theory.md](theory.md) carries the
MinT proof sketch, the Schäfer–Strimmer estimator in full, the comonotonicity
argument for why quantiles do not add, and the Hersbach decomposition.

## Conventions used throughout

- **Units are stated** on every physical quantity. Power is MW, energy is MWh,
  prices are USD/MWh, time is UTC.
- **`Hierarchy.names` is the row order** of every per-series array the package
  takes or returns. Index with `h.index_of(name)`, not by remembering
  positions.
- **Mathematics is given in full** where a result is not obvious, with a
  citation rather than a hand wave.
- **Every number in the documentation is reproducible** by a script in the
  repository — `docs/figures/make_figures.py` or the test suite. None are
  quoted from memory, and the figures regenerate byte-for-byte.
- **Caveats are stated where the result is, not in a footnote.** Where a
  method wins, the documentation says so; where it stops winning, it says
  that too.
