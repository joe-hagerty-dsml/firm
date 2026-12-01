# Architecture

```
sites + NWP  ->  models/*  ->  base forecasts (per level)
                                     |
                              reconcile.py  ->  coherent ScenarioSets  ->  arb
```

## Why reconciliation is the centerpiece

Anyone can fit a per-site model. What operations actually need is a set of
forecasts that *add up*: site totals equal plant totals equal zone totals. A
portfolio whose parts disagree with its whole cannot be dispatched or hedged
against. `hierarchy.py` defines the summing matrix; `reconcile.py` projects
base forecasts onto the coherent subspace.

## Probabilistic from the start

Every model returns a `ScenarioSet`, never a point. Calibration is checked with
reliability diagrams and PIT histograms (v0.2), and ranking uses CRPS from
`filt.scoring`.
