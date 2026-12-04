# Architecture

```
sites + NWP  ->  models/*  ->  base forecasts, per series, from any model
                                            |
                                   reconcile.py  (P = SG)
                                            |
                              +-------------+-------------+
                              |                           |
                    point forecasts            probabilistic.py
                                                (draws, not quantiles)
                                            |
                                   calibration.py  ->  is it honest?
                                            |
                                        study.py  ->  which method, by level
                                            |
                                     coherent ScenarioSets  ->  arb
```

## Module boundaries

| Module | Owns | Depends on |
|---|---|---|
| `hierarchy.py` | the structure: `S`, levels, membership, capacity | numpy |
| `reconcile.py` | `G`, `P`, the ladder, shrinkage | `hierarchy`, `filt.backend` |
| `probabilistic.py` | reconciling ensembles, scoring them by level | `reconcile`, `filt.scoring` |
| `calibration.py` | PIT, reliability, coverage, Hersbach decomposition | numpy, scipy |
| `study.py` | out-of-sample comparison, per level | `reconcile`, `hierarchy` |
| `simulate.py` | a correlated fleet with incoherent base forecasts | `hierarchy` |
| `models/` | climatology, analog ensemble | `filt.contracts` |
| `viz/` | fleet maps | `plat` (optional extra) |

The dependency graph is acyclic and shallow by design: `calibration.py` knows
nothing about hierarchies, so it can score any ensemble; `reconcile.py` knows
nothing about models, so any forecaster composes with it.

## Why reconciliation is the centerpiece

Anyone can fit a per-site model. What operations need is a set of forecasts
that *add up*, because otherwise the scheduler, the trader and the reserve
study are each acting on a different view of the same fleet. `hierarchy.py`
defines the summing matrix; `reconcile.py` projects onto its column space.

The projection is also where the accuracy comes from. Reconciliation moves
information in both directions — a well-forecast aggregate corrects its noisy
children, and the children correct an aggregate that has drifted — which is
why the reconciled forecast beats the base forecast it came from.

## Three design decisions worth stating

**The projection is an object, not a function call.** `projection_matrix`
returns `P = SG`, which depends on the structure and the covariance but not on
the forecasts. Computing it once and reusing it is both how it should be
deployed and two orders of magnitude faster than a loop.

**Structures are column spaces, not trees.** Grouped hierarchies — zone *and*
technology *and* queue status — have aggregates that no ordering of levels
produces. Treating the structure as `col(S)` makes nested and crossed cases
the same code path, and makes `coherence_error` a projection residual rather
than a tree walk.

**Distributions are carried as draws.** Quantiles are not additive, so a
coherent probabilistic forecast cannot be built from reconciled quantiles.
`ScenarioSet` carries paths precisely so the projection can be applied
draw-wise, and `reconcile_ensembles` does it in one matrix product.

## Probabilistic from the start

Every model returns a `ScenarioSet`, never a point, because the downstream
consumer — storage dispatch in [`arb`](https://github.com/joe-hagerty-dsml/arb)
— optimizes over scenarios rather than conditional means. Calibration is
checked rather than assumed, with the PIT, coverage, the Winkler score and the
Hersbach decomposition, and ranking uses CRPS from `filt.scoring`.
