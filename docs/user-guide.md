# User guide

Every public API in `firm`, with the reasoning for the parts that are easy to
use incorrectly. The mathematics is in [theory.md](theory.md); this page is
about what to call and in what order.

**The short version.** Build a `Hierarchy`, forecast each series however you
like, pass the base forecasts and some residuals to `reconcile`, and check the
result with `calibration_report`. Everything else is detail.

---

## 1. `Hierarchy`

### 1.1 Flat

```python
from firm.hierarchy import Hierarchy

h = Hierarchy(
    leaves=["site_a", "site_b", "site_c"],
    parents={"zone_north": ["site_a", "site_b"], "zone_south": ["site_c"]},
)

h.names                  # aggregates first, then leaves - the row order of S
S = h.summing_matrix()   # (n_series, n_leaves)
```

**`Hierarchy.names` is the contract.** Every per-series array this package
takes or returns is in that order. A base-forecast vector in a different
order will still reconcile, still come out coherent, and still be wrong, so
index with `h.index_of(name)` rather than remembering positions.

### 1.2 Nested — a real fleet

Chaining parents works, but the ergonomic constructor takes one ancestry path
per site, which is how asset registers actually arrive:

```python
h = Hierarchy.from_paths(
    {
        "roscoe_1": ["ERCOT", "West", "Roscoe"],
        "roscoe_2": ["ERCOT", "West", "Roscoe"],
        "papalote_1": ["ERCOT", "South", "Papalote"],
    },
    capacity={"roscoe_1": 209.0, "roscoe_2": 180.0, "papalote_1": 180.0},
)

h.depth            # 3
h.level_names(2)   # ['ERCOT/South', 'ERCOT/West']
h.members("ERCOT/West")      # ['roscoe_1', 'roscoe_2']
print(h.describe())
```

Ancestor names are qualified by their path, so two plants both called
`Unit 1` under different zones stay distinct. Without that they merge, and a
reconciled forecast moves output between unrelated assets.

### 1.3 Grouped — crossed attributes

```python
h = Hierarchy.grouped(
    {
        "s1": {"zone": "West", "tech": "wind"},
        "s2": {"zone": "West", "tech": "solar"},
        "s3": {"zone": "South", "tech": "solar"},
    }
)
h.aggregates     # ['total', 'zone=West', 'zone=South', 'tech=wind', 'tech=solar']
```

`zone=West` and `tech=solar` overlap and neither contains the other. This is
not a tree and nothing in `firm` assumes it is — `S` simply has more rows, and
reconciliation enforces every constraint simultaneously.

### 1.4 Capacity, and why it is optional but worth supplying

```python
h.capacity_vector()     # nameplate per series, aggregates summed from leaves
```

Supply it and every diagnostic can be reported per-unit. Omit it and
`capacity_vector` raises rather than defaulting to ones: a per-unit metric
computed against a fabricated denominator looks dimensionless and is not.

### 1.5 Diagnosing incoherence

```python
h.coherence_error(y)     # {aggregate: value - sum(its leaves)}
```

The first thing to call when reconciliation "does nothing". If these are
already zero the base forecasts were coherent — usually because they were all
generated bottom-up — and no method can improve on them.

---

## 2. Reconciliation

### 2.1 One call

```python
from firm.reconcile import reconcile

rec = reconcile(S, base, method="mint_shrink", residuals=train_residuals)
```

| Method | Uses aggregates | Weights by | Needs residuals |
|---|---|---|---|
| `bottom_up` | no | — | no |
| `ols` | yes | nothing | no |
| `wls_struct` | yes | leaves beneath each series | no |
| `wls_var` | yes | each series' error variance | yes |
| `mint_shrink` | yes | the full shrunk error covariance | yes |

Methods needing residuals **raise** when they are absent rather than
degrading to one that does not. A result labeled MinT that was quietly
computed by OLS is worse than an error, because it gets reported as MinT.

### 2.2 Residuals: the part that goes wrong

`residuals` is `(n_observations, n_series)` of *actual minus forecast*, in
`Hierarchy.names` order, and it must satisfy two conditions:

1. **From the same models** that produced the forecasts being reconciled.
   Refit the models and the old residual matrix no longer describes them.
2. **From a window that does not overlap the period being scored.** Using the
   scored window is leakage and inflates MinT specifically, because MinT is
   the method that reads the covariance.

### 2.3 In production: compute the projection once

```python
from firm.reconcile import projection_matrix

P = projection_matrix(S, method="mint_shrink", residuals=train_residuals)
reconciled = base_matrix @ P.T          # (n_periods, n_series), one product
```

`P = SG` depends on the structure and the covariance, not on the forecasts.
Calling `reconcile` in a loop recomputes a pseudo-inverse every period for an
identical answer, and is two orders of magnitude slower on a year of hourly
data.

`P` is also the object to inspect: `P @ P == P` and `P @ S == S` must hold,
and they are what a sign error breaks.

### 2.4 Choosing a method

Do not choose from the table. Run the study:

```python
from firm.study import reconciliation_study

study = reconciliation_study(h, truth, base, train=0.7)
print(study.table())
study.best()                       # overall
study.best(level=h.depth)          # at the fleet total, which is often what matters
```

The split is chronological, the covariance is estimated on the training window
only, and the results are broken out by level because the methods do not
differ uniformly. MinT usually wins — but on a small hierarchy with a short
history, OLS is genuinely competitive (theory §5.3).

---

## 3. Probabilistic forecasts

### 3.1 Reconcile draws, never quantiles

```python
from firm.probabilistic import reconcile_ensembles

# ensembles: (n_draws, n_periods, n_series), draw k aligned across series
coherent = reconcile_ensembles(h, ensembles, method="mint_shrink",
                               residuals=train_residuals)
q90 = np.quantile(coherent, 0.9, axis=0)     # coherent, because the joint is
```

The 90th percentile of a zone is not the sum of its sites' 90th percentiles —
that would require them all to peak in the same hour. Reconciling quantiles
directly produces numbers that add up and describe no joint distribution.
Reconciling draws produces a coherent joint, and quantiles taken from it
afterwards inherit the property.

**Alignment matters.** Draw `k` at a site and draw `k` at its zone must mean
the same scenario. If you are generating ensembles by resampling historical
errors, resample whole error *vectors* — one past period, every series — not
each series independently.

For a single period, `reconcile_paths` takes the simpler `(n_draws, n_series)`
shape.

### 3.2 Scoring them

```python
from firm.probabilistic import probabilistic_study

study = probabilistic_study(h, truth_test, ensembles, residuals=train_residuals)
print(study.table())
```

CRPS is averaged within a level and reported per level rather than pooled —
pooling weights the answer by how many series each level has, so on a wide
fleet the leaves decide it, and the leaves are the level reconciliation
changes least.

---

## 4. Calibration

### 4.1 The one call

```python
from firm.calibration import calibration_report

report = calibration_report(ensemble, observed)   # (n_members, n_periods)
print(report.table())
print(report.verdict())
```

```
calibrated (PIT chi-square p = 0.252, n = 500); 0.5% of CRPS is reliability, skill 0.273
```

The verdict gates on the PIT goodness-of-fit test before naming a failure,
because with a few hundred cases one interval missing nominal by three points
is routine noise.

### 4.2 The individual diagnostics

| Call | Answers |
|---|---|
| `coverage_by_level` | are the nominal intervals the right width? |
| `reliability_curve` | at which quantiles does calibration break? |
| `pit_values` / `pit_histogram` / `pit_shape` | is the whole distribution right? |
| `crps_decomposition` | how much of the score is miscalibration? |
| `sharpness` / `interval_score` | how narrow is it, given that it is honest? |

Use them in that order. Coverage says *that* something is wrong, the PIT
histogram says *where*, and the decomposition says how much you would recover
by recalibrating rather than by building a better model.

### 4.3 Reading the decomposition

```python
d = crps_decomposition(ensemble, observed)
d.reliability_share      # fraction of the score that is pure miscalibration
d.skill                  # against climatology
```

A large `reliability_share` is good news: that part of the score comes off
with a post-hoc recalibration on held-out data, without touching the model.
`resolution` is the part that needs a better model.

---

## 5. Models

### 5.1 Climatology

```python
from firm.models import HourlyClimatology

fc = HourlyClimatology(seed=0).fit(y, hours).predict(np.arange(24), timestamps, 200)
```

The floor every result is reported against. An hour with no training
observations raises — the alternative is inventing a distribution for a
condition never seen.

### 5.2 Analog ensemble

```python
from firm.models import AnalogEnsemble

model = AnalogEnsemble(n_members=25, window=1).fit(
    predictors=nwp[:, None], observed=power, hours=hours
)
fc = model.predict(nwp_future[:, None], hours_future)
```

| Parameter | Effect |
|---|---|
| `n_members` | sharpness against match quality; 20–50 is the usual range |
| `window` | half-width of the trend window; 1–3 hours, matters most for ramps |
| `match_hour` | restrict analogs to the same hour — essential for solar |
| `weights` | per-predictor weights, or call `fit_weights` to cross-validate them |

**Exclude the window you are scoring.** When the target periods are inside the
archive, the nearest analog is the period itself at distance zero and the
skill is fictional:

```python
mask = np.zeros(len(power), dtype=bool)
mask[test_slice] = True
fc = model.predict(nwp[test_slice, None], hours[test_slice], exclude=mask)
```

Any object with `fit` and a `predict` returning a `ScenarioSet` is a model as
far as the rest of the library is concerned.

---

## 6. Simulating a fleet

```python
from firm.simulate import simulate_fleet

sim = simulate_fleet(n_zones=3, sites_per_zone=4, periods=24 * 90, seed=0)
print(sim.describe())
fit, test = sim.split(0.7)
ens = sim.base_ensembles(300, fit=fit, target=test)
```

For testing a pipeline, reproducing the documented results, or checking
whether a method helps *on a fleet shaped like yours* before committing to it.
The parameters that change the answer are `correlation_km` (spatial
correlation of site errors) and `aggregate_error_share` (how informative the
aggregate models are); theory §5.2 shows what each does.

---

## 7. Maps

Requires the extra: `pip install 'firm[viz]'`.

```python
from firm.viz import adjustment_map, error_map, fleet_map, skill_map

fleet_map(sim.coordinates, h.capacity, sim.technology).save("fleet.html")
error_map(sim.coordinates, rmse_by_site, capacity=h.capacity).save("error.html")
```

`adjustment_map` is the one without a table equivalent: it shows the mean
signed adjustment reconciliation applied at each site. Scattered signs are the
projection doing its job; a spatially coherent block of one sign is a missing
zone-level predictor, which is reconciliation telling you where the base model
is wrong.

Everything returns an unrendered `plat.Map`, so layers, palette and renderer
can be changed before saving. See
[`plat`'s renderer notes](https://github.com/joe-hagerty-dsml/plat/blob/main/docs/renderers.md)
for the GPU path and its Leaflet fallback.

---

## 8. Accelerators

```python
from filt import backend as bk

bk.set_backend("torch", device="cuda")    # or "cupy", "jax", "dask"
P = projection_matrix(S, method="ols")     # same answer, more hardware
```

Reconciliation is BLAS-3 shaped, which is where a threaded or GPU backend
earns its place. Results return as NumPy regardless of backend, and
`test_reconciliation_matches_across_backends` pins agreement.

---

## Common pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Aggregates still disagree | Base vector in the wrong order | Order it like `Hierarchy.names`; use `h.index_of` |
| Reconciliation changes nothing | Base forecasts were already coherent | Check `h.coherence_error(base)` — if zero, there is nothing to reconcile |
| MinT looks miraculous | Residuals overlap the scored window | Estimate the covariance on earlier periods only |
| MinT is no better than `wls_var` | Shrinkage intensity near 1 | Read it from `study.table()`; the off-diagonals carried no signal |
| MinT loses to OLS | **Usually conditioning, not sample size.** On CAISO's renewables more history made it *worse*, and the cause was a 79-fold spread in error scale plus an aggregate 99% explained by one child — condition number 4×10⁴, which Schäfer–Strimmer declined to regularize at λ=0.003 | Check `numpy.linalg.cond` on the residual covariance and the ratio of largest to smallest error SD. Dropping one 25 MW series out of ten flipped MinT from 2.1% worse than OLS to 1.7% better |
| Quantiles do not add after reconciling | Quantiles were reconciled, not draws | Use `reconcile_ensembles` |
| Aggregate interval far too narrow | Draws shuffled independently per series | Resample whole error vectors |
| Analog skill is implausibly high | Target periods are in the archive | Pass `exclude=` |
| `ValueError: no capacity supplied` | Per-unit metric without nameplate | Pass `capacity=` to `Hierarchy` |
