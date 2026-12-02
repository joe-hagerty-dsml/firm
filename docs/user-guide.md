# User guide

Every public API in `firm`. The mathematics is in [theory.md](theory.md).

---

## 1. `Hierarchy`

```python
from firm.hierarchy import Hierarchy

h = Hierarchy(
    leaves=["site_a", "site_b", "site_c"],
    parents={"zone_north": ["site_a", "site_b"], "zone_south": ["site_c"]},
)

h.names             # aggregates first, then leaves - the row order of S
S = h.summing_matrix()   # (n_total, n_leaves)
```

A parent referencing an unknown leaf raises at construction. Deeper
hierarchies are expressed by adding more parents; the structure is defined by
leaf membership, not by nesting syntax, so a grouped (non-strictly-hierarchical)
structure — say region × technology — is expressible in the same form.

---

## 2. Reconciliation

```python
from firm.reconcile import bottom_up, ols_reconcile

bottom_up(S, leaf_forecasts)      # coherent by construction, ignores aggregates
ols_reconcile(S, base_forecasts)  # projection, uses every level
```

| Method | Uses aggregate forecasts | Weights errors | Status |
|---|---|---|---|
| `bottom_up` | no | n/a | available |
| `ols_reconcile` | yes | equally | available |
| `mint_reconcile` | yes | by error covariance | v0.2 |

`base_forecasts` must be ordered like `Hierarchy.names`; a length mismatch
raises rather than broadcasting into something wrong.

`mint_reconcile` **raises `NotImplementedError`** rather than quietly falling
back to OLS. A silent substitution would make a different method look like the
one that was requested.

---

## 3. Models

```python
from firm.models.climatology import HourlyClimatology

model = HourlyClimatology(seed=0).fit(y, hours)
fc = model.predict(hours=np.arange(24), index=timestamps, n_scenarios=200)
```

Returns a `filt.ScenarioSet` in MW. An hour with no training observations
raises — the alternative is to invent a distribution for a condition that was
never seen.

Any object with `fit` and a `predict` returning a `ScenarioSet` is a model as
far as the rest of the library is concerned.

---

## 4. Working with `ScenarioSet`

```python
fc.values          # (n_scenarios, n_periods)
fc.mean()          # (n_periods,)
fc.quantile([0.1, 0.5, 0.9])
fc.unit            # "MW" - checked by downstream consumers
```

Forecasts flow directly into [`arb`](https://github.com/joe-hagerty-dsml/arb)
for co-located storage studies, which is why the unit is carried and
validated: handing MW to something expecting USD/MWh is dimensionally wrong
and numerically plausible.

---

## 5. Accelerators

```python
from filt import backend as bk

bk.set_backend("torch", device="cuda")    # or "cupy", "jax", "dask"
reconciled = ols_reconcile(S, base)        # same answer, more hardware
```

Reconciliation is BLAS-3 shaped, which is where a threaded or GPU backend
earns its place. Results return as NumPy regardless of backend, and
`test_reconciliation_matches_across_backends` pins agreement.

---

## 6. Building a hierarchy from an asset register

```python
import collections

parents = collections.defaultdict(list)
for site, zone, tech in registry:          # your own source of truth
    parents[f"zone_{zone}"].append(site)
    parents[f"tech_{tech}"].append(site)   # grouped structures are fine

h = Hierarchy(leaves=[s for s, _, _ in registry], parents=dict(parents))
```

Overlapping groupings are permitted: `S` simply has more rows. The only
requirement is that every parent's children are leaves.

---

## Common pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Aggregates still disagree | Reconciled the wrong vector order | Order `base_forecasts` like `Hierarchy.names` |
| `ValueError` on construction | Parent lists a non-leaf | Parents reference leaves only |
| Reconciliation changes a total you trust | OLS weights all series equally | Wait for MinT, or forecast bottom-up |
| `NotImplementedError` from MinT | Not yet implemented | Use `ols_reconcile`; MinT lands in v0.2 |
| Quantiles do not add up after reconciliation | Quantiles are not additive | Reconcile sample paths, not quantiles |
