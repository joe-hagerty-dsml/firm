# Getting started

A coherent, calibrated fleet forecast in about five minutes.

## Install

```bash
pip install git+https://github.com/joe-hagerty-dsml/firm.git
pip install 'firm[viz] @ git+https://github.com/joe-hagerty-dsml/firm.git'   # with maps
```

Development:

```bash
git clone https://github.com/joe-hagerty-dsml/firm.git
cd firm && python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,viz]" && pytest -q
```

Requires Python 3.11+, NumPy, SciPy and
[`filt`](https://github.com/joe-hagerty-dsml/filt). The mapping extra pulls in
[`plat`](https://github.com/joe-hagerty-dsml/plat); nothing else needs it.

---

## 1. The problem, in one example

```python
import numpy as np
from firm import Hierarchy, ols_reconcile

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

print(h.coherence_error(base))         # {'zone_north': 7.0, 'zone_south': 0.0}

reconciled = ols_reconcile(S, base)
print(h.coherence_error(reconciled))   # all zero
```

A zone forecast that disagrees with its own sites cannot be dispatched,
hedged, or settled against — and in practice the disagreement gets resolved
differently by every downstream consumer. Reconciliation projects onto the
nearest coherent set, so there is exactly one forecast of the fleet.

---

## 2. A real fleet, and which method to use

Nothing above needed data. This does, so simulate some:

```python
from firm import simulate_fleet
from firm.study import reconciliation_study

sim = simulate_fleet(n_zones=3, sites_per_zone=4, periods=24 * 90, seed=0)
print(sim.describe())

study = reconciliation_study(sim.hierarchy, sim.truth, sim.base, train=0.7)
print(study.table())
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

MinT is 26% better than the unreconciled forecast and best at every level.
Bottom-up — summing the sites and discarding the aggregate models — is 2.2×
worse than doing nothing at the top of the hierarchy.

Run this on your own fleet before choosing a method. The ranking depends on
the shape of the hierarchy and the length of the history, and on a small one
OLS is genuinely competitive.

---

## 3. In production: compute the projection once

```python
from firm import projection_matrix

P = projection_matrix(S, method="mint_shrink", residuals=train_residuals)
reconciled = base_matrix @ P.T       # (n_periods, n_series)
```

`P` does not depend on the forecasts, so a whole backtest is one matrix
product. Estimate `train_residuals` on a window that does not overlap what you
are about to score — reusing the scored window is leakage and flatters MinT
specifically.

---

## 4. Probabilistic, and coherent

```python
from firm.probabilistic import probabilistic_study, reconcile_ensembles

fit, test = sim.split(0.7)
ens = sim.base_ensembles(300, fit=fit, target=test)        # (300, periods, series)

coherent = reconcile_ensembles(sim.hierarchy, ens, residuals=sim.residuals[fit])
print(probabilistic_study(sim.hierarchy, sim.truth[test], ens,
                          sim.residuals[fit]).table())
```

Note what is being reconciled: the **draws**, not the quantiles. The 90th
percentile of a zone is not the sum of its sites' 90th percentiles — that
would need them all to peak in the same hour — so quantiles reconciled
directly add up correctly and describe no joint distribution at all. On the
simulated fleet here, summing site quantiles overstates the fleet p99 by 25%;
on a year of CAISO renewables it is 14%. The gap measures distance from perfect
dependence, so its size belongs to the fleet and does not carry across.

---

## 5. Check that the distribution means something

```python
from firm.calibration import calibration_report

top = sim.hierarchy.index_of(sim.hierarchy.names[0])
report = calibration_report(coherent[:, :, top], sim.truth[test, top])
print(report.verdict())
print(report.table())
```

The verdict names the failure mode when there is one — overconfident,
underconfident, or biased — and says "calibrated" when the PIT test does not
reject. Sharpness without calibration is just overconfidence, and the two have
to be read together.

---

## 6. A probabilistic model worth using

```python
from firm.models import AnalogEnsemble
from filt import crps_ensemble

model = AnalogEnsemble(n_members=25, window=1).fit(
    predictors=nwp_speed[:, None], observed=power, hours=hours
)
held_out = np.zeros(power.size, dtype=bool)
held_out[test] = True
fc = model.predict(nwp_speed[test, None], hours[test], exclude=held_out)
print(crps_ensemble(power[test], fc.values))
```

Every member is a historical observation, so none is negative, none exceeds
nameplate, and the interval widens by itself on the steep part of the power
curve. Pass `exclude=` whenever the target periods are inside the archive, or
the nearest analog is the answer itself.

---

## 7. Map it

```python
from firm.viz import fleet_map
fleet_map(sim.coordinates, sim.hierarchy.capacity, sim.technology).save("fleet.html")
```

---

## Where to go next

| If you want to… | Read |
|---|---|
| Use the full API | [User guide](user-guide.md) |
| Check the mathematics and the measured results | [Mathematical reference](theory.md) |
| Understand the design | [Architecture](ARCHITECTURE.md) |
| Verify behavior yourself | [User acceptance tests](uat.md) |
| Run it end to end | [`01_coherent_forecasts.ipynb`](../examples/notebooks/01_coherent_forecasts.ipynb) |
| Decide which method to use | [`02_choosing_a_reconciliation_method.ipynb`](../examples/notebooks/02_choosing_a_reconciliation_method.ipynb) |
| Work with distributions | [`03_coherent_probabilistic_forecasts.ipynb`](../examples/notebooks/03_coherent_probabilistic_forecasts.ipynb) |
