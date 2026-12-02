# User acceptance testing

UAT here means: *can a competent user, reading only the documentation, reach
the documented outcome?* Each scenario below states the goal, the steps, and
the observable acceptance criterion. Every one is backed by an automated test
so the document cannot quietly go stale.

## How to run the acceptance suite

```bash
pip install -e ".[dev]"
pytest -q
```

Scenario coverage is traced to tests in the table's final column.

## Scenarios

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-01 | Define an aggregation structure | `Hierarchy(leaves, parents)` | Rejects parents referencing unknown leaves | `tests/test_hierarchy.py` |
| UAT-02 | Aggregate bottom-up | `bottom_up(S, leaf_values)` | Totals equal the sum of their children exactly | `tests/test_hierarchy.py` |
| UAT-03 | Reconcile incoherent forecasts | `ols_reconcile(S, base)` | Output is coherent and the operation is idempotent | `tests/test_hierarchy.py` |
| UAT-04 | Produce a calibrated baseline | `HourlyClimatology.fit().predict()` | Returns an ensemble; night hours stay at zero | `tests/test_climatology.py` |
| UAT-05 | Reconcile on an accelerator | `set_backend('cupy')` then reconcile | Identical results across every installed backend | `tests/test_hierarchy.py` |

## Exit criteria for a release

- [ ] Every scenario above passes on a clean checkout
- [ ] Every scenario's traced test passes on Python 3.11 and 3.12
- [ ] The quickstart in `README.md` runs end to end without edits
- [ ] Example scripts and notebooks execute top to bottom
- [ ] No scenario depends on network access, credentials, or a GPU

## Defect classification

| Severity | Definition | Response |
|---|---|---|
| S1 | Produces a wrong number without error | Fix before any other work; add a regression test naming the wrong value |
| S2 | Documented workflow fails | Fix in the next patch release |
| S3 | Confusing API or documentation gap | Scheduled |
| S4 | Cosmetic | Backlog |

S1 is separated from the rest deliberately: in numerical software, the
dangerous failure is the one that returns a plausible answer.
