# User acceptance testing

UAT here means: *can a competent user, reading only the documentation, reach
the documented outcome?* Each scenario states the goal, the steps, and the
observable acceptance criterion. Every one is backed by an automated test, so
the document cannot quietly go stale.

## How to run the acceptance suite

```bash
pip install -e ".[dev,viz]"
pytest -q                    # 125 tests
```

The mapping scenarios skip cleanly when the `viz` extra is absent; everything
else runs with NumPy, SciPy and `filt` alone. No scenario needs network
access, credentials or a GPU.

---

## Scenarios

### Structure

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-01 | Define a flat structure | `Hierarchy(leaves, parents)` | Rejects parents referencing unknown leaves, duplicate leaves, names used as both leaf and aggregate, empty aggregates, self-reference and cycles | `test_hierarchy.py::test_rejects_*` |
| UAT-02 | Define a nested fleet | `Hierarchy.from_paths({site: [iso, zone, plant]})` | Every level is created; aggregation is transitive; two plants with the same name under different zones stay distinct | `test_from_paths_*`, `test_nested_aggregation_is_transitive` |
| UAT-03 | Define a crossed structure | `Hierarchy.grouped({site: {attr: value}})` | Overlapping aggregates are created, and reconciliation satisfies every crossed constraint simultaneously | `test_grouped_structure_is_not_a_tree`, `test_grouped_reconciliation_satisfies_every_crossed_constraint` |
| UAT-04 | Aggregate bottom-up | `bottom_up(S, leaf_values)` | Totals equal the sum of their children exactly | `test_summing_matrix_shape_and_sums` |
| UAT-05 | Report per-unit error | `Hierarchy(capacity=...)`, `capacity_vector()` | Capacity sums upward; raises rather than defaulting to ones when absent | `test_capacity_vector_*` |
| UAT-06 | Locate an incoherence | `h.coherence_error(y)` | Names the violating aggregate and the signed magnitude | `test_coherence_error_detects_and_locates_the_violation` |

### Reconciliation

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-07 | Reconcile incoherent forecasts | `reconcile(S, base, method=...)` | Output is coherent for every method on the ladder | `test_reconcile.py::test_output_is_coherent` |
| UAT-08 | Verify it is a projection | `projection_matrix(S, method=...)` | `P @ P == P` and `P @ S == S` for every method | `test_projection_is_idempotent`, `test_projection_preserves_coherent_vectors` |
| UAT-09 | Confirm OLS is the closest coherent vector | `reconcile(..., method="ols")` | No other coherent vector is nearer in Euclidean distance (200 random probes) | `test_ols_is_the_orthogonal_projection` |
| UAT-10 | Refuse to degrade silently | `reconcile(..., method="mint_shrink")` with no residuals | Raises, naming the methods that do not need them | `test_methods_needing_residuals_refuse_to_degrade_silently` |
| UAT-11 | Shrink an unidentifiable covariance | `shrink_covariance(residuals)` | Intensity near 1 for independent errors, near 0 for well-determined correlations, and falling as the sample grows | `test_shrinkage_*` |
| UAT-12 | Confirm the MinT theorem | Compare trace-MSE against OLS on held-out correlated errors | MinT is strictly lower | `test_mint_beats_ols_on_trace_mse_with_correlated_errors` |
| UAT-13 | Deploy the projection once | `base_matrix @ P.T` | Identical to calling `reconcile` per period, for every method | `test_matrix_form_matches_per_period_calls` |
| UAT-14 | Reconcile on an accelerator | `set_backend("cupy")` then reconcile | Identical results across every installed backend | `test_reconciliation_matches_across_backends` |

### Probabilistic forecasting

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-15 | Reconcile draws, not quantiles | `reconcile_ensembles(h, ensembles)` | Every draw is coherent; the reconciled p90 of an aggregate is strictly below the sum of its leaves' p90s | `test_reconciled_ensembles_are_coherent_in_every_draw`, `test_reconciled_quantiles_are_coherent_but_summed_quantiles_are_not` |
| UAT-16 | Keep draws aligned | `FleetSimulation.base_ensembles` | Shuffling draws per series narrows the aggregate spread by more than 10% — the dependence being preserved is real | `test_independent_resampling_would_understate_aggregate_spread` |
| UAT-17 | Sharpen without losing honesty | `probabilistic_study(...)` | MinT improves CRPS and narrows the fleet-total interval without worsening its coverage gap by more than 2 points | `test_reconciling_draws_improves_crps_without_losing_coverage` |

### Calibration

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-18 | Compute an honest PIT | `pit_values(ensemble, observed)` | Every value lies strictly inside (0, 1) — the `m+1` scaling, not `m` | `test_randomized_pit_stays_inside_the_unit_interval` |
| UAT-19 | Name the failure mode | `pit_shape(pit_histogram(...))` | Correctly labels calibrated, overconfident, underconfident and biased forecasts built with known defects | `test_pit_shape_names_each_failure_mode` |
| UAT-20 | Decompose a CRPS | `crps_decomposition(ensemble, observed)` | `Reli + CRPS_pot` equals CRPS to 1e-10 against an independent implementation; a climatological forecast scores zero resolution | `test_decomposition_sums_exactly_to_the_crps`, `test_uncertainty_equals_the_climatological_crps` |
| UAT-21 | Resist gaming by narrowing | `coverage_by_level`, `interval_score` | Narrowing improves sharpness and worsens the Winkler score; the score is minimized at the true quantiles | `test_narrowing_the_interval_improves_sharpness_and_worsens_the_score`, `test_interval_score_is_minimized_at_the_true_quantiles` |

### Models

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-22 | Produce a calibrated baseline | `HourlyClimatology.fit().predict()` | Returns an ensemble; night hours stay exactly at zero; an unseen hour raises | `test_models.py::test_climatology_*` |
| UAT-23 | Beat the baseline | `AnalogEnsemble.fit().predict()` | Held-out CRPS below half the climatological CRPS | `test_analog_beats_climatology_by_a_wide_margin` |
| UAT-24 | Stay physically possible | Inspect ensemble members | Every member is a historical observation, so none is negative or above nameplate | `test_analog_members_are_always_physically_possible` |
| UAT-25 | Widen where the physics is steep | Compare spread at 9 m/s and 16 m/s | Spread on the steep curve exceeds the rated-plateau spread by more than 3× | `test_analog_spread_is_wider_in_the_steep_part_of_the_power_curve` |
| UAT-26 | Prevent the self-matching leak | `predict(..., exclude=mask)` | Excluding the target window gives a strictly worse — and honest — CRPS | `test_excluding_the_target_window_removes_the_leak` |

### Study and simulation

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-27 | Compare methods out of sample | `reconciliation_study(h, truth, base)` | Chronological split; per-level RMSE; MinT best at every level on a correlated fleet | `test_study.py::test_mint_wins_on_a_correlated_fleet_at_every_level` |
| UAT-28 | Reproduce the documented regimes | Vary `aggregate_error_share` and `correlation_km` | Bottom-up becomes the best method when aggregate models add nothing; structural weighting closes the gap when errors are independent | `test_bottom_up_becomes_the_best_method_when_aggregate_models_add_nothing`, `test_structural_weighting_closes_the_gap_when_errors_are_independent` |
| UAT-29 | Know MinT's limits | Run the study on a small hierarchy | MinT wins 8 of 8 seeds on 22 series and fewer than 6 of 8 on 8 series | `test_mint_needs_enough_data_to_earn_its_advantage` |
| UAT-30 | Simulate a plausible fleet | `simulate_fleet(...)` | Truth is coherent, base is not; output respects nameplate and is exactly zero for solar at night; site errors are correlated when the field is | `test_simulated_truth_is_coherent_and_base_is_not`, `test_output_respects_physical_bounds`, `test_solar_output_is_exactly_zero_at_night`, `test_site_errors_are_spatially_correlated_when_the_field_is` |

### Maps

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-31 | Map the fleet | `fleet_map(coords, capacity, technology)` | One layer per technology; marker *area* affine in capacity, not radius | `test_viz.py::test_fleet_map_sizes_by_area_not_by_radius` |
| UAT-32 | Compare sites fairly | `error_map(..., capacity=...)` | Error normalized by nameplate, and visibly different from the raw values | `test_error_map_normalizes_by_capacity_when_given_it` |
| UAT-33 | Keep every map readable | Any map function | A legend is attached; both light and dark modes render; missing coordinates are reported by name | `test_every_map_carries_a_legend`, `test_maps_render_in_both_modes_and_on_the_fallback`, `test_missing_coordinates_are_reported_by_name` |

---

## Exit criteria for a release

- [ ] Every scenario above passes on a clean checkout
- [ ] Every traced test passes on Python 3.11 and 3.12
- [ ] `ruff check` and `ruff format --check` pass on `src/`, `tests/` and `docs/`
- [ ] The quickstart in `README.md` and every snippet in
      `docs/getting-started.md` run end to end without edits
- [ ] `python docs/figures/make_figures.py` reproduces every SVG byte-for-byte
- [ ] Example notebooks execute top to bottom
- [ ] Every number quoted in the documentation is regenerated, not transcribed
- [ ] No scenario depends on network access, credentials, or a GPU

---

## Defect classification

| Severity | Definition | Response |
|---|---|---|
| S1 | Produces a wrong number without error | Fix before any other work; add a regression test naming the wrong value |
| S2 | Documented workflow fails | Fix in the next patch release |
| S3 | Confusing API or documentation gap | Scheduled |
| S4 | Cosmetic | Backlog |

S1 is separated from the rest deliberately: in numerical software, the
dangerous failure is the one that returns a plausible answer. Three of the
tests above exist because exactly that happened during development — the PIT
denominator that silently discarded upper outliers, the simulator whose
aggregate errors were an exact linear function of the leaf errors, and a
shrinkage variance that subtracted the wrong mean. None of the three raised
anything.
