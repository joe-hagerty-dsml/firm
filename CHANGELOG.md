# Changelog

All notable changes to `firm` are recorded here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0]

### Added

**Structure**
- `Hierarchy.from_paths` builds a nested fleet from one ancestry path per
  site, qualifying ancestor names by their path so plants sharing a name under
  different zones stay distinct.
- `Hierarchy.grouped` builds crossed structures from leaf attributes.
- Levels, membership, capacity vectors and `coherence_error`, which names the
  violating aggregate rather than returning a boolean.

**Reconciliation**
- The full ladder: `wls_struct_reconcile`, `wls_var_reconcile` and
  `mint_reconcile` with Schäfer–Strimmer shrinkage, behind one `reconcile`
  dispatcher.
- `shrink_covariance` returns the intensity alongside the matrix, so a MinT
  result that has degenerated into weighting by variance can be read as such.
- `projection_matrix` returns `P = SG` for reuse across periods.
- `reconcile_paths` and `firm.probabilistic.reconcile_ensembles` project
  sample draws rather than quantiles.

**Calibration** (`firm.calibration`)
- Randomized PIT, PIT histogram with a chi-square test, and `pit_shape`,
  which names the failure mode.
- Reliability curve, coverage by level, sharpness and the Winkler interval
  score.
- Hersbach CRPS decomposition into reliability, resolution and uncertainty.
- `calibration_report`, which runs all of it and renders a verdict.

**Evaluation**
- `firm.study.reconciliation_study`: chronological split, per-level metrics,
  skill against the unreconciled base forecast.
- `firm.probabilistic.probabilistic_study`: the same for ensembles, with
  coverage and interval width at the fleet total.

**Models**
- `AnalogEnsemble` — weighted trend-window analog matching, hour-of-day
  restriction, cross-validated predictor weights, and an `exclude` mask that
  prevents the self-matching leak.

**Simulation and maps**
- `simulate_fleet`: a spatially correlated fleet with physically bounded
  output and genuinely incoherent base forecasts, plus
  `FleetSimulation.base_ensembles` for aligned ensemble bootstrapping.
- `firm.viz` — fleet, error, skill and reconciliation-adjustment maps through
  `plat`, behind the `viz` extra.

### Changed
- Reconciliation executes on the active `filt` backend, with agreement pinned
  across every installed backend.
- `mint_reconcile` is implemented; it previously raised.
- Documentation carries eleven generated figures and the measured results of
  the reconciliation ladder, including the regimes where each method wins.

### Fixed
- The randomized PIT divides by `m + 1`, not `m`. The previous scaling pushed
  every case above the top ensemble member past 1, where the histogram range
  discarded it — making an overconfident forecast read as biased low.
- `shrink_covariance` subtracts the mean of the per-observation products
  rather than the unbiased covariance when estimating entry variance, a
  `T/(T-1)` correction worth 14% at `T = 8`.

## [0.1.0]

### Added
- `Hierarchy` with summing-matrix construction.
- Bottom-up and OLS reconciliation.
- Hourly climatology ensemble baseline.
