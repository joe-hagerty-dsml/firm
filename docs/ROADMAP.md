# Roadmap

## v0.1 — scaffold
- [x] `Hierarchy` and the summing matrix
- [x] Bottom-up and OLS reconciliation
- [x] Hourly climatology ensemble baseline

## v0.2 — the full ladder, and the diagnostics to choose from it
- [x] Nested hierarchies via `from_paths`, crossed structures via `grouped`
- [x] WLS-struct, WLS-var and MinT with Schäfer–Strimmer shrinkage
- [x] `projection_matrix`: the deployable `P = SG`
- [x] Probabilistic reconciliation by projecting draws
- [x] Calibration suite: randomized PIT, reliability curve, coverage, Winkler
      score, Hersbach CRPS decomposition
- [x] `reconciliation_study` and `probabilistic_study`, scored per level
- [x] Correlated fleet simulator with physically bounded output
- [x] Analog ensemble with trend-window matching and leakage control
- [x] Fleet maps through `plat`

## v0.3 — real data
- [ ] NREL WIND Toolkit and NSRDB site loaders
- [ ] NOAA HRRR / GFS forecast features, with lead-time-aware validation
- [ ] Quantile regression and distributional gradient-boosting baselines
- [ ] Post-hoc recalibration, so the reliability term the decomposition
      identifies can actually be removed
- [ ] Temporal reconciliation — hourly forecasts that are coherent with the
      daily and monthly ones, which is the same algebra on a different `S`

## v0.4 — the cross-repo result
- [ ] Feed `firm` scenarios into `arb` dispatch
- [ ] Quantify how forecast skill converts into dispatch revenue
- [ ] Write-up: the value of a better forecast, in dollars

## Deliberately not planned

- **A deep learning forecaster.** The gap between a well-specified analog
  ensemble and a neural forecaster on a single fleet is small; the gap between
  a calibrated forecast and an uncalibrated one is not. Effort goes to the
  second.
- **Reconciling quantiles directly.** It is what users ask for and it does not
  mean anything. `reconcile_paths` and `reconcile_ensembles` are the answer.
