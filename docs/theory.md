# Mathematical reference

Hierarchical forecasting, coherence, and reconciliation — the mathematics
behind `firm`.

**Notation.** $m$ bottom-level series (sites), $n$ total series across all
levels. $\mathbf{y}_t \in \mathbb{R}^n$ stacks aggregates above leaves;
$\mathbf{b}_t \in \mathbb{R}^m$ is the bottom level alone.

---

## 1. The coherence problem

A renewable portfolio is observed at several levels: inverter, site, plant,
zone, ISO. Each level can be forecast directly, and each forecast will be
individually reasonable — but they will not add up. A zone forecast of
410 MW sitting above sites totalling 383 MW is not a rounding artifact; it is
a statement that cannot be dispatched, hedged or settled against.

**Coherence** is the requirement that aggregates equal the sum of their parts:

$$
\mathbf{y}_t = S\,\mathbf{b}_t
$$

where $S \in \{0,1\}^{n \times m}$ is the **summing matrix**, each row
selecting the leaves beneath one series. For leaves $\{a,b,c\}$ with
$Z_1 = \{a,b\}$, $Z_2 = \{c\}$:

$$
S = \begin{pmatrix}
1 & 1 & 0 \\
0 & 0 & 1 \\
1 & 0 & 0 \\
0 & 1 & 0 \\
0 & 0 & 1
\end{pmatrix}
\begin{matrix}
\leftarrow Z_1 \\ \leftarrow Z_2 \\ \leftarrow a \\ \leftarrow b \\ \leftarrow c
\end{matrix}
$$

The coherent subspace $\mathcal{S} = \operatorname{col}(S)$ is $m$-dimensional
inside $\mathbb{R}^n$. Base forecasts $\hat{\mathbf{y}}$ generally lie outside it.

---

## 2. Reconciliation

### 2.1 General form

Every linear reconciliation method is a projection:

$$
\tilde{\mathbf{y}} = S\,G\,\hat{\mathbf{y}}
$$

for some $G \in \mathbb{R}^{m \times n}$. The output is coherent by
construction. Methods differ only in $G$.

### 2.2 Bottom-up

$G = \begin{pmatrix} \mathbf{0}_{m\times(n-m)} & I_m \end{pmatrix}$: discard
the aggregate forecasts and sum the leaves. Coherent and unbiased if the leaf
forecasts are, but it throws away information — aggregate series are usually
easier to forecast, because idiosyncratic site noise cancels.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/coherence-dark.svg">
  <img alt="Two panels of grouped bars comparing each series' own forecast against the total implied by its leaves. In the base panel the aggregates disagree with their leaves; after reconciliation they match exactly." src="figures/coherence-light.svg">
</picture>

The same forecasts before and after projection. In the upper panel the zone and
total forecasts disagree with the sum of their own children; in the lower panel
the disagreement is zero by construction.

### 2.3 Ordinary least squares

$$
G_{\text{OLS}} = (S^\top S)^{-1} S^\top,
\qquad
\tilde{\mathbf{y}} = S (S^\top S)^{-1} S^\top \hat{\mathbf{y}}
$$

The orthogonal projection onto $\mathcal{S}$: the coherent forecast closest to
the base forecasts in Euclidean distance. It is what `ols_reconcile`
implements (via a pseudo-inverse, so a rank-deficient $S$ is handled).

Being a projection, it is **idempotent** — reconciling twice changes nothing.
`test_reconciliation_is_idempotent` asserts this, because a method that drifts
under repeated application is not a projection and something is wrong.

### 2.4 MinT

OLS weights every series equally, which is rarely right: a 400 MW zone and a
2 MW site do not have comparable error variances. Minimum trace reconciliation
(Wickramasuriya, Athanasopoulos & Hyndman, 2019) chooses $G$ to minimize the
trace of the reconciled error covariance:

$$
G_{\text{MinT}} = (S^\top W^{-1} S)^{-1} S^\top W^{-1}
$$

where $W$ is the covariance of the base-forecast errors. Estimating $W$ from
residuals is the practical difficulty; shrinkage toward a diagonal target is
the standard remedy. Scheduled for v0.2 — `mint_reconcile` currently raises
rather than silently falling back to OLS, because a silent substitution would
make a different method look like the requested one.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/reconciliation-accuracy-dark.svg">
  <img alt="Mean absolute error against base-forecast noise for three methods. The OLS-reconciled line sits below both the base forecasts and bottom-up aggregation at every noise level." src="figures/reconciliation-accuracy-light.svg">
</picture>

Averaged over 600 draws at each noise level. Reconciliation is not merely
cosmetic: projecting onto the coherent subspace removes the error component
orthogonal to it, so the reconciled forecasts beat the base forecasts they were
derived from — and beat bottom-up, which throws the aggregate information away.

### 2.5 Why reconciliation can improve accuracy

Reconciliation is not only cosmetic. Projecting onto $\mathcal{S}$ removes the
error component orthogonal to the coherent subspace, and under MinT the
reconciled forecasts are provably no worse in trace-MSE than the base
forecasts. Information flows **both** ways: a well-forecast aggregate corrects
its noisy children.

---

## 3. Probabilistic forecasting

Point forecasts are insufficient for the downstream consumer: storage dispatch
([`arb`](https://github.com/joe-hagerty-dsml/arb)) optimizes over scenarios,
not conditional means. Every model here returns a `ScenarioSet`.

### 3.1 Climatology as the honest floor

The empirical distribution of output by hour of day, resampled, gives a
genuine ensemble that can be scored with CRPS alongside anything more
sophisticated. For solar it encodes the diurnal envelope exactly — including
hard zeros at night, which a Gaussian model will violate.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/climatology-fan-dark.svg">
  <img alt="A quantile fan of solar generation by hour of day. The median rises to a midday peak, the p05 to p95 band widens around it, and every quantile is exactly zero before dawn and after dusk." src="figures/climatology-fan-light.svg">
</picture>

An empirical ensemble carries structure a parametric one destroys. Every
quantile is exactly zero at night, because no training observation at those
hours was non-zero — a Gaussian predictive distribution would place mass on
negative and positive output in the dark.

### 3.2 Calibration

Sharpness without calibration is overconfidence. The diagnostics (v0.2):

- **Reliability diagram** — observed frequency against nominal quantile level;
  the diagonal is perfect calibration.
- **PIT histogram** — $F_t(y_t)$ should be uniform. A hump indicates
  over-dispersion, a U-shape under-dispersion.
- **CRPS decomposition** — separates reliability from resolution
  (Hersbach, 2000), so a score can be attributed rather than just reported.

### 3.3 Coherent probabilistic forecasts

Reconciling quantiles is **not** the same as reconciling the distribution:
quantiles do not add. The defensible approach is to reconcile sample paths —
draw from the base predictive distributions, project each draw onto
$\mathcal{S}$, and treat the projected sample as the coherent ensemble.
`ScenarioSet` carries paths rather than summary quantiles precisely so this
remains possible.

---

## 4. Physical grounding

Renewable output has structure a generic forecaster does not know:

- **Solar** is bounded by clear-sky irradiance; clipping at inverter rating
  makes the upper tail degenerate. The useful target is often the clear-sky
  index $k_t = \mathrm{GHI}_t / \mathrm{GHI}^{\text{clear}}_t$, which is
  closer to stationary than the raw series.
- **Wind** follows a power curve that is cubic in mid-range wind speed and
  flat outside it, so forecast error in speed maps non-linearly to error in
  power — largest exactly where the curve is steepest.
- **Both** are spatially correlated at scales of tens to hundreds of
  kilometers, which is why hierarchical structure helps and why site errors
  do not cancel as fast as independence would suggest.

---

## Bibliography

1. Hyndman, R. J., Ahmed, R. A., Athanasopoulos, G., & Shang, H. L. (2011). Optimal combination forecasts for hierarchical time series. *Computational Statistics & Data Analysis*, 55(9), 2579–2589.
2. Wickramasuriya, S. L., Athanasopoulos, G., & Hyndman, R. J. (2019). Optimal Forecast Reconciliation for Hierarchical and Grouped Time Series Through Trace Minimization. *JASA*, 114(526), 804–819.
3. Panagiotelis, A., Gamakumara, P., Athanasopoulos, G., & Hyndman, R. J. (2023). Probabilistic forecast reconciliation. *International Journal of Forecasting*, 39(3), 1434–1450.
4. Hersbach, H. (2000). Decomposition of the Continuous Ranked Probability Score. *Weather and Forecasting*, 15(5), 559–570.
5. Draxl, C., Clifton, A., Hodge, B.-M., & McCaa, J. (2015). The Wind Integration National Dataset (WIND) Toolkit. *Applied Energy*, 151, 355–366.
6. Sengupta, M., et al. (2018). The National Solar Radiation Data Base (NSRDB). *Renewable and Sustainable Energy Reviews*, 89, 51–60.
7. Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.), §11.
