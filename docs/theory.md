# Mathematical reference

Hierarchical forecasting, coherence, reconciliation and calibration — the
mathematics behind `firm`, with the results that follow from it.

**Notation.** $m$ bottom-level series (sites), $n$ total series across all
levels. $\mathbf{y}_t \in \mathbb{R}^n$ stacks aggregates above leaves;
$\mathbf{b}_t \in \mathbb{R}^m$ is the bottom level alone. A hat denotes a
base forecast, a tilde a reconciled one.

**Reproducibility.** Every number below is produced by
`docs/figures/make_figures.py` or by the test suite. None are transcribed.

---

## 1. The coherence problem

A renewable portfolio is observed at several levels: inverter, site, plant,
zone, ISO. Each level can be forecast directly, and each forecast will be
individually reasonable — but they will not add up. A zone forecast of
410 MW sitting above sites totalling 383 MW is not a rounding artifact; it is
a statement that cannot be dispatched, hedged or settled against, and in
practice it gets resolved differently by every downstream consumer.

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
inside $\mathbb{R}^n$. Base forecasts $\hat{\mathbf{y}}$ generally lie outside
it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/coherence-dark.svg">
  <img alt="Two panels of grouped bars comparing each series' own forecast against the total implied by its leaves. In the base panel the aggregates disagree with their leaves; after reconciliation they match exactly." src="figures/coherence-light.svg">
</picture>

### 1.1 Nested and crossed structures

Two structures occur, and only one of them is a tree.

**Hierarchical (nested).** Each series has exactly one parent: a site is in
one plant, in one zone, in one ISO. Build these with `Hierarchy.from_paths`,
which takes one ancestry path per leaf.

**Grouped (crossed).** Series aggregate several ways at once — by zone *and*
by technology *and* by queue status — and the groupings do not nest. A wind
site belongs to both "ERCOT West" and "all wind", and neither set contains the
other. Build these with `Hierarchy.grouped`.

The distinction has teeth. A crossed structure has aggregates that no single
ordering of levels produces, so any algorithm that walks parent links silently
drops constraints. Everything in `firm` treats the structure as a column space
rather than a tree, so both cases work unchanged — including
`Hierarchy.coherence_error`, which tests the projection residual rather than
comparing level by level.

For nested structures `from_paths` **qualifies ancestor names by their own
path**: two plants both called `Unit 1` under different zones become
`ISO/north/Unit 1` and `ISO/south/Unit 1`. Without that they merge into one
series, and a reconciled forecast redistributes output between assets that
have nothing to do with each other. `test_from_paths_qualifies_names...`
pins this down.

---

## 2. Reconciliation

### 2.1 General form

Every linear reconciliation method is a projection:

$$
\tilde{\mathbf{y}} = S\,G\,\hat{\mathbf{y}} \;=\; P\,\hat{\mathbf{y}},
\qquad P := SG
$$

for some $G \in \mathbb{R}^{m \times n}$. The output is coherent by
construction *for any* $G$, so coherence is not what distinguishes the
methods — accuracy is.

Two identities make $P$ a reconciliation rather than an arbitrary linear map:

$$
P^2 = P \qquad\text{(idempotence)}
$$

$$
PS = S \qquad\text{(unbiasedness preservation)}
$$

The second says an already-coherent vector passes through unchanged, which in
turn means that if $\mathbb{E}[\hat{\mathbf{y}}] = \mathbf{y}$ then
$\mathbb{E}[\tilde{\mathbf{y}}] = \mathbf{y}$ as well. Both hold for the
weighted form below whenever $GS = I_m$, and both are asserted for every
method in `test_projection_is_idempotent` and
`test_projection_preserves_coherent_vectors` — a sign error in $G$ leaves the
output coherent and plausible-looking, and only these identities catch it.

Because $P$ depends on the structure and the error covariance but **not** on
the forecasts, it is computed once and reused. `projection_matrix` returns it,
and a whole backtest becomes one matrix product rather than a loop that
recomputes a pseudo-inverse every period.

### 2.2 The weighted family

For a positive-definite weight matrix $W$,

$$
G = (S^\top W^{-1} S)^{-1} S^\top W^{-1}
$$

which satisfies $GS = I_m$ for any invertible $W$. The ladder is a sequence of
choices of $W$, each assuming more about the base-forecast errors:

| Method | $W$ | Assumes | Needs residuals |
|---|---|---|---|
| `bottom_up` | — | the aggregate forecasts are worthless | no |
| `ols` | $I_n$ | all series have equal error variance | no |
| `wls_struct` | $\operatorname{diag}(S\mathbf{1})$ | leaf errors are independent and equal | no |
| `wls_var` | $\operatorname{diag}(\hat\sigma^2_i)$ | errors are independent across series | yes |
| `mint_shrink` | $\hat{W}_{\lambda}$ | nothing beyond stationarity | yes |

### 2.3 Bottom-up

$G = \begin{pmatrix} \mathbf{0}_{m\times(n-m)} & I_m \end{pmatrix}$: discard
the aggregate forecasts and sum the leaves. Coherent and unbiased if the leaf
forecasts are, but it throws away information — aggregate series are usually
*easier* to forecast, because idiosyncratic site noise cancels when it is
summed.

How expensive that is depends entirely on how informative the aggregate models
are, and the answer is not always "very". Section 5.2 shows the crossover.

### 2.4 Ordinary least squares

$$
G_{\text{OLS}} = (S^\top S)^{-1} S^\top,
\qquad
\tilde{\mathbf{y}} = S (S^\top S)^{-1} S^\top \hat{\mathbf{y}}
$$

The orthogonal projection onto $\mathcal{S}$: the coherent forecast closest to
the base forecasts in Euclidean distance. Implemented via a pseudo-inverse, so
a rank-deficient $S$ — which a crossed structure routinely produces — is
handled rather than raising.

It assumes nothing and needs no residual history, which makes it the correct
starting point and a surprisingly hard baseline to beat on small hierarchies
(§5.3).

### 2.5 Structural weighting

$W = \operatorname{diag}(S\mathbf{1})$: weight each series by the number of
leaves beneath it. The reasoning is that if leaf errors were independent with
equal variance $\sigma^2$, a series aggregating $k$ of them would have
variance $k\sigma^2$. No residuals are needed, which is the whole appeal.

The assumption is wrong for renewables, and wrong in a known direction:
spatially correlated resource means aggregate error variance grows **faster**
than $k$, so structural weighting under-weights the aggregates exactly where
they are least reliable. Set the simulator's correlation length to zero and
the assumption becomes true, and the method closes most of the gap to MinT —
`test_structural_weighting_closes_the_gap_when_errors_are_independent`.

### 2.6 Minimum trace (MinT)

**Theorem** (Wickramasuriya, Athanasopoulos & Hyndman, 2019). Among all $G$
with $SGS = S$ — that is, among all reconciliations preserving unbiasedness —
the trace of the reconciled error covariance

$$
\operatorname{Var}(\mathbf{y}_t - \tilde{\mathbf{y}}_t) = S G W G^\top S^\top
$$

is minimized by

$$
G_{\text{MinT}} = (S^\top W^{-1} S)^{-1} S^\top W^{-1}
$$

where $W = \operatorname{Var}(\mathbf{y}_t - \hat{\mathbf{y}}_t)$ is the
covariance of the **base-forecast errors**.

*Sketch.* Write $G = G_{\text{MinT}} + D$ with $DS = 0$, which the constraint
forces. Substituting, the cross term vanishes because
$G_{\text{MinT}} W D^\top = (S^\top W^{-1}S)^{-1} S^\top D^\top = 0$, leaving
$SGWG^\top S^\top = SG_{\text{MinT}}WG_{\text{MinT}}^\top S^\top + SDWD^\top S^\top$.
The second term is positive semi-definite, so its trace is non-negative and
the minimum is at $D = 0$. $\square$

Two things that get lost when this is quoted:

1. $W$ is the covariance of the **base** errors, not of the reconciled ones,
   and it must come from the *same models* that produced the forecasts being
   reconciled. Refitting the models and reusing an older residual matrix
   breaks the theorem quietly.
2. The result is about the trace, not about every series. A method minimizing
   the trace can still be worse than another at one particular level, which is
   why `ReconciliationStudy` reports per level.

### 2.7 Estimating $W$: Schäfer–Strimmer shrinkage

With $n$ series and $T$ residual observations, the sample covariance estimates
$n(n+1)/2$ parameters from $nT$ numbers. For any real hierarchy and a season
of history it is ill-conditioned or singular, and MinT *inverts* it, which
amplifies the noise rather than the signal.

Shrink toward the diagonal:

$$
\hat{W}_\lambda = \lambda \operatorname{diag}(\hat\Sigma) + (1-\lambda)\hat\Sigma
$$

with the intensity estimated rather than chosen (Schäfer & Strimmer, 2005):

$$
\hat\lambda = \min\!\left(1,\; \max\!\left(0,\;
\frac{\sum_{i\neq j}\widehat{\operatorname{Var}}(s_{ij})}
     {\sum_{i\neq j} s_{ij}^2}\right)\right)
$$

$$
\widehat{\operatorname{Var}}(s_{ij})
= \frac{T}{(T-1)^3}\sum_{t=1}^{T}\left(w_{tij} - \bar w_{ij}\right)^2,
\qquad
w_{tij} = (x_{ti}-\bar x_i)(x_{tj}-\bar x_j)
$$

Note the mean subtracted is $\bar w_{ij} = T^{-1}\sum_t w_{tij}$, not the
unbiased covariance $s_{ij}$. The two differ by $T/(T-1)$, a 14% error on the
variance estimate at $T=8$ — precisely the sample size at which $\lambda$
matters most.

Both limits behave correctly, and the behavior is not quite the folklore:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/shrinkage-intensity-dark.svg">
  <img alt="Estimated shrinkage intensity against the number of residual observations, on a log x axis. The curve for independent errors stays near 0.9 at every sample size; the curve for correlated errors starts near 0.5 and falls toward zero as the sample grows." src="figures/shrinkage-intensity-light.svg">
</picture>

For **independent** errors $\lambda$ stays near one at *every* sample size —
the off-diagonals are noise and should be discarded however much data there
is. For **correlated** errors $\lambda$ falls toward zero as the correlations
become measurable. So a high $\lambda$ means "the off-diagonal structure
contributed nothing", which covers both the unidentifiable and the genuinely
absent case; `ReconciliationStudy.table()` prints it so that a MinT row which
has quietly become `wls_var` can be read as such.

On real hierarchical data $\lambda$ is usually small even on short windows,
because a parent's error and its children's errors are correlated
*structurally* — the parent is close to their sum — and structural
correlations are identifiable almost immediately. In the study below
$\lambda = 0.007$.

### 2.8 Why a projection improves accuracy at all

Coherence is a constraint, and constraints usually cost accuracy. Here they do
not, and it is worth being precise about why.

Write the base-forecast error as a component inside the coherent subspace and
a component orthogonal to it. The orthogonal component cannot be part of the
truth — the truth is coherent by construction, so it lies in
$\mathcal{S}$ — which means every unit of error pointing out of the subspace
is *known* to be error. Projecting removes it exactly, and leaves the
in-subspace component untouched. The reconciled forecast is therefore no worse
than the base forecast in expectation, and strictly better whenever the base
forecasts disagree with each other at all.

That is the mechanism, and the direction of information flow it implies is the
part that surprises people: a well-forecast aggregate corrects its noisy
children, *and* the children correct an aggregate that has drifted. Nothing in
the algebra privileges either level.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/reconciliation-accuracy-dark.svg">
  <img alt="Mean absolute error against base-forecast noise for three methods. The OLS-reconciled line sits below both the base forecasts and bottom-up aggregation at every noise level, and the gap widens as noise grows." src="figures/reconciliation-accuracy-light.svg">
</picture>

Averaged over 600 draws at each noise level on a small synthetic hierarchy, so
the gap is a property of the projection rather than of one lucky sample. Two
things to read off it: reconciliation beats the base forecasts at **every**
noise level, and the advantage grows with the noise — there is more
out-of-subspace error to remove. Bottom-up also beats the base forecasts here
and loses to OLS, because it discards the aggregate forecasts rather than
using them.

The measured out-of-sample version of this comparison, on a realistic
correlated fleet with all five methods, is §5.1. This figure isolates the
mechanism; that one reports what happens in practice.


---

## 3. Probabilistic reconciliation

### 3.1 Quantiles are not additive

The tempting shortcut is to reconcile the quantiles, because quantiles are
what a forecast is usually stored as. It is wrong, and it is wrong by a
specific and quantifiable amount.

For random variables $X_1,\dots,X_m$, the identity

$$
Q_\tau\!\left(\textstyle\sum_i X_i\right) = \sum_i Q_\tau(X_i)
$$

holds **if and only if** the $X_i$ are comonotonic — perfectly rank-dependent,
all reaching their own $\tau$-quantile in the same state of the world. Sites
in a fleet are positively dependent but nowhere near comonotonic, so summing
their quantiles produces a number that is too large at the upper tail, too
small at the lower, and corresponds to no joint distribution at all.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/quantile-additivity-dark.svg">
  <img alt="Fleet output quantiles from 50% to 99%. The sum of the sites' own quantiles lies well above the quantile of the summed draws, and a dashed line showing the summed draws after the sites are forced to peak together lies exactly on top of the summed-quantile curve." src="figures/quantile-additivity-light.svg">
</picture>

The dashed line is the proof rather than an illustration of it: re-coupling the
draws so the sites are comonotonic — sorting each site's draws independently —
reproduces the summed-quantile curve exactly. Adding quantiles *is* assuming
perfect dependence. On this fleet it overstates the p99 by 25%, and the
realized output exceeds the claimed p90 in 1.5% of hours instead of 10%.

The 22% this previously reported was the right order and the wrong number for
the configuration the figure is drawn at; both are now measured rather than
quoted. **The magnitude belongs to the fleet, not to the method.** A year of
CAISO renewables - six series rather than twelve, and far more correlated -
gives 14.1%. The shape is common to both: the overstatement peaks near p95 and
falls by roughly half by p99.9, because extreme fleet output requires the
components to peak together and so is closer to the perfect dependence that
summing assumes.

### 3.2 Reconciling draws

What *is* additive is a draw. If every site's output in a particular simulated
future is known, the zone's output in that future is their sum. So:

1. Generate an ensemble per series, by any method — the models need not agree,
   and typically do not.
2. Project each draw: $\tilde{\mathbf{y}}^{(k)} = P\,\hat{\mathbf{y}}^{(k)}$.
3. Treat the projected sample as the predictive distribution.

Quantiles taken afterwards are coherent *because* they came from a coherent
joint, rather than by having been forced to add up (Panagiotelis et al., 2023).
`reconcile_ensembles` does this in one matrix product over the whole
`(draws, periods, series)` array.

The draws must be **aligned**: draw $k$ at a site and draw $k$ at its zone must
describe the same weather. `FleetSimulation.base_ensembles` achieves this by
resampling whole historical error *vectors* — every series at one past period
— rather than sampling each series independently. Shuffling the draws
per series destroys exactly this dependence and narrows the aggregate
distribution by roughly $\sqrt{k}$;
`test_independent_resampling_would_understate_aggregate_spread` holds the
line.

---

## 4. Calibration

Sharpness is a property of the forecast alone and can be manufactured:
narrow the intervals and it improves. Calibration is a property of the
forecast *against the outcomes* and cannot be. A single aggregate score
rewards both at once, which is what you want for ranking models and exactly
what you do not want for diagnosing one.

### 4.1 The probability integral transform

If $F_t$ is the predictive distribution and $y_t \sim F_t$, then
$u_t = F_t(y_t)$ is uniform on $[0,1]$ — for any distribution shape, which is
what makes the PIT the most general calibration check available.

A finite ensemble makes $F_t$ a step function, so the raw PIT takes only
$m+1$ values and is *never* uniform however good the forecast is. The
randomized PIT fixes it:

$$
u_t = \frac{k_t + V_t\,(c_t+1)}{m+1},
\qquad V_t \sim U(0,1)
$$

where $k_t$ members fall strictly below $y_t$ and $c_t$ tie with it. **The
denominator is $m+1$, not $m$:** $m$ members cut the line into $m+1$
intervals, and the observation can land in any of them, including above every
member. Dividing by $m$ pushes that case past 1, where a histogram over
$[0,1]$ silently discards it — and an overconfident forecast then reads as
*biased low*, because only its upper outliers disappear. `pit_histogram`
raises rather than clipping, and `test_randomized_pit_stays_inside_the_unit_interval`
covers it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/pit-histograms-dark.svg">
  <img alt="Four PIT histograms in a two-by-two grid. The calibrated case is flat against the uniform reference line; the overconfident case is U-shaped with tall outer bars; the underconfident case is a central hump; the biased case slopes upward toward one." src="figures/pit-histograms-light.svg">
</picture>

The shape is the diagnosis:

| Shape | Meaning | Usual cause |
|---|---|---|
| Flat | calibrated | — |
| U | overconfident, intervals too narrow | fitting variance in-sample |
| Hump | underconfident, intervals too wide | inflated ensemble, or climatology used where a conditional forecast was needed |
| Sloped | biased, centered wrongly | a missing predictor with a trend |

`pit_shape` makes this quantitative. It gates on the chi-square test first —
with a few hundred cases, one interval missing nominal by three points is
routine noise, and a diagnostic that flags every forecast gets switched off —
then classifies by whichever standardized deviation is larger:

$$
z_{\text{loc}} = \frac{\bar u - 1/2}{\sqrt{1/12n}},
\qquad
z_{\text{disp}} = \frac{s_u^2 - 1/12}{\sqrt{1/180n}}
$$

the denominators following from the second and fourth central moments of the
uniform, $\mu_2 = 1/12$ and $\mu_4 = 1/80$.

### 4.2 Interval score

The proper score for an interval forecast at level $1-\alpha$ (Gneiting &
Raftery, 2007):

$$
S_\alpha(l,u;y) = (u-l) + \frac{2}{\alpha}(l-y)\mathbf{1}\{y<l\}
                        + \frac{2}{\alpha}(y-u)\mathbf{1}\{y>u\}
$$

Width plus a penalty for each miss, scaled so the expected score is minimized
by the true $\alpha/2$ and $1-\alpha/2$ quantiles — verified directly in
`test_interval_score_is_minimized_at_the_true_quantiles`. Being proper is what
makes it usable as an objective: unlike "coverage closest to nominal" it
cannot be optimized by widening.

### 4.3 CRPS decomposition

Hersbach (2000) splits ensemble CRPS exactly. Sort the ensemble per case into
$m+1$ intervals. For interval $i$ accumulate the width contributed when the
observation lies above it, $\bar\alpha_i$, and below it, $\bar\beta_i$. With
$g_i = \bar\alpha_i + \bar\beta_i$, observed frequency $o_i = \bar\beta_i/g_i$
and nominal $p_i = i/m$:

$$
\mathrm{Reli} = \sum_i g_i\,(o_i - p_i)^2,
\qquad
\mathrm{CRPS}_{\text{pot}} = \sum_i g_i\,o_i(1-o_i)
$$

$$
\mathrm{CRPS} = \mathrm{Reli} + \mathrm{CRPS}_{\text{pot}}
= \mathrm{Reli} - \mathrm{Resol} + \mathrm{Unc}
$$

where $\mathrm{Unc}$ is the CRPS of the climatological distribution of the
outcomes, computable as $\tfrac12\mathbb{E}|Y - Y'|$ for independent copies.
The two outer intervals are unbounded, so their widths are defined only
through the cases that fall outside the ensemble; when none do they contribute
nothing, which is why the decomposition needs a reasonable number of cases to
be stable.

`test_decomposition_sums_exactly_to_the_crps` checks the identity against an
independent CRPS implementation to a relative tolerance of $10^{-10}$, and
`test_uncertainty_equals_the_climatological_crps` confirms a climatological
forecast scores exactly zero resolution.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/crps-decomposition-dark.svg">
  <img alt="Horizontal stacked bars of CRPS for four forecasts, split into potential CRPS and reliability. The calibrated forecast is almost entirely potential CRPS; the biased forecast has a large reliability component and a negative skill score." src="figures/crps-decomposition-light.svg">
</picture>

Reading the three terms:

- **Reliability** is the part of the score caused purely by miscalibration. It
  is non-negative and it is *free to remove* — a post-hoc recalibration on
  held-out data recovers it without touching the model. A large value means
  the next hour is better spent on calibration than on features.
- **Resolution** is how much the forecast improves on climatology by varying
  with conditions. It is the only term that requires a better model.
- **Uncertainty** is a property of the data, not the forecast, so it is the
  denominator that makes skill comparable across sites: 4 MW of CRPS is
  excellent at a volatile site and poor at a steady one.

---

## 5. What the methods actually do

The experiment: a simulated three-zone fleet, twelve sites, nine wind and
three solar, 1,544 MW nameplate, 90 days hourly, spatially correlated resource
with a 120 km correlation length. Base forecasts are generated by perturbing
the *latent resource field* rather than the output, so the resulting errors
are correlated across sites, heteroscedastic through the power curve, and
exactly zero for solar at night. 70% of periods estimate the covariance, 30%
are scored. Reproduce with `firm.simulate.simulate_fleet` and
`firm.study.reconciliation_study`.

### 5.1 Point reconciliation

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/reconciliation-ladder-dark.svg">
  <img alt="Grouped bars of out-of-sample RMSE by hierarchy level for the base forecast and five reconciliation methods. MinT is lowest at every level; bottom-up is more than twice the base error at the top level and identical to it at the sites." src="figures/reconciliation-ladder-light.svg">
</picture>

Three things to take from this:

- **MinT wins at every level**, by 26% overall against the unreconciled base
  forecast. The shrinkage intensity was 0.007 — the correlations were easily
  identifiable on 1,512 observations, so this is MinT proper and not a
  disguised `wls_var`.
- **Bottom-up is 2.2× worse than the base forecast at the top** and exactly
  equal to it at the sites, which it must be: it never touches the leaves.
- **Structural weighting is worse than plain OLS at the top**, because its
  independence assumption is false here and it therefore mis-weights the
  aggregates it was supposed to protect.

### 5.2 Every method is right somewhere

Which method wins is not a universal fact. It depends on how much information
the aggregate models carry that the sites do not.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/reconciliation-regimes-dark.svg">
  <img alt="Skill against the base forecast for five reconciliation methods as the share of aggregate error that is idiosyncratic rises from 0.2 to 0.99. Bottom-up starts at minus 65 percent and rises steeply, crossing zero near 0.82 and finishing level with MinT." src="figures/reconciliation-regimes-light.svg">
</picture>

The x axis is the fraction of each aggregate's error variance that belongs to
the aggregate model itself rather than being inherited from its sites. At the
left the aggregate forecasts are the informative ones and discarding them
costs 65% of accuracy. Past about 0.82 they carry nothing the leaves do not,
and bottom-up stops being harmful; at 0.99 it is level with MinT and well
ahead of OLS. MinT dominates across the whole range, which is the theorem
doing its job, but the margin over bottom-up collapses to nothing at the right
edge.

### 5.3 MinT is not free

MinT estimates an $n\times n$ covariance, and that has a cost:

| Hierarchy | History | MinT best overall |
|---|---|---|
| 22 series, 3 zones × 4 sites | 60 days | 8 of 8 seeds |
| 8 series, 2 zones × 3 sites | 40 days | fewer than 6 of 8 seeds |

On the small hierarchy OLS — which estimates nothing at all — is competitive,
because the covariance estimate is noisier than the structure it is
correcting. `test_mint_needs_enough_data_to_earn_its_advantage` pins both
regimes. The practical reading is to run `reconciliation_study` on your own
fleet and window before choosing; anyone who says MinT is always best has not
tried it on a small one.

### 5.4 Probabilistic reconciliation

The same fleet, with 300-member aligned ensembles bootstrapped from the
training residuals. The base ensembles violate coherence by 39.4 MW on
average, which is the premise of the exercise.

```
method             CRPS   skill   cov80  width80       L3       L2       L1     leaf
------------------------------------------------------------------------------------
base             28.724       -   82.9%    204.7   41.675   36.965   22.052   14.203
bottom_up        42.428  -47.7%   76.5%    343.2   83.061   48.010   24.439   14.203
ols              26.332    8.3%   84.3%    205.3   40.373   31.489   20.468   12.997
wls_struct       29.269   -1.9%   80.9%    244.7   51.295   34.438   19.179   12.165
wls_var          27.908    2.8%   79.3%    227.6   48.014   34.424   17.858   11.336
mint_shrink      22.492   21.7%   87.8%    186.3   33.962   29.785   15.666   10.556
```

On this simulated fleet MinT improves CRPS at every level, by 22% overall, and
does it while *narrowing* the fleet-total interval from 205 MW to 186 MW —
sharper and more accurate at once.

**That result does not survive contact with a real fleet, and the direction
reverses.** Run the same study on a year of CAISO renewables - ten series, the
covariance estimated on a window nothing scored overlaps - and *no* method
improves CRPS at any level. The best available outcome is bottom-up losing
2.4%; MinT loses 3.6%. Reconciliation also moves dispersion *down* the
hierarchy there rather than narrowing the top: the fleet-total interval goes
from 63% coverage to as low as 38%, while the leaves go from 67% to 84%.

Which direction you get depends on whether the base ensemble is over- or
under-dispersed to begin with, and this fleet's is calibrated where an analog
ensemble's is not. The instruction that survives both is the one below:
**measure coverage at the level you will size from.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/sharpness-calibration-dark.svg">
  <img alt="Scatter of mean interval width against empirical coverage for the base forecast and five reconciliation methods, with a dashed vertical line at the nominal eighty percent. MinT sits lowest and to the right of the line; bottom-up is highest and furthest left." src="figures/sharpness-calibration-light.svg">
</picture>

**The caveat, which matters more than the headline.** Coverage is not uniform
across levels:

| Level | base coverage | MinT coverage | base width | MinT width |
|---|---|---|---|---|
| L3 (ISO) | 82.9% | 87.8% | 204.7 | 186.3 |
| L2 (zone) | 81.5% | 76.0% | 168.4 | 128.5 |
| L1 (plant) | 81.2% | 73.1% | 98.1 | 66.3 |
| sites | 78.5% | 74.9% | 52.7 | 42.9 |

Reconciliation sharpens the lower levels substantially — the plant interval
narrows by a third — and at those levels it sharpens past what the errors
justify, dropping coverage below nominal. The fleet total gets the opposite
treatment and ends up mildly conservative. Anything sizing a site-level
reserve from a reconciled interval should check its own coverage before
trusting the width, and `firm.calibration.calibration_report` is there for
exactly that.

---

## 6. Models

### 6.1 Climatology, the honest floor

The empirical distribution of output by hour of day, resampled. A model that
cannot beat it has demonstrated nothing. For solar it encodes the diurnal
envelope exactly — including hard zeros at night, which a Gaussian model will
violate.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/climatology-fan-dark.svg">
  <img alt="A quantile fan of solar generation by hour of day. The median rises to a midday peak, the p05 to p95 band widens around it, and every quantile is exactly zero before dawn and after dusk." src="figures/climatology-fan-light.svg">
</picture>

### 6.2 The analog ensemble

To forecast tomorrow at 14:00, find the historical occasions when the weather
forecast most resembled tomorrow's forecast for 14:00, and use what actually
happened then as the ensemble (Delle Monache et al., 2013). The distance is
weighted and computed over a trend window,

$$
d_{t,t'}^2 = \sum_{v} \frac{w_v}{\sigma_v^2}
             \sum_{j=-h}^{h}\big(f_{v,\,t+j} - a_{v,\,t'+j}\big)^2
$$

so a forecast that matches at the target hour but arrives on the opposite
trend is not selected. Widening the window from zero to two hours improves
held-out CRPS measurably — `test_trend_window_distinguishes_rising_from_falling`.

What makes it work is what the members inherit:

- **Physical possibility, by construction.** Every member is an observation,
  so none is negative, none exceeds nameplate, and none puts a solar site at
  40 MW at midnight.
- **Conditional spread, for free.** On a steep part of the power curve the
  analogs disagree violently; on the rated plateau they agree.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/analog-ensemble-dark.svg">
  <img alt="Upper panel: an analog ensemble fan around observed wind generation over ninety-six held-out hours. Lower panel: interval width against median forecast, showing an inverted U that peaks in the middle of the power curve and falls at both ends." src="figures/analog-ensemble-light.svg">
</picture>

The lower panel is the heteroscedasticity, measured rather than asserted: the
p05–p95 width peaks around 65 MW of output — the steep middle of the curve —
and collapses at both ends, where a 1 m/s speed error produces no power error
at all. A parametric model must be given predictors to learn this shape. The
analogs get it from physics.

**The weakness is structural and should be stated plainly.** The method cannot
forecast an event with no historical precedent. A record ramp has no analogs,
so the ensemble is drawn from the next-most-extreme days and is too narrow
exactly when it matters. The analog ensemble is excellent interpolation and no
extrapolation; blending a fitted generalized Pareto tail
(`filt.evt`) is the standard remedy.

### 6.3 Physical grounding

Renewable output has structure a generic forecaster does not know:

- **Solar** is bounded by clear-sky irradiance; clipping at inverter rating
  makes the upper tail degenerate. The useful target is the clear-sky index
  $k_t = \mathrm{GHI}_t / \mathrm{GHI}^{\text{clear}}_t$, which is closer to
  stationary than the raw series, and the multiplicative separation is what
  makes night-time error variance exactly zero rather than merely small.
- **Wind** follows a power curve that is steep in mid-range speed and flat
  outside it, so speed error maps non-linearly to power error — largest
  exactly where the curve is steepest, and zero beyond cut-out where the
  turbine is off regardless.
- **Both** are spatially correlated at scales of tens to hundreds of
  kilometers, which is why hierarchical structure helps at all and why site
  errors do not cancel as fast as independence would suggest.

---

## Bibliography

1. Hyndman, R. J., Ahmed, R. A., Athanasopoulos, G., & Shang, H. L. (2011). Optimal combination forecasts for hierarchical time series. *Computational Statistics & Data Analysis*, 55(9), 2579–2589.
2. Wickramasuriya, S. L., Athanasopoulos, G., & Hyndman, R. J. (2019). Optimal forecast reconciliation for hierarchical and grouped time series through trace minimization. *Journal of the American Statistical Association*, 114(526), 804–819.
3. Panagiotelis, A., Gamakumara, P., Athanasopoulos, G., & Hyndman, R. J. (2023). Probabilistic forecast reconciliation: properties, evaluation and score optimisation. *European Journal of Operational Research*, 306(2), 693–706.
4. Schäfer, J., & Strimmer, K. (2005). A shrinkage approach to large-scale covariance matrix estimation and implications for functional genomics. *Statistical Applications in Genetics and Molecular Biology*, 4(1), Article 32.
5. Hersbach, H. (2000). Decomposition of the continuous ranked probability score for ensemble prediction systems. *Weather and Forecasting*, 15(5), 559–570.
6. Gneiting, T., Balabdaoui, F., & Raftery, A. E. (2007). Probabilistic forecasts, calibration and sharpness. *Journal of the Royal Statistical Society B*, 69(2), 243–268.
7. Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378.
8. Delle Monache, L., Eckel, F. A., Rife, D. L., Nagarajan, B., & Searight, K. (2013). Probabilistic weather prediction with an analog ensemble. *Monthly Weather Review*, 141(10), 3498–3516.
9. Alessandrini, S., Delle Monache, L., Sperati, S., & Nissen, J. N. (2015). A novel application of an analog ensemble for short-term wind power forecasting. *Renewable Energy*, 76, 768–781.
10. Draxl, C., Clifton, A., Hodge, B.-M., & McCaa, J. (2015). The Wind Integration National Dataset (WIND) Toolkit. *Applied Energy*, 151, 355–366.
11. Sengupta, M., Xie, Y., Lopez, A., Habte, A., Maclaurin, G., & Shelby, J. (2018). The National Solar Radiation Data Base (NSRDB). *Renewable and Sustainable Energy Reviews*, 89, 51–60.
12. Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.), chapter 11.
