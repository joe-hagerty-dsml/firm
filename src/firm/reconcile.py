"""Forecast reconciliation.

Every linear reconciliation method has the same shape,

.. math:: \\tilde{\\mathbf{y}} = S G \\hat{\\mathbf{y}}

and differs only in :math:`G`. The output is coherent by construction for any
:math:`G`, so coherence is not what distinguishes the methods - accuracy is.

The methods here form the standard ladder, in increasing order of what each is
willing to assume about the base-forecast errors:

=================  =========================================================
``bottom_up``      ignore the aggregate forecasts entirely
``ols``            weight every series equally
``wls_struct``     weight by how many leaves each series aggregates
``wls_var``        weight by each series' own error variance
``mint_shrink``    use the full error covariance, shrunk toward its diagonal
=================  =========================================================

MinT is the one with a theorem attached: among all :math:`G` producing
unbiased coherent forecasts, it minimizes the trace of the reconciled error
covariance (Wickramasuriya, Athanasopoulos & Hyndman, 2019). The catch is that
it needs :math:`W`, and estimating an :math:`n \\times n` covariance from a
short residual history is exactly the problem shrinkage exists to solve.
"""

from __future__ import annotations

import numpy as np
from filt import backend as bk

__all__ = [
    "bottom_up",
    "ols_reconcile",
    "wls_struct_reconcile",
    "wls_var_reconcile",
    "mint_reconcile",
    "reconcile",
    "shrink_covariance",
    "reconciliation_matrix",
    "projection_matrix",
    "is_coherent",
    "reconcile_paths",
]

METHODS = ("bottom_up", "ols", "wls_struct", "wls_var", "mint_shrink")


def bottom_up(S: np.ndarray, leaf_forecasts: np.ndarray) -> np.ndarray:
    """Aggregate leaf forecasts upward. Coherent by construction.

    Unbiased if the leaf forecasts are, but it discards the aggregate
    forecasts entirely - and aggregates are usually *easier* to forecast,
    because idiosyncratic site noise cancels when it is summed.
    """
    return np.asarray(S, dtype=float) @ np.asarray(leaf_forecasts, dtype=float)


def reconciliation_matrix(S: np.ndarray, W: np.ndarray | None = None) -> np.ndarray:
    """The matrix :math:`G` for a given weighting.

    .. math:: G = (S^\\top W^{-1} S)^{-1} S^\\top W^{-1}

    with :math:`W = I` recovering ordinary least squares. Returning :math:`G`
    rather than only the reconciled vector matters in practice: :math:`G` does
    not depend on the forecasts, so it is computed once and reused every
    period, which is the difference between a reconciliation that runs in
    production and one that does not.
    """
    S = np.asarray(S, dtype=float)
    n, _ = S.shape
    if W is None:
        W_inv = np.eye(n)
    else:
        W = np.asarray(W, dtype=float)
        if W.shape != (n, n):
            raise ValueError(f"W must be ({n}, {n}) to match S, got {W.shape}")
        W_inv = np.linalg.pinv(W)

    xp = bk.current()
    Sx, Wx = xp.asarray(S), xp.asarray(W_inv)
    St = Sx.T if hasattr(Sx, "T") else Sx
    gram = xp.matmul(xp.matmul(St, Wx), Sx)
    G = xp.matmul(xp.matmul(xp.pinv(gram), St), Wx)
    return np.asarray(bk.to_numpy(G), dtype=float)


def projection_matrix(
    S: np.ndarray,
    *,
    method: str = "mint_shrink",
    residuals: np.ndarray | None = None,
) -> np.ndarray:
    """The matrix :math:`P = SG` that maps base forecasts to reconciled ones.

    This is the object to compute once and keep. It depends only on the
    structure and on the error covariance, not on the forecasts, so a whole
    backtest - every period, every horizon - is one matrix product:

    >>> import numpy as np
    >>> S = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    >>> P = projection_matrix(S, method="ols")
    >>> base = np.array([[10.0, 4.0, 5.0], [12.0, 5.0, 6.0]])   # (periods, series)
    >>> reconciled = base @ P.T
    >>> np.allclose(reconciled[:, 0], reconciled[:, 1:].sum(axis=1))
    True

    The alternative - calling :func:`reconcile` inside a loop over periods -
    recomputes a pseudo-inverse every iteration and is two orders of magnitude
    slower on a year of hourly data, for an identical answer.

    :math:`P` is an oblique projection: :math:`P^2 = P`, and :math:`PS = S`,
    so reconciling an already-coherent vector leaves it unchanged. Both
    properties are asserted in the test suite, because they are what
    "reconciliation" means and a sign error in :math:`G` breaks them while
    leaving the output looking plausible.
    """
    S = np.asarray(S, dtype=float)
    if method == "bottom_up":
        # G selects the leaf block; the aggregates are then re-derived from it.
        n, m = S.shape
        G = np.hstack([np.zeros((m, n - m)), np.eye(m)])
        return S @ G
    if method == "ols":
        W: np.ndarray | None = None
    elif method == "wls_struct":
        W = np.diag(S.sum(axis=1))
    elif method in ("wls_var", "mint_shrink"):
        if residuals is None:
            raise ValueError(f"method {method!r} needs in-sample residuals")
        if method == "wls_var":
            var = np.asarray(residuals, dtype=float).var(axis=0, ddof=1)
            W = np.diag(np.maximum(var, 1e-12))
        else:
            W, _ = shrink_covariance(residuals)
    else:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    return S @ reconciliation_matrix(S, W)


def _project(S: np.ndarray, base: np.ndarray, W: np.ndarray | None) -> np.ndarray:
    S = np.asarray(S, dtype=float)
    y = np.asarray(base, dtype=float)
    if y.shape[0] != S.shape[0]:
        raise ValueError(f"expected {S.shape[0]} base forecasts, got {y.shape[0]}")
    return S @ (reconciliation_matrix(S, W) @ y)


def ols_reconcile(S: np.ndarray, base_forecasts: np.ndarray) -> np.ndarray:
    """Orthogonal projection onto the coherent subspace.

    The coherent forecast closest to the base forecasts in Euclidean distance.
    Weighting every series equally is rarely right - a 400 MW zone and a 2 MW
    site do not have comparable error variances - but it assumes nothing and
    needs no residual history, which makes it the correct starting point.
    """
    return _project(S, base_forecasts, None)


def wls_struct_reconcile(S: np.ndarray, base_forecasts: np.ndarray) -> np.ndarray:
    """Weight each series by the number of leaves beneath it.

    A proxy for error variance needing no residuals at all: if leaf errors were
    independent with equal variance, a series aggregating :math:`k` of them
    would have variance :math:`k`. That assumption is wrong - renewable output
    is spatially correlated, so aggregate variance grows faster than :math:`k`
    - but it is wrong in a known direction and costs nothing to apply.
    """
    S = np.asarray(S, dtype=float)
    return _project(S, base_forecasts, np.diag(S.sum(axis=1)))


def wls_var_reconcile(
    S: np.ndarray, base_forecasts: np.ndarray, residuals: np.ndarray
) -> np.ndarray:
    """Weight by each series' own in-sample error variance.

    Uses the diagonal of the residual covariance and discards the off-diagonal.
    That throws away real information - sites in one weather system err
    together - but a diagonal is estimable from a short history where a full
    covariance is not.
    """
    var = np.maximum(np.asarray(residuals, dtype=float).var(axis=0, ddof=1), 1e-12)
    return _project(S, base_forecasts, np.diag(var))


def shrink_covariance(residuals: np.ndarray) -> tuple[np.ndarray, float]:
    """Covariance shrunk toward its diagonal, Schafer-Strimmer style.

    With :math:`n` series and :math:`T` residual observations, the sample
    covariance estimates :math:`n(n+1)/2` parameters from :math:`nT` numbers.
    For a hierarchy of any size and a season of history it is ill-conditioned
    or singular, and inverting it - which MinT does - amplifies the noise
    rather than the signal.

    Shrinking toward the diagonal trades a little bias for a large variance
    reduction:

    .. math:: W = \\lambda\\,\\mathrm{diag}(\\hat\\Sigma) + (1-\\lambda)\\hat\\Sigma

    The intensity :math:`\\lambda` is estimated, not chosen: the ratio of the
    total estimation variance of the off-diagonal entries to their total
    squared magnitude, clipped to :math:`[0, 1]`,

    .. math::

        \\hat\\lambda = \\frac{\\sum_{i \\ne j} \\widehat{\\mathrm{Var}}(s_{ij})}
                              {\\sum_{i \\ne j} s_{ij}^2}

    which has the behavior you want in both limits. Off-diagonals that are
    large relative to their own sampling error survive, and :math:`\\lambda`
    goes to zero. Off-diagonals that are indistinguishable from noise are
    discarded, and :math:`\\lambda` goes to one - note that this happens both
    when the sample is too short to measure a real correlation *and* when the
    correlation is genuinely absent, which are the two cases where keeping the
    sample estimate would hurt.

    Returns ``(W, lambda)``, because the intensity is a diagnostic in its own
    right: 0.95 says the off-diagonal structure contributed nothing, so MinT
    has quietly become weighting by variance and should be reported as such.
    """
    R = np.asarray(residuals, dtype=float)
    if R.ndim != 2:
        raise ValueError("residuals must be (n_observations, n_series)")
    T, n = R.shape
    if T < 3:
        raise ValueError("shrinkage needs at least three residual observations")

    centered = R - R.mean(axis=0, keepdims=True)
    sample = centered.T @ centered / (T - 1)
    target = np.diag(np.diag(sample))

    # Estimation variance of each entry, from the per-observation products
    # w_t = (x_ti - xbar_i)(x_tj - xbar_j). The mean subtracted here is the
    # mean of those products, 1/T, not the unbiased covariance 1/(T-1) - the
    # two differ by a factor T/(T-1), which is a 14% error on the variance
    # estimate at T = 8, exactly the sample size where lambda matters most.
    w_bar = centered.T @ centered / T
    var_terms = np.zeros_like(sample)
    for t in range(T):
        outer = np.outer(centered[t], centered[t])
        var_terms += (outer - w_bar) ** 2
    var_terms *= T / ((T - 1) ** 3)

    off = ~np.eye(n, dtype=bool)
    denom = float((sample[off] ** 2).sum())
    lam = 1.0 if denom <= 0 else float(np.clip(var_terms[off].sum() / denom, 0.0, 1.0))

    W = lam * target + (1.0 - lam) * sample
    W = W + np.eye(n) * 1e-10 * max(float(np.trace(W)) / n, 1e-12)
    return W, lam


def mint_reconcile(S: np.ndarray, base_forecasts: np.ndarray, residuals: np.ndarray) -> np.ndarray:
    """Minimum trace reconciliation with a shrunk covariance.

    Needs in-sample base-forecast residuals, one column per series in
    ``Hierarchy.names`` order - and needs them to be the residuals of *the
    same models* that produced the forecasts being reconciled. That assumption
    is the one most easily broken in practice, usually by refitting the models
    and reusing an older residual matrix.
    """
    W, _ = shrink_covariance(residuals)
    return _project(S, base_forecasts, W)


def reconcile(
    S: np.ndarray,
    base_forecasts: np.ndarray,
    *,
    method: str = "mint_shrink",
    residuals: np.ndarray | None = None,
) -> np.ndarray:
    """One entry point for the whole ladder.

    Methods needing residuals raise when they are absent rather than silently
    degrading to one that does not: a result labeled MinT that was quietly
    computed by OLS is worse than an error, because it will be reported as
    MinT.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    S = np.asarray(S, dtype=float)

    if method == "bottom_up":
        m = S.shape[1]
        return bottom_up(S, np.asarray(base_forecasts, dtype=float)[-m:])
    if method == "ols":
        return ols_reconcile(S, base_forecasts)
    if method == "wls_struct":
        return wls_struct_reconcile(S, base_forecasts)
    if residuals is None:
        raise ValueError(
            f"method {method!r} needs in-sample residuals; pass residuals= or choose "
            "'ols' or 'wls_struct', which do not need them"
        )
    if method == "wls_var":
        return wls_var_reconcile(S, base_forecasts, residuals)
    return mint_reconcile(S, base_forecasts, residuals)


def is_coherent(S: np.ndarray, y: np.ndarray, tol: float = 1e-8) -> bool:
    """Whether a vector lies in the column space of ``S``.

    Checks the residual of the orthogonal projection rather than comparing
    level by level, so it also works for grouped structures where one series
    sits under several parents.
    """
    S = np.asarray(S, dtype=float)
    y = np.asarray(y, dtype=float)
    projected = S @ np.linalg.pinv(S) @ y
    scale = max(float(np.abs(y).max()), 1.0)
    return bool(np.abs(projected - y).max() / scale < tol)


def reconcile_paths(
    S: np.ndarray,
    paths: np.ndarray,
    *,
    method: str = "mint_shrink",
    residuals: np.ndarray | None = None,
) -> np.ndarray:
    """Reconcile an ensemble of sample paths, not summary quantiles.

    **Quantiles are not additive.** The 90th percentile of a zone is not the
    sum of the 90th percentiles of its sites, because the sites do not all
    reach their own 90th percentile at the same time. Reconciling quantiles
    directly produces numbers that are coherent in appearance and correspond
    to no joint distribution at all.

    The defensible construction is to project each *draw* onto the coherent
    subspace and treat the projected sample as the predictive distribution.
    Quantiles taken from it afterwards are coherent because they come from a
    coherent joint.

    ``paths`` is ``(n_draws, n_series)``, ordered like ``Hierarchy.names``.
    """
    paths = np.asarray(paths, dtype=float)
    if paths.ndim != 2:
        raise ValueError("paths must be (n_draws, n_series)")
    S = np.asarray(S, dtype=float)
    if paths.shape[1] != S.shape[0]:
        raise ValueError(f"expected {S.shape[0]} series per draw, got {paths.shape[1]}")

    # The projection does not depend on the data, so the whole ensemble is one
    # matrix product rather than a loop over draws.
    return paths @ projection_matrix(S, method=method, residuals=residuals).T
