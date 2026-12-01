"""Forecast reconciliation.

``bottom_up`` is the trivially coherent option. ``ols_reconcile`` is the
projection that minimizes adjustment under equal weights; MinT with a shrunk
covariance is the v0.2 target.
"""

from __future__ import annotations

import numpy as np
from filt import backend as bk


def bottom_up(S: np.ndarray, leaf_forecasts: np.ndarray) -> np.ndarray:
    """Aggregate leaf forecasts upward. Coherent by construction."""
    return S @ np.asarray(leaf_forecasts, dtype=float)


def ols_reconcile(S: np.ndarray, base_forecasts: np.ndarray) -> np.ndarray:
    """Project incoherent base forecasts onto the coherent subspace.

    ``base_forecasts`` is ordered like ``Hierarchy.names``. Returns the
    reconciled vector in the same order.

    The projection is three dense products and a pseudo-inverse, so it runs on
    the active ``filt`` backend - a real ISO hierarchy (thousands of sites) is
    exactly the BLAS-3 shape where a threaded or GPU backend pays off. Results
    come back as NumPy regardless of where the work happened.
    """
    S_np = np.asarray(S, dtype=float)
    y_np = np.asarray(base_forecasts, dtype=float)
    if y_np.shape[0] != S_np.shape[0]:
        raise ValueError(f"expected {S_np.shape[0]} base forecasts, got {y_np.shape[0]}")
    xp = bk.current()
    Sx, yx = xp.asarray(S_np), xp.asarray(y_np)
    St = Sx.T if hasattr(Sx, "T") else Sx
    gram_inv = xp.pinv(xp.matmul(St, Sx))
    proj = xp.matmul(xp.matmul(Sx, gram_inv), St)
    return np.asarray(bk.to_numpy(xp.matmul(proj, yx)), dtype=float)


def mint_reconcile(S, base_forecasts, residual_cov):  # pragma: no cover - v0.2
    raise NotImplementedError("MinT with shrinkage lands in v0.2; see docs/ROADMAP.md")
