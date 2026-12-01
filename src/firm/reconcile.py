"""Forecast reconciliation.

``bottom_up`` is the trivially coherent option. ``ols_reconcile`` is the
projection that minimizes adjustment under equal weights; MinT with a shrunk
covariance is the v0.2 target.
"""

from __future__ import annotations

import numpy as np


def bottom_up(S: np.ndarray, leaf_forecasts: np.ndarray) -> np.ndarray:
    """Aggregate leaf forecasts upward. Coherent by construction."""
    return S @ np.asarray(leaf_forecasts, dtype=float)


def ols_reconcile(S: np.ndarray, base_forecasts: np.ndarray) -> np.ndarray:
    """Project incoherent base forecasts onto the coherent subspace.

    ``base_forecasts`` is ordered like ``Hierarchy.names``. Returns the
    reconciled vector in the same order.
    """
    S = np.asarray(S, dtype=float)
    y = np.asarray(base_forecasts, dtype=float)
    if y.shape[0] != S.shape[0]:
        raise ValueError(f"expected {S.shape[0]} base forecasts, got {y.shape[0]}")
    P = S @ np.linalg.pinv(S.T @ S) @ S.T
    return P @ y


def mint_reconcile(S, base_forecasts, residual_cov):  # pragma: no cover - v0.2
    raise NotImplementedError("MinT with shrinkage lands in v0.2; see docs/ROADMAP.md")
