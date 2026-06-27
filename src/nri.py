"""Neupert Residual Index (NRI).

NRI(t) = F_HXR(t) - k * dF_SXR/dt(t)

k is fit via least-squares on the rise phase so that NRI is near-zero
during purely thermal emission and spikes positive during non-thermal
(Neupert-violating) hard X-ray bursts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _fit_k(hxr: pd.Series, dsxr_dt: pd.Series) -> float:
    """Fit coupling constant k via OLS on non-NaN aligned pairs."""
    h = pd.to_numeric(hxr, errors="coerce")
    d = pd.to_numeric(dsxr_dt, errors="coerce")
    mask = h.notna() & d.notna() & (d > 0)
    if mask.sum() < 3:
        return 1.0
    h_v = h[mask].values
    d_v = d[mask].values
    # k = sum(h*d) / sum(d*d)
    denom = float(np.dot(d_v, d_v))
    if denom == 0:
        return 1.0
    return float(np.dot(h_v, d_v) / denom)


def compute_nri(
    hxr: pd.Series,
    sxr: pd.Series,
    *,
    input_kind: str = "flux",
    quiet_mask: pd.Series | None = None,
) -> tuple[pd.Series, float]:
    """Return (NRI series, k)."""
    h = pd.to_numeric(hxr, errors="coerce").fillna(0.0)
    s = pd.to_numeric(sxr, errors="coerce").ffill().fillna(0.0)

    dsxr_dt = s.diff(1).fillna(0.0)

    k = _fit_k(h, dsxr_dt)
    nri = h - k * dsxr_dt
    return nri, k


def quiet_sun_sigma(
    nri: pd.Series,
    sxr: pd.Series,
    *,
    input_kind: str = "flux",
    quiet_mask: pd.Series | None = None,
) -> float:
    """Estimate quiet-Sun 1-sigma of NRI for normalisation."""
    n = pd.to_numeric(nri, errors="coerce")
    if quiet_mask is not None:
        quiet_nri = n[quiet_mask].dropna()
    else:
        s = pd.to_numeric(sxr, errors="coerce")
        if input_kind == "flux":
            q_mask = s <= s.quantile(0.2)
        else:
            q_mask = s <= s.quantile(0.2)
        quiet_nri = n[q_mask].dropna()

    if quiet_nri.empty or len(quiet_nri) < 3:
        quiet_nri = n.dropna().iloc[: max(3, len(n) // 5)]

    sigma = float(quiet_nri.std(ddof=0))
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = float(n.abs().median()) or 1.0
    return sigma
