"""Flare Anticipation Index (FAI).

FAI(t) = 0.3*g(t) + 0.3*p(t) + 0.2*d(t) + 0.2*s(t)

where:
  g  = normalised gradient of SXR flux (or counts)
  p  = normalised peak proxy (rolling max)
  d  = derivative sign enhancement
  s  = spectral hardness proxy (sxr_a / sxr_b ratio, or 0.08 constant for proxy)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_norm(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    lo, hi = s.quantile(0.01), s.quantile(0.99)
    if hi <= lo:
        return pd.Series(0.0, index=s.index)
    return ((s - lo) / (hi - lo)).clip(0.0, 1.0)


def compute_fai(
    sxr: pd.Series,
    *,
    input_kind: str = "flux",
    quiet_mask: pd.Series | None = None,
    threshold: float = 1e-6,
    sxr_a: pd.Series | None = None,
) -> pd.Series:
    """Return FAI time series in [0, 1]."""
    s = pd.to_numeric(sxr, errors="coerce").ffill().fillna(0.0)

    # g: 1-minute gradient, normalised
    grad = s.diff(1).fillna(0.0)
    g = _safe_norm(grad.clip(lower=0))

    # p: rolling 5-min peak proxy
    peak = s.rolling(5, min_periods=1).max()
    p = _safe_norm(peak)

    # d: second derivative (acceleration)
    d = _safe_norm(grad.diff(1).fillna(0.0).clip(lower=0))

    # s: spectral hardness
    if sxr_a is not None:
        ratio = (pd.to_numeric(sxr_a, errors="coerce") / s.replace(0, np.nan)).fillna(0.08)
        spec = _safe_norm(ratio)
    else:
        # constant spectral proxy for GOES-like data
        spec = pd.Series(0.08, index=s.index)

    fai = 0.3 * g + 0.3 * p + 0.2 * d + 0.2 * spec
    return fai.clip(0.0, 1.0)
