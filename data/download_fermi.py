"""Fermi GBM data downloader and synthetic HXR proxy generator.

For offline / hackathon use, ``synthetic_hxr_from_goes`` generates a
plausible hard X-ray proxy from GOES SXR channels by differentiating
the SXR-A channel and adding impulsive noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def synthetic_hxr_from_goes(
    sxr_a: pd.Series,
    sxr_b: pd.Series,
    k: float = 0.35,
    noise_level: float = 0.02,
    seed: int = 42,
) -> pd.Series:
    """Generate a synthetic HXR proxy from GOES SXR channels.

    HXR ≈ A + k * d(SXR_B)/dt  +  noise

    This is NOT real Fermi data; it is a clearly labelled proxy used
    when no Aditya-L1 HEL1OS or Fermi GBM data are available.
    """
    a = pd.to_numeric(sxr_a, errors="coerce").fillna(0.0)
    b = pd.to_numeric(sxr_b, errors="coerce").fillna(0.0)

    db_dt = b.diff(1).fillna(0.0)
    rng = np.random.default_rng(seed)
    noise = noise_level * rng.standard_normal(len(a))

    proxy = (a + k * db_dt + noise).clip(lower=0.0)
    proxy.name = "hxr_proxy_synthetic"
    return proxy
