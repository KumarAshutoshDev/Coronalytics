"""Quasi-Periodic Pulsation (QPP) detection via Lomb-Scargle periodogram.

Searches for periodic oscillations in HXR count rate during flare bursts
in the 2–300 s period range.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd


def load_czt_event_counts(event_path: Any) -> pd.Series:
    """Load CZT count-rate series from a HEL1OS event file."""
    if event_path is None:
        return pd.Series(dtype=float)
    p = Path(str(event_path))
    if not p.exists():
        return pd.Series(dtype=float)
    try:
        df = pd.read_csv(p, comment="#")
        time_col = next(
            (c for c in df.columns if "time" in c.lower() or "utc" in c.lower()), None
        )
        count_col = next(
            (c for c in df.columns if any(k in c.lower() for k in ("count", "rate", "cts"))), None
        )
        if count_col is None and len(df.columns) >= 2:
            time_col = df.columns[0]
            count_col = df.columns[1]
        if count_col is None:
            return pd.Series(dtype=float)
        series = pd.to_numeric(df[count_col], errors="coerce").fillna(0.0)
        if time_col:
            series.index = pd.to_datetime(df[time_col], errors="coerce")
        return series
    except Exception:
        return pd.Series(dtype=float)


def detect_qpp(
    counts: pd.Series,
    time_index: pd.DatetimeIndex,
    period_min_s: float = 2.0,
    period_max_s: float = 300.0,
    fap_threshold: float = 0.01,
) -> Dict[str, Any]:
    """Detect QPPs using the Lomb-Scargle periodogram.

    Parameters
    ----------
    counts : pd.Series
        Background-subtracted count-rate time series.
    time_index : pd.DatetimeIndex
        Time axis.
    period_min_s, period_max_s : float
        Period search range in seconds.
    fap_threshold : float
        False-alarm probability threshold for significance.

    Returns
    -------
    dict with keys: period_s, fap, is_significant, power_spectrum (optional)
    """
    try:
        from astropy.timeseries import LombScargle
    except ImportError:
        return {"period_s": 0.0, "fap": 1.0, "is_significant": False}

    if len(counts) < 10:
        return {"period_s": 0.0, "fap": 1.0, "is_significant": False}

    # Convert times to seconds from start
    try:
        t = (time_index - time_index[0]).total_seconds().values
    except Exception:
        t = np.arange(len(counts), dtype=float)

    y = pd.to_numeric(counts, errors="coerce").fillna(0.0).values

    # Subtract mean (detrend)
    y = y - np.mean(y)

    # Frequency grid
    dt = np.median(np.diff(t)) if len(t) > 1 else 60.0
    if dt <= 0:
        dt = 60.0
    freq_max = 1.0 / max(period_min_s, dt * 2)
    freq_min = 1.0 / period_max_s
    if freq_min >= freq_max:
        return {"period_s": 0.0, "fap": 1.0, "is_significant": False}

    frequency = np.linspace(freq_min, freq_max, 1000)

    try:
        ls = LombScargle(t, y)
        power = ls.power(frequency)
        peak_freq = float(frequency[np.argmax(power)])
        period_s = 1.0 / peak_freq if peak_freq > 0 else 0.0
        fap = float(ls.false_alarm_probability(power.max(), method="baluev"))
        is_significant = fap < fap_threshold and period_min_s <= period_s <= period_max_s
        return {
            "period_s": period_s,
            "fap": fap,
            "is_significant": is_significant,
        }
    except Exception:
        return {"period_s": 0.0, "fap": 1.0, "is_significant": False}
