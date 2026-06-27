"""Independent per-instrument event characterisation.

SoLEXS  → thermal rise/decay profile (FAI-based, no HEL1OS)
HEL1OS  → impulsive burst detection (NRI-based, no SoLEXS)
Fusion  → Neupert-timing cross-match within tolerance window
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd


def _counts_series(df: pd.DataFrame) -> pd.Series:
    """Extract the primary count-rate column from a DataFrame.

    Real Aditya-L1 columns (confirmed):
      SoLEXS .lc.gz  → 'counts'   (after our loader renames it)
      HEL1OS CZT     → 'ctr'      (from CTR column in FITS)
    """
    # Priority: exact matches for real data first
    for col in ("counts", "ctr", "CTR", "COUNTS"):
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
            s.index = df.index
            return s
    # Generic fallback
    for col in df.columns:
        if any(k in col.lower() for k in ("count", "rate", "flux", "cts")):
            s = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
            s.index = df.index
            return s
    numeric = df.select_dtypes(include=[np.number])
    if numeric.empty:
        return pd.Series(dtype=float)
    s = pd.to_numeric(numeric.iloc[:, 0], errors="coerce").fillna(0.0)
    s.index = df.index
    return s


def _gti_mask(series: pd.Series, gti_df: Optional[pd.DataFrame]) -> pd.Series:
    """Return boolean mask True inside Good Time Intervals."""
    if gti_df is None:
        return pd.Series(True, index=series.index)
    try:
        starts = pd.to_datetime(gti_df.iloc[:, 0], errors="coerce")
        stops = pd.to_datetime(gti_df.iloc[:, 1], errors="coerce")
        mask = pd.Series(False, index=series.index)
        for s, e in zip(starts, stops):
            mask |= (series.index >= s) & (series.index <= e)
        return mask
    except Exception:
        return pd.Series(True, index=series.index)


def characterize_solexs(
    sdd1: pd.DataFrame,
    sdd2: pd.DataFrame,
    sdd1_gti: Optional[pd.DataFrame],
    sdd2_gti: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """Independent SoLEXS event characterisation — thermal rise/decay profile."""
    c1 = _counts_series(sdd1)
    c2 = _counts_series(sdd2)

    # Combine SDD1 + SDD2
    if len(c1) > 0 and len(c2) > 0:
        combined = (c1.values[: len(c2)] + c2.values[: len(c1)]) / 2.0
        idx = c1.index[: min(len(c1), len(c2))]
        series = pd.Series(combined, index=idx)
    elif len(c1) > 0:
        series = c1
    elif len(c2) > 0:
        series = c2
    else:
        return pd.DataFrame()

    gti = _gti_mask(series, sdd1_gti)
    series = series[gti]
    if series.empty:
        return pd.DataFrame()

    bg = float(series.quantile(0.1))
    threshold = bg + 3.0 * max(float(series.std()), 1e-9)

    events = []
    in_event = False
    start_i = 0
    for i, (ts, val) in enumerate(series.items()):
        if val > threshold and not in_event:
            in_event = True
            start_i = i
        elif val <= threshold and in_event:
            seg = series.iloc[start_i:i]
            if len(seg) < 2:
                in_event = False
                continue

            peak_ts = seg.idxmax()
            peak_val = float(seg.max())

            # Rise time: start to peak (seconds)
            rise = (pd.Timestamp(peak_ts) - pd.Timestamp(seg.index[0])).total_seconds()
            # Decay tau: time for flux to fall to 1/e of (peak - bg)
            post = seg.loc[peak_ts:]
            e_level = bg + (peak_val - bg) / np.e
            below = post[post <= e_level]
            decay_tau = (
                (pd.Timestamp(below.index[0]) - pd.Timestamp(peak_ts)).total_seconds()
                if not below.empty
                else float(len(post))
            )

            events.append({
                "start": seg.index[0],
                "peak": peak_ts,
                "end": seg.index[-1],
                "peak_counts": peak_val,
                "rise_time_s": max(rise, 0.0),
                "decay_tau_s": max(decay_tau, 0.0),
                "source": "SoLEXS",
            })
            in_event = False

    if not events:
        return pd.DataFrame()
    return pd.DataFrame(events)


def characterize_hel1os(
    cdte: pd.DataFrame,
    czt: pd.DataFrame,
    cdte_gti: Optional[pd.DataFrame],
    czt_gti: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """Independent HEL1OS event characterisation — impulsive burst detection."""
    c_cdte = _counts_series(cdte)
    c_czt = _counts_series(czt)

    # Prefer CZT (higher energy, more impulsive)
    if len(c_czt) > 0:
        series = c_czt
        gti = _gti_mask(series, czt_gti)
    elif len(c_cdte) > 0:
        series = c_cdte
        gti = _gti_mask(series, cdte_gti)
    else:
        return pd.DataFrame()

    series = series[gti]
    if series.empty:
        return pd.DataFrame()

    bg = float(series.quantile(0.1))
    sigma = max(float(series.std()), 1e-9)
    threshold = bg + 4.0 * sigma  # Hard X-ray bursts need 4σ

    events = []
    in_event = False
    start_i = 0
    for i, (ts, val) in enumerate(series.items()):
        if val > threshold and not in_event:
            in_event = True
            start_i = i
        elif val <= threshold and in_event:
            seg = series.iloc[start_i:i]
            if len(seg) < 1:
                in_event = False
                continue
            duration = (pd.Timestamp(seg.index[-1]) - pd.Timestamp(seg.index[0])).total_seconds()
            events.append({
                "start": seg.index[0],
                "peak": seg.idxmax(),
                "end": seg.index[-1],
                "peak_counts": float(seg.max()),
                "burst_duration_s": max(duration, 0.0),
                "significance_sigma": (float(seg.max()) - bg) / sigma,
                "source": "HEL1OS",
            })
            in_event = False

    if not events:
        return pd.DataFrame()
    return pd.DataFrame(events)


def fuse_independent_detections(
    solexs_events: pd.DataFrame,
    hel1os_events: pd.DataFrame,
    tolerance_minutes: int = 5,
) -> pd.DataFrame:
    """Fuse SoLEXS and HEL1OS detections via Neupert-timing cross-match.

    A SoLEXS (soft X-ray, thermal) event is matched to a HEL1OS
    (hard X-ray, non-thermal) event if the HEL1OS burst peak precedes
    or is within ``tolerance_minutes`` of the SoLEXS peak
    (Neupert effect: HXR peaks before SXR).
    """
    if solexs_events.empty or hel1os_events.empty:
        return pd.DataFrame()

    tol = pd.Timedelta(minutes=tolerance_minutes)
    matched = []

    for _, sx in solexs_events.iterrows():
        sx_peak = pd.Timestamp(sx["peak"])
        # Look for HEL1OS bursts peaking within (sx_peak - tol, sx_peak + 2*tol)
        window = hel1os_events[
            (pd.to_datetime(hel1os_events["peak"]) >= sx_peak - tol * 2)
            & (pd.to_datetime(hel1os_events["peak"]) <= sx_peak + tol)
        ]
        if window.empty:
            continue
        # Take closest HEL1OS match
        hx = window.iloc[(pd.to_datetime(window["peak"]) - sx_peak).abs().argmin()]
        matched.append({
            "solexs_start": sx["start"],
            "solexs_peak": sx_peak,
            "hel1os_peak": pd.Timestamp(hx["peak"]),
            "neupert_delay_s": (sx_peak - pd.Timestamp(hx["peak"])).total_seconds(),
            "solexs_peak_counts": sx["peak_counts"],
            "hel1os_peak_counts": hx["peak_counts"],
            "hel1os_significance_sigma": hx.get("significance_sigma", np.nan),
            "fused": True,
        })

    if not matched:
        return pd.DataFrame()
    return pd.DataFrame(matched)
