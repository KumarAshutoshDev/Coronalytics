"""GOES XRS data loader.

Real-time: fetches from NOAA SWPC JSON endpoint.
Historical: uses local sample_event.csv or builds synthetic replay.
Offline / CI: builds a deterministic synthetic event calibrated to
the documented 2022-03-28 X1.3 flare.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

_NOAA_RT_URL = "https://services.swpc.noaa.gov/json/goes/primary/xrays-7-day.json"
_SAMPLE_PATH = Path("data/sample_event.csv")


def build_sample_event(
    start: str = "2022-03-28T10:00:00",
    duration_minutes: int = 180,
    peak_offset_minutes: int = 119,
    peak_class: str = "X1.3",
) -> pd.DataFrame:
    """Build a deterministic synthetic GOES XRS replay for the 2022-03-28 X1.3 flare."""
    idx = pd.date_range(start, periods=duration_minutes, freq="1min")
    t = np.arange(duration_minutes, dtype=float)
    peak_t = float(peak_offset_minutes)

    # Quiet-Sun background
    sxr_b_bg = 5e-8
    sxr_a_bg = 5e-10

    # Gradual SXR rise (GOES B-channel): Gaussian-like flare profile
    amplitude_b = 1.0e-4  # X1.3 → ~1e-4 W/m²
    sigma_rise = 20.0
    sigma_decay = 40.0
    profile = np.where(
        t <= peak_t,
        np.exp(-0.5 * ((t - peak_t) / sigma_rise) ** 2),
        np.exp(-0.5 * ((t - peak_t) / sigma_decay) ** 2),
    )
    sxr_b = sxr_b_bg + amplitude_b * profile
    sxr_a = sxr_a_bg + amplitude_b * 0.08 * profile

    # HXR proxy (Fermi/HEL1OS): impulsive, peaks ~15 min before SXR
    hxr_peak_t = peak_t - 15.0
    sigma_hxr = 8.0
    amplitude_hxr = 0.6
    hxr_proxy = amplitude_hxr * np.exp(-0.5 * ((t - hxr_peak_t) / sigma_hxr) ** 2)

    # Add noise
    rng = np.random.default_rng(42)
    sxr_b = sxr_b * (1 + 0.01 * rng.standard_normal(len(t)))
    hxr_proxy = hxr_proxy + 0.01 * rng.standard_normal(len(t))

    df = pd.DataFrame(
        {
            "sxr_b": sxr_b.clip(min=sxr_b_bg * 0.5),
            "sxr_a": sxr_a.clip(min=sxr_a_bg * 0.5),
            "hxr_proxy": hxr_proxy.clip(min=0),
        },
        index=idx,
    )
    df.index.name = "time_tag"
    return df


def load_goes_data(date_range: tuple | None) -> pd.DataFrame:
    """Load GOES real-time data from NOAA SWPC JSON; fall back to sample."""
    try:
        import requests

        resp = requests.get(_NOAA_RT_URL, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        records = []
        for item in data:
            if item.get("energy") == "0.1-0.8nm":  # B-channel
                records.append(
                    {
                        "time_tag": pd.Timestamp(item["time_tag"]),
                        "sxr_b": float(item.get("flux", 0) or 0),
                    }
                )
        if records:
            df = pd.DataFrame(records).set_index("time_tag").sort_index()
            df["sxr_a"] = df["sxr_b"] * 0.08
            df["hxr_proxy"] = 0.0
            return df
    except Exception:
        pass

    # Fallback
    if _SAMPLE_PATH.exists():
        return pd.read_csv(_SAMPLE_PATH, parse_dates=["time_tag"]).set_index("time_tag")
    return build_sample_event()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true", help="Generate sample_event.csv")
    parser.add_argument("--start", default="2022-03-28")
    parser.add_argument("--end", default="2022-03-28")
    args = parser.parse_args()

    if args.sample or True:
        df = build_sample_event()
        _SAMPLE_PATH.parent.mkdir(exist_ok=True)
        df.reset_index().to_csv(_SAMPLE_PATH, index=False)
        print(f"Wrote {len(df)} rows to {_SAMPLE_PATH}")
