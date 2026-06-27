"""Aditya-L1 real data loader — SoLEXS (SDD) + HEL1OS (CZT/CdTe).

Real file formats confirmed from inspection:

SoLEXS (.lc.gz FITS):
  HDU 'RATE'  →  cols: TIME (s, offset from MJDREFI+MJDREFF), COUNTS (cts/s)

HEL1OS CZT (lightcurve_cztN.fits):
  HDUs per energy band e.g. 'CZT1_LC_BAND_20.00KEV_TO_40.00KEV'
  cols: MJD, ISOT (ISO timestamp string), CTR (cts/s), STAT_ERR

GTI files (gtiXXX.fits):
  HDU 1  →  cols: START, STOP  (MJD or seconds, detected automatically)
"""
from __future__ import annotations

import glob
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ── helpers ────────────────────────────────────────────────────────────────

def _mjd_to_timestamp(mjd: np.ndarray) -> pd.DatetimeIndex:
    """Convert MJD array to UTC DatetimeIndex."""
    # MJD epoch: 1858-11-17 00:00:00 UTC
    mjd_epoch = pd.Timestamp("1858-11-17", tz="UTC")
    seconds = (np.asarray(mjd, dtype=float) - 0) * 86400.0
    # Use pandas timedelta for precision
    return pd.to_datetime(mjd_epoch) + pd.to_timedelta(
        np.asarray(mjd, dtype=float) * 86400.0, unit="s"
    )


def _fits_time_to_index(hdu) -> pd.DatetimeIndex:
    """Extract DatetimeIndex from a FITS binary table HDU.

    Tries ISOT string column first, then MJD, then TIME (seconds + MJDREFI).
    """
    cols = [c.name for c in hdu.columns]
    data = hdu.data

    if "ISOT" in cols:
        ts = pd.to_datetime(
            [s.strip() for s in data["ISOT"]], utc=True, errors="coerce"
        )
        if ts.notna().any():
            return ts.tz_localize(None)

    if "MJD" in cols:
        mjd = np.asarray(data["MJD"], dtype=float)
        return _mjd_to_timestamp(mjd).tz_localize(None)

    if "TIME" in cols:
        t = np.asarray(data["TIME"], dtype=float)
        hdr = hdu.header
        mjdrefi = float(hdr.get("MJDREFI", 51544))   # default J2000
        mjdreff = float(hdr.get("MJDREFF", 0.0))
        mjd = mjdrefi + mjdreff + t / 86400.0
        return _mjd_to_timestamp(mjd).tz_localize(None)

    # fallback: integer range
    return pd.date_range("2026-06-24", periods=len(data), freq="1s")


def _read_gti_fits(path: Path) -> Optional[pd.DataFrame]:
    """Read a GTI FITS file → DataFrame with columns start_ts, stop_ts."""
    if path is None or not path.exists():
        return None
    try:
        from astropy.io import fits
        with fits.open(path) as h:
            hdu = h[1]
            cols = [c.name for c in hdu.columns]
            data = hdu.data

            if "START" in cols and "STOP" in cols:
                start = np.asarray(data["START"], dtype=float)
                stop  = np.asarray(data["STOP"],  dtype=float)
                # Detect MJD vs seconds from epoch
                if start.max() > 1e7:   # MJD values are ~60000
                    start_ts = _mjd_to_timestamp(start).tz_localize(None)
                    stop_ts  = _mjd_to_timestamp(stop).tz_localize(None)
                else:
                    # seconds offset — need MJDREFI
                    hdr = hdu.header
                    mjdrefi = float(hdr.get("MJDREFI", 51544))
                    mjdreff = float(hdr.get("MJDREFF", 0.0))
                    start_ts = _mjd_to_timestamp(mjdrefi + mjdreff + start / 86400.0).tz_localize(None)
                    stop_ts  = _mjd_to_timestamp(mjdrefi + mjdreff + stop  / 86400.0).tz_localize(None)
                return pd.DataFrame({"start": start_ts, "stop": stop_ts})
    except Exception:
        pass
    return None


def _gti_mask(index: pd.DatetimeIndex, gti_df: Optional[pd.DataFrame]) -> pd.Series:
    mask = pd.Series(True, index=index)
    if gti_df is None or gti_df.empty:
        return mask
    mask[:] = False
    for _, row in gti_df.iterrows():
        mask |= (index >= row["start"]) & (index <= row["stop"])
    return mask


# ── diagnostics ─────────────────────────────────────────────────────────────

def diagnose_data_root(root: str) -> List[str]:
    p = Path(root)
    lines = [f"Data root: {p.resolve()}"]
    if not p.exists():
        lines.append("  ✗ Directory does not exist")
        lines.append("  → Extract AL1_SLX_L1_*.zip into data/aditya_l1/solexs/")
        lines.append("  → Extract HLS_*.zip into data/aditya_l1/hel1os/")
        return lines
    lines.append("  ✓ Directory exists")

    for sub_glob, label, ext in [
        ("solexs/**/SDD*/*.lc.gz", "SoLEXS light curves", ".lc.gz"),
        ("solexs/**/SDD*/*.gti.gz", "SoLEXS GTI files", ".gti.gz"),
        ("hel1os/**/czt/lightcurve_czt*.fits", "HEL1OS CZT light curves", ".fits"),
        ("hel1os/**/cdte/lightcurve_cdte*.fits", "HEL1OS CdTe light curves", ".fits"),
        ("hel1os/**/aux/gticzt*.fits", "HEL1OS CZT GTI", ".fits"),
        ("hel1os/**/events/evt.fits", "HEL1OS event list", ".fits"),
    ]:
        found = list(p.glob(sub_glob))
        if found:
            lines.append(f"  ✓ {label}: {len(found)} file(s)")
            for f in found[:3]:
                lines.append(f"    - {f.relative_to(p)}")
        else:
            lines.append(f"  ✗ {label}: none found (glob: {sub_glob})")
    return lines


# ── SoLEXS loader ───────────────────────────────────────────────────────────

def _load_solexs_lc(lc_path: Path) -> pd.Series:
    """Load SoLEXS .lc.gz FITS → counts/s Series with DatetimeIndex."""
    from astropy.io import fits
    with fits.open(lc_path) as h:
        hdu = h["RATE"]
        index = _fits_time_to_index(hdu)
        counts = np.asarray(hdu.data["COUNTS"], dtype=float)
    s = pd.Series(counts, index=index, name="counts")
    s = s[~s.index.isna()].sort_index()
    return s


def _load_solexs_gti(gti_path: Path) -> Optional[pd.DataFrame]:
    return _read_gti_fits(gti_path)


# ── HEL1OS loader ────────────────────────────────────────────────────────────

def _load_hel1os_lc(lc_path: Path, prefer_band: str = "18.00KEV_TO_160.00KEV") -> pd.Series:
    """Load HEL1OS CZT or CdTe lightcurve FITS → CTR Series with DatetimeIndex.

    Selects the full-band HDU (18–160 keV) if present, else first non-PRIMARY HDU.
    """
    from astropy.io import fits
    with fits.open(lc_path) as h:
        # Find preferred full-band HDU
        hdu = None
        for ext in h[1:]:
            if prefer_band.lower() in ext.name.lower():
                hdu = ext
                break
        if hdu is None:
            hdu = h[1]   # fallback: first extension

        index = _fits_time_to_index(hdu)
        ctr = np.asarray(hdu.data["CTR"], dtype=float)

    s = pd.Series(ctr, index=index, name="ctr")
    s = s[~s.index.isna()].sort_index()
    return s


def _load_hel1os_gti(gti_path: Path) -> Optional[pd.DataFrame]:
    return _read_gti_fits(gti_path)


# ── main public API ──────────────────────────────────────────────────────────

def load_aditya_l1_dataset(root: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load real Aditya-L1 Level-1 data from *root*.

    Expected layout (after extracting both zips into data/aditya_l1/):
      solexs/AL1_SLX_L1_YYYYMMDD_v1.0/SDD1/*.lc.gz
      solexs/AL1_SLX_L1_YYYYMMDD_v1.0/SDD2/*.lc.gz
      hel1os/2026/06/25/HLS_.../czt/lightcurve_czt1.fits
      hel1os/2026/06/25/HLS_.../aux/gticzt1.fits
      hel1os/2026/06/25/HLS_.../events/evt.fits

    Returns
    -------
    frame : pd.DataFrame  with sxr_b, sxr_a, hxr_proxy columns
    products : dict       with per-instrument DataFrames and paths
    """
    p = Path(root)
    notices: List[str] = []

    # ── find SoLEXS files ───────────────────────────────────────────────────
    sdd1_lc_files  = sorted(p.glob("solexs/**/SDD1/*.lc.gz"))
    sdd2_lc_files  = sorted(p.glob("solexs/**/SDD2/*.lc.gz"))
    sdd1_gti_files = sorted(p.glob("solexs/**/SDD1/*.gti.gz"))
    sdd2_gti_files = sorted(p.glob("solexs/**/SDD2/*.gti.gz"))

    if not sdd1_lc_files and not sdd2_lc_files:
        raise FileNotFoundError(
            f"No SoLEXS .lc.gz files found under {p}/solexs/. "
            "Extract AL1_SLX_L1_*.zip into data/aditya_l1/solexs/"
        )

    # Load whichever SDD channels exist
    sdd1_series = _load_solexs_lc(sdd1_lc_files[0]) if sdd1_lc_files else None
    sdd2_series = _load_solexs_lc(sdd2_lc_files[0]) if sdd2_lc_files else None
    sdd1_gti    = _load_solexs_gti(sdd1_gti_files[0]) if sdd1_gti_files else None
    sdd2_gti    = _load_solexs_gti(sdd2_gti_files[0]) if sdd2_gti_files else None

    if sdd1_series is None:
        notices.append("SDD1 light curve not found — using SDD2 only")
    if sdd2_series is None:
        notices.append("SDD2 light curve not found — using SDD1 only")

    # Combined SoLEXS = SDD1 + SDD2 summed on a common 1-s grid
    ref = sdd2_series if sdd2_series is not None else sdd1_series
    common_idx = ref.index
    if sdd1_series is not None and sdd2_series is not None:
        s1 = sdd1_series.reindex(common_idx, method="nearest", tolerance="2s").fillna(0)
        s2 = sdd2_series.reindex(common_idx, method="nearest", tolerance="2s").fillna(0)
        sxr_b = (s1 + s2).rename("sxr_b")
    else:
        sxr_b = ref.rename("sxr_b")

    # ── find HEL1OS files ───────────────────────────────────────────────────
    czt1_files   = sorted(p.glob("hel1os/**/czt/lightcurve_czt1.fits"))
    czt2_files   = sorted(p.glob("hel1os/**/czt/lightcurve_czt2.fits"))
    cdte1_files  = sorted(p.glob("hel1os/**/cdte/lightcurve_cdte1.fits"))
    cdte2_files  = sorted(p.glob("hel1os/**/cdte/lightcurve_cdte2.fits"))
    gticzt1_f    = sorted(p.glob("hel1os/**/aux/gticzt1.fits"))
    gticzt2_f    = sorted(p.glob("hel1os/**/aux/gticzt2.fits"))
    gticdte1_f   = sorted(p.glob("hel1os/**/aux/gticdte1.fits"))
    gticdte2_f   = sorted(p.glob("hel1os/**/aux/gticdte2.fits"))
    evt_files    = sorted(p.glob("hel1os/**/events/evt.fits"))

    czt1_series  = _load_hel1os_lc(czt1_files[0])  if czt1_files  else None
    czt2_series  = _load_hel1os_lc(czt2_files[0])  if czt2_files  else None
    cdte1_series = _load_hel1os_lc(cdte1_files[0]) if cdte1_files else None
    cdte2_series = _load_hel1os_lc(cdte2_files[0]) if cdte2_files else None
    gticzt1      = _load_hel1os_gti(gticzt1_f[0])  if gticzt1_f   else None
    gticzt2      = _load_hel1os_gti(gticzt2_f[0])  if gticzt2_f   else None
    gticdte1     = _load_hel1os_gti(gticdte1_f[0]) if gticdte1_f  else None
    gticdte2     = _load_hel1os_gti(gticdte2_f[0]) if gticdte2_f  else None

    # CZT full-band HXR proxy = CZT1 + CZT2 summed
    if czt1_series is not None and czt2_series is not None:
        czt_combined = (
            czt1_series.reindex(common_idx, method="nearest", tolerance="5s").fillna(0)
            + czt2_series.reindex(common_idx, method="nearest", tolerance="5s").fillna(0)
        )
    elif czt1_series is not None:
        czt_combined = czt1_series.reindex(common_idx, method="nearest", tolerance="5s").fillna(0)
    elif czt2_series is not None:
        czt_combined = czt2_series.reindex(common_idx, method="nearest", tolerance="5s").fillna(0)
    else:
        notices.append("No HEL1OS CZT light curves found — HXR proxy set to zero")
        czt_combined = pd.Series(0.0, index=common_idx)

    # ── build unified frame ─────────────────────────────────────────────────
    frame = pd.DataFrame(index=common_idx)
    frame["sxr_b"]     = sxr_b.values
    frame["sxr_a"]     = frame["sxr_b"] * 0.08   # spectral proxy
    frame["hxr_proxy"] = czt_combined.values

    # ── products dict (used by independent_characterization) ────────────────
    def _to_df(series):
        if series is None:
            return pd.DataFrame({"counts": np.zeros(len(common_idx))}, index=common_idx)
        return series.to_frame("counts")

    products: Dict[str, Any] = {
        "sdd1":      _to_df(sdd1_series),
        "sdd2":      _to_df(sdd2_series),
        "cdte":      _to_df(cdte1_series),   # CdTe1 as primary CdTe
        "czt":       _to_df(czt1_series),    # CZT1 as primary CZT
        "sdd1_gti":  sdd1_gti,
        "sdd2_gti":  sdd2_gti,
        "cdte_gti":  gticdte1,
        "czt_gti":   gticzt1,
        "paths": {
            "sdd1":         sdd1_lc_files[0]  if sdd1_lc_files  else None,
            "sdd2":         sdd2_lc_files[0]  if sdd2_lc_files  else None,
            "czt1":         czt1_files[0]     if czt1_files     else None,
            "czt2":         czt2_files[0]     if czt2_files     else None,
            "hel1os_events": evt_files[0]     if evt_files      else None,
        },
        "notices": notices,
    }

    if notices:
        for n in notices:
            print(f"[aditya_l1] NOTICE: {n}")

    return frame, products
