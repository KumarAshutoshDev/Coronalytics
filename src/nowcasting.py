"""Nowcasting: dual-trigger flare event detection + SQLite persistence."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

_DB_PATH = Path("data/events.sqlite")


def detect_flare_events(
    sxr: pd.Series,
    nri: pd.Series,
    sigma: float,
    fai: pd.Series,
    *,
    sxr_threshold: float = 1e-6,
    class_from_peak: Optional[Callable] = None,
    input_kind: str = "flux",
    quiet_mask: Optional[pd.Series] = None,
    min_duration_minutes: int = 2,
) -> pd.DataFrame:
    """Detect flare events requiring dual trigger: SXR > threshold AND NRI > 2σ."""
    s = pd.to_numeric(sxr, errors="coerce").fillna(0.0)
    n = pd.to_numeric(nri, errors="coerce").fillna(0.0)
    f = pd.to_numeric(fai, errors="coerce").fillna(0.0)

    nri_sigma = n / max(sigma, 1e-30)
    dual_trigger = (s > sxr_threshold) & (nri_sigma > 2.0)

    events = []
    in_event = False
    start_idx = None

    for i, (ts, trig) in enumerate(zip(s.index, dual_trigger)):
        if trig and not in_event:
            in_event = True
            start_idx = i
        elif not trig and in_event:
            end_idx = i - 1
            seg_s = s.iloc[start_idx : end_idx + 1]
            seg_nri = nri_sigma.iloc[start_idx : end_idx + 1]
            seg_fai = f.iloc[start_idx : end_idx + 1]

            duration = end_idx - start_idx + 1
            if duration < min_duration_minutes:
                in_event = False
                continue

            peak_idx = seg_s.idxmax()
            peak_val = float(seg_s.max())
            peak_nri = float(seg_nri.max())
            peak_fai = float(seg_fai.max())

            # GOES class
            if class_from_peak is not None:
                goes_class = class_from_peak(peak_val)
            elif input_kind == "flux":
                if peak_val >= 1e-4:
                    goes_class = "X"
                elif peak_val >= 1e-5:
                    goes_class = "M"
                elif peak_val >= 1e-6:
                    goes_class = "C"
                else:
                    goes_class = "B"
            else:
                goes_class = "C"

            # Lead time: minutes from first RED/CRITICAL to peak
            pre_peak = seg_nri[: peak_idx]
            red_times = pre_peak[pre_peak > 2.0]
            if not red_times.empty:
                first_alert = red_times.index[0]
                lead = (pd.Timestamp(peak_idx) - pd.Timestamp(first_alert)).total_seconds() / 60.0
            else:
                lead = 0.0

            # Ladder state at peak
            if peak_nri >= 3.0 or peak_fai >= 0.75:
                ladder_state = "CRITICAL"
            elif peak_nri >= 2.0 or peak_fai >= 0.60:
                ladder_state = "RED"
            else:
                ladder_state = "ORANGE"

            events.append(
                {
                    "start_time": s.index[start_idx],
                    "peak_time": peak_idx,
                    "end_time": s.index[end_idx],
                    "goes_class": goes_class,
                    "peak_fai": peak_fai,
                    "peak_nri": peak_nri,
                    "ladder_state": ladder_state,
                    "lead_time_min": max(lead, 0.0),
                }
            )
            in_event = False

    if not events:
        return pd.DataFrame(
            columns=[
                "start_time", "peak_time", "end_time", "goes_class",
                "peak_fai", "peak_nri", "ladder_state", "lead_time_min",
            ]
        )
    return pd.DataFrame(events)


def build_event_labels(index: pd.DatetimeIndex, events: pd.DataFrame) -> pd.Series:
    """Build binary label series: 1 within 30 min before event peak."""
    labels = pd.Series(0, index=index, dtype=int)
    if events.empty:
        return labels
    for _, ev in events.iterrows():
        peak = pd.Timestamp(ev["peak_time"])
        window_start = peak - pd.Timedelta(minutes=30)
        labels.loc[(index >= window_start) & (index <= peak)] = 1
    return labels


def save_events_sqlite(events: pd.DataFrame, db_path: Path = _DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with sqlite3.connect(db_path) as conn:
            events.to_sql("flare_events", conn, if_exists="replace", index=False)
    except Exception:
        pass


def load_events_sqlite(db_path: Path = _DB_PATH) -> pd.DataFrame:
    if not db_path.exists():
        return pd.DataFrame()
    try:
        with sqlite3.connect(db_path) as conn:
            return pd.read_sql("SELECT * FROM flare_events", conn)
    except Exception:
        return pd.DataFrame()
