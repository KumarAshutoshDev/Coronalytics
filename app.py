from __future__ import annotations

import html
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from data.download_fermi import synthetic_hxr_from_goes
from data.download_goes import build_sample_event, load_goes_data
from src.aditya_l1 import diagnose_data_root, load_aditya_l1_dataset
from src.fai import compute_fai
from src.independent_characterization import characterize_hel1os, characterize_solexs, fuse_independent_detections
from src.ladder import ALERT_MESSAGES, STATE_COLORS, InstabilityLadderState, replay_ladder
from src.metrics import compute_metrics, compute_metrics_by_class
from src.nowcasting import build_event_labels, detect_flare_events, load_events_sqlite, save_events_sqlite
from src.nri import compute_nri, quiet_sun_sigma
from src.qpp import detect_qpp, load_czt_event_counts
from src.visualisation import build_ladder_gauge, build_lightcurve

st.set_page_config(page_title="AgniDrishti", layout="wide", page_icon="☀")

def quiet_counts_mask(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values <= values.quantile(0.2)

def counts_detection_threshold(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce")
    quiet = values[quiet_counts_mask(values)].dropna()
    if quiet.empty:
        quiet = values.dropna().iloc[: max(3, int(len(values.dropna()) * 0.2))]
    sigma = quiet.std(ddof=0)
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = values.diff().abs().quantile(0.95)
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = 1.0
    return float(quiet.median() + 3.0 * sigma)

def count_sigma_class_label(peak_counts: float, background: float, sigma: float) -> str:
    sigma = max(float(sigma), 1e-9)
    z_score = (float(peak_counts) - float(background)) / sigma
    if z_score >= 12:
        return "X-equivalent"
    if z_score >= 8:
        return "M-equivalent"
    if z_score >= 4:
        return "C-equivalent"
    return "B-equivalent"

def class_series_for_events(index: pd.DatetimeIndex, events: pd.DataFrame, horizon_minutes: int = 30) -> pd.Series:
    classes = pd.Series(None, index=index, dtype=object)
    if events.empty or "goes_class" not in events:
        return classes
    for _, event in events.iterrows():
        peak = pd.to_datetime(event["peak_time"])
        start = peak - pd.Timedelta(minutes=horizon_minutes)
        classes.loc[(index >= start) & (index <= peak)] = event["goes_class"]
    return classes

@st.cache_data(show_spinner=False)
def load_selected_data(data_source: str, mode: str, real_data_root: str):
    if data_source == "real_aditya_l1":
        try:
            frame, products = load_aditya_l1_dataset(real_data_root)
            solexs_events = characterize_solexs(products["sdd1"], products["sdd2"], products["sdd1_gti"], products["sdd2_gti"])
            hel1os_events = characterize_hel1os(products["cdte"], products["czt"], products["cdte_gti"], products["czt_gti"])
            fused_events = fuse_independent_detections(solexs_events, hel1os_events)
            qpp_result = {}
            event_path = products["paths"].get("hel1os_events")
            if event_path is not None and not hel1os_events.empty:
                burst = hel1os_events.iloc[0]
                czt_counts = load_czt_event_counts(event_path).loc[burst["start"] : burst["end"]]
                qpp_result = detect_qpp(czt_counts, czt_counts.index)
            return frame, "real_aditya_l1", {
                "solexs_events": solexs_events,
                "hel1os_events": hel1os_events,
                "fused_events": fused_events,
                "qpp_result": qpp_result,
                "notices": products.get("notices", []),
                "fallback_reason": "",
            }
        except Exception as exc:
            fallback = f"Real Aditya-L1 load failed: {exc}"
    else:
        fallback = ""

    if mode == "Real-time NOAA":
        base = load_goes_data(None)
    else:
        sample = Path("data/sample_event.csv")
        if sample.exists():
            base = pd.read_csv(sample, parse_dates=["time_tag"]).set_index("time_tag")
        else:
            base = build_sample_event()
    return base, "goes_fermi_proxy", {
        "solexs_events": pd.DataFrame(),
        "hel1os_events": pd.DataFrame(),
        "fused_events": pd.DataFrame(),
        "qpp_result": {},
        "notices": [],
        "fallback_reason": fallback,
    }

@st.cache_data(show_spinner=False)
def compute_dashboard_frame(base: pd.DataFrame, degradation_mode: str, data_source: str):
    frame = base.copy()
    if "sxr_a" not in frame:
        frame["sxr_a"] = frame["sxr_b"] * 0.08
    is_real = data_source == "real_aditya_l1"
    if degradation_mode == "HEL1OS only":
        frame["sxr_b"] = frame["sxr_b"].rolling(7, min_periods=1).median()
    if not is_real:
        frame["hxr_proxy"] = synthetic_hxr_from_goes(frame["sxr_a"], frame["sxr_b"])
    if degradation_mode == "SoLEXS only":
        frame["hxr_proxy"] = synthetic_hxr_from_goes(frame["sxr_b"], frame["sxr_b"])
    input_kind = "flux"
    quiet_mask = None
    sxr_threshold = 1e-6
    class_from_peak = None
    if is_real:
        if degradation_mode == "SoLEXS only":
            frame["hxr_proxy"] = 0.0
        input_kind = "counts"
        quiet_mask = quiet_counts_mask(frame["sxr_b"])
        sxr_threshold = counts_detection_threshold(frame["sxr_b"])
        quiet = frame["sxr_b"][quiet_mask].dropna()
        background = float(quiet.median()) if not quiet.empty else 0.0
        sigma_counts = float(quiet.std(ddof=0)) if len(quiet) else 1.0
        class_from_peak = lambda peak: count_sigma_class_label(peak, background, sigma_counts)
    frame["fai"] = compute_fai(frame["sxr_b"], input_kind=input_kind, quiet_mask=quiet_mask, threshold=sxr_threshold)
    frame["nri"], k = compute_nri(frame["hxr_proxy"], frame["sxr_b"], input_kind=input_kind, quiet_mask=quiet_mask)
    sigma = quiet_sun_sigma(frame["nri"], frame["sxr_b"], input_kind=input_kind, quiet_mask=quiet_mask)
    frame["nri_sigma"] = frame["nri"] / sigma
    readings = replay_ladder(frame["fai"], frame["nri_sigma"])
    frame["ladder_state"] = [reading.state.name for reading in readings]
    frame["alert"] = [reading.alert for reading in readings]
    events = detect_flare_events(
        frame["sxr_b"], frame["nri"], sigma, frame["fai"],
        sxr_threshold=sxr_threshold, class_from_peak=class_from_peak,
        input_kind=input_kind, quiet_mask=quiet_mask,
    )
    save_events_sqlite(events)
    labels = build_event_labels(frame.index, events)
    predictions = frame["ladder_state"].isin(["RED", "CRITICAL"]).astype(int)
    lead_times = events["lead_time_min"].to_numpy() if not events.empty else []
    metrics = compute_metrics(predictions, labels, lead_times)
    class_series = class_series_for_events(frame.index, events)
    metrics_by_class = compute_metrics_by_class(predictions, labels, class_series, events if not events.empty else [])
    return frame, events, metrics, metrics_by_class, k, sigma

# ── UI ──────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Mode")
    data_source = st.selectbox("Data source", ["goes_fermi_proxy", "real_aditya_l1"])
    real_data_root = st.text_input("Aditya-L1 data root", "data/aditya_l1")
    data_root_diagnostics = diagnose_data_root(real_data_root)
    with st.expander("🔍 Data Root Diagnostics", expanded=False):
        st.code("\n".join(data_root_diagnostics), language="text")
    mode = st.selectbox("Proxy mode", ["Historical Replay", "Real-time NOAA"])
    start = st.date_input("Date range start", pd.Timestamp("2022-01-01"))
    end = st.date_input("Date range end", pd.Timestamp("2022-03-31"))
    speed = st.radio("Speed", ["1x", "10x", "100x"], horizontal=True)
    degradation_mode = st.selectbox("Degradation mode", ["Both instruments", "SoLEXS only", "HEL1OS only"])

st.title("☀ AgniDrishti — Solar Flare Forecasting")
st.caption("ISRO BAH 2026 · Challenge 15 · Team HelioDynamics · Physics-Informed SoLEXS + HEL1OS Dual X-ray Fusion")

base, source_used, independent = load_selected_data(data_source, mode, real_data_root)

if independent.get("fallback_reason"):
    st.warning(f"{independent['fallback_reason']}. Falling back to GOES/Fermi proxy.")
for notice in independent.get("notices", []):
    st.info(notice)

frame, events, metrics, metrics_by_class, k, sigma = compute_dashboard_frame(base, degradation_mode, source_used)

current = frame.iloc[-1]
current_state = InstabilityLadderState[current["ladder_state"]]
state_color = STATE_COLORS[current_state]
alert = ALERT_MESSAGES[current_state]

left, right = st.columns([1.25, 1])
with left:
    st.plotly_chart(build_ladder_gauge(current_state, float(current["fai"]), float(current["nri_sigma"])), use_container_width=True)
with right:
    if current_state is InstabilityLadderState.CRITICAL:
        st.error(f"🚨 {alert}")
    else:
        st.markdown(f'<div style="padding:18px;border-radius:10px;background:#1a1a1a;color:{state_color}"><h3 style="margin:0;color:{state_color}">{current_state.name}</h3><p style="color:#aaa;margin:6px 0 0 0">{alert}</p></div>', unsafe_allow_html=True)

c1, c2 = st.columns(2)
c1.metric("Current FAI", f"{current['fai']:.2f}")
c2.metric("Current NRI", f"{current['nri_sigma']:.1f}σ")

chart_col, log_col = st.columns([4.2, 1.35], gap="large")
with chart_col:
    st.plotly_chart(build_lightcurve(frame, events, source_label=source_used), use_container_width=True)
with log_col:
    st.subheader("Alert Log")
    transitions = frame[frame["ladder_state"].ne(frame["ladder_state"].shift())].tail(12)
    for timestamp, row in transitions.iterrows():
        state_name = str(row["ladder_state"])
        col = STATE_COLORS[InstabilityLadderState[state_name]]
        msg = str(row["alert"].split(" – ", 1)[-1])
        st.markdown(f'`{timestamp:%H:%M}` <span style="color:{col}">●</span> **{state_name}**: {msg}', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["SoLEXS-Only Detection", "HEL1OS-Only Detection", "Fused (NRI)"])
with tab1:
    st.markdown("**Independent SoLEXS characterization**")
    if independent["solexs_events"].empty:
        st.info("No SoLEXS-only events detected.")
    else:
        st.dataframe(independent["solexs_events"], use_container_width=True)
with tab2:
    st.markdown("**Independent HEL1OS characterization**")
    if independent["hel1os_events"].empty:
        st.info("No HEL1OS-only bursts detected.")
    else:
        st.dataframe(independent["hel1os_events"], use_container_width=True)
with tab3:
    st.markdown("**Fused via NRI**")
    if independent["fused_events"].empty:
        st.info("No SoLEXS/HEL1OS matches within fusion tolerance.")
    else:
        st.dataframe(independent["fused_events"], use_container_width=True)

st.subheader("Flares Today")
display_events = events if not events.empty else load_events_sqlite()
if display_events.empty:
    st.info("No dual-trigger flare events detected.")
else:
    table = display_events.copy()
    for col in ["start_time", "peak_time", "end_time"]:
        if col in table:
            table[col] = pd.to_datetime(table[col]).dt.strftime("%H:%M")
    st.dataframe(table, use_container_width=True)

with st.sidebar:
    st.header("Performance")
    st.metric("TPR", f"{metrics['TPR']:.2f}")
    st.metric("FAR", f"{metrics['FAR']:.2f}")
    st.metric("TSS", f"{metrics['TSS']:.2f}")
    st.metric("Median Lead", f"{metrics['median_lead_time']:.0f} min")
    st.metric("AUC-ROC", f"{metrics['AUC_ROC']:.2f}")
    sigma_unit = "counts/sec" if source_used == "real_aditya_l1" else "W/m²"
    st.caption(f"NRI coupling k={k:.2f} | quiet-Sun σ = {sigma:.3e} {sigma_unit}")
