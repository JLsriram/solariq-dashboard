"""
Solar Performance Dashboard — Internal Version
===============================================
Streamlit app for analyzing U.S. utility-scale solar plant performance.
Dense, all-features, operator-facing.
"""

import sys
import json
from pathlib import Path

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from tools import (
    _get_loader,
    get_generation_history,
    get_regional_benchmark,
    calculate_revenue_impact,
    analyze_weather_impact,
    analyze_curtailment_risk,
    get_enhanced_diagnosis,
    analyze_degradation,
    get_portfolio_summary,
    search_plants,
    decompose_losses,
)
from enhanced_data import (
    _nsrdb_data,
    _caiso_monthly,
    _ercot_data,
)

# Chatbot (graceful fallback if anthropic SDK not installed)
try:
    from chatbot import chat_stream, has_api_key
    CHATBOT_OK = True
except Exception:
    CHATBOT_OK = False

# Finance model (graceful fallback)
try:
    from finance import run_finance_model, get_atb_defaults, get_ppa_default
    FINANCE_OK = True
except Exception:
    FINANCE_OK = False

# Anomaly detection ML (graceful fallback)
try:
    from anomaly import detect_anomalies, get_anomaly_summary
    ANOMALY_OK = True
except Exception:
    ANOMALY_OK = False

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SolarIQ — Internal",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp { background: #0b0d1a; }
.block-container { padding: 1.5rem 2rem 3rem !important; max-width: 1400px; }
section[data-testid="stSidebar"] { background: #10122a !important; border-right: 1px solid rgba(139,92,246,0.15); }
section[data-testid="stSidebar"] .block-container { padding: 1.2rem 0.8rem !important; }
h1 { color: #f1f5f9 !important; font-size: 1.5rem !important; font-weight: 700 !important; letter-spacing: -0.02em; }
h2 { color: #e2e8f0 !important; font-size: 1.15rem !important; font-weight: 600 !important; margin-top: 1.2rem !important; }
h3 { color: #cbd5e1 !important; font-size: 1rem !important; font-weight: 600 !important; }
p, .stMarkdown p { color: #94a3b8; }
[data-testid="stMetric"] { background: #161929 !important; border: 1px solid rgba(255,255,255,0.07) !important; border-radius: 12px !important; padding: 0.9rem 1rem !important; }
[data-testid="stMetricLabel"] > div { color: #94a3b8 !important; font-size: 0.72rem !important; font-weight: 600 !important; text-transform: uppercase !important; letter-spacing: 0.05em !important; }
[data-testid="stMetricValue"] > div { color: #f1f5f9 !important; font-size: 1.35rem !important; font-weight: 700 !important; }
.stButton > button { background: linear-gradient(135deg,#7c3aed,#6d28d9) !important; color: white !important; border: none !important; border-radius: 8px !important; font-weight: 600 !important; }
.stTabs [data-baseweb="tab-list"] { background: #161929; border-radius: 10px; padding: 4px; gap: 4px; border: 1px solid rgba(255,255,255,0.07); }
.stTabs [data-baseweb="tab"] { border-radius: 8px !important; color: #94a3b8 !important; font-weight: 500; }
.stTabs [aria-selected="true"] { background: rgba(139,92,246,0.2) !important; color: #c4b5fd !important; }
[data-testid="stExpander"] { background: #161929 !important; border: 1px solid rgba(255,255,255,0.07) !important; border-radius: 12px !important; }
[data-testid="stExpander"] summary { color: #e2e8f0 !important; }
hr { border-color: rgba(255,255,255,0.08) !important; margin: 1rem 0 !important; }
[data-testid="stSelectbox"] > div > div { background: #161929 !important; border-color: rgba(255,255,255,0.1) !important; color: #f1f5f9 !important; border-radius: 8px !important; }
[data-testid="stNumberInput"] input { background: #161929 !important; border-color: rgba(255,255,255,0.1) !important; color: #f1f5f9 !important; border-radius: 8px !important; }
.stRadio label { border-radius: 8px !important; padding: 0.45rem 0.75rem !important; color: #94a3b8 !important; font-size: 0.87rem !important; font-weight: 500 !important; }
[data-testid="stDataFrame"] { border-radius: 10px !important; overflow: hidden; border: 1px solid rgba(255,255,255,0.07) !important; }
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-thumb { background: rgba(139,92,246,0.4); border-radius: 999px; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------
@st.cache_data
def load_plants():
    loader = _get_loader()
    return loader.df.copy()

@st.cache_data
def load_historical():
    p = ROOT / "data" / "solar_historical_with_cf.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

@st.cache_data
def load_nsrdb():
    p = ROOT / "data" / "nsrdb_state_irradiance_2010_2024.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

@st.cache_data
def load_caiso_monthly():
    p = ROOT / "data" / "caiso_curtailment_monthly.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

@st.cache_data
def load_ercot():
    p = ROOT / "data" / "ercot_generation_annual.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

@st.cache_data
def _load_iso_prices():
    return pd.read_csv(ROOT / "data" / "iso_da_rt_prices.csv")

plants_df  = load_plants()
hist_df    = load_historical()
nsrdb_df   = load_nsrdb()
caiso_df   = load_caiso_monthly()
ercot_df   = load_ercot()

# ---------------------------------------------------------------------------
# Helper: performance colour / label
# ---------------------------------------------------------------------------
def perf_color(ratio: float) -> str:
    if ratio < 0.70:  return "#ef4444"
    if ratio < 0.85:  return "#f59e0b"
    if ratio < 1.00:  return "#10b981"
    if ratio < 1.15:  return "#22d3ee"
    return "#8b5cf6"

def perf_label(ratio: float) -> str:
    if ratio < 0.70:  return "Critical (<70%)"
    if ratio < 0.85:  return "Underperformer (70–85%)"
    if ratio < 1.00:  return "Normal (85–100%)"
    if ratio < 1.15:  return "Above Average (100–115%)"
    return "Exceptional (>115%)"

def perf_badge(ratio: float) -> str:
    if ratio < 0.70:
        return '<span style="display:inline-block;padding:0.2rem 0.75rem;border-radius:999px;font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;background:rgba(239,68,68,0.15);color:#f87171;border:1px solid #ef4444;">CRITICAL</span>'
    if ratio < 0.85:
        return '<span style="display:inline-block;padding:0.2rem 0.75rem;border-radius:999px;font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;background:rgba(245,158,11,0.15);color:#fbbf24;border:1px solid #f59e0b;">UNDERPERFORMER</span>'
    if ratio < 1.00:
        return '<span style="display:inline-block;padding:0.2rem 0.75rem;border-radius:999px;font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;background:rgba(16,185,129,0.15);color:#34d399;border:1px solid #10b981;">NORMAL</span>'
    if ratio < 1.15:
        return '<span style="display:inline-block;padding:0.2rem 0.75rem;border-radius:999px;font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;background:rgba(34,211,238,0.15);color:#67e8f9;border:1px solid #22d3ee;">ABOVE AVERAGE</span>'
    return '<span style="display:inline-block;padding:0.2rem 0.75rem;border-radius:999px;font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;background:rgba(139,92,246,0.15);color:#c4b5fd;border:1px solid #8b5cf6;">EXCEPTIONAL</span>'

def _kpi_card(label, value, subtext, grad_start, grad_end):
    return f"""<div style="background:linear-gradient(135deg,{grad_start},{grad_end});border-radius:14px;padding:1.1rem 1.3rem;color:white;">
  <div style="font-size:0.72rem;font-weight:600;opacity:0.85;text-transform:uppercase;letter-spacing:0.08em;">{label}</div>
  <div style="font-size:1.9rem;font-weight:800;line-height:1.1;margin:0.3rem 0;">{value}</div>
  <div style="font-size:0.78rem;opacity:0.8;">{subtext}</div>
</div>"""

CHART_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#94a3b8"),
    xaxis=dict(gridcolor="rgba(255,255,255,0.05)", showline=False),
    yaxis=dict(gridcolor="rgba(255,255,255,0.05)", showline=False),
    legend=dict(orientation="h", y=1.08, bgcolor="rgba(0,0,0,0)"),
    hovermode="x unified",
    hoverlabel=dict(bgcolor="#1e2235", bordercolor="#8b5cf6", font_color="white"),
    margin=dict(l=0, r=0, t=40, b=0),
)

# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div style='padding:0.5rem 0 1rem;'>
      <div style='font-size:1.2rem;font-weight:800;color:#f1f5f9;letter-spacing:-0.02em;'>☀️ SolarIQ</div>
      <div style='font-size:0.7rem;color:#8b5cf6;font-weight:600;letter-spacing:0.1em;text-transform:uppercase;'>Internal Dashboard</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='font-size:0.7rem;font-weight:600;color:#64748b;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.4rem;'>Plant</div>", unsafe_allow_html=True)

    states_avail = sorted(plants_df["state"].dropna().unique())
    default_state_idx = states_avail.index("TX") if "TX" in states_avail else 0
    selected_state = st.selectbox("State", states_avail, index=default_state_idx, label_visibility="collapsed", key="sb_state")

    counties = sorted(plants_df[plants_df["state"] == selected_state]["county"].dropna().unique())
    selected_county = st.selectbox("County", ["All"] + counties, label_visibility="collapsed", key="sb_county")

    mask = plants_df["state"] == selected_state
    if selected_county != "All":
        mask &= plants_df["county"] == selected_county
    county_plants = plants_df[mask].sort_values("plant_name")
    plant_options = {
        f"{row['plant_name']} ({int(row['plant_id'])}) — {row['capacity_mw']:.0f} MW": int(row["plant_id"])
        for _, row in county_plants.iterrows()
    }
    if not plant_options:
        st.warning("No plants found.")
        st.stop()
    selected_label = st.selectbox("Plant", list(plant_options.keys()), label_visibility="collapsed", key="sb_plant")
    plant_id = plant_options[selected_label]

    st.markdown("<hr style='margin:1rem 0;border-color:rgba(255,255,255,0.08);'>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.7rem;font-weight:600;color:#64748b;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.4rem;'>Navigate</div>", unsafe_allow_html=True)

    nav = st.radio("nav", [
        "🏠  Overview",
        "📈  Performance",
        "🌤  Weather & Grid",
        "🔬  Analysis",
        "📊  Finance",
        "💰  Revenue",
        "🗺  Portfolio",
    ], label_visibility="collapsed", key="nav_section")

# ---------------------------------------------------------------------------
# Load selected plant data
# ---------------------------------------------------------------------------
plant = plants_df[plants_df["plant_id"] == plant_id].iloc[0]
gen   = json.loads(get_generation_history(plant_id))
rev   = json.loads(calculate_revenue_impact(plant_id))
bench = json.loads(get_regional_benchmark(plant["state"]))

monthly_cols  = ["gen_jan","gen_feb","gen_mar","gen_apr","gen_may","gen_jun",
                 "gen_jul","gen_aug","gen_sep","gen_oct","gen_nov","gen_dec"]
month_labels  = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
monthly_vals  = [plant[c] if pd.notna(plant[c]) else 0 for c in monthly_cols]
offline_months = sum(1 for v in monthly_vals if v == 0)

pr    = float(plant["performance_ratio"])
color = perf_color(pr)

plant_context = {
    "plant_id":            int(plant["plant_id"]),
    "plant_name":          plant["plant_name"],
    "state":               plant["state"],
    "county":              plant["county"],
    "capacity_mw":         round(float(plant["capacity_mw"]), 1),
    "capacity_factor":     float(plant["capacity_factor"]),
    "regional_benchmark":  float(plant["regional_benchmark"]),
    "performance_ratio":   float(plant["performance_ratio"]),
    "performance_category": plant["performance_category"],
    "plant_age_years":     int(plant["plant_age"]) if pd.notna(plant.get("plant_age")) else None,
}

# Reset chat history when plant changes
if st.session_state.get("_chat_plant_id") != plant_id:
    st.session_state["_chat_history"] = []
    st.session_state["_chat_plant_id"] = plant_id
    st.session_state.pop("_last_session_id", None)

# ---------------------------------------------------------------------------
# Agent feedback helper (ReAct Learn step)
# ---------------------------------------------------------------------------
def _save_feedback(session_id: str, feedback: str) -> None:
    """Write thumbs-up/down feedback back into agent_log.json."""
    try:
        _log_path = ROOT / "data" / "agent_log.json"
        if not _log_path.exists():
            return
        with open(_log_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        for entry in data:
            if entry.get("session_id") == session_id:
                entry["feedback"] = feedback
                break
        with open(_log_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
    except Exception:
        pass

# Render chatbot in sidebar expander now that plant context is available
with st.sidebar:
    st.markdown("<hr style='margin:1rem 0;border-color:rgba(255,255,255,0.08);'>", unsafe_allow_html=True)

    with st.expander("💬 Ask the Agent", expanded=False):
        st.caption(f"*{plant['plant_name']}*" if 'plant' in dir() else "")
        if not CHATBOT_OK:
            st.warning("Install `anthropic` to enable.")
        elif not has_api_key():
            st.info("Add ANTHROPIC_API_KEY to .env and restart.")
        else:
            with st.expander("💡 Suggested questions", expanded=False):
                st.markdown("- Why is this plant underperforming?\n- How does weather affect performance?\n- What's the curtailment risk?\n- Compare to similar-sized peers\n- What's the revenue loss at $45/MWh PPA?")
            if st.button("↺ Clear chat", use_container_width=True, key="clear_chat"):
                st.session_state["_chat_history"] = []
                st.rerun()
            for msg in st.session_state.get("_chat_history", []):
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
            if prompt_input := st.chat_input("Ask about this plant…", key="chat_input"):
                st.session_state["_chat_history"].append({"role": "user", "content": prompt_input})
                with st.chat_message("user"):
                    st.markdown(prompt_input)
                with st.chat_message("assistant"):
                    response_text = ""
                    with st.empty():
                        for chunk in chat_stream(prompt_input, st.session_state["_chat_history"][:-1], plant_context):
                            response_text += chunk
                            st.markdown(response_text + "▌")
                        st.markdown(response_text)
                # Parse and strip SESSION_ID sentinel
                _sid_marker = ""
                if "<!-- SESSION_ID:" in response_text:
                    import re as _re
                    _m = _re.search(r"<!-- SESSION_ID:([0-9a-f]+) -->", response_text)
                    if _m:
                        _sid_marker = _m.group(1)
                        response_text = response_text[:_m.start()].rstrip()
                        st.session_state["_last_session_id"] = _sid_marker
                st.session_state["_chat_history"].append({"role": "assistant", "content": response_text})

            # Feedback row for last response
            _last_sid = st.session_state.get("_last_session_id")
            if _last_sid and not st.session_state.get(f"_fb_done_{_last_sid}"):
                _fc1, _fc2, _fc3 = st.columns([1, 1, 6])
                with _fc1:
                    if st.button("👍", key=f"fb_up_{_last_sid}", help="Helpful"):
                        _save_feedback(_last_sid, "positive")
                        st.session_state[f"_fb_done_{_last_sid}"] = True
                        st.rerun()
                with _fc2:
                    if st.button("👎", key=f"fb_dn_{_last_sid}", help="Not helpful"):
                        _save_feedback(_last_sid, "negative")
                        st.session_state[f"_fb_done_{_last_sid}"] = True
                        st.rerun()
            elif _last_sid and st.session_state.get(f"_fb_done_{_last_sid}"):
                st.caption("✅ Feedback recorded")

# ---------------------------------------------------------------------------
# Shared finance defaults (used in Finance + Revenue tabs)
# ---------------------------------------------------------------------------
weather_data = json.loads(analyze_weather_impact(plant_id))
degrad       = json.loads(analyze_degradation(plant_id))
perf         = weather_data.get("performance", {})
tech         = degrad.get("technology", {})
tracking_type = tech.get("tracking_type", "Single-Axis")

_monthly_gen    = [plant[c] if pd.notna(plant[c]) else 0.0 for c in monthly_cols]
if FINANCE_OK:
    lbnl = get_ppa_default(plant["state"])
else:
    lbnl = {"region": "Other", "ppa_median": 40.0, "ppa_p25": 30.0, "ppa_p75": 55.0}
_rt_ppa_default = float(lbnl["ppa_median"])
_days_per_month = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
_cap_mw_val     = float(plant["capacity_mw"])
_bench_cf_val   = float(plant["regional_benchmark"])
_expected_mwh   = [_cap_mw_val * d * 24 * _bench_cf_val for d in _days_per_month]
_nameplate_mwh  = [_cap_mw_val * d * 24 for d in _days_per_month]

_STATE_ISO = {
    "TX":"ERCOT","CA":"CAISO","NY":"NYISO",
    "MA":"ISO-NE","CT":"ISO-NE","RI":"ISO-NE","VT":"ISO-NE","NH":"ISO-NE","ME":"ISO-NE",
    "PA":"PJM","OH":"PJM","NJ":"PJM","MD":"PJM","VA":"PJM","WV":"PJM",
    "DE":"PJM","MI":"PJM","IN":"PJM","IL":"PJM","KY":"PJM","NC":"PJM",
    "MN":"MISO","WI":"MISO","IA":"MISO","MO":"MISO","ND":"MISO","SD":"MISO",
    "MT":"MISO","AR":"MISO","MS":"MISO","LA":"MISO",
    "KS":"SPP","OK":"SPP","NE":"SPP",
    "AZ":"WECC","NV":"WECC","NM":"WECC","CO":"WECC","UT":"WECC",
    "WY":"WECC","OR":"WECC","WA":"WECC","ID":"WECC",
    "FL":"SERC","GA":"SERC","SC":"SERC","AL":"SERC","TN":"SERC",
}
_plant_iso = _STATE_ISO.get(plant["state"], "SERC")

_iso_df  = _load_iso_prices()
_iso_row = _iso_df[_iso_df["iso"] == _plant_iso].sort_values("month").reset_index(drop=True)
if len(_iso_row) == 12:
    _da_prices = _iso_row["da_price_mwh"].tolist()
    _rt_prices = _iso_row["rt_price_mwh"].tolist()
else:
    _da_prices = [_rt_ppa_default] * 12
    _rt_prices = [_rt_ppa_default] * 12

# ---------------------------------------------------------------------------
# Recommendations logic (shared across Overview + Analysis sections)
# ---------------------------------------------------------------------------
raw_gap_pct = (1 - pr) * 100
recs = []

if offline_months >= 3:
    recs.append(("Commissioning-year flag", "normal",
        f"Plant was offline for {offline_months} months in 2024. Suppress underperformer alerts until a full year of data is available. "
        "Recheck performance ratio in 2025."))
elif pr < 0.70:
    recs.append(("Critical — immediate action", "critical",
        "Performance ratio below 70%. Escalate to O&M team for emergency inspection. "
        "Check for inverter failures, shading, soiling, string faults, and grid connection issues."))
elif pr < 0.85:
    recs.append(("Schedule O&M inspection", "warning",
        f"Plant is {raw_gap_pct:.1f}% below benchmark. Schedule a site inspection within 30 days. "
        "Review inverter logs, check soiling/cleaning schedule, and verify tracker alignment."))

if perf.get("weather_normalized_pr", pr) < 0.85 and offline_months == 0:
    recs.append(("Equipment issue likely", "warning",
        f"Even after weather normalization, PR is {perf.get('weather_normalized_pr', pr):.1%}. "
        "Performance gap is not weather-driven — equipment or operational issue suspected."))

if tech.get("tracking_type") == "Fixed-Tilt":
    recs.append(("Upgrade to single-axis tracking", "info",
        "Fixed-tilt systems consistently underperform single-axis trackers by 15–20%. "
        "ROI analysis for tracker retrofit recommended at next major O&M cycle."))

cap  = plant["capacity_mw"]
size_band = 0.5
peers = plants_df[
    (plants_df["capacity_mw"] >= cap * (1 - size_band)) &
    (plants_df["capacity_mw"] <= cap * (1 + size_band)) &
    (plants_df["plant_id"] != plant_id)
].copy()

if plant["state"] in ("TX", "CA"):
    try:
        curt_data_shared = json.loads(analyze_curtailment_risk(plant_id))
        rate_shared = curt_data_shared.get("curtailment_rate_pct", 0)
        if rate_shared > 3:
            recs.append(("Battery storage opportunity", "info",
                f"Curtailment rate of {rate_shared:.1f}% in this ISO region. "
                "Pairing with BESS could recover curtailed energy and improve revenue."))
    except Exception:
        curt_data_shared = {}
        rate_shared = 0.0
else:
    curt_data_shared = {}
    rate_shared = 0.0

pct_peers = (peers["performance_ratio"] < pr).mean() * 100
if pct_peers < 25:
    recs.append(("Low peer ranking", "warning",
        f"Plant is in the {pct_peers:.0f}th percentile among {len(peers):,} similar-sized plants. "
        "Review operational practices against top-performing peers in the same region."))

if not recs:
    recs.append(("No major issues", "normal",
        "Plant is performing within acceptable range. Continue standard O&M schedule. "
        "Monitor monthly generation for seasonal anomalies."))

status_map = {
    "critical": ("🔴", "#ef4444"),
    "warning":  ("🟠", "#f59e0b"),
    "normal":   ("🟢", "#10b981"),
    "info":     ("🔵", "#22d3ee"),
}

# ===========================================================================
# ── OVERVIEW
# ===========================================================================
if nav == "🏠  Overview":
    # ── Plant header ──────────────────────────────────────────────────────
    _badge_color = {"Critical":("rgba(239,68,68,0.15)","#f87171","#ef4444"),
                    "Underperformer":("rgba(245,158,11,0.15)","#fbbf24","#f59e0b"),
                    "Normal":("rgba(16,185,129,0.15)","#34d399","#10b981"),
                    "Above Average":("rgba(59,130,246,0.15)","#93c5fd","#3b82f6"),
                    "Exceptional":("rgba(139,92,246,0.15)","#c4b5fd","#8b5cf6")}
    _pc = plant["performance_category"]
    _bg, _fc, _bc = _badge_color.get(_pc, _badge_color["Normal"])
    _iso_map = {"TX":"ERCOT","CA":"CAISO","NY":"NYISO","MA":"ISO-NE","CT":"ISO-NE",
                "PA":"PJM","OH":"PJM","NJ":"PJM","VA":"PJM","NC":"PJM","MI":"PJM",
                "MN":"MISO","WI":"MISO","IA":"MISO","MO":"MISO","IL":"MISO",
                "KS":"SPP","OK":"SPP","NE":"SPP",
                "AZ":"WECC","NV":"WECC","NM":"WECC","CO":"WECC","UT":"WECC",
                "FL":"SERC","GA":"SERC","SC":"SERC","AL":"SERC","TN":"SERC"}
    _iso = _iso_map.get(plant["state"], "SERC")
    _age = int(plant["plant_age"]) if pd.notna(plant.get("plant_age")) else "N/A"

    st.markdown(f"""
    <div style='background:#161929;border:1px solid rgba(255,255,255,0.07);border-radius:16px;padding:1.2rem 1.6rem;margin-bottom:1rem;'>
      <div style='display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.5rem;'>
        <div>
          <div style='font-size:1.4rem;font-weight:800;color:#f1f5f9;letter-spacing:-0.02em;'>{plant["plant_name"]}</div>
          <div style='color:#94a3b8;font-size:0.85rem;margin-top:0.2rem;'>{plant["county"]}, {plant["state"]} &nbsp;·&nbsp; {plant["capacity_mw"]:.0f} MW &nbsp;·&nbsp; {_iso} &nbsp;·&nbsp; Age: {_age} yr</div>
        </div>
        <span style='display:inline-block;padding:0.35rem 1rem;border-radius:999px;font-size:0.75rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;background:{_bg};color:{_fc};border:1px solid {_bc};'>{_pc}</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Alert banner ──────────────────────────────────────────────────────
    if _pc == "Critical":
        st.markdown(f"<div style='background:rgba(239,68,68,0.10);border:1px solid rgba(239,68,68,0.35);border-left:4px solid #ef4444;border-radius:10px;padding:0.8rem 1rem;color:#fca5a5;margin-bottom:1rem;'>⚠️ <strong>Critical Underperformance</strong> — Performance ratio {pr:.0%} is below 70% of benchmark. Immediate O&M inspection recommended.</div>", unsafe_allow_html=True)
    elif _pc == "Underperformer":
        st.markdown(f"<div style='background:rgba(245,158,11,0.08);border:1px solid rgba(245,158,11,0.30);border-left:4px solid #f59e0b;border-radius:10px;padding:0.8rem 1rem;color:#fde68a;margin-bottom:1rem;'>⚡ <strong>Underperforming</strong> — Plant is {(1-pr)*100:.1f}pp below benchmark. Review O&M logs and schedule inspection within 30 days.</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div style='background:rgba(16,185,129,0.08);border:1px solid rgba(16,185,129,0.25);border-left:4px solid #10b981;border-radius:10px;padding:0.8rem 1rem;color:#6ee7b7;margin-bottom:1rem;'>✅ <strong>On Track</strong> — Plant is performing within acceptable range. No critical issues detected.</div>", unsafe_allow_html=True)

    # ── Gradient KPI cards ─────────────────────────────────────────────────
    def _kpi(label, value, sub, grad):
        return f"""<div style='background:linear-gradient(135deg,{grad});border-radius:14px;padding:1.1rem 1.3rem;color:white;height:100%;'>
          <div style='font-size:0.68rem;font-weight:700;opacity:0.85;text-transform:uppercase;letter-spacing:0.1em;'>{label}</div>
          <div style='font-size:1.75rem;font-weight:800;line-height:1.1;margin:0.3rem 0;'>{value}</div>
          <div style='font-size:0.75rem;opacity:0.82;'>{sub}</div>
        </div>"""

    _ann_rev   = float(plant["total_gen_mwh_2024"]) * float(lbnl["ppa_median"]) / 1e6
    _exp_rev   = float(plant["capacity_mw"]) * 8760 * float(plant["regional_benchmark"]) * float(lbnl["ppa_median"]) / 1e6
    _rev_att   = _ann_rev / _exp_rev if _exp_rev > 0 else 0
    _rev_grad  = "059669,#34d399" if _rev_att >= 0.9 else ("d97706,#fbbf24" if _rev_att >= 0.7 else "dc2626,#f87171")
    _cf_grad   = "059669,#34d399" if pr >= 1.0 else ("0891b2,#22d3ee" if pr >= 0.85 else "dc2626,#f87171")

    k1, k2, k3 = st.columns(3)
    k1.markdown(_kpi("Revenue Delivered", f"${_ann_rev:.2f}M", f"vs ${_exp_rev:.2f}M expected · {_rev_att:.0%} attainment", f"#{_rev_grad}"), unsafe_allow_html=True)
    k2.markdown(_kpi("Capacity Factor", f"{float(plant['capacity_factor']):.1%}", f"Benchmark: {float(plant['regional_benchmark']):.1%} · {_iso}", f"#{_cf_grad}"), unsafe_allow_html=True)
    k3.markdown(_kpi("Performance Ratio", f"{pr:.1%}", f"vs peers · {perf_label(pr)}", "7c3aed,#a855f7"), unsafe_allow_html=True)

    st.markdown("<div style='margin:0.5rem 0;'></div>", unsafe_allow_html=True)
    k4, k5, k6 = st.columns(3)
    _gap_usd = float(rev.get("annual_revenue_gap_usd", 0))
    _gap_grad = "dc2626,#f87171" if _gap_usd > 0 else "059669,#34d399"
    _wn_pr = perf.get("weather_normalized_pr", pr)
    k4.markdown(_kpi("Revenue Gap", f"${_gap_usd/1e3:,.0f}K/yr", f"At ${lbnl['ppa_median']}/MWh PPA · {float(plant['total_gen_mwh_2024']):,.0f} MWh actual", f"#{_gap_grad}"), unsafe_allow_html=True)
    k5.markdown(_kpi("Weather-Norm PR", f"{_wn_pr:.1%}", f"Irradiance anomaly: {perf.get('weather_anomaly_pct', 0):+.1f}% vs 15-yr avg", "1e40af,#3b82f6"), unsafe_allow_html=True)
    k6.markdown(_kpi("Plant Age", f"{_age} yr", f"Op. since {int(plant['operating_year']) if pd.notna(plant.get('operating_year')) else 'N/A'} · {tech.get('tracking_type','Unknown')} · {'Bifacial' if tech.get('bifacial') else 'Mono'}", "0891b2,#22d3ee"), unsafe_allow_html=True)

    # ── Mini charts ────────────────────────────────────────────────────────
    st.markdown("<div style='margin:0.5rem 0;'></div>", unsafe_allow_html=True)
    ch1, ch2 = st.columns(2)

    _monthly_gen_ov = [plant[c] if pd.notna(plant[c]) else 0.0 for c in monthly_cols]
    _exp_mo = [float(plant["capacity_mw"]) * d * 24 * float(plant["regional_benchmark"]) for d in [31,28,31,30,31,30,31,31,30,31,30,31]]

    with ch1:
        st.markdown("<div style='font-size:0.8rem;font-weight:600;color:#94a3b8;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.5rem;'>Monthly Generation (MWh)</div>", unsafe_allow_html=True)
        fig_ov1 = go.Figure()
        fig_ov1.add_trace(go.Bar(x=month_labels, y=_monthly_gen_ov, name="Actual",
            marker_color=["#10b981" if v >= e*0.85 else "#ef4444" for v, e in zip(_monthly_gen_ov, _exp_mo)],
            opacity=0.9))
        fig_ov1.add_trace(go.Scatter(x=month_labels, y=_exp_mo, name="Benchmark",
            mode="lines", line=dict(color="#8b5cf6", width=2, dash="dash")))
        fig_ov1.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=240, margin=dict(l=0,r=0,t=10,b=0),
            xaxis=dict(gridcolor="rgba(255,255,255,0.04)", showline=False),
            yaxis=dict(gridcolor="rgba(255,255,255,0.04)", showline=False),
            legend=dict(orientation="h", y=1.1, bgcolor="rgba(0,0,0,0)"),
            hovermode="x unified", showlegend=True)
        st.plotly_chart(fig_ov1, use_container_width=True)

    with ch2:
        st.markdown("<div style='font-size:0.8rem;font-weight:600;color:#94a3b8;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.5rem;'>Revenue Attainment (%)</div>", unsafe_allow_html=True)
        _rev_ppa_default = float(lbnl["ppa_median"])
        _act_rev_mo = [g * _rev_ppa_default for g in _monthly_gen_ov]
        _tgt_rev_mo = [e * _rev_ppa_default for e in _exp_mo]
        _att_mo = [(a/t*100 if t>0 and g>0 else None) for a,t,g in zip(_act_rev_mo,_tgt_rev_mo,_monthly_gen_ov)]
        fig_ov2 = go.Figure()
        fig_ov2.add_trace(go.Bar(x=month_labels, y=_att_mo, name="Attainment %",
            marker_color=["#10b981" if (v or 0)>=90 else "#f59e0b" if (v or 0)>=70 else "#ef4444" if v else "#374151"
                          for v in _att_mo],
            opacity=0.9, text=[f"{v:.0f}%" if v else "—" for v in _att_mo], textposition="outside",
            textfont=dict(size=9, color="#94a3b8")))
        fig_ov2.add_hline(y=100, line_color="rgba(255,255,255,0.25)", line_dash="dash", line_width=1)
        fig_ov2.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=240, margin=dict(l=0,r=0,t=10,b=0),
            xaxis=dict(gridcolor="rgba(255,255,255,0.04)", showline=False),
            yaxis=dict(gridcolor="rgba(255,255,255,0.04)", showline=False, ticksuffix="%", range=[0,140]),
            hovermode="x unified", showlegend=False)
        st.plotly_chart(fig_ov2, use_container_width=True)

    # ── Key issues & next steps ────────────────────────────────────────────
    st.markdown("<div style='margin:0.3rem 0;'></div>", unsafe_allow_html=True)
    is1, is2 = st.columns(2)

    _offline_mo = sum(1 for c in monthly_cols if plant[c] == 0 or pd.isna(plant[c]))
    _issues = []
    _steps  = []
    if _offline_mo >= 3:
        _issues.append(("🔴", "Partial-year operation", f"{_offline_mo} months with zero generation — commissioning year likely"))
        _steps.append(("1", "Suppress annual performance alerts until full 12-month data available"))
    if pr < 0.70:
        _issues.append(("🔴", "Critical underperformance", f"PR {pr:.0%} — more than 30% below state benchmark"))
        _steps.append(("2", "Escalate to O&M team for emergency inspection within 7 days"))
    elif pr < 0.85:
        _issues.append(("🟠", "Moderate underperformance", f"PR {pr:.0%} — {(1-pr)*100:.1f}pp below benchmark"))
        _steps.append(("2", "Schedule O&M site inspection within 30 days"))
    if perf.get("weather_anomaly_pct", 0) < -2:
        _issues.append(("🟡", "Adverse weather year", f"Irradiance was {perf['weather_anomaly_pct']:.1f}% below 15-yr average"))
        _steps.append(("3", "Exclude weather impact from performance KPIs for this review period"))
    if tech.get("tracking_type") == "Fixed-Tilt":
        _issues.append(("🔵", "Fixed-tilt system", "Single-axis trackers typically yield 15–20% higher output"))
        _steps.append(("3", "Commission ROI analysis for tracker retrofit at next O&M cycle"))
    if not _issues:
        _issues.append(("🟢", "No critical issues", "Plant is operating within normal parameters"))
    if not _steps:
        _steps.append(("1", "Continue standard O&M schedule and monitor monthly"))

    def _issue_card(icon, title, desc):
        return f"""<div style='background:#161929;border:1px solid rgba(255,255,255,0.07);border-radius:10px;padding:0.7rem 0.9rem;margin-bottom:0.5rem;display:flex;gap:0.6rem;align-items:flex-start;'>
          <span style='font-size:1rem;margin-top:0.1rem;'>{icon}</span>
          <div><div style='color:#f1f5f9;font-size:0.83rem;font-weight:600;'>{title}</div>
          <div style='color:#94a3b8;font-size:0.75rem;margin-top:0.15rem;'>{desc}</div></div>
        </div>"""

    def _step_card(num, text):
        return f"""<div style='background:#161929;border:1px solid rgba(139,92,246,0.2);border-radius:10px;padding:0.7rem 0.9rem;margin-bottom:0.5rem;display:flex;gap:0.7rem;align-items:flex-start;'>
          <span style='background:linear-gradient(135deg,#7c3aed,#a855f7);color:white;border-radius:50%;width:1.4rem;height:1.4rem;display:flex;align-items:center;justify-content:center;font-size:0.7rem;font-weight:700;flex-shrink:0;'>{num}</span>
          <div style='color:#e2e8f0;font-size:0.82rem;'>{text}</div>
        </div>"""

    with is1:
        st.markdown("<div style='font-size:0.8rem;font-weight:600;color:#94a3b8;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.5rem;'>Key Issues</div>", unsafe_allow_html=True)
        for icon, title, desc in _issues[:3]:
            st.markdown(_issue_card(icon, title, desc), unsafe_allow_html=True)

    with is2:
        st.markdown("<div style='font-size:0.8rem;font-weight:600;color:#94a3b8;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.5rem;'>Recommended Next Steps</div>", unsafe_allow_html=True)
        for i, (num, text) in enumerate(_steps[:3], 1):
            st.markdown(_step_card(str(i), text), unsafe_allow_html=True)

# ===========================================================================
# ── PERFORMANCE
# ===========================================================================
elif nav == "📈  Performance":
    st.markdown(f"<h1 style='color:#f1f5f9;margin-bottom:0.2rem;'>Performance</h1><p style='color:#64748b;font-size:0.82rem;margin-top:0;'>{plant['plant_name']} · {plant['state']} · {plant['capacity_mw']:.0f} MW</p>", unsafe_allow_html=True)

    plant_hist = hist_df[hist_df["plant_id"] == plant_id].sort_values("year") if len(hist_df) else pd.DataFrame()
    has_history = len(plant_hist) > 1

    tab_hist, tab_monthly = st.tabs(["Annual Capacity Factor", "2024 Monthly Generation"])

    with tab_hist:
        if has_history:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=plant_hist["year"], y=plant_hist["capacity_factor"],
                mode="lines+markers", name="Plant CF",
                line=dict(color="#8b5cf6", width=2.5),
                marker=dict(size=7),
            ))
            fig.add_hline(
                y=plant["regional_benchmark"], line_dash="dash",
                line_color="#22d3ee", annotation_text=f"{plant['state']} Benchmark ({plant['regional_benchmark']:.0%})",
                annotation_position="top left",
            )
            layout_h = dict(CHART_LAYOUT)
            layout_h["title"] = f"{plant['plant_name']} — Annual Capacity Factor"
            layout_h["xaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Year")
            layout_h["yaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Capacity Factor", tickformat=".0%")
            layout_h["height"] = 380
            fig.update_layout(**layout_h)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Only 2024 data available for this plant (likely commissioned in 2024). Showing monthly breakdown instead.")

    with tab_monthly:
        monthly_colors_tab = ["#94a3b8" if v == 0 else "#8b5cf6" for v in monthly_vals]
        fig = go.Figure(go.Bar(
            x=month_labels, y=monthly_vals,
            marker_color=monthly_colors_tab,
            text=[f"{v/1000:.0f}K" if v > 0 else "—" for v in monthly_vals],
            textposition="outside",
        ))
        exp_monthly = (plant["capacity_mw"] * 8760 * plant["regional_benchmark"]) / 12
        fig.add_hline(y=exp_monthly, line_dash="dot", line_color="#22d3ee",
                      annotation_text="Expected monthly avg", annotation_position="top right")
        layout_m = dict(CHART_LAYOUT)
        layout_m["title"] = "2024 Monthly Generation (MWh)"
        layout_m["xaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Month")
        layout_m["yaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Generation (MWh)")
        layout_m["height"] = 380
        fig.update_layout(**layout_m)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Peer Comparison: Similar-Sized Plants (US)")

    p2a, p2b = st.columns([2, 1])
    with p2a:
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=peers["performance_ratio"],
            nbinsx=40, name="Peer plants",
            marker_color="rgba(139,92,246,0.4)",
            marker_line_color="rgba(139,92,246,1)",
            marker_line_width=0.5,
        ))
        fig.add_vline(x=pr, line_color=color, line_width=2.5,
                      annotation_text=f"This plant ({pr:.1%})",
                      annotation_position="top right",
                      annotation_font_color=color)
        layout_peer = dict(CHART_LAYOUT)
        layout_peer["title"] = f"Performance Ratio Distribution — {len(peers):,} peers ({cap*0.5:.0f}–{cap*1.5:.0f} MW)"
        layout_peer["xaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Performance Ratio", tickformat=".0%")
        layout_peer["yaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Number of Plants")
        layout_peer["height"] = 340
        fig.update_layout(**layout_peer)
        st.plotly_chart(fig, use_container_width=True)

    with p2b:
        peer_avg = peers["performance_ratio"].mean()
        peer_med = peers["performance_ratio"].median()
        st.metric("Peer plants (similar size)", f"{len(peers):,}")
        st.metric("This plant percentile", f"{pct_peers:.0f}th")
        st.metric("Peer avg performance", f"{peer_avg:.1%}")
        st.metric("Peer median performance", f"{peer_med:.1%}")
        st.metric("This plant vs peers", f"{(pr - peer_avg):+.1%}")
        top_peers = (
            peers[peers["state"] == plant["state"]]
            .nlargest(5, "performance_ratio")[["plant_name","capacity_mw","performance_ratio"]]
            .rename(columns={"plant_name":"Plant","capacity_mw":"MW","performance_ratio":"PR"})
        )
        if len(top_peers):
            st.caption(f"Top peers in {plant['state']}:")
            top_peers["PR"] = top_peers["PR"].map("{:.1%}".format)
            st.dataframe(top_peers, use_container_width=True, hide_index=True)

# ===========================================================================
# ── WEATHER & GRID
# ===========================================================================
elif nav == "🌤  Weather & Grid":
    st.markdown(f"<h1 style='color:#f1f5f9;margin-bottom:0.2rem;'>Weather & Grid</h1><p style='color:#64748b;font-size:0.82rem;margin-top:0;'>{plant['plant_name']} · {plant['state']} · {plant['capacity_mw']:.0f} MW</p>", unsafe_allow_html=True)

    state_weather = nsrdb_df[nsrdb_df["state"] == plant["state"]].sort_values("year") if len(nsrdb_df) else pd.DataFrame()

    if len(state_weather) > 0:
        w1, w2 = st.columns(2)

        with w1:
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Bar(
                x=state_weather["year"], y=state_weather["ghi_kwh_m2_day"],
                name="Daily GHI (kWh/m²)", marker_color="#f59e0b",
            ), secondary_y=False)
            avg_ghi = state_weather["ghi_kwh_m2_day"].mean()
            fig.add_hline(y=avg_ghi, line_dash="dot", line_color="white",
                          annotation_text=f"15-yr avg ({avg_ghi:.2f})")
            fig.update_layout(
                title=f"{plant['state']} — Daily Solar Irradiance (GHI)",
                xaxis_title="Year", height=350,
                template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h"),
            )
            fig.update_yaxes(title_text="GHI kWh/m²/day", secondary_y=False)
            st.plotly_chart(fig, use_container_width=True)

        with w2:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=state_weather["year"], y=state_weather["avg_temp_c"],
                mode="lines+markers", name="Avg Temp (°C)",
                line=dict(color="#ef4444", width=2),
                marker=dict(size=6),
            ))
            layout_temp = dict(CHART_LAYOUT)
            layout_temp["title"] = f"{plant['state']} — Average Annual Temperature"
            layout_temp["xaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Year")
            layout_temp["yaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Temperature (°C)")
            layout_temp["height"] = 350
            fig.update_layout(**layout_temp)
            st.plotly_chart(fig, use_container_width=True)

        if "ghi_kwh_m2_day" in state_weather.columns:
            avg = state_weather["ghi_kwh_m2_day"].mean()
            anom = ((state_weather["ghi_kwh_m2_day"] - avg) / avg * 100).round(1)
            state_weather = state_weather.copy()
            state_weather["anomaly_pct"] = anom
            fig = go.Figure(go.Bar(
                x=state_weather["year"],
                y=state_weather["anomaly_pct"],
                marker_color=["#ef4444" if v < 0 else "#10b981" for v in state_weather["anomaly_pct"]],
                text=[f"{v:+.1f}%" for v in state_weather["anomaly_pct"]],
                textposition="outside",
            ))
            layout_anom = dict(CHART_LAYOUT)
            layout_anom["title"] = "Annual GHI Anomaly vs 15-Year Average (%)"
            layout_anom["xaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Year")
            layout_anom["yaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="% Deviation from Mean")
            layout_anom["height"] = 280
            fig.update_layout(**layout_anom)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No NSRDB weather data available for this state.")

    if plant["state"] in ("TX", "CA"):
        st.subheader(f"Grid Curtailment Analysis ({'ERCOT' if plant['state']=='TX' else 'CAISO'})")

        if plant["state"] == "CA" and len(caiso_df) > 0:
            c1, c2 = st.columns(2)
            with c1:
                annual = caiso_df.groupby("year").agg(
                    prod=("solar_production_gwh","sum"),
                    curt=("solar_curtailment_gwh","sum"),
                ).reset_index()
                annual["rate"] = annual["curt"] / annual["prod"] * 100
                fig = make_subplots(specs=[[{"secondary_y": True}]])
                fig.add_trace(go.Bar(x=annual["year"], y=annual["prod"],
                                     name="Solar Production (GWh)", marker_color="#f59e0b"), secondary_y=False)
                fig.add_trace(go.Scatter(x=annual["year"], y=annual["rate"],
                                         name="Curtailment %", mode="lines+markers",
                                         line=dict(color="#ef4444", width=2)), secondary_y=True)
                fig.update_layout(title="CAISO Annual Solar Production & Curtailment",
                                   template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                                   plot_bgcolor="rgba(0,0,0,0)", height=360,
                                   legend=dict(orientation="h"))
                fig.update_yaxes(title_text="GWh", secondary_y=False)
                fig.update_yaxes(title_text="Curtailment %", secondary_y=True, ticksuffix="%")
                st.plotly_chart(fig, use_container_width=True)

            with c2:
                monthly_avg = caiso_df.groupby("month")["curtailment_pct"].mean().reset_index()
                month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
                monthly_avg["month_name"] = monthly_avg["month"].apply(lambda m: month_names[m-1])
                fig = go.Figure(go.Bar(
                    x=monthly_avg["month_name"], y=monthly_avg["curtailment_pct"],
                    marker_color="#ef4444",
                    text=[f"{v:.1f}%" for v in monthly_avg["curtailment_pct"]],
                    textposition="outside",
                ))
                layout_curt = dict(CHART_LAYOUT)
                layout_curt["title"] = "Avg Monthly Curtailment Rate (all years)"
                layout_curt["yaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Curtailment %")
                layout_curt["height"] = 360
                fig.update_layout(**layout_curt)
                st.plotly_chart(fig, use_container_width=True)

        elif plant["state"] == "TX" and len(ercot_df) > 0:
            c1, c2 = st.columns(2)
            with c1:
                fig = make_subplots(specs=[[{"secondary_y": True}]])
                fig.add_trace(go.Bar(x=ercot_df["year"], y=ercot_df["solar_gwh"],
                                     name="Solar GWh", marker_color="#f59e0b"), secondary_y=False)
                fig.add_trace(go.Scatter(x=ercot_df["year"], y=ercot_df["solar_pct"],
                                         name="Solar % of Grid", mode="lines+markers",
                                         line=dict(color="#22d3ee", width=2)), secondary_y=True)
                fig.update_layout(title="ERCOT Solar Generation Growth",
                                   template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                                   plot_bgcolor="rgba(0,0,0,0)", height=360,
                                   legend=dict(orientation="h"))
                fig.update_yaxes(title_text="Solar GWh", secondary_y=False)
                fig.update_yaxes(title_text="% of ERCOT Grid", secondary_y=True, ticksuffix="%")
                st.plotly_chart(fig, use_container_width=True)

            with c2:
                curt_data = json.loads(analyze_curtailment_risk(plant_id))
                rate = curt_data.get("curtailment_rate_pct", 2.0)
                imp  = curt_data.get("estimated_impact", {})
                st.subheader("Curtailment Risk Estimate")
                st.metric("ERCOT curtailment rate", f"{rate:.1f}%")
                st.metric("Est. curtailed energy", f"{imp.get('curtailed_gwh',0):.1f} GWh")
                st.metric("CF reduction due to curtailment", f"-{imp.get('cf_reduction_pct',0):.1f}%")
                latest = ercot_df[ercot_df["year"] == ercot_df["year"].max()].iloc[0]
                st.caption(f"**ERCOT {int(latest['year'])}:** Solar = {latest['solar_pct']:.1f}% of grid. "
                           f"Wind = {latest['wind_pct']:.1f}%. "
                           f"Renewables combined = {latest['solar_pct']+latest['wind_pct']:.1f}%.")

# ===========================================================================
# ── ANALYSIS
# ===========================================================================
elif nav == "🔬  Analysis":
    st.markdown(f"<h1 style='color:#f1f5f9;margin-bottom:0.2rem;'>Analysis</h1><p style='color:#64748b;font-size:0.82rem;margin-top:0;'>{plant['plant_name']} · {plant['state']} · {plant['capacity_mw']:.0f} MW</p>", unsafe_allow_html=True)

    a1, a2 = st.columns([1, 1])

    with a1:
        st.subheader("Performance Breakdown")

        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=pr * 100,
            delta={"reference": 100, "suffix": "%"},
            title={"text": "Performance vs Benchmark"},
            gauge={
                "axis": {"range": [0, 150], "ticksuffix": "%"},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 70],   "color": "#2c1810"},
                    {"range": [70, 85],  "color": "#3d2b0a"},
                    {"range": [85, 100], "color": "#0f2b1a"},
                    {"range": [100, 115],"color": "#0a1f3a"},
                    {"range": [115, 150],"color": "#1a0a3a"},
                ],
                "threshold": {"line": {"color": "white", "width": 2}, "thickness": 0.75, "value": 85},
            },
            number={"suffix": "%"},
        ))
        fig.update_layout(height=300, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

        weather_exp = weather_data.get("weather_explained_pct", 0)
        unexplained  = weather_data.get("unexplained_gap_pct", 0)

        if raw_gap_pct > 0:
            labels = ["Weather Effect", "Unexplained Gap", "Meeting Benchmark"]
            values = [max(0, weather_exp), max(0, unexplained), max(0, 100 - raw_gap_pct)]
            fig2 = go.Figure(go.Pie(
                labels=labels, values=values,
                marker_colors=["#22d3ee", "#ef4444", "#10b981"],
                hole=0.4, textinfo="label+percent",
            ))
            fig2.update_layout(
                title="Performance Gap Attribution",
                height=300, template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
            )
            st.plotly_chart(fig2, use_container_width=True)

    with a2:
        st.subheader("Key Metrics")
        cols_m = st.columns(2)
        cols_m[0].metric("Weather-normalized PR",
                         f"{perf.get('weather_normalized_pr', pr):.1%}",
                         help="Performance ratio after adjusting for weather conditions")
        cols_m[1].metric("Weather anomaly 2024",
                         f"{perf.get('weather_anomaly_pct', 0):+.1f}%",
                         help="How 2024 irradiance compared to 15-yr average")
        cols_m[0].metric("Tracking type", tech.get("tracking_type", "Unknown"))
        cols_m[1].metric("Bifacial panels", "Yes" if tech.get("bifacial") else "No")
        cols_m[0].metric("Panel degradation", f"{degrad['degradation']['total_degradation_pct']:.1f}%")
        cols_m[1].metric("Plant age", f"{degrad['plant_age_years']} yr")

        st.subheader("Monthly Generation vs Benchmark")
        expected_monthly = (plant["capacity_mw"] * 8760 * plant["regional_benchmark"]) / 12
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=month_labels, y=monthly_vals,
            fill="tozeroy", name="Actual",
            line=dict(color="#8b5cf6"), fillcolor="rgba(139,92,246,0.2)",
        ))
        fig.add_trace(go.Scatter(
            x=month_labels, y=[expected_monthly] * 12,
            mode="lines", name="Benchmark",
            line=dict(color="#22d3ee", dash="dash"),
        ))
        layout_mg2 = dict(CHART_LAYOUT)
        layout_mg2["yaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="MWh")
        layout_mg2["height"] = 300
        fig.update_layout(**layout_mg2)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Interpretation")
    notes = []
    if offline_months > 0:
        notes.append(
            f"**Partial-year operation:** {offline_months} month(s) show zero generation, "
            f"suggesting the plant was offline or not yet commissioned during those periods. "
            f"This alone accounts for a significant portion of the annual performance gap."
        )
    if perf.get("weather_anomaly_pct", 0) > 2:
        notes.append(f"**Favorable weather:** 2024 irradiance was +{perf['weather_anomaly_pct']:.1f}% above average.")
    elif perf.get("weather_anomaly_pct", 0) < -2:
        notes.append(f"**Adverse weather:** 2024 irradiance was {perf['weather_anomaly_pct']:.1f}% below average.")
    if tech.get("tracking_type") == "Fixed-Tilt":
        notes.append("**Fixed-tilt system:** Upgrading to single-axis tracking could improve capacity factor by ~15–20%.")
    if degrad["plant_age_years"] > 10:
        notes.append(f"**Aging plant ({degrad['plant_age_years']} years):** Panel degradation (~{degrad['degradation']['total_degradation_pct']:.1f}%) may be contributing to lower output.")
    if not notes and raw_gap_pct > 15:
        notes.append(f"**Unexplained underperformance ({raw_gap_pct:.1f}% gap):** Recommend on-site inspection.")
    if not notes:
        notes.append("Plant performance is within expected range. No significant issues detected.")
    for n in notes:
        st.markdown(f"- {n}")

    st.subheader("Recommendations")

    for title, level, text in recs:
        icon, col = status_map.get(level, ("⚪", "white"))
        st.markdown(
            f"<div style='border-left:4px solid {col}; padding:0.6rem 1rem; margin-bottom:0.7rem; "
            f"background:rgba(255,255,255,0.03); border-radius:4px;'>"
            f"<strong>{icon} {title}</strong><br/>{text}</div>",
            unsafe_allow_html=True,
        )

    # ── Anomaly Detection ──────────────────────────────────────────────────
    st.subheader("🤖 ML Anomaly Detection")
    if not ANOMALY_OK:
        st.info("Install `scikit-learn` to enable anomaly detection (`pip install scikit-learn`).")
    else:
        try:
            with st.spinner("Running Isolation Forest model…"):
                anom = detect_anomalies(plant_id)
            if "error" in anom:
                st.warning(anom["error"])
            else:
                _sev_color = {"Normal":"#10b981","Suspicious":"#f59e0b",
                              "Anomalous":"#ef4444","Critical Anomaly":"#dc2626"}
                _sev_col = _sev_color.get(anom["severity"], "#94a3b8")
                an1, an2, an3, an4 = st.columns(4)
                an1.metric("Anomaly Score", f"{anom['anomaly_score']:.4f}",
                           help="More negative = more anomalous. Isolation Forest decision function.")
                an2.metric("National Percentile", f"{anom['anomaly_percentile']}th",
                           help="0 = most anomalous nationally, 100 = most normal")
                an3.metric("Severity",
                           f"{'⚠️' if anom['is_anomaly'] else '✅'} {anom['severity']}")
                an4.metric("Model Accuracy", f"{anom['model_accuracy']:.0%}",
                           help="Estimated detection rate on labeled test cases")
                st.markdown(
                    f"<div style='background:rgba(255,255,255,0.03);border-left:4px solid {_sev_col};"
                    f"padding:0.7rem 1rem;border-radius:4px;margin:0.5rem 0;'>"
                    f"<strong>Diagnosis:</strong> {anom['diagnosis']}</div>",
                    unsafe_allow_html=True,
                )
                with st.expander("Feature Contributions (z-scores)", expanded=False):
                    _fc = anom["feature_contributions"]
                    _fc_labels = {"capacity_factor":"Capacity Factor",
                                  "performance_ratio":"Performance Ratio",
                                  "log_capacity_mw":"Plant Size (log MW)",
                                  "plant_age":"Plant Age",
                                  "monthly_cf_variance":"Monthly CF Variance",
                                  "seasonal_skew":"Seasonal Skew"}
                    _fig_fc = go.Figure(go.Bar(
                        x=[_fc.get(k,0) for k in _fc_labels],
                        y=[_fc_labels[k] for k in _fc_labels],
                        orientation="h",
                        marker_color=["#ef4444" if abs(_fc.get(k,0))>1.5 else
                                      "#f59e0b" if abs(_fc.get(k,0))>0.8 else "#10b981"
                                      for k in _fc_labels],
                    ))
                    _fig_fc.update_layout(
                        height=260, template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        xaxis=dict(title="Z-score (std devs from mean)",
                                   gridcolor="rgba(255,255,255,0.05)", zeroline=True,
                                   zerolinecolor="rgba(255,255,255,0.25)"),
                        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                        margin=dict(l=0,r=0,t=20,b=0),
                    )
                    st.plotly_chart(_fig_fc, use_container_width=True)
                    st.caption(f"Top driver: **{_fc.get('top_driver','—')}**  |  "
                               f"Comparable plants (±0.05 score): {anom['comparable_plants']}")
        except Exception as _exc:
            st.warning(f"Anomaly detection error: {_exc}")

    # ── Loss Factor Decomposition ──────────────────────────────────────────
    st.subheader("📉 Loss Factor Decomposition")
    try:
        from tools import decompose_losses
        with st.spinner("Decomposing performance gap…"):
            loss_data = decompose_losses(plant_id)
        if "error" in loss_data:
            st.info(loss_data.get("error", "No data available."))
        elif loss_data["total_gap_pp"] <= 0:
            st.success("✅ Plant is meeting or exceeding benchmark — no performance gap to decompose.")
        else:
            ld1, ld2, ld3 = st.columns(3)
            ld1.metric("Total Gap", f"{loss_data['total_gap_pp']:.2f} pp",
                       help="Percentage-point shortfall vs state benchmark CF")
            ld2.metric("Explained", f"{loss_data['explained_gap_pp']:.2f} pp  ({loss_data['explained_pct']:.0f}%)")
            ld3.metric("Residual", f"{loss_data['unexplained_gap_pp']:.2f} pp")
            # Horizontal stacked bar
            _loss_items = [l for l in loss_data["losses"] if l["loss_pp"] > 0.0001]
            _driver_colors = {
                "Soiling":"#f59e0b","Weather/Irradiance":"#22d3ee",
                "Grid Curtailment":"#a855f7","Panel Degradation":"#3b82f6",
                "Availability (offline)":"#6b7280","Residual (equipment/other)":"#ef4444",
            }
            fig_loss = go.Figure()
            for _l in _loss_items:
                fig_loss.add_trace(go.Bar(
                    name=_l["driver"],
                    x=[_l["loss_pp"]],
                    y=["Gap (pp)"],
                    orientation="h",
                    marker_color=_driver_colors.get(_l["driver"],"#94a3b8"),
                    text=f"{_l['loss_pp']:.2f}pp ({_l['pct_of_gap']:.0f}%)",
                    textposition="inside",
                    insidetextanchor="middle",
                ))
            fig_loss.update_layout(
                barmode="stack", height=120, template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=0,r=0,t=5,b=0),
                xaxis=dict(title="Percentage Points", gridcolor="rgba(255,255,255,0.05)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                legend=dict(orientation="h", y=-0.6, bgcolor="rgba(0,0,0,0)", font_size=11),
            )
            st.plotly_chart(fig_loss, use_container_width=True)
            _loss_table = pd.DataFrame([
                {"Driver":l["driver"], "Loss (pp)":f"{l['loss_pp']:.3f}",
                 "% of Gap":f"{l['pct_of_gap']:.1f}%", "Source":l["source"]}
                for l in loss_data["losses"]
            ])
            st.dataframe(_loss_table, use_container_width=True, hide_index=True)
    except Exception as _exc:
        st.warning(f"Loss decomposition error: {_exc}")

    with st.expander("Additional Analysis (click to expand)", expanded=False):
        opt1, opt2 = st.columns(2)

        with opt1:
            st.subheader("State Benchmark Context")
            state_plants = plants_df[plants_df["state"] == plant["state"]]
            fig = go.Figure(go.Histogram(
                x=state_plants["capacity_factor"],
                nbinsx=30, marker_color="#22d3ee",
            ))
            fig.add_vline(x=plant["capacity_factor"], line_color="#8b5cf6", line_width=2.5,
                          annotation_text="This plant", annotation_position="top right")
            fig.add_vline(x=plant["regional_benchmark"], line_color="white", line_dash="dash",
                          annotation_text="Benchmark", annotation_position="top left")
            layout_sb = dict(CHART_LAYOUT)
            layout_sb["title"] = f"Capacity Factor Distribution — {plant['state']} ({len(state_plants)} plants)"
            layout_sb["xaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Capacity Factor", tickformat=".0%")
            layout_sb["yaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Count")
            layout_sb["height"] = 320
            fig.update_layout(**layout_sb)
            st.plotly_chart(fig, use_container_width=True)

        with opt2:
            st.subheader("Revenue Sensitivity")
            ppa_prices = list(range(20, 65, 5))
            gaps = [
                ((plant["capacity_mw"] * 8760 * plant["regional_benchmark"]) - plant["total_gen_mwh_2024"])
                * p / 1e6
                for p in ppa_prices
            ]
            fig = go.Figure(go.Scatter(
                x=ppa_prices, y=gaps,
                mode="lines+markers",
                line=dict(color="#ef4444", width=2),
                marker=dict(size=7),
                fill="tozeroy", fillcolor="rgba(239,68,68,0.15)",
            ))
            fig.add_vline(x=30, line_dash="dash", line_color="white", annotation_text="Default PPA ($30)")
            layout_sens = dict(CHART_LAYOUT)
            layout_sens["title"] = "Annual Revenue Gap vs PPA Price"
            layout_sens["xaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="PPA Price ($/MWh)")
            layout_sens["yaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Revenue Gap ($M)")
            layout_sens["height"] = 320
            fig.update_layout(**layout_sens)
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Vintage Cohort Comparison")
        op_year_an = int(plant["operating_year"]) if pd.notna(plant.get("operating_year")) else None
        if op_year_an:
            cohort = plants_df[plants_df["operating_year"] == op_year_an].copy()
            fig = go.Figure(go.Histogram(x=cohort["capacity_factor"], nbinsx=30, marker_color="#a855f7"))
            fig.add_vline(x=plant["capacity_factor"], line_color="#8b5cf6", line_width=2.5,
                          annotation_text="This plant", annotation_position="top right")
            pct_cohort = (cohort["capacity_factor"] < plant["capacity_factor"]).mean() * 100
            layout_coh = dict(CHART_LAYOUT)
            layout_coh["title"] = f"{op_year_an} Vintage Cohort — {len(cohort)} plants | This plant: {pct_cohort:.0f}th percentile"
            layout_coh["xaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Capacity Factor", tickformat=".0%")
            layout_coh["yaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Count")
            layout_coh["height"] = 300
            fig.update_layout(**layout_coh)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No operating year data available for vintage comparison.")

        st.subheader("Raw Plant Data")
        show_cols = ["plant_id","plant_name","utility_name","state","county","capacity_mw",
                     "operating_year","total_gen_mwh_2024","capacity_factor","regional_benchmark",
                     "performance_ratio","performance_category","revenue_gap_usd"]
        show_cols = [c for c in show_cols if c in plant.index]
        st.dataframe(plant[show_cols].to_frame().T, use_container_width=True, hide_index=True)

# ===========================================================================
# ── FINANCE
# ===========================================================================
elif nav == "📊  Finance":
    st.markdown(f"<h1 style='color:#f1f5f9;margin-bottom:0.2rem;'>Finance Model</h1><p style='color:#64748b;font-size:0.82rem;margin-top:0;'>{plant['plant_name']} · {plant['state']} · {plant['capacity_mw']:.0f} MW</p>", unsafe_allow_html=True)

    if not FINANCE_OK:
        st.error("Finance module unavailable. Ensure `src/finance.py` and benchmark CSVs are present.")
    else:
        atb = get_atb_defaults(tracking_type)

        _gen_raw   = float(plant["total_gen_mwh_2024"])
        _months_on = sum(1 for v in _monthly_gen if v > 0)
        if 0 < _months_on < 12:
            annual_gen_est = _gen_raw * (12 / _months_on)
            st.caption(
                f"Generation annualised from {_months_on} operating months "
                f"({_gen_raw:,.0f} MWh reported → {annual_gen_est:,.0f} MWh est.)"
            )
        else:
            annual_gen_est = _gen_raw

        st.markdown(
            "Adjust the assumptions below and click **Run Model** to project IRR, NPV, LCOE, and DSCR "
            "using NREL ATB 2024 CapEx/OpEx benchmarks and LBNL 2024 PPA data."
        )

        with st.expander("Model Inputs", expanded=True):
            col_a, col_b, col_c = st.columns(3)

            with col_a:
                st.markdown("**Plant & CapEx**")
                fi_capacity = st.number_input("Capacity (MW)", value=float(round(plant["capacity_mw"],1)),
                    min_value=1.0, max_value=5000.0, step=10.0, key="fi_cap")
                fi_gen = st.number_input("Annual Generation (MWh)", value=float(round(annual_gen_est,0)),
                    min_value=100.0, max_value=1e7, step=1000.0, key="fi_gen")
                fi_capex = st.number_input("CapEx ($/Wdc)", value=float(atb["capex_per_wdc"]),
                    min_value=0.50, max_value=3.00, step=0.05, format="%.2f", key="fi_capex",
                    help="NREL ATB 2024 default for selected tracking type")
                fi_opex = st.number_input("O&M Fixed ($/kW-yr)", value=float(atb["opex_fixed_per_kw"]),
                    min_value=5.0, max_value=60.0, step=1.0, key="fi_opex",
                    help="NREL ATB 2024 benchmark")
                fi_land = st.number_input("Land Lease ($/acre-yr)", value=1000.0,
                    min_value=0.0, max_value=5000.0, step=100.0, key="fi_land")
                fi_acres = st.number_input("Acres/MW", value=float(atb["acres_per_mw"]),
                    min_value=3.0, max_value=20.0, step=0.5, key="fi_acres")

            with col_b:
                st.markdown("**Revenue**")
                fi_ppa = st.number_input("PPA Price ($/MWh)", value=float(lbnl["ppa_median"]),
                    min_value=5.0, max_value=200.0, step=1.0, key="fi_ppa",
                    help=f"LBNL 2024 median for {lbnl['region']} (P25=${lbnl['ppa_p25']}, P75=${lbnl['ppa_p75']})")
                fi_esc = st.slider("PPA Escalator (%/yr)", min_value=0.0, max_value=3.0,
                    value=1.5, step=0.25, key="fi_esc")
                fi_term = st.slider("PPA Term (years)", min_value=10, max_value=30,
                    value=20, step=1, key="fi_term")
                fi_degrad = st.slider("Panel Degradation (%/yr)", min_value=0.2, max_value=1.0,
                    value=0.5, step=0.1, key="fi_degrad")
                st.markdown(
                    f"<small style='color:#94a3b8'>LBNL {lbnl['region']}: "
                    f"P25 ${lbnl['ppa_p25']}/MWh · Median ${lbnl['ppa_median']}/MWh · "
                    f"P75 ${lbnl['ppa_p75']}/MWh</small>", unsafe_allow_html=True)

            with col_c:
                st.markdown("**Financing & Tax**")
                fi_itc = st.slider("ITC Rate (%)", min_value=10, max_value=50, value=30,
                    step=5, key="fi_itc",
                    help="30% base ITC under IRA; +10% domestic content; +10% energy community")
                fi_debt_frac = st.slider("Debt Fraction (%)", min_value=30, max_value=85,
                    value=70, step=5, key="fi_debt_frac")
                fi_debt_rate = st.number_input("Debt Rate (%)", value=6.5, min_value=2.0,
                    max_value=15.0, step=0.25, format="%.2f", key="fi_debt_rate")
                fi_debt_term = st.slider("Debt Term (years)", min_value=10, max_value=25,
                    value=18, step=1, key="fi_debt_term")
                fi_discount = st.number_input("Discount Rate / WACC (%)", value=8.0,
                    min_value=3.0, max_value=20.0, step=0.5, format="%.1f", key="fi_discount")
                fi_fed_tax = st.number_input("Federal Tax Rate (%)", value=21.0,
                    min_value=0.0, max_value=40.0, step=1.0, key="fi_fed_tax")
                fi_tv_mult = st.number_input("Terminal Value (× EBITDA)", value=8.0,
                    min_value=0.0, max_value=20.0, step=0.5, key="fi_tv_mult")

        run_btn = st.button("Run Finance Model", type="primary", key="fi_run")

        if run_btn or "fi_result" not in st.session_state or st.session_state.get("fi_plant") != plant_id:
            with st.spinner("Running DCF model..."):
                try:
                    fi_result = run_finance_model(
                        capacity_mw=fi_capacity, annual_gen_mwh=fi_gen,
                        tracking_type=tracking_type, state=plant["state"],
                        ppa_price=fi_ppa, ppa_escalator=fi_esc/100, ppa_term=fi_term,
                        capex_per_wdc=fi_capex, opex_fixed_per_kw=fi_opex,
                        land_lease_per_acre=fi_land, acres_per_mw=fi_acres,
                        itc_rate=fi_itc/100, debt_fraction=fi_debt_frac/100,
                        debt_rate=fi_debt_rate/100, debt_term=fi_debt_term,
                        discount_rate=fi_discount/100, federal_tax_rate=fi_fed_tax/100,
                        terminal_value_mult=fi_tv_mult, degradation_rate=fi_degrad/100,
                    )
                    st.session_state["fi_result"] = fi_result
                    st.session_state["fi_plant"]  = plant_id
                except Exception as exc:
                    st.error(f"Finance model error: {exc}")
                    fi_result = None
        else:
            fi_result = st.session_state.get("fi_result")

        if fi_result:
            s     = fi_result["summary"]
            df_cf = fi_result["cashflows"]

            st.subheader("Key Metrics")
            m1,m2,m3,m4,m5,m6 = st.columns(6)
            m1.metric("Project IRR", f"{s['project_irr']:.1%}" if s["project_irr"] else "N/A",
                      help="Unlevered IRR (pre-financing)")
            m2.metric("Equity IRR",  f"{s['equity_irr']:.1%}"  if s["equity_irr"]  else "N/A",
                      help="Levered return on equity")
            m3.metric("NPV",         f"${s['npv_m']:.1f}M",
                      help=f"Net present value at {fi_discount:.1f}% WACC")
            m4.metric("LCOE",        f"${s['lcoe']:.1f}/MWh"   if s["lcoe"] else "N/A",
                      help="Levelised cost of energy (project-level, NREL convention)")
            m5.metric("Min DSCR",    f"{s['dscr_min']:.2f}x"   if s["dscr_min"] else "N/A",
                      help="Min debt service coverage ratio (lender covenant ≥1.20x)")
            m6.metric("Payback",     f"{s['payback_years']} yr" if s["payback_years"] else "N/A",
                      help="Year cumulative project CF turns positive")

            m1b,m2b,m3b,m4b = st.columns(4)
            m1b.metric("Total CapEx", f"${s['total_capex_m']:.0f}M")
            m2b.metric("ITC Credit",  f"${s['itc_credit_m']:.0f}M",
                       help=f"{fi_itc}% ITC (IRA)")
            m3b.metric("Debt",        f"${s['debt_m']:.0f}M",
                       help=f"{fi_debt_frac}% leverage at {fi_debt_rate:.2f}% for {fi_debt_term} yr")
            m4b.metric("Equity In",   f"${s['equity_in_m']:.0f}M",
                       help="Equity investment net of ITC")

            st.subheader("Annual Cash Flows")
            fig_cf = go.Figure()
            fig_cf.add_trace(go.Bar(x=df_cf["year"], y=df_cf["ebitda"]/1e6,
                name="EBITDA", marker_color="#22d3ee", opacity=0.85))
            fig_cf.add_trace(go.Bar(x=df_cf["year"], y=df_cf["debt_service"]/1e6,
                name="Debt Service", marker_color="#ef4444", opacity=0.85))
            fig_cf.add_trace(go.Bar(x=df_cf["year"], y=df_cf["tax"]/1e6,
                name="Tax", marker_color="#f59e0b", opacity=0.85))
            fig_cf.add_trace(go.Scatter(x=df_cf["year"], y=df_cf["project_cf"]/1e6,
                mode="lines+markers", name="Project CF",
                line=dict(color="#10b981", width=2.5), marker=dict(size=6)))
            fig_cf.add_trace(go.Scatter(x=df_cf["year"], y=df_cf["equity_cf"]/1e6,
                mode="lines+markers", name="Equity CF",
                line=dict(color="#a855f7", width=2, dash="dash"), marker=dict(size=5)))
            layout_cf = dict(CHART_LAYOUT)
            layout_cf["barmode"] = "group"
            layout_cf["xaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Year")
            layout_cf["yaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="$M")
            layout_cf["height"] = 380
            fig_cf.update_layout(**layout_cf)
            st.plotly_chart(fig_cf, use_container_width=True)

            col_dscr, col_cum = st.columns(2)
            with col_dscr:
                st.subheader("Debt Service Coverage Ratio")
                dscr_data = df_cf[df_cf["debt_service"] > 1_000].copy()
                fig_dscr = go.Figure()
                fig_dscr.add_trace(go.Bar(
                    x=dscr_data["year"], y=dscr_data["dscr"],
                    marker_color=["#ef4444" if v<1.0 else "#f59e0b" if v<1.2 else "#10b981"
                                  for v in dscr_data["dscr"]], name="DSCR"))
                fig_dscr.add_hline(y=1.20, line_color="white", line_dash="dash",
                    annotation_text="Lender covenant (1.20×)", annotation_position="bottom right")
                fig_dscr.add_hline(y=1.00, line_color="#ef4444", line_dash="dot")
                layout_dscr = dict(CHART_LAYOUT)
                layout_dscr["xaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Year")
                layout_dscr["yaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="DSCR (×)")
                layout_dscr["height"] = 300
                layout_dscr["showlegend"] = False
                fig_dscr.update_layout(**layout_dscr)
                st.plotly_chart(fig_dscr, use_container_width=True)
                if s["dscr_min"] and s["dscr_min"] < 1.20:
                    st.warning(f"Min DSCR {s['dscr_min']:.2f}x is below the lender covenant of 1.20×.")

            with col_cum:
                st.subheader("Cumulative Project Cash Flow")
                fig_cum = go.Figure()
                fig_cum.add_trace(go.Scatter(
                    x=df_cf["year"], y=df_cf["cum_project_cf"]/1e6,
                    fill="tozeroy", fillcolor="rgba(16,185,129,0.15)",
                    line=dict(color="#10b981", width=2.5), name="Cumulative Project CF"))
                fig_cum.add_hline(y=0, line_color="white", line_dash="dash")
                if s["payback_years"]:
                    fig_cum.add_vline(x=s["payback_years"], line_color="#f59e0b", line_dash="dot",
                        annotation_text=f"Payback yr {s['payback_years']}",
                        annotation_position="top left")
                layout_cum = dict(CHART_LAYOUT)
                layout_cum["xaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Year")
                layout_cum["yaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Cumulative CF ($M)")
                layout_cum["height"] = 300
                layout_cum["showlegend"] = False
                fig_cum.update_layout(**layout_cum)
                st.plotly_chart(fig_cum, use_container_width=True)

            st.subheader("Sensitivity Analysis")
            sens_param = st.selectbox("Vary parameter:",
                options=["ppa_price","capex_per_wdc","discount_rate","debt_fraction","itc_rate"],
                format_func=lambda x: {"ppa_price":"PPA Price ($/MWh)",
                    "capex_per_wdc":"CapEx ($/Wdc)","discount_rate":"Discount Rate (WACC)",
                    "debt_fraction":"Debt Fraction","itc_rate":"ITC Rate"}.get(x,x),
                key="fi_sens_param")

            _sens_ranges = {
                "ppa_price":     [fi_ppa*f for f in (0.70,0.80,0.90,1.00,1.10,1.20,1.30)],
                "capex_per_wdc": [fi_capex*f for f in (0.80,0.90,1.00,1.10,1.20,1.30)],
                "discount_rate": [r/100 for r in (5,6,7,8,9,10,12)],
                "debt_fraction": [f/100 for f in (40,50,60,70,80)],
                "itc_rate":      [r/100 for r in (0,10,20,30,40,50)],
            }
            _base = dict(capacity_mw=fi_capacity, annual_gen_mwh=fi_gen,
                tracking_type=tracking_type, state=plant["state"],
                ppa_price=fi_ppa, ppa_escalator=fi_esc/100, ppa_term=fi_term,
                capex_per_wdc=fi_capex, opex_fixed_per_kw=fi_opex,
                land_lease_per_acre=fi_land, acres_per_mw=fi_acres,
                itc_rate=fi_itc/100, debt_fraction=fi_debt_frac/100,
                debt_rate=fi_debt_rate/100, debt_term=fi_debt_term,
                discount_rate=fi_discount/100, federal_tax_rate=fi_fed_tax/100,
                terminal_value_mult=fi_tv_mult, degradation_rate=fi_degrad/100)

            with st.spinner("Computing sensitivity..."):
                try:
                    from finance import sensitivity_table
                    sens_df = sensitivity_table(_base, sens_param, _sens_ranges[sens_param])
                    _sfmt = {"ppa_price":lambda v:f"${v:.0f}/MWh",
                             "capex_per_wdc":lambda v:f"${v:.2f}/Wdc",
                             "discount_rate":lambda v:f"{v:.0%}",
                             "debt_fraction":lambda v:f"{v:.0%}",
                             "itc_rate":lambda v:f"{v:.0%}"}
                    if sens_param in _sfmt:
                        sens_df[sens_param] = sens_df[sens_param].apply(_sfmt[sens_param])
                    _slabel = {"ppa_price":"PPA Price","capex_per_wdc":"CapEx",
                               "discount_rate":"Discount Rate","debt_fraction":"Debt Fraction",
                               "itc_rate":"ITC Rate"}
                    sens_df.columns = [_slabel.get(c,c.replace("_"," ").title()) for c in sens_df.columns]
                    st.dataframe(sens_df, use_container_width=True, hide_index=True)
                except Exception as exc:
                    st.warning(f"Sensitivity table error: {exc}")

            with st.expander("📊 P50 / P90 Probabilistic Scenarios", expanded=False):
                st.markdown(
                    "**P50** = base-case (expected) generation. "
                    "**P90** = conservative scenario — 10th-percentile outcome, calculated as "
                    "P50 × (1 − 1.282 × σ), where σ is the one-sigma resource uncertainty."
                )
                p90_unc = st.slider("Resource Uncertainty σ (%)", 4, 15, 8, step=1,
                                    key="p90_unc",
                                    help="Typical NREL value: 8%. Desert SW may be lower (~5%), cloudy regions higher.")
                try:
                    from finance import run_p50_p90
                    with st.spinner("Running P50 / P90 scenarios…"):
                        _p5090 = run_p50_p90(
                            capacity_mw=fi_capacity, annual_gen_mwh=fi_gen,
                            resource_uncertainty=p90_unc / 100,
                            **{k: v for k, v in _base.items()
                               if k not in ("capacity_mw", "annual_gen_mwh")},
                        )
                    _s50 = _p5090["p50"]["summary"]
                    _s90 = _p5090["p90"]["summary"]
                    st.caption(
                        f"P50 generation: **{_p5090['p50_gen_mwh']:,.0f} MWh/yr**  |  "
                        f"P90 generation: **{_p5090['p90_gen_mwh']:,.0f} MWh/yr**  "
                        f"(−{(_p5090['p50_gen_mwh']-_p5090['p90_gen_mwh'])/_p5090['p50_gen_mwh']*100:.1f}%)"
                    )
                    _pc1, _pc2, _pc3, _pc4 = st.columns(4)
                    _pc1.metric("Project IRR — P50",
                                f"{_s50['project_irr']:.1%}" if _s50.get('project_irr') else "N/A")
                    _pc1.metric("Project IRR — P90",
                                f"{_s90['project_irr']:.1%}" if _s90.get('project_irr') else "N/A",
                                delta=f"{(_s90['project_irr']-_s50['project_irr'])*100:+.1f}pp"
                                if _s50.get('project_irr') and _s90.get('project_irr') else None,
                                delta_color="inverse")
                    _pc2.metric("NPV — P50", f"${_s50['npv_m']:.1f}M")
                    _pc2.metric("NPV — P90", f"${_s90['npv_m']:.1f}M",
                                delta=f"${_s90['npv_m']-_s50['npv_m']:+.1f}M",
                                delta_color="inverse")
                    _pc3.metric("LCOE — P50", f"${_s50['lcoe']:.1f}/MWh" if _s50.get('lcoe') else "N/A")
                    _pc3.metric("LCOE — P90", f"${_s90['lcoe']:.1f}/MWh" if _s90.get('lcoe') else "N/A",
                                delta=f"${(_s90['lcoe'] or 0)-(_s50['lcoe'] or 0):+.1f}",
                                delta_color="inverse")
                    _pc4.metric("DSCR Min — P50", f"{_s50['dscr_min']:.2f}x" if _s50.get('dscr_min') else "N/A")
                    _pc4.metric("DSCR Min — P90", f"{_s90['dscr_min']:.2f}x" if _s90.get('dscr_min') else "N/A",
                                delta=f"{(_s90['dscr_min'] or 0)-(_s50['dscr_min'] or 0):+.2f}",
                                delta_color="inverse")
                    # Comparison bar chart
                    _cmp = _p5090["comparison"]
                    _chart_metrics = ["IRR (Project)", "NPV ($M)", "LCOE ($/MWh)", "DSCR Min"]
                    _cmp_chart = _cmp[_cmp["metric"].isin(_chart_metrics)].copy()
                    if not _cmp_chart.empty:
                        _fig_cmp = go.Figure()
                        _fig_cmp.add_trace(go.Bar(
                            name="P50", x=_cmp_chart["metric"],
                            y=[float(v) if v is not None else 0 for v in _cmp_chart["p50"]],
                            marker_color="#10b981",
                        ))
                        _fig_cmp.add_trace(go.Bar(
                            name="P90", x=_cmp_chart["metric"],
                            y=[float(v) if v is not None else 0 for v in _cmp_chart["p90"]],
                            marker_color="#f59e0b",
                        ))
                        _fig_cmp.update_layout(
                            barmode="group", height=300, template="plotly_dark",
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            margin=dict(l=0,r=0,t=20,b=0),
                            legend=dict(orientation="h", y=1.08, bgcolor="rgba(0,0,0,0)"),
                            yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                        )
                        st.plotly_chart(_fig_cmp, use_container_width=True)
                except Exception as _exc:
                    st.warning(f"P50/P90 error: {_exc}")

            with st.expander("Full Annual Cash Flow Table"):
                display_cols = ["year","generation_mwh","ppa_price","revenue","opex","ebitda",
                    "depreciation","interest","principal","debt_service","tax",
                    "project_cf","equity_cf","dscr"]
                display_cols = [c for c in display_cols if c in df_cf.columns]
                fmt_cf = df_cf[display_cols].copy()
                for mc in ["revenue","opex","ebitda","depreciation","interest",
                           "principal","debt_service","tax","project_cf","equity_cf"]:
                    if mc in fmt_cf.columns:
                        fmt_cf[mc] = (fmt_cf[mc]/1e6).map("${:.2f}M".format)
                if "ppa_price" in fmt_cf.columns:
                    fmt_cf["ppa_price"] = fmt_cf["ppa_price"].map("${:.2f}".format)
                if "generation_mwh" in fmt_cf.columns:
                    fmt_cf["generation_mwh"] = fmt_cf["generation_mwh"].map("{:,.0f}".format)
                if "dscr" in fmt_cf.columns:
                    fmt_cf["dscr"] = fmt_cf["dscr"].apply(
                        lambda v: f"{v:.2f}x" if v is not None and str(v)!="None" else "—")
                fmt_cf.columns = [c.replace("_"," ").title() for c in fmt_cf.columns]
                st.dataframe(fmt_cf, use_container_width=True, hide_index=True)

# ===========================================================================
# ── REVENUE
# ===========================================================================
elif nav == "💰  Revenue":
    st.markdown(f"<h1 style='color:#f1f5f9;margin-bottom:0.2rem;'>Revenue Tracking</h1><p style='color:#64748b;font-size:0.82rem;margin-top:0;'>{plant['plant_name']} · {plant['state']} · {plant['capacity_mw']:.0f} MW</p>", unsafe_allow_html=True)
    st.markdown(
        "Track whether the plant has met its monthly, quarterly, and annual revenue targets, "
        "compare revenue against day-ahead and real-time spot prices, and review hypotheses "
        "for why targets were or were not met."
    )

    _SEASONAL_WEIGHTS = {
        "Jan":0.055,"Feb":0.065,"Mar":0.085,"Apr":0.095,
        "May":0.100,"Jun":0.105,"Jul":0.105,"Aug":0.100,
        "Sep":0.090,"Oct":0.080,"Nov":0.065,"Dec":0.055,
    }

    with st.expander("Target Inputs", expanded=True):
        rt_col1, rt_col2 = st.columns([1, 2])

        with rt_col1:
            rt_ppa = st.number_input("PPA Price ($/MWh)", value=_rt_ppa_default,
                min_value=5.0, max_value=300.0, step=1.0, key="rt_ppa",
                help="Used to convert MWh generation into revenue dollars")
            rt_mode = st.radio("Target mode",
                ["Annual Budget", "Benchmark-Based", "Custom Monthly"], key="rt_mode")

        with rt_col2:
            _dim = [31,28,31,30,31,30,31,31,30,31,30,31]
            if rt_mode == "Annual Budget":
                _bench_ann = plant["capacity_mw"]*8760*plant["regional_benchmark"]*rt_ppa/1e6
                rt_annual_m = st.number_input("Annual Revenue Target ($M)",
                    value=round(_bench_ann,2), min_value=0.01, max_value=9999.0,
                    step=0.1, format="%.2f", key="rt_annual")
                rt_monthly_targets = [rt_annual_m*1e6*_SEASONAL_WEIGHTS[m] for m in month_labels]
                st.caption(f"Distributed by solar seasonality.")
            elif rt_mode == "Benchmark-Based":
                rt_bench_pct = st.slider("Target as % of Benchmark", 70, 110, 90,
                    step=5, key="rt_bench_pct")
                rt_monthly_targets = [
                    _cap_mw_val*d*24*_bench_cf_val*(rt_bench_pct/100)*rt_ppa
                    for d in _dim]
                st.metric("Implied Annual Target",
                    f"${sum(rt_monthly_targets)/1e6:.2f}M",
                    help=f"{rt_bench_pct}% of benchmark × ${rt_ppa}/MWh")
            else:
                st.markdown("**Monthly revenue targets ($)**")
                _cm_cols = st.columns(6)
                rt_monthly_targets = []
                for i, mon in enumerate(month_labels):
                    _def = _cap_mw_val*_dim[i]*24*_bench_cf_val*rt_ppa
                    val = _cm_cols[i%6].number_input(mon, value=round(_def,0),
                        min_value=0.0, step=1000.0, format="%.0f", key=f"rt_m_{i}")
                    rt_monthly_targets.append(val)

    rt_actual_rev    = [g*rt_ppa for g in _monthly_gen]
    rt_online_months = [g > 0 for g in _monthly_gen]

    rt_attainment = []
    for actual, target, online in zip(rt_actual_rev, rt_monthly_targets, rt_online_months):
        if not online:
            rt_attainment.append(None)
        elif target > 0:
            rt_attainment.append(actual/target)
        else:
            rt_attainment.append(None)

    _active  = [(a,t) for a,t,on in zip(rt_actual_rev,rt_monthly_targets,rt_online_months) if on]
    _n_met   = sum(1 for a,t in _active if a >= t)
    _n_miss  = sum(1 for a,t in _active if a < t)
    _n_total = len(_active)
    _ytd_act = sum(a for a,_ in _active)
    _ytd_tgt = sum(t for _,t in _active)
    _ytd_att = _ytd_act/_ytd_tgt if _ytd_tgt > 0 else 0

    k1,k2,k3,k4,k5 = st.columns(5)
    k1.metric("YTD Attainment", f"{_ytd_att:.1%}", delta=f"{(_ytd_att-1)*100:+.1f}pp vs target")
    k2.metric("YTD Actual Rev", f"${_ytd_act/1e6:.2f}M")
    k3.metric("YTD Target Rev", f"${_ytd_tgt/1e6:.2f}M")
    k4.metric("Months Target Met", f"{_n_met} / {_n_total}",
              delta=None if _n_miss==0 else f"{_n_miss} missed", delta_color="inverse")
    k5.metric("Avg Monthly Attainment",
              f"{sum(a for a in rt_attainment if a is not None)/max(_n_total,1):.1%}")

    st.subheader("Monthly Revenue: Actual vs Target")
    _bar_colors = []
    for att, on in zip(rt_attainment, rt_online_months):
        if not on or att is None: _bar_colors.append("#555555")
        elif att >= 1.0:          _bar_colors.append("#10b981")
        elif att >= 0.85:         _bar_colors.append("#f59e0b")
        else:                     _bar_colors.append("#ef4444")

    fig_rt = go.Figure()
    fig_rt.add_trace(go.Bar(x=month_labels, y=[a/1e3 for a in rt_actual_rev],
        name="Actual ($K)", marker_color=_bar_colors))
    fig_rt.add_trace(go.Scatter(x=month_labels, y=[t/1e3 for t in rt_monthly_targets],
        name="Target ($K)", mode="lines+markers",
        line=dict(color="#22d3ee", width=2.5), marker=dict(size=8, symbol="diamond")))
    fig_rt.add_trace(go.Scatter(
        x=month_labels,
        y=[(a/t*100 if t>0 and on else None)
           for a,t,on in zip(rt_actual_rev,rt_monthly_targets,rt_online_months)],
        name="Attainment %", mode="lines+markers", yaxis="y2",
        line=dict(color="white", width=1.5, dash="dot"), marker=dict(size=6)))
    fig_rt.add_hline(y=100, yref="y2", line_color="rgba(255,255,255,0.3)",
                     line_dash="dash", line_width=1)
    fig_rt.update_layout(
        barmode="overlay",
        yaxis=dict(title="Revenue ($K)", gridcolor="rgba(255,255,255,0.05)"),
        yaxis2=dict(title="Attainment %", overlaying="y", side="right",
                    ticksuffix="%", showgrid=False, range=[0,160]),
        height=380, template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.08, bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#1e2235", bordercolor="#8b5cf6", font_color="white"),
    )
    st.plotly_chart(fig_rt, use_container_width=True)

    st.subheader("Quarterly & Annual Summary")
    _quarters = {"Q1 (Jan–Mar)":[0,1,2],"Q2 (Apr–Jun)":[3,4,5],
                 "Q3 (Jul–Sep)":[6,7,8],"Q4 (Oct–Dec)":[9,10,11]}
    q_rows = []
    for qname, idxs in _quarters.items():
        q_act  = sum(rt_actual_rev[i]     for i in idxs)
        q_tgt  = sum(rt_monthly_targets[i] for i in idxs)
        q_on   = sum(1 for i in idxs if rt_online_months[i])
        q_att  = q_act/q_tgt if q_tgt > 0 else None
        q_rows.append({"Period":qname,
            "Target ($K)":f"${q_tgt/1e3:,.1f}K","Actual ($K)":f"${q_act/1e3:,.1f}K",
            "Variance ($K)":f"${(q_act-q_tgt)/1e3:+,.1f}K",
            "Attainment":f"{q_att:.1%}" if q_att else "N/A",
            "Status":("✅ Met" if q_att and q_att>=1.0 else "🟡 Close" if q_att and q_att>=0.85
                      else "❌ Missed" if q_att else "⏸ Offline" if q_on==0 else "⚠️ Partial")})
    ann_act = sum(rt_actual_rev); ann_tgt = sum(rt_monthly_targets)
    ann_att = ann_act/ann_tgt if ann_tgt > 0 else None
    q_rows.append({"Period":"📅 Full Year",
        "Target ($K)":f"${ann_tgt/1e3:,.1f}K","Actual ($K)":f"${ann_act/1e3:,.1f}K",
        "Variance ($K)":f"${(ann_act-ann_tgt)/1e3:+,.1f}K",
        "Attainment":f"{ann_att:.1%}" if ann_att else "N/A",
        "Status":("✅ Met" if ann_att and ann_att>=1.0 else "🟡 Close" if ann_att and ann_att>=0.85
                  else "❌ Missed" if ann_att else "N/A")})
    st.dataframe(pd.DataFrame(q_rows), use_container_width=True, hide_index=True)

    st.subheader("Revenue Hypothesis: Why Was the Target Met or Missed?")
    st.markdown("Automated attribution of the revenue gap across five drivers.")

    _offline_mo  = sum(1 for v in _monthly_gen if v == 0)
    _perf_data   = weather_data.get("performance", {})
    _weather_ano = _perf_data.get("weather_anomaly_pct", 0.0)
    _wn_pr       = _perf_data.get("weather_normalized_pr", float(plant["performance_ratio"]))
    _curt_rate   = rate_shared
    _degrad_pct  = degrad["degradation"]["total_degradation_pct"]
    _ppa_vs_da   = (rt_ppa - sum(_da_prices)/12)

    _rev_gap      = ann_tgt - ann_act
    _exp_ann_mwh  = sum(_expected_mwh)
    _act_ann_mwh  = sum(_monthly_gen)

    _partial_mwh  = sum(_expected_mwh[i] for i in range(12) if not rt_online_months[i])
    _partial_rev  = _partial_mwh * rt_ppa
    _active_exp   = sum(_expected_mwh[i] for i in range(12) if rt_online_months[i])
    _weather_rev  = _active_exp * (_weather_ano / 100) * rt_ppa
    _curt_rev     = _act_ann_mwh * (_curt_rate / 100) * rt_ppa / (1 - _curt_rate/100 + 1e-9)
    _equip_gap_cf = max(0.0, 1.0 - _wn_pr) if _wn_pr else 0.0
    _equip_rev    = _active_exp * _equip_gap_cf * rt_ppa
    _price_diff_rev = _act_ann_mwh * _ppa_vs_da

    _hyp_rows = []
    def _hyp_row(driver, gap_usd, direction, note):
        sign = "🟥 Miss" if gap_usd > 0 and direction=="miss" else (
               "🟩 Gain" if gap_usd > 0 and direction=="gain" else
               "🟩 Gain" if gap_usd < 0 and direction=="miss" else "—")
        return {"Driver": driver,
                "Revenue Impact ($K)": f"${abs(gap_usd)/1e3:,.1f}K",
                "Direction": sign,
                "Note": note}

    if _offline_mo > 0:
        _hyp_rows.append(_hyp_row(
            f"Partial-year operation ({_offline_mo} offline months)",
            _partial_rev, "miss",
            f"{_offline_mo} months with zero generation."))
    if abs(_weather_ano) > 1.0:
        _hyp_rows.append(_hyp_row(
            f"Weather / Irradiance ({_weather_ano:+.1f}% vs 15-yr avg)",
            abs(_weather_rev), "gain" if _weather_ano > 0 else "miss",
            f"2024 GHI was {_weather_ano:+.1f}% vs long-run average."))
    if _curt_rate > 0.5:
        _hyp_rows.append(_hyp_row(
            f"Grid Curtailment ({_curt_rate:.1f}%, {_plant_iso})",
            _curt_rev, "miss",
            f"~{_curt_rate:.1f}% of potential generation curtailed by grid operator."))
    if _equip_gap_cf > 0.02:
        _hyp_rows.append(_hyp_row(
            f"Equipment / Operational Gap (weather-normalised PR {_wn_pr:.0%})",
            _equip_rev, "miss",
            "After adjusting for weather, plant still underperforms benchmark."))
    if abs(_price_diff_rev) > 5_000:
        _hyp_rows.append(_hyp_row(
            f"PPA vs Day-Ahead Spread (PPA ${rt_ppa:.0f} vs DA avg ${sum(_da_prices)/12:.1f}/MWh)",
            abs(_price_diff_rev), "gain" if _ppa_vs_da > 0 else "miss",
            f"PPA is ${_ppa_vs_da:+.1f}/MWh {'above' if _ppa_vs_da>0 else 'below'} DA market."))
    if not _hyp_rows:
        _hyp_rows.append({"Driver":"No significant variance drivers identified",
            "Revenue Impact ($K)":"—","Direction":"—",
            "Note":"Plant performance and revenue are within expected range."})

    st.dataframe(pd.DataFrame(_hyp_rows), use_container_width=True, hide_index=True)

    _wf_labels  = [r["Driver"].split("(")[0].strip() for r in _hyp_rows]
    _wf_values  = []
    for r in _hyp_rows:
        val_k = float(r["Revenue Impact ($K)"].replace("$","").replace("K","").replace(",","") or 0)
        sign  = -1 if "Miss" in r["Direction"] else 1
        _wf_values.append(sign * val_k * 1e3)

    if _wf_values:
        fig_wf = go.Figure(go.Waterfall(
            orientation="v",
            measure=["relative"]*len(_wf_labels) + ["total"],
            x=_wf_labels + ["Net Variance"],
            y=_wf_values + [sum(_wf_values)],
            connector=dict(line=dict(color="rgba(255,255,255,0.3)")),
            decreasing=dict(marker_color="#ef4444"),
            increasing=dict(marker_color="#10b981"),
            totals=dict(marker_color="#22d3ee"),
            texttemplate="%{y:+$,.0f}", textposition="outside",
        ))
        layout_wf = dict(CHART_LAYOUT)
        layout_wf["yaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Revenue Impact ($)")
        layout_wf["height"] = 350
        layout_wf["title"] = "Revenue Gap Attribution Waterfall"
        fig_wf.update_layout(**layout_wf)
        st.plotly_chart(fig_wf, use_container_width=True)

    st.subheader("Price & Capacity Comparison: PPA vs Day-Ahead vs Real-Time")

    pc_col1, pc_col2, pc_col3 = st.columns(3)
    with pc_col1:
        pc_ppa = st.number_input("PPA Price ($/MWh)", value=rt_ppa,
            min_value=1.0, max_value=300.0, step=1.0, key="pc_ppa")
    with pc_col2:
        pc_da_adj = st.slider("DA Price Adjustment (%)", -30, 30, 0, step=1, key="pc_da_adj")
    with pc_col3:
        pc_rt_adj = st.slider("RT Price Adjustment (%)", -30, 30, 0, step=1, key="pc_rt_adj")

    _da_adj = [p*(1+pc_da_adj/100) for p in _da_prices]
    _rt_adj = [p*(1+pc_rt_adj/100) for p in _rt_prices]

    _rev_ppa = [g*pc_ppa for g in _monthly_gen]
    _rev_da  = [g*p for g,p in zip(_monthly_gen, _da_adj)]
    _rev_rt  = [g*p for g,p in zip(_monthly_gen, _rt_adj)]
    _rev_exp = [e*pc_ppa for e in _expected_mwh]

    _tot_ppa = sum(_rev_ppa); _tot_da = sum(_rev_da); _tot_rt = sum(_rev_rt)
    _tot_exp = sum(_rev_exp); _tot_act = sum(_monthly_gen)
    _tot_exp_mwh = sum(_expected_mwh)

    pc1,pc2,pc3,pc4,pc5 = st.columns(5)
    pc1.metric("Annual Rev @ PPA", f"${_tot_ppa/1e6:.2f}M")
    pc2.metric("Annual Rev @ DA",  f"${_tot_da/1e6:.2f}M",
               delta=f"${(_tot_da-_tot_ppa)/1e3:+,.0f}K vs PPA")
    pc3.metric("Annual Rev @ RT",  f"${_tot_rt/1e6:.2f}M",
               delta=f"${(_tot_rt-_tot_ppa)/1e3:+,.0f}K vs PPA")
    pc4.metric("Expected (benchmark)", f"${_tot_exp/1e6:.2f}M",
               delta=f"${(_tot_ppa-_tot_exp)/1e3:+,.0f}K actual vs expected")
    pc5.metric("Capacity vs Benchmark", f"{(_tot_act/_tot_exp_mwh*100) if _tot_exp_mwh else 0:.1f}%",
               delta=f"{_tot_act-_tot_exp_mwh:+,.0f} MWh")

    st.caption(f"ISO: **{_plant_iso}** | DA avg ${sum(_da_adj)/12:.1f} | RT avg ${sum(_rt_adj)/12:.1f} | PPA ${pc_ppa:.1f}/MWh")

    st.subheader("Monthly Revenue: PPA vs DA vs RT vs Expected")
    fig_pc = go.Figure()
    fig_pc.add_trace(go.Bar(x=month_labels, y=[v/1e3 for v in _rev_exp],
        name="Expected @ PPA (benchmark)",
        marker_color="rgba(139,92,246,0.20)",
        marker_line=dict(color="#8b5cf6", width=1.2)))
    fig_pc.add_trace(go.Scatter(x=month_labels, y=[v/1e3 for v in _rev_ppa],
        name=f"Actual @ PPA (${pc_ppa:.0f})", mode="lines+markers",
        line=dict(color="#10b981", width=2.5), marker=dict(size=7, symbol="circle")))
    fig_pc.add_trace(go.Scatter(x=month_labels, y=[v/1e3 for v in _rev_da],
        name="Actual @ DA", mode="lines+markers",
        line=dict(color="#22d3ee", width=2, dash="dash"), marker=dict(size=6, symbol="diamond")))
    fig_pc.add_trace(go.Scatter(x=month_labels, y=[v/1e3 for v in _rev_rt],
        name="Actual @ RT", mode="lines+markers",
        line=dict(color="#f59e0b", width=2, dash="dot"), marker=dict(size=6, symbol="square")))
    layout_pc = dict(CHART_LAYOUT)
    layout_pc["yaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Revenue ($K)")
    layout_pc["height"] = 380
    fig_pc.update_layout(**layout_pc)
    st.plotly_chart(fig_pc, use_container_width=True)

    st.subheader("Monthly Capacity Utilisation: Actual vs Benchmark")
    _cf_act   = [g/n*100 if n>0 else 0 for g,n in zip(_monthly_gen, _nameplate_mwh)]
    _cf_bench = [e/n*100 if n>0 else 0 for e,n in zip(_expected_mwh, _nameplate_mwh)]
    _cf_gap   = [max(0.0, b-a) for a,b in zip(_cf_act, _cf_bench)]
    fig_cap = go.Figure()
    fig_cap.add_trace(go.Bar(
        x=month_labels, y=_cf_act, name="Actual CF (%)",
        marker_color=["#10b981" if a>=b*0.85 else "#ef4444" for a,b in zip(_cf_act,_cf_bench)],
        opacity=0.9,
    ))
    fig_cap.add_trace(go.Bar(
        x=month_labels, y=_cf_gap, name="Shortfall vs Benchmark (pp)",
        marker_color="rgba(245,158,11,0.35)",
        marker_line=dict(color="#f59e0b", width=1),
    ))
    fig_cap.add_trace(go.Scatter(
        x=month_labels, y=_cf_bench, name="Benchmark CF (%)",
        mode="lines+markers",
        line=dict(color="#22d3ee", width=2.5),
        marker=dict(size=7, symbol="circle-open"),
    ))
    layout_cap = dict(CHART_LAYOUT)
    layout_cap["barmode"] = "stack"
    layout_cap["yaxis"] = dict(gridcolor="rgba(255,255,255,0.05)", showline=False, title="Capacity Factor (%)", ticksuffix="%")
    layout_cap["height"] = 340
    fig_cap.update_layout(**layout_cap)
    st.plotly_chart(fig_cap, use_container_width=True)

# ===========================================================================
# ── PORTFOLIO
# ===========================================================================
elif nav == "🗺  Portfolio":
    st.markdown(f"<h1 style='color:#f1f5f9;margin-bottom:0.2rem;'>Portfolio Overview</h1><p style='color:#64748b;font-size:0.82rem;margin-top:0;'>{plant['plant_name']} · {plant['state']} · {plant['capacity_mw']:.0f} MW</p>", unsafe_allow_html=True)

    port_col1, port_col2 = st.columns([1, 1])
    with port_col1:
        st.subheader("National Summary")
        nat = json.loads(get_portfolio_summary())
        n1,n2,n3 = st.columns(3)
        n1.metric("Total Plants",    f"{nat.get('total_plants','N/A'):,}" if isinstance(nat.get('total_plants'),int) else nat.get('total_plants','N/A'))
        n2.metric("Total Capacity",  f"{nat.get('total_capacity_mw',0):,.0f} MW")
        n3.metric("Avg CF",          f"{nat.get('avg_capacity_factor_pct','N/A')}")
        n4,n5 = st.columns(2)
        n4.metric("Underperformers", f"{nat.get('underperformer_count','N/A')} ({nat.get('underperformer_pct','N/A')})")
        n5.metric("Total Rev Gap",   f"{nat.get('total_revenue_gap','N/A')}")

    with port_col2:
        st.subheader(f"{plant['state']} State Summary")
        state_port = json.loads(get_portfolio_summary(state=plant["state"]))
        s1,s2,s3 = st.columns(3)
        s1.metric("Plants in State", f"{state_port.get('total_plants','N/A'):,}" if isinstance(state_port.get('total_plants'),int) else state_port.get('total_plants','N/A'))
        s2.metric("State Capacity",  f"{state_port.get('total_capacity_mw',0):,.0f} MW")
        s3.metric("State Avg CF",    f"{state_port.get('avg_capacity_factor_pct','N/A')}")

    st.subheader(f"Top Underperformers — {plant['state']}")
    under_raw = json.loads(search_plants(state=plant["state"], underperformers_only=True, limit=10))
    under_plants = under_raw.get("plants", [])
    if under_plants:
        under_df = pd.DataFrame(under_plants)
        display_cols = [c for c in ["plant_name","capacity_mw","capacity_factor_pct","performance_ratio_pct","performance_category","revenue_gap_usd"] if c in under_df.columns]
        st.dataframe(under_df[display_cols], use_container_width=True, hide_index=True)
    else:
        st.info("No underperformers found.")

    st.subheader("Capacity Factor Distribution")
    state_plants = plants_df[plants_df["state"] == plant["state"]]
    fig_port = go.Figure()
    fig_port.add_trace(go.Histogram(x=state_plants["capacity_factor"], nbinsx=25,
        marker_color="#8b5cf6", opacity=0.8, name="All plants"))
    fig_port.add_vline(x=float(plant["capacity_factor"]), line_color="#f59e0b", line_width=2,
        annotation_text="This plant", annotation_position="top right",
        annotation_font_color="#f59e0b")
    fig_port.add_vline(x=float(plant["regional_benchmark"]), line_color="#10b981", line_dash="dash", line_width=2,
        annotation_text="Benchmark", annotation_position="top left",
        annotation_font_color="#10b981")
    fig_port.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=300, margin=dict(l=0,r=0,t=30,b=0),
        xaxis=dict(title="Capacity Factor", tickformat=".0%", gridcolor="rgba(255,255,255,0.04)"),
        yaxis=dict(title="Plant Count", gridcolor="rgba(255,255,255,0.04)"),
        bargap=0.1)
    st.plotly_chart(fig_port, use_container_width=True)

    # ── Agent Insights (ReAct Learn step) ──────────────────────────────────
    st.subheader("🤖 Agent Insights")

    @st.cache_data(ttl=60)
    def _load_agent_log():
        _p = ROOT / "data" / "agent_log.json"
        if not _p.exists():
            return []
        try:
            with open(_p, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return []

    _log = _load_agent_log()
    if len(_log) < 3:
        st.info("No agent history yet — start chatting with the AI assistant to build insights here.")
    else:
        _ai1, _ai2, _ai3 = st.columns(3)
        _n_pos = sum(1 for e in _log if e.get("feedback") == "positive")
        _n_neg = sum(1 for e in _log if e.get("feedback") == "negative")
        _n_nul = sum(1 for e in _log if e.get("feedback") is None)
        _ai1.metric("Total Diagnoses", len(_log))
        _ai2.metric("👍 Helpful", _n_pos, delta=f"👎 {_n_neg} not helpful" if _n_neg else None)
        _ai3.metric("Awaiting Feedback", _n_nul)

        # Most diagnosed plants
        from collections import Counter as _Counter
        _plant_counts = _Counter(e.get("plant_name","Unknown") for e in _log)
        _top_plants = _plant_counts.most_common(5)
        _ai_col1, _ai_col2 = st.columns(2)
        with _ai_col1:
            st.markdown("**Most Diagnosed Plants**")
            for _pn, _cnt in _top_plants:
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;padding:0.25rem 0.5rem;"
                    f"border-bottom:1px solid rgba(255,255,255,0.06);'>"
                    f"<span style='color:#cbd5e1'>{_pn}</span>"
                    f"<span style='color:#8b5cf6;font-weight:700'>{_cnt}×</span></div>",
                    unsafe_allow_html=True
                )
        with _ai_col2:
            st.markdown("**Tool Usage Frequency**")
            _tool_counts = _Counter(t for e in _log for t in e.get("tools_used", []))
            if _tool_counts:
                _tc_df = pd.DataFrame(_tool_counts.most_common(8), columns=["Tool", "Uses"])
                _fig_tools = go.Figure(go.Bar(
                    x=_tc_df["Uses"], y=_tc_df["Tool"],
                    orientation="h", marker_color="#8b5cf6",
                ))
                _fig_tools.update_layout(
                    height=220, template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(l=0,r=0,t=5,b=0),
                    xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                    yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                )
                st.plotly_chart(_fig_tools, use_container_width=True)

        st.markdown("**Recent Diagnoses**")
        _recent = _log[-5:][::-1]
        _rec_rows = []
        for _e in _recent:
            _fb = _e.get("feedback")
            _fb_icon = "👍" if _fb == "positive" else ("👎" if _fb == "negative" else "⏳")
            _ts = _e.get("timestamp","")[:16].replace("T"," ")
            _rec_rows.append({
                "Time": _ts,
                "Plant": _e.get("plant_name",""),
                "Tools Used": ", ".join(_e.get("tools_used", [])),
                "Feedback": _fb_icon,
            })
        st.dataframe(pd.DataFrame(_rec_rows), use_container_width=True, hide_index=True)
