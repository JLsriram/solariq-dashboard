"""
SolarIQ — External / Investor Dashboard
========================================
Polished single-page view for external stakeholders.
"""

import sys, json
from datetime import date
from pathlib import Path

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from tools import (
    _get_loader, get_generation_history, get_regional_benchmark,
    calculate_revenue_impact, analyze_weather_impact, analyze_curtailment_risk,
    analyze_degradation,
)

try:
    from finance import get_ppa_default
    FINANCE_OK = True
except Exception:
    FINANCE_OK = False

# Page config
st.set_page_config(page_title="SolarIQ — Plant Report", page_icon="☀️",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.stApp { background: #0b0d1a; }
.block-container { padding: 1.5rem 2rem 3rem !important; max-width: 1200px; }
section[data-testid="stSidebar"] { background: #10122a !important; border-right: 1px solid rgba(139,92,246,0.15); }
section[data-testid="stSidebar"] .block-container { padding: 1.2rem 0.8rem !important; }
h1 { color: #f1f5f9 !important; font-size: 1.5rem !important; font-weight: 700 !important; letter-spacing: -0.02em; }
h2 { color: #e2e8f0 !important; font-size: 1.15rem !important; font-weight: 600 !important; }
h3 { color: #cbd5e1 !important; font-size: 1rem !important; font-weight: 600 !important; }
p, .stMarkdown p { color: #94a3b8; }
[data-testid="stMetric"] { background: #161929 !important; border: 1px solid rgba(255,255,255,0.07) !important; border-radius: 12px !important; padding: 0.9rem 1rem !important; }
[data-testid="stMetricLabel"] > div { color: #94a3b8 !important; font-size: 0.72rem !important; font-weight: 600 !important; text-transform: uppercase !important; letter-spacing: 0.05em !important; }
[data-testid="stMetricValue"] > div { color: #f1f5f9 !important; font-size: 1.35rem !important; font-weight: 700 !important; }
.stButton > button { background: linear-gradient(135deg,#7c3aed,#6d28d9) !important; color: white !important; border: none !important; border-radius: 8px !important; font-weight: 600 !important; }
hr { border-color: rgba(255,255,255,0.08) !important; margin: 1rem 0 !important; }
[data-testid="stSelectbox"] > div > div { background: #161929 !important; border-color: rgba(255,255,255,0.1) !important; color: #f1f5f9 !important; border-radius: 8px !important; }
[data-testid="stDataFrame"] { border-radius: 10px !important; overflow: hidden; border: 1px solid rgba(255,255,255,0.07) !important; }
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-thumb { background: rgba(139,92,246,0.4); border-radius: 999px; }
</style>
""", unsafe_allow_html=True)

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_plants():
    return _get_loader().df.copy()

plants_df = load_plants()

# ── Sidebar — plant selector only ────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:0.5rem 0 1rem;'>
      <div style='font-size:1.2rem;font-weight:800;color:#f1f5f9;letter-spacing:-0.02em;'>☀️ SolarIQ</div>
      <div style='font-size:0.7rem;color:#22d3ee;font-weight:600;letter-spacing:0.1em;text-transform:uppercase;'>Investor Report</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='font-size:0.7rem;font-weight:600;color:#64748b;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.4rem;'>Select Plant</div>", unsafe_allow_html=True)

    states_avail = sorted(plants_df["state"].dropna().unique())
    default_idx = states_avail.index("TX") if "TX" in states_avail else 0
    sel_state = st.selectbox("State", states_avail, index=default_idx, label_visibility="collapsed", key="ext_state")

    counties = sorted(plants_df[plants_df["state"]==sel_state]["county"].dropna().unique())
    sel_county = st.selectbox("County", ["All"]+counties, label_visibility="collapsed", key="ext_county")

    mask = plants_df["state"]==sel_state
    if sel_county != "All":
        mask &= plants_df["county"]==sel_county
    county_plants = plants_df[mask].sort_values("plant_name")
    plant_opts = {f"{r['plant_name']} ({int(r['plant_id'])}) — {r['capacity_mw']:.0f} MW": int(r["plant_id"])
                  for _, r in county_plants.iterrows()}
    if not plant_opts:
        st.warning("No plants found."); st.stop()
    sel_label = st.selectbox("Plant", list(plant_opts.keys()), label_visibility="collapsed", key="ext_plant")
    plant_id = plant_opts[sel_label]

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:0.72rem;color:#64748b;'>Report date: {date.today().strftime('%B %d, %Y')}</div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.72rem;color:#64748b;margin-top:0.3rem;'>Confidential — For authorized recipients only</div>", unsafe_allow_html=True)

# ── Load plant data ───────────────────────────────────────────────────────────
plant  = plants_df[plants_df["plant_id"]==plant_id].iloc[0]
gen    = json.loads(get_generation_history(plant_id))
rev    = json.loads(calculate_revenue_impact(plant_id))
bench  = json.loads(get_regional_benchmark(plant["state"]))
weather_data = json.loads(analyze_weather_impact(plant_id))
perf   = weather_data.get("performance", {})
degrad = json.loads(analyze_degradation(plant_id))
tech   = degrad.get("technology", {})

lbnl   = get_ppa_default(plant["state"]) if FINANCE_OK else {"ppa_median":40.0,"region":"N/A"}

monthly_cols  = ["gen_jan","gen_feb","gen_mar","gen_apr","gen_may","gen_jun",
                 "gen_jul","gen_aug","gen_sep","gen_oct","gen_nov","gen_dec"]
month_labels  = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
_monthly_gen  = [float(plant[c]) if pd.notna(plant[c]) else 0.0 for c in monthly_cols]
_dim          = [31,28,31,30,31,30,31,31,30,31,30,31]
_cap_mw       = float(plant["capacity_mw"])
_bench_cf     = float(plant["regional_benchmark"])
_exp_mwh      = [_cap_mw * d * 24 * _bench_cf for d in _dim]
pr            = float(plant["performance_ratio"])
_ppa          = float(lbnl["ppa_median"])
_iso_map      = {"TX":"ERCOT","CA":"CAISO","NY":"NYISO","MA":"ISO-NE","CT":"ISO-NE",
                 "PA":"PJM","OH":"PJM","NJ":"PJM","VA":"PJM","NC":"PJM",
                 "MN":"MISO","WI":"MISO","IA":"MISO","MO":"MISO",
                 "KS":"SPP","OK":"SPP","NE":"SPP",
                 "AZ":"WECC","NV":"WECC","NM":"WECC","CO":"WECC","UT":"WECC",
                 "FL":"SERC","GA":"SERC","SC":"SERC","AL":"SERC","TN":"SERC"}
_iso          = _iso_map.get(plant["state"], "SERC")
_age          = int(plant["plant_age"]) if pd.notna(plant.get("plant_age")) else "N/A"

# ── 1. Plant header ───────────────────────────────────────────────────────────
_badge_map = {
    "Critical":     ("rgba(239,68,68,0.15)",  "#f87171", "#ef4444"),
    "Underperformer":("rgba(245,158,11,0.15)","#fbbf24","#f59e0b"),
    "Normal":       ("rgba(16,185,129,0.15)", "#34d399","#10b981"),
    "Above Average":("rgba(59,130,246,0.15)", "#93c5fd","#3b82f6"),
    "Exceptional":  ("rgba(139,92,246,0.15)","#c4b5fd","#8b5cf6"),
}
_pc       = plant["performance_category"]
_bg,_fc,_bc = _badge_map.get(_pc, _badge_map["Normal"])
_op_year  = int(plant["operating_year"]) if pd.notna(plant.get("operating_year")) else "N/A"

st.markdown(f"""
<div style='background:linear-gradient(135deg,#161929,#1e2240);border:1px solid rgba(139,92,246,0.2);border-radius:18px;padding:1.6rem 2rem;margin-bottom:1.2rem;'>
  <div style='display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:1rem;'>
    <div>
      <div style='font-size:1.6rem;font-weight:800;color:#f1f5f9;letter-spacing:-0.02em;'>{plant["plant_name"]}</div>
      <div style='color:#94a3b8;font-size:0.88rem;margin-top:0.3rem;'>{plant["county"]}, {plant["state"]} &nbsp;·&nbsp; {_cap_mw:.0f} MW nameplate &nbsp;·&nbsp; Online {_op_year} &nbsp;·&nbsp; {_iso} &nbsp;·&nbsp; {tech.get("tracking_type","N/A")}</div>
    </div>
    <div style='text-align:right;'>
      <span style='display:inline-block;padding:0.35rem 1.1rem;border-radius:999px;font-size:0.75rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;background:{_bg};color:{_fc};border:1px solid {_bc};'>{_pc}</span>
      <div style='color:#f1f5f9;font-size:2rem;font-weight:800;margin-top:0.4rem;'>{pr:.0%}</div>
      <div style='color:#94a3b8;font-size:0.78rem;'>Performance Ratio</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── 2. Four gradient KPI cards ────────────────────────────────────────────────
_ann_rev   = sum(_monthly_gen) * _ppa / 1e6
_exp_rev   = sum(_exp_mwh)    * _ppa / 1e6
_rev_att   = _ann_rev / _exp_rev if _exp_rev > 0 else 0
_gap_usd   = float(rev.get("annual_revenue_gap_usd", 0))

# Load ISO prices for PPA vs market comparison
try:
    _iso_prices = pd.read_csv(ROOT / "data" / "iso_da_rt_prices.csv")
    _iso_row    = _iso_prices[_iso_prices["iso"] == _iso]
    _da_avg     = float(_iso_row["da_price_mwh"].mean()) if len(_iso_row) == 12 else _ppa
except Exception:
    _da_avg = _ppa
_ppa_vs_mkt = _ppa - _da_avg  # positive = PPA above market (favourable for seller)

# Plant health score (0-100)
_wn_pr    = perf.get("weather_normalized_pr", pr)
_degrad_p = degrad["degradation"]["total_degradation_pct"] if "degradation" in degrad else 0
_health   = max(0, min(100, int(_wn_pr * 70 + (1 - _degrad_p/100) * 20 + (min(_age,25)/25 if isinstance(_age,int) else 0.5) * 10)))

def _kpi_card(label, value, sub, grad):
    return f"""<div style='background:linear-gradient(135deg,{grad});border-radius:14px;padding:1.2rem 1.4rem;color:white;height:100%;min-height:110px;'>
      <div style='font-size:0.68rem;font-weight:700;opacity:0.85;text-transform:uppercase;letter-spacing:0.1em;'>{label}</div>
      <div style='font-size:1.8rem;font-weight:800;line-height:1.1;margin:0.3rem 0;'>{value}</div>
      <div style='font-size:0.75rem;opacity:0.82;'>{sub}</div>
    </div>"""

c1,c2,c3,c4 = st.columns(4)
_rev_grad = "#059669,#34d399" if _rev_att>=0.9 else ("#d97706,#fbbf24" if _rev_att>=0.7 else "#dc2626,#f87171")
_cf_grad  = "#0891b2,#22d3ee" if pr>=0.9 else ("#d97706,#fbbf24" if pr>=0.7 else "#dc2626,#f87171")
_mkt_grad = "#059669,#34d399" if _ppa_vs_mkt>=0 else "#dc2626,#f87171"
_hlth_grad= "#1e40af,#3b82f6" if _health>=80 else ("#d97706,#fbbf24" if _health>=60 else "#dc2626,#f87171")

c1.markdown(_kpi_card("Revenue Delivered", f"${_ann_rev:.2f}M", f"Target ${_exp_rev:.2f}M · {_rev_att:.0%} attainment", _rev_grad), unsafe_allow_html=True)
c2.markdown(_kpi_card("Capacity Factor", f"{float(plant['capacity_factor']):.1%}", f"Benchmark {_bench_cf:.1%} · Ratio {pr:.0%}", _cf_grad), unsafe_allow_html=True)
c3.markdown(_kpi_card("PPA vs Spot Market", f"${_ppa_vs_mkt:+.1f}/MWh", f"PPA ${_ppa:.0f} vs {_iso} DA avg ${_da_avg:.0f}/MWh", _mkt_grad), unsafe_allow_html=True)
c4.markdown(_kpi_card("Plant Health Score", f"{_health}/100", f"Weather-norm PR {_wn_pr:.0%} · Degradation {_degrad_p:.1f}%", _hlth_grad), unsafe_allow_html=True)

st.markdown("<div style='margin:0.8rem 0;'></div>", unsafe_allow_html=True)

# ── 3. Two charts ─────────────────────────────────────────────────────────────
ch1, ch2 = st.columns(2)

_tgt_rev_mo = [e * _ppa for e in _exp_mwh]
_act_rev_mo = [g * _ppa for g in _monthly_gen]
_att_mo     = [(a/t if t>0 and g>0 else None) for a,t,g in zip(_act_rev_mo,_tgt_rev_mo,_monthly_gen)]

_chart_layout = dict(
    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    height=280, margin=dict(l=0,r=0,t=30,b=0),
    xaxis=dict(gridcolor="rgba(255,255,255,0.04)", showline=False),
    yaxis=dict(gridcolor="rgba(255,255,255,0.04)", showline=False),
    legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"),
    hovermode="x unified",
    hoverlabel=dict(bgcolor="#1e2235", bordercolor="#8b5cf6", font_color="white"),
)

with ch1:
    st.markdown("<div style='font-size:0.82rem;font-weight:600;color:#94a3b8;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.4rem;'>Monthly Revenue ($K)</div>", unsafe_allow_html=True)
    fig1 = go.Figure()
    fig1.add_trace(go.Bar(x=month_labels, y=[v/1e3 for v in _act_rev_mo], name="Actual",
        marker_color=["#10b981" if (att or 0)>=0.9 else "#f59e0b" if (att or 0)>=0.7 else "#ef4444" if att else "#374151"
                      for att in _att_mo], opacity=0.9))
    fig1.add_trace(go.Scatter(x=month_labels, y=[v/1e3 for v in _tgt_rev_mo], name="Target",
        mode="lines+markers", line=dict(color="#8b5cf6", width=2.5),
        marker=dict(size=6, symbol="diamond")))
    fig1.update_layout(**_chart_layout)
    st.plotly_chart(fig1, use_container_width=True)

with ch2:
    st.markdown("<div style='font-size:0.82rem;font-weight:600;color:#94a3b8;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.4rem;'>Performance vs State Benchmark</div>", unsafe_allow_html=True)
    _state_plants = load_plants()
    _sp = _state_plants[_state_plants["state"] == plant["state"]]
    _sp_sample = _sp.nlargest(12, "capacity_mw")  # top 12 by capacity for readability
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        x=[f"{r['plant_name'][:18]}…" if len(r['plant_name'])>18 else r['plant_name'] for _,r in _sp_sample.iterrows()],
        y=[float(r["capacity_factor"]) for _,r in _sp_sample.iterrows()],
        marker_color=["#8b5cf6" if int(r["plant_id"])==plant_id else
                      ("#10b981" if float(r["capacity_factor"]) >= _bench_cf else "#ef4444")
                      for _,r in _sp_sample.iterrows()],
        opacity=0.85, name="Capacity Factor",
    ))
    fig2.add_hline(y=_bench_cf, line_color="#22d3ee", line_dash="dash", line_width=2,
                   annotation_text=f"Benchmark {_bench_cf:.0%}", annotation_font_color="#22d3ee")
    fig2.update_layout(**{**_chart_layout,
        "yaxis": dict(tickformat=".0%", gridcolor="rgba(255,255,255,0.04)", showline=False),
        "xaxis": dict(tickfont=dict(size=9), gridcolor="rgba(255,255,255,0.04)", showline=False)})
    st.plotly_chart(fig2, use_container_width=True)

st.markdown("<div style='margin:0.4rem 0;'></div>", unsafe_allow_html=True)

# ── 4. Key findings ───────────────────────────────────────────────────────────
st.markdown("<div style='font-size:0.82rem;font-weight:600;color:#94a3b8;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.6rem;'>Key Findings</div>", unsafe_allow_html=True)

_findings = []
_offline = sum(1 for g in _monthly_gen if g == 0)
if _offline >= 3:
    _findings.append(("🔵", "Commissioning Year",
        f"Plant recorded zero generation in {_offline} months, consistent with a partial commissioning year. "
        "Annual performance metrics should be interpreted on a normalised basis."))
_weather_ano = perf.get("weather_anomaly_pct", 0)
if abs(_weather_ano) > 1.5:
    direction = "above" if _weather_ano > 0 else "below"
    _findings.append(("🌤", f"Weather {'Tailwind' if _weather_ano>0 else 'Headwind'}",
        f"2024 solar irradiance was {abs(_weather_ano):.1f}% {direction} the 15-year average, "
        f"{'boosting' if _weather_ano>0 else 'suppressing'} generation by an estimated "
        f"${abs(_weather_ano/100 * _ann_rev * 1e6)/1e3:,.0f}K."))
if pr < 0.85 and _offline < 3 and _wn_pr < 0.85:
    _findings.append(("⚡", "Equipment or Operational Gap",
        f"After adjusting for weather, the plant's performance ratio remains {_wn_pr:.0%}. "
        "The residual gap is not explained by external factors — an operational review is recommended."))
if _ppa_vs_mkt > 2:
    _findings.append(("💚", "Favourable PPA Position",
        f"The contracted PPA price of ${_ppa:.0f}/MWh is ${_ppa_vs_mkt:.1f} above the {_iso} "
        f"day-ahead average of ${_da_avg:.0f}/MWh, providing downside protection against market price risk."))
elif _ppa_vs_mkt < -2:
    _findings.append(("📉", "Below-Market PPA",
        f"The PPA at ${_ppa:.0f}/MWh is ${abs(_ppa_vs_mkt):.1f} below the {_iso} spot average. "
        "Consider renegotiation at contract renewal."))
if not _findings:
    _findings.append(("✅", "No Material Issues",
        "The plant is operating within expected parameters. Performance, revenue, and market positioning are satisfactory."))

_find_cols = st.columns(min(len(_findings), 3))
for i, (icon, title, desc) in enumerate(_findings[:3]):
    _find_cols[i].markdown(f"""
    <div style='background:#161929;border:1px solid rgba(255,255,255,0.07);border-radius:12px;padding:1rem 1.1rem;height:100%;'>
      <div style='font-size:1.2rem;margin-bottom:0.4rem;'>{icon}</div>
      <div style='color:#f1f5f9;font-size:0.87rem;font-weight:700;margin-bottom:0.3rem;'>{title}</div>
      <div style='color:#94a3b8;font-size:0.78rem;line-height:1.5;'>{desc}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='margin:0.8rem 0;'></div>", unsafe_allow_html=True)

# ── 5. Recommended actions ────────────────────────────────────────────────────
st.markdown("<div style='font-size:0.82rem;font-weight:600;color:#94a3b8;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.6rem;'>Recommended Actions</div>", unsafe_allow_html=True)

_actions = []
if _offline >= 3:
    _actions.append(("Normalise Performance Metrics", "Restate performance ratio using annualised generation to enable accurate peer comparison."))
if pr < 0.70:
    _actions.append(("Emergency O&M Review", "Dispatch field team within 7 days to assess inverter health, tracker alignment, and grid connection."))
elif pr < 0.85 and _offline < 3:
    _actions.append(("Scheduled O&M Inspection", "Plan site visit within 30 days. Review cleaning schedule, soiling levels, and inverter logs."))
if tech.get("tracking_type") == "Fixed-Tilt":
    _actions.append(("Tracker Retrofit Assessment", "Commission an ROI study for single-axis tracker upgrade — typical uplift is 15–20% in generation."))
if _ppa_vs_mkt < -2:
    _actions.append(("PPA Renegotiation Review", f"Current PPA is ${abs(_ppa_vs_mkt):.1f}/MWh below market. Evaluate restructuring options at next contract milestone."))
if not _actions:
    _actions.append(("Maintain Standard O&M", "No material corrective actions required. Continue quarterly performance reviews."))

_act_cols = st.columns(min(len(_actions), 3))
for i, (title, desc) in enumerate(_actions[:3]):
    _act_cols[i % 3].markdown(f"""
    <div style='background:#161929;border:1px solid rgba(139,92,246,0.18);border-left:3px solid #8b5cf6;border-radius:12px;padding:1rem 1.1rem;margin-bottom:0.5rem;'>
      <div style='color:#c4b5fd;font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.3rem;'>Action {i+1}</div>
      <div style='color:#f1f5f9;font-size:0.87rem;font-weight:600;margin-bottom:0.3rem;'>{title}</div>
      <div style='color:#94a3b8;font-size:0.78rem;line-height:1.5;'>{desc}</div>
    </div>
    """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<hr style='border-color:rgba(255,255,255,0.06);margin:2rem 0 1rem;'>
<div style='display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.5rem;'>
  <div style='color:#475569;font-size:0.72rem;'>Data sources: EIA Form 860/923 · NSRDB Irradiance 2010–2024 · LBNL Utility-Scale Solar 2024 · NREL ATB 2024</div>
  <div style='color:#475569;font-size:0.72rem;'><strong style='color:#64748b;'>Confidential</strong> · Generated {date.today().strftime("%B %d, %Y")} · SolarIQ Internal Platform</div>
</div>
""", unsafe_allow_html=True)
