"""
Solar Project Finance Model
============================
Calculates Project IRR, Equity IRR, DSCR, NPV, LCOE, and annual cash flows
for a utility-scale solar plant using publicly available benchmarks.

Sources:
  CapEx / OpEx : NREL Annual Technology Baseline 2024
  PPA prices   : LBNL Utility-Scale Solar 2024
  MACRS        : IRS Publication 946 (5-year, half-year convention)
  ITC/PTC      : IRS / Treasury IRA guidance (30% base + adders)
  Finance terms: NREL ATB 2024 Financial Cases & Methods
"""

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

DATA = Path(__file__).parent.parent / "data"

# ---------------------------------------------------------------------------
# Benchmark tables
# ---------------------------------------------------------------------------

_ATB = pd.read_csv(DATA / "nrel_atb_benchmarks.csv")
_LBNL = pd.read_csv(DATA / "lbnl_ppa_benchmarks.csv")
_MACRS = pd.read_csv(DATA / "macrs_5yr.csv").set_index("year")["rate"].to_dict()

# State → LBNL region map
_STATE_REGION = {}
for _, row in _LBNL.iterrows():
    for s in str(row["states"]).split(","):
        s = s.strip()
        if s:
            _STATE_REGION[s] = row["region"]

# MACRS 5-year (IRS Pub 946, half-year convention, GDS 200% DB)
MACRS_5YR = {1: 0.2000, 2: 0.3200, 3: 0.1920, 4: 0.1152, 5: 0.1152, 6: 0.0576}


# ---------------------------------------------------------------------------
# Public helpers: defaults lookup
# ---------------------------------------------------------------------------

def get_atb_defaults(tracking_type: str) -> dict:
    """Return NREL ATB 2024 CapEx / OpEx defaults for a given tracking type."""
    key = tracking_type.strip() if tracking_type else "Unknown"
    if "fixed" in key.lower():
        key = "Fixed-Tilt"
    elif "single" in key.lower() or "sat" in key.lower():
        key = "Bifacial SAT" if "bifacial" in key.lower() else "Single-Axis"
    row = _ATB[_ATB["tech"] == key]
    if row.empty:
        row = _ATB[_ATB["tech"] == "Single-Axis"]
    r = row.iloc[0]
    return {
        "capex_per_wdc":      float(r["capex_per_wdc"]),
        "opex_fixed_per_kw":  float(r["opex_fixed_per_kw"]),
        "acres_per_mw":       float(r["acres_per_mw"]),
    }


def get_ppa_default(state: str) -> dict:
    """Return LBNL 2024 PPA price benchmarks for the plant's state."""
    region = _STATE_REGION.get(state.upper(), "Other")
    row = _LBNL[_LBNL["region"] == region].iloc[0]
    return {
        "region":      region,
        "ppa_median":  float(row["ppa_median"]),
        "ppa_p25":     float(row["ppa_p25"]),
        "ppa_p75":     float(row["ppa_p75"]),
    }


# ---------------------------------------------------------------------------
# Core finance model
# ---------------------------------------------------------------------------

def run_finance_model(
    # ── Plant data (from EIA dataset) ────────────────────────────────────
    capacity_mw:          float,
    annual_gen_mwh:       float,
    tracking_type:        str   = "Single-Axis",
    state:                str   = "TX",
    plant_age_years:      int   = 0,

    # ── Revenue ──────────────────────────────────────────────────────────
    ppa_price:            float = 40.0,   # $/MWh
    ppa_escalator:        float = 0.015,  # 1.5 %/yr
    ppa_term:             int   = 20,     # years

    # ── CapEx / OpEx ─────────────────────────────────────────────────────
    capex_per_wdc:        float = 1.22,   # $/Wdc (NREL ATB 2024 SAT)
    opex_fixed_per_kw:    float = 18.0,   # $/kW-yr
    land_lease_per_acre:  float = 1000.0, # $/acre-yr
    insurance_per_kw:     float = 4.0,    # $/kW-yr
    asset_mgmt_pct:       float = 0.005,  # % of revenue
    acres_per_mw:         float = 7.0,

    # ── Tax & incentives ─────────────────────────────────────────────────
    itc_rate:             float = 0.30,   # 30% base ITC
    bonus_depreciation:   float = 0.60,   # 60% bonus dep (2024)
    federal_tax_rate:     float = 0.21,   # 21% corporate rate

    # ── Financing ────────────────────────────────────────────────────────
    debt_fraction:        float = 0.70,   # 70% leverage
    debt_rate:            float = 0.065,  # 6.5% interest
    debt_term:            int   = 18,     # years

    # ── Other assumptions ────────────────────────────────────────────────
    degradation_rate:     float = 0.005,  # 0.5%/yr
    discount_rate:        float = 0.08,   # 8% WACC
    terminal_value_mult:  float = 8.0,    # × final-year EBITDA
) -> dict:
    """
    Run a 20-year (or ppa_term-year) project finance model.

    Returns a dict with:
      summary   – key metrics (IRR, DSCR, NPV, LCOE, payback)
      cashflows – DataFrame with year-by-year detail
      inputs    – echo of all assumptions used
    """

    cap_kw  = capacity_mw * 1_000
    cap_wdc = capacity_mw * 1_000_000

    # ── CapEx & financing ────────────────────────────────────────────────
    total_capex   = cap_wdc * capex_per_wdc          # $
    itc_credit    = total_capex * itc_rate            # $ ITC benefit
    depreciable   = total_capex * (1 - itc_rate / 2) # IRS step-down rule

    debt          = total_capex * debt_fraction
    equity_in     = total_capex - debt - itc_credit   # equity net of ITC
    equity_in     = max(equity_in, total_capex * 0.05) # floor at 5%

    # MACRS depreciation amounts ($)
    depr_schedule = {yr: depreciable * pct for yr, pct in MACRS_5YR.items()}

    # Straight-line debt amortization
    principal_pmt = debt / debt_term if debt_term > 0 else 0

    # ── Annual cash flows ────────────────────────────────────────────────
    rows = []
    debt_balance  = debt
    cum_project   = -total_capex
    cum_equity    = -equity_in

    for yr in range(1, ppa_term + 1):
        # Generation with degradation
        gen = annual_gen_mwh * ((1 - degradation_rate) ** (yr - 1))

        # Revenue
        price   = ppa_price * ((1 + ppa_escalator) ** (yr - 1))
        revenue = gen * price

        # Operating costs
        opex = (
            opex_fixed_per_kw   * cap_kw / 1_000      # O&M
            + insurance_per_kw  * cap_kw / 1_000      # insurance
            + land_lease_per_acre * (capacity_mw * acres_per_mw)  # land
            + asset_mgmt_pct    * revenue              # asset mgmt
        )

        ebitda = revenue - opex

        # Depreciation
        depr = depr_schedule.get(yr, 0.0)

        # Debt service
        interest   = debt_balance * debt_rate
        principal  = min(principal_pmt, debt_balance) if yr <= debt_term else 0.0
        debt_svc   = interest + principal
        debt_balance = max(0.0, debt_balance - principal)

        # Taxes
        taxable_inc = max(0.0, ebitda - depr - interest)
        tax         = taxable_inc * federal_tax_rate
        # ITC applied in year 1 as a direct tax credit
        if yr == 1:
            tax = max(0.0, tax - itc_credit)

        # Cash flows
        project_cf  = ebitda - tax           # unlevered (project)
        equity_cf   = ebitda - tax - debt_svc # levered (equity)

        # Terminal value in final year
        terminal = 0.0
        if yr == ppa_term:
            terminal = ebitda * terminal_value_mult

        project_cf_tv = project_cf + terminal
        equity_cf_tv  = equity_cf  + terminal

        cum_project += project_cf
        cum_equity  += equity_cf

        dscr = ebitda / debt_svc if debt_svc > 0 else np.nan

        rows.append({
            "year":          yr,
            "generation_mwh": round(gen, 0),
            "ppa_price":     round(price, 2),
            "revenue":       round(revenue, 0),
            "opex":          round(opex, 0),
            "ebitda":        round(ebitda, 0),
            "depreciation":  round(depr, 0),
            "interest":      round(interest, 0),
            "principal":     round(principal, 0),
            "debt_service":  round(debt_svc, 0),
            "tax":           round(tax, 0),
            "project_cf":    round(project_cf, 0),
            "equity_cf":     round(equity_cf, 0),
            "terminal":      round(terminal, 0),
            "project_cf_tv": round(project_cf_tv, 0),
            "equity_cf_tv":  round(equity_cf_tv, 0),
            "cum_project_cf": round(cum_project, 0),
            "cum_equity_cf":  round(cum_equity, 0),
            "dscr":          round(dscr, 3) if not np.isnan(dscr) else None,
            "debt_balance":  round(debt_balance, 0),
        })

    df = pd.DataFrame(rows)

    # ── IRR calculations ─────────────────────────────────────────────────
    project_flows = [-total_capex] + df["project_cf_tv"].tolist()
    equity_flows  = [-equity_in]   + df["equity_cf_tv"].tolist()

    def _irr(flows):
        try:
            r = np.irr(flows) if hasattr(np, "irr") else _numpy_irr(flows)
            return round(r, 4) if r and -1 < r < 10 else None
        except Exception:
            return None

    project_irr = _irr(project_flows)
    equity_irr  = _irr(equity_flows)

    # ── NPV ──────────────────────────────────────────────────────────────
    npv = sum(
        cf / (1 + discount_rate) ** i
        for i, cf in enumerate(project_flows)
    )

    # ── LCOE (project-level, pre-financing — NREL convention) ────────────
    # Numerator  = (CapEx − ITC) + PV of annual OpEx
    # Denominator = PV of annual generation
    # Financing costs (debt service) are excluded — this is LCOE, not LLCOE.
    pv_opex = sum(
        opex_row / (1 + discount_rate) ** yr
        for yr, opex_row in zip(df["year"], df["opex"])
    )
    pv_gen = sum(
        g / (1 + discount_rate) ** y
        for g, y in zip(df["generation_mwh"], df["year"])
    )
    lcoe = ((total_capex - itc_credit) + pv_opex) / pv_gen if pv_gen > 0 else None

    # ── Payback period ───────────────────────────────────────────────────
    payback = None
    for _, row in df.iterrows():
        if row["cum_project_cf"] >= 0:
            payback = int(row["year"])
            break

    # ── DSCR summary (only years with active debt service) ───────────────
    dscr_vals    = df.loc[df["debt_service"] > 1_000, "dscr"].dropna()
    dscr_min     = float(dscr_vals.min()) if len(dscr_vals) else None
    dscr_avg     = float(dscr_vals.mean()) if len(dscr_vals) else None

    # ── Summary ──────────────────────────────────────────────────────────
    summary = {
        "total_capex_m":      round(total_capex  / 1e6, 2),
        "itc_credit_m":       round(itc_credit   / 1e6, 2),
        "debt_m":             round(debt         / 1e6, 2),
        "equity_in_m":        round(equity_in    / 1e6, 2),
        "project_irr":        project_irr,
        "equity_irr":         equity_irr,
        "npv_m":              round(npv / 1e6, 2),
        "lcoe":               round(lcoe, 2) if lcoe else None,
        "dscr_min":           round(dscr_min, 3) if dscr_min else None,
        "dscr_avg":           round(dscr_avg, 3) if dscr_avg else None,
        "payback_years":      payback,
        "total_revenue_m":    round(df["revenue"].sum() / 1e6, 1),
        "avg_annual_ebitda_m": round(df["ebitda"].mean() / 1e6, 2),
    }

    inputs = {
        "capacity_mw":       capacity_mw,
        "ppa_price":         ppa_price,
        "ppa_escalator_pct": ppa_escalator * 100,
        "ppa_term":          ppa_term,
        "capex_per_wdc":     capex_per_wdc,
        "opex_fixed_per_kw": opex_fixed_per_kw,
        "itc_rate_pct":      itc_rate * 100,
        "debt_fraction_pct": debt_fraction * 100,
        "debt_rate_pct":     debt_rate * 100,
        "debt_term":         debt_term,
        "discount_rate_pct": discount_rate * 100,
        "degradation_pct":   degradation_rate * 100,
    }

    return {"summary": summary, "cashflows": df, "inputs": inputs}


# ---------------------------------------------------------------------------
# Sensitivity analysis
# ---------------------------------------------------------------------------

def sensitivity_table(base_inputs: dict, param: str, values: list) -> pd.DataFrame:
    """
    Run the model over a range of values for one parameter.
    Returns DataFrame with columns [param, project_irr, equity_irr, npv_m, lcoe, dscr_min].
    """
    rows = []
    for v in values:
        inputs = {**base_inputs, param: v}
        result = run_finance_model(**inputs)
        s = result["summary"]
        rows.append({
            param:        v,
            "project_irr": f"{s['project_irr']:.1%}" if s["project_irr"] else "N/A",
            "equity_irr":  f"{s['equity_irr']:.1%}"  if s["equity_irr"]  else "N/A",
            "npv_m":       f"${s['npv_m']:.1f}M",
            "lcoe":        f"${s['lcoe']:.1f}/MWh"   if s["lcoe"] else "N/A",
            "dscr_min":    f"{s['dscr_min']:.2f}x"   if s["dscr_min"] else "N/A",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# P50 / P90 probabilistic scenarios
# ---------------------------------------------------------------------------

def run_p50_p90(
    capacity_mw: float,
    annual_gen_mwh: float,   # P50 (base) generation
    resource_uncertainty: float = 0.08,  # 8% one-sigma resource uncertainty (NREL typical)
    **kwargs
) -> dict:
    """
    Run P50 (base) and P90 (conservative) scenarios.

    P50 = base case (50th percentile — expected generation)
    P90 = P50 × (1 - 1.282 × resource_uncertainty)
          1.282σ = one-tailed 10th percentile of normal distribution

    Returns dict with:
      p50: full run_finance_model result
      p90: full run_finance_model result
      comparison: DataFrame comparing key metrics side-by-side
      resource_uncertainty_pct: float
    """
    # P90 generation: one-tailed 10th percentile
    p90_gen = annual_gen_mwh * (1 - 1.282 * resource_uncertainty)

    # Run both scenarios
    p50_result = run_finance_model(capacity_mw=capacity_mw, annual_gen_mwh=annual_gen_mwh, **kwargs)
    p90_result = run_finance_model(capacity_mw=capacity_mw, annual_gen_mwh=p90_gen, **kwargs)

    p50_s = p50_result["summary"]
    p90_s = p90_result["summary"]

    # Build comparison DataFrame
    metrics = [
        ("Total CapEx ($M)",        p50_s.get("total_capex_m"),        p90_s.get("total_capex_m")),
        ("IRR (Project)",           p50_s.get("project_irr"),          p90_s.get("project_irr")),
        ("IRR (Equity)",            p50_s.get("equity_irr"),           p90_s.get("equity_irr")),
        ("NPV ($M)",                p50_s.get("npv_m"),                p90_s.get("npv_m")),
        ("LCOE ($/MWh)",            p50_s.get("lcoe"),                 p90_s.get("lcoe")),
        ("DSCR Min",                p50_s.get("dscr_min"),             p90_s.get("dscr_min")),
        ("Payback (years)",         p50_s.get("payback_years"),        p90_s.get("payback_years")),
        ("Avg Annual EBITDA ($M)",  p50_s.get("avg_annual_ebitda_m"),  p90_s.get("avg_annual_ebitda_m")),
        ("Total Revenue ($M)",      p50_s.get("total_revenue_m"),      p90_s.get("total_revenue_m")),
    ]

    rows = []
    for metric, v50, v90 in metrics:
        if v50 is not None and v90 is not None:
            try:
                delta = float(v90) - float(v50)
                delta_pct = delta / abs(float(v50)) * 100 if float(v50) != 0 else None
            except (TypeError, ValueError):
                delta = None
                delta_pct = None
        else:
            delta = None
            delta_pct = None
        rows.append({
            "metric":    metric,
            "p50":       v50,
            "p90":       v90,
            "delta":     round(delta, 4) if delta is not None else None,
            "delta_pct": round(delta_pct, 2) if delta_pct is not None else None,
        })

    comparison = pd.DataFrame(rows)

    return {
        "p50":                     p50_result,
        "p90":                     p90_result,
        "comparison":              comparison,
        "resource_uncertainty_pct": resource_uncertainty * 100,
        "p50_gen_mwh":             annual_gen_mwh,
        "p90_gen_mwh":             round(p90_gen, 0),
    }


# ---------------------------------------------------------------------------
# Internal: pure-Python IRR solver (numpy_financial fallback)
# ---------------------------------------------------------------------------

def _numpy_irr(cashflows: list, tol: float = 1e-6, max_iter: int = 1000) -> Optional[float]:
    """Newton-Raphson IRR solver — used if numpy.irr is unavailable."""
    cf = np.array(cashflows, dtype=float)
    rate = 0.10
    for _ in range(max_iter):
        pows  = np.arange(len(cf), dtype=float)
        f     = np.sum(cf / (1 + rate) ** pows)
        df_dr = np.sum(-pows * cf / (1 + rate) ** (pows + 1))
        if abs(df_dr) < 1e-12:
            break
        rate_new = rate - f / df_dr
        if abs(rate_new - rate) < tol:
            return rate_new
        rate = rate_new
    return rate
