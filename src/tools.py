"""
Agent Tools for Solar Performance Analysis
"""

import json
import os
import sys
from typing import Optional
from pathlib import Path

# Add src directory to path for imports
_current_dir = Path(__file__).parent
if str(_current_dir) not in sys.path:
    sys.path.insert(0, str(_current_dir))

import pandas as pd
from data_loader import SolarDataLoader

_loader = None

def _get_loader():
    global _loader
    if _loader is None:
        data_path = Path(__file__).parent.parent / "data" / "solar_plants_full.csv"
        _loader = SolarDataLoader(str(data_path))
        _loader.load()
    return _loader


def get_plant_details(plant_id: int) -> str:
    """Get plant metadata."""
    loader = _get_loader()
    plant = loader.get_plant(plant_id)
    if plant is None:
        return json.dumps({"error": f"Plant {plant_id} not found"})
    
    return json.dumps({
        "plant_id": int(plant['plant_id']),
        "plant_name": plant['plant_name'],
        "utility_name": plant['utility_name'],
        "state": plant['state'],
        "county": plant['county'],
        "capacity_mw": round(plant['capacity_mw'], 1),
        "operating_year": int(plant['operating_year']) if pd.notna(plant['operating_year']) else None,
        "plant_age_years": int(plant['plant_age']) if pd.notna(plant['plant_age']) else None,
        "size_category": plant['size_category'],
    }, indent=2)


def get_generation_history(plant_id: int) -> str:
    """Get generation and performance metrics."""
    loader = _get_loader()
    plant = loader.get_plant(plant_id)
    if plant is None:
        return json.dumps({"error": f"Plant {plant_id} not found"})
    
    monthly = loader.get_monthly_generation(plant_id)
    return json.dumps({
        "plant_id": int(plant['plant_id']),
        "plant_name": plant['plant_name'],
        "total_generation_mwh": round(plant['total_gen_mwh_2024'], 0),
        "monthly_generation_mwh": {k: round(v, 0) for k, v in monthly.items()},
        "capacity_factor": round(plant['capacity_factor'], 4),
        "capacity_factor_pct": f"{plant['capacity_factor']:.1%}",
        "performance_ratio": round(plant['performance_ratio'], 4),
        "performance_ratio_pct": f"{plant['performance_ratio']:.1%}",
        "performance_category": plant['performance_category'],
        "is_underperformer": bool(plant['is_underperformer']),
    }, indent=2)


def get_regional_benchmark(state: str) -> str:
    """Get state benchmark."""
    loader = _get_loader()
    state = state.upper()
    benchmark = loader.get_benchmark(state)
    state_plants = loader.filter(states=[state])
    
    return json.dumps({
        "state": state,
        "benchmark_cf": benchmark,
        "benchmark_cf_pct": f"{benchmark:.0%}",
        "plants_in_state": len(state_plants),
        "actual_avg_cf_pct": f"{state_plants['capacity_factor'].mean():.1%}" if len(state_plants) > 0 else "N/A",
        "underperformer_count": int(state_plants['is_underperformer'].sum()) if len(state_plants) > 0 else 0,
    }, indent=2)


def calculate_revenue_impact(plant_id: int, ppa_price: float = 30.0) -> str:
    """Calculate revenue loss."""
    loader = _get_loader()
    plant = loader.get_plant(plant_id)
    if plant is None:
        return json.dumps({"error": f"Plant {plant_id} not found"})
    
    expected = plant['capacity_mw'] * 8760 * plant['regional_benchmark']
    actual = plant['total_gen_mwh_2024']
    gap = max(0, expected - actual)
    revenue_gap = gap * ppa_price
    
    pr = plant['performance_ratio']
    if pr >= 1.0:
        assessment = "Meeting or exceeding expectations."
    elif pr >= 0.85:
        assessment = "Performing within acceptable range."
    elif pr >= 0.70:
        assessment = f"Underperforming. Est. loss: ${revenue_gap:,.0f}/year."
    else:
        assessment = f"Critical. Urgent attention needed. Loss: ${revenue_gap:,.0f}/year."
    
    return json.dumps({
        "plant_id": int(plant['plant_id']),
        "plant_name": plant['plant_name'],
        "capacity_mw": round(plant['capacity_mw'], 1),
        "expected_generation_mwh": round(expected, 0),
        "actual_generation_mwh": round(actual, 0),
        "generation_gap_mwh": round(gap, 0),
        "annual_revenue_gap_usd": round(revenue_gap, 0),
        "performance_ratio": f"{pr:.1%}",
        "assessment": assessment,
    }, indent=2)


def search_plants(state=None, min_capacity_mw=None, underperformers_only=False, limit=10) -> str:
    """Search plants with filters."""
    loader = _get_loader()
    params = {}
    if state:
        params['states'] = [state.upper()]
    if min_capacity_mw:
        params['min_capacity_mw'] = min_capacity_mw
    if underperformers_only:
        params['underperformers_only'] = True
    
    df = loader.filter(**params).nlargest(min(limit, 50), 'capacity_mw')
    
    plants = [{
        "plant_id": int(row['plant_id']),
        "plant_name": row['plant_name'],
        "state": row['state'],
        "capacity_mw": round(row['capacity_mw'], 1),
        "performance_ratio": f"{row['performance_ratio']:.1%}",
        "is_underperformer": bool(row['is_underperformer']),
    } for _, row in df.iterrows()]
    
    return json.dumps({"total_matches": len(loader.filter(**params)), "showing": len(plants), "plants": plants}, indent=2)


def get_portfolio_summary(state=None, min_capacity_mw=None) -> str:
    """Get portfolio statistics."""
    loader = _get_loader()
    params = {}
    if state:
        params['states'] = [state.upper()]
    if min_capacity_mw:
        params['min_capacity_mw'] = min_capacity_mw
    
    df = loader.filter(**params) if params else loader.plants_df
    summary = loader.summary(df)
    
    return json.dumps({
        "total_plants": summary['total_plants'],
        "total_capacity_mw": round(summary['total_capacity_mw'], 0),
        "avg_capacity_factor": f"{summary['avg_capacity_factor']:.1%}",
        "underperformer_count": summary['underperformer_count'],
        "underperformer_pct": f"{summary['underperformer_pct']:.1f}%",
        "total_revenue_gap_usd": round(summary['total_revenue_gap_usd'], 0),
    }, indent=2)


TOOLS = {
    "get_plant_details": get_plant_details,
    "get_generation_history": get_generation_history,
    "get_regional_benchmark": get_regional_benchmark,
    "calculate_revenue_impact": calculate_revenue_impact,
    "search_plants": search_plants,
    "get_portfolio_summary": get_portfolio_summary,
}


# =============================================================================
# ENHANCED ANALYSIS TOOLS (Weather, Curtailment, Degradation)
# =============================================================================

from enhanced_data import (
    get_state_ghi_data,
    get_historical_ghi,
    get_weather_anomaly,
    get_caiso_curtailment,
    get_caiso_historical,
    get_ercot_generation,
    get_ercot_historical,
    get_curtailment_for_state,
    estimate_curtailment_impact,
    get_plant_technology,
    get_tracking_type_benchmarks,
    calculate_weather_normalized_cf,
    get_enhanced_plant_analysis,
    get_data_inventory,
    STATE_TO_ISO,
)


def analyze_weather_impact(plant_id: int) -> str:
    """
    Analyze how weather conditions affected a plant's performance.
    Separates weather-related underperformance from equipment issues.
    Uses real NSRDB irradiance data (2010-2024).
    
    Args:
        plant_id: The EIA Plant ID
        
    Returns:
        JSON with weather-normalized performance analysis
    """
    loader = _get_loader()
    plant = loader.get_plant(plant_id)
    if plant is None:
        return json.dumps({"error": f"Plant {plant_id} not found"})
    
    state = plant['state']
    actual_cf = plant['capacity_factor']
    benchmark_cf = plant['regional_benchmark']
    
    # Get current year weather data
    weather_2024 = get_state_ghi_data(state, 2024)
    
    # Get historical weather data
    historical = get_historical_ghi(state)
    
    # Calculate weather-normalized performance
    normalized = calculate_weather_normalized_cf(actual_cf, benchmark_cf, state, 2024)
    
    return json.dumps({
        'plant_id': int(plant['plant_id']),
        'plant_name': plant['plant_name'],
        'state': state,
        'weather_2024': weather_2024,
        'historical_ghi': {
            'avg_ghi': historical.get('avg_ghi'),
            'min_ghi': historical.get('min_ghi'),
            'max_ghi': historical.get('max_ghi'),
            'variability_pct': historical.get('variability_pct'),
        },
        'performance': {
            'actual_cf': normalized['actual_cf'],
            'benchmark_cf': normalized['benchmark_cf'],
            'weather_anomaly_pct': normalized['weather_anomaly_pct'],
            'weather_adjusted_benchmark': normalized['weather_adjusted_benchmark'],
            'raw_performance_ratio': normalized['raw_performance_ratio'],
            'weather_normalized_pr': normalized['weather_normalized_pr'],
        },
        'interpretation': normalized['interpretation'],
        'weather_explained_pct': normalized['weather_explained_pct'],
        'unexplained_gap_pct': normalized['unexplained_gap_pct'],
    }, indent=2)


def analyze_curtailment_risk(plant_id: int) -> str:
    """
    Analyze grid curtailment impact on a plant.
    Shows how much generation may be lost due to grid limitations.
    Uses real CAISO curtailment data (2014-2025).
    
    Args:
        plant_id: The EIA Plant ID
        
    Returns:
        JSON with curtailment analysis for the plant's ISO region
    """
    loader = _get_loader()
    plant = loader.get_plant(plant_id)
    if plant is None:
        return json.dumps({"error": f"Plant {plant_id} not found"})
    
    state = plant['state']
    capacity_mw = plant['capacity_mw']
    
    # Get curtailment data for state
    curtailment = get_curtailment_for_state(state, 2024)
    
    # Estimate impact on this plant
    impact = estimate_curtailment_impact(state, capacity_mw, 2024)
    
    result = {
        'plant_id': int(plant['plant_id']),
        'plant_name': plant['plant_name'],
        'state': state,
        'iso_region': curtailment['iso'],
        'curtailment_rate_pct': curtailment['curtailment_pct'],
        'estimated_impact': {
            'potential_gwh': impact['estimated_potential_gwh'],
            'curtailed_gwh': impact['estimated_curtailed_gwh'],
            'actual_gwh': impact['estimated_actual_gwh'],
            'cf_reduction_pct': impact['cf_impact_pct'],
        },
        'data_source': curtailment.get('data_source', 'ISO estimates'),
    }
    
    # Add CAISO historical if California
    if state == 'CA':
        caiso_hist = get_caiso_historical()
        if len(caiso_hist) > 0:
            result['caiso_historical'] = caiso_hist.to_dict('records')
            result['peak_months'] = ['March', 'April', 'May']
    
    return json.dumps(result, indent=2, default=str)


def get_enhanced_diagnosis(plant_id: int) -> str:
    """
    Get comprehensive diagnosis with weather, curtailment, and technology analysis.
    This is the most thorough analysis tool - use for deep dives.
    Integrates NSRDB, CAISO, ERCOT, and EIA 860 technology data.
    
    Args:
        plant_id: The EIA Plant ID
        
    Returns:
        JSON with full enhanced analysis including primary issue and recommendations
    """
    loader = _get_loader()
    plant = loader.get_plant(plant_id)
    if plant is None:
        return json.dumps({"error": f"Plant {plant_id} not found"})
    
    analysis = get_enhanced_plant_analysis(
        plant_id=int(plant['plant_id']),
        state=plant['state'],
        capacity_mw=plant['capacity_mw'],
        actual_cf=plant['capacity_factor'],
        benchmark_cf=plant['regional_benchmark'],
        year=2024
    )
    
    # Add plant name and basic info
    analysis['plant_name'] = plant['plant_name']
    analysis['operating_year'] = int(plant['operating_year']) if pd.notna(plant['operating_year']) else None
    analysis['plant_age_years'] = 2024 - analysis['operating_year'] if analysis['operating_year'] else None
    
    # Generate recommendations
    recommendations = []
    
    if analysis['weather_normalized_pr'] < 0.85:
        recommendations.append("Investigate equipment issues - underperforming after weather adjustment")
    
    if analysis['curtailment']['rate_pct'] > 3:
        recommendations.append(f"Consider battery storage to capture curtailed energy ({analysis['curtailment']['rate_pct']:.1f}% curtailment rate)")
    
    if analysis['technology']['tracking_type'] == 'Fixed-Tilt':
        recommendations.append("Fixed-tilt system - single-axis tracking could improve CF by ~20%")
    
    analysis['recommendations'] = recommendations
    
    return json.dumps(analysis, indent=2, default=str)


def get_regional_curtailment_summary(state: str) -> str:
    """
    Get curtailment statistics for a state's ISO region.
    Uses real CAISO data for California, estimates for other regions.
    
    Args:
        state: Two-letter state code (e.g., 'CA', 'TX')
        
    Returns:
        JSON with regional curtailment data
    """
    state = state.upper()
    data = get_curtailment_for_state(state, 2024)
    
    # Add ISO context
    result = {
        'state': state,
        'iso': data['iso'],
        'curtailment_rate_pct': data['curtailment_pct'],
        'data_source': data.get('data_source', 'ISO estimates'),
    }
    
    # Add CAISO historical if California
    if state == 'CA':
        caiso_hist = get_caiso_historical()
        if len(caiso_hist) > 0:
            result['historical'] = caiso_hist.to_dict('records')
            result['trend'] = "Curtailment peaked at 5.9% (2022-2024), stabilizing with battery storage"
    
    # Add ERCOT data if Texas
    if state == 'TX':
        ercot = get_ercot_generation(2024)
        result['ercot_solar_pct'] = ercot.get('solar_pct')
        result['ercot_renewable_pct'] = ercot.get('renewable_pct')
        ercot_hist = get_ercot_historical()
        if len(ercot_hist) > 0:
            result['ercot_historical'] = ercot_hist.to_dict('records')
    
    return json.dumps(result, indent=2, default=str)


def analyze_degradation(plant_id: int) -> str:
    """
    Analyze expected panel degradation based on plant age and technology.
    Uses EIA 860 technology data for tracking type and bifacial info.
    
    Args:
        plant_id: The EIA Plant ID
        
    Returns:
        JSON with degradation analysis and technology details
    """
    loader = _get_loader()
    plant = loader.get_plant(plant_id)
    if plant is None:
        return json.dumps({"error": f"Plant {plant_id} not found"})
    
    operating_year = int(plant['operating_year']) if pd.notna(plant['operating_year']) else 2020
    plant_age = 2024 - operating_year
    
    # Get technology data from EIA 860
    technology = get_plant_technology(int(plant['plant_id']))
    
    # Get tracking type benchmarks
    benchmarks = get_tracking_type_benchmarks()
    tracking_type = technology.get('tracking_type', 'Unknown')
    
    # Calculate expected degradation (0.5% per year typical)
    degradation_rate = 0.005  # 0.5% per year
    expected_degradation_pct = plant_age * degradation_rate * 100
    remaining_capacity_pct = 100 - expected_degradation_pct
    
    # Get tracking benchmark
    tracking_benchmark = benchmarks.get(tracking_type, {})
    
    return json.dumps({
        'plant_id': int(plant['plant_id']),
        'plant_name': plant['plant_name'],
        'operating_year': operating_year,
        'plant_age_years': plant_age,
        'technology': {
            'tracking_type': tracking_type,
            'bifacial': technology.get('bifacial', False),
            'tilt_angle': technology.get('tilt_angle'),
            'data_year': technology.get('data_year'),
        },
        'degradation': {
            'annual_rate_pct': degradation_rate * 100,
            'total_degradation_pct': round(expected_degradation_pct, 1),
            'remaining_capacity_pct': round(remaining_capacity_pct, 1),
        },
        'tracking_benchmark': {
            'median_cf': tracking_benchmark.get('median_cf'),
            'cf_range': tracking_benchmark.get('cf_range'),
            'capacity_share': tracking_benchmark.get('capacity_share'),
        },
    }, indent=2)


# Add new tools to registry
TOOLS.update({
    "analyze_weather_impact": analyze_weather_impact,
    "analyze_curtailment_risk": analyze_curtailment_risk,
    "get_enhanced_diagnosis": get_enhanced_diagnosis,
    "get_regional_curtailment_summary": get_regional_curtailment_summary,
    "analyze_degradation": analyze_degradation,
})


def get_caiso_curtailment_history() -> str:
    """
    Get historical CAISO curtailment data (2014-2025).
    Shows how solar curtailment in California has evolved over time.
    """
    caiso_df = get_caiso_historical()
    if len(caiso_df) == 0:
        return json.dumps({"error": "CAISO data not loaded"})
    
    result = {
        'iso': 'CAISO',
        'years_covered': f"{int(caiso_df['year'].min())}-{int(caiso_df['year'].max())}",
        'current_year': get_caiso_curtailment(2024),
        'historical': caiso_df.to_dict('records'),
        'key_insights': [
            "Curtailment grew from 0.3% (2014) to 5.9% (2022-2024)",
            "Peak curtailment occurs in March-April (spring oversupply)",
            "Lowest curtailment in July-August (high demand)",
            "Battery storage deployment stabilizing curtailment rates",
        ],
    }
    return json.dumps(result, indent=2, default=str)


def get_ercot_solar_history() -> str:
    """
    Get historical ERCOT solar generation data (2010-2025).
    Shows the growth of solar in Texas over 15 years.
    """
    ercot_df = get_ercot_historical()
    if len(ercot_df) == 0:
        return json.dumps({"error": "ERCOT data not loaded"})
    
    result = {
        'iso': 'ERCOT',
        'years_covered': f"{int(ercot_df['year'].min())}-{int(ercot_df['year'].max())}",
        'current_year': get_ercot_generation(2024),
        'historical': ercot_df.to_dict('records'),
        'key_insights': [
            "Solar grew from 0 GWh (2010) to 67,814 GWh (2025)",
            "Solar now 13.9% of ERCOT generation",
            "Wind + Solar combined: 37.4% of generation",
            "Solar growth accelerating (48% CAGR 2020-2025)",
        ],
    }
    return json.dumps(result, indent=2, default=str)


def get_data_sources_summary() -> str:
    """
    Get summary of all loaded data sources and their coverage.
    Useful for understanding what data is available.
    """
    inventory = get_data_inventory()
    
    result = {
        'data_sources': {
            'nsrdb_weather': {
                'loaded': inventory['nsrdb_loaded'],
                'records': inventory['nsrdb_records'],
                'states': inventory['nsrdb_states'],
                'description': 'State-level GHI irradiance and weather anomalies (2010-2024)',
            },
            'caiso_curtailment': {
                'loaded': inventory['caiso_loaded'],
                'years': inventory['caiso_years'],
                'description': 'California solar production and curtailment data (2014-2025)',
            },
            'ercot_generation': {
                'loaded': inventory['ercot_loaded'],
                'years': inventory['ercot_years'],
                'description': 'Texas fuel mix and solar generation data (2010-2025)',
            },
            'eia860_technology': {
                'loaded': inventory['technology_loaded'],
                'records': inventory['technology_records'],
                'description': 'Generator technology data (tracking type, bifacial)',
            },
        },
    }
    return json.dumps(result, indent=2, default=str)


# Add new data tools to registry
TOOLS.update({
    "get_caiso_curtailment_history": get_caiso_curtailment_history,
    "get_ercot_solar_history": get_ercot_solar_history,
    "get_data_sources_summary": get_data_sources_summary,
})


# =============================================================================
# HISTORICAL ANALYSIS TOOLS (15-year trends)
# =============================================================================

from historical_analysis import (
    get_industry_trends,
    analyze_plant_degradation,
    create_vintage_analysis,
    INDUSTRY_AVG_CF_BY_YEAR,
    US_SOLAR_CAPACITY_BY_YEAR,
)


def get_industry_trends_tool() -> str:
    """
    Get solar industry performance trends from 2010-2024.
    Shows how capacity factors and total capacity changed over 15 years.
    """
    result = get_industry_trends()
    return json.dumps(result, indent=2)


def analyze_plant_degradation_history(plant_id: int) -> str:
    """
    Analyze a plant's degradation compared to expected based on age.
    Determines if degrading faster than normal for its vintage.
    """
    loader = _get_loader()
    plant = loader.get_plant(plant_id)
    if plant is None:
        return json.dumps({"error": f"Plant {plant_id} not found"})
    
    result = analyze_plant_degradation(
        plant_id=int(plant['plant_id']),
        operating_year=int(plant['operating_year']) if pd.notna(plant['operating_year']) else 2020,
        current_cf=plant['capacity_factor'],
        state=plant['state'],
        capacity_mw=plant['capacity_mw']
    )
    return json.dumps(result, indent=2)


def get_vintage_analysis_tool() -> str:
    """
    Analyze all plants by vintage (year built) to see degradation patterns.
    Shows which vintages are performing best/worst.
    """
    loader = _get_loader()
    result = create_vintage_analysis(loader.df)
    return json.dumps(result, indent=2)


def compare_plant_to_vintage(plant_id: int) -> str:
    """
    Compare a plant's performance to others from the same vintage year.
    """
    loader = _get_loader()
    plant = loader.get_plant(plant_id)
    if plant is None:
        return json.dumps({"error": f"Plant {plant_id} not found"})
    
    operating_year = int(plant['operating_year']) if pd.notna(plant['operating_year']) else None
    if not operating_year:
        return json.dumps({"error": "Plant has no operating year"})
    
    # Get vintage cohort
    cohort = loader.df[loader.df['operating_year'] == operating_year]
    
    if len(cohort) == 0:
        return json.dumps({"error": f"No plants from {operating_year}"})
    
    plant_cf = plant['capacity_factor']
    percentile = (cohort['capacity_factor'] < plant_cf).mean() * 100
    
    return json.dumps({
        'plant_id': int(plant['plant_id']),
        'plant_name': plant['plant_name'],
        'operating_year': operating_year,
        'plant_age_years': 2024 - operating_year,
        'plant_cf': f"{plant_cf:.1%}",
        'vintage_cohort_count': len(cohort),
        'vintage_avg_cf': f"{cohort['capacity_factor'].mean():.1%}",
        'plant_percentile': round(percentile, 1),
        'vs_cohort': 'Above Average' if percentile > 50 else 'Below Average',
    }, indent=2)


# Add historical tools
TOOLS.update({
    "get_industry_trends": get_industry_trends_tool,
    "analyze_plant_degradation_history": analyze_plant_degradation_history,
    "get_vintage_analysis": get_vintage_analysis_tool,
    "compare_plant_to_vintage": compare_plant_to_vintage,
})


# =============================================================================
# LOSS FACTOR DECOMPOSITION
# =============================================================================

def decompose_losses(plant_id: int) -> dict:
    """
    Decompose the performance gap between benchmark and actual into:
    - Soiling losses (estimated 2-4% for most US regions, higher in desert SW)
    - Weather/irradiance deviation (from NSRDB data)
    - Grid curtailment (from CAISO/ERCOT data)
    - Panel degradation (age-based)
    - Inverter/electrical losses (residual)
    - Availability losses (offline months)

    Returns a dict with a breakdown list and a summary.
    """
    loader = _get_loader()
    plant = loader.get_plant(plant_id)
    if plant is None:
        return {"error": f"Plant {plant_id} not found"}

    plant_name   = plant['plant_name']
    state        = plant['state']
    actual_cf    = float(plant['capacity_factor'])
    benchmark_cf = float(plant['regional_benchmark'])
    total_gap_pp = round((benchmark_cf - actual_cf) * 100, 4)  # percentage points

    # ── 1. Weather/irradiance deviation ──────────────────────────────────────
    try:
        weather_result = json.loads(analyze_weather_impact(plant_id))
        weather_anomaly_pct = weather_result.get('performance', {}).get('weather_anomaly_pct', 0.0) or 0.0
        # A negative anomaly (less sun) explains part of the gap
        # Convert irradiance anomaly to CF impact (roughly 1:1 for solar)
        weather_loss_pp = round(max(0.0, -weather_anomaly_pct / 100 * benchmark_cf * 100), 4)
        weather_source  = "NSRDB 2024 irradiance vs 15-yr average"
    except Exception:
        weather_loss_pp = 0.0
        weather_source  = "NSRDB (unavailable)"

    # ── 2. Grid curtailment ───────────────────────────────────────────────────
    try:
        curt_result = json.loads(analyze_curtailment_risk(plant_id))
        cf_reduction = curt_result.get('estimated_impact', {}).get('cf_reduction_pct', 0.0) or 0.0
        curtailment_loss_pp = round(float(cf_reduction) / 100 * benchmark_cf * 100, 4)
        curtailment_source  = f"{curt_result.get('iso_region', 'ISO')} curtailment estimate"
    except Exception:
        curtailment_loss_pp = 0.0
        curtailment_source  = "ISO estimate (unavailable)"

    # ── 3. Panel degradation ──────────────────────────────────────────────────
    try:
        degrad_result = json.loads(analyze_degradation(plant_id))
        total_degrad_pct = degrad_result.get('degradation', {}).get('total_degradation_pct', 0.0) or 0.0
        degradation_loss_pp = round(float(total_degrad_pct) / 100 * benchmark_cf * 100, 4)
        plant_age_yr = degrad_result.get('plant_age_years', 0)
        degradation_source  = f"EIA 860 / age-based ({plant_age_yr} yr × 0.5%/yr)"
    except Exception:
        degradation_loss_pp = 0.0
        degradation_source  = "Age-based estimate (unavailable)"

    # ── 4. Soiling losses ─────────────────────────────────────────────────────
    _SW_DESERT = {"AZ", "NV", "NM", "CA"}
    _SE_HUMID  = {"FL", "GA", "SC"}
    if state in _SW_DESERT:
        soiling_rate = 0.035   # 3.5% midpoint for desert SW
        soiling_source = "NREL estimate — arid/desert region (3–4%)"
    elif state in _SE_HUMID:
        soiling_rate = 0.0175  # 1.75% midpoint for humid SE
        soiling_source = "NREL estimate — humid SE region (1.5–2%)"
    else:
        soiling_rate = 0.0225  # 2.25% midpoint for other regions
        soiling_source = "NREL estimate — typical US region (2–2.5%)"
    soiling_loss_pp = round(soiling_rate * benchmark_cf * 100, 4)

    # ── 5. Availability losses (zero-generation months) ───────────────────────
    monthly_cols_local = [
        'gen_jan','gen_feb','gen_mar','gen_apr','gen_may','gen_jun',
        'gen_jul','gen_aug','gen_sep','gen_oct','gen_nov','gen_dec',
    ]
    monthly_vals_local = [float(plant[c]) if pd.notna(plant.get(c)) else 0.0 for c in monthly_cols_local]
    offline_months_count = sum(1 for v in monthly_vals_local if v == 0)
    availability_loss_pp = round((offline_months_count / 12) * benchmark_cf * 100, 4)
    availability_source  = f"{offline_months_count} offline months out of 12 (EIA generation data)"

    # ── 6. Explained gap and residual ────────────────────────────────────────
    explained_pp = (
        soiling_loss_pp
        + weather_loss_pp
        + curtailment_loss_pp
        + degradation_loss_pp
        + availability_loss_pp
    )
    residual_pp = max(0.0, round(total_gap_pp - explained_pp, 4))
    explained_pp = round(min(explained_pp, total_gap_pp), 4)

    def _pct_of_gap(loss_pp):
        if total_gap_pp > 0:
            return round(loss_pp / total_gap_pp * 100, 1)
        return 0.0

    losses = [
        {
            "driver":     "Soiling",
            "loss_pp":    soiling_loss_pp,
            "pct_of_gap": _pct_of_gap(soiling_loss_pp),
            "source":     soiling_source,
        },
        {
            "driver":     "Weather/Irradiance",
            "loss_pp":    weather_loss_pp,
            "pct_of_gap": _pct_of_gap(weather_loss_pp),
            "source":     weather_source,
        },
        {
            "driver":     "Grid Curtailment",
            "loss_pp":    curtailment_loss_pp,
            "pct_of_gap": _pct_of_gap(curtailment_loss_pp),
            "source":     curtailment_source,
        },
        {
            "driver":     "Panel Degradation",
            "loss_pp":    degradation_loss_pp,
            "pct_of_gap": _pct_of_gap(degradation_loss_pp),
            "source":     degradation_source,
        },
        {
            "driver":     "Availability (offline)",
            "loss_pp":    availability_loss_pp,
            "pct_of_gap": _pct_of_gap(availability_loss_pp),
            "source":     availability_source,
        },
        {
            "driver":     "Residual (equipment/other)",
            "loss_pp":    residual_pp,
            "pct_of_gap": _pct_of_gap(residual_pp),
            "source":     "Residual unexplained gap",
        },
    ]

    explained_pct = round(explained_pp / total_gap_pp * 100, 1) if total_gap_pp > 0 else 0.0

    return {
        "plant_id":          int(plant['plant_id']),
        "plant_name":        plant_name,
        "benchmark_cf":      benchmark_cf,
        "actual_cf":         actual_cf,
        "total_gap_pp":      total_gap_pp,
        "losses":            losses,
        "explained_gap_pp":  explained_pp,
        "unexplained_gap_pp": round(total_gap_pp - explained_pp, 4),
        "explained_pct":     explained_pct,
    }

if __name__ == "__main__":
    print("Testing tools...")
    print(get_portfolio_summary())
    print(search_plants(state="TX", min_capacity_mw=100, limit=3))
