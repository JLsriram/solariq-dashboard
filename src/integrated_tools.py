"""
Solar Performance Agent Tools
=============================

LangChain-compatible tools for solar plant performance analysis.

Tools include:
- Plant lookup and analysis
- Weather normalization using NSRDB data
- Curtailment analysis using CAISO/ERCOT data
- Technology-aware benchmarking
- Degradation analysis
- Underperformer identification
"""

import json
from typing import Optional
from langchain.tools import tool

from .integrated_data import (
    load_plants,
    load_historical,
    load_technology,
    load_degradation,
    load_caiso_curtailment,
    load_caiso_monthly,
    load_ercot_generation,
    load_nsrdb_anomalies,
    get_curtailment_rate,
    get_state_ghi,
    get_weather_normalized_cf,
    get_plant_technology,
    get_technology_benchmarks,
    analyze_plant_performance,
    get_underperforming_plants,
    get_industry_summary,
    STATE_TO_ISO,
)


# =============================================================================
# PLANT LOOKUP TOOLS
# =============================================================================

@tool
def search_plants(query: str, state: str = None, limit: int = 10) -> str:
    """
    Search for solar plants by name or filter by state.
    
    Args:
        query: Search term for plant name (can be partial)
        state: Two-letter state code to filter by (optional)
        limit: Maximum number of results (default 10)
    
    Returns:
        JSON list of matching plants with basic info
    """
    plants = load_plants()
    
    # Filter by name if query provided
    if query and query.strip():
        mask = plants['plant_name'].str.contains(query, case=False, na=False)
        results = plants[mask]
    else:
        results = plants
    
    # Filter by state
    if state:
        results = results[results['state'] == state.upper()]
    
    # Sort by capacity and limit
    results = results.sort_values('capacity_mw', ascending=False).head(limit)
    
    output = []
    for _, row in results.iterrows():
        output.append({
            'plant_id': int(row['plant_id']),
            'plant_name': row['plant_name'],
            'state': row['state'],
            'capacity_mw': round(row['capacity_mw'], 1),
            'capacity_factor': round(row['capacity_factor'], 1),
            'operating_year': int(row['operating_year']) if pd.notna(row['operating_year']) else None
        })
    
    return json.dumps(output, indent=2)


@tool
def get_plant_details(plant_id: int) -> str:
    """
    Get comprehensive analysis for a specific plant.
    
    Includes:
    - Basic plant information
    - Technology specifications (tracking type, bifacial)
    - Weather-normalized performance
    - Curtailment impact
    - Benchmark comparison
    - Performance rating
    
    Args:
        plant_id: EIA plant ID number
    
    Returns:
        JSON with detailed plant analysis
    """
    result = analyze_plant_performance(plant_id)
    return json.dumps(result, indent=2)


@tool
def get_plant_history(plant_id: int) -> str:
    """
    Get historical performance for a plant across all available years.
    
    Shows capacity factor trends and helps identify degradation patterns.
    
    Args:
        plant_id: EIA plant ID number
    
    Returns:
        JSON with yearly performance data
    """
    historical = load_historical()
    plant_history = historical[historical['plant_id'] == plant_id].sort_values('year')
    
    if len(plant_history) == 0:
        return json.dumps({'error': f'No historical data for plant {plant_id}'})
    
    # Get plant name from latest year
    plants = load_plants()
    plant_info = plants[plants['plant_id'] == plant_id]
    plant_name = plant_info['plant_name'].iloc[0] if len(plant_info) > 0 else 'Unknown'
    
    years = []
    for _, row in plant_history.iterrows():
        years.append({
            'year': int(row['year']),
            'capacity_factor': round(row['capacity_factor'], 2) if 'capacity_factor' in row else None,
            'generation_mwh': round(row['net_generation_mwh'], 0) if 'net_generation_mwh' in row else None,
            'capacity_mw': round(row['capacity_mw'], 1) if 'capacity_mw' in row else None
        })
    
    # Calculate trend
    if len(years) >= 3:
        cfs = [y['capacity_factor'] for y in years if y['capacity_factor']]
        if len(cfs) >= 3:
            # Simple linear trend
            first_avg = sum(cfs[:2]) / 2
            last_avg = sum(cfs[-2:]) / 2
            trend_pct = (last_avg - first_avg) / first_avg * 100
            trend = 'improving' if trend_pct > 2 else 'declining' if trend_pct < -2 else 'stable'
        else:
            trend = 'insufficient data'
            trend_pct = None
    else:
        trend = 'insufficient data'
        trend_pct = None
    
    return json.dumps({
        'plant_id': int(plant_id),
        'plant_name': plant_name,
        'years_of_data': len(years),
        'performance_trend': trend,
        'trend_pct': round(trend_pct, 1) if trend_pct else None,
        'yearly_data': years
    }, indent=2)


# =============================================================================
# WEATHER ANALYSIS TOOLS
# =============================================================================

@tool
def get_weather_analysis(state: str, year: int = 2024) -> str:
    """
    Get weather/irradiance analysis for a state.
    
    Uses NSRDB data to show if a year was sunnier or cloudier than average.
    Essential for understanding if poor performance is weather-related.
    
    Args:
        state: Two-letter state code
        year: Year to analyze (2010-2024 available)
    
    Returns:
        JSON with GHI data and weather anomaly
    """
    result = get_state_ghi(state.upper(), year)
    
    if 'error' in result:
        return json.dumps(result)
    
    # Add interpretation
    anomaly = result.get('weather_anomaly_pct', 0)
    if anomaly > 3:
        interpretation = f"Significantly sunnier than average (+{anomaly:.1f}%). Solar plants should have performed better than normal."
    elif anomaly > 1:
        interpretation = f"Slightly sunnier than average (+{anomaly:.1f}%). Minor positive impact on solar production."
    elif anomaly < -3:
        interpretation = f"Significantly cloudier than average ({anomaly:.1f}%). Solar plants may underperform due to weather."
    elif anomaly < -1:
        interpretation = f"Slightly cloudier than average ({anomaly:.1f}%). Minor negative impact on solar production."
    else:
        interpretation = "Near-normal solar resource year."
    
    result['interpretation'] = interpretation
    
    return json.dumps(result, indent=2)


@tool
def normalize_performance_for_weather(plant_id: int, year: int = 2024) -> str:
    """
    Calculate weather-normalized capacity factor for a plant.
    
    Adjusts actual performance for weather anomalies to show what the plant
    would have produced in a "normal" weather year.
    
    Args:
        plant_id: EIA plant ID number
        year: Year to normalize
    
    Returns:
        JSON with actual and normalized capacity factors
    """
    plants = load_plants()
    plant = plants[plants['plant_id'] == plant_id]
    
    if len(plant) == 0:
        return json.dumps({'error': f'Plant {plant_id} not found'})
    
    plant = plant.iloc[0]
    result = get_weather_normalized_cf(
        plant_id,
        plant['capacity_factor'],
        plant['state'],
        year
    )
    
    return json.dumps(result, indent=2)


# =============================================================================
# CURTAILMENT TOOLS
# =============================================================================

@tool
def get_curtailment_impact(state: str, year: int = 2024) -> str:
    """
    Get grid curtailment data for a state's ISO region.
    
    Shows what percentage of potential solar generation was curtailed
    due to grid constraints.
    
    Args:
        state: Two-letter state code
        year: Year to analyze
    
    Returns:
        JSON with curtailment rate and impact analysis
    """
    result = get_curtailment_rate(state.upper(), year)
    
    curt_pct = result.get('curtailment_pct', 0)
    
    # Add interpretation
    if curt_pct >= 5:
        impact = 'High'
        note = f"Significant curtailment ({curt_pct:.1f}%). Plants in this region are losing substantial generation to grid constraints."
    elif curt_pct >= 2:
        impact = 'Moderate'
        note = f"Moderate curtailment ({curt_pct:.1f}%). Some generation lost to grid constraints."
    elif curt_pct >= 0.5:
        impact = 'Low'
        note = f"Low curtailment ({curt_pct:.1f}%). Minor impact on plant performance."
    else:
        impact = 'Minimal'
        note = f"Negligible curtailment ({curt_pct:.1f}%). Grid constraints are not a significant factor."
    
    result['impact_level'] = impact
    result['interpretation'] = note
    
    return json.dumps(result, indent=2)


@tool
def get_caiso_curtailment_trends() -> str:
    """
    Get CAISO solar curtailment trends over time.
    
    Shows how curtailment has evolved in California from 2014-2025.
    Useful for understanding grid integration challenges.
    
    Returns:
        JSON with yearly curtailment data and trends
    """
    caiso = load_caiso_curtailment()
    
    data = []
    for _, row in caiso.iterrows():
        data.append({
            'year': int(row['year']),
            'solar_production_gwh': round(row['solar_production_gwh'], 0),
            'solar_curtailment_gwh': round(row['solar_curtailment_gwh'], 0),
            'curtailment_pct': round(row['solar_curtailment_pct'], 2),
            'wind_curtailment_gwh': round(row['wind_curtailment_gwh'], 0)
        })
    
    # Calculate trends
    first_year = data[0]
    last_year = data[-1]
    
    return json.dumps({
        'data': data,
        'summary': {
            'years_covered': f"{first_year['year']}-{last_year['year']}",
            'production_growth': f"{last_year['solar_production_gwh'] / first_year['solar_production_gwh']:.1f}x",
            'current_curtailment_rate': f"{last_year['curtailment_pct']:.1f}%",
            'peak_curtailment_year': max(data, key=lambda x: x['curtailment_pct'])['year']
        }
    }, indent=2)


@tool
def get_caiso_seasonal_curtailment(year: int = 2024) -> str:
    """
    Get CAISO monthly curtailment patterns for a year.
    
    Shows seasonal variation - typically highest in spring (March-April).
    
    Args:
        year: Year to analyze
    
    Returns:
        JSON with monthly curtailment data
    """
    monthly = load_caiso_monthly()
    year_data = monthly[monthly['year'] == year].sort_values('month')
    
    if len(year_data) == 0:
        return json.dumps({'error': f'No monthly data for {year}'})
    
    months = []
    for _, row in year_data.iterrows():
        months.append({
            'month': int(row['month']),
            'solar_production_gwh': round(row['solar_production_gwh'], 0),
            'curtailment_gwh': round(row['solar_curtailment_gwh'], 0),
            'curtailment_pct': round(row['curtailment_pct'], 1)
        })
    
    # Find worst month
    worst = max(months, key=lambda x: x['curtailment_pct'])
    
    return json.dumps({
        'year': year,
        'monthly_data': months,
        'worst_month': worst['month'],
        'worst_month_curtailment': f"{worst['curtailment_pct']:.1f}%",
        'pattern_note': "Curtailment typically peaks in March-April when solar is high but demand is low."
    }, indent=2)


# =============================================================================
# TECHNOLOGY ANALYSIS TOOLS
# =============================================================================

@tool
def get_plant_technology_details(plant_id: int) -> str:
    """
    Get technology specifications for a plant.
    
    Includes tracking type (single-axis, fixed-tilt) and bifacial status.
    
    Args:
        plant_id: EIA plant ID number
    
    Returns:
        JSON with technology details
    """
    result = get_plant_technology(plant_id)
    return json.dumps(result, indent=2)


@tool
def get_state_technology_benchmarks(state: str) -> str:
    """
    Get capacity factor benchmarks by technology type for a state.
    
    Shows expected performance ranges for single-axis vs fixed-tilt plants.
    Essential for fair performance comparisons.
    
    Args:
        state: Two-letter state code
    
    Returns:
        JSON with technology-specific benchmarks
    """
    result = get_technology_benchmarks(state.upper())
    
    # Add interpretation
    if result.get('tracking_advantage_pct'):
        adv = result['tracking_advantage_pct']
        result['interpretation'] = (
            f"Single-axis tracking provides ~{adv:.0f}% higher capacity factors than fixed-tilt in {state}. "
            f"Compare plants against their technology-specific benchmark, not overall state averages."
        )
    
    return json.dumps(result, indent=2)


@tool
def compare_tracking_technologies(state: str = None) -> str:
    """
    Compare single-axis vs fixed-tilt performance across states.
    
    Shows the capacity factor advantage of tracking systems.
    
    Args:
        state: Specific state to analyze (optional, shows top states if not provided)
    
    Returns:
        JSON with tracking technology comparison
    """
    plants = load_plants()
    tech = load_technology()
    
    # Merge
    merged = plants.merge(
        tech[['plant_id', 'single_axis', 'fixed_tilt']].drop_duplicates('plant_id'),
        on='plant_id',
        how='left'
    )
    
    if state:
        states = [state.upper()]
    else:
        # Top 10 solar states
        top = merged.groupby('state')['capacity_mw'].sum().sort_values(ascending=False).head(10)
        states = top.index.tolist()
    
    comparisons = []
    for st in states:
        st_plants = merged[merged['state'] == st]
        
        sa = st_plants[st_plants['single_axis'] == True]['capacity_factor']
        ft = st_plants[st_plants['fixed_tilt'] == True]['capacity_factor']
        
        if len(sa) > 5 and len(ft) > 5:
            comparisons.append({
                'state': st,
                'single_axis_median_cf': round(sa.median(), 1),
                'single_axis_count': len(sa),
                'fixed_tilt_median_cf': round(ft.median(), 1),
                'fixed_tilt_count': len(ft),
                'tracking_advantage_pct': round((sa.median() / ft.median() - 1) * 100, 1)
            })
    
    # Sort by tracking advantage
    comparisons.sort(key=lambda x: x['tracking_advantage_pct'], reverse=True)
    
    return json.dumps({
        'comparisons': comparisons,
        'summary': f"Single-axis tracking provides {sum(c['tracking_advantage_pct'] for c in comparisons)/len(comparisons):.0f}% higher CF on average"
    }, indent=2)


# =============================================================================
# DEGRADATION ANALYSIS TOOLS
# =============================================================================

@tool
def analyze_plant_degradation(plant_id: int) -> str:
    """
    Analyze performance degradation for a plant over time.
    
    Calculates annual degradation rate based on capacity factor trends.
    Industry expectation is ~0.5%/year for well-maintained systems.
    
    Args:
        plant_id: EIA plant ID number
    
    Returns:
        JSON with degradation analysis
    """
    degradation = load_degradation()
    plant_deg = degradation[degradation['plant_id'] == plant_id]
    
    if len(plant_deg) == 0:
        # Try to calculate from historical
        historical = load_historical()
        plant_hist = historical[historical['plant_id'] == plant_id].sort_values('year')
        
        if len(plant_hist) < 4:
            return json.dumps({
                'error': f'Insufficient data for degradation analysis (need 4+ years)'
            })
        
        # Get plant info
        plants = load_plants()
        plant_info = plants[plants['plant_id'] == plant_id]
        
        # Simple degradation calculation
        cfs = plant_hist['capacity_factor'].dropna().values
        years = plant_hist['year'].values
        
        if len(cfs) >= 4:
            # Linear regression
            from numpy import polyfit
            slope, _ = polyfit(range(len(cfs)), cfs, 1)
            avg_cf = sum(cfs) / len(cfs)
            annual_deg = -(slope / avg_cf * 100)  # % per year
        else:
            annual_deg = None
        
        return json.dumps({
            'plant_id': int(plant_id),
            'plant_name': plant_info['plant_name'].iloc[0] if len(plant_info) > 0 else 'Unknown',
            'years_analyzed': len(cfs),
            'first_year': int(years[0]),
            'last_year': int(years[-1]),
            'degradation_rate_pct_per_year': round(annual_deg, 2) if annual_deg else None,
            'assessment': (
                'Normal degradation' if annual_deg and 0 < annual_deg < 1 else
                'Low/no degradation' if annual_deg and annual_deg <= 0 else
                'High degradation - investigate' if annual_deg and annual_deg > 1 else
                'Unable to assess'
            )
        }, indent=2)
    
    row = plant_deg.iloc[0]
    return json.dumps({
        'plant_id': int(plant_id),
        'degradation_rate_pct_per_year': round(row['annual_degradation_pct'], 2),
        'years_analyzed': int(row.get('years_of_data', 0)),
        'assessment': row.get('assessment', 'N/A')
    }, indent=2)


# =============================================================================
# PORTFOLIO ANALYSIS TOOLS
# =============================================================================

@tool
def find_underperforming_plants(state: str = None, threshold: float = -10, limit: int = 15) -> str:
    """
    Find plants performing below their technology-specific benchmark.
    
    Uses technology-aware benchmarks so fixed-tilt plants aren't unfairly
    compared to single-axis plants.
    
    Args:
        state: Filter to specific state (optional)
        threshold: Performance threshold vs benchmark, e.g., -10 means 10% below (default -10)
        limit: Maximum results (default 15)
    
    Returns:
        JSON list of underperforming plants
    """
    results = get_underperforming_plants(state, threshold, limit)
    
    return json.dumps({
        'filter_state': state,
        'threshold_pct': threshold,
        'plants_found': len(results),
        'underperformers': results
    }, indent=2)


@tool
def get_state_portfolio_summary(state: str) -> str:
    """
    Get comprehensive solar portfolio summary for a state.
    
    Includes plant count, total capacity, performance distribution,
    technology mix, and regional factors.
    
    Args:
        state: Two-letter state code
    
    Returns:
        JSON with portfolio analysis
    """
    plants = load_plants()
    tech = load_technology()
    state = state.upper()
    
    state_plants = plants[plants['state'] == state]
    
    if len(state_plants) == 0:
        return json.dumps({'error': f'No plants found in {state}'})
    
    # Merge with technology
    merged = state_plants.merge(
        tech[['plant_id', 'single_axis', 'fixed_tilt', 'bifacial']].drop_duplicates('plant_id'),
        on='plant_id',
        how='left'
    )
    
    # Basic stats
    result = {
        'state': state,
        'total_plants': len(state_plants),
        'total_capacity_mw': round(state_plants['capacity_mw'].sum(), 0),
        'total_generation_gwh': round(state_plants['net_generation_mwh'].sum() / 1000, 1),
        'avg_capacity_factor': round(state_plants['capacity_factor'].mean(), 1),
        'median_capacity_factor': round(state_plants['capacity_factor'].median(), 1),
        'cf_range': {
            'min': round(state_plants['capacity_factor'].min(), 1),
            'max': round(state_plants['capacity_factor'].max(), 1),
            'p25': round(state_plants['capacity_factor'].quantile(0.25), 1),
            'p75': round(state_plants['capacity_factor'].quantile(0.75), 1),
        }
    }
    
    # Technology mix
    sa_count = merged['single_axis'].sum()
    ft_count = merged['fixed_tilt'].sum()
    bi_count = merged['bifacial'].sum()
    
    result['technology_mix'] = {
        'single_axis_count': int(sa_count),
        'single_axis_pct': round(sa_count / len(merged) * 100, 1),
        'fixed_tilt_count': int(ft_count),
        'fixed_tilt_pct': round(ft_count / len(merged) * 100, 1),
        'bifacial_count': int(bi_count),
        'bifacial_pct': round(bi_count / len(merged) * 100, 1),
    }
    
    # Weather data
    weather = get_state_ghi(state, 2024)
    if 'error' not in weather:
        result['solar_resource'] = {
            'avg_ghi_kwh_m2_day': weather.get('avg_ghi_kwh_m2_day'),
            '2024_anomaly_pct': weather.get('weather_anomaly_pct')
        }
    
    # Curtailment
    curtailment = get_curtailment_rate(state, 2024)
    result['grid_curtailment'] = curtailment
    
    return json.dumps(result, indent=2)


@tool
def get_industry_overview(year: int = 2024) -> str:
    """
    Get industry-wide solar statistics and trends.
    
    Provides high-level overview of U.S. utility-scale solar industry.
    
    Args:
        year: Year for statistics (default 2024)
    
    Returns:
        JSON with industry summary
    """
    result = get_industry_summary(year)
    return json.dumps(result, indent=2)


# =============================================================================
# DIAGNOSTIC TOOLS
# =============================================================================

@tool
def diagnose_plant_issues(plant_id: int) -> str:
    """
    Comprehensive diagnostic analysis for a potentially underperforming plant.
    
    Checks:
    - Weather impact
    - Curtailment impact
    - Technology benchmark comparison
    - Historical degradation
    - Identifies likely cause of underperformance
    
    Args:
        plant_id: EIA plant ID number
    
    Returns:
        JSON with diagnostic findings and recommendations
    """
    # Get full analysis
    analysis = analyze_plant_performance(plant_id)
    
    if 'error' in analysis:
        return json.dumps(analysis)
    
    diagnostics = {
        'plant_id': plant_id,
        'plant_name': analysis['plant_name'],
        'state': analysis['state'],
        'actual_cf': analysis['actual_cf_2024'],
        'findings': [],
        'recommendations': []
    }
    
    # Check weather impact
    weather = analysis.get('weather_normalization', {})
    weather_impact = weather.get('weather_anomaly_pct', 0)
    
    if weather_impact < -3:
        diagnostics['findings'].append({
            'factor': 'Weather',
            'impact': 'Significant negative impact',
            'detail': f"Weather was {abs(weather_impact):.1f}% cloudier than normal, explaining some underperformance."
        })
    elif weather_impact > 3:
        diagnostics['findings'].append({
            'factor': 'Weather',
            'impact': 'Should have helped performance',
            'detail': f"Weather was {weather_impact:.1f}% sunnier than normal - underperformance is NOT weather-related."
        })
    else:
        diagnostics['findings'].append({
            'factor': 'Weather',
            'impact': 'Minimal',
            'detail': "Near-normal weather year - not a significant factor."
        })
    
    # Check curtailment
    curtailment = analysis.get('curtailment', {})
    curt_pct = curtailment.get('curtailment_pct', 0)
    
    if curt_pct >= 4:
        diagnostics['findings'].append({
            'factor': 'Grid Curtailment',
            'impact': 'High',
            'detail': f"Plant is in {curtailment.get('iso', 'region')} with {curt_pct:.1f}% curtailment rate."
        })
        diagnostics['recommendations'].append(
            "High curtailment region - consider battery storage or load-following contracts."
        )
    elif curt_pct >= 1:
        diagnostics['findings'].append({
            'factor': 'Grid Curtailment',
            'impact': 'Moderate',
            'detail': f"Some generation lost to curtailment ({curt_pct:.1f}%)."
        })
    else:
        diagnostics['findings'].append({
            'factor': 'Grid Curtailment',
            'impact': 'Minimal',
            'detail': "Grid constraints are not a significant factor."
        })
    
    # Check benchmark comparison
    vs_bench = analysis.get('vs_benchmark_pct')
    if vs_bench is not None:
        if vs_bench < -15:
            diagnostics['findings'].append({
                'factor': 'Equipment Performance',
                'impact': 'Severe underperformance',
                'detail': f"Plant is {abs(vs_bench):.0f}% below technology benchmark. Likely equipment issues."
            })
            diagnostics['recommendations'].append(
                "Urgent: Investigate inverter efficiency, soiling, module degradation, or tracker issues."
            )
        elif vs_bench < -10:
            diagnostics['findings'].append({
                'factor': 'Equipment Performance',
                'impact': 'Notable underperformance',
                'detail': f"Plant is {abs(vs_bench):.0f}% below technology benchmark."
            })
            diagnostics['recommendations'].append(
                "Schedule O&M review - check for soiling, partial shading, or inverter clipping."
            )
        elif vs_bench < -5:
            diagnostics['findings'].append({
                'factor': 'Equipment Performance',
                'impact': 'Slight underperformance',
                'detail': f"Plant is {abs(vs_bench):.0f}% below benchmark - within normal variation."
            })
        else:
            diagnostics['findings'].append({
                'factor': 'Equipment Performance',
                'impact': 'Good',
                'detail': f"Plant is performing at or above benchmark (+{vs_bench:.0f}%)."
            })
    
    # Overall assessment
    if not diagnostics['recommendations']:
        diagnostics['recommendations'].append(
            "No urgent issues identified. Continue standard monitoring."
        )
    
    diagnostics['overall_rating'] = analysis.get('performance_rating', 'Unknown')
    
    return json.dumps(diagnostics, indent=2)


# =============================================================================
# TOOL REGISTRY
# =============================================================================

import pandas as pd  # needed for pd.notna

TOOLS = [
    # Plant lookup
    search_plants,
    get_plant_details,
    get_plant_history,
    
    # Weather analysis
    get_weather_analysis,
    normalize_performance_for_weather,
    
    # Curtailment analysis
    get_curtailment_impact,
    get_caiso_curtailment_trends,
    get_caiso_seasonal_curtailment,
    
    # Technology analysis
    get_plant_technology_details,
    get_state_technology_benchmarks,
    compare_tracking_technologies,
    
    # Degradation analysis
    analyze_plant_degradation,
    
    # Portfolio analysis
    find_underperforming_plants,
    get_state_portfolio_summary,
    get_industry_overview,
    
    # Diagnostics
    diagnose_plant_issues,
]
