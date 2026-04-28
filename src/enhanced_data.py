"""
Enhanced Data Module for Solar Performance Agent
=================================================

Integrates real data from:
1. NSRDB - State-level GHI irradiance (2010-2024)
2. CAISO - California solar curtailment (2014-2025)
3. ERCOT - Texas solar generation (2010-2025)
4. EIA 860 - Technology data (tracking type, bifacial)

Author: Independent Study Project - UT Austin McCombs
Last Updated: April 2026
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import json

# =============================================================================
# DATA LOADING
# =============================================================================

DATA_DIR = Path(__file__).parent.parent / "data"

def _load_csv_safe(filename: str) -> Optional[pd.DataFrame]:
    """Safely load a CSV file, return None if not found."""
    filepath = DATA_DIR / filename
    if filepath.exists():
        return pd.read_csv(filepath)
    return None

# Load datasets at module initialization
_nsrdb_data = _load_csv_safe("nsrdb_weather_anomalies.csv")
_nsrdb_pivot = _load_csv_safe("nsrdb_state_ghi_pivot.csv")
_caiso_annual = _load_csv_safe("caiso_curtailment_annual.csv")
_caiso_monthly = _load_csv_safe("caiso_curtailment_monthly.csv")
_ercot_data = _load_csv_safe("ercot_generation_annual.csv")
_solar_tech = _load_csv_safe("solar_technology_all_years.csv")

# =============================================================================
# 1. NSRDB WEATHER / IRRADIANCE DATA
# =============================================================================

def get_state_ghi_data(state: str, year: int = 2024) -> Dict:
    """
    Get GHI irradiance data for a state from NSRDB.
    
    Returns:
        Dict with ghi_kwh_m2_day, avg_ghi_15yr, weather_anomaly_pct
    """
    if _nsrdb_data is None:
        return _get_fallback_ghi(state)
    
    # Filter for state and year
    mask = (_nsrdb_data['state'] == state) & (_nsrdb_data['year'] == year)
    row = _nsrdb_data[mask]
    
    if len(row) == 0:
        # Try to get average for state
        state_data = _nsrdb_data[_nsrdb_data['state'] == state]
        if len(state_data) > 0:
            return {
                'state': state,
                'year': year,
                'ghi_kwh_m2_day': round(state_data['avg_ghi_15yr'].iloc[0], 2),
                'avg_ghi_15yr': round(state_data['avg_ghi_15yr'].iloc[0], 2),
                'weather_anomaly_pct': 0.0,
                'data_source': 'NSRDB (average)',
            }
        return _get_fallback_ghi(state)
    
    row = row.iloc[0]
    return {
        'state': state,
        'year': year,
        'ghi_kwh_m2_day': round(row['ghi_kwh_m2_day'], 2),
        'avg_ghi_15yr': round(row['avg_ghi_15yr'], 2),
        'weather_anomaly_pct': round(row['weather_anomaly_pct'], 2),
        'avg_temp_c': round(row['avg_temp_c'], 1) if 'avg_temp_c' in row else None,
        'data_source': 'NSRDB',
    }


def get_weather_anomaly(state: str, year: int = 2024) -> float:
    """Get weather anomaly percentage for a state-year."""
    data = get_state_ghi_data(state, year)
    return data.get('weather_anomaly_pct', 0.0) / 100  # Convert to decimal


def get_historical_ghi(state: str) -> Dict:
    """Get historical GHI data for a state (2010-2024)."""
    if _nsrdb_pivot is None:
        return {'state': state, 'error': 'NSRDB data not loaded'}
    
    row = _nsrdb_pivot[_nsrdb_pivot['state'] == state]
    if len(row) == 0:
        return {'state': state, 'error': f'No data for state {state}'}
    
    row = row.iloc[0]
    years = [c for c in _nsrdb_pivot.columns if c != 'state']
    
    ghi_by_year = {}
    for year in years:
        val = row[year]
        if pd.notna(val):
            ghi_by_year[int(year)] = round(float(val), 2)
    
    return {
        'state': state,
        'ghi_by_year': ghi_by_year,
        'avg_ghi': round(np.mean(list(ghi_by_year.values())), 2),
        'min_ghi': round(min(ghi_by_year.values()), 2),
        'max_ghi': round(max(ghi_by_year.values()), 2),
        'variability_pct': round((max(ghi_by_year.values()) - min(ghi_by_year.values())) / np.mean(list(ghi_by_year.values())) * 100, 1),
    }


def _get_fallback_ghi(state: str) -> Dict:
    """Fallback GHI data when NSRDB is not available."""
    # Approximate GHI values by region
    FALLBACK_GHI = {
        'AZ': 5.77, 'NV': 5.55, 'CA': 5.46, 'NM': 5.50, 'UT': 5.20,
        'TX': 5.03, 'FL': 5.22, 'CO': 4.97, 'GA': 4.78, 'SC': 4.73,
        'NC': 4.63, 'TN': 4.46, 'VA': 4.38, 'MD': 4.21, 'IL': 4.20,
        'IN': 4.14, 'NJ': 4.11, 'MA': 4.02, 'OH': 3.99, 'PA': 3.93,
        'MN': 3.88, 'NY': 3.78,
    }
    return {
        'state': state,
        'ghi_kwh_m2_day': FALLBACK_GHI.get(state, 4.5),
        'avg_ghi_15yr': FALLBACK_GHI.get(state, 4.5),
        'weather_anomaly_pct': 0.0,
        'data_source': 'Fallback estimates',
    }


# =============================================================================
# 2. CAISO CURTAILMENT DATA
# =============================================================================

def get_caiso_curtailment(year: int = 2024) -> Dict:
    """Get CAISO solar curtailment data for a year."""
    if _caiso_annual is None:
        return _get_fallback_caiso(year)
    
    row = _caiso_annual[_caiso_annual['year'] == year]
    if len(row) == 0:
        return _get_fallback_caiso(year)
    
    row = row.iloc[0]
    return {
        'year': year,
        'iso': 'CAISO',
        'solar_production_gwh': round(row['solar_production_gwh'], 1),
        'solar_curtailment_gwh': round(row['solar_curtailment_gwh'], 1),
        'curtailment_pct': round(row['solar_curtailment_pct'], 2),
        'wind_production_gwh': round(row.get('wind_production_gwh', 0), 1),
        'wind_curtailment_gwh': round(row.get('wind_curtailment_gwh', 0), 1),
        'data_source': 'CAISO Production & Curtailment Reports',
    }


def get_caiso_monthly_curtailment(year: int = 2024) -> List[Dict]:
    """Get monthly CAISO curtailment data."""
    if _caiso_monthly is None:
        return []
    
    data = _caiso_monthly[_caiso_monthly['year'] == year]
    return data.to_dict('records')


def get_caiso_historical() -> pd.DataFrame:
    """Get all historical CAISO curtailment data."""
    if _caiso_annual is not None:
        return _caiso_annual.copy()
    return pd.DataFrame()


def _get_fallback_caiso(year: int) -> Dict:
    """Fallback CAISO data."""
    # Historical curtailment rates from processed data
    rates = {
        2014: 0.33, 2015: 0.87, 2016: 1.09, 2017: 1.34, 2018: 1.53,
        2019: 3.12, 2020: 4.75, 2021: 4.02, 2022: 5.89, 2023: 5.93,
        2024: 5.90, 2025: 4.22,
    }
    return {
        'year': year,
        'iso': 'CAISO',
        'curtailment_pct': rates.get(year, 5.0),
        'data_source': 'Fallback estimates',
    }


# =============================================================================
# 3. ERCOT GENERATION DATA
# =============================================================================

def get_ercot_generation(year: int = 2024) -> Dict:
    """Get ERCOT solar generation data for a year."""
    if _ercot_data is None:
        return _get_fallback_ercot(year)
    
    row = _ercot_data[_ercot_data['year'] == year]
    if len(row) == 0:
        return _get_fallback_ercot(year)
    
    row = row.iloc[0]
    return {
        'year': year,
        'iso': 'ERCOT',
        'solar_gwh': round(row['solar_gwh'], 1),
        'wind_gwh': round(row['wind_gwh'], 1),
        'total_gwh': round(row['total_gwh'], 1),
        'solar_pct': round(row['solar_pct'], 2),
        'wind_pct': round(row['wind_pct'], 2),
        'renewable_pct': round(row['solar_pct'] + row['wind_pct'], 2),
        'data_source': 'ERCOT Fuel Mix Reports',
    }


def get_ercot_historical() -> pd.DataFrame:
    """Get all historical ERCOT generation data."""
    if _ercot_data is not None:
        return _ercot_data.copy()
    return pd.DataFrame()


def _get_fallback_ercot(year: int) -> Dict:
    """Fallback ERCOT data."""
    return {
        'year': year,
        'iso': 'ERCOT',
        'solar_pct': 10.0,
        'wind_pct': 24.0,
        'data_source': 'Fallback estimates',
    }


# =============================================================================
# 4. CURTAILMENT BY ISO REGION
# =============================================================================

# State to ISO mapping
STATE_TO_ISO = {
    # CAISO
    'CA': 'CAISO',
    # ERCOT
    'TX': 'ERCOT',
    # PJM
    'PA': 'PJM', 'NJ': 'PJM', 'MD': 'PJM', 'DE': 'PJM', 'VA': 'PJM',
    'WV': 'PJM', 'OH': 'PJM', 'KY': 'PJM', 'IN': 'PJM', 'IL': 'PJM',
    'MI': 'PJM', 'NC': 'PJM', 'DC': 'PJM',
    # MISO
    'MN': 'MISO', 'WI': 'MISO', 'IA': 'MISO', 'MO': 'MISO', 'AR': 'MISO',
    'LA': 'MISO', 'MS': 'MISO', 'ND': 'MISO', 'SD': 'MISO', 'MT': 'MISO',
    # SPP
    'OK': 'SPP', 'KS': 'SPP', 'NE': 'SPP', 'NM': 'SPP',
    # ISO-NE
    'MA': 'ISO-NE', 'CT': 'ISO-NE', 'RI': 'ISO-NE', 'NH': 'ISO-NE',
    'VT': 'ISO-NE', 'ME': 'ISO-NE',
    # NYISO
    'NY': 'NYISO',
    # Non-ISO (Southeast, West)
    'FL': 'FRCC', 'GA': 'SERC', 'SC': 'SERC', 'AL': 'SERC', 'TN': 'SERC',
    'AZ': 'WECC', 'NV': 'WECC', 'UT': 'WECC', 'CO': 'WECC', 'WY': 'WECC',
    'ID': 'WECC', 'OR': 'WECC', 'WA': 'WECC',
}

# Curtailment rates by ISO (2024 data)
ISO_CURTAILMENT_RATES = {
    'CAISO': 5.9,   # From actual CAISO data
    'ERCOT': 2.0,   # Estimated from reports
    'SPP': 1.6,
    'MISO': 1.0,
    'PJM': 0.3,
    'NYISO': 0.2,
    'ISO-NE': 0.2,
    'WECC': 1.5,    # Non-CAISO Western
    'SERC': 0.5,    # Southeast
    'FRCC': 0.3,    # Florida
}


def get_curtailment_for_state(state: str, year: int = 2024) -> Dict:
    """Get curtailment data for any state based on its ISO."""
    iso = STATE_TO_ISO.get(state, 'Unknown')
    
    # For California, use actual CAISO data
    if iso == 'CAISO':
        caiso_data = get_caiso_curtailment(year)
        return {
            'state': state,
            'iso': iso,
            'year': year,
            'curtailment_pct': caiso_data['curtailment_pct'],
            'solar_curtailment_gwh': caiso_data.get('solar_curtailment_gwh'),
            'peak_months': ['March', 'April', 'May'],
            'data_source': 'CAISO actual data',
        }
    
    # For other ISOs, use estimated rates
    rate = ISO_CURTAILMENT_RATES.get(iso, 0.5)
    return {
        'state': state,
        'iso': iso,
        'year': year,
        'curtailment_pct': rate,
        'data_source': 'ISO regional estimates',
    }


def estimate_curtailment_impact(state: str, capacity_mw: float, year: int = 2024) -> Dict:
    """Estimate curtailment impact on a plant's generation."""
    curt_data = get_curtailment_for_state(state, year)
    curt_rate = curt_data['curtailment_pct'] / 100
    
    # Estimate annual generation (assume 20% CF)
    potential_gwh = capacity_mw * 8760 * 0.20 / 1000
    curtailed_gwh = potential_gwh * curt_rate
    actual_gwh = potential_gwh - curtailed_gwh
    
    return {
        'state': state,
        'iso': curt_data['iso'],
        'capacity_mw': capacity_mw,
        'curtailment_rate_pct': curt_data['curtailment_pct'],
        'estimated_potential_gwh': round(potential_gwh, 2),
        'estimated_curtailed_gwh': round(curtailed_gwh, 2),
        'estimated_actual_gwh': round(actual_gwh, 2),
        'cf_impact_pct': round(curt_rate * 100, 2),
    }


# =============================================================================
# 5. TECHNOLOGY DATA (TRACKING TYPE)
# =============================================================================

def get_plant_technology(plant_id: int) -> Dict:
    """Get technology data for a plant (tracking type, bifacial, etc.)."""
    if _solar_tech is None:
        return {'plant_id': plant_id, 'error': 'Technology data not loaded'}
    
    # Get latest record for plant
    plant_data = _solar_tech[_solar_tech['plant_id'] == plant_id]
    if len(plant_data) == 0:
        return {'plant_id': plant_id, 'tracking_type': 'Unknown', 'bifacial': False}
    
    latest = plant_data.sort_values('data_year').iloc[-1]
    
    # Determine tracking type
    if latest.get('single_axis', False):
        tracking = 'Single-Axis'
    elif latest.get('fixed_tilt', False):
        tracking = 'Fixed-Tilt'
    else:
        tracking = 'Unknown'
    
    return {
        'plant_id': plant_id,
        'tracking_type': tracking,
        'bifacial': bool(latest.get('bifacial', False)),
        'tilt_angle': latest.get('tilt_angle'),
        'data_year': int(latest.get('data_year', 0)),
    }


def get_tracking_type_benchmarks() -> Dict:
    """Get capacity factor benchmarks by tracking type."""
    return {
        'Single-Axis': {
            'median_cf': 0.218,
            'cf_range': (0.18, 0.28),
            'capacity_share': 0.80,
            'advantage_vs_fixed': '+21%',
        },
        'Fixed-Tilt': {
            'median_cf': 0.180,
            'cf_range': (0.14, 0.22),
            'capacity_share': 0.17,
        },
    }


# =============================================================================
# 6. WEATHER-NORMALIZED PERFORMANCE
# =============================================================================

def calculate_weather_normalized_cf(
    actual_cf: float,
    benchmark_cf: float,
    state: str,
    year: int = 2024
) -> Dict:
    """
    Calculate weather-normalized capacity factor.
    
    Adjusts for whether the year was sunnier or cloudier than normal.
    """
    # Get weather anomaly (as decimal, e.g., 0.03 for +3%)
    anomaly_pct = get_weather_anomaly(state, year)
    
    # Adjust benchmark for weather
    # If year was 3% cloudier (anomaly = -0.03), expected CF is 3% lower
    weather_adjusted_benchmark = benchmark_cf * (1 + anomaly_pct)
    
    # Raw performance ratio
    raw_pr = actual_cf / benchmark_cf if benchmark_cf > 0 else 0
    
    # Weather-normalized performance ratio
    normalized_pr = actual_cf / weather_adjusted_benchmark if weather_adjusted_benchmark > 0 else 0
    
    # Performance gap analysis
    total_gap = benchmark_cf - actual_cf
    weather_explained = benchmark_cf * (-anomaly_pct)
    unexplained_gap = total_gap - weather_explained
    
    return {
        'actual_cf': round(actual_cf, 4),
        'benchmark_cf': round(benchmark_cf, 4),
        'weather_anomaly_pct': round(anomaly_pct * 100, 1),
        'weather_adjusted_benchmark': round(weather_adjusted_benchmark, 4),
        'raw_performance_ratio': round(raw_pr, 3),
        'weather_normalized_pr': round(normalized_pr, 3),
        'total_gap_pct': round(total_gap / benchmark_cf * 100, 1) if benchmark_cf > 0 else 0,
        'weather_explained_pct': round(weather_explained / benchmark_cf * 100, 1) if benchmark_cf > 0 else 0,
        'unexplained_gap_pct': round(unexplained_gap / benchmark_cf * 100, 1) if benchmark_cf > 0 else 0,
        'interpretation': _interpret_performance(normalized_pr, anomaly_pct),
    }


def _interpret_performance(normalized_pr: float, anomaly: float) -> str:
    """Generate human-readable interpretation."""
    if anomaly < -0.02:  # Cloudier than normal
        if normalized_pr >= 0.95:
            return "Excellent - performing well despite poor weather"
        elif normalized_pr >= 0.85:
            return "Good - underperformance largely explained by weather"
        else:
            return "Underperforming even after weather adjustment - investigate equipment"
    elif anomaly > 0.02:  # Sunnier than normal
        if normalized_pr >= 0.95:
            return "Excellent - capturing favorable weather conditions"
        elif normalized_pr < 0.85:
            return "Concern - underperforming despite favorable weather"
        else:
            return "Normal - performance aided by good weather"
    else:  # Normal weather
        if normalized_pr >= 0.95:
            return "Excellent performance"
        elif normalized_pr >= 0.85:
            return "Normal performance"
        else:
            return "Underperforming - weather not a factor"


# =============================================================================
# 7. COMPREHENSIVE PLANT ANALYSIS
# =============================================================================

def get_enhanced_plant_analysis(
    plant_id: int,
    state: str,
    capacity_mw: float,
    actual_cf: float,
    benchmark_cf: float,
    year: int = 2024
) -> Dict:
    """
    Get comprehensive enhanced analysis for a plant combining all data sources.
    """
    # Weather data
    weather = get_state_ghi_data(state, year)
    
    # Curtailment data
    curtailment = get_curtailment_for_state(state, year)
    
    # Technology data
    technology = get_plant_technology(plant_id)
    
    # Weather-normalized performance
    performance = calculate_weather_normalized_cf(actual_cf, benchmark_cf, state, year)
    
    # Curtailment-adjusted expected CF
    curt_rate = curtailment['curtailment_pct'] / 100
    curtailment_adjusted_cf = benchmark_cf * (1 - curt_rate)
    
    # Combined adjustment (weather + curtailment)
    combined_adjusted_cf = benchmark_cf * (1 + weather.get('weather_anomaly_pct', 0) / 100) * (1 - curt_rate)
    
    return {
        'plant_id': plant_id,
        'state': state,
        'capacity_mw': capacity_mw,
        'year': year,
        
        # Actual vs Expected
        'actual_cf': round(actual_cf, 4),
        'benchmark_cf': round(benchmark_cf, 4),
        'weather_adjusted_cf': round(performance['weather_adjusted_benchmark'], 4),
        'curtailment_adjusted_cf': round(curtailment_adjusted_cf, 4),
        'fully_adjusted_cf': round(combined_adjusted_cf, 4),
        
        # Performance metrics
        'raw_performance_ratio': performance['raw_performance_ratio'],
        'weather_normalized_pr': performance['weather_normalized_pr'],
        
        # Weather impact
        'weather': {
            'ghi_kwh_m2_day': weather.get('ghi_kwh_m2_day'),
            'anomaly_pct': weather.get('weather_anomaly_pct', 0),
            'impact_on_cf': round(benchmark_cf * weather.get('weather_anomaly_pct', 0) / 100, 4),
        },
        
        # Curtailment impact
        'curtailment': {
            'iso': curtailment['iso'],
            'rate_pct': curtailment['curtailment_pct'],
            'impact_on_cf': round(benchmark_cf * curt_rate, 4),
        },
        
        # Technology
        'technology': {
            'tracking_type': technology.get('tracking_type', 'Unknown'),
            'bifacial': technology.get('bifacial', False),
        },
        
        # Diagnosis
        'diagnosis': {
            'interpretation': performance['interpretation'],
            'weather_explained_pct': performance['weather_explained_pct'],
            'unexplained_gap_pct': performance['unexplained_gap_pct'],
        },
    }


# =============================================================================
# 8. JSON OUTPUT FUNCTIONS (For Agent Tools)
# =============================================================================

def get_weather_analysis_json(state: str, year: int = 2024) -> str:
    """Get weather analysis as JSON string for agent."""
    data = get_state_ghi_data(state, year)
    historical = get_historical_ghi(state)
    
    result = {
        'state': state,
        'year': year,
        'current_year': data,
        'historical_summary': {
            'avg_ghi': historical.get('avg_ghi'),
            'variability_pct': historical.get('variability_pct'),
        },
    }
    return json.dumps(result, indent=2)


def get_curtailment_analysis_json(state: str, year: int = 2024) -> str:
    """Get curtailment analysis as JSON string for agent."""
    data = get_curtailment_for_state(state, year)
    
    # Add CAISO historical if California
    if state == 'CA' and _caiso_annual is not None:
        data['historical'] = _caiso_annual.to_dict('records')
    
    return json.dumps(data, indent=2, default=str)


def get_full_enhanced_analysis_json(
    plant_id: int,
    state: str,
    capacity_mw: float,
    actual_cf: float,
    benchmark_cf: float,
    year: int = 2024
) -> str:
    """Get full enhanced analysis as JSON string for agent."""
    analysis = get_enhanced_plant_analysis(
        plant_id, state, capacity_mw, actual_cf, benchmark_cf, year
    )
    return json.dumps(analysis, indent=2, default=str)


# =============================================================================
# 9. DATA SUMMARY FUNCTIONS
# =============================================================================

def get_data_inventory() -> Dict:
    """Return summary of loaded data."""
    return {
        'nsrdb_loaded': _nsrdb_data is not None,
        'nsrdb_records': len(_nsrdb_data) if _nsrdb_data is not None else 0,
        'nsrdb_states': list(_nsrdb_data['state'].unique()) if _nsrdb_data is not None else [],
        'caiso_loaded': _caiso_annual is not None,
        'caiso_years': list(_caiso_annual['year'].unique()) if _caiso_annual is not None else [],
        'ercot_loaded': _ercot_data is not None,
        'ercot_years': list(_ercot_data['year'].unique()) if _ercot_data is not None else [],
        'technology_loaded': _solar_tech is not None,
        'technology_records': len(_solar_tech) if _solar_tech is not None else 0,
    }


if __name__ == "__main__":
    # Test the module
    print("Enhanced Data Module - Test")
    print("="*60)
    
    inventory = get_data_inventory()
    print(f"NSRDB loaded: {inventory['nsrdb_loaded']} ({inventory['nsrdb_records']} records)")
    print(f"CAISO loaded: {inventory['caiso_loaded']} (years: {inventory['caiso_years']})")
    print(f"ERCOT loaded: {inventory['ercot_loaded']} (years: {inventory['ercot_years']})")
    print(f"Technology loaded: {inventory['technology_loaded']} ({inventory['technology_records']} records)")
    
    print("\n" + "="*60)
    print("Sample: Texas 2024")
    print("="*60)
    print(json.dumps(get_state_ghi_data('TX', 2024), indent=2))
    print(json.dumps(get_curtailment_for_state('TX', 2024), indent=2))
    
    print("\n" + "="*60)
    print("Sample: California 2024")
    print("="*60)
    print(json.dumps(get_caiso_curtailment(2024), indent=2))
