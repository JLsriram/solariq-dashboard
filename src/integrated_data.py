"""
Integrated Data Module for Solar Performance Agent
===================================================

Loads and provides access to all data sources:
- NSRDB irradiance data (2010-2024) for weather normalization
- CAISO curtailment data (2014-2025) for California plants
- ERCOT generation data (2010-2025) for Texas plants  
- EIA 860 technology data (tracking type, bifacial)
- Plant performance and historical data

All data is REAL - sourced from EIA, NREL NSRDB, CAISO, and ERCOT.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple, List
from functools import lru_cache

# Data directory
DATA_DIR = Path(__file__).parent.parent / "data"


# =============================================================================
# DATA LOADERS
# =============================================================================

@lru_cache(maxsize=1)
def load_plants() -> pd.DataFrame:
    """Load main plant data with 2024 performance."""
    return pd.read_csv(DATA_DIR / "solar_plants_full.csv")


@lru_cache(maxsize=1)
def load_historical() -> pd.DataFrame:
    """Load historical plant-year performance data."""
    return pd.read_csv(DATA_DIR / "solar_historical_with_cf.csv")


@lru_cache(maxsize=1)
def load_technology() -> pd.DataFrame:
    """Load solar technology data (tracking type, bifacial, etc.)."""
    return pd.read_csv(DATA_DIR / "solar_technology_all_years.csv")


@lru_cache(maxsize=1)
def load_nsrdb_irradiance() -> pd.DataFrame:
    """Load NSRDB state-level irradiance data 2010-2024."""
    return pd.read_csv(DATA_DIR / "nsrdb_state_irradiance_2010_2024.csv")


@lru_cache(maxsize=1)
def load_nsrdb_anomalies() -> pd.DataFrame:
    """Load NSRDB weather anomalies (% deviation from 15-year average)."""
    return pd.read_csv(DATA_DIR / "nsrdb_weather_anomalies.csv")


@lru_cache(maxsize=1)
def load_caiso_curtailment() -> pd.DataFrame:
    """Load CAISO annual curtailment data 2014-2025."""
    return pd.read_csv(DATA_DIR / "caiso_curtailment_annual.csv")


@lru_cache(maxsize=1)
def load_caiso_monthly() -> pd.DataFrame:
    """Load CAISO monthly curtailment data."""
    return pd.read_csv(DATA_DIR / "caiso_curtailment_monthly.csv")


@lru_cache(maxsize=1)
def load_ercot_generation() -> pd.DataFrame:
    """Load ERCOT annual generation data 2010-2025."""
    return pd.read_csv(DATA_DIR / "ercot_generation_annual.csv")


@lru_cache(maxsize=1)
def load_degradation() -> pd.DataFrame:
    """Load plant degradation analysis data."""
    return pd.read_csv(DATA_DIR / "plant_degradation_corrected.csv")


# =============================================================================
# STATE TO ISO MAPPING
# =============================================================================

STATE_TO_ISO = {
    # CAISO (California)
    'CA': 'CAISO',
    
    # ERCOT (Texas - most of it)
    'TX': 'ERCOT',
    
    # PJM (Mid-Atlantic, Midwest)
    'PA': 'PJM', 'NJ': 'PJM', 'MD': 'PJM', 'DE': 'PJM', 'VA': 'PJM',
    'WV': 'PJM', 'OH': 'PJM', 'KY': 'PJM', 'IN': 'PJM', 'IL': 'PJM',
    'MI': 'PJM', 'NC': 'PJM', 'DC': 'PJM',
    
    # MISO (Midwest)
    'MN': 'MISO', 'WI': 'MISO', 'IA': 'MISO', 'MO': 'MISO', 'AR': 'MISO',
    'LA': 'MISO', 'MS': 'MISO', 'ND': 'MISO', 'SD': 'MISO', 'MT': 'MISO',
    
    # SPP (Central)
    'OK': 'SPP', 'KS': 'SPP', 'NE': 'SPP', 'NM': 'SPP',
    
    # ISO-NE (New England)
    'MA': 'ISO-NE', 'CT': 'ISO-NE', 'RI': 'ISO-NE', 'NH': 'ISO-NE',
    'VT': 'ISO-NE', 'ME': 'ISO-NE',
    
    # NYISO (New York)
    'NY': 'NYISO',
    
    # Non-ISO regions
    'FL': 'FRCC', 'GA': 'SERC', 'SC': 'SERC', 'AL': 'SERC', 'TN': 'SERC',
    'AZ': 'WECC', 'NV': 'WECC', 'UT': 'WECC', 'CO': 'WECC', 'WY': 'WECC',
    'ID': 'WECC', 'OR': 'WECC', 'WA': 'WECC',
}


# =============================================================================
# CURTAILMENT DATA ACCESS
# =============================================================================

def get_curtailment_rate(state: str, year: int = 2024) -> Dict:
    """
    Get curtailment rate for a state/year based on its ISO region.
    
    Returns dict with:
    - iso: The ISO/RTO region
    - curtailment_pct: Curtailment percentage
    - source: Data source (CAISO actual, ERCOT estimated, etc.)
    """
    iso = STATE_TO_ISO.get(state, 'Unknown')
    
    if iso == 'CAISO':
        # Use actual CAISO data
        caiso = load_caiso_curtailment()
        year_data = caiso[caiso['year'] == year]
        if len(year_data) > 0:
            return {
                'iso': 'CAISO',
                'curtailment_pct': float(year_data['solar_curtailment_pct'].iloc[0]),
                'curtailed_gwh': float(year_data['solar_curtailment_gwh'].iloc[0]),
                'source': 'CAISO actual data'
            }
    
    elif iso == 'ERCOT':
        # ERCOT doesn't publish plant-level curtailment
        # Estimate based on industry reports (~2% in 2024)
        ercot_estimates = {
            2020: 1.3, 2021: 1.5, 2022: 1.7, 2023: 1.8, 2024: 2.0, 2025: 2.2
        }
        return {
            'iso': 'ERCOT',
            'curtailment_pct': ercot_estimates.get(year, 2.0),
            'source': 'ERCOT estimate (no plant-level data published)'
        }
    
    elif iso in ['PJM', 'NYISO', 'ISO-NE']:
        # Eastern ISOs have minimal curtailment
        return {
            'iso': iso,
            'curtailment_pct': 0.2,
            'source': f'{iso} estimate (minimal curtailment in eastern grid)'
        }
    
    elif iso in ['SPP', 'MISO']:
        # Central ISOs have moderate curtailment
        return {
            'iso': iso,
            'curtailment_pct': 1.5,
            'source': f'{iso} estimate'
        }
    
    else:
        # Non-ISO regions (WECC, SERC, FRCC)
        return {
            'iso': iso if iso != 'Unknown' else 'Non-ISO',
            'curtailment_pct': 0.5,
            'source': 'Non-ISO region estimate'
        }


def get_caiso_monthly_curtailment(year: int, month: int) -> Optional[Dict]:
    """Get CAISO monthly curtailment data."""
    monthly = load_caiso_monthly()
    data = monthly[(monthly['year'] == year) & (monthly['month'] == month)]
    
    if len(data) > 0:
        row = data.iloc[0]
        return {
            'year': year,
            'month': month,
            'solar_production_gwh': float(row['solar_production_gwh']),
            'solar_curtailment_gwh': float(row['solar_curtailment_gwh']),
            'curtailment_pct': float(row['curtailment_pct'])
        }
    return None


# =============================================================================
# WEATHER / IRRADIANCE DATA ACCESS
# =============================================================================

def get_state_ghi(state: str, year: int = None) -> Dict:
    """
    Get GHI (Global Horizontal Irradiance) data for a state.
    
    Returns:
    - avg_ghi_kwh_m2_day: 15-year average daily GHI
    - year_ghi: GHI for specific year (if provided)
    - weather_anomaly_pct: % deviation from average
    """
    nsrdb = load_nsrdb_anomalies()
    state_data = nsrdb[nsrdb['state'] == state]
    
    if len(state_data) == 0:
        return {'error': f'No NSRDB data for state {state}'}
    
    result = {
        'state': state,
        'avg_ghi_kwh_m2_day': float(state_data['avg_ghi_15yr'].iloc[0]),
        'years_available': sorted(state_data['year'].unique().tolist())
    }
    
    if year:
        year_data = state_data[state_data['year'] == year]
        if len(year_data) > 0:
            result['year'] = year
            result['year_ghi_kwh_m2_day'] = float(year_data['ghi_kwh_m2_day'].iloc[0])
            result['weather_anomaly_pct'] = float(year_data['weather_anomaly_pct'].iloc[0])
    
    return result


def get_weather_normalized_cf(
    plant_id: int,
    actual_cf: float,
    state: str,
    year: int
) -> Dict:
    """
    Calculate weather-normalized capacity factor.
    
    Adjusts actual CF for weather anomalies to show what CF would have been
    in a "normal" weather year.
    """
    weather = get_state_ghi(state, year)
    
    if 'error' in weather:
        return {
            'actual_cf': actual_cf,
            'normalized_cf': actual_cf,
            'adjustment': 0,
            'note': 'No weather data available for normalization'
        }
    
    anomaly_pct = weather.get('weather_anomaly_pct', 0)
    
    # If weather was +3% sunnier than normal, actual CF was inflated by ~3%
    # So normalized CF = actual / (1 + anomaly/100)
    adjustment_factor = 1 + (anomaly_pct / 100)
    normalized_cf = actual_cf / adjustment_factor
    
    return {
        'plant_id': plant_id,
        'year': year,
        'state': state,
        'actual_cf': round(actual_cf, 2),
        'normalized_cf': round(normalized_cf, 2),
        'weather_anomaly_pct': round(anomaly_pct, 2),
        'adjustment_pct': round((normalized_cf - actual_cf) / actual_cf * 100, 2),
        'interpretation': (
            f"Weather was {abs(anomaly_pct):.1f}% {'sunnier' if anomaly_pct > 0 else 'cloudier'} "
            f"than the 15-year average. Normalized CF adjusts for this."
        )
    }


# =============================================================================
# TECHNOLOGY DATA ACCESS
# =============================================================================

def get_plant_technology(plant_id: int) -> Dict:
    """Get technology details for a plant (tracking type, bifacial, etc.)."""
    tech = load_technology()
    plant_tech = tech[tech['plant_id'] == plant_id]
    
    if len(plant_tech) == 0:
        return {'plant_id': plant_id, 'error': 'No technology data found'}
    
    # Get latest record
    latest = plant_tech.sort_values('data_year').iloc[-1]
    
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
        'capacity_mw': float(latest.get('capacity_mw', 0)),
        'data_year': int(latest.get('data_year', 0))
    }


def get_technology_benchmarks(state: str) -> Dict:
    """
    Get CF benchmarks by technology type for a state.
    
    Returns expected CF ranges for single-axis vs fixed-tilt in this state.
    """
    plants = load_plants()
    tech = load_technology()
    
    # Merge plant performance with technology
    merged = plants.merge(
        tech[['plant_id', 'single_axis', 'fixed_tilt']].drop_duplicates('plant_id'),
        on='plant_id',
        how='left'
    )
    
    state_plants = merged[merged['state'] == state]
    
    if len(state_plants) == 0:
        return {'state': state, 'error': 'No plants in state'}
    
    # Calculate benchmarks
    single_axis = state_plants[state_plants['single_axis'] == True]['capacity_factor']
    fixed_tilt = state_plants[state_plants['fixed_tilt'] == True]['capacity_factor']
    
    return {
        'state': state,
        'single_axis': {
            'count': len(single_axis),
            'median_cf': round(single_axis.median(), 1) if len(single_axis) > 0 else None,
            'p25_cf': round(single_axis.quantile(0.25), 1) if len(single_axis) > 0 else None,
            'p75_cf': round(single_axis.quantile(0.75), 1) if len(single_axis) > 0 else None,
        },
        'fixed_tilt': {
            'count': len(fixed_tilt),
            'median_cf': round(fixed_tilt.median(), 1) if len(fixed_tilt) > 0 else None,
            'p25_cf': round(fixed_tilt.quantile(0.25), 1) if len(fixed_tilt) > 0 else None,
            'p75_cf': round(fixed_tilt.quantile(0.75), 1) if len(fixed_tilt) > 0 else None,
        },
        'tracking_advantage_pct': round(
            (single_axis.median() / fixed_tilt.median() - 1) * 100, 1
        ) if len(single_axis) > 0 and len(fixed_tilt) > 0 else None
    }


# =============================================================================
# COMPREHENSIVE PLANT ANALYSIS
# =============================================================================

def analyze_plant_performance(plant_id: int) -> Dict:
    """
    Comprehensive performance analysis for a single plant.
    
    Combines:
    - Current performance data
    - Technology specifications
    - Weather normalization
    - Curtailment impact
    - Comparison to technology-specific benchmarks
    """
    plants = load_plants()
    plant = plants[plants['plant_id'] == plant_id]
    
    if len(plant) == 0:
        return {'error': f'Plant {plant_id} not found'}
    
    plant = plant.iloc[0]
    state = plant['state']
    
    # Basic info
    result = {
        'plant_id': int(plant_id),
        'plant_name': plant['plant_name'],
        'state': state,
        'capacity_mw': float(plant['capacity_mw']),
        'operating_year': int(plant['operating_year']) if pd.notna(plant['operating_year']) else None,
        'actual_cf_2024': float(plant['capacity_factor']),
        'generation_mwh_2024': float(plant['net_generation_mwh']),
    }
    
    # Technology
    tech = get_plant_technology(plant_id)
    result['technology'] = tech
    
    # Weather normalization
    weather_norm = get_weather_normalized_cf(
        plant_id, 
        plant['capacity_factor'], 
        state, 
        2024
    )
    result['weather_normalization'] = weather_norm
    
    # Curtailment impact
    curtailment = get_curtailment_rate(state, 2024)
    result['curtailment'] = curtailment
    
    # Potential CF (if no curtailment)
    curt_pct = curtailment.get('curtailment_pct', 0)
    potential_cf = plant['capacity_factor'] / (1 - curt_pct/100)
    result['potential_cf_no_curtailment'] = round(potential_cf, 2)
    
    # Technology-specific benchmark comparison
    benchmarks = get_technology_benchmarks(state)
    tracking_type = tech.get('tracking_type', 'Unknown')
    
    if tracking_type == 'Single-Axis' and benchmarks.get('single_axis', {}).get('median_cf'):
        benchmark_cf = benchmarks['single_axis']['median_cf']
        result['benchmark_cf'] = benchmark_cf
        result['vs_benchmark_pct'] = round(
            (plant['capacity_factor'] - benchmark_cf) / benchmark_cf * 100, 1
        )
        result['benchmark_type'] = f'{state} Single-Axis median'
    elif tracking_type == 'Fixed-Tilt' and benchmarks.get('fixed_tilt', {}).get('median_cf'):
        benchmark_cf = benchmarks['fixed_tilt']['median_cf']
        result['benchmark_cf'] = benchmark_cf
        result['vs_benchmark_pct'] = round(
            (plant['capacity_factor'] - benchmark_cf) / benchmark_cf * 100, 1
        )
        result['benchmark_type'] = f'{state} Fixed-Tilt median'
    
    # Performance assessment
    vs_bench = result.get('vs_benchmark_pct', 0)
    if vs_bench >= 5:
        result['performance_rating'] = 'Excellent'
        result['assessment'] = 'Plant is performing above expectations for its technology and location.'
    elif vs_bench >= -5:
        result['performance_rating'] = 'Good'
        result['assessment'] = 'Plant is performing as expected for its technology and location.'
    elif vs_bench >= -15:
        result['performance_rating'] = 'Below Average'
        result['assessment'] = 'Plant is underperforming. Recommend investigation of equipment issues.'
    else:
        result['performance_rating'] = 'Poor'
        result['assessment'] = 'Significant underperformance. Urgent investigation recommended.'
    
    return result


def get_underperforming_plants(
    state: str = None,
    threshold_pct: float = -10,
    limit: int = 20
) -> List[Dict]:
    """
    Find plants performing below their technology-specific benchmark.
    
    Args:
        state: Filter to specific state (optional)
        threshold_pct: Performance threshold vs benchmark (default -10%)
        limit: Maximum number of plants to return
    
    Returns:
        List of underperforming plants with analysis
    """
    plants = load_plants()
    tech = load_technology()
    
    if state:
        plants = plants[plants['state'] == state]
    
    # Merge with technology
    merged = plants.merge(
        tech[['plant_id', 'single_axis', 'fixed_tilt']].drop_duplicates('plant_id'),
        on='plant_id',
        how='left'
    )
    
    underperformers = []
    
    for _, plant in merged.iterrows():
        state = plant['state']
        cf = plant['capacity_factor']
        
        # Get benchmark for this plant's technology
        benchmarks = get_technology_benchmarks(state)
        
        if plant.get('single_axis', False):
            bench = benchmarks.get('single_axis', {}).get('median_cf')
        elif plant.get('fixed_tilt', False):
            bench = benchmarks.get('fixed_tilt', {}).get('median_cf')
        else:
            bench = None
        
        if bench and bench > 0:
            vs_bench = (cf - bench) / bench * 100
            
            if vs_bench < threshold_pct:
                underperformers.append({
                    'plant_id': int(plant['plant_id']),
                    'plant_name': plant['plant_name'],
                    'state': state,
                    'capacity_mw': float(plant['capacity_mw']),
                    'actual_cf': round(cf, 1),
                    'benchmark_cf': round(bench, 1),
                    'vs_benchmark_pct': round(vs_bench, 1),
                    'tracking_type': 'Single-Axis' if plant.get('single_axis') else 'Fixed-Tilt'
                })
    
    # Sort by worst performance
    underperformers.sort(key=lambda x: x['vs_benchmark_pct'])
    
    return underperformers[:limit]


# =============================================================================
# INDUSTRY STATISTICS
# =============================================================================

def get_industry_summary(year: int = 2024) -> Dict:
    """Get industry-wide summary statistics for a year."""
    plants = load_plants()
    caiso = load_caiso_curtailment()
    ercot = load_ercot_generation()
    
    # Filter for operating plants
    active = plants[plants['capacity_factor'] > 0]
    
    result = {
        'year': year,
        'total_plants': len(active),
        'total_capacity_gw': round(active['capacity_mw'].sum() / 1000, 1),
        'total_generation_twh': round(active['net_generation_mwh'].sum() / 1e6, 1),
        'avg_capacity_factor': round(active['capacity_factor'].mean(), 1),
        'median_capacity_factor': round(active['capacity_factor'].median(), 1),
    }
    
    # Top states
    top_states = active.groupby('state').agg({
        'capacity_mw': 'sum',
        'net_generation_mwh': 'sum'
    }).sort_values('capacity_mw', ascending=False).head(5)
    
    result['top_states'] = [
        {'state': state, 'capacity_gw': round(row['capacity_mw']/1000, 1)}
        for state, row in top_states.iterrows()
    ]
    
    # Curtailment summary
    caiso_year = caiso[caiso['year'] == year]
    if len(caiso_year) > 0:
        result['caiso_curtailment_pct'] = float(caiso_year['solar_curtailment_pct'].iloc[0])
        result['caiso_curtailed_twh'] = round(
            float(caiso_year['solar_curtailment_gwh'].iloc[0]) / 1000, 2
        )
    
    # ERCOT solar share
    ercot_year = ercot[ercot['year'] == year]
    if len(ercot_year) > 0:
        result['ercot_solar_pct'] = float(ercot_year['solar_pct'].iloc[0])
        result['ercot_solar_twh'] = round(
            float(ercot_year['solar_gwh'].iloc[0]) / 1000, 1
        )
    
    return result
