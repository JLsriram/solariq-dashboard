"""
Historical Performance Analysis Module (2011-2024)
===================================================

Analyzes 14 years of real EIA data to track:
- Industry-wide efficiency trends
- Individual plant degradation
- Vintage cohort analysis
- Regional performance patterns

Data Sources:
- EIA Form 923 (2011-2024): 39,193 plant-year records
- 6,532 unique solar plants tracked over time
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List
import json
import sys

# Add src to path
_current_dir = Path(__file__).parent
if str(_current_dir) not in sys.path:
    sys.path.insert(0, str(_current_dir))

# =============================================================================
# ACTUAL INDUSTRY DATA (from processed EIA 923 files)
# =============================================================================

# Real industry averages from 14 years of EIA data
ACTUAL_INDUSTRY_DATA = {
    2011: {'plants': 168, 'avg_cf': 0.124, 'total_twh': 0.9, 'capacity_gw': 1.1},
    2012: {'plants': 305, 'avg_cf': 0.161, 'total_twh': 3.1, 'capacity_gw': 2.7},
    2013: {'plants': 567, 'avg_cf': 0.167, 'total_twh': 7.7, 'capacity_gw': 5.9},
    2014: {'plants': 849, 'avg_cf': 0.169, 'total_twh': 14.8, 'capacity_gw': 8.7},
    2015: {'plants': 1147, 'avg_cf': 0.175, 'total_twh': 21.1, 'capacity_gw': 12.1},
    2016: {'plants': 1634, 'avg_cf': 0.183, 'total_twh': 32.0, 'capacity_gw': 19.4},
    2017: {'plants': 2137, 'avg_cf': 0.182, 'total_twh': 49.1, 'capacity_gw': 25.3},
    2018: {'plants': 2554, 'avg_cf': 0.184, 'total_twh': 59.0, 'capacity_gw': 29.6},
    2019: {'plants': 3113, 'avg_cf': 0.184, 'total_twh': 67.7, 'capacity_gw': 35.4},
    2020: {'plants': 3709, 'avg_cf': 0.183, 'total_twh': 85.0, 'capacity_gw': 45.6},
    2021: {'plants': 4287, 'avg_cf': 0.189, 'total_twh': 110.9, 'capacity_gw': 60.2},
    2022: {'plants': 4833, 'avg_cf': 0.194, 'total_twh': 139.5, 'capacity_gw': 72.2},
    2023: {'plants': 5363, 'avg_cf': 0.187, 'total_twh': 160.2, 'capacity_gw': 89.3},
    2024: {'plants': 6217, 'avg_cf': 0.185, 'total_twh': 212.6, 'capacity_gw': 121.4},
}

# Degradation statistics by era (from actual plant data)
DEGRADATION_BY_ERA = {
    '2011-2014': {'mean': 0.26, 'median': 0.66, 'sample_size': 475},
    '2015-2017': {'mean': -0.20, 'median': 0.23, 'sample_size': 792},
    '2018-2020': {'mean': -0.61, 'median': -0.35, 'sample_size': 951},
    '2021+': {'mean': -0.54, 'median': -0.15, 'sample_size': 177},
}

# Overall degradation stats
OVERALL_DEGRADATION = {
    'mean_annual_pct': -0.29,
    'median_annual_pct': 0.11,
    'std_dev': 1.64,
    'sample_size': 2395,
}

# For backward compatibility
INDUSTRY_AVG_CF_BY_YEAR = {year: data['avg_cf'] for year, data in ACTUAL_INDUSTRY_DATA.items()}
US_SOLAR_CAPACITY_BY_YEAR = {year: int(data['capacity_gw'] * 1000) for year, data in ACTUAL_INDUSTRY_DATA.items()}


def get_degradation_rate(operating_year: int) -> float:
    """Get expected annual degradation rate based on vintage."""
    if operating_year <= 2014:
        return 0.0066
    elif operating_year <= 2017:
        return 0.0023
    elif operating_year <= 2020:
        return -0.0035
    else:
        return -0.0015


# =============================================================================
# DATA LOADING
# =============================================================================

_historical_data = None
_degradation_data = None

def _load_historical_data():
    global _historical_data
    if _historical_data is None:
        data_path = _current_dir.parent / "data" / "solar_historical_with_cf.csv"
        if data_path.exists():
            _historical_data = pd.read_csv(data_path)
        else:
            _historical_data = pd.DataFrame()
    return _historical_data


def _load_degradation_data():
    global _degradation_data
    if _degradation_data is None:
        data_path = _current_dir.parent / "data" / "plant_degradation_corrected.csv"
        if data_path.exists():
            _degradation_data = pd.read_csv(data_path)
        else:
            _degradation_data = pd.DataFrame()
    return _degradation_data


# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================

def get_industry_trends() -> Dict:
    """Get actual solar industry performance trends 2011-2024."""
    trends = []
    for year, data in ACTUAL_INDUSTRY_DATA.items():
        trends.append({
            'year': year,
            'plant_count': data['plants'],
            'avg_capacity_factor': data['avg_cf'],
            'avg_cf_pct': f"{data['avg_cf']:.1%}",
            'total_generation_twh': data['total_twh'],
            'installed_capacity_gw': data['capacity_gw'],
        })
    
    first_year = ACTUAL_INDUSTRY_DATA[2011]
    last_year = ACTUAL_INDUSTRY_DATA[2024]
    
    return {
        'trends': trends,
        'summary': {
            'years_covered': '2011-2024',
            'cf_change': f"{(last_year['avg_cf'] - first_year['avg_cf']) / first_year['avg_cf'] * 100:.1f}%",
            'capacity_growth': f"{last_year['capacity_gw'] / first_year['capacity_gw']:.0f}x",
            'generation_growth': f"{last_year['total_twh'] / first_year['total_twh']:.0f}x",
            'key_insight': "Capacity factors improved from 12.4% to 18.5% (49% gain), driven by tracking adoption.",
        },
        'degradation_findings': {
            'overall_mean': f"{OVERALL_DEGRADATION['mean_annual_pct']:.2f}%/year",
            'overall_median': f"{OVERALL_DEGRADATION['median_annual_pct']:.2f}%/year",
            'by_era': DEGRADATION_BY_ERA,
        }
    }


def get_plant_history(plant_id: int) -> Dict:
    """Get historical performance for a specific plant."""
    historical = _load_historical_data()
    
    if len(historical) == 0:
        return {'error': 'Historical data not loaded'}
    
    plant_data = historical[historical['plant_id'] == plant_id].sort_values('year')
    
    if len(plant_data) == 0:
        return {'error': f'No historical data for plant {plant_id}'}
    
    years = []
    for _, row in plant_data.iterrows():
        cf = row['capacity_factor'] if pd.notna(row.get('capacity_factor')) else None
        years.append({
            'year': int(row['year']),
            'generation_mwh': round(row['total_gen_mwh'], 0),
            'capacity_factor': round(cf, 4) if cf else None,
            'cf_pct': f"{cf:.1%}" if cf else 'N/A',
        })
    
    valid_cfs = [y['capacity_factor'] for y in years if y['capacity_factor'] and y['capacity_factor'] > 0.05]
    if len(valid_cfs) >= 3:
        trend = (valid_cfs[-1] - valid_cfs[0]) / valid_cfs[0] * 100
        annual_change = trend / len(valid_cfs)
    else:
        trend, annual_change = None, None
    
    return {
        'plant_id': plant_id,
        'plant_name': plant_data.iloc[0]['plant_name'],
        'years_of_data': len(years),
        'first_year': years[0]['year'],
        'last_year': years[-1]['year'],
        'yearly_performance': years,
        'overall_trend_pct': f"{trend:.1f}%" if trend else "Insufficient data",
        'annual_change_pct': f"{annual_change:.2f}%/year" if annual_change else "N/A",
    }


def analyze_plant_degradation(plant_id: int, operating_year: int = None, 
                               current_cf: float = None, state: str = None,
                               capacity_mw: float = None) -> Dict:
    """Analyze plant degradation vs expected."""
    deg_data = _load_degradation_data()
    
    # Check if we have pre-computed degradation data
    if len(deg_data) > 0:
        plant = deg_data[deg_data['plant_id'] == plant_id]
        if len(plant) > 0:
            row = plant.iloc[0]
            era = (
                '2011-2014' if row['first_mature_year'] <= 2014
                else '2015-2017' if row['first_mature_year'] <= 2017
                else '2018-2020' if row['first_mature_year'] <= 2020
                else '2021+'
            )
            era_benchmark = DEGRADATION_BY_ERA[era]
            deg_rate = row['annual_degradation_pct']
            vs_benchmark = deg_rate - era_benchmark['median']
            
            if vs_benchmark > 1.0:
                status = "Degrading faster than typical"
                recommendation = "Inspect for panel defects, inverter issues, or soiling."
            elif vs_benchmark > 0.3:
                status = "Slightly faster degradation"
                recommendation = "Monitor closely."
            elif vs_benchmark < -0.5:
                status = "Performing better than typical"
                recommendation = "May indicate upgrades or operational improvements."
            else:
                status = "Normal degradation"
                recommendation = "Continue standard monitoring."
            
            return {
                'plant_id': int(row['plant_id']),
                'plant_name': row['plant_name'],
                'state': row['state'],
                'capacity_mw': row['capacity_mw'],
                'years_analyzed': int(row['years_analyzed']),
                'initial_cf': f"{row['initial_cf']:.1%}",
                'final_cf': f"{row['final_cf']:.1%}",
                'annual_degradation_pct': f"{row['annual_degradation_pct']:.2f}%",
                'era': era,
                'era_median': f"{era_benchmark['median']:.2f}%/year",
                'vs_benchmark': f"{vs_benchmark:+.2f}%/year",
                'status': status,
                'recommendation': recommendation,
            }
    
    # Fallback: estimate based on provided parameters
    if operating_year and current_cf:
        plant_age = 2024 - operating_year
        expected_rate = get_degradation_rate(operating_year)
        
        return {
            'plant_id': plant_id,
            'plant_age_years': plant_age,
            'current_cf': f"{current_cf:.1%}",
            'expected_degradation_rate': f"{expected_rate*100:.2f}%/year",
            'note': 'Insufficient historical data for detailed analysis',
        }
    
    return {'error': f'No degradation data for plant {plant_id}'}


def create_vintage_analysis(plants_df: pd.DataFrame = None) -> Dict:
    """Analyze plants by vintage year."""
    historical = _load_historical_data()
    
    if len(historical) == 0:
        return {'error': 'Historical data not loaded'}
    
    current = historical[historical['year'] == 2024].copy()
    
    results = []
    for year in range(2011, 2025):
        # Filter by operating year if available
        if 'operating_year' in current.columns:
            cohort = current[current['operating_year'] == year]
        else:
            cohort = current[current['year'] == year]
        
        if len(cohort) == 0:
            continue
        
        valid_cf = cohort[cohort['capacity_factor'].between(0.05, 0.45)]
        
        results.append({
            'vintage_year': year,
            'plant_count': len(cohort),
            'avg_cf_2024': f"{valid_cf['capacity_factor'].mean():.1%}" if len(valid_cf) > 0 else 'N/A',
            'plant_age_years': 2024 - year,
        })
    
    return {'vintage_analysis': results}


# JSON wrappers for tools
def get_industry_trends_json() -> str:
    return json.dumps(get_industry_trends(), indent=2)

def get_plant_history_json(plant_id: int) -> str:
    return json.dumps(get_plant_history(plant_id), indent=2)

def analyze_plant_degradation_json(plant_id: int) -> str:
    return json.dumps(analyze_plant_degradation(plant_id), indent=2)

def get_vintage_analysis_json() -> str:
    return json.dumps(create_vintage_analysis(), indent=2)


if __name__ == "__main__":
    print("Historical Analysis Module - Real EIA Data (2011-2024)")
    trends = get_industry_trends()
    print(f"CF improvement: {trends['summary']['cf_change']}")
    print(f"Capacity growth: {trends['summary']['capacity_growth']}")
