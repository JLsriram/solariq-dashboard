#!/usr/bin/env python3
"""
Solar Performance Agent - Quick Start
======================================

This script provides easy access to all solar plant analysis tools.
Run with Claude Code or directly in Python.

Usage:
    python solar_tools.py
    
Or import in Python:
    from solar_tools import analyze_plant, search_underperformers
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Import all tools
from tools import (
    # Basic tools
    get_plant_details,
    get_generation_history,
    get_regional_benchmark,
    calculate_revenue_impact,
    search_plants,
    get_portfolio_summary,
    # Enhanced analysis
    analyze_weather_impact,
    analyze_curtailment_risk,
    get_enhanced_diagnosis,
    get_regional_curtailment_summary,
    analyze_degradation,
    # Historical data
    get_caiso_curtailment_history,
    get_ercot_solar_history,
    get_data_sources_summary,
    # Industry analysis
    get_industry_trends_tool as get_industry_trends,
    analyze_plant_degradation_history,
    get_vintage_analysis_tool as get_vintage_analysis,
    compare_plant_to_vintage,
)

import json


def analyze_plant(plant_id: int, verbose: bool = True) -> dict:
    """
    Get comprehensive analysis of a solar plant.
    
    Args:
        plant_id: EIA Plant ID (e.g., 64233)
        verbose: Print results if True
        
    Returns:
        dict with full analysis
    """
    result = json.loads(get_enhanced_diagnosis(plant_id))
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"PLANT ANALYSIS: {result.get('plant_name', 'Unknown')}")
        print(f"{'='*60}")
        print(f"Plant ID: {result['plant_id']}")
        print(f"State: {result['state']} ({result.get('curtailment', {}).get('iso', 'Unknown')} region)")
        print(f"Capacity: {result['capacity_mw']} MW")
        print(f"Operating Year: {result.get('operating_year', 'Unknown')}")
        print()
        print("PERFORMANCE:")
        print(f"  Actual CF: {result['actual_cf']:.1%}")
        print(f"  Benchmark CF: {result['benchmark_cf']:.1%}")
        print(f"  Performance Ratio: {result['raw_performance_ratio']:.1%}")
        print()
        print("WEATHER (NSRDB Data):")
        weather = result.get('weather', {})
        print(f"  GHI: {weather.get('ghi_kwh_m2_day', 'N/A')} kWh/m²/day")
        print(f"  2024 Anomaly: {weather.get('anomaly_pct', 0):+.1f}% vs 15-year avg")
        print()
        print("CURTAILMENT:")
        curt = result.get('curtailment', {})
        print(f"  ISO: {curt.get('iso', 'Unknown')}")
        print(f"  Rate: {curt.get('rate_pct', 0):.1f}%")
        print()
        print("TECHNOLOGY (EIA 860):")
        tech = result.get('technology', {})
        print(f"  Tracking: {tech.get('tracking_type', 'Unknown')}")
        print(f"  Bifacial: {tech.get('bifacial', False)}")
        print()
        print("DIAGNOSIS:")
        diag = result.get('diagnosis', {})
        print(f"  {diag.get('interpretation', 'No interpretation')}")
        print(f"  Weather explains: {diag.get('weather_explained_pct', 0):.1f}% of gap")
        print(f"  Unexplained gap: {diag.get('unexplained_gap_pct', 0):.1f}%")
        
        recs = result.get('recommendations', [])
        if recs:
            print()
            print("RECOMMENDATIONS:")
            for rec in recs:
                print(f"  • {rec}")
    
    return result


def search_underperformers(state: str = None, min_mw: float = None, limit: int = 10) -> list:
    """
    Find underperforming solar plants.
    
    Args:
        state: Two-letter state code (e.g., 'TX', 'CA')
        min_mw: Minimum capacity in MW
        limit: Max results to return
        
    Returns:
        list of underperforming plants
    """
    result = json.loads(search_plants(
        state=state,
        min_capacity_mw=min_mw,
        underperformers_only=True,
        limit=limit
    ))
    
    print(f"\nFound {result['total_matches']} underperforming plants")
    print(f"Showing top {result['showing']}:\n")
    
    for p in result['plants']:
        print(f"  {p['plant_id']}: {p['plant_name'][:40]}")
        print(f"     {p['state']} | {p['capacity_mw']} MW | PR: {p['performance_ratio']}")
        print()
    
    return result['plants']


def show_caiso_curtailment():
    """Show CAISO curtailment history (2014-2025)."""
    result = json.loads(get_caiso_curtailment_history())
    
    print(f"\n{'='*60}")
    print("CAISO SOLAR CURTAILMENT HISTORY")
    print(f"{'='*60}")
    
    for row in result['historical']:
        year = row['year']
        prod = row['solar_production_gwh']
        curt = row['solar_curtailment_gwh']
        pct = row['solar_curtailment_pct']
        bar = '█' * int(pct * 3)
        print(f"{year}: {prod:>8,.0f} GWh produced | {curt:>6,.0f} GWh curtailed | {pct:>5.1f}% {bar}")
    
    print()
    print("Key Insights:")
    for insight in result['key_insights']:
        print(f"  • {insight}")


def show_ercot_growth():
    """Show ERCOT solar growth (2010-2025)."""
    result = json.loads(get_ercot_solar_history())
    
    print(f"\n{'='*60}")
    print("ERCOT SOLAR GENERATION GROWTH")
    print(f"{'='*60}")
    
    for row in result['historical']:
        year = row['year']
        solar = row['solar_gwh']
        pct = row['solar_pct']
        bar = '█' * int(pct * 2)
        print(f"{year}: {solar:>8,.0f} GWh | {pct:>5.1f}% of total {bar}")
    
    print()
    print("Key Insights:")
    for insight in result['key_insights']:
        print(f"  • {insight}")


def show_data_inventory():
    """Show what data is loaded."""
    result = json.loads(get_data_sources_summary())
    
    print(f"\n{'='*60}")
    print("LOADED DATA SOURCES")
    print(f"{'='*60}")
    
    for name, info in result['data_sources'].items():
        status = "✓" if info.get('loaded', False) else "✗"
        print(f"\n{status} {name.upper()}")
        print(f"   {info.get('description', '')}")
        if 'records' in info:
            print(f"   Records: {info['records']}")
        if 'years' in info:
            print(f"   Years: {info['years']}")
        if 'states' in info:
            print(f"   States: {', '.join(info['states'][:10])}...")


# =============================================================================
# MAIN - Interactive demo
# =============================================================================

if __name__ == "__main__":
    print("="*60)
    print("SOLAR PERFORMANCE AGENT - Quick Start")
    print("="*60)
    print()
    print("Available functions:")
    print("  analyze_plant(plant_id)       - Full plant analysis")
    print("  search_underperformers()      - Find poor performers")
    print("  show_caiso_curtailment()      - CA curtailment history")
    print("  show_ercot_growth()           - TX solar growth")
    print("  show_data_inventory()         - What data is loaded")
    print()
    
    # Show data inventory
    show_data_inventory()
    
    print()
    print("-"*60)
    print("Example: Analyzing plant 64233 (Hecate Energy Frye Solar, TX)")
    print("-"*60)
    
    analyze_plant(64233)
