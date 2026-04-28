"""
Solar Performance Agent - Simple Implementation
Works without LangChain/API keys for demo purposes.
"""

import json
import re
import os
import sys
from pathlib import Path

# Add src directory to path for imports
_current_dir = Path(__file__).parent
if str(_current_dir) not in sys.path:
    sys.path.insert(0, str(_current_dir))

from tools import (
    get_plant_details,
    get_generation_history,
    get_regional_benchmark,
    calculate_revenue_impact,
    search_plants,
    get_portfolio_summary,
    _get_loader,
)


class SimpleAgent:
    """
    Rule-based agent for solar plant analysis.
    No API keys required - great for demos and testing.
    """
    
    STATES = ['AL','AK','AZ','AR','CA','CO','CT','DE','FL','GA','HI','ID','IL','IN','IA',
              'KS','KY','LA','ME','MD','MA','MI','MN','MS','MO','MT','NE','NV','NH','NJ',
              'NM','NY','NC','ND','OH','OK','OR','PA','RI','SC','SD','TN','TX','UT','VT',
              'VA','WA','WV','WI','WY']
    
    def __init__(self):
        _get_loader()  # Pre-load data
    
    def query(self, user_input: str) -> str:
        """Process natural language query."""
        q = user_input.lower()
        numbers = re.findall(r'\d+', user_input)
        plant_id = int(numbers[0]) if numbers else None
        
        # Find state in query - look for full state names too
        state = None
        state_names = {
            'texas': 'TX', 'california': 'CA', 'arizona': 'AZ', 'florida': 'FL',
            'nevada': 'NV', 'ohio': 'OH', 'illinois': 'IL', 'new york': 'NY',
            'north carolina': 'NC', 'georgia': 'GA', 'virginia': 'VA',
        }
        for name, code in state_names.items():
            if name in q:
                state = code
                break
        if state is None:
            for s in self.STATES:
                # Match whole state code only
                if f" {s.lower()} " in f" {q} " or q.endswith(f" {s.lower()}") or q.startswith(f"{s.lower()} "):
                    state = s
                    break
        
        # Route query
        if plant_id and any(w in q for w in ['why', 'diagnose', 'about', 'details', 'analyze']):
            return self.diagnose_plant(plant_id)
        elif plant_id and any(w in q for w in ['revenue', 'impact', 'loss', 'money']):
            return calculate_revenue_impact(plant_id)
        elif plant_id:
            return self.diagnose_plant(plant_id)
        elif 'benchmark' in q and state:
            return get_regional_benchmark(state)
        elif any(w in q for w in ['underperform', 'worst', 'problem', 'bad']):
            return search_plants(state=state, underperformers_only=True, limit=10)
        elif any(w in q for w in ['search', 'find', 'list', 'show']):
            min_cap = float(numbers[0]) if numbers else None
            return search_plants(state=state, min_capacity_mw=min_cap, limit=10)
        elif any(w in q for w in ['summary', 'overview', 'portfolio', 'total']):
            return get_portfolio_summary(state=state)
        else:
            return self._help()
    
    def diagnose_plant(self, plant_id: int) -> str:
        """Full diagnosis for a plant."""
        details = json.loads(get_plant_details(plant_id))
        if "error" in details:
            return f"Error: {details['error']}"
        
        gen = json.loads(get_generation_history(plant_id))
        bench = json.loads(get_regional_benchmark(details['state']))
        rev = json.loads(calculate_revenue_impact(plant_id))
        
        lines = [
            "=" * 60,
            f"DIAGNOSIS: {details['plant_name']}",
            "=" * 60,
            "",
            f"📍 Location: {details['state']}, {details['county']}",
            f"⚡ Capacity: {details['capacity_mw']} MW",
            f"📅 Age: {details['plant_age_years']} years",
            "",
            "--- 2024 Performance ---",
            f"Generation: {gen['total_generation_mwh']:,.0f} MWh",
            f"Capacity Factor: {gen['capacity_factor_pct']}",
            f"Benchmark ({details['state']}): {bench['benchmark_cf_pct']}",
            f"Performance: {gen['performance_ratio_pct']}",
            f"Status: {gen['performance_category']}",
        ]
        
        if gen['is_underperformer']:
            lines.extend([
                "",
                "⚠️  UNDERPERFORMING",
                "--- Revenue Impact ---",
                f"Expected: {rev['expected_generation_mwh']:,.0f} MWh",
                f"Actual: {rev['actual_generation_mwh']:,.0f} MWh",
                f"Gap: {rev['generation_gap_mwh']:,.0f} MWh",
                f"Revenue Loss: ${rev['annual_revenue_gap_usd']:,.0f}/year",
                "",
                rev['assessment'],
            ])
        else:
            lines.extend(["", "✅ Performing within acceptable range"])
        
        return "\n".join(lines)
    
    def _help(self) -> str:
        return """
🌞 Solar Performance Agent

I can help analyze solar plant performance:

• "Tell me about plant [ID]" - Full diagnosis
• "Why is plant [ID] underperforming?" - Analysis
• "What's the benchmark for Texas?" - Regional data
• "Show underperformers in CA" - Find problem plants
• "Portfolio summary" - Overall statistics
• "Search for plants over 100 MW" - Filter plants

Find plant IDs by searching: "search plants in TX"
"""


if __name__ == "__main__":
    print("Solar Performance Agent Demo")
    print("=" * 60)
    
    agent = SimpleAgent()
    
    print("\n1. Portfolio Summary")
    print(agent.query("Give me a portfolio summary"))
    
    print("\n2. Texas Underperformers")
    print(agent.query("Show underperformers in Texas"))
    
    print("\n3. Plant Diagnosis")
    results = json.loads(search_plants(state="TX", underperformers_only=True, limit=1))
    if results['plants']:
        pid = results['plants'][0]['plant_id']
        print(agent.query(f"Diagnose plant {pid}"))
