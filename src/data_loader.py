"""
Data Loader Module for Solar Performance Agent
"""

import pandas as pd
from pathlib import Path
from typing import Optional, List, Union


class SolarDataLoader:
    """Loads and manages solar plant data with filtering capabilities."""
    
    SIZE_THRESHOLDS = {
        'all': 0,
        'commercial': 1,
        'utility_small': 5,
        'utility': 10,
        'utility_large': 25,
        'major': 50,
        'flagship': 100
    }
    
    def __init__(self, data_path: Optional[str] = None):
        self.data_path = self._resolve_path(data_path)
        self._df: Optional[pd.DataFrame] = None
        
    def _resolve_path(self, data_path: Optional[str]) -> Path:
        if data_path:
            return Path(data_path)
        for p in [Path("data/solar_plants_full.csv"), 
                  Path("../data/solar_plants_full.csv")]:
            if p.exists():
                return p
        raise FileNotFoundError("Could not find solar_plants_full.csv")
    
    def load(self, force: bool = False) -> pd.DataFrame:
        if self._df is None or force:
            self._df = pd.read_csv(self.data_path)
            print(f"Loaded {len(self._df):,} plants from {self.data_path}")
        return self._df.copy()
    
    @property
    def df(self) -> pd.DataFrame:
        if self._df is None:
            self.load()
        return self._df
    
    def filter_by_size(self, min_mw: float = None, max_mw: float = None, 
                       size_category: str = None) -> pd.DataFrame:
        df = self.df.copy()
        if size_category and size_category in self.SIZE_THRESHOLDS:
            min_mw = self.SIZE_THRESHOLDS[size_category]
        if min_mw:
            df = df[df['capacity_mw'] >= min_mw]
        if max_mw:
            df = df[df['capacity_mw'] <= max_mw]
        return df
    
    def filter_by_state(self, states: Union[str, List[str]], exclude: bool = False) -> pd.DataFrame:
        df = self.df.copy()
        if isinstance(states, str):
            states = [states]
        states = [s.upper() for s in states]
        if exclude:
            return df[~df['state'].isin(states)]
        return df[df['state'].isin(states)]
    
    def filter(self, min_capacity_mw: float = None, max_capacity_mw: float = None,
               size_category: str = None, states: Union[str, List[str]] = None,
               exclude_states: Union[str, List[str]] = None,
               underperformers_only: bool = False, min_age: int = None,
               max_age: int = None) -> pd.DataFrame:
        df = self.df.copy()
        
        if size_category and size_category in self.SIZE_THRESHOLDS:
            min_capacity_mw = self.SIZE_THRESHOLDS[size_category]
        if min_capacity_mw:
            df = df[df['capacity_mw'] >= min_capacity_mw]
        if max_capacity_mw:
            df = df[df['capacity_mw'] <= max_capacity_mw]
        if states:
            if isinstance(states, str):
                states = [states]
            df = df[df['state'].isin([s.upper() for s in states])]
        if exclude_states:
            if isinstance(exclude_states, str):
                exclude_states = [exclude_states]
            df = df[~df['state'].isin([s.upper() for s in exclude_states])]
        if underperformers_only:
            df = df[df['is_underperformer'] == True]
        if min_age:
            df = df[df['plant_age'] >= min_age]
        if max_age:
            df = df[df['plant_age'] <= max_age]
        return df
    
    def get_plant(self, plant_id: int) -> Optional[pd.Series]:
        matches = self.df[self.df['plant_id'] == plant_id]
        return matches.iloc[0] if len(matches) > 0 else None
    
    def search_plants(self, query: str) -> pd.DataFrame:
        mask = self.df['plant_name'].str.lower().str.contains(query.lower(), na=False)
        return self.df[mask]
    
    def get_top_underperformers(self, n: int = 10, min_capacity_mw: float = 0) -> pd.DataFrame:
        df = self.df[self.df['capacity_mw'] >= min_capacity_mw]
        return df.nsmallest(n, 'performance_ratio')
    
    def summary_stats(self, df: pd.DataFrame = None) -> dict:
        if df is None:
            df = self.df
        return {
            'total_plants': len(df),
            'total_capacity_mw': df['capacity_mw'].sum(),
            'total_generation_mwh': df['total_gen_mwh_2024'].sum(),
            'avg_capacity_factor': df['capacity_factor'].mean(),
            'avg_performance_ratio': df['performance_ratio'].mean(),
            'underperformer_count': int(df['is_underperformer'].sum()),
            'underperformer_pct': df['is_underperformer'].mean() * 100,
            'total_revenue_gap_usd': df['revenue_gap_usd'].sum(),
            'states_count': df['state'].nunique(),
        }
    
    # Aliases for compatibility
    def summary(self, df=None):
        return self.summary_stats(df)
    
    @property
    def plants_df(self):
        return self.df
    
    def get_benchmark(self, state: str) -> float:
        """Get benchmark CF for a state."""
        benchmarks = {
            'AZ': 0.27, 'CA': 0.26, 'CO': 0.24, 'NV': 0.28, 'NM': 0.27, 'UT': 0.25,
            'TX': 0.25, 'OK': 0.23, 'FL': 0.22, 'GA': 0.21, 'NC': 0.21, 'SC': 0.21,
            'VA': 0.20, 'AL': 0.21, 'MS': 0.21, 'LA': 0.22, 'TN': 0.19, 'KY': 0.18,
            'WV': 0.17, 'MD': 0.19, 'DE': 0.18, 'NJ': 0.18, 'PA': 0.17, 'NY': 0.17,
            'MA': 0.17, 'CT': 0.17, 'RI': 0.17, 'VT': 0.16, 'NH': 0.16, 'ME': 0.16,
            'OH': 0.17, 'IN': 0.18, 'IL': 0.19, 'MI': 0.16, 'WI': 0.17, 'MN': 0.18,
            'IA': 0.19, 'MO': 0.20, 'KS': 0.22, 'NE': 0.21, 'SD': 0.20, 'ND': 0.19,
            'MT': 0.20, 'WY': 0.22, 'ID': 0.20, 'WA': 0.16, 'OR': 0.18, 'AR': 0.21,
            'HI': 0.22, 'AK': 0.12,
        }
        return benchmarks.get(state.upper(), 0.20)
    
    def get_monthly_generation(self, plant_id: int) -> dict:
        """Get monthly generation for a plant."""
        plant = self.get_plant(plant_id)
        if plant is None:
            return {}
        months = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 
                  'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
        return {m: plant[f'gen_{m}'] for m in months}


def load_solar_data(data_path: str = None) -> SolarDataLoader:
    loader = SolarDataLoader(data_path)
    loader.load()
    return loader
