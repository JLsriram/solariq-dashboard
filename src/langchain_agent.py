"""
Solar Performance Agent - Full LangChain Implementation
=======================================================

Uses Claude API for intelligent reasoning and tool selection.

Setup:
    pip install langchain langchain-anthropic langchain-core
    export ANTHROPIC_API_KEY='your-key-here'

Usage:
    from langchain_agent import SolarPerformanceAgent
    
    agent = SolarPerformanceAgent()
    response = agent.query("Why is plant 64233 underperforming?")
    print(response)
"""

import os
import sys
from pathlib import Path
from typing import Optional, List

# Add src to path
_current_dir = Path(__file__).parent
if str(_current_dir) not in sys.path:
    sys.path.insert(0, str(_current_dir))

# Import our tools
from tools import (
    get_plant_details,
    get_generation_history,
    get_regional_benchmark,
    calculate_revenue_impact,
    search_plants,
    get_portfolio_summary,
    analyze_weather_impact,
    analyze_curtailment_risk,
    get_enhanced_diagnosis,
    get_regional_curtailment_summary,
    analyze_degradation,
    # Historical analysis tools
    get_industry_trends_tool,
    analyze_plant_degradation_history,
    get_vintage_analysis_tool,
    compare_plant_to_vintage,
    # New data tools
    get_caiso_curtailment_history,
    get_ercot_solar_history,
    get_data_sources_summary,
)

# Check for LangChain
try:
    from langchain_core.tools import tool
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage
    from langchain_anthropic import ChatAnthropic
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    print("⚠️  LangChain not installed. Run:")
    print("   pip install langchain langchain-anthropic langchain-core")


# =============================================================================
# System Prompt - This guides Claude's behavior
# =============================================================================

SYSTEM_PROMPT = """You are an expert Solar Performance Analyst AI assistant. Your job is to help asset managers understand why solar plants are underperforming and quantify the financial impact.

## Your Data Sources (All Real)
You have access to comprehensive data on 6,217 U.S. solar plants:
- **EIA Form 923**: Plant generation data (2011-2024)
- **EIA Form 860**: Plant metadata and technology (tracking type, bifacial)
- **NSRDB**: State-level irradiance data (2010-2024, 20 states, weather anomalies)
- **CAISO**: California solar curtailment (2014-2025, 5-min interval data processed)
- **ERCOT**: Texas generation by fuel (2010-2025)

## Your Tools

### Basic Tools
1. **get_plant_details** - Get plant metadata (capacity, location, age)
2. **get_generation_history** - Get monthly generation and performance metrics
3. **get_regional_benchmark** - Get expected capacity factor for a state
4. **calculate_revenue_impact** - Quantify $ lost from underperformance
5. **search_plants** - Find plants by state, size, or performance
6. **get_portfolio_summary** - Get aggregate statistics

### Enhanced Analysis Tools (Real Data)
7. **analyze_weather_impact** - Weather-normalize using NSRDB GHI data
8. **analyze_curtailment_risk** - Check curtailment using real CAISO data
9. **get_enhanced_diagnosis** - COMPREHENSIVE analysis with all factors
10. **get_regional_curtailment_summary** - Curtailment stats for any state/ISO
11. **analyze_degradation** - Panel aging + EIA 860 technology (tracking, bifacial)

### Historical Data Tools
12. **get_caiso_curtailment_history** - CAISO trends 2014-2025
13. **get_ercot_solar_history** - Texas solar growth 2010-2025
14. **get_data_sources_summary** - What data is loaded

### Industry Analysis Tools
15. **get_industry_trends** - Solar industry 2010-2024 trends
16. **analyze_plant_degradation_history** - Plant vs expected degradation
17. **get_vintage_analysis** - Performance by year built
18. **compare_plant_to_vintage** - Plant vs same-age cohort

## How to Analyze Performance
For a thorough diagnosis:
1. Start with **get_plant_details** for basic info
2. Use **get_generation_history** for performance metrics
3. Use **get_enhanced_diagnosis** for comprehensive analysis including:
   - Weather normalization (NSRDB data)
   - Curtailment impact (CAISO/ERCOT real data)
   - Technology (tracking type from EIA 860)
   - Primary issue identification
   - Specific recommendations

## Key Data Insights

### Curtailment (Real CAISO Data)
- 2024: 5.9% solar curtailment (3,193 GWh curtailed)
- Peak months: March (19%), April (16%)
- Trend: Grew from 0.3% (2014) to 5.9% (2024), stabilizing

### Weather Anomalies (Real NSRDB 2024)
- Ohio: +3.8% sunnier than 15-year average
- Colorado: +3.0% sunnier
- Florida: -0.2% (near normal)
- New York: -1.3% cloudier

### Technology (Real EIA 860)
- Single-axis tracking: 80% of capacity (21% higher CF than fixed)
- Bifacial modules: 15% of capacity
- Fixed-tilt: 17% of capacity

## Performance Interpretation
- Performance Ratio > 95%: Excellent ✅
- Performance Ratio 85-95%: Normal ✅
- Performance Ratio 70-85%: Underperforming ⚠️
- Performance Ratio < 70%: Critical ❌

## Response Style
- Be specific with numbers and percentages
- Cite data sources (e.g., "CAISO data shows...")
- Always quantify financial impacts
- Use get_enhanced_diagnosis for deep analysis
- Separate weather/curtailment from equipment issues"""


# =============================================================================
# Define LangChain Tools with @tool decorator
# =============================================================================

if LANGCHAIN_AVAILABLE:
    
    @tool
    def tool_get_plant_details(plant_id: int) -> str:
        """Get detailed information about a solar plant including capacity, location, age, and utility.
        
        Args:
            plant_id: The EIA Plant ID number (e.g., 64233)
        """
        return get_plant_details(plant_id)
    
    @tool
    def tool_get_generation_history(plant_id: int) -> str:
        """Get monthly generation data and performance metrics for a plant.
        Returns capacity factor, performance ratio, and monthly MWh.
        
        Args:
            plant_id: The EIA Plant ID number
        """
        return get_generation_history(plant_id)
    
    @tool
    def tool_get_regional_benchmark(state: str) -> str:
        """Get the expected capacity factor benchmark for a state.
        Use this to understand typical performance for the region.
        
        Args:
            state: Two-letter state code (e.g., 'TX', 'CA', 'AZ')
        """
        return get_regional_benchmark(state)
    
    @tool
    def tool_calculate_revenue_impact(plant_id: int) -> str:
        """Calculate the annual revenue loss from underperformance.
        Compares actual vs expected generation and multiplies by PPA price.
        
        Args:
            plant_id: The EIA Plant ID number
        """
        return calculate_revenue_impact(plant_id)
    
    @tool
    def tool_search_plants(
        state: Optional[str] = None,
        min_capacity_mw: Optional[float] = None,
        underperformers_only: bool = False,
        limit: int = 10
    ) -> str:
        """Search for solar plants matching specific criteria.
        
        Args:
            state: Two-letter state code to filter by (e.g., 'TX')
            min_capacity_mw: Minimum capacity in MW (e.g., 100)
            underperformers_only: Set True to only return underperforming plants
            limit: Maximum number of results (default 10, max 50)
        """
        return search_plants(
            state=state,
            min_capacity_mw=min_capacity_mw,
            underperformers_only=underperformers_only,
            limit=limit
        )
    
    @tool
    def tool_get_portfolio_summary(
        state: Optional[str] = None,
        min_capacity_mw: Optional[float] = None
    ) -> str:
        """Get summary statistics for the solar plant portfolio.
        Returns total plants, capacity, generation, and underperformer counts.
        
        Args:
            state: Optional state code to filter by
            min_capacity_mw: Optional minimum capacity filter
        """
        return get_portfolio_summary(state=state, min_capacity_mw=min_capacity_mw)
    
    @tool
    def tool_analyze_weather_impact(plant_id: int) -> str:
        """Analyze how weather conditions affected a plant's performance.
        Separates weather-related underperformance from equipment issues.
        Shows if poor performance is due to bad weather or real problems.
        
        Args:
            plant_id: The EIA Plant ID number
        """
        return analyze_weather_impact(plant_id)
    
    @tool
    def tool_analyze_curtailment_risk(plant_id: int) -> str:
        """Analyze grid curtailment impact on a plant.
        Shows how much generation may be lost due to grid limitations.
        Important for plants in CAISO (California) or ERCOT (Texas).
        
        Args:
            plant_id: The EIA Plant ID number
        """
        return analyze_curtailment_risk(plant_id)
    
    @tool
    def tool_get_enhanced_diagnosis(plant_id: int) -> str:
        """Get comprehensive diagnosis combining weather, curtailment, and degradation analysis.
        This is the MOST THOROUGH analysis - use for deep investigation of underperformers.
        Returns primary issue identification and specific recommendations.
        
        Args:
            plant_id: The EIA Plant ID number
        """
        return get_enhanced_diagnosis(plant_id)
    
    @tool
    def tool_get_regional_curtailment_summary(state: str) -> str:
        """Get curtailment statistics for a state's ISO/grid region.
        Shows total curtailment, negative pricing hours, and risk level.
        
        Args:
            state: Two-letter state code (e.g., 'CA', 'TX')
        """
        return get_regional_curtailment_summary(state)
    
    @tool
    def tool_analyze_degradation(plant_id: int) -> str:
        """Analyze expected panel degradation based on plant age.
        Uses EIA 860 data for actual tracking type and bifacial info.
        
        Args:
            plant_id: The EIA Plant ID number
        """
        return analyze_degradation(plant_id)
    
    @tool
    def tool_get_caiso_curtailment_history() -> str:
        """Get historical CAISO curtailment data from 2014-2025.
        Shows how solar curtailment in California evolved over time.
        Based on real 5-minute interval production and curtailment data.
        """
        return get_caiso_curtailment_history()
    
    @tool
    def tool_get_ercot_solar_history() -> str:
        """Get historical ERCOT solar generation data from 2010-2025.
        Shows the growth of solar in Texas over 15 years.
        Based on real ERCOT fuel mix reports.
        """
        return get_ercot_solar_history()
    
    @tool
    def tool_get_data_sources_summary() -> str:
        """Get summary of all loaded data sources and their coverage.
        Shows what NSRDB, CAISO, ERCOT, and technology data is available.
        """
        return get_data_sources_summary()
    
    @tool
    def tool_get_industry_trends() -> str:
        """Get solar industry performance trends from 2010-2024.
        Shows how capacity factors and total capacity changed over 15 years.
        """
        return get_industry_trends_tool()
    
    @tool
    def tool_analyze_plant_degradation_history(plant_id: int) -> str:
        """Analyze a plant's degradation compared to expected based on age.
        Determines if degrading faster than normal for its vintage.
        
        Args:
            plant_id: The EIA Plant ID number
        """
        return analyze_plant_degradation_history(plant_id)
    
    @tool
    def tool_get_vintage_analysis() -> str:
        """Analyze all plants by vintage (year built) to see degradation patterns.
        Shows which vintages are performing best/worst.
        """
        return get_vintage_analysis_tool()
    
    @tool
    def tool_compare_plant_to_vintage(plant_id: int) -> str:
        """Compare a plant's performance to others from the same vintage year.
        Shows percentile ranking within cohort.
        
        Args:
            plant_id: The EIA Plant ID number
        """
        return compare_plant_to_vintage(plant_id)
    
    # List of all tools
    AGENT_TOOLS = [
        # Basic tools
        tool_get_plant_details,
        tool_get_generation_history,
        tool_get_regional_benchmark,
        tool_calculate_revenue_impact,
        tool_search_plants,
        tool_get_portfolio_summary,
        # Enhanced analysis tools
        tool_analyze_weather_impact,
        tool_analyze_curtailment_risk,
        tool_get_enhanced_diagnosis,
        tool_get_regional_curtailment_summary,
        tool_analyze_degradation,
        # Historical data tools
        tool_get_caiso_curtailment_history,
        tool_get_ercot_solar_history,
        tool_get_data_sources_summary,
        # Industry analysis tools
        tool_get_industry_trends,
        tool_analyze_plant_degradation_history,
        tool_get_vintage_analysis,
        tool_compare_plant_to_vintage,
    ]


# =============================================================================
# Main Agent Class
# =============================================================================

class SolarPerformanceAgent:
    """
    Full LangChain agent with Claude for solar plant analysis.
    
    Usage:
        agent = SolarPerformanceAgent()
        response = agent.query("Why is plant 64233 underperforming?")
        print(response)
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-sonnet-4-20250514",
        temperature: float = 0.1,
        verbose: bool = False,
    ):
        """
        Initialize the agent.
        
        Args:
            api_key: Anthropic API key. If not provided, uses ANTHROPIC_API_KEY env var.
            model: Claude model to use (default: claude-sonnet-4-20250514)
            temperature: Response randomness 0-1 (default: 0.1 for consistency)
            verbose: Print tool calls as they happen
        """
        if not LANGCHAIN_AVAILABLE:
            raise ImportError(
                "LangChain not installed. Run:\n"
                "  pip install langchain langchain-anthropic langchain-core"
            )
        
        # Get API key
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError(
                "No API key found. Either:\n"
                "  1. Pass api_key='sk-ant-...' to SolarPerformanceAgent()\n"
                "  2. Set environment variable: export ANTHROPIC_API_KEY='sk-ant-...'"
            )
        
        self.verbose = verbose
        self.model = model
        
        # Initialize Claude
        self.llm = ChatAnthropic(
            model=model,
            api_key=self.api_key,
            temperature=temperature,
            max_tokens=4096,
        )
        
        # Bind tools to the LLM
        self.llm_with_tools = self.llm.bind_tools(AGENT_TOOLS)
        
        # Initialize conversation
        self.messages: List = [SystemMessage(content=SYSTEM_PROMPT)]
        
        if self.verbose:
            print(f"✓ Agent initialized with {model}")
    
    def query(self, user_input: str, max_iterations: int = 10) -> str:
        """
        Send a query to the agent and get a response.
        
        The agent will automatically call tools as needed to gather
        information before responding.
        
        Args:
            user_input: Your question or request
            max_iterations: Max tool-calling loops (default 10)
            
        Returns:
            The agent's response text
        """
        # Add user message
        self.messages.append(HumanMessage(content=user_input))
        
        if self.verbose:
            print(f"\n👤 User: {user_input}")
        
        # Agent loop
        for iteration in range(max_iterations):
            # Get LLM response
            response = self.llm_with_tools.invoke(self.messages)
            self.messages.append(response)
            
            # Check if there are tool calls
            if not response.tool_calls:
                # No more tools needed, return the response
                if self.verbose:
                    print(f"\n🤖 Agent: {response.content[:200]}...")
                return response.content
            
            # Execute each tool call
            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                tool_id = tool_call["id"]
                
                if self.verbose:
                    print(f"  🔧 {tool_name}({tool_args})")
                
                # Find and execute the tool
                result = self._execute_tool(tool_name, tool_args)
                
                if self.verbose:
                    # Show truncated result
                    preview = result[:150].replace('\n', ' ')
                    print(f"     → {preview}...")
                
                # Add tool result to messages
                self.messages.append(
                    ToolMessage(content=result, tool_call_id=tool_id)
                )
        
        return "Maximum iterations reached. Please try a simpler query."
    
    def _execute_tool(self, tool_name: str, tool_args: dict) -> str:
        """Execute a tool by name."""
        tool_map = {
            "tool_get_plant_details": tool_get_plant_details,
            "tool_get_generation_history": tool_get_generation_history,
            "tool_get_regional_benchmark": tool_get_regional_benchmark,
            "tool_calculate_revenue_impact": tool_calculate_revenue_impact,
            "tool_search_plants": tool_search_plants,
            "tool_get_portfolio_summary": tool_get_portfolio_summary,
        }
        
        tool = tool_map.get(tool_name)
        if tool:
            try:
                return tool.invoke(tool_args)
            except Exception as e:
                return f"Error executing {tool_name}: {str(e)}"
        else:
            return f"Unknown tool: {tool_name}"
    
    def reset(self):
        """Clear conversation history and start fresh."""
        self.messages = [SystemMessage(content=SYSTEM_PROMPT)]
        if self.verbose:
            print("✓ Conversation reset")
    
    def get_history(self) -> List[dict]:
        """Get conversation history as list of dicts."""
        history = []
        for msg in self.messages[1:]:  # Skip system message
            if isinstance(msg, HumanMessage):
                history.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                history.append({"role": "assistant", "content": msg.content})
        return history


# =============================================================================
# Interactive CLI
# =============================================================================

def run_interactive():
    """Run an interactive chat session."""
    print("=" * 60)
    print("☀️  Solar Performance Agent (Claude-Powered)")
    print("=" * 60)
    
    # Check for API key
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("\n⚠️  No API key found!")
        print("\nTo set your API key:")
        print("  export ANTHROPIC_API_KEY='sk-ant-your-key-here'")
        print("\nOr get one at: https://console.anthropic.com")
        return
    
    print("\nInitializing agent...")
    agent = SolarPerformanceAgent(verbose=True)
    
    print("\n✓ Ready! Ask me about solar plant performance.")
    print("\nExample queries:")
    print("  • Why is plant 64233 underperforming?")
    print("  • Show me the worst performing plants in Texas")
    print("  • What's the total revenue loss from underperformers?")
    print("  • Compare California vs Texas solar performance")
    print("\nType 'quit' to exit, 'reset' to clear history\n")
    
    while True:
        try:
            query = input("You: ").strip()
            if not query:
                continue
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            if query.lower() == 'reset':
                agent.reset()
                continue
            
            response = agent.query(query)
            print(f"\nAgent:\n{response}\n")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    run_interactive()
