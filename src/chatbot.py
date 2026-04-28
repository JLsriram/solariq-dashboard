"""
Solar Performance Chatbot
=========================
Powered by Claude claude-opus-4-7 with tool use + streaming.
Answers questions about solar plant performance using real EIA / NSRDB / CAISO / ERCOT data.
"""

import os
import json
import sys
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, List, Tuple

import anthropic

# Ensure src/ tools are importable when this module is imported from app.py
_SRC = Path(__file__).parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tools import (
    get_plant_details,
    get_generation_history,
    get_regional_benchmark,
    calculate_revenue_impact,
    search_plants,
    get_portfolio_summary,
    analyze_weather_impact,
    analyze_curtailment_risk,
    analyze_degradation,
)

# ---------------------------------------------------------------------------
# Tool schemas (9 solar-domain tools)
# ---------------------------------------------------------------------------

SOLAR_TOOLS = [
    {
        "name": "get_plant_details",
        "description": (
            "Get plant metadata: name, utility owner, location (state/county), "
            "nameplate capacity (MW), operating year, and size category. "
            "Call this first when asked about basic facts for a specific plant."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "plant_id": {"type": "integer", "description": "EIA Plant ID"}
            },
            "required": ["plant_id"],
        },
    },
    {
        "name": "get_generation_history",
        "description": (
            "Get 2024 generation data: annual MWh, monthly MWh breakdown (Jan–Dec), "
            "capacity factor, performance ratio vs. state benchmark, and performance "
            "category (Critical / Underperformer / Normal / Above Average / Exceptional). "
            "Use for any generation or performance question."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "plant_id": {"type": "integer", "description": "EIA Plant ID"}
            },
            "required": ["plant_id"],
        },
    },
    {
        "name": "get_regional_benchmark",
        "description": (
            "Get the expected capacity factor benchmark for a U.S. state, "
            "plus total plant count, state average CF, and number of underperformers."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "state": {
                    "type": "string",
                    "description": "Two-letter state abbreviation (e.g. TX, CA, AZ)",
                }
            },
            "required": ["state"],
        },
    },
    {
        "name": "calculate_revenue_impact",
        "description": (
            "Estimate the annual revenue gap — how much money is lost due to generation "
            "below the state benchmark. Default PPA price $30/MWh; pass ppa_price to override."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "plant_id": {"type": "integer", "description": "EIA Plant ID"},
                "ppa_price": {
                    "type": "number",
                    "description": "PPA price in $/MWh (optional, default 30)",
                },
            },
            "required": ["plant_id"],
        },
    },
    {
        "name": "search_plants",
        "description": (
            "Search and filter the 6,217-plant database by state, minimum capacity (MW), "
            "and/or underperformer status. Returns plants sorted by capacity."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "state": {"type": "string", "description": "Two-letter state code"},
                "min_capacity_mw": {
                    "type": "number",
                    "description": "Minimum capacity in MW",
                },
                "underperformers_only": {
                    "type": "boolean",
                    "description": "Return only underperforming plants",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum results (1–50, default 10)",
                },
            },
            "required": [],
        },
    },
    {
        "name": "get_portfolio_summary",
        "description": (
            "Get aggregate statistics for the entire U.S. portfolio or a specific state: "
            "total plants, total capacity (MW), average CF, underperformer count/%, "
            "and total estimated revenue gap."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "state": {
                    "type": "string",
                    "description": "Filter to a state (optional — omit for national summary)",
                }
            },
            "required": [],
        },
    },
    {
        "name": "analyze_weather_impact",
        "description": (
            "Use NSRDB irradiance data (2010–2024) to determine how much of a plant's "
            "underperformance is explained by weather vs. equipment/operational issues. "
            "Returns weather anomaly %, weather-normalized performance ratio, and "
            "gap attribution."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "plant_id": {"type": "integer", "description": "EIA Plant ID"}
            },
            "required": ["plant_id"],
        },
    },
    {
        "name": "analyze_curtailment_risk",
        "description": (
            "Estimate grid curtailment impact. Uses real CAISO data for California plants "
            "and ERCOT-based estimates for Texas. Returns curtailment rate %, curtailed GWh, "
            "and resulting CF reduction."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "plant_id": {"type": "integer", "description": "EIA Plant ID"}
            },
            "required": ["plant_id"],
        },
    },
    {
        "name": "analyze_degradation",
        "description": (
            "Analyze expected panel degradation from EIA Form 860 technology data "
            "(tracking type: Fixed-Tilt vs Single-Axis, bifacial flag, tilt angle). "
            "Returns expected degradation %, remaining capacity %, and technology benchmarks."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "plant_id": {"type": "integer", "description": "EIA Plant ID"}
            },
            "required": ["plant_id"],
        },
    },
]

# Human-readable labels for display
_TOOL_LABEL = {
    "get_plant_details": "plant details",
    "get_generation_history": "generation data",
    "get_regional_benchmark": "state benchmark",
    "calculate_revenue_impact": "revenue impact",
    "search_plants": "plant search",
    "get_portfolio_summary": "portfolio summary",
    "analyze_weather_impact": "weather/irradiance",
    "analyze_curtailment_risk": "curtailment data",
    "analyze_degradation": "degradation analysis",
}

# ---------------------------------------------------------------------------
# Tool dispatch
# ---------------------------------------------------------------------------

_DISPATCH = {
    "get_plant_details":        lambda i: get_plant_details(int(i["plant_id"])),
    "get_generation_history":   lambda i: get_generation_history(int(i["plant_id"])),
    "get_regional_benchmark":   lambda i: get_regional_benchmark(str(i["state"])),
    "calculate_revenue_impact": lambda i: calculate_revenue_impact(
                                    int(i["plant_id"]), float(i.get("ppa_price", 30.0))
                                ),
    "search_plants":            lambda i: search_plants(
                                    state=i.get("state"),
                                    min_capacity_mw=i.get("min_capacity_mw"),
                                    underperformers_only=bool(i.get("underperformers_only", False)),
                                    limit=int(i.get("limit", 10)),
                                ),
    "get_portfolio_summary":    lambda i: get_portfolio_summary(state=i.get("state")),
    "analyze_weather_impact":   lambda i: analyze_weather_impact(int(i["plant_id"])),
    "analyze_curtailment_risk": lambda i: analyze_curtailment_risk(int(i["plant_id"])),
    "analyze_degradation":      lambda i: analyze_degradation(int(i["plant_id"])),
}


def _run_tool(name: str, tool_input: dict) -> str:
    fn = _DISPATCH.get(name)
    if fn is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    try:
        return fn(tool_input)
    except Exception as exc:
        return json.dumps({"error": str(exc)})


# ---------------------------------------------------------------------------
# System prompt  (static base is prompt-cached; dynamic plant block is not)
# ---------------------------------------------------------------------------

_SYSTEM_STATIC = """\
You are an expert solar energy performance analyst embedded in a U.S. utility-scale solar \
monitoring dashboard. You have live access to:
  • EIA data for 6,217 U.S. solar plants (0.1 – 690 MW)
  • NSRDB irradiance data (2010–2024) for weather-normalisation
  • CAISO curtailment data (California, 2014–2025)
  • ERCOT generation data (Texas, 2010–2025)
  • EIA Form 860 panel technology data (tracking type, bifacial, tilt)

Guidelines:
• Use tools to fetch live data before answering data-dependent questions. Multiple calls are fine.
• Quote specific numbers and percentages — never give vague estimates.
• Define technical terms when first used (capacity factor, performance ratio, GHI, etc.).
• Keep answers concise but thorough. Use bullet lists for multi-part answers.
• When the user says "this plant" or "the current plant", use the plant shown in the context.

Key concepts:
  Capacity Factor (CF) = annual_gen_MWh / (capacity_MW × 8760)
  Performance Ratio (PR) = plant CF / state benchmark CF
  Underperformer = PR < 85%  |  Critical = PR < 70%  |  Normal = 85–100%
  Revenue gap assumes $30/MWh PPA by default (user can specify a different price)
  State benchmarks: TX 25%, CA 26%, AZ/NV 27-28%, FL 21%, NC 22%, OH/IN 17-19%, NY/MA 17-18%
"""


def _build_system(ctx: dict) -> list:
    """Return a two-block system list. Static block is prompt-cached; dynamic is not."""
    age = ctx.get("plant_age_years", "N/A")
    dynamic = (
        f"\n--- Current dashboard plant ---\n"
        f"ID: {ctx.get('plant_id')}  |  Name: {ctx.get('plant_name', 'Unknown')}\n"
        f"Location: {ctx.get('county', 'N/A')}, {ctx.get('state', 'N/A')}\n"
        f"Capacity: {ctx.get('capacity_mw', 'N/A')} MW  |  Age: {age} yr\n"
        f"2024 CF: {ctx.get('capacity_factor', 0):.1%}  vs  Benchmark: {ctx.get('regional_benchmark', 0):.1%}\n"
        f"Performance Ratio: {ctx.get('performance_ratio', 0):.1%}  |  Status: {ctx.get('performance_category', 'N/A')}\n"
    )
    return [
        {"type": "text", "text": _SYSTEM_STATIC, "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": dynamic},
    ]


# ---------------------------------------------------------------------------
# Agentic tool loop (non-streaming — runs before the final streamed response)
# ---------------------------------------------------------------------------

def _tool_loop(
    client: anthropic.Anthropic,
    messages: list,
    system: list,
) -> Tuple[list, List[str]]:
    """
    Run tool calls until stop_reason != 'tool_use'.
    Returns (updated_messages_list, list_of_tool_names_called).
    """
    tools_used: List[str] = []

    while True:
        resp = client.messages.create(
            model="claude-opus-4-7",
            max_tokens=4096,
            thinking={"type": "adaptive"},
            system=system,
            tools=SOLAR_TOOLS,
            tool_choice={"type": "auto"},
            messages=messages,
        )

        if resp.stop_reason != "tool_use":
            # No more tool calls needed — return current message list as-is.
            # The final streamed response call will use this list.
            return messages, tools_used

        # Append the full assistant content (may include thinking + tool_use blocks)
        messages = messages + [{"role": "assistant", "content": resp.content}]

        # Execute every tool call in this turn
        results = []
        for blk in resp.content:
            if blk.type == "tool_use":
                tools_used.append(blk.name)
                result_str = _run_tool(blk.name, blk.input)
                results.append({
                    "type": "tool_result",
                    "tool_use_id": blk.id,
                    "content": result_str,
                })

        messages = messages + [{"role": "user", "content": results}]


# ---------------------------------------------------------------------------
# Interaction logging (Learn step)
# ---------------------------------------------------------------------------

_LOG_PATH = Path(__file__).parent.parent / "data" / "agent_log.json"


def _log_interaction(
    plant_id: int,
    plant_name: str,
    user_message: str,
    tools_used: List[str],
    response_preview: str,
    session_id: str,
) -> None:
    """Append a log entry to data/agent_log.json."""
    try:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "plant_id": plant_id,
            "plant_name": plant_name,
            "user_message_preview": user_message[:120],
            "tools_used": list(dict.fromkeys(tools_used)),  # dedupe, preserve order
            "response_preview": response_preview[:200],
            "feedback": None,
            "session_id": session_id,
        }
        # Load existing log (or start fresh)
        if _LOG_PATH.exists():
            try:
                with open(_LOG_PATH, "r", encoding="utf-8") as fh:
                    log_data = json.load(fh)
                if not isinstance(log_data, list):
                    log_data = []
            except Exception:
                log_data = []
        else:
            _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            log_data = []

        log_data.append(entry)

        with open(_LOG_PATH, "w", encoding="utf-8") as fh:
            json.dump(log_data, fh, indent=2, ensure_ascii=False)
    except Exception:
        pass  # never crash the generator


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def has_api_key() -> bool:
    """Return True if ANTHROPIC_API_KEY is available."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def chat_stream(
    user_message: str,
    history: List[dict],
    plant_context: dict,
) -> Generator[str, None, None]:
    """
    Stream a chat response.

    Phase 1 — run the tool loop (non-streaming) to gather data.
    Phase 2 — stream the final Claude response as text chunks.

    Args:
        user_message:  The user's current question.
        history:       List of {"role": "user"|"assistant", "content": str}.
        plant_context: Dict with current plant info for context injection.

    Yields:
        str chunks (text only — tool calls and thinking blocks are internal).
    """
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        yield (
            "⚠️ **ANTHROPIC_API_KEY not set.**\n\n"
            "Create a `.env` file in the project root with:\n"
            "```\nANTHROPIC_API_KEY=sk-ant-...\n```\n"
            "Then restart the dashboard."
        )
        return

    session_id = secrets.token_hex(4)

    try:
        client = anthropic.Anthropic(api_key=api_key)
        system = _build_system(plant_context)

        # Build message list from history + current turn
        messages = [{"role": m["role"], "content": m["content"]} for m in history]
        messages.append({"role": "user", "content": user_message})

        # ── Phase 1: tool loop (non-streaming) ──────────────────────────────
        messages_after_tools, tools_used = _tool_loop(client, messages, system)

        # Emit a data-source line if any tools were called
        if tools_used:
            unique = list(dict.fromkeys(tools_used))          # dedupe, preserve order
            labels = [_TOOL_LABEL.get(t, t) for t in unique]
            yield f"*📊 Data checked: {', '.join(labels)}*\n\n"

        # ── Phase 2: stream final text response ─────────────────────────────
        full_response: List[str] = []
        with client.messages.stream(
            model="claude-opus-4-7",
            max_tokens=4096,
            thinking={"type": "adaptive"},
            system=system,
            messages=messages_after_tools,
        ) as stream:
            for chunk in stream.text_stream:
                full_response.append(chunk)
                yield chunk

        # ── Phase 3: log the completed interaction ───────────────────────────
        _log_interaction(
            plant_id=plant_context.get("plant_id", 0),
            plant_name=plant_context.get("plant_name", "Unknown"),
            user_message=user_message,
            tools_used=tools_used,
            response_preview="".join(full_response),
            session_id=session_id,
        )

        # Yield session_id sentinel so the UI can attach feedback
        yield f"\n\n<!-- SESSION_ID:{session_id} -->"

    except anthropic.AuthenticationError:
        yield "⚠️ **Invalid API key.** Check `ANTHROPIC_API_KEY` in your `.env` file."
    except anthropic.RateLimitError:
        yield "⚠️ **Rate limit reached.** Wait a moment and try again."
    except anthropic.BadRequestError as exc:
        yield f"⚠️ **Bad request:** {exc.message}"
    except Exception as exc:
        yield f"⚠️ **Unexpected error:** {exc}"
