"""LangGraph multi-agent orchestrator.

Routes queries to specialized hockey analysis agents and synthesizes
their sub-reports into a unified response.

Agent graph:
    Orchestrator → [Offensive, Defensive, Special Teams, Goaltending, Scout]
    Each agent produces a domain-specific analysis.
    Orchestrator synthesizes the final output.
"""

from __future__ import annotations

from typing import Any, Literal

import anthropic
from langgraph.graph import END, StateGraph
from loguru import logger
from pydantic import BaseModel, Field

from benchmind.config import get_settings
from benchmind.intelligence.agents.defensive import analyze_defensive
from benchmind.intelligence.agents.goaltending import analyze_goaltending
from benchmind.intelligence.agents.offensive import analyze_offensive
from benchmind.intelligence.agents.scout import analyze_scout
from benchmind.intelligence.agents.special_teams import analyze_special_teams


class AgentState(BaseModel):
    """State shared across all agents in the graph."""

    query: str = ""
    query_type: str = ""
    team: str = ""
    player: str = ""
    season: str = ""
    context_data: dict[str, Any] = Field(default_factory=dict)

    # Agent outputs
    offensive_report: str = ""
    defensive_report: str = ""
    special_teams_report: str = ""
    goaltending_report: str = ""
    scout_report: str = ""

    # Final output
    final_report: str = ""
    agents_used: list[str] = Field(default_factory=list)


class TacticalAnalysisGraph:
    """Multi-agent tactical analysis system using LangGraph."""

    def __init__(self, model: str | None = None) -> None:
        settings = get_settings()
        self.model = model or settings.anthropic_model
        self._graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state graph."""
        graph = StateGraph(AgentState)

        # Add nodes
        graph.add_node("router", self._route_query)
        graph.add_node("offensive", self._run_offensive)
        graph.add_node("defensive", self._run_defensive)
        graph.add_node("special_teams", self._run_special_teams)
        graph.add_node("goaltending", self._run_goaltending)
        graph.add_node("scout", self._run_scout)
        graph.add_node("synthesizer", self._synthesize)

        # Set entry point
        graph.set_entry_point("router")

        # Add conditional edges from router
        graph.add_conditional_edges(
            "router",
            self._decide_agents,
            {
                "offensive": "offensive",
                "defensive": "defensive",
                "special_teams": "special_teams",
                "goaltending": "goaltending",
                "scout": "scout",
                "all": "offensive",
            },
        )

        # All agents lead to synthesizer
        for agent in ["offensive", "defensive", "special_teams", "goaltending", "scout"]:
            graph.add_edge(agent, "synthesizer")

        # Synthesizer leads to end
        graph.add_edge("synthesizer", END)

        return graph.compile()

    async def analyze(self, query: str, **kwargs: Any) -> AgentState:
        """Run the multi-agent analysis pipeline.

        Args:
            query: User's analysis query.
            **kwargs: Additional context (team, player, season, etc.).

        Returns:
            AgentState with all agent reports and final synthesis.
        """
        initial_state = AgentState(
            query=query,
            team=kwargs.get("team", ""),
            player=kwargs.get("player", ""),
            season=kwargs.get("season", ""),
            context_data=kwargs.get("context_data", {}),
        )

        logger.info(f"Starting multi-agent analysis: {query}")
        result = await self._graph.ainvoke(initial_state)
        logger.info(f"Analysis complete. Agents used: {result.get('agents_used', [])}")

        if isinstance(result, dict):
            return AgentState(**result)
        return result

    def _route_query(self, state: AgentState) -> AgentState:
        """Route the query to determine which agents to invoke."""
        query_lower = state.query.lower()

        # Determine query type based on keywords
        if any(kw in query_lower for kw in ["scout", "compare", "similar", "prospect"]):
            state.query_type = "scout"
        elif any(kw in query_lower for kw in ["goalie", "goaltend", "save", "gsax"]):
            state.query_type = "goaltending"
        elif any(kw in query_lower for kw in ["power play", "penalty kill", "pp", "pk", "special"]):
            state.query_type = "special_teams"
        elif any(kw in query_lower for kw in ["defense", "defensive", "gap", "transition d"]):
            state.query_type = "defensive"
        elif any(kw in query_lower for kw in ["offense", "shot", "xg", "scoring", "zone entry"]):
            state.query_type = "offensive"
        else:
            state.query_type = "all"

        logger.info(f"Query routed to: {state.query_type}")
        return state

    def _decide_agents(self, state: AgentState) -> str:
        """Decide which agent(s) to invoke based on query type."""
        return state.query_type

    def _run_offensive(self, state: AgentState) -> AgentState:
        """Run the offensive analysis agent."""
        state.offensive_report = analyze_offensive(
            query=state.query,
            team=state.team,
            season=state.season,
            context_data=state.context_data,
            model=self.model,
        )
        state.agents_used.append("offensive")
        return state

    def _run_defensive(self, state: AgentState) -> AgentState:
        """Run the defensive analysis agent."""
        state.defensive_report = analyze_defensive(
            query=state.query,
            team=state.team,
            season=state.season,
            context_data=state.context_data,
            model=self.model,
        )
        state.agents_used.append("defensive")
        return state

    def _run_special_teams(self, state: AgentState) -> AgentState:
        """Run the special teams analysis agent."""
        state.special_teams_report = analyze_special_teams(
            query=state.query,
            team=state.team,
            season=state.season,
            context_data=state.context_data,
            model=self.model,
        )
        state.agents_used.append("special_teams")
        return state

    def _run_goaltending(self, state: AgentState) -> AgentState:
        """Run the goaltending analysis agent."""
        state.goaltending_report = analyze_goaltending(
            query=state.query,
            team=state.team,
            season=state.season,
            context_data=state.context_data,
            model=self.model,
        )
        state.agents_used.append("goaltending")
        return state

    def _run_scout(self, state: AgentState) -> AgentState:
        """Run the scouting analysis agent."""
        state.scout_report = analyze_scout(
            query=state.query,
            player=state.player,
            team=state.team,
            season=state.season,
            context_data=state.context_data,
            model=self.model,
        )
        state.agents_used.append("scout")
        return state

    def _synthesize(self, state: AgentState) -> AgentState:
        """Synthesize all agent reports into a final analysis."""
        reports = []
        if state.offensive_report:
            reports.append(f"**Offensive Analysis:**\n{state.offensive_report}")
        if state.defensive_report:
            reports.append(f"**Defensive Analysis:**\n{state.defensive_report}")
        if state.special_teams_report:
            reports.append(f"**Special Teams Analysis:**\n{state.special_teams_report}")
        if state.goaltending_report:
            reports.append(f"**Goaltending Analysis:**\n{state.goaltending_report}")
        if state.scout_report:
            reports.append(f"**Scouting Report:**\n{state.scout_report}")

        if not reports:
            state.final_report = "No analysis was generated. Please try a more specific query."
            return state

        # If single agent, use its report directly
        if len(reports) == 1:
            state.final_report = reports[0]
            return state

        # Multiple agents — synthesize
        combined = "\n\n".join(reports)
        try:
            settings = get_settings()
            client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
            response = client.messages.create(
                model=self.model,
                max_tokens=1500,
                system=(
                    "You are a hockey analytics expert synthesizing multiple specialist reports "
                    "into a cohesive tactical analysis. Maintain specific data points and stats. "
                    "Organize the synthesis around key themes, not by agent."
                ),
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"Synthesize these specialist reports into a unified analysis "
                            f"for the query: '{state.query}'\n\n{combined}"
                        ),
                    }
                ],
            )
            state.final_report = response.content[0].text
        except Exception as e:
            logger.error(f"Synthesis failed: {e}")
            state.final_report = combined

        return state
