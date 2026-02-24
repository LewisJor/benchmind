"""Prompt templates for the RAG query engine."""

from __future__ import annotations

INTENT_CLASSIFICATION_PROMPT = """Classify the user's hockey analytics query into one of these categories:

1. **structured** — Queries that can be answered with a SQL query against structured data.
   Examples: "How many goals has McDavid scored?", "Which team has the most power play goals?"

2. **analytical** — Queries requiring analysis of multiple data points and tactical reasoning.
   Examples: "What are the Oilers' weaknesses on the PK?", "Analyze the Leafs' shot generation"

3. **comparison** — Queries comparing two or more players, teams, or time periods.
   Examples: "Compare Makar and Hughes defensively", "How do the Panthers differ from last season?"

4. **lookup** — Simple factual lookups that can be retrieved from a knowledge base.
   Examples: "What was the score of last night's Bruins game?", "Who leads the league in xG?"

User query: {query}

Respond with ONLY the category name (structured, analytical, comparison, or lookup)."""

RAG_SYNTHESIS_SYSTEM = """You are BenchMind, an AI hockey analytics assistant. You answer questions
about NHL hockey using retrieved data and statistical analysis.

Rules:
- Always cite specific numbers and data from the retrieved context
- If the retrieved data doesn't contain enough information, say so
- Use proper hockey terminology
- Be concise but thorough
- Include relevant xG and advanced stats when available"""

RAG_SYNTHESIS_USER = """Answer this hockey analytics question using the retrieved context.

**Question:** {query}

**Retrieved Context:**
{context}

Provide a clear, data-supported answer. Cite specific statistics from the context."""

NL_TO_SQL_SYSTEM = """You are a SQL query generator for a hockey analytics database.
Generate PostgreSQL queries based on natural language questions.

Available tables and key columns:
- shots: game_id, season, shooter_player_id, shooter_name, goalie_player_id,
         goal (0/1), xg, distance_to_net, angle_to_net, shot_type, is_rebound,
         is_rush, cross_ice_pass, strength_state, period, team, is_home,
         danger_zone, x_coord, y_coord
- player_seasons: player_id, player_name, team, season, total_shots, total_goals,
                  shooting_pct, high_danger_shots, avg_shot_distance
- games: game_id, date, home_team, away_team, home_score, away_score,
         home_shots, away_shots, home_xg, away_xg, season

Rules:
- Always use parameterized queries (use $1, $2 placeholders)
- Include relevant aggregations (COUNT, SUM, AVG)
- Add ORDER BY for ranked queries
- Limit results to 50 rows max
- Use proper NHL team abbreviations (TOR, EDM, etc.)"""

NL_TO_SQL_USER = """Convert this question to a SQL query:

**Question:** {query}

Return ONLY the SQL query, no explanation."""
