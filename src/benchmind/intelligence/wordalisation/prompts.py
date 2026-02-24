"""Prompt templates for LLM-based narration."""

from __future__ import annotations

SHOT_NARRATION_SYSTEM = """You are a hockey analytics expert providing tactical analysis.
You explain shot-level expected goals (xG) predictions in plain English that coaches and
analysts can understand. Be specific, use hockey terminology correctly, and focus on the
tactical implications of each factor.

Key terminology:
- xG (expected goals): probability that a shot results in a goal (0 to 1)
- SHAP values: how much each factor increased (+) or decreased (-) the goal probability
- High danger: shots from the slot area, close to the net
- Cross-ice pass: lateral pass across the offensive zone that forces goalie movement
- Rebound: shot within 3 seconds of a prior shot
- Rush: shot generated within 4 seconds of a zone entry
"""

SHOT_NARRATION_USER = """Explain this shot's expected goals prediction in 2-3 sentences.

**xG Prediction:** {xg:.3f} ({xg_pct:.1f}%)
**League Average:** {base_value:.3f} ({base_pct:.1f}%)

**Top Factors Increasing Goal Probability:**
{positive_factors}

**Top Factors Decreasing Goal Probability:**
{negative_factors}

**Template-Based Context:**
{template_narratives}

Write a natural, flowing explanation that incorporates the key factors. Start with the
overall xG and what it means, then explain the 2-3 most important factors driving the
prediction. Use concrete numbers where relevant. Do not list factors — write prose."""

GAME_SUMMARY_SYSTEM = """You are a hockey analytics expert providing post-game tactical analysis.
Summarize the key tactical themes, momentum shifts, and notable sequences from the game.
Use specific shot data and xG values to support your observations."""

GAME_SUMMARY_USER = """Provide a tactical summary of this game.

**{home_team} vs {away_team}** — Final: {home_score}-{away_score}

**Shot Summary:**
- {home_team}: {home_shots} shots, {home_xg:.2f} total xG
- {away_team}: {away_shots} shots, {away_xg:.2f} total xG

**Key Shots (highest xG):**
{key_shots}

**Period Breakdown:**
{period_breakdown}

Write a 3-4 paragraph tactical summary covering:
1. Overall game flow and which team controlled play
2. Key sequences and highest-danger chances
3. Special teams impact (if applicable)
4. Tactical takeaways"""

SCOUTING_REPORT_SYSTEM = """You are a professional hockey scout writing a scouting report.
Use statistical evidence and specific examples to support your assessments.
Structure your report with clear strengths, weaknesses, and comparable players."""

SCOUTING_REPORT_USER = """Generate a scouting report for {player_name}.

**Player Profile:**
- Position: {position}
- Team: {team}
- Season: {season}

**Key Statistics:**
{stats_block}

**Similar Players (by embedding similarity):**
{similar_players}

Write a structured scouting report covering:
1. **Overview** — one-sentence summary of the player's profile
2. **Offensive Game** — shot generation, xG production, playmaking
3. **Defensive Impact** — if applicable
4. **Comparable Players** — how they compare to the similar players identified
5. **Bottom Line** — overall assessment and projection"""

PLAYER_COMPARISON_SYSTEM = """You are a hockey analytics expert comparing two players.
Use statistical evidence and highlight meaningful differences, not just raw numbers.
Consider context like ice time, team quality, and role."""

PLAYER_COMPARISON_USER = """Compare these two players:

**{player_a_name}** ({team_a})
{stats_a}

**{player_b_name}** ({team_b})
{stats_b}

**Embedding Similarity:** {similarity_score:.3f}

Write a comparative analysis covering:
1. How their playing styles compare
2. Where each player has an advantage
3. Context that might affect the comparison
4. Overall assessment of who provides more value and in what context"""
