"""Game Analyst — Game-level tactical breakdown with xG flow and LLM summary."""

import streamlit as st
import httpx
import pandas as pd

st.set_page_config(page_title="Game Analyst | BenchMind", layout="wide")
st.title("Game Analyst")
st.caption("Full tactical breakdown of any NHL game")

API_BASE = "http://localhost:8000/api/v1"

# Game selection
game_id = st.number_input("Game ID", min_value=2020000001, value=2024020001, step=1)

if st.button("Analyze Game", type="primary"):
    # Load game shots and summary in parallel
    with st.spinner("Loading game data..."):
        try:
            shots_resp = httpx.post(f"{API_BASE}/xg/game/{game_id}", timeout=60.0)
            shots_resp.raise_for_status()
            shots_data = shots_resp.json()
            st.session_state["analyst_shots"] = shots_data
        except httpx.ConnectError:
            st.error("Cannot connect to API. Run `make serve` first.")
            st.stop()
        except Exception as e:
            st.error(f"Failed to load shots: {e}")
            st.stop()

    with st.spinner("Generating tactical summary..."):
        try:
            summary_resp = httpx.get(
                f"{API_BASE}/scout/game/{game_id}/summary", timeout=60.0
            )
            summary_resp.raise_for_status()
            summary_data = summary_resp.json()
            st.session_state["analyst_summary"] = summary_data
        except Exception as e:
            st.session_state["analyst_summary"] = None
            st.warning(f"Summary generation failed: {e}")

if "analyst_shots" in st.session_state:
    data = st.session_state["analyst_shots"]

    # Game header
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Shots", data["total_shots"])
    with col2:
        st.metric("Home xG", f"{data['home_xg']:.2f}")
    with col3:
        st.metric("Away xG", f"{data['away_xg']:.2f}")
    with col4:
        st.metric("xG Diff", f"{data['home_xg'] - data['away_xg']:+.2f}")

    if data.get("shots"):
        shots_df = pd.DataFrame(data["shots"])

        # xG flow chart
        st.subheader("xG Flow")
        if "xg" in shots_df.columns:
            shots_df["cumulative_xg"] = shots_df["xg"].cumsum()
            st.line_chart(shots_df[["cumulative_xg"]], use_container_width=True)

        # Period breakdown
        st.subheader("Period Breakdown")
        if "period" in shots_df.columns:
            period_stats = (
                shots_df.groupby("period")
                .agg(
                    shots=("xg", "count"),
                    total_xg=("xg", "sum"),
                    goals=("event_type", lambda x: (x.str.lower() == "goal").sum()),
                )
                .reset_index()
            )
            st.dataframe(period_stats, use_container_width=True)

        # Key moments (highest xG shots)
        st.subheader("Key Moments (Highest xG)")
        if "xg" in shots_df.columns:
            top_shots = shots_df.nlargest(5, "xg")
            for _, shot in top_shots.iterrows():
                event = shot.get("event_type", "shot")
                xg = shot.get("xg", 0)
                period = shot.get("period", "?")
                marker = "GOAL" if "goal" in str(event).lower() else "SAVE"
                st.write(f"P{period} | **{marker}** | xG: {xg:.3f} ({xg * 100:.1f}%)")

        # Shot map
        st.subheader("Shot Map")
        try:
            from benchmind.visualization.shot_map import plot_shot_map

            fig = plot_shot_map(
                shots_df, x_col="x_coord", y_col="y_coord",
                title=f"Game {game_id}", half="full"
            )
            st.pyplot(fig, use_container_width=True)
        except ImportError:
            st.info("Install benchmind for shot map visualization")

    # LLM Summary
    if st.session_state.get("analyst_summary"):
        st.divider()
        st.subheader("Tactical Summary")
        summary = st.session_state["analyst_summary"]
        st.write(summary.get("summary", "No summary available"))
