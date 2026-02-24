"""Player Scout — Player comparison and scouting reports."""

import streamlit as st
import httpx
import pandas as pd

st.set_page_config(page_title="Player Scout | BenchMind", layout="wide")
st.title("Player Scout")
st.caption("Compare players and generate AI-powered scouting reports")

API_BASE = "http://localhost:8000/api/v1"

tab1, tab2, tab3 = st.tabs(["Compare Players", "Scouting Report", "Similar Players"])

# --- Compare Players ---
with tab1:
    st.subheader("Player Comparison")
    col1, col2 = st.columns(2)
    with col1:
        player_a = st.text_input("Player A", placeholder="e.g., Connor McDavid")
    with col2:
        player_b = st.text_input("Player B", placeholder="e.g., Nathan MacKinnon")

    season = st.selectbox("Season", ["2024", "2023", "2022", "2021", "2020"], key="compare_season")

    if st.button("Compare", type="primary"):
        if not player_a or not player_b:
            st.warning("Please enter both player names")
        else:
            with st.spinner(f"Comparing {player_a} vs {player_b}..."):
                try:
                    resp = httpx.post(
                        f"{API_BASE}/scout/compare",
                        json={
                            "player_a": player_a,
                            "player_b": player_b,
                            "season": season,
                        },
                        timeout=60.0,
                    )
                    resp.raise_for_status()
                    data = resp.json()

                    st.subheader(f"{player_a} vs {player_b}")

                    if data.get("similarity_score") is not None:
                        st.metric("Embedding Similarity", f"{data['similarity_score']:.3f}")

                    if data.get("comparison_report"):
                        st.markdown(data["comparison_report"])

                    # Stats comparison
                    if data.get("stats_a") and data.get("stats_b"):
                        comp_col1, comp_col2 = st.columns(2)
                        with comp_col1:
                            st.write(f"**{player_a}**")
                            st.json(data["stats_a"])
                        with comp_col2:
                            st.write(f"**{player_b}**")
                            st.json(data["stats_b"])

                except httpx.ConnectError:
                    st.error("Cannot connect to API. Run `make serve` first.")
                except Exception as e:
                    st.error(f"Comparison failed: {e}")

# --- Scouting Report ---
with tab2:
    st.subheader("Generate Scouting Report")
    player_name = st.text_input("Player Name", placeholder="e.g., Cale Makar", key="scout_name")
    scout_season = st.selectbox("Season", ["2024", "2023", "2022"], key="scout_season")

    if st.button("Generate Report", type="primary", key="scout_btn"):
        if not player_name:
            st.warning("Please enter a player name")
        else:
            with st.spinner(f"Generating scouting report for {player_name}..."):
                try:
                    resp = httpx.post(
                        f"{API_BASE}/scout/report",
                        params={"player_name": player_name, "season": scout_season},
                        timeout=60.0,
                    )
                    resp.raise_for_status()
                    data = resp.json()

                    st.subheader(f"Scouting Report: {data.get('player_name', player_name)}")
                    st.markdown(data.get("report", "No report generated"))

                    if data.get("similar_players"):
                        st.subheader("Similar Players")
                        sim_df = pd.DataFrame(data["similar_players"])
                        st.dataframe(sim_df, use_container_width=True)
                except httpx.ConnectError:
                    st.error("Cannot connect to API.")
                except Exception as e:
                    st.error(f"Report generation failed: {e}")

# --- Similar Players ---
with tab3:
    st.subheader("Find Similar Players")
    player_id = st.text_input("Player ID", placeholder="e.g., 8478402", key="similar_id")
    topn = st.slider("Number of results", 5, 20, 10)

    if st.button("Find Similar", key="similar_btn"):
        if not player_id:
            st.warning("Please enter a player ID")
        else:
            with st.spinner("Searching for similar players..."):
                try:
                    resp = httpx.get(
                        f"{API_BASE}/scout/similar/{player_id}",
                        params={"topn": topn},
                        timeout=30.0,
                    )
                    resp.raise_for_status()
                    data = resp.json()

                    if data.get("similar"):
                        sim_df = pd.DataFrame(data["similar"])
                        st.dataframe(sim_df, use_container_width=True)

                        # Similarity bar chart
                        if "similarity" in sim_df.columns:
                            st.bar_chart(sim_df.set_index("player_id")["similarity"])
                    else:
                        st.info("No similar players found")
                except httpx.ConnectError:
                    st.error("Cannot connect to API.")
                except Exception as e:
                    st.error(f"Search failed: {e}")
