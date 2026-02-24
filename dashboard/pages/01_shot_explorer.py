"""Shot Explorer — Interactive shot analysis with xG explanations."""

import streamlit as st
import httpx
import pandas as pd

st.set_page_config(page_title="Shot Explorer | BenchMind", layout="wide")
st.title("Shot Explorer")
st.caption("Analyze shots with expected goals predictions and SHAP explanations")

API_BASE = "http://localhost:8000/api/v1"

# Game selection
col1, col2 = st.columns([2, 1])
with col1:
    game_id = st.number_input("Game ID", min_value=2020000001, value=2024020001, step=1)
with col2:
    load_button = st.button("Load Game", type="primary")

if load_button:
    with st.spinner("Loading game data and computing xG..."):
        try:
            response = httpx.post(f"{API_BASE}/xg/game/{game_id}", timeout=60.0)
            response.raise_for_status()
            data = response.json()

            st.session_state["game_data"] = data
            st.success(f"Loaded {data['total_shots']} shots")
        except httpx.ConnectError:
            st.error("Cannot connect to API. Run `make serve` first.")
        except Exception as e:
            st.error(f"Failed to load game: {e}")

# Display game data
if "game_data" in st.session_state:
    data = st.session_state["game_data"]

    # Summary metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Shots", data["total_shots"])
    with col2:
        st.metric("Home xG", f"{data['home_xg']:.2f}")
    with col3:
        st.metric("Away xG", f"{data['away_xg']:.2f}")

    # Shot map
    if data.get("shots"):
        shots_df = pd.DataFrame(data["shots"])
        st.subheader("Shot Map")

        # Filters
        filter_col1, filter_col2, filter_col3 = st.columns(3)
        with filter_col1:
            period_filter = st.multiselect(
                "Period", options=sorted(shots_df["period"].unique()), default=[]
            )
        with filter_col2:
            event_filter = st.multiselect(
                "Event Type", options=sorted(shots_df["event_type"].unique()), default=[]
            )
        with filter_col3:
            xg_min = st.slider("Min xG", 0.0, 1.0, 0.0, 0.01)

        # Apply filters
        filtered = shots_df.copy()
        if period_filter:
            filtered = filtered[filtered["period"].isin(period_filter)]
        if event_filter:
            filtered = filtered[filtered["event_type"].isin(event_filter)]
        if "xg" in filtered.columns:
            filtered = filtered[filtered["xg"] >= xg_min]

        st.write(f"Showing {len(filtered)} shots")

        # Plot
        try:
            from benchmind.visualization.shot_map import plot_shot_map

            fig = plot_shot_map(
                filtered,
                x_col="x_coord",
                y_col="y_coord",
                xg_col="xg",
                title=f"Game {game_id} Shot Map",
            )
            st.pyplot(fig, use_container_width=True)
        except ImportError:
            st.dataframe(filtered, use_container_width=True)

        # Shot detail table
        st.subheader("Shot Details")
        st.dataframe(filtered, use_container_width=True)
else:
    st.info("Enter a Game ID and click 'Load Game' to start exploring shots.")

# Manual shot prediction
st.divider()
st.subheader("Predict a Shot")
st.caption("Enter shot details to get an xG prediction with SHAP explanation")

with st.form("shot_form"):
    form_col1, form_col2, form_col3 = st.columns(3)
    with form_col1:
        x = st.number_input("X Coordinate", -100.0, 100.0, 70.0)
        y = st.number_input("Y Coordinate", -42.5, 42.5, 0.0)
        shot_type = st.selectbox("Shot Type", ["wrist", "slap", "snap", "backhand", "tip"])
    with form_col2:
        is_rebound = st.checkbox("Rebound")
        is_rush = st.checkbox("Rush")
        cross_ice = st.checkbox("Cross-Ice Pass")
        period = st.selectbox("Period", [1, 2, 3, 4])
    with form_col3:
        strength = st.selectbox("Strength", ["5v5", "5v4", "4v5", "5v3", "3v5"])
        score_diff = st.number_input("Score Diff", -5, 5, 0)
        speed = st.number_input("Shooter Speed (mph)", 0.0, 30.0, 15.0)

    submitted = st.form_submit_button("Predict xG", type="primary")

if submitted:
    with st.spinner("Computing xG and SHAP..."):
        try:
            resp = httpx.post(
                f"{API_BASE}/xg/predict",
                json={
                    "shot": {
                        "x_coord": x,
                        "y_coord": y,
                        "shot_type": shot_type,
                        "is_rebound": is_rebound,
                        "is_rush": is_rush,
                        "cross_ice_pass": cross_ice,
                        "period": period,
                        "strength_state": strength,
                        "score_diff": score_diff,
                        "shooter_speed_mph": speed,
                    }
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            result = resp.json()

            xg_val = result["prediction"]["xg"]
            st.metric("Expected Goals (xG)", f"{xg_val:.3f} ({xg_val * 100:.1f}%)")

            if result.get("explanation"):
                exp = result["explanation"]
                st.subheader("SHAP Feature Contributions")
                contribs = exp.get("feature_contributions", [])
                if contribs:
                    contrib_df = pd.DataFrame(contribs)
                    st.bar_chart(contrib_df.set_index("feature")["shap_value"])

                if exp.get("narration"):
                    st.subheader("Tactical Explanation")
                    st.write(exp["narration"])
        except httpx.ConnectError:
            st.error("Cannot connect to API. Run `make serve` first.")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
