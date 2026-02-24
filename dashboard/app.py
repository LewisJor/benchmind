"""BenchMind Streamlit Dashboard — Main entrypoint."""

import streamlit as st

st.set_page_config(
    page_title="BenchMind",
    page_icon="🏒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("BenchMind")
st.subheader("AI-Powered Tactical Intelligence for Hockey")

st.markdown("""
Welcome to BenchMind. Use the sidebar to navigate between analysis tools:

- **Shot Explorer** — Interactive shot analysis with xG explanations
- **Game Analyst** — Game-level tactical breakdowns
- **Player Scout** — Player comparison and scouting reports
- **Ask BenchMind** — Natural language hockey queries
- **System Health** — Model monitoring and system status
""")

# Quick stats in columns
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Shots in Database", "—", help="Total shots across all seasons")

with col2:
    st.metric("xG Model Version", "—", help="Current model version")

with col3:
    st.metric("API Status", "—", help="API health status")

with col4:
    st.metric("Last Data Update", "—", help="Most recent data ingestion")

st.divider()

st.markdown("""
### Getting Started

1. **Start the API**: `make serve`
2. **Load data**: `make seed`
3. **Train the model**: `make train`
4. **Explore**: Navigate to the Shot Explorer page

Built with XGBoost, SHAP, LangChain, LangGraph, and Claude.
""")
