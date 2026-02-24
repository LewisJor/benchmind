"""Ask BenchMind — Chat interface for natural language hockey queries."""

import streamlit as st

st.set_page_config(page_title="Ask BenchMind", layout="wide")
st.title("Ask BenchMind")
st.caption("Ask any hockey analytics question in natural language")

# Import and render the chat widget
from dashboard.components.chat_widget import render_chat

# Example queries
with st.expander("Example Queries"):
    st.markdown("""
    - "How many goals has McDavid scored on the rush this month?"
    - "Compare Cale Makar and Quinn Hughes defensively in 2025"
    - "What are the Blackhawks' most common power play formations?"
    - "Which team has the highest xG per 60 at 5v5?"
    - "Analyze the Panthers' defensive zone coverage"
    - "Who are the most similar players to Auston Matthews?"
    """)

render_chat()
