"""Reusable chat UI component for natural language queries."""

from __future__ import annotations

import streamlit as st
import httpx

API_BASE = "http://localhost:8000/api/v1"


def render_chat(
    title: str = "Ask BenchMind",
    api_base: str = API_BASE,
    key_prefix: str = "chat",
) -> None:
    """Render a chat interface for natural language hockey queries.

    Args:
        title: Section title.
        api_base: Base URL for the BenchMind API.
        key_prefix: Prefix for Streamlit session state keys.
    """
    history_key = f"{key_prefix}_history"
    if history_key not in st.session_state:
        st.session_state[history_key] = []

    # Display chat history
    for msg in st.session_state[history_key]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources"):
                    for src in msg["sources"]:
                        st.json(src)
            if msg.get("intent"):
                st.caption(f"Intent: {msg['intent']}")

    # Chat input
    if prompt := st.chat_input("Ask a hockey analytics question..."):
        # Add user message
        st.session_state[history_key].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get response from API
        with st.chat_message("assistant"):
            with st.spinner("Analyzing..."):
                try:
                    response = httpx.post(
                        f"{api_base}/query",
                        json={"query": prompt},
                        timeout=30.0,
                    )
                    response.raise_for_status()
                    data = response.json()

                    answer = data.get("answer", "Sorry, I couldn't process that query.")
                    st.markdown(answer)

                    sources = data.get("sources", [])
                    intent = data.get("intent", "")

                    if sources:
                        with st.expander("Sources"):
                            for src in sources:
                                st.json(src)
                    if intent:
                        st.caption(f"Intent: {intent}")

                    st.session_state[history_key].append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "intent": intent,
                    })

                except httpx.ConnectError:
                    error_msg = (
                        "Cannot connect to the BenchMind API. "
                        "Make sure the API is running: `make serve`"
                    )
                    st.error(error_msg)
                    st.session_state[history_key].append({
                        "role": "assistant",
                        "content": error_msg,
                    })
                except Exception as e:
                    error_msg = f"Error: {e}"
                    st.error(error_msg)
                    st.session_state[history_key].append({
                        "role": "assistant",
                        "content": error_msg,
                    })

    # Clear chat button
    if st.session_state[history_key]:
        if st.button("Clear Chat", key=f"{key_prefix}_clear"):
            st.session_state[history_key] = []
            st.rerun()
