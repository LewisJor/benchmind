"""Reusable Streamlit rink plot component."""

from __future__ import annotations

from typing import Any

import streamlit as st
import pandas as pd


def render_shot_map(
    shots_df: pd.DataFrame,
    title: str = "Shot Map",
    key: str = "shot_map",
) -> Any | None:
    """Render an interactive shot map in Streamlit.

    Args:
        shots_df: DataFrame with shot data including coordinates and xG.
        title: Plot title.
        key: Streamlit widget key.

    Returns:
        Selected shot data if a shot is clicked, else None.
    """
    from benchmind.visualization.shot_map import plot_shot_map

    fig = plot_shot_map(shots_df, title=title)
    st.pyplot(fig, use_container_width=True)

    # Shot selection
    if not shots_df.empty and "xg" in shots_df.columns:
        st.caption("Click a row to see the SHAP explanation for that shot.")
        selected = st.dataframe(
            shots_df[["event_type", "x_coord", "y_coord", "xg", "period"]].head(50),
            use_container_width=True,
            key=key,
            on_select="rerun",
            selection_mode="single-row",
        )
        if selected and selected.selection and selected.selection.rows:
            row_idx = selected.selection.rows[0]
            return shots_df.iloc[row_idx]

    return None


def render_rink(half: str = "right", title: str = "") -> None:
    """Render a blank rink diagram."""
    from benchmind.visualization.rink import draw_rink

    fig, ax = draw_rink(half=half)
    if title:
        ax.set_title(title, fontsize=14, fontweight="bold")
    st.pyplot(fig, use_container_width=True)
