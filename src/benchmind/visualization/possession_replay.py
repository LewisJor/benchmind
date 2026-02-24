"""Animated possession sequence visualizations."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation
from matplotlib.figure import Figure

from benchmind.visualization.rink import draw_rink

matplotlib.use("Agg")

# Event type → marker style
EVENT_MARKERS = {
    "shot-on-goal": ("o", "red", 10),
    "goal": ("*", "gold", 15),
    "missed-shot": ("x", "orange", 8),
    "hit": ("s", "blue", 7),
    "faceoff": ("D", "green", 7),
    "giveaway": ("v", "purple", 7),
    "takeaway": ("^", "teal", 7),
}
DEFAULT_MARKER = ("o", "#555555", 6)


def plot_possession_chain(
    possession_df: pd.DataFrame,
    x_col: str = "x_coord",
    y_col: str = "y_coord",
    event_col: str = "event_type",
    title: str = "Possession Sequence",
    half: str = "right",
    figsize: tuple[float, float] = (12, 8),
    save_path: str | None = None,
) -> Figure:
    """Plot a static possession chain on the rink.

    Shows the path of play with arrows connecting sequential events,
    colored by event type.
    """
    fig, ax = draw_rink(half=half, figsize=figsize)

    df = possession_df.dropna(subset=[x_col, y_col]).copy()
    if df.empty:
        ax.set_title(f"{title}\n(No coordinate data)")
        return fig

    x = df[x_col].values.astype(float)
    y = df[y_col].values.astype(float)

    if half == "right":
        x = np.abs(x)

    # Draw path with arrows
    for i in range(len(x) - 1):
        dx = x[i + 1] - x[i]
        dy = y[i + 1] - y[i]
        ax.annotate(
            "",
            xy=(x[i + 1], y[i + 1]),
            xytext=(x[i], y[i]),
            arrowprops=dict(
                arrowstyle="->",
                color="#888888",
                lw=1.5,
                connectionstyle="arc3,rad=0.1",
            ),
            zorder=4,
        )

    # Plot events
    if event_col in df.columns:
        for _, row in df.iterrows():
            event = str(row[event_col]).lower()
            marker, color, size = EVENT_MARKERS.get(event, DEFAULT_MARKER)
            px = abs(float(row[x_col])) if half == "right" else float(row[x_col])
            py = float(row[y_col])
            ax.plot(px, py, marker=marker, color=color, markersize=size, zorder=5)
    else:
        ax.scatter(x, y, c="#1f77b4", s=50, zorder=5, edgecolors="black", linewidths=0.5)

    # Number the events
    for i, (xi, yi) in enumerate(zip(x, y)):
        ax.annotate(
            str(i + 1),
            (xi, yi),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
            fontweight="bold",
            zorder=6,
        )

    ax.set_title(title, fontsize=14, fontweight="bold")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def create_possession_animation(
    possession_df: pd.DataFrame,
    x_col: str = "x_coord",
    y_col: str = "y_coord",
    event_col: str = "event_type",
    title: str = "Possession Replay",
    half: str = "right",
    figsize: tuple[float, float] = (12, 8),
    interval: int = 1000,
    save_path: str | None = None,
) -> FuncAnimation:
    """Create an animated replay of a possession chain.

    Args:
        possession_df: Events in the possession.
        interval: Milliseconds between frames.
        save_path: If provided, saves as GIF.

    Returns:
        FuncAnimation object.
    """
    fig, ax = draw_rink(half=half, figsize=figsize)
    ax.set_title(title, fontsize=14, fontweight="bold")

    df = possession_df.dropna(subset=[x_col, y_col]).copy()
    x = df[x_col].values.astype(float)
    y = df[y_col].values.astype(float)
    if half == "right":
        x = np.abs(x)

    events = df[event_col].values if event_col in df.columns else ["event"] * len(x)

    (trail_line,) = ax.plot([], [], "-", color="#888888", lw=1.5, alpha=0.5, zorder=4)
    (current_dot,) = ax.plot([], [], "o", color="red", markersize=12, zorder=6)
    event_text = ax.text(
        0.02, 0.98, "", transform=ax.transAxes,
        fontsize=11, verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    def init():
        trail_line.set_data([], [])
        current_dot.set_data([], [])
        event_text.set_text("")
        return trail_line, current_dot, event_text

    def update(frame):
        trail_line.set_data(x[: frame + 1], y[: frame + 1])
        current_dot.set_data([x[frame]], [y[frame]])
        event_text.set_text(f"Event {frame + 1}: {events[frame]}")
        return trail_line, current_dot, event_text

    anim = FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=len(x),
        interval=interval,
        blit=True,
        repeat=True,
    )

    if save_path:
        anim.save(save_path, writer="pillow", fps=1)

    return anim
