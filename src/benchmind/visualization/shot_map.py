"""Shot location visualizations with xG coloring and heatmaps."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from benchmind.visualization.rink import draw_rink

matplotlib.use("Agg")


def plot_shot_map(
    shots_df: pd.DataFrame,
    xg_col: str = "xg",
    x_col: str = "arenaAdjustedXCord",
    y_col: str = "arenaAdjustedYCord",
    goal_col: str = "goal",
    title: str = "Shot Map",
    half: str = "right",
    figsize: tuple[float, float] = (12, 8),
    colormap: str = "RdYlGn",
    save_path: str | None = None,
) -> Figure:
    """Plot shot locations colored by xG value.

    Args:
        shots_df: DataFrame with shot coordinates and xG values.
        xg_col: Column name for xG values.
        x_col: Column for x coordinates.
        y_col: Column for y coordinates.
        goal_col: Column for goal indicator.
        title: Plot title.
        half: Rink view ("right", "left", "full").
        figsize: Figure size.
        colormap: Matplotlib colormap for xG coloring.
        save_path: Optional path to save figure.

    Returns:
        Matplotlib Figure.
    """
    fig, ax = draw_rink(half=half, figsize=figsize)

    if x_col not in shots_df.columns or y_col not in shots_df.columns:
        ax.set_title(f"{title}\n(No coordinate data available)")
        return fig

    df = shots_df.dropna(subset=[x_col, y_col]).copy()

    # Ensure coordinates are on the correct side for half-rink view
    x = df[x_col].values.astype(float)
    y = df[y_col].values.astype(float)

    if half == "right":
        x = np.abs(x)
    elif half == "left":
        x = -np.abs(x)

    # Plot shots
    has_xg = xg_col in df.columns
    if has_xg:
        xg_values = df[xg_col].values.astype(float)
        scatter = ax.scatter(
            x,
            y,
            c=xg_values,
            cmap=colormap,
            s=40,
            alpha=0.6,
            edgecolors="black",
            linewidths=0.5,
            vmin=0,
            vmax=max(xg_values.max(), 0.5),
            zorder=5,
        )
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.6, label="xG")
    else:
        ax.scatter(
            x, y, c="#1f77b4", s=40, alpha=0.6, edgecolors="black", linewidths=0.5, zorder=5
        )

    # Highlight goals with a marker
    if goal_col in df.columns:
        goals = df[df[goal_col] == 1]
        if len(goals) > 0:
            gx = goals[x_col].values.astype(float)
            gy = goals[y_col].values.astype(float)
            if half == "right":
                gx = np.abs(gx)
            elif half == "left":
                gx = -np.abs(gx)
            ax.scatter(
                gx, gy, marker="*", s=150, c="red", edgecolors="black",
                linewidths=0.5, zorder=6, label="Goals"
            )
            ax.legend(loc="upper left", fontsize=10)

    ax.set_title(title, fontsize=14, fontweight="bold")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_xg_heatmap(
    shots_df: pd.DataFrame,
    x_col: str = "arenaAdjustedXCord",
    y_col: str = "arenaAdjustedYCord",
    title: str = "Shot Density Heatmap",
    half: str = "right",
    figsize: tuple[float, float] = (12, 8),
    save_path: str | None = None,
) -> Figure:
    """Plot shot density heatmap on the rink."""
    fig, ax = draw_rink(half=half, figsize=figsize)

    df = shots_df.dropna(subset=[x_col, y_col])
    x = df[x_col].values.astype(float)
    y = df[y_col].values.astype(float)

    if half == "right":
        x = np.abs(x)
    elif half == "left":
        x = -np.abs(x)

    # 2D histogram as heatmap
    heatmap, xedges, yedges = np.histogram2d(x, y, bins=30)
    extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]

    ax.imshow(
        heatmap.T,
        extent=extent,
        origin="lower",
        cmap="YlOrRd",
        alpha=0.5,
        aspect="auto",
        zorder=3,
    )

    ax.set_title(title, fontsize=14, fontweight="bold")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_shap_shot_map(
    shots_df: pd.DataFrame,
    shap_col: str = "top_shap_feature",
    x_col: str = "arenaAdjustedXCord",
    y_col: str = "arenaAdjustedYCord",
    title: str = "Shot Map — Top SHAP Feature",
    half: str = "right",
    figsize: tuple[float, float] = (12, 8),
    save_path: str | None = None,
) -> Figure:
    """Plot shots colored by their most important SHAP feature."""
    fig, ax = draw_rink(half=half, figsize=figsize)

    df = shots_df.dropna(subset=[x_col, y_col])
    x = df[x_col].values.astype(float)
    y = df[y_col].values.astype(float)

    if half == "right":
        x = np.abs(x)

    if shap_col in df.columns:
        unique_features = df[shap_col].unique()
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_features)))
        color_map = dict(zip(unique_features, colors))

        for feature in unique_features:
            mask = df[shap_col] == feature
            ax.scatter(
                x[mask], y[mask],
                c=[color_map[feature]],
                s=40, alpha=0.7, label=feature,
                edgecolors="black", linewidths=0.3, zorder=5,
            )
        ax.legend(loc="upper left", fontsize=8, ncol=2)
    else:
        ax.scatter(x, y, c="#1f77b4", s=40, alpha=0.6, zorder=5)

    ax.set_title(title, fontsize=14, fontweight="bold")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
