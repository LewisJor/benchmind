"""Player evaluation card with radar chart and key statistics."""

from __future__ import annotations

from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

matplotlib.use("Agg")


def create_player_card(
    player_name: str,
    stats: dict[str, float],
    percentiles: dict[str, float] | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (10, 12),
    save_path: str | None = None,
) -> Figure:
    """Create a player evaluation card with radar chart and stats.

    Args:
        player_name: Player name.
        stats: Dictionary of stat name → value.
        percentiles: Dictionary of stat name → percentile (0-100).
        title: Card title.
        figsize: Figure size.
        save_path: Optional save path.

    Returns:
        Matplotlib Figure.
    """
    fig = plt.figure(figsize=figsize)

    # Title area
    fig.suptitle(
        title or player_name,
        fontsize=18,
        fontweight="bold",
        y=0.97,
    )

    # Radar chart (top)
    ax_radar = fig.add_axes([0.1, 0.45, 0.8, 0.45], polar=True)
    if percentiles:
        _draw_radar(ax_radar, percentiles, player_name)
    elif stats:
        _draw_radar(ax_radar, stats, player_name)

    # Stats table (bottom)
    ax_stats = fig.add_axes([0.1, 0.05, 0.8, 0.35])
    _draw_stats_table(ax_stats, stats, percentiles)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def create_comparison_card(
    player_a: dict[str, Any],
    player_b: dict[str, Any],
    categories: list[str] | None = None,
    figsize: tuple[float, float] = (14, 10),
    save_path: str | None = None,
) -> Figure:
    """Create a side-by-side comparison card for two players.

    Args:
        player_a: {"name": str, "stats": dict, "percentiles": dict}
        player_b: {"name": str, "stats": dict, "percentiles": dict}
        categories: Stat categories to compare.
        figsize: Figure size.
        save_path: Optional save path.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, subplot_kw={"projection": "polar"})

    name_a = player_a.get("name", "Player A")
    name_b = player_b.get("name", "Player B")

    fig.suptitle(
        f"{name_a} vs {name_b}",
        fontsize=18,
        fontweight="bold",
        y=1.02,
    )

    vals_a = player_a.get("percentiles", player_a.get("stats", {}))
    vals_b = player_b.get("percentiles", player_b.get("stats", {}))

    if categories:
        vals_a = {k: v for k, v in vals_a.items() if k in categories}
        vals_b = {k: v for k, v in vals_b.items() if k in categories}

    _draw_radar(ax1, vals_a, name_a, color="#1f77b4")
    _draw_radar(ax2, vals_b, name_b, color="#ff7f0e")

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def _draw_radar(
    ax: plt.Axes,
    values: dict[str, float],
    label: str,
    color: str = "#1f77b4",
) -> None:
    """Draw a radar chart on the given polar axes."""
    if not values:
        return

    categories = list(values.keys())
    vals = list(values.values())
    n = len(categories)

    # Compute angle for each axis
    angles = [n / float(n) * 2 * np.pi * i for i in range(n)]
    angles += angles[:1]  # Complete the loop
    vals += vals[:1]

    # Draw
    ax.plot(angles, vals, "o-", linewidth=2, color=color, label=label)
    ax.fill(angles, vals, alpha=0.2, color=color)

    # Labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(
        [_format_stat_name(c) for c in categories],
        fontsize=9,
        fontweight="bold",
    )

    # Grid
    max_val = max(vals) if vals else 100
    ax.set_ylim(0, max(max_val * 1.1, 100))
    ax.set_title(label, fontsize=13, fontweight="bold", pad=20)
    ax.grid(True, alpha=0.3)


def _draw_stats_table(
    ax: plt.Axes,
    stats: dict[str, float],
    percentiles: dict[str, float] | None = None,
) -> None:
    """Draw a stats summary table."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    n_stats = len(stats)
    if n_stats == 0:
        return

    # Layout in 2 columns
    n_cols = 2
    n_rows = (n_stats + n_cols - 1) // n_cols
    row_height = 0.9 / max(n_rows, 1)

    items = list(stats.items())
    for i, (name, value) in enumerate(items):
        col = i // n_rows
        row = i % n_rows
        x = 0.05 + col * 0.5
        y = 0.9 - row * row_height

        display_name = _format_stat_name(name)
        if isinstance(value, float):
            display_value = f"{value:.1f}" if value > 1 else f"{value:.3f}"
        else:
            display_value = str(value)

        ax.text(x, y, display_name, fontsize=10, fontweight="bold", va="top")
        ax.text(x + 0.3, y, display_value, fontsize=10, va="top")

        if percentiles and name in percentiles:
            pct = percentiles[name]
            color = _pct_color(pct)
            ax.text(
                x + 0.42, y, f"({pct:.0f}th)",
                fontsize=9, color=color, va="top",
            )


def _format_stat_name(name: str) -> str:
    """Format stat name for display."""
    name_map = {
        "goals": "Goals",
        "assists": "Assists",
        "points": "Points",
        "shooting_pct": "Sh%",
        "total_shots": "Shots",
        "high_danger_shots": "HD Shots",
        "xg_per_60": "xG/60",
        "corsi_for_pct": "CF%",
        "fenwick_for_pct": "FF%",
        "expected_goals_for_pct": "xGF%",
        "save_pct": "SV%",
        "goals_saved_above_expected": "GSAx",
        "avg_shot_distance": "Avg Dist",
        "high_danger_pct": "HD%",
    }
    return name_map.get(name, name.replace("_", " ").title())


def _pct_color(pct: float) -> str:
    """Color code for percentile value."""
    if pct >= 90:
        return "#006400"  # Dark green
    elif pct >= 75:
        return "#228B22"  # Green
    elif pct >= 50:
        return "#666666"  # Gray
    elif pct >= 25:
        return "#CC8800"  # Orange
    else:
        return "#CC0000"  # Red
