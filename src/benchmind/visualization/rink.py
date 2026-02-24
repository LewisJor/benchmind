"""Hockey rink renderer using matplotlib.

Draws a regulation NHL rink (200 × 85 feet) with all standard markings:
center line, blue lines, goal lines, face-off circles, creases, and nets.
Supports full rink and half-rink views.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# NHL rink dimensions (feet)
RINK_LENGTH = 200
RINK_WIDTH = 85
HALF_LENGTH = RINK_LENGTH / 2
HALF_WIDTH = RINK_WIDTH / 2
CORNER_RADIUS = 28

# Key positions
CENTER_X = 0
BLUE_LINE_X = 25  # Distance from center
GOAL_LINE_X = 89  # Distance from center
FACEOFF_DOT_X = 69  # OZ faceoff dots from center
FACEOFF_DOT_Y = 22  # OZ faceoff dots from center
NZ_DOT_X = 20  # NZ faceoff dots from center
NZ_DOT_Y = 22
FACEOFF_CIRCLE_R = 15
CREASE_WIDTH = 8
CREASE_DEPTH = 4.5
NET_WIDTH = 6
NET_DEPTH = 3.33


def draw_rink(
    ax: Axes | None = None,
    half: str = "right",
    figsize: tuple[float, float] = (12, 8),
    ice_color: str = "#f0f3f5",
    line_color: str = "#333333",
) -> tuple[Figure, Axes]:
    """Draw an NHL hockey rink.

    Args:
        ax: Matplotlib axes. Created if None.
        half: "full", "right" (offensive zone), or "left" (defensive zone).
        figsize: Figure size in inches.
        ice_color: Background ice color.
        line_color: Color for rink markings.

    Returns:
        (Figure, Axes) tuple.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    ax.set_facecolor(ice_color)
    ax.set_aspect("equal")

    if half == "right":
        _draw_half_rink(ax, side=1, line_color=line_color)
        ax.set_xlim(-2, HALF_LENGTH + 5)
        ax.set_ylim(-HALF_WIDTH - 3, HALF_WIDTH + 3)
    elif half == "left":
        _draw_half_rink(ax, side=-1, line_color=line_color)
        ax.set_xlim(-HALF_LENGTH - 5, 2)
        ax.set_ylim(-HALF_WIDTH - 3, HALF_WIDTH + 3)
    else:
        _draw_full_rink(ax, line_color=line_color)
        ax.set_xlim(-HALF_LENGTH - 5, HALF_LENGTH + 5)
        ax.set_ylim(-HALF_WIDTH - 3, HALF_WIDTH + 3)

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    return fig, ax


def _draw_full_rink(ax: Axes, line_color: str) -> None:
    """Draw a full NHL rink."""
    # Outer boards (rounded rectangle)
    _draw_boards(ax, line_color)

    # Center line
    ax.axvline(x=0, color="red", linewidth=2, linestyle="-", alpha=0.7)

    # Center dot
    ax.plot(0, 0, "o", color=line_color, markersize=4)

    # Center face-off circle
    circle = plt.Circle((0, 0), FACEOFF_CIRCLE_R, fill=False, color="blue", linewidth=1.5)
    ax.add_patch(circle)

    # Blue lines
    for side in [-1, 1]:
        ax.axvline(
            x=side * BLUE_LINE_X, color="blue", linewidth=3, alpha=0.8,
            ymin=0.035, ymax=0.965,
        )

    # Draw both halves
    _draw_half_rink(ax, side=1, line_color=line_color)
    _draw_half_rink(ax, side=-1, line_color=line_color)


def _draw_half_rink(ax: Axes, side: int, line_color: str) -> None:
    """Draw one half of the rink (offensive or defensive zone).

    Args:
        side: 1 for right half, -1 for left half.
    """
    s = side

    # Goal line
    ax.plot(
        [s * GOAL_LINE_X, s * GOAL_LINE_X],
        [-HALF_WIDTH + CORNER_RADIUS, HALF_WIDTH - CORNER_RADIUS],
        color="red",
        linewidth=1.5,
        alpha=0.7,
    )

    # Net
    net_x = s * (GOAL_LINE_X + NET_DEPTH / 2)
    net = patches.FancyBboxPatch(
        (s * GOAL_LINE_X, -NET_WIDTH / 2),
        s * NET_DEPTH,
        NET_WIDTH,
        boxstyle="round,pad=0",
        facecolor="lightgray",
        edgecolor=line_color,
        linewidth=1.5,
    )
    ax.add_patch(net)

    # Crease
    crease = patches.Arc(
        (s * GOAL_LINE_X, 0),
        CREASE_WIDTH,
        CREASE_DEPTH * 2,
        angle=0,
        theta1=-90 if s > 0 else 90,
        theta2=90 if s > 0 else 270,
        color="red",
        linewidth=1.5,
    )
    ax.add_patch(crease)
    # Fill crease
    crease_fill = patches.Wedge(
        (s * GOAL_LINE_X, 0),
        CREASE_DEPTH,
        -90 if s > 0 else 90,
        90 if s > 0 else 270,
        color="lightblue",
        alpha=0.3,
    )
    ax.add_patch(crease_fill)

    # Offensive zone face-off circles and dots
    for y_sign in [-1, 1]:
        dot_x = s * FACEOFF_DOT_X
        dot_y = y_sign * FACEOFF_DOT_Y

        # Face-off dot
        ax.plot(dot_x, dot_y, "o", color="red", markersize=5)

        # Face-off circle
        circle = plt.Circle(
            (dot_x, dot_y),
            FACEOFF_CIRCLE_R,
            fill=False,
            color="red",
            linewidth=1.5,
        )
        ax.add_patch(circle)

        # Hash marks on circle
        for hx in [-0.75, 0.75]:
            for hy in [-3, 3]:
                ax.plot(
                    [dot_x + hx, dot_x + hx],
                    [dot_y + FACEOFF_CIRCLE_R + hy - 1.5, dot_y + FACEOFF_CIRCLE_R + hy + 1.5],
                    color="red",
                    linewidth=1,
                )

    # Neutral zone dots
    for y_sign in [-1, 1]:
        ax.plot(s * NZ_DOT_X, y_sign * NZ_DOT_Y, "o", color="red", markersize=4)


def _draw_boards(ax: Axes, line_color: str) -> None:
    """Draw the outer boards with rounded corners."""
    # Create rounded rectangle for boards
    board = patches.FancyBboxPatch(
        (-HALF_LENGTH, -HALF_WIDTH),
        RINK_LENGTH,
        RINK_WIDTH,
        boxstyle=f"round,pad=0,rounding_size={CORNER_RADIUS}",
        facecolor="none",
        edgecolor=line_color,
        linewidth=2,
    )
    ax.add_patch(board)
