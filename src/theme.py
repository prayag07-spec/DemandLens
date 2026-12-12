"""Shared light theme colors and Matplotlib styling helpers."""

from matplotlib.axes import Axes

BACKGROUND_COLOR = "#FAFAF7"
CARD_COLOR = "#FFFFFF"
TEXT_COLOR = "#1E1B4B"
ACTUAL_COLOR = "#0F766E"
FORECAST_COLOR = "#D97706"
WARNING_COLOR = "#B91C1C"
GRID_COLOR = "#E5E7EB"


def style_chart(
    ax: Axes,
    title: str,
    xlabel: str = "",
    ylabel: str = "",
    horizontal_grid: bool = True,
) -> Axes:
    """Apply the DemandLens light theme and clean spine/grid styling to a Matplotlib Axes."""
    fig = ax.get_figure()
    if fig is not None:
        fig.patch.set_facecolor(BACKGROUND_COLOR)
    ax.set_facecolor(CARD_COLOR)

    ax.set_title(title, fontsize=12, fontweight="bold", color=TEXT_COLOR, loc="left", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, color=TEXT_COLOR)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, color=TEXT_COLOR)

    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    ax.grid(False)
    if horizontal_grid:
        ax.yaxis.grid(True, linestyle="-", linewidth=0.6, color=GRID_COLOR, alpha=0.8)
        ax.set_axisbelow(True)

    return ax
