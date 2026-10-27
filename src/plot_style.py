"""Centralized plotting style helpers used across plotting scripts.

Call `apply_style()` at the top of plotting scripts to ensure consistent
visual appearance matching the provided figure styling (bold black edges,
light gridlines, serif fonts, highlighted bar color option, and readable
annotation sizes).
"""
from typing import Optional
import matplotlib.pyplot as plt


def apply_style(font_family: str = "Times New Roman") -> None:
    """Apply a consistent plotting style across scripts.

    Keeps settings minimal but matches the visuals used in the provided
    figure: serif fonts, white background, light gray gridlines, black
    axes edges and patch edges, slightly larger label/title sizes.
    """
    plt.style.use("default")
    plt.rcParams.update({
        "font.family": font_family,
        "font.size": 12,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "black",
        "axes.linewidth": 1.2,
        "axes.labelsize": 14,
        "axes.titlesize": 18,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "grid.color": "#e8e8e8",
        "grid.linestyle": "-",
        "grid.linewidth": 0.8,
        "legend.fontsize": 14,
        "patch.edgecolor": "black",
        "patch.linewidth": 1.0,
        "axes.grid": True,
    })


def highlight_color() -> str:
    """Return the highlight/gold color used in figures."""
    return "#DAA520"


def neutral_bar_color() -> str:
    """Return a neutral bar color used in figures."""
    return "#778899"


def emphasize_axes(ax):
    """Apply the feature-tradeoff emphasis to a Matplotlib Axes.

    - Thick black spines
    - Bold x/y labels if present
    - Stronger line widths and marker edges for existing lines
    - Add black edges to bar containers
    - Grid below elements and legend frame off
    """
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.6)
        spine.set_edgecolor("black")

    # Bold labels if set
    if ax.xaxis.label.get_text():
        ax.xaxis.label.set_fontweight("bold")
    if ax.yaxis.label.get_text():
        ax.yaxis.label.set_fontweight("bold")

    # Improve existing line objects
    for line in ax.get_lines():
        try:
            line.set_linewidth(2.0)
            if line.get_marker() is not None and line.get_marker() != "":
                line.set_markeredgewidth(0.8)
                line.set_markeredgecolor("black")
        except Exception:
            pass

    # Add edges to bar containers
    for container in getattr(ax, 'containers', []):
        for patch in container:
            try:
                patch.set_edgecolor("black")
                patch.set_linewidth(1.0)
            except Exception:
                pass

    ax.set_axisbelow(True)
    ax.grid(True)
    # Do not change legend framing here; leave legend customization to callers
