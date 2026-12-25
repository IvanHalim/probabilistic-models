"""Matplotlib defaults shared between the notebooks and benchmark report."""

import matplotlib.pyplot as plt

BLUE = "#2460a4"
TEAL = "#00796a"
ORANGE = "#c04a2a"
GOLD = "#a46c09"
VIOLET = "#7657ac"
INK = "#192f47"


def style():
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.prop_cycle": plt.cycler(color=[BLUE, TEAL, ORANGE, VIOLET, GOLD]),
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.titlepad": 11,
            "axes.edgecolor": "#bfccd6",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": "#44576a",
            "ytick.color": "#44576a",
            "grid.color": "#dce5ed",
            "axes.axisbelow": True,
            "legend.frameon": False,
            "font.size": 10,
            "image.interpolation": "nearest",
        }
    )


def tiles(panels, *, cmap="Blues", vmin=0.0, vmax=1.0, width=10):
    fig, axes = plt.subplots(
        1, len(panels), figsize=(width, 3.0), layout="constrained", squeeze=False
    )
    for ax, (title, values) in zip(axes[0], panels.items(), strict=True):
        ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set(xticks=[], yticks=[], title=title)
        for spine in ax.spines.values():
            spine.set_visible(False)
    return fig
