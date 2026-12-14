"""Shared figure style so every figure of the project looks the same."""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from src import config

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
# Fixed categorical order (colour-blind-checked palette), used for <= 8 series
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LIGHT_BLUE = "#9dc8f7"
DIVERGING = LinearSegmentedColormap.from_list("div", [ORANGE, "#efefef", BLUE])


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "axes.edgecolor": GREY, "axes.titlesize": 11, "axes.titleweight": "bold",
    })
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)


def savefig(fig, name):
    fig.savefig(config.FIGURES_DIR / name)
    print("saved", "results/figures/" + name)
