"""Export the Blancmange curve illustration on its own."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.functions import blanc_manger
from src.plots import save_study_figure


def plot_blancmange_zoom():
    """Show the Takagi curve on the study interval and a smaller window."""
    fig, axes = plt.subplots(2, 1, figsize=(4.5, 3.8), layout="constrained")
    for ax, (left, right) in zip(axes, [(-1, 1), (0.30, 0.40)]):
        x = np.linspace(left, right, 4097)
        ax.plot(x, blanc_manger(x), color="tab:blue", linewidth=1.3)
        ax.set_xlim(left, right)

    axes[0].set_xticks([-1, -0.5, 0, 0.5, 1])
    axes[0].set_yticks([0, 0.25, 0.50])
    zoom_ticks = np.linspace(0.30, 0.40, 6)
    axes[1].set_xticks(zoom_ticks, [f"{tick:.2f}" for tick in zoom_ticks])
    axes[1].set_yticks([0.64, 0.66])
    axes[1].set_xlabel("$x$")
    fig.supylabel(r"$\mathrm{Bl}(x)$")
    return fig


def main(results_dir=ROOT / "results"):
    figure = plot_blancmange_zoom()
    save_study_figure(figure, results_dir / "figures" / "blancmange_zoom")
    plt.close(figure)


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
