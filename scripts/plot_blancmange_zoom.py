"""Export the Blancmange curve illustration on its own."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.plots import plot_blancmange_zoom, save_study_figure


def main(results_dir=ROOT / "results"):
    figure = plot_blancmange_zoom()
    save_study_figure(figure, results_dir / "figures" / "blancmange_zoom")
    plt.close(figure)


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
