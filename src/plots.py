"""Figures and PDF exports for the width and depth notebooks."""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from .predictions import load_predictions


def plot_combined_test_error_by_width(summary):
    """Compare median and selected test errors on matching log-log axes."""
    colors = [
        "darkblue", "dodgerblue", "darkgreen", "limegreen", "darkred",
        "lightcoral", "chocolate", "orange", "indigo", "orchid",
    ]
    panels = [
        ("test_max_error_median", "Test error (median across initialisations)"),
        ("test_max_error", "Test error (selected fit)"),
    ]
    widths = sorted(summary["width"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True,
                             layout="constrained")
    for ax, (metric, title) in zip(axes, panels):
        ax.set_prop_cycle(color=colors)
        for target, group in summary.groupby("target", sort=False):
            group = group.sort_values("width")
            ax.loglog(group["width"], group[metric], label=target)
        ax.set_xticks(widths, [str(width) for width in widths])
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=12))
        ax.set(title=title, xlabel="Width of the shallow network")
        ax.grid(True, axis="both", alpha=0.25)

    axes[0].set_ylabel("Maximum absolute test error")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right center", frameon=False)
    return fig


def plot_width_study(summary, by_seed):
    """Show seed variability for every width-study target in one figure."""
    groups = summary.groupby("run_name", sort=False)
    n_columns = 4
    n_rows = (len(groups) + n_columns - 1) // n_columns
    fig = plt.figure(figsize=(24, 2.8 * n_rows + 1.4), layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=[0.3, n_rows])
    legend_ax = fig.add_subplot(grid[0])
    legend_ax.set_axis_off()
    axes = grid[1].subgridspec(n_rows, n_columns).subplots(sharex=True, squeeze=False)
    fig.get_layout_engine().set(h_pad=0.16, w_pad=0.15, hspace=0.08, wspace=0.08)
    for ax, (run_name, group) in zip(axes.flat, groups):
        _plot_width_seeds(ax, group, by_seed[by_seed["run_name"].eq(run_name)])
        ax.set_title(ax.get_title(), fontsize=19)
        ax.tick_params(axis="x", labelbottom=True, labelsize=12)
        ax.tick_params(axis="y", labelsize=15)
    for ax in list(axes.flat)[len(groups):]:
        ax.set_visible(False)

    widths = sorted(summary["width"].unique())
    axes[0, 0].set_xticks(widths, [str(width) for width in widths])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend_ax.legend(
        handles, labels, loc="center", bbox_to_anchor=(0.5, 0.6),
        ncols=3, frameon=False, fontsize=18,
    )
    fig.suptitle("Test error by width across random initialisations",
                 fontsize=25)
    fig.supxlabel("Hidden-layer width $N$", fontsize=18)
    fig.supylabel("Maximum absolute test error", fontsize=18)
    return fig


def _plot_width_seeds(ax, summary, by_seed):
    summary = summary.sort_values("width")
    widths = summary["width"]
    bands = by_seed.groupby("width")["test_max_error"].quantile(
        [0.25, 0.5, 0.75]
    ).unstack().reindex(widths)

    ax.fill_between(widths, bands[0.25], bands[0.75], color="tab:blue", alpha=0.16)
    ax.plot(widths, bands[0.5], color="tab:blue", linewidth=2, label="Median and IQR")
    ax.plot(widths, summary["test_max_error"], "--", color="tab:orange",
            linewidth=2, label="Selected seed")
    for i, (width, runs) in enumerate(by_seed.sort_values("seed").groupby("width")):
        # Spread the dots slightly on the log scale so overlapping seeds are visible.
        offsets = np.linspace(-0.1, 0.1, len(runs))
        ax.scatter(width * 2**offsets, runs["test_max_error"], s=18,
                   color="tab:blue", alpha=0.42,
                   label="Individual seeds" if i == 0 else None)

    ax.set(title=summary["target"].iloc[0], xscale="log", yscale="log")
    ax.set_xticks(widths, [str(width) for width in widths])
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def plot_bfgs_success(summary):
    """Show the fraction of seed runs that SciPy reported as successful."""
    rates = summary.pivot(index="target", columns="width", values="convergence_rate")
    rates = rates.reindex(summary["target"].drop_duplicates())

    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    heatmap = ax.pcolormesh(rates, cmap="Blues", vmin=0, vmax=1,
                          edgecolors="white", linewidth=0.75)
    for (row, column), rate in np.ndenumerate(rates.to_numpy()):
        if np.isfinite(rate):
            ax.text(column + 0.5, row + 0.5, f"{rate:.0%}",
                    ha="center", va="center",
                    color="white" if rate >= 0.65 else "black")

    ax.invert_yaxis()
    ax.set_xticks(np.arange(len(rates.columns)) + 0.5, rates.columns)
    ax.set_yticks(np.arange(len(rates.index)) + 0.5, rates.index)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set(title="BFGS success rate by width", xlabel="Network width $N$")
    fig.colorbar(heatmap, ax=ax, format=mticker.PercentFormatter(1))
    return fig


def _draw_prediction(ax, x, actual, prediction, title):
    ax.scatter(x, actual, color="black", s=7, alpha=0.4,
               label="Actual test data", rasterized=True)
    ax.plot(x, prediction, color="red", linewidth=1.5, label="Prediction")
    ax.set(title=title, xlabel="$x$", ylabel="Function value")
    ax.grid(alpha=0.25)


def plot_depth_predictions(target, architecture_labels, curves):
    """Compare fitted curves by activation (rows) and architecture (columns)."""
    fig, axes = plt.subplots(2, len(architecture_labels), figsize=(11, 6.6),
                             squeeze=False, layout="constrained")
    fig.suptitle(f"Target and fitted curves: {target}", fontsize=16)
    for panels, activation in zip(axes, ("sigmoid", "relu")):
        x, actual, predictions = curves[activation]
        label = "Sigmoid" if activation == "sigmoid" else "ReLU"
        for ax, sizes in zip(panels, architecture_labels):
            title = f"{label} · {sizes.replace('x', '×')}"
            _draw_prediction(ax, x, actual, predictions[sizes], title)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    return fig


def prediction_gallery_widths(summary, target_values):
    """Keep widths through the first fit close to all wider fits on the grid."""
    ordered = summary.sort_values("width")
    errors = ordered["test_max_error"].to_numpy()
    scale = np.ptp(target_values)
    if scale == 0:
        scale = np.max(np.abs(target_values))
    tolerance = 0.01 * scale

    for i, error in enumerate(errors[:-1]):
        # The two errors bound the distance between the fitted curves.
        if error + errors[i + 1:].max() <= tolerance:
            return ordered["width"].iloc[:i + 1].tolist()
    return ordered["width"].tolist()


def plot_width_predictions(target, x, actual, predictions, widths):
    """Show the target and selected fit at each requested width."""
    columns = min(2, len(widths))
    rows = (len(widths) + columns - 1) // columns
    size = (7, 4) if len(widths) == 1 else (5 * columns, 3 * rows)
    fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False,
                             layout="constrained")
    fig.suptitle(target)
    for ax, width in zip(axes.flat, widths):
        _draw_prediction(ax, x, actual, predictions[str(width)], f"Width {width}")
    for ax in list(axes.flat)[len(widths):]:
        ax.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    return fig


def width_prediction_figures(summary, results_dir):
    """Yield the existing width galleries and one PDF figure per tested width."""
    for run_name, rows in summary.groupby("run_name", sort=False):
        target = rows["target"].iloc[0]
        x, actual, predictions = load_predictions(
            results_dir / "predictions" / "width" / f"{run_name}.npz", rows, "width",
        )
        widths = set(prediction_gallery_widths(rows, actual))
        if run_name == "affine_constant2":
            widths.update(set(rows["width"]) & {16, 256, 512})
        yield f"width_predictions_{run_name}", plot_width_predictions(
            target, x, actual, predictions, sorted(widths),
        )
        for width in sorted(rows["width"]):
            yield f"predictions/{run_name}_prediction_width_{width:03d}", (
                plot_width_predictions(target, x, actual, predictions, [width])
            )


def depth_prediction_figures(depth, width, results_dir):
    """Yield depth comparison panels and individual fits, including the shallow baseline."""
    for run_name, rows in depth.groupby("run_name", sort=False):
        target = rows["target"].iloc[0]
        curves = {}
        for activation, group in rows.groupby("activation", sort=False):
            curves[activation] = load_predictions(
                results_dir / "predictions" / "depth" / f"{run_name}_{activation}.npz",
                group, "hidden_sizes",
            )
        name = "sin8pi" if run_name == "sinusoidal_frequency_8pi" else run_name
        yield f"depth_predictions_{name}", plot_depth_predictions(
            target, rows["hidden_sizes"].drop_duplicates(), curves,
        )

        for activation, (x, actual, predictions) in curves.items():
            label = "Sigmoid" if activation == "sigmoid" else "ReLU"
            for sizes, prediction in predictions.items():
                title = f"{label} · {sizes.replace('x', '×')}"
                fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
                fig.suptitle(target)
                _draw_prediction(ax, x, actual, prediction, title)
                ax.legend()
                yield f"predictions/{run_name}_{activation}_{sizes}", fig

        shallow = width[width["run_name"].eq(run_name)]
        x, actual, predictions = load_predictions(
            results_dir / "predictions" / "width" / f"{run_name}.npz",
            shallow, "width",
        )
        yield f"predictions/{run_name}_sigmoid_64", plot_width_predictions(
            target, x, actual, predictions, [64],
        )


def plot_sigmoidal_examples():
    """Illustrate individual sigmoid units and their superpositions."""
    x = np.linspace(-4, 4, 801)
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), layout="constrained")
    units = [a / (1 + np.exp(-(b * x + c))) for a, b, c in
             ((1, 1, 0), (1.4, 3, 3), (-1, 2, -2))]
    for unit in units:
        axes[0].plot(x, unit)
    axes[1].plot(x, units[0] + units[1])
    axes[1].plot(x, units[1] + units[2])
    for ax, title in zip(axes, ("Individual units", "Superpositions")):
        ax.set(title=title, xlabel="$x$")
        ax.grid(alpha=0.25)
    return fig


def save_study_figure(fig, path):
    """Export a figure as a PDF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight",
                    metadata={"CreationDate": None, "ModDate": None})
