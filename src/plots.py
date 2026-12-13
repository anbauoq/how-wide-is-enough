"""Plots for test performance and model behavior across hidden-layer widths."""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D

from .functions import blanc_manger
from .model import predict
from .predictions import load_predictions


def _fit_label(key, fit):
    """Describe a fitted network by its width or depth and layer sizes."""
    sizes = tuple(fit.get("hidden_sizes", (key,)))
    if "depth" in fit:
        return f"Depth {fit['depth']} ({'x'.join(str(s) for s in sizes)})"
    if len(sizes) == 1:
        return f"Width {sizes[0]}"
    return f"Depth {len(sizes)} ({'x'.join(str(s) for s in sizes)})"


def _predict_fit(fit, x):
    """Predict using the architecture and activation stored with a fitted model."""
    return predict(
        fit["parameters"],
        x,
        hidden_sizes=fit.get("hidden_sizes"),
        activation=fit.get("activation", "sigmoid"),
    )


def _choose_widths(available_widths, widths_to_plot):
    available = set(available_widths)
    if widths_to_plot is None:
        selected = tuple(sorted(available))
    else:
        selected = tuple(widths_to_plot)
    if not selected:
        raise ValueError("at least one width must be available to plot")
    if any(
        not isinstance(width, (int, np.integer)) or width < 1
        for width in selected
    ):
        raise ValueError("widths_to_plot must contain positive integers")
    if len(set(selected)) != len(selected):
        raise ValueError("widths_to_plot must not contain duplicates")
    missing = set(selected) - available
    if missing:
        raise ValueError(
            f"no fitted results are available for widths: {sorted(missing)}"
        )
    return tuple(sorted(selected))


def _test_arrays(x_test, y_test):
    x = np.asarray(x_test, dtype=float).ravel()
    y = np.asarray(y_test, dtype=float).ravel()
    if x.size == 0 or x.shape != y.shape:
        raise ValueError("x_test and y_test must have matching, nonempty shapes")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("test values must be finite")
    return x, y, np.argsort(x)


def plot_test_error_by_width(results, widths_to_plot=None, log_scale=True,
                             title="Test maximum error by hidden-layer width",
                             annotate_points=True, activation=None):
    """Plot test maximum absolute error against width for selected networks.

    If results contains more than one activation, plot one line per activation
    unless ``activation`` selects a single one. Older result tables without an
    activation column are interpreted using their model labels.
    """
    required = {"width", "test_max_error"}
    if not required.issubset(results.columns):
        raise ValueError("results must contain width and test_max_error")

    network_rows = results.copy()
    if "activation" in network_rows:
        if network_rows["activation"].isna().any():
            raise ValueError("activation values must not be missing")
        network_rows["activation"] = (
            network_rows["activation"].astype(str).str.lower()
        )
    elif "model" in network_rows:
        network_rows["activation"] = (
            network_rows["model"].astype(str).str.lower()
            .str.replace(" network", "", regex=False)
        )
    else:
        raise ValueError("results must contain activation or model metadata")

    for column in ("target", "initialization"):
        if (
            column in network_rows
            and network_rows[column].nunique(dropna=False) > 1
        ):
            raise ValueError(
                f"plot one {column} at a time; activations may be compared"
            )
    if "run_name" in network_rows:
        runs_per_activation = network_rows.groupby("activation")[
            "run_name"
        ].nunique(dropna=False)
        if (runs_per_activation > 1).any():
            raise ValueError("plot one run per activation at a time")

    valid_activations = {"sigmoid", "relu"}
    network_rows = network_rows[
        network_rows["activation"].isin(valid_activations)
    ]
    if network_rows.empty:
        raise ValueError("results contains no recognized neural-network rows")

    if activation is not None:
        activation = str(activation).lower()
        if activation not in valid_activations:
            raise ValueError("activation must be 'sigmoid' or 'relu'")
        network_rows = network_rows[network_rows["activation"] == activation]
        if network_rows.empty:
            raise ValueError(f"results contains no {activation} rows")

    activation_groups = list(network_rows.groupby("activation", sort=True))
    available_widths = tuple(
        sorted(network_rows["width"].astype(int).unique())
    )
    selected = _choose_widths(available_widths, widths_to_plot)

    plotted_groups = []
    for activation_name, group in activation_groups:
        group = group[group["width"].isin(selected)]
        widths = tuple(int(width) for width in group["width"])
        errors = np.asarray(group["test_max_error"], dtype=float)
        if len(set(widths)) != len(widths):
            raise ValueError(
                f"results must contain one {activation_name} row per width"
            )
        if not np.isfinite(errors).all() or (errors < 0).any():
            raise ValueError("test errors must be finite and nonnegative")
        order = np.argsort(widths)
        widths = tuple(widths[index] for index in order)
        errors = errors[order]
        plotted_groups.append((activation_name, widths, errors))

    if log_scale and any(
        error <= 0
        for _, _, errors in plotted_groups
        for error in errors
    ):
        raise ValueError("log scale requires positive test errors")

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for activation_name, widths, errors in plotted_groups:
        ax.plot(
            widths,
            errors,
            marker="o",
            linewidth=1.5,
            label=f"{activation_name.capitalize()} network",
        )
    if log_scale:
        ax.set_xscale("log")
        ax.set_yscale("log")
    if len(selected) <= 16:
        ax.set_xticks(selected)
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        if annotate_points and len(plotted_groups) == 1:
            _, widths, errors = plotted_groups[0]
            for x_value, y_value in zip(widths, errors):
                ax.annotate(
                    f"{y_value:.2e}",
                    (x_value, y_value),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    fontsize=8,
                )
    ax.set(title=title, xlabel="Hidden neurons (N)",
           ylabel="Test maximum absolute error")
    ax.minorticks_off()
    ax.grid(True, which="both" if log_scale else "major", alpha=0.3)
    if len(plotted_groups) > 1:
        ax.legend()
    return fig


def plot_test_error_by_depth(results, log_scale=True,
                             title="Test maximum error by depth"):
    """Plot test max error against depth, one line per neuron budget."""
    required = {"total_neurons", "depth", "test_max_error"}
    if not required.issubset(results.columns):
        raise ValueError(
            "results must contain total_neurons, depth, and test_max_error"
        )
    if results.empty:
        raise ValueError("results is empty")
    for column in ("target", "run_name", "activation", "initialization"):
        if column in results and results[column].nunique(dropna=False) > 1:
            raise ValueError(f"plot one {column} at a time")
    if (
        "activation" not in results
        and "model" in results
        and results["model"].nunique(dropna=False) > 1
    ):
        raise ValueError("plot one model at a time")
    errors = np.asarray(results["test_max_error"], dtype=float)
    if not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("test errors must be finite and nonnegative")
    if log_scale and (errors <= 0).any():
        raise ValueError("log scale requires positive test errors")

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for total, group in results.groupby("total_neurons"):
        group = group.sort_values("depth")
        ax.plot(
            group["depth"],
            group["test_max_error"],
            marker="o",
            linewidth=1.5,
            label=f"{total} neurons",
        )
        for d, e in zip(group["depth"], group["test_max_error"]):
            ax.annotate(f"{e:.2e}", (d, e), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xticks(sorted(results["depth"].unique()))
    if log_scale:
        ax.set_yscale("log")
    ax.set(title=title, xlabel="Depth (hidden layers)",
           ylabel="Test maximum absolute error")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return fig


def plot_test_error_by_architecture_for_targets(
    sigmoid_results, relu_results, log_scale=True,
):
    """Plot selected and, when available, median test error by depth."""
    runs = {"Sigmoid": sigmoid_results, "ReLU": relu_results}
    required = {"target", "hidden_sizes", "depth", "test_max_error"}
    for results in runs.values():
        if results.empty or not required.issubset(results.columns):
            raise ValueError("Both activations need target, architecture, depth, and error.")
        if results.duplicated(["target", "depth"]).any():
            raise ValueError("Expected one architecture per target at each depth.")
        if results.groupby("depth")["hidden_sizes"].nunique().gt(1).any():
            raise ValueError("All targets must share the architecture at each depth.")
        error_columns = ["test_max_error"]
        if "test_max_error_median" in results:
            error_columns.append("test_max_error_median")
        errors = results[error_columns].to_numpy(dtype=float)
        if not np.isfinite(errors).all() or (errors < 0).any():
            raise ValueError("Test errors must be finite and nonnegative.")
        if log_scale and (errors == 0).any():
            raise ValueError("A log scale requires positive test errors.")

    targets = sorted(sigmoid_results["target"].unique())
    if set(targets) != set(relu_results["target"]):
        raise ValueError("Both activations must have the same targets.")

    colors = dict(zip(targets, plt.get_cmap("tab10").colors))
    figures = {}
    for activation, results in runs.items():
        fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
        for target, group in results.groupby("target"):
            group = group.sort_values("depth")
            ax.plot(group["depth"], group["test_max_error"], "o-",
                    color=colors[target], label=target)
            if "test_max_error_median" in group:
                ax.plot(group["depth"], group["test_max_error_median"], "s--",
                        color=colors[target], markersize=4)

        ticks = results[["depth", "hidden_sizes"]].drop_duplicates().sort_values("depth")
        labels = [f"{L} ({str(sizes).replace('x', '×')})"
                  for L, sizes in ticks.itertuples(index=False)]
        if log_scale:
            ax.set(xscale="log", yscale="log")
            ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xticks(ticks["depth"], labels)
        ax.set(title=activation, xlabel="Depth $L$ (hidden-layer sizes)",
               ylabel="Maximum absolute test error")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="best")
        if "test_max_error_median" in results:
            fig.legend(handles=[
                Line2D([], [], color="0.25", marker="o", label="Selected fit"),
                Line2D([], [], color="0.25", marker="s", linestyle="--",
                       label="Median across seeds"),
            ], loc="outside lower center", ncols=2, frameon=False)
        figures[activation.lower()] = fig

    axes = [fig.axes[0] for fig in figures.values()]
    low = min(ax.get_ylim()[0] for ax in axes)
    high = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(low, high)
    return figures


def plot_predictions_vs_actual(fitted_models, x_test, y_test, widths_to_plot=None,
                               title="Predictions and actual test data"):
    """Overlay selected model predictions and actual test values against x."""
    x, actual, order = _test_arrays(x_test, y_test)
    widths = _choose_widths(fitted_models, widths_to_plot)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.scatter(x[order], actual[order], color="black", s=10, alpha=0.45,
               label="Actual test data")
    if len(widths) == 1:
        color_by_width = {widths[0]: "red"}
    else:
        available_widths = sorted(fitted_models)
        palette = plt.get_cmap(
            "tab10" if len(available_widths) <= 10 else "tab20"
        ).colors
        color_by_width = {
            width: palette[index % len(palette)]
            for index, width in enumerate(available_widths)
        }
    for width in widths:
        prediction = _predict_fit(fitted_models[width], x)
        if not np.isfinite(prediction).all():
            raise ValueError(f"predictions for width {width} must be finite")
        ax.plot(
            x[order],
            prediction[order],
            color=color_by_width[width],
            linewidth=1.5,
            label=_fit_label(width, fitted_models[width]),
        )

    ax.set(title=title, xlabel="x", ylabel="Function value")
    ax.grid(alpha=0.3)
    ax.legend()
    return fig


def plot_signed_residuals(fitted_models, x_test, y_test, widths_to_plot=None,
                          title="Signed residuals: prediction - actual"):
    """Plot selected models' prediction-minus-actual residuals against x.

    The legend reports each width's mean squared residual over the test data.
    """
    x, actual, order = _test_arrays(x_test, y_test)
    widths = _choose_widths(fitted_models, widths_to_plot)

    fig, (ax, zoom_ax) = plt.subplots(
        2, 1, figsize=(8, 7), sharex=True,
        gridspec_kw={"height_ratios": [2, 1]}, layout="constrained",
    )
    residuals = []
    for idx, width in enumerate(widths):
        prediction = _predict_fit(fitted_models[width], x)
        if not np.isfinite(prediction).all():
            raise ValueError(f"predictions for width {width} must be finite")
        residual = prediction - actual
        mse = np.mean(residual ** 2)
        label = _fit_label(width, fitted_models[width])
        residuals.append((idx, label, residual, mse))

    largest = max(residuals, key=lambda item: np.max(np.abs(item[2])))
    zoom_residuals = [item for item in residuals if item is not largest]
    if not zoom_residuals:
        zoom_residuals = residuals

    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    zoom_ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    for idx, label, residual, mse in residuals:
        ax.plot(
            x[order], residual[order], color=f"C{idx}", linewidth=1.5,
            label=f"{label} (MSE={mse:.2e})",
        )
    for idx, label, residual, _ in zoom_residuals:
        zoom_ax.plot(
            x[order], residual[order], color=f"C{idx}", linewidth=1.5,
            label=label,
        )

    ax.set(title=title, ylabel="Residual")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    zoom_limit = max(np.max(np.abs(item[2])) for item in zoom_residuals)
    zoom_limit = max(zoom_limit * 1.1, np.finfo(float).eps)
    zoom_ax.set_ylim(-zoom_limit, zoom_limit)
    if len(residuals) > 1:
        zoom_ax.set_title(
            f"Near-zero residuals (zoom; {largest[1]} omitted)"
        )
    else:
        zoom_ax.set_title("Near-zero residuals (zoom)")
    zoom_ax.set(xlabel="x", ylabel="Residual")
    zoom_ax.grid(True, linestyle="--", alpha=0.4)
    return fig


def plot_training_mse_convergence(fitted_models, widths_to_plot=None,
                                  title="Training MSE over BFGS iterations"):
    """Plot selected fits' training MSE after BFGS updates on a log iteration axis.

    The initial MSE is recorded at index zero and omitted because zero cannot
    be displayed on a logarithmic x-axis.
    """
    widths = _choose_widths(fitted_models, widths_to_plot)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for idx, width in enumerate(widths):
        history = np.asarray(
            fitted_models[width]["training_mse_history"], dtype=float
        )
        if history.size == 0 or not np.isfinite(history).all():
            raise ValueError(
                f"training MSE history for width {width} must be nonempty and finite"
            )
        iterations = np.arange(1, history.size)
        ax.plot(iterations, history[1:], color=f"C{idx}",
                linewidth=1.5, label=_fit_label(width, fitted_models[width]))

    ax.set_xscale("log")
    ax.set(title=title, xlabel="BFGS iteration", ylabel="Training MSE")
    ax.grid(alpha=0.3)
    ax.legend()
    return fig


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
    n_columns = 5
    n_rows = (len(groups) + n_columns - 1) // n_columns
    fig, axes = plt.subplots(
        n_rows, n_columns, figsize=(18, 2.8 * n_rows + 1.4), sharex=True,
        squeeze=False, layout="constrained",
    )
    fig.get_layout_engine().set(h_pad=0.16, w_pad=0.15, hspace=0.08, wspace=0.08)
    for ax, (run_name, group) in zip(axes.flat, groups):
        _plot_width_seeds(ax, group, by_seed[by_seed["run_name"].eq(run_name)])
        ax.set_title(ax.get_title(), fontsize=15)
        ax.tick_params(axis="x", labelbottom=True, labelsize=10)
        ax.tick_params(axis="y", labelsize=11)
    for ax in list(axes.flat)[len(groups):]:
        ax.set_visible(False)

    widths = sorted(summary["width"].unique())
    ticks = sorted(set(widths[::2]) | {widths[-1]})
    axes[0, 0].set_xticks(ticks, [str(width) for width in ticks])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center",
               bbox_to_anchor=(0.5, 0.947), ncols=3, frameon=False, fontsize=14)
    fig.suptitle("Test error by width across random initialisations",
                 fontsize=22, fontweight="bold")
    fig.supxlabel("Hidden-layer width $N$", fontsize=15)
    fig.supylabel("Maximum absolute test error", fontsize=15)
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


def plot_width_seed_variation(summary, by_seed):
    """Plot all seed runs and the selected fit for one target."""
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    _plot_width_seeds(ax, summary, by_seed)
    ax.set(xlabel="Width $N$", ylabel="Maximum absolute test error")
    fig.legend(loc="outside lower center", ncols=3, frameon=False)
    return fig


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


def plot_optimizer_comparison(results):
    """Compare final errors for the two optimizers, one dot per seed run."""
    targets = results["target"].drop_duplicates()
    positions = np.arange(len(targets))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True,
                             layout="constrained")
    for ax, metric, label in zip(
        axes, ("train_mse", "test_max_error"),
        ("Final training MSE", "Maximum absolute test error"),
    ):
        for optimizer, color, offset in (
            ("BFGS", "tab:blue", -0.15), ("Adam", "tab:orange", 0.15),
        ):
            runs = results[results["optimizer"] == optimizer]
            y = runs["target"].map(dict(zip(targets, positions))) + offset
            ax.scatter(runs[metric], y, color=color, s=12, alpha=0.55,
                       label=optimizer)
        ax.set(xscale="log", xlabel=label)
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_yticks(positions, targets)
    axes[0].invert_yaxis()
    axes[1].legend()
    return fig


def plot_adam_training_curves(history, baseline_epochs=2000):
    """Show median training MSE and the middle half of the Adam runs."""
    groups = history.groupby("target", sort=False)
    fig, axes = plt.subplots(1, len(groups), figsize=(9, 3.5), squeeze=False,
                             layout="constrained")
    for ax, (target, runs) in zip(axes.flat, groups):
        for rate, setting in runs.groupby("learning_rate"):
            bands = setting.groupby("epoch")["train_mse"].quantile(
                [0.25, 0.5, 0.75]
            ).unstack()
            line, = ax.plot(bands.index, bands[0.5], label=fr"$\eta={rate:g}$")
            ax.fill_between(bands.index, bands[0.25], bands[0.75],
                            color=line.get_color(), alpha=0.18)
        ax.axvline(baseline_epochs, color="0.5", linestyle=":", linewidth=1)
        ax.set(title=target, xlabel="Epoch", yscale="log")
        ax.grid(axis="y", alpha=0.22)
        ax.legend()
    axes[0, 0].set_ylabel("Training MSE")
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
