"""Plots for test performance and model behavior across hidden-layer widths."""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from .model import predict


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


def plot_test_error_by_depth_for_targets(
    sigmoid_results,
    relu_results,
    log_scale=True,
):
    """Plot test error by depth for each target and activation.

    Each input contains the depth results for one activation, combined across
    target functions. ReLU results must use normal initialization so the
    activation comparison uses the same initialization method.

    Returns a dictionary containing the Sigmoid and ReLU figures.
    """
    results_by_activation = {
        "sigmoid": sigmoid_results.copy(),
        "relu": relu_results.copy(),
    }
    required = {"target", "total_neurons", "depth", "test_max_error"}
    targets_by_activation = {}
    neuron_budgets = set()

    for activation, results in results_by_activation.items():
        if not required.issubset(results.columns):
            raise ValueError(
                "results must contain target, total_neurons, depth, "
                "and test_max_error"
            )
        if results.empty:
            raise ValueError(f"{activation} results are empty")

        results["target"] = (
            results["target"]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+function$", "", case=False, regex=True)
            .str.lower()
        )
        if results["target"].eq("").any():
            raise ValueError("target names must not be empty")

        depths = results["depth"]
        if not np.isfinite(np.asarray(depths, dtype=float)).all():
            raise ValueError("depths must be finite positive integers")
        if (depths < 1).any() or (depths % 1 != 0).any():
            raise ValueError("depths must be finite positive integers")
        if results.duplicated(["target", "depth"]).any():
            raise ValueError(
                f"{activation} results must have one row per target and depth"
            )

        budgets = set(results["total_neurons"].unique())
        if len(budgets) != 1:
            raise ValueError("use one total_neurons value for all results")
        neuron_budgets.update(budgets)

        if "initialization" in results:
            initializations = set(
                results["initialization"].dropna().astype(str).str.lower()
            )
            if initializations and initializations != {"normal"}:
                raise ValueError(
                    f"{activation} results must use normal initialization"
                )

        errors = np.asarray(results["test_max_error"], dtype=float)
        if not np.isfinite(errors).all() or (errors < 0).any():
            raise ValueError("test errors must be finite and nonnegative")
        if log_scale and (errors == 0).any():
            raise ValueError("log scale requires positive test errors")

        targets_by_activation[activation] = set(results["target"])

    if len(neuron_budgets) != 1:
        raise ValueError("Sigmoid and ReLU results must use the same neuron budget")
    if targets_by_activation["sigmoid"] != targets_by_activation["relu"]:
        raise ValueError("Sigmoid and ReLU results must contain the same targets")

    targets = sorted(targets_by_activation["sigmoid"])
    colors = {
        target: plt.get_cmap("tab10")(index % 10)
        for index, target in enumerate(targets)
    }
    figures = {}

    for activation, results in results_by_activation.items():
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for target in targets:
            group = results[results["target"] == target].sort_values("depth")
            ax.plot(
                group["depth"],
                group["test_max_error"],
                marker="o",
                linewidth=1.5,
                color=colors[target],
                label=target,
            )

        if log_scale:
            ax.set_yscale("log")
        ax.set_xticks(sorted(results["depth"].unique()))
        ax.set(
            title=f"Test maximum error by depth ({activation.capitalize()})",
            xlabel="Depth (hidden layers)",
            ylabel="Test maximum absolute error",
        )
        ax.grid(True, alpha=0.3)
        ax.legend(title="Target function")
        figures[activation] = fig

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
