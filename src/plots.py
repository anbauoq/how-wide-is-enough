"""Plots for test performance and model behavior across hidden-layer widths."""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from .model import predict

def _fit_label(key, fit):
    """Return 'Width 32' for one hidden layer, else 'Depth 2 (16x16)'."""
    sizes = tuple(fit.get("hidden_sizes", (key,)))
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
    if any(not isinstance(width, (int, np.integer)) or width < 1 for width in selected):
        raise ValueError("widths_to_plot must contain positive integers")
    if len(set(selected)) != len(selected):
        raise ValueError("widths_to_plot must not contain duplicates")
    missing = set(selected) - available
    if missing:
        raise ValueError(f"no fitted results are available for widths: {sorted(missing)}")
    return tuple(sorted(selected))


def _fit_key_sort_key(key):
    return (1, key) if isinstance(key, tuple) else (0, key)


def _choose_fit_keys(available_keys, keys_to_plot):
    available = set(available_keys)
    if keys_to_plot is None:
        selected = tuple(sorted(available, key=_fit_key_sort_key))
    else:
        selected = tuple(keys_to_plot)
    if not selected:
        raise ValueError("at least one fitted model must be available to plot")
    if any(
        not (
            isinstance(key, (int, np.integer))
            and not isinstance(key, (bool, np.bool_))
            and key >= 1
        )
        and not (
            isinstance(key, tuple)
            and key
            and all(
                isinstance(size, (int, np.integer))
                and not isinstance(size, (bool, np.bool_))
                and size >= 1
                for size in key
            )
        )
        for key in selected
    ):
        raise ValueError("model keys must be positive widths or architecture tuples")
    if len(set(selected)) != len(selected):
        raise ValueError("model keys to plot must not contain duplicates")
    missing = set(selected) - available
    if missing:
        raise ValueError(
            f"no fitted results are available for model keys: "
            f"{sorted(missing, key=repr)}"
        )
    return tuple(sorted(selected, key=_fit_key_sort_key))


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
                             annotate_points=True):
    """Plot test maximum absolute error against width for selected networks.

    results is the DataFrame created in the experiment notebook. log_scale
    applies to both axes. Use test errors for reporting, not model selection.
    """
    required = {"model", "width", "test_max_error"}
    if not required.issubset(results.columns):
        raise ValueError("results must contain model, width, and test_max_error")
    network_rows = results[results["model"] == "sigmoid network"]
    if network_rows.empty:
        raise ValueError("results contains no sigmoid-network rows")

    widths = tuple(int(width) for width in network_rows["width"])
    errors = np.asarray(network_rows["test_max_error"], dtype=float)
    if len(set(widths)) != len(widths):
        raise ValueError("results must contain one sigmoid-network row per width")
    if not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("test errors must be finite and nonnegative")
    selected = _choose_widths(widths, widths_to_plot)
    error_by_width = dict(zip(widths, errors))
    plotted_errors = np.asarray([error_by_width[width] for width in selected])
    if log_scale and any(error <= 0 for error in plotted_errors):
        raise ValueError("log scale requires positive test errors")

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.plot(selected, plotted_errors, marker="o", linewidth=1.5)
    if log_scale:
        ax.set_xscale("log")
        ax.set_yscale("log")
    if len(selected) <= 16:
        ax.set_xticks(selected)
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        if annotate_points:
            for x_value, y_value in zip(selected, plotted_errors):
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
    errors = np.asarray(results["test_max_error"], dtype=float)
    if not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("test errors must be finite and nonnegative")
    if log_scale and (errors <= 0).any():
        raise ValueError("log scale requires positive test errors")

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for total, group in results.groupby("total_neurons"):
        group = group.sort_values("depth")
        ax.plot(group["depth"], group["test_max_error"], marker="o",
                linewidth=1.5, label=f"{total} neurons")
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


def plot_predictions_vs_actual(fitted_models, x_test, y_test, widths_to_plot=None,
                               title="Predictions and actual test data"):
    """Overlay selected model predictions and actual test values against x."""
    x, actual, order = _test_arrays(x_test, y_test)
    widths = _choose_fit_keys(fitted_models, widths_to_plot)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.scatter(x[order], actual[order], color="black", s=10, alpha=0.45,
               label="Actual test data")
    if len(widths) == 1:
        color_by_width = {widths[0]: "red"}
    else:
        available_widths = sorted(fitted_models, key=_fit_key_sort_key)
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
        ax.plot(x[order], prediction[order], color=color_by_width[width], linewidth=1.5,
                label=_fit_label(width, fitted_models[width]))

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
    widths = _choose_fit_keys(fitted_models, widths_to_plot)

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
        ax.plot(x[order], residual[order], color=f"C{idx}", linewidth=1.5,
                label=f"{label} (MSE={mse:.2e})")
    for idx, label, residual, _ in zoom_residuals:
        zoom_ax.plot(x[order], residual[order], color=f"C{idx}", linewidth=1.5,
                     label=label) 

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
    widths = _choose_fit_keys(fitted_models, widths_to_plot)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for idx, width in enumerate(widths):
        history = np.asarray(
            fitted_models[width]["training_mse_history"], dtype=float
        )
        if history.size == 0 or not np.isfinite(history).all():
            raise ValueError(f"training MSE history for width {width} must be nonempty and finite")
        iterations = np.arange(1, history.size)
        ax.plot(iterations, history[1:], color=f"C{idx}",
                linewidth=1.5, label=_fit_label(width, fitted_models[width]))

    ax.set_xscale("log")
    ax.set(title=title, xlabel="BFGS iteration", ylabel="Training MSE")
    ax.grid(alpha=0.3)
    ax.legend()
    return fig
