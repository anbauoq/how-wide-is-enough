"""Save and load the selected fits evaluated on the test grid."""

import numpy as np

from .model import predict


def save_predictions(path, summary, key_column, fits, x_test, y_test):
    """Save one test grid and the prediction vector for each selected fit."""
    rows = list(summary.itertuples(index=False))
    keys = [str(getattr(row, key_column)) for row in rows]
    predictions = []
    for row in rows:
        key = getattr(row, key_column)
        if key_column == "hidden_sizes":
            key = tuple(int(size) for size in key.split("x"))
        fit = fits[key]
        predictions.append(predict(
            fit["parameters"], x_test,
            hidden_sizes=fit["hidden_sizes"], activation=fit["activation"],
        ))

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, x=x_test, actual=y_test, predictions=predictions,
        keys=keys, seeds=summary["best_seed"].to_numpy(),
    )


def load_predictions(path, summary, key_column):
    """Read the curves and check that they match the selected result rows."""
    with np.load(path, allow_pickle=False) as data:
        x, actual = data["x"], data["actual"]
        keys, seeds, predictions = data["keys"], data["seeds"], data["predictions"]

    rows = summary.assign(key=summary[key_column].astype(str)).set_index("key")
    if len(keys) != len(rows) or set(keys) != set(rows.index):
        raise ValueError(f"{path} does not match the configurations in the results table")
    rows = rows.loc[keys]
    if not np.array_equal(seeds, rows["best_seed"].to_numpy()):
        raise ValueError(f"{path} does not match the selected seeds in the results table")
    np.testing.assert_allclose(
        np.max(np.abs(predictions - actual), axis=1),
        rows["test_max_error"].to_numpy(),
        rtol=1e-10, atol=1e-14,
        err_msg=f"Test errors in {path} do not match the results table",
    )
    return x, actual, dict(zip(keys, predictions))
