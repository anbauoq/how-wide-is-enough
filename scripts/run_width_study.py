"""Run the shallow-network width experiments and save their results."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.experiment import (
    evaluate_widths,
    find_minimum_width_from_results,
    generate_data,
)
from src.functions import (
    absolute,
    affine,
    blanc_manger,
    exponential,
    polynomial,
    sinusoidal,
)
from src.predictions import save_predictions


WIDTHS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
SEEDS = range(21, 31)
MAX_ITERATIONS = 5000
TOLERANCE_GRAD = 1e-8
N_TRAIN = 1000
N_TEST = 10000
LOW, HIGH = -1.0, 1.0
ACTIVATION = "sigmoid"
INITIALIZATION = "normal"

TARGETS = [
    {
        "run_name": "affine_2x_plus1",
        "target_name": "2x+1",
        "function": affine,
        "params": {"slope": 2.0, "intercept": 1.0},
    },
    {
        "run_name": "affine_constant2",
        "target_name": "2",
        "function": affine,
        "params": {"slope": 0.0, "intercept": 2.0},
    },
    {
        "run_name": "polynomial_2x2_minus1",
        "target_name": "2x^2-1",
        "function": polynomial,
        "params": {"cubic": 0.0, "quadratic": 2.0, "linear": 0.0, "constant": -1.0},
    },
    {
        "run_name": "polynomial_x3_minus_x",
        "target_name": "x^3-x",
        "function": polynomial,
        "params": {"cubic": 1.0, "quadratic": 0.0, "linear": -1.0, "constant": 0.0},
    },
    {
        "run_name": "exponential_rate1",
        "target_name": "exp(x)",
        "function": exponential,
        "params": {"amplitude": 1.0, "rate": 1.0, "offset": 0.0},
    },
    {
        "run_name": "exponential_rate5",
        "target_name": "exp(5x)",
        "function": exponential,
        "params": {"amplitude": 1.0, "rate": 5.0, "offset": 0.0},
    },
    {
        "run_name": "sinusoidal_frequency_pi",
        "target_name": "sin(πx)",
        "function": sinusoidal,
        "params": {"amplitude": 1.0, "frequency": np.pi, "phase": 0.0, "offset": 0.0},
    },
    {
        "run_name": "sinusoidal_frequency_8pi",
        "target_name": "sin(8πx)",
        "function": sinusoidal,
        "params": {
            "amplitude": 1.0,
            "frequency": 8 * np.pi,
            "phase": 0.0,
            "offset": 0.0,
        },
    },
    {
        "run_name": "absolute_value",
        "target_name": "|x|",
        "function": absolute,
        "params": {"slope": 1.0, "offset": 0.0},
    },
    {
        "run_name": "blancmange",
        "target_name": "Blancmange",
        "function": blanc_manger,
        "params": {},
    },
]


def main(results_dir=PROJECT_ROOT / "results"):
    summaries = []
    seed_tables = []
    parameter_rows = []

    for config in TARGETS:
        print(f"Width study: {config['run_name']}", flush=True)
        data = generate_data(
            config["function"],
            n_train=N_TRAIN,
            n_test=N_TEST,
            low=LOW,
            high=HIGH,
            target_params=config["params"],
        )
        x_train, y_train = data["train"]
        x_test, y_test = data["test"]
        summary, seed_table, fits = evaluate_widths(
            x_train,
            y_train,
            x_test,
            y_test,
            widths=WIDTHS,
            target_name=config["target_name"],
            run_name=config["run_name"],
            seeds=SEEDS,
            max_iterations=MAX_ITERATIONS,
            tolerance_grad=TOLERANCE_GRAD,
            activation=ACTIVATION,
            initialization=INITIALIZATION,
        )

        for table in (summary, seed_table):
            table["target_params"] = json.dumps(config["params"], sort_keys=True)
            table["n_train"] = N_TRAIN
            table["n_test"] = N_TEST
            table["input_low"] = LOW
            table["input_high"] = HIGH
            table["max_iterations"] = MAX_ITERATIONS
            table["tolerance_grad"] = TOLERANCE_GRAD

        for width, fit in fits.items():
            for index, value in enumerate(fit["parameters"]):
                parameter_rows.append({
                    "run_name": config["run_name"],
                    "width": width,
                    "seed": fit["seed"],
                    "parameter_index": index,
                    "parameter_value": value,
                })

        save_predictions(
            results_dir / "predictions" / "width" / f"{config['run_name']}.npz",
            summary, "width", fits, x_test, y_test,
        )
        summaries.append(summary)
        seed_tables.append(seed_table)

    output_dir = results_dir / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(output_dir / "width_summary.csv", index=False)
    minimum_widths = []
    for target, rows in summary.groupby("target", sort=False):
        result = {"target": target}
        for power in range(1, 7):
            epsilon = 10.0 ** -power
            width = find_minimum_width_from_results(rows, epsilon)
            result[f"epsilon={epsilon:g}"] = width if width is not None else "Not reached"
        minimum_widths.append(result)
    pd.DataFrame(minimum_widths).to_csv(output_dir / "minimum_tested_width.csv", index=False)
    pd.concat(seed_tables, ignore_index=True).to_csv(
        output_dir / "width_by_seed.csv", index=False
    )
    pd.DataFrame(parameter_rows).to_csv(output_dir / "width_parameters.csv", index=False)
    print(f"Saved width results to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    main(parser.parse_args().output_dir)
