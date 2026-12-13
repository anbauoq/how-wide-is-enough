"""Run the depth experiments and save their results."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.experiment import evaluate_depths, generate_data
from src.functions import absolute, blanc_manger, sinusoidal
from src.predictions import save_predictions


ARCHITECTURES = [(12, 12), (7, 11, 7)]
SEEDS = range(21, 31)
MAX_ITERATIONS = 5000
TOLERANCE_GRAD = 1e-8
N_TRAIN = 1000
N_TEST = 10000
LOW, HIGH = -1.0, 1.0

TARGETS = [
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

NETWORKS = [
    {"activation": "sigmoid", "initialization": "normal"},
    {"activation": "relu", "initialization": "kaiming"},
]


def main(results_dir=PROJECT_ROOT / "results"):
    summaries = []
    seed_tables = []
    for target_config in TARGETS:
        data = generate_data(
            target_config["function"],
            n_train=N_TRAIN,
            n_test=N_TEST,
            low=LOW,
            high=HIGH,
            target_params=target_config["params"],
        )
        x_train, y_train = data["train"]
        x_test, y_test = data["test"]

        for network_config in NETWORKS:
            activation = network_config["activation"]
            run_name = target_config["run_name"]
            print(f"Depth study: {run_name} ({activation})", flush=True)
            summary, seed_table, fits = evaluate_depths(
                x_train,
                y_train,
                x_test,
                y_test,
                architectures=ARCHITECTURES,
                target_name=target_config["target_name"],
                run_name=target_config["run_name"],
                seeds=SEEDS,
                max_iterations=MAX_ITERATIONS,
                tolerance_grad=TOLERANCE_GRAD,
                activation=activation,
                initialization=network_config["initialization"],
            )

            for table in (summary, seed_table):
                table["target_params"] = json.dumps(
                    target_config["params"], sort_keys=True
                )
                table["n_train"] = N_TRAIN
                table["n_test"] = N_TEST
                table["input_low"] = LOW
                table["input_high"] = HIGH
                table["max_iterations"] = MAX_ITERATIONS
                table["tolerance_grad"] = TOLERANCE_GRAD

            save_predictions(
                results_dir / "predictions" / "depth" / f"{run_name}_{activation}.npz",
                summary, "hidden_sizes", fits, x_test, y_test,
            )
            summaries.append(summary)
            seed_tables.append(seed_table)

    output_dir = results_dir / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(summaries, ignore_index=True).to_csv(
        output_dir / "depth_summary.csv", index=False
    )
    pd.concat(seed_tables, ignore_index=True).to_csv(
        output_dir / "depth_by_seed.csv", index=False
    )
    print(f"Saved depth results to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    main(parser.parse_args().output_dir)
