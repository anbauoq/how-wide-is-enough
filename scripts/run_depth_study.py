"""Run the fixed-budget depth experiments and save their results."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.experiment import evaluate_depths, generate_data
from src.functions import absolute, blanc_manger, sinusoidal


TOTAL_NEURONS = 32
DEPTHS = [2, 4, 8, 16]
SEEDS = range(21, 31)
MAX_ITERATIONS = 5000
TOLERANCE_GRAD = 1e-8
N_TRAIN = 1000
N_TEST = 10000
LOW, HIGH = -1.0, 1.0
RECORD_DIAGNOSTICS = True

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
    {"activation": "relu", "initialization": "normal"},
    {"activation": "relu", "initialization": "kaiming"},
]


def main():
    summaries = []
    seed_tables = []
    diagnostics = []

    for network_config in NETWORKS:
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
            summary, seed_table, fits_by_depth = evaluate_depths(
                x_train,
                y_train,
                x_test,
                y_test,
                total_neurons=TOTAL_NEURONS,
                depths=DEPTHS,
                target_name=target_config["target_name"],
                run_name=target_config["run_name"],
                seeds=SEEDS,
                max_iterations=MAX_ITERATIONS,
                tolerance_grad=TOLERANCE_GRAD,
                activation=network_config["activation"],
                initialization=network_config["initialization"],
                record_diagnostics=RECORD_DIAGNOSTICS,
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

            if RECORD_DIAGNOSTICS:
                for depth, fit in fits_by_depth.items():
                    gradient_history = fit["gradient_norm_history"]
                    saturation_history = fit["saturation_history"]
                    diagnostics.append({
                        "target": target_config["target_name"],
                        "target_params": json.dumps(
                            target_config["params"], sort_keys=True
                        ),
                        "run_name": target_config["run_name"],
                        "activation": network_config["activation"],
                        "initialization": network_config["initialization"],
                        "total_neurons": TOTAL_NEURONS,
                        "depth": depth,
                        "best_seed": fit["seed"],
                        "gradient_norm_start": gradient_history[0],
                        "gradient_norm_end": gradient_history[-1],
                        "saturated_fraction_start": saturation_history[0][
                            "saturated_fraction"
                        ],
                        "saturated_fraction_end": saturation_history[-1][
                            "saturated_fraction"
                        ],
                        "always_saturated_neuron_fraction_end": (
                            saturation_history[-1]["always_saturated_neurons"]
                        ),
                    })

            summaries.append(summary)
            seed_tables.append(seed_table)

    output_dir = PROJECT_ROOT / "results" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(summaries, ignore_index=True).to_csv(
        output_dir / "depth_summary.csv", index=False
    )
    pd.concat(seed_tables, ignore_index=True).to_csv(
        output_dir / "depth_by_seed.csv", index=False
    )
    if RECORD_DIAGNOSTICS:
        pd.DataFrame(diagnostics).to_csv(
            output_dir / "depth_diagnostics.csv", index=False
        )
    print(f"Saved depth results to {output_dir}")


if __name__ == "__main__":
    main()
