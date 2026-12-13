"""Run the Adam experiments and save their results."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.experiment import evaluate_model, generate_data
from src.functions import (
    absolute,
    affine,
    blanc_manger,
    exponential,
    polynomial,
    sinusoidal,
)
from src.training import train_model_adam


SEEDS = range(21, 31)
WIDTH = 16
ACTIVATION = "sigmoid"
INITIALIZATION = "normal"
LEARNING_RATE = 0.01
EPOCHS = 2000
N_TRAIN = 1000
N_TEST = 10000
LOW, HIGH = -1.0, 1.0

TARGETS = [
    {
        "run_name": "affine_constant2",
        "target": "2",
        "function": affine,
        "params": {"slope": 0.0, "intercept": 2.0},
    },
    {
        "run_name": "affine_2x_plus1",
        "target": "2x+1",
        "function": affine,
        "params": {"slope": 2.0, "intercept": 1.0},
    },
    {
        "run_name": "exponential_rate1",
        "target": "exp(x)",
        "function": exponential,
        "params": {"amplitude": 1.0, "rate": 1.0, "offset": 0.0},
    },
    {
        "run_name": "exponential_rate5",
        "target": "exp(5x)",
        "function": exponential,
        "params": {"amplitude": 1.0, "rate": 5.0, "offset": 0.0},
    },
    {
        "run_name": "polynomial_x3_minus_x",
        "target": "x³−x",
        "function": polynomial,
        "params": {"cubic": 1.0, "linear": -1.0},
    },
    {
        "run_name": "polynomial_2x2_minus1",
        "target": "2x²−1",
        "function": polynomial,
        "params": {
            "cubic": 0.0,
            "quadratic": 2.0,
            "linear": 0.0,
            "constant": -1.0,
        },
    },
    {
        "run_name": "sinusoidal_frequency_pi",
        "target": "sin(πx)",
        "function": sinusoidal,
        "params": {
            "amplitude": 1.0,
            "frequency": np.pi,
            "phase": 0.0,
            "offset": 0.0,
        },
    },
    {
        "run_name": "sinusoidal_frequency_8pi",
        "target": "sin(8πx)",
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
        "target": "|x|",
        "function": absolute,
        "params": {"slope": 1.0, "offset": 0.0},
    },
    {
        "run_name": "blancmange",
        "target": "Blancmange",
        "function": blanc_manger,
        "params": {},
    },
]

EXTENDED_SETTINGS = {
    "exponential_rate5": [(0.01, 10000), (0.05, 10000)],
    "sinusoidal_frequency_8pi": [(0.01, 10000), (0.05, 10000)],
}


def main(results_dir=PROJECT_ROOT / "results"):
    result_rows = []
    history_rows = []

    for config in TARGETS:
        print(f"Adam study: {config['run_name']}", flush=True)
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
        settings = [(LEARNING_RATE, EPOCHS, "main")]
        settings.extend(
            (rate, epochs, "extended")
            for rate, epochs in EXTENDED_SETTINGS.get(config["run_name"], [])
        )

        for learning_rate, epochs, study in settings:
            fits = train_model_adam(
                x_train,
                y_train,
                hidden_sizes=(WIDTH,),
                seeds=SEEDS,
                learning_rate=learning_rate,
                epochs=epochs,
                activation=ACTIVATION,
                initialization=INITIALIZATION,
            )

            for fit in fits:
                result_rows.append({
                    "study": study,
                    "run_name": config["run_name"],
                    "target": config["target"],
                    "target_params": json.dumps(config["params"], sort_keys=True),
                    "width": WIDTH,
                    "activation": ACTIVATION,
                    "initialization": INITIALIZATION,
                    "seed": fit["seed"],
                    "learning_rate": learning_rate,
                    "epochs": epochs,
                    "n_train": N_TRAIN,
                    "n_test": N_TEST,
                    "input_low": LOW,
                    "input_high": HIGH,
                    "train_mse": fit["final_train_mse"],
                    "test_max_error": evaluate_model(
                        fit["parameters"], x_test, y_test,
                        hidden_sizes=(WIDTH,),
                    ),
                    "gradient_norm": fit["gradient_norm"],
                })
                for epoch, train_mse in enumerate(fit["training_mse_history"]):
                    history_rows.append({
                        "study": study,
                        "run_name": config["run_name"],
                        "target": config["target"],
                        "seed": fit["seed"],
                        "learning_rate": learning_rate,
                        "epochs": epochs,
                        "epoch": epoch,
                        "train_mse": train_mse,
                    })

    output_dir = results_dir / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result_rows).to_csv(
        output_dir / "adam_by_seed.csv", index=False
    )
    pd.DataFrame(history_rows).to_csv(
        output_dir / "adam_training_history.csv", index=False
    )
    print(f"Saved Adam results to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    main(parser.parse_args().output_dir)
