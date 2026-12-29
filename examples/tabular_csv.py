"""Tune LightGBM on independent numeric rows, with diabetes as an offline demo."""

import argparse
from pathlib import Path

import optuna
import pandas as pd
from sklearn.datasets import load_diabetes

from hpo_lab import DatasetBundle, ExperimentConfig, run_search, split_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Local CSV of independent numeric rows")
    parser.add_argument("--target", help="Regression target column in the CSV")
    parser.add_argument("--metric", choices=("MSE", "MAE"), default="MSE")
    args = parser.parse_args()
    if (args.csv is None) != (args.target is None):
        parser.error("Provide --csv and --target together, or omit both for diabetes.")

    try:
        if args.csv is None:
            frame = load_diabetes(as_frame=True).frame
            target, name = "target", "Diabetes regression"
        else:
            frame = pd.read_csv(args.csv)
            target, name = args.target, "CSV regression"
        dataset = DatasetBundle.from_frame(
            frame, target=target, metric=args.metric, name=name
        )
        config = ExperimentConfig.for_mode("smoke")
        seed = config.seeds[0]
        split = split_dataset(dataset, seed=seed)
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        # Fix the method up front. run_search selects by CV, refits, then scores once.
        run = run_search("TPE", dataset, split, config, seed=seed)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    print(f"{dataset.name} | TPE | {config.n_trials} trials | seed {seed}")
    print(f"CV-selected candidate: {run.best_params}")
    print(f"{config.cv_folds}-fold CV {dataset.metric_name}: {run.best_cv_loss:.4f}")
    print(f"Refit on {len(split.train_X)} training rows.")
    print(f"Holdout {dataset.metric_name}: {run.holdout_metric:.4f}")


if __name__ == "__main__":
    main()
