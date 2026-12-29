from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import optuna
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score

from hpo_lab import (
    DatasetBundle,
    ExperimentConfig,
    load_dataset,
    run_benchmark,
    run_search,
    split_dataset,
)
from hpo_lab.data import make_model
from hpo_lab.plots import plot_convergence


def test_all_core_optimizers_share_trial_and_fit_budget(
    smoke_config: ExperimentConfig,
) -> None:
    methods = ("Grid", "Random", "TPE", "GP", "CMA-ES")
    result = run_benchmark(smoke_config, methods=methods)

    assert set(result.runs_frame["method"]) == {"Baseline", *methods}
    summary = result.summary.set_index("method")
    for run in result.runs:
        row = summary.loc[run.method]
        assert row["timing_basis"] == run.timing_basis
        assert row["requested_trees_cv_mean"] == run.requested_trees_cv
        if run.method == "Baseline":
            default = make_model(result.dataset, None, seed=run.seed)
            expected = default.n_estimators * smoke_config.cv_folds
            assert run.requested_trees_cv == expected
            assert run.timing_basis == "baseline_cv"
            assert run.search_seconds == run.evaluation_seconds
            continue
        assert len(run.history) == smoke_config.n_trials
        assert run.fit_count == smoke_config.n_trials * smoke_config.cv_folds + 1
        assert run.requested_trees_cv == (
            run.history["n_estimators"] * run.history["fit_count"]
        ).sum()
        if run.method == "GP":
            assert run.timing_basis == "gp_elapsed_loop"
            assert run.search_seconds >= run.evaluation_seconds
        else:
            assert run.timing_basis == "optuna_trial_duration_sum"
            assert run.search_seconds == pytest.approx(
                sum(trial.duration.total_seconds() for trial in run.study.trials)
            )
        assert run.best_cv_loss == run.history["cv_loss"].min()
        assert run.holdout_loss >= 0

    assert summary["holdout_loss_mean"].notna().all()
    assert summary["holdout_loss_ci95"].isna().all()
    assert result.history.groupby("method")["trial"].nunique().eq(
        smoke_config.n_trials
    ).all()


def test_benchmark_exports_machine_readable_artifacts(
    smoke_config: ExperimentConfig,
    tmp_path: Path,
) -> None:
    config = replace(smoke_config, n_trials=2, seeds=(17, 42))
    result = run_benchmark(config, methods=("Random",))
    output = result.save(tmp_path)

    expected = {
        "best_params.json",
        "config.json",
        "environment.json",
        "history.csv",
        "runs.csv",
        "summary.csv",
    }
    assert expected == {path.name for path in output.iterdir()}
    for filename in ("runs.csv", "history.csv", "summary.csv"):
        assert set(pd.read_csv(output / filename)["evaluation_kind"]) == {"measured"}
    runs = pd.read_csv(output / "runs.csv")
    assert runs["requested_trees_cv"].tolist() == [
        r.requested_trees_cv for r in result.runs
    ]
    assert runs["timing_basis"].tolist() == [r.timing_basis for r in result.runs]
    environment = json.loads((output / "environment.json").read_text())
    assert environment["packages"]["lightgbm"]
    manifest = json.loads((output / "config.json").read_text())
    metadata = manifest["dataset"]
    assert metadata["name"] == "Diabetes regression"
    for key in ("task", "scoring", "metric_name", "loss_name"):
        assert metadata[key] == getattr(result.dataset, key)
    assert (metadata["samples"], metadata["features"]) == result.dataset.X.shape
    assert metadata["model"] == "LightGBM"
    assert metadata["test_size"] == 0.2
    assert metadata["split_digests"] == {
        str(seed): study.user_attrs["objective_manifest"]["split_digest"]
        for (_, seed), study in result.studies.items()
    }
    assert manifest["experiment"] == json.loads(json.dumps(result.config.as_dict()))
    assert result.config.methods == ("Random",)
    figure, _ = plot_convergence(result)
    figure.clear()


def test_custom_mae_uses_the_same_metric_for_cv_and_holdout(
    smoke_config: ExperimentConfig,
    tmp_path: Path,
) -> None:
    diabetes = load_dataset()
    frame = diabetes.X.rename(columns={"age": "private_feature"})
    frame["private_target"] = diabetes.y
    dataset = DatasetBundle.from_frame(frame, target="private_target", metric="MAE")
    assert "private_target" not in dataset.X
    config = replace(smoke_config, n_trials=2)
    result = run_benchmark(config, dataset=dataset, methods=("Random",))
    run = next(run for run in result.runs if run.method == "Random")
    split = split_dataset(dataset, seed=run.seed)
    model = make_model(dataset, run.best_params, seed=run.seed)
    scores = cross_val_score(
        model,
        split.train_X,
        split.train_y,
        scoring="neg_mean_absolute_error",
        cv=KFold(config.cv_folds, shuffle=True, random_state=run.seed),
    )
    assert run.best_cv_loss == pytest.approx(-scores.mean())
    model.fit(split.train_X, split.train_y)
    expected = mean_absolute_error(split.test_y, model.predict(split.test_X))
    assert run.holdout_metric == run.holdout_loss == pytest.approx(expected)
    output = result.save(tmp_path)
    for path in output.iterdir():
        content = path.read_text()
        assert "private_" not in content
        assert str(tmp_path) not in content


@pytest.mark.parametrize(
    "change",
    (
        {"task": "classification"},
        {"scoring": "neg_mean_absolute_error"},
        {"metric_name": "MAE"},
        {"loss_name": "RMSE"},
    ),
)
def test_inconsistent_metrics_are_rejected_at_construction(change) -> None:
    with pytest.raises(ValueError, match="scoring"):
        replace(load_dataset(), **change)


@pytest.mark.parametrize(
    ("frame", "message"),
    (
        (pd.DataFrame(), "non-empty"),
        (pd.DataFrame({"x": [1]}), "Target column"),
        (pd.DataFrame({"y": [1]}), "feature"),
        (pd.DataFrame([[1, 2, 3]], columns=["x", "x", "y"]), "unique"),
        (pd.DataFrame({"x[0]": [1], "y": [1]}), "LightGBM feature names"),
        (pd.DataFrame({"x": ["text"], "y": [1]}), "numeric"),
        (pd.DataFrame({"x": [1], "y": ["text"]}), "numeric"),
        (pd.DataFrame({"x": [float("inf")], "y": [1]}), "finite"),
        (pd.DataFrame({"x": [1], "y": [float("nan")]}), "finite"),
    ),
)
def test_invalid_frame_is_rejected(frame, message) -> None:
    with pytest.raises(ValueError, match=message):
        DatasetBundle.from_frame(frame, target="y")


def test_binary_auc_needs_both_classes_per_fold(smoke_config: ExperimentConfig) -> None:
    frame = pd.DataFrame({"x": range(10), "y": [1] * 3 + [0] * 7})
    with pytest.raises(ValueError, match="binary"):
        DatasetBundle.from_frame(frame, target="x", metric="ROC AUC")
    dataset = DatasetBundle.from_frame(frame, target="y", metric="ROC AUC")
    with pytest.raises(ValueError, match="per class"):
        run_benchmark(replace(smoke_config, cv_folds=3), dataset=dataset)


def test_conflicting_datasets_are_rejected(smoke_config: ExperimentConfig) -> None:
    with pytest.raises(ValueError, match="dataset_name"):
        run_benchmark(smoke_config, dataset=load_dataset(), dataset_name="diabetes")


def test_budget_checked_for_grid_override_and_standalone_search(
    smoke_config: ExperimentConfig,
) -> None:
    config = replace(smoke_config, n_trials=2, methods=("TPE",))
    with pytest.raises(ValueError, match="Grid.*budget"):
        run_benchmark(config, methods=("Grid",))
    dataset = load_dataset()
    with pytest.raises(ValueError, match="Grid.*budget"):
        run_search("Grid", dataset, split_dataset(dataset, seed=42), config, seed=42)


def test_gp_uses_the_same_estimator_steps_as_the_grid(smoke_config: ExperimentConfig) -> None:
    config = replace(
        smoke_config,
        min_n_estimators=105,
        max_n_estimators=126,
        n_estimators_step=7,
        grid_n_estimators=(105, 126),
    )
    result = run_benchmark(config, methods=("Grid", "Random", "GP"))
    assert set(result.history["n_estimators"]).issubset({105, 112, 119, 126})


def test_persistent_study_resumes_to_target_total(
    smoke_config: ExperimentConfig,
    tmp_path: Path,
) -> None:
    dataset = load_dataset("diabetes")
    split = split_dataset(dataset, seed=42)
    storage = f"sqlite:///{tmp_path / 'study.db'}"

    first = run_search(
        "TPE",
        dataset,
        split,
        smoke_config,
        seed=42,
        storage=storage,
        study_name="resume-test",
    )
    second = run_search(
        "TPE",
        dataset,
        split,
        smoke_config,
        seed=42,
        storage=storage,
        study_name="resume-test",
    )

    assert len(first.study.trials) == smoke_config.n_trials
    assert len(second.study.trials) == smoke_config.n_trials
    assert second.best_params == first.best_params


def test_random_resume_does_not_replay_seeded_trials(
    smoke_config: ExperimentConfig,
    tmp_path: Path,
) -> None:
    dataset = load_dataset("diabetes")
    split = split_dataset(dataset, seed=42)
    storage = f"sqlite:///{tmp_path / 'random.db'}"
    first_config = replace(smoke_config, n_trials=4)

    first = run_search(
        "Random",
        dataset,
        split,
        first_config,
        seed=42,
        storage=storage,
        study_name="random-resume",
    )
    first_params = {
        tuple(sorted(trial.params.items()))
        for trial in first.study.trials
    }
    resumed = run_search(
        "Random",
        dataset,
        split,
        smoke_config,
        seed=42,
        storage=storage,
        study_name="random-resume",
    )

    added_params = {
        tuple(sorted(trial.params.items()))
        for trial in resumed.study.trials[4:]
    }
    assert first_params.isdisjoint(added_params)
    assert len(resumed.study.trials) == smoke_config.n_trials


def test_resume_rejects_incompatible_objective(
    smoke_config: ExperimentConfig,
    tmp_path: Path,
) -> None:
    dataset = load_dataset("diabetes")
    split = split_dataset(dataset, seed=42)
    storage = f"sqlite:///{tmp_path / 'fingerprint.db'}"
    run_search(
        "TPE",
        dataset,
        split,
        smoke_config,
        seed=42,
        storage=storage,
        study_name="fingerprint-test",
    )

    with pytest.raises(ValueError, match="objective does not match"):
        run_search(
            "TPE",
            dataset,
            split,
            replace(smoke_config, cv_folds=3),
            seed=42,
            storage=storage,
            study_name="fingerprint-test",
        )


def test_resume_rejects_unaccounted_failed_trials(
    smoke_config: ExperimentConfig,
    tmp_path: Path,
) -> None:
    dataset = load_dataset("diabetes")
    split = split_dataset(dataset, seed=42)
    storage = f"sqlite:///{tmp_path / 'failed.db'}"
    partial = replace(smoke_config, n_trials=4)
    run = run_search(
        "TPE",
        dataset,
        split,
        partial,
        seed=42,
        storage=storage,
        study_name="failed-trial-test",
    )
    failed_trial = run.study.ask()
    run.study.tell(failed_trial, state=optuna.trial.TrialState.FAIL)

    with pytest.raises(ValueError, match="cannot resume"):
        run_search(
            "TPE",
            dataset,
            split,
            smoke_config,
            seed=42,
            storage=storage,
            study_name="failed-trial-test",
        )


def test_concurrent_sqlite_resume_is_serialized(
    smoke_config: ExperimentConfig,
    tmp_path: Path,
) -> None:
    dataset = load_dataset("diabetes")
    split = split_dataset(dataset, seed=42)
    storage = f"sqlite:///{tmp_path / 'concurrent.db'}"
    target = replace(smoke_config, n_trials=4)

    def execute():
        return run_search(
            "TPE",
            dataset,
            split,
            target,
            seed=42,
            storage=storage,
            study_name="concurrent-test",
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: execute(), range(2)))

    assert all(len(result.study.trials) == target.n_trials for result in results)
    assert all(len(result.history) == target.n_trials for result in results)


@pytest.mark.parametrize("method", ("Random", "GP"))
def test_timeout_never_returns_an_incomplete_equal_budget_result(
    smoke_config: ExperimentConfig,
    method: str,
) -> None:
    dataset = load_dataset("diabetes")
    split = split_dataset(dataset, seed=42)
    timed = replace(smoke_config, timeout_seconds=1e-12)

    with pytest.raises(RuntimeError, match="completed"):
        run_search(method, dataset, split, timed, seed=42)


def test_duplicate_method_selection_is_rejected(
    smoke_config: ExperimentConfig,
) -> None:
    with pytest.raises(ValueError, match="Duplicate methods"):
        run_benchmark(smoke_config, methods=("Random", "Random"))


def test_classification_uses_auc_without_changing_engine(
    smoke_config: ExperimentConfig,
) -> None:
    result = run_benchmark(
        smoke_config,
        dataset_name="breast_cancer",
        methods=("TPE",),
    )

    assert result.dataset.metric_name == "ROC AUC"
    assert result.runs_frame["holdout_metric"].between(0, 1).all()
    assert result.runs_frame["holdout_loss"].between(0, 1).all()
    for run in result.runs:
        assert run.holdout_loss == pytest.approx(1 - run.holdout_metric)
