from __future__ import annotations

from dataclasses import replace

import pytest

from hpo_lab import ExperimentConfig


@pytest.mark.parametrize("mode", ("smoke", "quick", "full"))
def test_grid_matches_shared_trial_budget(mode: str) -> None:
    config = ExperimentConfig.for_mode(mode)

    assert config.grid_size == config.n_trials
    assert min(config.grid_learning_rates) == config.min_learning_rate
    assert max(config.grid_learning_rates) == config.max_learning_rate
    assert min(config.grid_max_depths) == config.min_max_depth
    assert max(config.grid_max_depths) == config.max_max_depth
    assert min(config.grid_n_estimators) == config.min_n_estimators
    assert max(config.grid_n_estimators) == config.max_n_estimators
    assert config.resource_steps[-1] == config.max_resource
    assert list(config.resource_steps) == sorted(set(config.resource_steps))


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown mode"):
        ExperimentConfig.for_mode("overnight")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("key", "value"),
    (
        ("n_trials", 0),
        ("advanced_trials", -1),
        ("nested_trials", 0),
        ("cv_folds", 1),
        ("nested_inner_folds", 0),
        ("nested_outer_folds", 1),
        ("n_jobs", 0),
        ("timeout_seconds", float("nan")),
        ("min_learning_rate", 0),
        ("max_n_estimators", 799),
        ("seeds", ()),
        ("seeds", (42, 42)),
        ("min_resource", 0),
        ("max_resource", 10),
        ("reduction_factor", 1),
    ),
)
def test_invalid_budgets_fail_before_execution(smoke_config, key, value) -> None:
    message = key.removeprefix("min_").removeprefix("max_")
    with pytest.raises(ValueError, match=message):
        replace(smoke_config, **{key: value})


@pytest.mark.parametrize(
    ("key", "values", "message"),
    (
        ("grid_learning_rates", (0.003, 0.003), "duplicate"),
        ("grid_learning_rates", (0.001, 0.3), "within"),
        ("grid_max_depths", (2, 11), "within"),
        ("grid_max_depths", (2, 3.5), "integers"),
        ("grid_n_estimators", (100, 795), "steps of 10"),
    ),
)
def test_candidates_checked_only_for_grid(smoke_config, key, values, message) -> None:
    config = replace(smoke_config, **{key: values})
    config.validate_methods(("TPE",))
    with pytest.raises(ValueError, match=message):
        config.validate_methods(("Grid",))
