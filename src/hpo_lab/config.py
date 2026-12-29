"""Experiment presets with explicit and comparable compute budgets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from typing import Literal

Mode = Literal["smoke", "quick", "full"]
METHODS = ("Grid", "Random", "TPE", "GP", "CMA-ES")


def validate_budget(n_trials: int, cv_folds: int, seeds: tuple[int, ...]) -> None:
    if type(n_trials) is not int or n_trials < 1:
        raise ValueError("n_trials must be a positive integer.")
    if type(cv_folds) is not int or cv_folds < 2:
        raise ValueError("cv_folds must be an integer of at least 2.")
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Provide at least one seed, with no duplicate seeds.")
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Seeds must be unsigned 32-bit integers.")


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration shared by every optimizer in a benchmark."""

    mode: Mode
    n_trials: int
    cv_folds: int
    seeds: tuple[int, ...]
    methods: tuple[str, ...]
    n_jobs: int
    timeout_seconds: float | None
    grid_learning_rates: tuple[float, ...]
    grid_max_depths: tuple[int, ...]
    grid_n_estimators: tuple[int, ...]
    min_learning_rate: float = 0.002
    max_learning_rate: float = 0.3
    min_max_depth: int = 2
    max_max_depth: int = 10
    min_n_estimators: int = 100
    max_n_estimators: int = 800
    min_resource: int = 30
    max_resource: int = 270
    reduction_factor: int = 3
    advanced_trials: int = 8
    nested_outer_folds: int = 2
    nested_inner_folds: int = 2
    nested_trials: int = 3
    n_estimators_step: int = 10

    def __post_init__(self) -> None:
        validate_budget(self.n_trials, self.cv_folds, self.seeds)
        for key in (
            "advanced_trials",
            "nested_trials",
            "min_resource",
            "max_resource",
            "min_max_depth",
            "max_max_depth",
            "min_n_estimators",
            "max_n_estimators",
            "n_estimators_step",
        ):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer.")
        for key in (
            "nested_outer_folds",
            "nested_inner_folds",
            "reduction_factor",
        ):
            value = getattr(self, key)
            if type(value) is not int or value < 2:
                raise ValueError(f"{key} must be an integer of at least 2.")
        if self.min_resource > self.max_resource:
            raise ValueError("min_resource cannot exceed max_resource.")
        if not 0 < self.min_learning_rate <= self.max_learning_rate < math.inf:
            raise ValueError("Use finite, positive learning_rate bounds in ascending order.")
        if self.min_max_depth > self.max_max_depth:
            raise ValueError("min_max_depth cannot exceed max_max_depth.")
        if self.min_n_estimators > self.max_n_estimators or (
            self.max_n_estimators - self.min_n_estimators
        ) % self.n_estimators_step:
            raise ValueError(
                f"n_estimators bounds must be ordered and span steps of {self.n_estimators_step}."
            )
        if self.timeout_seconds is not None and not 0 < self.timeout_seconds < math.inf:
            raise ValueError("timeout_seconds must be positive and finite, or None.")
        if type(self.n_jobs) is not int or self.n_jobs == 0:
            raise ValueError("n_jobs must be a nonzero integer.")

    def validate_methods(self, methods: tuple[str, ...]) -> None:
        """Check the methods actually selected, which may override the preset."""

        if len(methods) != len(set(methods)):
            raise ValueError("Duplicate methods are not allowed.")
        unknown = set(methods) - set(METHODS)
        if unknown:
            raise ValueError(f"Unknown methods: {sorted(unknown)}. Choose {METHODS}.")
        if "Grid" not in methods:
            return
        if self.grid_size != self.n_trials:
            raise ValueError(
                f"Grid has {self.grid_size} candidates, "
                f"but the shared trial budget is {self.n_trials}."
            )
        for key, values in self.grid_space.items():
            if len(values) != len(set(values)):
                raise ValueError(f"Grid contains duplicate {key} candidates.")
            low, high = getattr(self, f"min_{key}"), getattr(self, f"max_{key}")
            if not all(
                isinstance(v, (int, float)) and low <= v <= high for v in values
            ):
                raise ValueError(f"Grid {key} must be within [{low}, {high}].")
            if key != "learning_rate" and not all(type(v) is int for v in values):
                raise ValueError(f"Grid {key} candidates must be integers.")
        if any((n - self.min_n_estimators) % self.n_estimators_step for n in self.grid_n_estimators):
            raise ValueError(
                f"Grid n_estimators must use steps of {self.n_estimators_step} from min_n_estimators."
            )

    @classmethod
    def for_mode(cls, mode: Mode = "quick", *, n_jobs: int = 1) -> "ExperimentConfig":
        """Return a preset sized for CI, interactive learning, or deeper study."""

        presets: dict[Mode, dict[str, object]] = {
            "smoke": {
                "n_trials": 8,
                "cv_folds": 2,
                "seeds": (42,),
                "methods": ("Grid", "Random", "TPE"),
                "timeout_seconds": 90.0,
                "grid_learning_rates": (0.002, 0.3),
                "grid_max_depths": (2, 10),
                "grid_n_estimators": (100, 800),
                "min_resource": 20,
                "max_resource": 60,
                "advanced_trials": 4,
                "nested_outer_folds": 2,
                "nested_inner_folds": 2,
                "nested_trials": 2,
            },
            "quick": {
                "n_trials": 12,
                "cv_folds": 3,
                "seeds": (17, 42),
                "methods": ("Grid", "Random", "TPE", "GP", "CMA-ES"),
                "timeout_seconds": 300.0,
                "grid_learning_rates": (0.002, 0.025, 0.3),
                "grid_max_depths": (2, 10),
                "grid_n_estimators": (100, 800),
                "min_resource": 30,
                "max_resource": 270,
                "advanced_trials": 12,
                "nested_outer_folds": 3,
                "nested_inner_folds": 3,
                "nested_trials": 6,
            },
            "full": {
                "n_trials": 60,
                "cv_folds": 5,
                "seeds": (17, 42, 91),
                "methods": ("Grid", "Random", "TPE", "GP", "CMA-ES"),
                "timeout_seconds": None,
                "grid_learning_rates": (0.002, 0.01, 0.04, 0.12, 0.3),
                "grid_max_depths": (2, 4, 7, 10),
                "grid_n_estimators": (100, 350, 800),
                "min_resource": 30,
                "max_resource": 810,
                "advanced_trials": 40,
                "nested_outer_folds": 5,
                "nested_inner_folds": 4,
                "nested_trials": 20,
            },
        }
        if mode not in presets:
            raise ValueError(f"Unknown mode {mode!r}; choose smoke, quick, or full.")
        return cls(mode=mode, n_jobs=n_jobs, **presets[mode])

    @classmethod
    def from_env(cls, default: Mode = "quick") -> "ExperimentConfig":
        """Read HPO_MODE and HPO_N_JOBS for notebook and CI execution."""

        mode = os.getenv("HPO_MODE", default).lower()
        if mode not in {"smoke", "quick", "full"}:
            raise ValueError("HPO_MODE must be smoke, quick, or full.")
        n_jobs = int(os.getenv("HPO_N_JOBS", "1"))
        return cls.for_mode(mode, n_jobs=n_jobs)  # type: ignore[arg-type]

    @property
    def grid_space(self) -> dict[str, tuple[float | int, ...]]:
        return {
            "learning_rate": self.grid_learning_rates,
            "max_depth": self.grid_max_depths,
            "n_estimators": self.grid_n_estimators,
        }

    @property
    def grid_size(self) -> int:
        return (
            len(self.grid_learning_rates)
            * len(self.grid_max_depths)
            * len(self.grid_n_estimators)
        )

    @property
    def resource_steps(self) -> tuple[int, ...]:
        steps: list[int] = []
        resource = self.min_resource
        while resource < self.max_resource:
            steps.append(resource)
            resource *= self.reduction_factor
        steps.append(self.max_resource)
        return tuple(dict.fromkeys(steps))

    def as_dict(self) -> dict[str, object]:
        return asdict(self)
