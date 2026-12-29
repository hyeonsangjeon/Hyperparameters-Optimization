"""Dataset loading, splitting, metrics, and deterministic model creation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Callable, Literal, NamedTuple

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.utils.multiclass import type_of_target

Task = Literal["regression", "classification"]
DEFAULT_TEST_SIZE = 0.2


class _Metric(NamedTuple):
    task: Task
    scoring: str
    loss_name: str
    evaluate: Callable[[np.ndarray, np.ndarray], float]


_METRICS = {
    "MSE": _Metric("regression", "neg_mean_squared_error", "MSE", mean_squared_error),
    "MAE": _Metric("regression", "neg_mean_absolute_error", "MAE", mean_absolute_error),
    "ROC AUC": _Metric("classification", "roc_auc", "1 - ROC AUC", roc_auc_score),
}


@dataclass(frozen=True)
class DatasetBundle:
    name: str
    task: Task
    X: pd.DataFrame
    y: pd.Series
    scoring: str
    metric_name: str
    loss_name: str

    def __post_init__(self) -> None:
        spec = _METRICS.get(self.metric_name)
        if spec is None or (spec.task, spec.scoring, spec.loss_name) != (
            self.task, self.scoring, self.loss_name
        ):
            raise ValueError(
                "Inconsistent task, scoring, metric_name or loss_name. "
                "Use MSE or MAE for regression, or ROC AUC for binary classification."
            )
        if self.task == "classification" and (
            self.y.nunique() != 2 or type_of_target(self.y) != "binary"
        ):
            raise ValueError("ROC AUC needs a binary target with exactly two classes.")
        if not isinstance(self.name, str) or not self.name.strip() or any(
            separator in self.name for separator in ("/", "\\")
        ):
            raise ValueError("Use a public dataset name, not a file path.")

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        *,
        target: str,
        metric: str = "MSE",
        name: str = "Custom tabular data",
    ) -> "DatasetBundle":
        """Use independent numeric rows and a public name, not a source path."""

        if metric not in _METRICS:
            raise ValueError("Choose metric 'MSE', 'MAE', or 'ROC AUC'.")
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError("Provide a non-empty DataFrame.")
        if not frame.columns.is_unique:
            raise ValueError("Column names must be unique.")
        if target not in frame.columns:
            raise ValueError(f"Target column {target!r} is missing.")
        features = frame.drop(columns=[target])
        if features.empty:
            raise ValueError("Provide at least one feature besides the target.")
        labels = [str(column).replace(" ", "_") for column in features]
        if len(set(labels)) != len(labels) or any(
            char in label for label in labels for char in '[]{}":,'
        ):
            raise ValueError(
                "LightGBM feature names must be unique after replacing spaces "
                'with underscores and cannot contain [ ] { } " : or ,.'
            )
        if any(dtype.kind not in "biuf" for dtype in frame.dtypes):
            raise ValueError("Features and target must be numeric.")
        if not np.isfinite(frame.to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError("Features and target must contain only finite values.")

        spec = _METRICS[metric]
        return cls(
            name=name,
            task=spec.task,
            X=features,
            y=frame[target].copy(),
            scoring=spec.scoring,
            metric_name=metric,
            loss_name=spec.loss_name,
        )

    def scores_to_losses(self, scores: np.ndarray) -> np.ndarray:
        if self.task == "regression":
            return -scores
        return 1.0 - scores

    def holdout_metric(self, y_true: np.ndarray, prediction: np.ndarray) -> float:
        return float(_METRICS[self.metric_name].evaluate(y_true, prediction))

    def metric_to_loss(self, metric: float) -> float:
        return metric if self.task == "regression" else 1.0 - metric


@dataclass(frozen=True)
class DatasetSplit:
    train_X: pd.DataFrame
    test_X: pd.DataFrame
    train_y: pd.Series
    test_y: pd.Series

    def digest(self) -> str:
        """Identify the exact rows, column order and partition without exporting them."""

        digest = hashlib.sha256()
        for value in (self.train_X, self.train_y, self.test_X, self.test_y):
            digest.update(pd.util.hash_pandas_object(value, index=True).to_numpy().tobytes())
            if isinstance(value, pd.DataFrame):
                columns = [str(column) for column in value.columns]
                digest.update(json.dumps(columns, separators=(",", ":")).encode("utf-8"))
        return digest.hexdigest()


def load_dataset(name: str = "diabetes") -> DatasetBundle:
    """Load the regression tutorial data or an optional classification challenge."""

    if name == "diabetes":
        return DatasetBundle.from_frame(
            load_diabetes(as_frame=True).frame,
            target="target",
            name="Diabetes regression",
        )
    if name == "breast_cancer":
        return DatasetBundle.from_frame(
            load_breast_cancer(as_frame=True).frame,
            target="target",
            metric="ROC AUC",
            name="Breast cancer classification",
        )
    raise ValueError(f"Unknown dataset {name!r}; choose diabetes or breast_cancer.")


def split_dataset(
    dataset: DatasetBundle,
    *,
    seed: int,
    test_size: float = DEFAULT_TEST_SIZE,
) -> DatasetSplit:
    stratify = dataset.y if dataset.task == "classification" else None
    train_X, test_X, train_y, test_y = train_test_split(
        dataset.X,
        dataset.y,
        test_size=test_size,
        shuffle=True,
        stratify=stratify,
        random_state=seed,
    )
    if stratify is not None and (train_y.nunique() != 2 or test_y.nunique() != 2):
        raise ValueError("ROC AUC requires both classes in training and holdout rows.")
    return DatasetSplit(train_X, test_X, train_y, test_y)


def constrained_num_leaves(max_depth: int) -> int:
    """Keep LightGBM leaves consistent with the selected tree depth."""

    return min(31, 2**max_depth)


def make_model(
    dataset: DatasetBundle,
    params: dict[str, float | int] | None,
    *,
    seed: int,
):
    model_params: dict[str, object] = {
        "random_state": seed,
        "n_jobs": 1,
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
    }
    if params:
        model_params.update(params)
        max_depth = int(model_params.get("max_depth", -1))
        if max_depth > 0 and "num_leaves" not in model_params:
            model_params["num_leaves"] = constrained_num_leaves(max_depth)
    if dataset.task == "regression":
        return LGBMRegressor(**model_params)
    return LGBMClassifier(**model_params)


def predict_for_metric(
    dataset: DatasetBundle,
    model,
    X: pd.DataFrame,
) -> np.ndarray:
    if dataset.task == "classification":
        return np.asarray(model.predict_proba(X)[:, 1])
    return np.asarray(model.predict(X))
