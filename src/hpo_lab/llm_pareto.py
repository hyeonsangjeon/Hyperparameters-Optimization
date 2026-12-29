"""Offline Pareto search over a synthetic LLM simulator.

No model is trained or queried. Accuracy is expected correctness, not a tally
of observed answers. Cost, VRAM, latency and hidden tokens are assumptions,
not a bill or hardware measurements. ``search_seconds`` and ``eval_seconds``
measure local execution time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
from numbers import Real
import os
from pathlib import Path
from time import perf_counter
from typing import Any, ClassVar, Iterable

import numpy as np
import optuna
import pandas as pd
from scipy.stats import t
from sklearn.model_selection import StratifiedKFold, train_test_split

from hpo_lab.config import Mode, validate_budget
from hpo_lab.provenance import write_environment

LLM_METHODS = ("Grid", "Random", "NSGA-II", "MOTPE")
WORKLOADS = ("short_factual", "multi_step_reasoning", "domain_adaptation_mcqa")
BACKENDS = ("hf_peft", "unsloth")
QUANTIZATIONS = ("bf16", "int4_ptq", "int4_qat")
REASONING_EFFORTS = ("none", "low", "medium", "high")
LORA_RANKS = (4, 8, 16, 32, 64)
LORA_ALPHA_RATIOS = (1.0, 2.0)
CATEGORICAL_CHOICES = {
    "backend": BACKENDS,
    "lora_rank": LORA_RANKS,
    "lora_alpha_ratio": LORA_ALPHA_RATIOS,
    "quantization": QUANTIZATIONS,
    "reasoning_effort": REASONING_EFFORTS,
}

PARAM_KEYS = (
    "backend",
    "lora_rank",
    "lora_alpha_ratio",
    "learning_rate",
    "quantization",
    "reasoning_effort",
    "temperature",
    "top_p",
)

BASELINE_PARAMS: dict[str, Any] = {
    "backend": "hf_peft",
    "lora_rank": 16,
    "lora_alpha_ratio": 2.0,
    "learning_rate": 2e-4,
    "quantization": "bf16",
    "reasoning_effort": "none",
    "temperature": 0.7,
    "top_p": 0.95,
}

HV_REF_ERROR = 1.0
HV_REF_COST = 8.0

_EFFORT_HIDDEN_TOKENS = {
    "none": 0.0,
    "low": 140.0,
    "medium": 380.0,
    "high": 820.0,
}

_QUANT_SERVING_COST_FACTOR = {
    "bf16": 1.00,
    "int4_ptq": 0.56,
    "int4_qat": 0.58,
}

_QUANT_LATENCY_FACTOR = {
    "bf16": 1.00,
    "int4_ptq": 0.66,
    "int4_qat": 0.68,
}

_QUANT_TRAIN_COST_USD = {
    "bf16": 1.65,
    "int4_ptq": 1.70,
    "int4_qat": 1.92,
}

_BACKEND_TRAIN_COST_FACTOR = {
    "hf_peft": 1.00,
    "unsloth": 0.65,
}

_VRAM_BASE_GIB = {
    ("hf_peft", "bf16"): 78.0,
    ("hf_peft", "int4_ptq"): 46.0,
    ("hf_peft", "int4_qat"): 54.0,
    ("unsloth", "bf16"): 25.0,
    ("unsloth", "int4_ptq"): 15.5,
    ("unsloth", "int4_qat"): 19.0,
}


@dataclass(frozen=True)
class LLMParetoConfig:
    """Shared budget, split, and search-space contract for LLM Pareto search."""

    mode: Mode
    n_trials: int
    cv_folds: int
    seeds: tuple[int, ...]
    methods: tuple[str, ...]
    grid_backends: tuple[str, ...]
    grid_quantizations: tuple[str, ...]
    grid_reasoning_efforts: tuple[str, ...]
    grid_lora_ranks: tuple[int, ...]
    grid_lora_alpha_ratios: tuple[float, ...]
    grid_learning_rates: tuple[float, ...]
    grid_temperatures: tuple[float, ...]
    grid_top_ps: tuple[float, ...]
    n_items: int = 360
    test_size: float = 0.2
    hv_ref_error: float = HV_REF_ERROR
    hv_ref_cost: float = HV_REF_COST
    min_learning_rate: float = 5e-5
    max_learning_rate: float = 1e-3
    min_temperature: float = 0.0
    max_temperature: float = 1.0
    min_top_p: float = 0.6
    max_top_p: float = 1.0

    def __post_init__(self) -> None:
        validate_budget(self.n_trials, self.cv_folds, self.seeds)
        if not 0 < self.test_size < 1:
            raise ValueError("test_size must be a fraction between 0 and 1.")
        if not 0 < self.min_learning_rate <= self.max_learning_rate < np.inf:
            raise ValueError("Use finite, positive learning_rate bounds in ascending order.")
        if not 0 <= self.min_temperature <= self.max_temperature <= 2:
            raise ValueError("temperature bounds must be ordered and within [0, 2].")
        if not 0 < self.min_top_p <= self.max_top_p <= 1:
            raise ValueError("top_p bounds must be ordered and within (0, 1].")

    @classmethod
    def for_mode(cls, mode: Mode = "quick") -> "LLMParetoConfig":
        """Return a budget preset whose Grid size equals n_trials exactly."""

        presets: dict[Mode, dict[str, Any]] = {
            "smoke": {
                "n_trials": 12,
                "cv_folds": 2,
                "seeds": (17, 42),
                "methods": LLM_METHODS,
                "grid_backends": ("hf_peft", "unsloth"),
                "grid_quantizations": ("bf16", "int4_ptq"),
                "grid_reasoning_efforts": ("none", "medium", "high"),
                "grid_lora_ranks": (16,),
                "grid_lora_alpha_ratios": (2.0,),
                "grid_learning_rates": (2e-4,),
                "grid_temperatures": (0.2,),
                "grid_top_ps": (0.95,),
            },
            "quick": {
                "n_trials": 24,
                "cv_folds": 3,
                "seeds": (17, 42, 91, 103, 211),
                "methods": LLM_METHODS,
                "grid_backends": ("hf_peft", "unsloth"),
                "grid_quantizations": ("bf16", "int4_ptq", "int4_qat"),
                "grid_reasoning_efforts": ("none", "low", "medium", "high"),
                "grid_lora_ranks": (16,),
                "grid_lora_alpha_ratios": (2.0,),
                "grid_learning_rates": (2e-4,),
                "grid_temperatures": (0.2,),
                "grid_top_ps": (0.95,),
            },
            "full": {
                "n_trials": 48,
                "cv_folds": 5,
                "seeds": (17, 42, 91, 103, 211),
                "methods": LLM_METHODS,
                "grid_backends": ("hf_peft", "unsloth"),
                "grid_quantizations": ("bf16", "int4_ptq", "int4_qat"),
                "grid_reasoning_efforts": ("none", "low", "medium", "high"),
                "grid_lora_ranks": (8, 32),
                "grid_lora_alpha_ratios": (2.0,),
                "grid_learning_rates": (2e-4,),
                "grid_temperatures": (0.2,),
                "grid_top_ps": (0.95,),
            },
        }
        if mode not in presets:
            raise ValueError(
                f"Unknown mode {mode!r}; choose smoke, quick, or full."
            )
        config = cls(mode=mode, **presets[mode])
        config.validate_grid()
        return config

    @classmethod
    def from_env(cls, default: Mode = "quick") -> "LLMParetoConfig":
        """Read HPO_MODE for notebook, CLI, and CI execution."""

        mode = os.getenv("HPO_MODE", default).lower()
        if mode not in {"smoke", "quick", "full"}:
            raise ValueError("HPO_MODE must be smoke, quick, or full.")
        return cls.for_mode(mode)  # type: ignore[arg-type]

    @property
    def grid_space(self) -> dict[str, tuple[Any, ...]]:
        return {
            "backend": self.grid_backends,
            "lora_rank": self.grid_lora_ranks,
            "lora_alpha_ratio": self.grid_lora_alpha_ratios,
            "learning_rate": self.grid_learning_rates,
            "quantization": self.grid_quantizations,
            "reasoning_effort": self.grid_reasoning_efforts,
            "temperature": self.grid_temperatures,
            "top_p": self.grid_top_ps,
        }

    @property
    def grid_size(self) -> int:
        size = 1
        for values in self.grid_space.values():
            size *= len(values)
        return size

    def validate_grid(self) -> None:
        """Check Grid's budget and points before Optuna samples them."""

        bounds = {
            "learning_rate": (self.min_learning_rate, self.max_learning_rate),
            "temperature": (self.min_temperature, self.max_temperature),
            "top_p": (self.min_top_p, self.max_top_p),
        }
        for name, values in self.grid_space.items():
            for value in values:
                if name in CATEGORICAL_CHOICES:
                    valid = value in CATEGORICAL_CHOICES[name]
                else:
                    low, high = bounds[name]
                    valid = (
                        isinstance(value, Real)
                        and np.isfinite(value)
                        and low <= value <= high
                    )
                if isinstance(value, bool) or not valid:
                    raise ValueError(
                        f"Grid {name}={value!r} is outside the search space."
                    )
            if not values or len(values) != len(set(values)):
                raise ValueError(f"Grid {name} needs distinct, nonempty choices.")
        if self.grid_size != self.n_trials:
            raise ValueError(
                f"Grid space has {self.grid_size} candidates, "
                f"but n_trials is {self.n_trials}."
            )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LLMTaskCohort:
    """Synthetic item features with a generation seed distinct from split seeds."""

    name: str
    items: pd.DataFrame
    digest: str
    cohort_seed: int | None = None


@dataclass(frozen=True)
class LLMCohortSplit:
    """Disjoint selection (``train_items``) and holdout items by workload."""

    train_items: pd.DataFrame
    holdout_items: pd.DataFrame
    seed: int


@dataclass
class LLMParetoRun:
    """Simulated scores and measured search time for one method and split."""

    evaluation_kind: ClassVar[str] = "simulated"
    knee_rule: ClassVar[str] = "minmax_cv_error_cost_euclidean_to_ideal"
    method: str
    seed: int
    n_trials: int
    cv_eval_count: int
    holdout_eval_count: int
    cv_hypervolume: float
    holdout_hypervolume: float
    cv_pareto_size: int
    holdout_pareto_size: int
    knee_trial: int
    knee_params: dict[str, Any]
    knee_cv_error: float
    knee_cv_cost: float
    knee_holdout_error: float
    knee_holdout_accuracy: float
    knee_holdout_cost: float
    knee_holdout_p95_latency_ms: float
    knee_holdout_vram_gib: float
    knee_holdout_hidden_token_share: float
    search_seconds: float
    trials: pd.DataFrame
    cv_pareto: pd.DataFrame
    holdout_pareto: pd.DataFrame
    study: optuna.Study | None = field(repr=False, default=None)

    def as_record(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "seed": self.seed,
            "evaluation_kind": self.evaluation_kind,
            "n_trials": self.n_trials,
            "cv_eval_count": self.cv_eval_count,
            "holdout_eval_count": self.holdout_eval_count,
            "cv_hypervolume": self.cv_hypervolume,
            "holdout_hypervolume": self.holdout_hypervolume,
            "cv_pareto_size": self.cv_pareto_size,
            "holdout_pareto_size": self.holdout_pareto_size,
            "knee_trial": self.knee_trial,
            "knee_rule": self.knee_rule,
            "knee_cv_error": self.knee_cv_error,
            "knee_cv_cost": self.knee_cv_cost,
            "knee_holdout_error": self.knee_holdout_error,
            "knee_holdout_accuracy": self.knee_holdout_accuracy,
            "knee_holdout_cost": self.knee_holdout_cost,
            "knee_holdout_p95_latency_ms": self.knee_holdout_p95_latency_ms,
            "knee_holdout_vram_gib": self.knee_holdout_vram_gib,
            "knee_holdout_hidden_token_share": (
                self.knee_holdout_hidden_token_share
            ),
            "search_seconds": self.search_seconds,
            "knee_params": json.dumps(self.knee_params, sort_keys=True),
        }


@dataclass
class LLMParetoBenchmarkResult:
    """Multi-seed simulator results matched on CV evaluation count, not compute."""

    cohort: LLMTaskCohort
    config: LLMParetoConfig
    runs: list[LLMParetoRun]

    @property
    def runs_frame(self) -> pd.DataFrame:
        return pd.DataFrame([run.as_record() for run in self.runs])

    @property
    def trials_frame(self) -> pd.DataFrame:
        frames = [run.trials for run in self.runs if not run.trials.empty]
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    @property
    def holdout_pareto_frame(self) -> pd.DataFrame:
        frames = [
            run.holdout_pareto
            for run in self.runs
            if not run.holdout_pareto.empty
        ]
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    @property
    def summary(self) -> pd.DataFrame:
        frame = self.runs_frame
        rows: list[dict[str, Any]] = []
        for method, group in frame.groupby("method", sort=False):
            rows.append(
                {
                    "method": method,
                    "evaluation_kind": LLMParetoRun.evaluation_kind,
                    "runs": len(group),
                    "cv_hv_mean": float(group["cv_hypervolume"].mean()),
                    "cv_hv_ci95": _ci95(group["cv_hypervolume"]),
                    "holdout_hv_mean": float(
                        group["holdout_hypervolume"].mean()
                    ),
                    "holdout_hv_ci95": _ci95(group["holdout_hypervolume"]),
                    "holdout_pareto_size_mean": float(
                        group["holdout_pareto_size"].mean()
                    ),
                    "knee_holdout_accuracy_mean": float(
                        group["knee_holdout_accuracy"].mean()
                    ),
                    "knee_holdout_accuracy_ci95": _ci95(
                        group["knee_holdout_accuracy"]
                    ),
                    "knee_holdout_error_mean": float(
                        group["knee_holdout_error"].mean()
                    ),
                    "knee_holdout_error_ci95": _ci95(
                        group["knee_holdout_error"]
                    ),
                    "knee_holdout_cost_mean": float(
                        group["knee_holdout_cost"].mean()
                    ),
                    "knee_holdout_cost_ci95": _ci95(
                        group["knee_holdout_cost"]
                    ),
                    "knee_holdout_vram_gib_mean": float(
                        group["knee_holdout_vram_gib"].mean()
                    ),
                    "cv_eval_count_mean": float(group["cv_eval_count"].mean()),
                    "holdout_eval_count_mean": float(
                        group["holdout_eval_count"].mean()
                    ),
                    "search_seconds_mean": float(
                        group["search_seconds"].mean()
                    ),
                }
            )
        return pd.DataFrame(rows).sort_values(
            ["holdout_hv_mean", "knee_holdout_error_mean", "search_seconds_mean"],
            ascending=[False, True, True],
            ignore_index=True,
        )

    @property
    def studies(self) -> dict[tuple[str, int], optuna.Study]:
        return {
            (run.method, run.seed): run.study
            for run in self.runs
            if run.study is not None
        }

    def save(self, output_dir: str | Path) -> Path:
        """Persist machine-readable CSV and JSON artifacts."""

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        self.runs_frame.to_csv(output_path / "runs.csv", index=False)
        self.trials_frame.to_csv(output_path / "trials.csv", index=False)
        self.holdout_pareto_frame.to_csv(
            output_path / "pareto.csv",
            index=False,
        )
        self.summary.to_csv(output_path / "summary.csv", index=False)
        manifest = {
            "cohort": {
                "name": self.cohort.name,
                "cohort_seed": self.cohort.cohort_seed,
                "evaluation_kind": LLMParetoRun.evaluation_kind,
                "scoring_kind": "expected_correctness",
                "n_items": len(self.cohort.items),
                "workloads": list(WORKLOADS),
                "digest": self.cohort.digest,
                "baseline_params": BASELINE_PARAMS,
            },
            "experiment": self.config.as_dict(),
            "categorical_choices": CATEGORICAL_CHOICES,
            "learning_rate_scale": "log",
        }
        (output_path / "config.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        knee_params = {
            f"{run.method}/seed-{run.seed}": run.knee_params
            for run in self.runs
        }
        (output_path / "knee_params.json").write_text(
            json.dumps(knee_params, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        write_environment(output_path)
        return output_path


def load_llm_cohort(
    n_items: int = 360,
    cohort_seed: int = 2026,
) -> LLMTaskCohort:
    """Generate synthetic features balanced across the three LLM workloads."""

    n_workloads = len(WORKLOADS)
    if n_items < n_workloads or n_items % n_workloads != 0:
        raise ValueError(
            f"n_items must be a positive multiple of {n_workloads}; got {n_items}."
        )
    per_workload = n_items // n_workloads
    rng = np.random.default_rng(cohort_seed)

    specs: dict[str, dict[str, tuple[float, float] | tuple[int, int]]] = {
        "short_factual": {
            "difficulty": (2.2, 2.6),
            "reasoning_depth": (1.2, 5.2),
            "domain_shift": (1.5, 4.5),
            "prompt_tokens": (90, 261),
            "base_output_tokens": (28, 76),
            "temp_sensitivity": (4.2, 1.6),
        },
        "multi_step_reasoning": {
            "difficulty": (2.8, 2.2),
            "reasoning_depth": (4.2, 1.7),
            "domain_shift": (1.8, 3.6),
            "prompt_tokens": (180, 521),
            "base_output_tokens": (95, 225),
            "temp_sensitivity": (3.4, 2.0),
        },
        "domain_adaptation_mcqa": {
            "difficulty": (2.5, 2.3),
            "reasoning_depth": (2.0, 3.2),
            "domain_shift": (4.6, 1.5),
            "prompt_tokens": (240, 681),
            "base_output_tokens": (32, 88),
            "temp_sensitivity": (4.0, 1.7),
        },
    }

    frames: list[pd.DataFrame] = []
    for workload in WORKLOADS:
        spec = specs[workload]
        prefix = workload.split("_", 1)[0]
        frames.append(
            pd.DataFrame(
                {
                    "item_id": [
                        f"{prefix}-{idx:04d}"
                        for idx in range(per_workload)
                    ],
                    "workload": [workload] * per_workload,
                    "difficulty": np.round(
                        rng.beta(*spec["difficulty"], size=per_workload),
                        6,
                    ),
                    "reasoning_depth": np.round(
                        rng.beta(*spec["reasoning_depth"], size=per_workload),
                        6,
                    ),
                    "domain_shift": np.round(
                        rng.beta(*spec["domain_shift"], size=per_workload),
                        6,
                    ),
                    "prompt_tokens": rng.integers(
                        int(spec["prompt_tokens"][0]),
                        int(spec["prompt_tokens"][1]),
                        size=per_workload,
                    ),
                    "base_output_tokens": rng.integers(
                        int(spec["base_output_tokens"][0]),
                        int(spec["base_output_tokens"][1]),
                        size=per_workload,
                    ),
                    "temp_sensitivity": np.round(
                        rng.beta(*spec["temp_sensitivity"], size=per_workload),
                        6,
                    ),
                }
            )
        )

    items = pd.concat(frames, ignore_index=True)
    digest = _cohort_digest(items)
    return LLMTaskCohort(
        name="LLM decoding, reasoning effort, and LoRA cohort",
        items=items,
        digest=digest,
        cohort_seed=cohort_seed,
    )


def split_llm_cohort(
    cohort: LLMTaskCohort,
    *,
    seed: int,
    test_size: float = 0.2,
) -> LLMCohortSplit:
    """Split selection and holdout items deterministically by workload."""

    train_items, holdout_items = train_test_split(
        cohort.items,
        test_size=test_size,
        shuffle=True,
        stratify=cohort.items["workload"],
        random_state=seed,
    )
    return LLMCohortSplit(
        train_items=train_items.reset_index(drop=True),
        holdout_items=holdout_items.reset_index(drop=True),
        seed=seed,
    )


def evaluate_llm_items(
    items: pd.DataFrame,
    params: dict[str, Any],
) -> dict[str, float]:
    """Estimate expected correctness and resource use without running an LLM.

    Accuracy averages item probabilities. Cost models serving and amortized
    training in USD per 1,000 requests. Latency (p95 in ms), memory (GiB) and
    hidden token share also come from formulas, not observed usage.
    """

    if items.empty:
        raise ValueError("items DataFrame must not be empty.")
    validated = _validate_params(params)
    backend = str(validated["backend"])
    rank = int(validated["lora_rank"])
    alpha_ratio = float(validated["lora_alpha_ratio"])
    learning_rate = float(validated["learning_rate"])
    quantization = str(validated["quantization"])
    effort = str(validated["reasoning_effort"])
    temperature = float(validated["temperature"])
    top_p = float(validated["top_p"])

    workload = items["workload"].to_numpy()
    difficulty = items["difficulty"].to_numpy(dtype=float)
    reasoning_depth = items["reasoning_depth"].to_numpy(dtype=float)
    domain_shift = items["domain_shift"].to_numpy(dtype=float)
    prompt_tokens = items["prompt_tokens"].to_numpy(dtype=float)
    base_output_tokens = items["base_output_tokens"].to_numpy(dtype=float)
    temp_sensitivity = items["temp_sensitivity"].to_numpy(dtype=float)

    is_factual = workload == "short_factual"
    is_reasoning = workload == "multi_step_reasoning"
    is_mcqa = workload == "domain_adaptation_mcqa"

    # Base item capability logits by workload.
    logits = np.zeros(len(items), dtype=float)
    logits = np.where(
        is_factual,
        2.15 - 1.30 * difficulty,
        logits,
    )
    logits = np.where(
        is_reasoning,
        0.45 - 1.35 * difficulty - 0.55 * reasoning_depth,
        logits,
    )
    logits = np.where(
        is_mcqa,
        0.10 - 1.20 * difficulty - 1.25 * domain_shift,
        logits,
    )

    # Workload x reasoning effort interaction.
    factual_effort_delta = {
        "none": np.zeros_like(difficulty),
        "low": np.full_like(difficulty, 0.02),
        "medium": np.full_like(difficulty, 0.01),
        "high": -0.09 - 0.11 * (1.0 - difficulty),
    }[effort]
    reasoning_effort_scale = {
        "none": 0.0,
        "low": 0.90,
        "medium": 1.62,
        "high": 1.78,
    }[effort]
    mcqa_effort_scale = {
        "none": 0.0,
        "low": 0.28,
        "medium": 0.42,
        "high": 0.45,
    }[effort]

    logits += np.where(is_factual, factual_effort_delta, 0.0)
    logits += np.where(
        is_reasoning,
        reasoning_effort_scale * (0.55 + 0.85 * reasoning_depth),
        0.0,
    )
    logits += np.where(
        is_mcqa,
        mcqa_effort_scale * (0.50 + 0.60 * reasoning_depth),
        0.0,
    )

    # LoRA rank x alpha_ratio x quantization x learning_rate interaction.
    log2_rank = float(np.log2(rank))
    quant_lr_base = {
        "bf16": 1.8e-4,
        "int4_ptq": 2.35e-4,
        "int4_qat": 2.1e-4,
    }[quantization]
    lr_opt = (
        quant_lr_base
        * ((16.0 / rank) ** 0.24)
        * ((2.0 / alpha_ratio) ** 0.14)
    )
    lr_log_diff = float(np.log10(learning_rate) - np.log10(lr_opt))
    lr_quality = float(np.exp(-0.5 * (lr_log_diff / 0.40) ** 2))
    rank_capacity = float(
        np.clip(1.16 - 0.105 * ((log2_rank - 5.15) ** 2), 0.30, 1.16)
    )
    alpha_factor = 0.90 + 0.10 * min(alpha_ratio / 2.0, 1.0)
    lora_score = rank_capacity * alpha_factor * lr_quality

    high_lr_excess = max(0.0, float(np.log10(learning_rate) - np.log10(3.8e-4)))
    high_rank_excess = max(0.0, log2_rank - 4.0)
    overfit_penalty = 1.15 * high_lr_excess * (0.25 + high_rank_excess)

    logits += np.where(
        is_mcqa,
        2.15 * lora_score * (0.45 + 0.85 * domain_shift)
        - 0.85 * overfit_penalty,
        0.0,
    )
    logits += np.where(
        is_reasoning,
        0.55 * lora_score * (0.40 + 0.60 * domain_shift)
        - 0.45 * overfit_penalty,
        0.0,
    )
    logits += np.where(
        is_factual,
        0.25 * lora_score * (0.35 + 0.45 * domain_shift)
        - 0.65 * overfit_penalty,
        0.0,
    )

    # Decoding temperature and top_p interaction (amplified over longer CoT chains).
    effort_chain_factor = {
        "none": 0.85,
        "low": 1.00,
        "medium": 1.22,
        "high": 1.38,
    }[effort]
    greedy_dip = 0.03 * max(0.0, 0.03 - temperature) / 0.03
    temp_excess = max(0.0, temperature - 0.05)
    temp_penalty = (0.38 * temp_excess + 0.55 * (temp_excess**2)) * (
        0.50 + 0.90 * temp_sensitivity
    )
    narrow_top_p = max(0.0, 0.72 - top_p)
    tail_top_p = max(0.0, top_p - 0.86)
    top_p_penalty = (
        np.where(is_reasoning, 1.8 * narrow_top_p, 0.55 * narrow_top_p)
        + 1.95 * tail_top_p * (0.45 + temperature) * temp_sensitivity
    )
    logits -= (
        effort_chain_factor * (temp_penalty + top_p_penalty)
        + np.where(is_reasoning, greedy_dip, 0.0)
    )

    # Quantization accuracy trade-off (bf16 > int4_qat > int4_ptq).
    quant_delta = {
        "bf16": 0.0,
        "int4_ptq": -0.140,
        "int4_qat": -0.095,
    }[quantization]
    logits += quant_delta * (0.85 + 0.30 * difficulty)

    # The simulator assumes equal accuracy across backends.
    clipped_logits = np.clip(logits, -12.0, 12.0)
    p_correct = 1.0 / (1.0 + np.exp(-clipped_logits))
    error_rate = float(np.mean(1.0 - p_correct))
    accuracy = 1.0 - error_rate

    # Assumed token usage, serving and training costs, latency, and VRAM.
    hidden_tokens = _EFFORT_HIDDEN_TOKENS[effort] * (
        0.90 + 0.25 * reasoning_depth
    )
    visible_tokens = base_output_tokens * (1.0 + 0.08 * temperature)
    total_output_tokens = visible_tokens + hidden_tokens
    hidden_token_share = float(
        np.sum(hidden_tokens) / np.sum(total_output_tokens)
    )

    input_cost_1k = float(np.mean(prompt_tokens)) * 0.0006
    output_cost_1k = float(np.mean(total_output_tokens)) * 0.0026
    dispatch_overhead_1k = 0.18
    serving_cost_1k = (
        input_cost_1k + output_cost_1k + dispatch_overhead_1k
    ) * _QUANT_SERVING_COST_FACTOR[quantization]

    rank_train_factor = 0.22 + 0.78 * ((rank / 16.0) ** 0.72)
    amortized_train_cost_1k = (
        _QUANT_TRAIN_COST_USD[quantization]
        * _BACKEND_TRAIN_COST_FACTOR[backend]
        * rank_train_factor
    )
    cost_per_1k_usd = float(serving_cost_1k + amortized_train_cost_1k)

    quant_latency = _QUANT_LATENCY_FACTOR[quantization]
    prefill_ms = (45.0 + 0.14 * prompt_tokens) * quant_latency
    decode_ms = total_output_tokens * 6.2 * quant_latency
    p95_latency_ms = float(np.percentile(prefill_ms + decode_ms, 95))

    vram_rank_slope = 0.08 if backend == "unsloth" else 0.16
    vram_gib = float(
        _VRAM_BASE_GIB[(backend, quantization)]
        + (rank - 16) * vram_rank_slope
    )

    return {
        "error_rate": error_rate,
        "accuracy": accuracy,
        "cost_per_1k_usd": cost_per_1k_usd,
        "p95_latency_ms": p95_latency_ms,
        "vram_gib": vram_gib,
        "hidden_token_share": hidden_token_share,
    }


def evaluate_llm_cv(
    split: LLMCohortSplit,
    params: dict[str, Any],
    *,
    seed: int,
    cv_folds: int,
) -> dict[str, float]:
    """Average simulator estimates over workload-stratified scoring batches.

    Each selection item in ``train_items`` is scored once. No fold trains a
    model; the reported standard deviations describe variation across batches.
    """

    splitter = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=seed,
    )
    fold_metrics = [
        evaluate_llm_items(split.train_items.iloc[valid_idx], params)
        for _, valid_idx in splitter.split(
            split.train_items,
            split.train_items["workload"],
        )
    ]
    errors = np.array([m["error_rate"] for m in fold_metrics], dtype=float)
    costs = np.array([m["cost_per_1k_usd"] for m in fold_metrics], dtype=float)
    return {
        "error_rate": float(errors.mean()),
        "accuracy": float(1.0 - errors.mean()),
        "cost_per_1k_usd": float(costs.mean()),
        "p95_latency_ms": float(
            np.mean([m["p95_latency_ms"] for m in fold_metrics])
        ),
        "vram_gib": float(np.mean([m["vram_gib"] for m in fold_metrics])),
        "hidden_token_share": float(
            np.mean([m["hidden_token_share"] for m in fold_metrics])
        ),
        "cv_error_std": float(errors.std(ddof=0)),
        "cv_cost_std": float(costs.std(ddof=0)),
    }


def pareto_mask_2d(errors: np.ndarray, costs: np.ndarray) -> np.ndarray:
    """Return exact non-dominated mask for 2D minimization, deduplicating ties."""

    err = np.asarray(errors, dtype=float)
    cost = np.asarray(costs, dtype=float)
    if err.ndim != 1 or cost.ndim != 1 or len(err) != len(cost):
        raise ValueError("errors and costs must be 1D arrays of equal length.")
    mask = np.zeros(len(err), dtype=bool)
    if len(err) == 0:
        return mask

    finite = np.isfinite(err) & np.isfinite(cost)
    valid_indices = np.flatnonzero(finite)
    if len(valid_indices) == 0:
        return mask

    # Sort by error ascending, then cost ascending, preserving original index on ties.
    order = np.lexsort(
        (valid_indices, cost[valid_indices], err[valid_indices])
    )
    sorted_indices = valid_indices[order]
    min_cost = float("inf")
    for idx in sorted_indices:
        current_cost = float(cost[idx])
        if current_cost < min_cost:
            mask[idx] = True
            min_cost = current_cost
    return mask


def compute_hypervolume_2d(
    errors: np.ndarray,
    costs: np.ndarray,
    *,
    ref_error: float = HV_REF_ERROR,
    ref_cost: float = HV_REF_COST,
) -> float:
    """Compute exact 2D dominated hypervolume for minimizing (error, cost)."""

    err = np.asarray(errors, dtype=float)
    cost = np.asarray(costs, dtype=float)
    if err.ndim != 1 or cost.ndim != 1 or len(err) != len(cost):
        raise ValueError("errors and costs must be 1D arrays of equal length.")
    if len(err) == 0:
        return 0.0

    inside = (
        np.isfinite(err)
        & np.isfinite(cost)
        & (err < ref_error)
        & (cost < ref_cost)
    )
    if not np.any(inside):
        return 0.0

    err_in = err[inside]
    cost_in = cost[inside]
    order = np.lexsort((cost_in, err_in))
    hypervolume = 0.0
    current_best_cost = float(ref_cost)
    for idx in order:
        e = float(err_in[idx])
        c = float(cost_in[idx])
        if c < current_best_cost:
            hypervolume += (ref_error - e) * (current_best_cost - c)
            current_best_cost = c
    return float(hypervolume)


def select_pareto_knee(
    pareto_df: pd.DataFrame,
    *,
    error_col: str,
    cost_col: str,
) -> int:
    """Minimize Euclidean distance to (0, 0) after min-max scaling each axis.

    A constant axis contributes zero. Return the first closest row's position.
    """

    if pareto_df.empty:
        raise ValueError("pareto_df must not be empty.")
    errors = pareto_df[error_col].to_numpy(dtype=float)
    costs = pareto_df[cost_col].to_numpy(dtype=float)
    norm_error = _min_max(errors)
    norm_cost = _min_max(costs)
    distances = np.hypot(norm_error, norm_cost)
    return int(np.argmin(distances))


def run_llm_baseline(
    split: LLMCohortSplit,
    config: LLMParetoConfig,
    *,
    seed: int,
) -> LLMParetoRun:
    """Evaluate the untuned Baseline configuration on CV and holdout."""

    started = perf_counter()
    cv_metrics = evaluate_llm_cv(
        split,
        BASELINE_PARAMS,
        seed=seed,
        cv_folds=config.cv_folds,
    )
    search_seconds = perf_counter() - started
    holdout_metrics = evaluate_llm_items(split.holdout_items, BASELINE_PARAMS)

    cv_hv = compute_hypervolume_2d(
        np.array([cv_metrics["error_rate"]]),
        np.array([cv_metrics["cost_per_1k_usd"]]),
        ref_error=config.hv_ref_error,
        ref_cost=config.hv_ref_cost,
    )
    holdout_hv = compute_hypervolume_2d(
        np.array([holdout_metrics["error_rate"]]),
        np.array([holdout_metrics["cost_per_1k_usd"]]),
        ref_error=config.hv_ref_error,
        ref_cost=config.hv_ref_cost,
    )

    cv_row = {
        "method": "Baseline",
        "seed": seed,
        "evaluation_kind": LLMParetoRun.evaluation_kind,
        "trial": 1,
        "cv_error_rate": cv_metrics["error_rate"],
        "cv_accuracy": cv_metrics["accuracy"],
        "cv_cost_per_1k_usd": cv_metrics["cost_per_1k_usd"],
        "cv_error_std": cv_metrics["cv_error_std"],
        "cv_cost_std": cv_metrics["cv_cost_std"],
        "cv_p95_latency_ms": cv_metrics["p95_latency_ms"],
        "cv_vram_gib": cv_metrics["vram_gib"],
        "cv_hidden_token_share": cv_metrics["hidden_token_share"],
        "is_cv_pareto": True,
        "is_knee": True,
        "eval_seconds": search_seconds,
        **BASELINE_PARAMS,
    }
    holdout_row = {
        "method": "Baseline",
        "seed": seed,
        "evaluation_kind": LLMParetoRun.evaluation_kind,
        "trial": 1,
        "cv_error_rate": cv_metrics["error_rate"],
        "cv_accuracy": cv_metrics["accuracy"],
        "cv_cost_per_1k_usd": cv_metrics["cost_per_1k_usd"],
        "holdout_error_rate": holdout_metrics["error_rate"],
        "holdout_accuracy": holdout_metrics["accuracy"],
        "holdout_cost_per_1k_usd": holdout_metrics["cost_per_1k_usd"],
        "holdout_p95_latency_ms": holdout_metrics["p95_latency_ms"],
        "holdout_vram_gib": holdout_metrics["vram_gib"],
        "holdout_hidden_token_share": holdout_metrics["hidden_token_share"],
        "is_holdout_pareto": True,
        "is_knee": True,
        **BASELINE_PARAMS,
    }
    return LLMParetoRun(
        method="Baseline",
        seed=seed,
        n_trials=1,
        cv_eval_count=config.cv_folds,
        holdout_eval_count=1,
        cv_hypervolume=cv_hv,
        holdout_hypervolume=holdout_hv,
        cv_pareto_size=1,
        holdout_pareto_size=1,
        knee_trial=1,
        knee_params=dict(BASELINE_PARAMS),
        knee_cv_error=cv_metrics["error_rate"],
        knee_cv_cost=cv_metrics["cost_per_1k_usd"],
        knee_holdout_error=holdout_metrics["error_rate"],
        knee_holdout_accuracy=holdout_metrics["accuracy"],
        knee_holdout_cost=holdout_metrics["cost_per_1k_usd"],
        knee_holdout_p95_latency_ms=holdout_metrics["p95_latency_ms"],
        knee_holdout_vram_gib=holdout_metrics["vram_gib"],
        knee_holdout_hidden_token_share=holdout_metrics["hidden_token_share"],
        search_seconds=search_seconds,
        trials=pd.DataFrame(),
        cv_pareto=pd.DataFrame([cv_row]),
        holdout_pareto=pd.DataFrame([holdout_row]),
        study=None,
    )


def run_llm_pareto_search(
    method: str,
    split: LLMCohortSplit,
    config: LLMParetoConfig,
    *,
    seed: int,
) -> LLMParetoRun:
    """Select the knee on CV, then score each distinct CV Pareto candidate once.

    The holdout frontier contains only non-dominated points. A knee dominated
    on holdout is still identified by ``knee_trial`` and the trial history.
    """

    if method not in LLM_METHODS:
        raise ValueError(
            f"Unknown method {method!r}; choose one of {LLM_METHODS}."
        )
    if method == "Grid":
        config.validate_grid()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = _make_llm_sampler(method, config, seed)
    study = optuna.create_study(
        study_name=f"llm-pareto-{method}-seed-{seed}",
        directions=("minimize", "minimize"),
        sampler=sampler,
    )

    def objective(trial: optuna.Trial) -> tuple[float, float]:
        params = _suggest_llm_params(trial, config)
        eval_started = perf_counter()
        cv_metrics = evaluate_llm_cv(
            split,
            params,
            seed=seed,
            cv_folds=config.cv_folds,
        )
        eval_seconds = perf_counter() - eval_started
        trial.set_user_attr("cv_accuracy", cv_metrics["accuracy"])
        trial.set_user_attr("cv_error_std", cv_metrics["cv_error_std"])
        trial.set_user_attr("cv_cost_std", cv_metrics["cv_cost_std"])
        trial.set_user_attr("cv_p95_latency_ms", cv_metrics["p95_latency_ms"])
        trial.set_user_attr("cv_vram_gib", cv_metrics["vram_gib"])
        trial.set_user_attr(
            "cv_hidden_token_share",
            cv_metrics["hidden_token_share"],
        )
        trial.set_user_attr("eval_seconds", eval_seconds)
        return cv_metrics["error_rate"], cv_metrics["cost_per_1k_usd"]

    started = perf_counter()
    study.optimize(
        objective,
        n_trials=config.n_trials,
        n_jobs=1,
        show_progress_bar=False,
    )
    search_seconds = perf_counter() - started

    complete = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
        and trial.values is not None
    ]
    if len(complete) != config.n_trials:
        raise RuntimeError(
            f"{method} completed {len(complete)}/{config.n_trials} trials."
        )

    trial_rows: list[dict[str, Any]] = []
    for trial_number, trial in enumerate(complete, start=1):
        params = _normalize_params(trial.params)
        trial_rows.append(
            {
                "method": method,
                "seed": seed,
                "evaluation_kind": LLMParetoRun.evaluation_kind,
                "trial": trial_number,
                "cv_error_rate": float(trial.values[0]),
                "cv_accuracy": float(trial.user_attrs["cv_accuracy"]),
                "cv_cost_per_1k_usd": float(trial.values[1]),
                "cv_error_std": float(trial.user_attrs["cv_error_std"]),
                "cv_cost_std": float(trial.user_attrs["cv_cost_std"]),
                "cv_p95_latency_ms": float(
                    trial.user_attrs["cv_p95_latency_ms"]
                ),
                "cv_vram_gib": float(trial.user_attrs["cv_vram_gib"]),
                "cv_hidden_token_share": float(
                    trial.user_attrs["cv_hidden_token_share"]
                ),
                "is_cv_pareto": False,
                "eval_seconds": float(trial.user_attrs["eval_seconds"]),
                **params,
            }
        )

    trials_df = pd.DataFrame(trial_rows)
    cv_mask = pareto_mask_2d(
        trials_df["cv_error_rate"].to_numpy(),
        trials_df["cv_cost_per_1k_usd"].to_numpy(),
    )
    trials_df["is_cv_pareto"] = cv_mask
    cv_pareto = (
        trials_df.loc[cv_mask]
        .sort_values(["cv_error_rate", "cv_cost_per_1k_usd"])
        .reset_index(drop=True)
    )
    cv_hv = compute_hypervolume_2d(
        cv_pareto["cv_error_rate"].to_numpy(),
        cv_pareto["cv_cost_per_1k_usd"].to_numpy(),
        ref_error=config.hv_ref_error,
        ref_cost=config.hv_ref_cost,
    )

    # Select knee strictly on CV metrics before touching holdout_items.
    knee_pos = select_pareto_knee(
        cv_pareto,
        error_col="cv_error_rate",
        cost_col="cv_cost_per_1k_usd",
    )
    knee_cv_row = cv_pareto.iloc[knee_pos]
    knee_trial = int(knee_cv_row["trial"])
    knee_params = _extract_params(knee_cv_row)
    trials_df["is_knee"] = trials_df["trial"] == knee_trial
    cv_pareto["is_knee"] = cv_pareto["trial"] == knee_trial

    # Evaluate each unique CV-Pareto configuration ONCE on holdout_items.
    holdout_cache: dict[str, dict[str, float]] = {}
    evaluated_rows: list[dict[str, Any]] = []
    for _, row in cv_pareto.iterrows():
        row_params = _extract_params(row)
        param_key = json.dumps(row_params, sort_keys=True)
        if param_key not in holdout_cache:
            holdout_cache[param_key] = evaluate_llm_items(
                split.holdout_items,
                row_params,
            )
        holdout_metrics = holdout_cache[param_key]
        evaluated_rows.append(
            {
                "method": method,
                "seed": seed,
                "evaluation_kind": LLMParetoRun.evaluation_kind,
                "trial": int(row["trial"]),
                "cv_error_rate": float(row["cv_error_rate"]),
                "cv_accuracy": float(row["cv_accuracy"]),
                "cv_cost_per_1k_usd": float(row["cv_cost_per_1k_usd"]),
                "holdout_error_rate": holdout_metrics["error_rate"],
                "holdout_accuracy": holdout_metrics["accuracy"],
                "holdout_cost_per_1k_usd": holdout_metrics["cost_per_1k_usd"],
                "holdout_p95_latency_ms": holdout_metrics["p95_latency_ms"],
                "holdout_vram_gib": holdout_metrics["vram_gib"],
                "holdout_hidden_token_share": (
                    holdout_metrics["hidden_token_share"]
                ),
                "is_holdout_pareto": False,
                "is_knee": bool(row["is_knee"]),
                **row_params,
            }
        )

    evaluated_df = pd.DataFrame(evaluated_rows)
    holdout_mask = pareto_mask_2d(
        evaluated_df["holdout_error_rate"].to_numpy(),
        evaluated_df["holdout_cost_per_1k_usd"].to_numpy(),
    )
    evaluated_df["is_holdout_pareto"] = holdout_mask
    holdout_pareto = (
        evaluated_df.loc[holdout_mask]
        .sort_values(["holdout_error_rate", "holdout_cost_per_1k_usd"])
        .reset_index(drop=True)
    )
    holdout_hv = compute_hypervolume_2d(
        holdout_pareto["holdout_error_rate"].to_numpy(),
        holdout_pareto["holdout_cost_per_1k_usd"].to_numpy(),
        ref_error=config.hv_ref_error,
        ref_cost=config.hv_ref_cost,
    )

    knee_holdout = holdout_cache[json.dumps(knee_params, sort_keys=True)]
    return LLMParetoRun(
        method=method,
        seed=seed,
        n_trials=config.n_trials,
        cv_eval_count=config.n_trials * config.cv_folds,
        holdout_eval_count=len(holdout_cache),
        cv_hypervolume=cv_hv,
        holdout_hypervolume=holdout_hv,
        cv_pareto_size=len(cv_pareto),
        holdout_pareto_size=len(holdout_pareto),
        knee_trial=knee_trial,
        knee_params=knee_params,
        knee_cv_error=float(knee_cv_row["cv_error_rate"]),
        knee_cv_cost=float(knee_cv_row["cv_cost_per_1k_usd"]),
        knee_holdout_error=knee_holdout["error_rate"],
        knee_holdout_accuracy=knee_holdout["accuracy"],
        knee_holdout_cost=knee_holdout["cost_per_1k_usd"],
        knee_holdout_p95_latency_ms=knee_holdout["p95_latency_ms"],
        knee_holdout_vram_gib=knee_holdout["vram_gib"],
        knee_holdout_hidden_token_share=knee_holdout["hidden_token_share"],
        search_seconds=search_seconds,
        trials=trials_df,
        cv_pareto=cv_pareto,
        holdout_pareto=holdout_pareto,
        study=study,
    )


def run_llm_pareto_benchmark(
    config: LLMParetoConfig,
    *,
    methods: Iterable[str] | None = None,
) -> LLMParetoBenchmarkResult:
    """Compare optimizers using the same splits and number of scoring batches."""

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    selected_methods = config.methods if methods is None else tuple(methods)
    if not selected_methods:
        raise ValueError("At least one method must be selected.")
    if len(selected_methods) != len(set(selected_methods)):
        raise ValueError("Duplicate methods are not allowed.")
    unknown = set(selected_methods) - set(LLM_METHODS)
    if unknown:
        raise ValueError(f"Unknown methods: {sorted(unknown)}")
    if "Grid" in selected_methods:
        config.validate_grid()

    effective_config = replace(config, methods=selected_methods)
    cohort = load_llm_cohort(n_items=effective_config.n_items)
    runs: list[LLMParetoRun] = []
    for seed in effective_config.seeds:
        split = split_llm_cohort(
            cohort,
            seed=seed,
            test_size=effective_config.test_size,
        )
        runs.append(run_llm_baseline(split, effective_config, seed=seed))
        for method in selected_methods:
            runs.append(
                run_llm_pareto_search(
                    method,
                    split,
                    effective_config,
                    seed=seed,
                )
            )
    return LLMParetoBenchmarkResult(
        cohort=cohort,
        config=effective_config,
        runs=runs,
    )


def analyze_llm_regimes(
    cohort: LLMTaskCohort,
    *,
    seed: int = 42,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Explore the simulator's workload and backend assumptions on selection items."""

    selection = split_llm_cohort(cohort, seed=seed, test_size=test_size).train_items

    workload_rows: list[dict[str, Any]] = []
    fixed_lora = {
        "backend": "unsloth",
        "quantization": "bf16",
        "lora_rank": 16,
        "lora_alpha_ratio": 2.0,
        "learning_rate": 2e-4,
        "temperature": 0.2,
        "top_p": 0.95,
    }
    for workload in WORKLOADS:
        subset = selection.loc[selection["workload"] == workload]
        for effort in REASONING_EFFORTS:
            metrics = evaluate_llm_items(
                subset,
                {**fixed_lora, "reasoning_effort": effort},
            )
            workload_rows.append(
                {
                    "workload": workload,
                    "reasoning_effort": effort,
                    "accuracy": metrics["accuracy"],
                    "error_rate": metrics["error_rate"],
                    "cost_per_1k_usd": metrics["cost_per_1k_usd"],
                    "p95_latency_ms": metrics["p95_latency_ms"],
                    "hidden_token_share": metrics["hidden_token_share"],
                }
            )

    lora_rows: list[dict[str, Any]] = []
    fixed_decoding = {
        "lora_rank": 16,
        "lora_alpha_ratio": 2.0,
        "learning_rate": 2e-4,
        "reasoning_effort": "low",
        "temperature": 0.2,
        "top_p": 0.95,
    }
    for backend in BACKENDS:
        for quantization in QUANTIZATIONS:
            metrics = evaluate_llm_items(
                selection,
                {
                    **fixed_decoding,
                    "backend": backend,
                    "quantization": quantization,
                },
            )
            lora_rows.append(
                {
                    "backend": backend,
                    "quantization": quantization,
                    "accuracy": metrics["accuracy"],
                    "error_rate": metrics["error_rate"],
                    "cost_per_1k_usd": metrics["cost_per_1k_usd"],
                    "p95_latency_ms": metrics["p95_latency_ms"],
                    "vram_gib": metrics["vram_gib"],
                }
            )

    return pd.DataFrame(workload_rows), pd.DataFrame(lora_rows)


def _suggest_llm_params(
    trial: optuna.Trial,
    config: LLMParetoConfig,
) -> dict[str, Any]:
    return {
        "backend": trial.suggest_categorical("backend", BACKENDS),
        "lora_rank": int(trial.suggest_categorical("lora_rank", LORA_RANKS)),
        "lora_alpha_ratio": float(
            trial.suggest_categorical("lora_alpha_ratio", LORA_ALPHA_RATIOS)
        ),
        "learning_rate": float(
            trial.suggest_float(
                "learning_rate",
                config.min_learning_rate,
                config.max_learning_rate,
                log=True,
            )
        ),
        "quantization": trial.suggest_categorical(
            "quantization",
            QUANTIZATIONS,
        ),
        "reasoning_effort": trial.suggest_categorical(
            "reasoning_effort",
            REASONING_EFFORTS,
        ),
        "temperature": float(
            trial.suggest_float(
                "temperature",
                config.min_temperature,
                config.max_temperature,
            )
        ),
        "top_p": float(
            trial.suggest_float(
                "top_p",
                config.min_top_p,
                config.max_top_p,
            )
        ),
    }


def _make_llm_sampler(
    method: str,
    config: LLMParetoConfig,
    seed: int,
) -> optuna.samplers.BaseSampler:
    if method == "Grid":
        return optuna.samplers.GridSampler(config.grid_space, seed=seed)
    if method == "Random":
        return optuna.samplers.RandomSampler(seed=seed)
    if method == "NSGA-II":
        population_size = max(4, min(8, config.n_trials // 4))
        return optuna.samplers.NSGAIISampler(
            population_size=population_size,
            seed=seed,
        )
    if method == "MOTPE":
        startup = max(4, min(8, config.n_trials // 4))
        return optuna.samplers.TPESampler(
            seed=seed,
            multivariate=False,
            n_startup_trials=startup,
        )
    raise ValueError(f"Unknown method {method!r}; choose one of {LLM_METHODS}.")


def _validate_params(params: dict[str, Any]) -> dict[str, Any]:
    missing = [key for key in PARAM_KEYS if key not in params]
    if missing:
        raise ValueError(f"Missing LLM parameters: {missing}")
    normalized = _normalize_params(params)
    if normalized["backend"] not in BACKENDS:
        raise ValueError(f"Unknown backend {normalized['backend']!r}.")
    if normalized["quantization"] not in QUANTIZATIONS:
        raise ValueError(
            f"Unknown quantization {normalized['quantization']!r}."
        )
    if normalized["reasoning_effort"] not in REASONING_EFFORTS:
        raise ValueError(
            f"Unknown reasoning_effort {normalized['reasoning_effort']!r}."
        )
    if normalized["lora_rank"] <= 0:
        raise ValueError("lora_rank must be positive.")
    if normalized["lora_alpha_ratio"] <= 0.0:
        raise ValueError("lora_alpha_ratio must be positive.")
    if normalized["learning_rate"] <= 0.0:
        raise ValueError("learning_rate must be positive.")
    if not 0.0 <= normalized["temperature"] <= 2.0:
        raise ValueError("temperature must be between 0.0 and 2.0.")
    if not 0.0 < normalized["top_p"] <= 1.0:
        raise ValueError("top_p must be in (0.0, 1.0].")
    return normalized


def _normalize_params(params: dict[str, Any]) -> dict[str, Any]:
    return {
        "backend": str(params["backend"]),
        "lora_rank": int(params["lora_rank"]),
        "lora_alpha_ratio": float(params["lora_alpha_ratio"]),
        "learning_rate": float(params["learning_rate"]),
        "quantization": str(params["quantization"]),
        "reasoning_effort": str(params["reasoning_effort"]),
        "temperature": float(params["temperature"]),
        "top_p": float(params["top_p"]),
    }


def _extract_params(row: pd.Series) -> dict[str, Any]:
    return _normalize_params({key: row[key] for key in PARAM_KEYS})


def _cohort_digest(items: pd.DataFrame) -> str:
    payload = items.to_csv(index=False, float_format="%.6f", lineterminator="\n")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _min_max(values: np.ndarray) -> np.ndarray:
    spread = float(np.max(values) - np.min(values))
    if spread <= 0.0:
        return np.zeros_like(values, dtype=float)
    return (values - np.min(values)) / spread


def _ci95(values: pd.Series) -> float:
    if len(values) < 2:
        return float("nan")
    critical_value = t.ppf(0.975, df=len(values) - 1)
    return float(critical_value * values.std(ddof=1) / np.sqrt(len(values)))
