from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from hpo_lab import (
    BACKENDS,
    ExperimentConfig,
    LLM_METHODS,
    QUANTIZATIONS,
    WORKLOADS,
    LLMCohortSplit,
    LLMParetoBenchmarkResult,
    LLMParetoConfig,
    analyze_llm_regimes,
    compute_hypervolume_2d,
    evaluate_llm_items,
    load_llm_cohort,
    pareto_mask_2d,
    run_benchmark,
    run_llm_pareto_benchmark,
    run_llm_pareto_search,
    select_pareto_knee,
    split_llm_cohort,
)
from hpo_lab.cli import main as cli_main
from hpo_lab.llm_pareto import PARAM_KEYS
from hpo_lab.plots import (
    plot_headline_summary,
    plot_llm_hypervolume_ci,
    plot_llm_pareto_frontier,
    plot_llm_workload_decomposition,
)


@pytest.fixture(scope="module")
def llm_smoke_config() -> LLMParetoConfig:
    return LLMParetoConfig.for_mode("smoke")


@pytest.fixture(scope="module")
def llm_smoke_result(
    llm_smoke_config: LLMParetoConfig,
) -> LLMParetoBenchmarkResult:
    return run_llm_pareto_benchmark(llm_smoke_config)


# ---------------------------------------------------------------------------
# 1. Config invariants (smoke, quick, full)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ("smoke", "quick", "full"))
def test_llm_config_grid_matches_trial_budget(mode: str) -> None:
    config = LLMParetoConfig.for_mode(mode)  # type: ignore[arg-type]

    assert config.mode == mode
    assert config.grid_size == config.n_trials
    assert config.methods == LLM_METHODS
    assert config.cv_folds >= 2
    assert len(config.seeds) >= 2


def test_llm_config_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="Unknown mode"):
        LLMParetoConfig.for_mode("overnight")  # type: ignore[arg-type]


def test_repeated_seeds_cannot_inflate_simulation_sample_size(llm_smoke_config) -> None:
    with pytest.raises(ValueError, match="duplicate seeds"):
        replace(llm_smoke_config, seeds=(17, 17))


@pytest.mark.parametrize(
    "override",
    [
        {"grid_learning_rates": (1e-5,)},
        {"grid_temperatures": (1.1,)},
        {"grid_top_ps": (0.59,)},
        {"grid_top_ps": (np.nan,)},
        {"max_temperature": 0.1},
        {"grid_backends": ("hf_peft", "unknown")},
        {"grid_quantizations": ("bf16", "int8")},
        {"grid_reasoning_efforts": ("none", "low", "extreme")},
        {"grid_lora_ranks": (12,)},
        {"grid_lora_alpha_ratios": (3.0,)},
        {"grid_backends": ("hf_peft", "hf_peft")},
    ],
)
def test_grid_rejects_invalid_points_even_when_trial_counts_match(
    llm_smoke_config: LLMParetoConfig,
    override: dict,
) -> None:
    config = replace(llm_smoke_config, **override)
    with pytest.raises(ValueError, match="Grid"):
        run_llm_pareto_benchmark(config, methods=("Grid",))


def test_llm_config_from_env_reads_mode_and_rejects_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HPO_MODE", raising=False)
    assert LLMParetoConfig.from_env(default="smoke").mode == "smoke"

    monkeypatch.setenv("HPO_MODE", "FULL")
    assert LLMParetoConfig.from_env().mode == "full"

    monkeypatch.setenv("HPO_MODE", "invalid")
    with pytest.raises(ValueError, match="HPO_MODE"):
        LLMParetoConfig.from_env()


# ---------------------------------------------------------------------------
# 2. Item cohort & zero-leakage invariance
# ---------------------------------------------------------------------------


def test_llm_cohort_is_deterministic_and_balanced() -> None:
    first = load_llm_cohort()
    second = load_llm_cohort()
    other = load_llm_cohort(cohort_seed=19)

    assert first.digest == second.digest
    assert other.cohort_seed == 19
    assert other.digest != first.digest
    pd.testing.assert_frame_equal(first.items, second.items)
    expected_workloads = {
        "short_factual",
        "multi_step_reasoning",
        "domain_adaptation_mcqa",
    }
    assert set(WORKLOADS) == expected_workloads
    assert set(first.items["workload"]) == expected_workloads
    counts = first.items["workload"].value_counts()
    assert (counts == len(first.items) // len(WORKLOADS)).all()

    with pytest.raises(ValueError, match="multiple of 3"):
        load_llm_cohort(n_items=10)


def test_split_llm_cohort_is_disjoint_and_stratified() -> None:
    cohort = load_llm_cohort()
    split = split_llm_cohort(cohort, seed=17, test_size=0.2)

    train_ids = set(split.train_items["item_id"])
    holdout_ids = set(split.holdout_items["item_id"])
    assert train_ids.isdisjoint(holdout_ids)
    assert train_ids | holdout_ids == set(cohort.items["item_id"])

    expected_holdout = round(len(cohort.items) * 0.2) // len(WORKLOADS)
    expected_train = (len(cohort.items) // len(WORKLOADS)) - expected_holdout
    assert split.train_items["workload"].value_counts().eq(expected_train).all()
    assert (
        split.holdout_items["workload"].value_counts().eq(expected_holdout).all()
    )


def test_holdout_mutation_never_leaks_into_cv_search_or_knee(
    llm_smoke_config: LLMParetoConfig,
) -> None:
    cohort = load_llm_cohort(n_items=llm_smoke_config.n_items)
    split = split_llm_cohort(
        cohort,
        seed=17,
        test_size=llm_smoke_config.test_size,
    )

    mutated_holdout = split.holdout_items.copy()
    mutated_holdout["difficulty"] = np.clip(
        1.0 - mutated_holdout["difficulty"].iloc[::-1].to_numpy(),
        0.0,
        1.0,
    )
    mutated_holdout["reasoning_depth"] = np.clip(
        mutated_holdout["reasoning_depth"] * 0.25,
        0.0,
        1.0,
    )
    mutated_holdout["prompt_tokens"] = mutated_holdout["prompt_tokens"] * 3
    mutated_holdout["base_output_tokens"] = (
        mutated_holdout["base_output_tokens"] * 4
    )
    mutated_split = LLMCohortSplit(
        train_items=split.train_items.copy(),
        holdout_items=mutated_holdout,
        seed=split.seed,
    )

    original_run = run_llm_pareto_search(
        "MOTPE",
        split,
        llm_smoke_config,
        seed=17,
    )
    mutated_run = run_llm_pareto_search(
        "MOTPE",
        mutated_split,
        llm_smoke_config,
        seed=17,
    )

    pd.testing.assert_frame_equal(
        original_run.trials.drop(columns=["eval_seconds"]),
        mutated_run.trials.drop(columns=["eval_seconds"]),
    )
    pd.testing.assert_frame_equal(
        original_run.cv_pareto.drop(columns=["eval_seconds"]),
        mutated_run.cv_pareto.drop(columns=["eval_seconds"]),
    )
    assert original_run.cv_hypervolume == mutated_run.cv_hypervolume
    assert original_run.knee_trial == mutated_run.knee_trial
    assert original_run.knee_params == mutated_run.knee_params
    assert original_run.knee_cv_error == mutated_run.knee_cv_error
    assert original_run.knee_cv_cost == mutated_run.knee_cv_cost

    # Sanity check: the mutation meaningfully altered holdout metrics.
    assert original_run.knee_holdout_cost != mutated_run.knee_holdout_cost
    assert original_run.holdout_hypervolume != mutated_run.holdout_hypervolume


# ---------------------------------------------------------------------------
# 3. Exact 2D Pareto & Hypervolume geometry
# ---------------------------------------------------------------------------


def test_pareto_mask_2d_filters_dominated_and_deduplicates_ties() -> None:
    errors = np.array([0.20, 0.10, 0.20, 0.25, 0.30, 0.10, 0.20, np.nan])
    costs = np.array([2.00, 4.00, 2.00, 3.00, 1.00, 4.50, 2.50, 0.50])

    mask = pareto_mask_2d(errors, costs)
    # Non-dominated unique points: (0.10, 4.00), first (0.20, 2.00), (0.30, 1.00)
    expected = np.array([True, True, False, False, True, False, False, False])
    np.testing.assert_array_equal(mask, expected)

    empty_mask = pareto_mask_2d(np.array([]), np.array([]))
    assert empty_mask.dtype == bool and len(empty_mask) == 0


def test_knee_minimizes_normalized_euclidean_distance_not_sum() -> None:
    front = pd.DataFrame(
        {"error": [0.10, 0.12, 0.25, 0.50], "cost": [5.0, 4.0, 3.0, 1.0]},
        index=[11, 15, 7, 4],
    )
    # L1 favors (0.05, 0.75); L2 favors (0.375, 0.5) after normalization.
    assert select_pareto_knee(front, error_col="error", cost_col="cost") == 2


def test_compute_hypervolume_2d_matches_closed_form_geometry() -> None:
    ref_e, ref_c = 1.0, 8.0

    # Empty array -> 0.0
    assert (
        compute_hypervolume_2d(
            np.array([]),
            np.array([]),
            ref_error=ref_e,
            ref_cost=ref_c,
        )
        == 0.0
    )

    # Single point -> (ref_e - e) * (ref_c - c)
    e1, c1 = 0.2, 5.0
    assert compute_hypervolume_2d(
        np.array([e1]),
        np.array([c1]),
        ref_error=ref_e,
        ref_cost=ref_c,
    ) == pytest.approx((ref_e - e1) * (ref_c - c1))

    # Two non-dominated points: (0.2, 5.0) and (0.4, 2.0)
    e2, c2 = 0.4, 2.0
    expected_two = (ref_e - e1) * (ref_c - c1) + (ref_e - e2) * (c1 - c2)
    assert compute_hypervolume_2d(
        np.array([e2, e1]),
        np.array([c2, c1]),
        ref_error=ref_e,
        ref_cost=ref_c,
    ) == pytest.approx(expected_two)

    # Dominated points and exact duplicates do not change hypervolume
    assert compute_hypervolume_2d(
        np.array([e1, e2, 0.35, 0.5, e1]),
        np.array([c1, c2, 5.5, 3.0, c1]),
        ref_error=ref_e,
        ref_cost=ref_c,
    ) == pytest.approx(expected_two)

    # Points on or outside reference bounds are ignored
    assert (
        compute_hypervolume_2d(
            np.array([1.0, 1.2, 0.2, np.nan]),
            np.array([2.0, 1.0, 8.0, 1.0]),
            ref_error=ref_e,
            ref_cost=ref_c,
        )
        == 0.0
    )
    assert compute_hypervolume_2d(
        np.array([e1, e2, 1.05, 0.1]),
        np.array([c1, c2, 1.0, 9.5]),
        ref_error=ref_e,
        ref_cost=ref_c,
    ) == pytest.approx(expected_two)


# ---------------------------------------------------------------------------
# 4. Equal-budget multi-seed benchmark & 95% CI
# ---------------------------------------------------------------------------


def test_equal_budget_benchmark_invariants_and_ci95(
    llm_smoke_config: LLMParetoConfig,
    llm_smoke_result: LLMParetoBenchmarkResult,
) -> None:
    expected_methods = {"Baseline", *LLM_METHODS}
    assert set(llm_smoke_result.runs_frame["method"]) == expected_methods
    assert set(llm_smoke_result.summary["method"]) == expected_methods

    for run in llm_smoke_result.runs:
        assert not run.holdout_pareto.empty
        assert len(run.holdout_pareto) == run.holdout_pareto_size
        assert run.holdout_pareto["is_holdout_pareto"].all()

        n_trials = 1 if run.method == "Baseline" else llm_smoke_config.n_trials
        assert run.cv_eval_count == n_trials * llm_smoke_config.cv_folds
        frames = [run.cv_pareto]
        if run.method == "Baseline":
            assert run.trials.empty
        else:
            assert run.trials["trial"].tolist() == list(range(1, n_trials + 1))
            frames.append(run.trials)
        for frame in frames:
            assert frame["evaluation_kind"].eq("simulated").all()
            knee = frame.loc[frame["is_knee"]]
            assert knee["trial"].tolist() == [run.knee_trial]
            assert knee.iloc[0][list(PARAM_KEYS)].to_dict() == run.knee_params

        frontier = run.holdout_pareto
        assert frontier["is_knee"].equals(frontier["trial"] == run.knee_trial)
        for row in frontier.loc[frontier["is_knee"]].itertuples():
            assert row.holdout_accuracy == pytest.approx(run.knee_holdout_accuracy)
            assert row.holdout_cost_per_1k_usd == pytest.approx(run.knee_holdout_cost)

    # Smoke uses 2 seeds (17, 42) -> Student-t CI with df=1
    assert llm_smoke_config.seeds == (17, 42)
    t_crit = float(t.ppf(0.975, df=1))
    summary = llm_smoke_result.summary.set_index("method")
    runs_df = llm_smoke_result.runs_frame

    ci_pairs = (
        ("holdout_hv_ci95", "holdout_hypervolume"),
        ("knee_holdout_accuracy_ci95", "knee_holdout_accuracy"),
        ("knee_holdout_cost_ci95", "knee_holdout_cost"),
    )
    for method, group in runs_df.groupby("method"):
        assert len(group) == 2
        for summary_col, run_col in ci_pairs:
            observed = float(summary.loc[method, summary_col])
            expected = float(
                t_crit * group[run_col].std(ddof=1) / np.sqrt(2)
            )
            assert np.isfinite(observed)
            assert observed == pytest.approx(expected)


def test_cv_knee_survives_in_trials_when_dominated_on_holdout(
    llm_smoke_result: LLMParetoBenchmarkResult,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = next(run for run in llm_smoke_result.runs if run.method == "Grid")
    split = split_llm_cohort(llm_smoke_result.cohort, seed=reference.seed)
    holdout_ids = set(split.holdout_items["item_id"])
    scored = []

    def score(items: pd.DataFrame, params: dict) -> dict[str, float]:
        metrics = evaluate_llm_items(items, params)
        if set(items["item_id"]) == holdout_ids:
            scored.append(tuple(params[key] for key in PARAM_KEYS))
            if params == reference.knee_params:
                metrics.update(error_rate=1.0, accuracy=0.0, cost_per_1k_usd=8.0)
        return metrics

    monkeypatch.setattr("hpo_lab.llm_pareto.evaluate_llm_items", score)
    run = run_llm_pareto_search(
        "Grid", split, llm_smoke_result.config, seed=reference.seed
    )
    expected = set(run.cv_pareto[list(PARAM_KEYS)].itertuples(index=False, name=None))
    assert set(scored) == expected
    assert len(scored) == len(expected) == run.holdout_eval_count
    assert run.knee_trial == reference.knee_trial
    assert run.trials.loc[run.trials["is_knee"], "trial"].tolist() == [run.knee_trial]
    assert run.knee_holdout_accuracy == 0.0
    assert run.knee_trial not in set(run.holdout_pareto["trial"])
    assert not run.holdout_pareto["is_knee"].any()


def test_benchmark_rejects_duplicate_and_unknown_methods(
    llm_smoke_config: LLMParetoConfig,
) -> None:
    with pytest.raises(ValueError, match="Duplicate methods"):
        run_llm_pareto_benchmark(
            llm_smoke_config,
            methods=("MOTPE", "MOTPE"),
        )
    with pytest.raises(ValueError, match="Unknown methods"):
        run_llm_pareto_benchmark(
            llm_smoke_config,
            methods=("CMA-ES",),
        )
    with pytest.raises(ValueError, match="At least one method"):
        run_llm_pareto_benchmark(llm_smoke_config, methods=())


def test_benchmark_is_deterministic_across_runs(
    llm_smoke_config: LLMParetoConfig,
    llm_smoke_result: LLMParetoBenchmarkResult,
) -> None:
    rerun = run_llm_pareto_benchmark(llm_smoke_config)
    pd.testing.assert_frame_equal(
        llm_smoke_result.runs_frame.drop(columns=["search_seconds"]),
        rerun.runs_frame.drop(columns=["search_seconds"]),
    )


# ---------------------------------------------------------------------------
# 5. Simulator assumptions and regime decomposition (analyze_llm_regimes)
# ---------------------------------------------------------------------------


def test_regime_analysis_ignores_holdout_items() -> None:
    cohort = load_llm_cohort()
    split = split_llm_cohort(cohort, seed=17, test_size=0.3)
    expected = analyze_llm_regimes(cohort, seed=17, test_size=0.3)
    items = cohort.items.copy()
    holdout = items["item_id"].isin(split.holdout_items["item_id"])
    items.loc[holdout, "prompt_tokens"] *= 5
    actual = analyze_llm_regimes(replace(cohort, items=items), seed=17, test_size=0.3)
    for before, after in zip(expected, actual):
        pd.testing.assert_frame_equal(before, after)


def test_regime_decomposition_reflects_simulator_assumptions() -> None:
    cohort = load_llm_cohort()
    workload_df, lora_df = analyze_llm_regimes(cohort)

    # short_factual: none -> high increases cost and hidden_token_share
    # without meaningful accuracy improvement (delta <= 0.02)
    factual = workload_df.loc[
        workload_df["workload"] == "short_factual"
    ].set_index("reasoning_effort")
    assert (
        factual.loc["high", "cost_per_1k_usd"]
        > factual.loc["none", "cost_per_1k_usd"]
    )
    assert (
        factual.loc["high", "hidden_token_share"]
        > factual.loc["none", "hidden_token_share"]
    )
    assert (
        factual.loc["high", "accuracy"] - factual.loc["none", "accuracy"]
        <= 0.02
    )

    # multi_step_reasoning: medium outperforms none in accuracy
    reasoning = workload_df.loc[
        workload_df["workload"] == "multi_step_reasoning"
    ].set_index("reasoning_effort")
    assert reasoning.loc["medium", "accuracy"] > reasoning.loc["none", "accuracy"]

    # unsloth vs hf_peft at matched quantization:
    # equal accuracy, strictly lower VRAM and cost
    lora_idx = lora_df.set_index(["backend", "quantization"])
    for quant in QUANTIZATIONS:
        hf = lora_idx.loc[("hf_peft", quant)]
        us = lora_idx.loc[("unsloth", quant)]
        assert us["accuracy"] == pytest.approx(hf["accuracy"])
        assert us["vram_gib"] < hf["vram_gib"]
        assert us["cost_per_1k_usd"] < hf["cost_per_1k_usd"]

    # Quantization accuracy ordering: bf16 > int4_qat > int4_ptq
    for backend in BACKENDS:
        assert (
            lora_idx.loc[(backend, "bf16"), "accuracy"]
            > lora_idx.loc[(backend, "int4_qat"), "accuracy"]
            > lora_idx.loc[(backend, "int4_ptq"), "accuracy"]
        )


# ---------------------------------------------------------------------------
# 6. Artifacts, plots, and CLI
# ---------------------------------------------------------------------------


def test_benchmark_save_exports_expected_artifacts(
    llm_smoke_result: LLMParetoBenchmarkResult,
    tmp_path: Path,
) -> None:
    output = llm_smoke_result.save(tmp_path)
    expected_files = {
        "runs.csv",
        "trials.csv",
        "pareto.csv",
        "summary.csv",
        "config.json",
        "environment.json",
        "knee_params.json",
    }
    assert expected_files == {path.name for path in output.iterdir()}

    frames = {path.stem: pd.read_csv(path) for path in output.glob("*.csv")}
    for frame in frames.values():
        assert set(frame["evaluation_kind"]) == {"simulated"}
    runs, trials = frames["runs"], frames["trials"]
    assert set(runs["knee_rule"]) == {"minmax_cv_error_cost_euclidean_to_ideal"}
    selected = trials.loc[trials["is_knee"], ["method", "seed", "trial"]]
    pd.testing.assert_frame_equal(
        runs.loc[runs.method != "Baseline", ["method", "seed", "knee_trial"]].reset_index(drop=True),
        selected.rename(columns={"trial": "knee_trial"}).reset_index(drop=True),
    )

    config_data = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert config_data["cohort"]["digest"] == llm_smoke_result.cohort.digest
    assert config_data["cohort"]["cohort_seed"] == 2026
    assert config_data["cohort"]["evaluation_kind"] == "simulated"
    assert config_data["cohort"]["scoring_kind"] == "expected_correctness"
    for key, choices in config_data["categorical_choices"].items():
        assert set(trials[key]).issubset(choices)
    assert set(config_data["categorical_choices"]["lora_rank"]) > set(
        config_data["experiment"]["grid_lora_ranks"]
    )
    assert config_data["experiment"] == json.loads(
        json.dumps(llm_smoke_result.config.as_dict())
    )
    environment = json.loads((output / "environment.json").read_text(encoding="utf-8"))
    assert environment["packages"]["optuna"]

    knee_data = json.loads(
        (output / "knee_params.json").read_text(encoding="utf-8")
    )
    assert len(knee_data) == len(llm_smoke_result.runs)
    for run in llm_smoke_result.runs:
        key = f"{run.method}/seed-{run.seed}"
        assert set(knee_data[key].keys()) == set(PARAM_KEYS)
        assert knee_data[key] == run.knee_params


def test_all_llm_plot_functions_return_valid_figures(
    llm_smoke_result: LLMParetoBenchmarkResult,
) -> None:
    workload_df, lora_df = analyze_llm_regimes(llm_smoke_result.cohort)
    tabular_result = run_benchmark(
        ExperimentConfig.for_mode("smoke", n_jobs=1),
        methods=("Random",),
    )

    figures: list[Figure] = []
    try:
        fig_frontier, _ = plot_llm_pareto_frontier(
            llm_smoke_result,
            method="MOTPE",
        )
        figures.append(fig_frontier)

        fig_ci, _ = plot_llm_hypervolume_ci(llm_smoke_result)
        figures.append(fig_ci)

        fig_decomp, _ = plot_llm_workload_decomposition(workload_df, lora_df)
        figures.append(fig_decomp)

        fig_headline, _ = plot_headline_summary(
            tabular_result.runs_frame,
            llm_smoke_result.runs_frame,
            llm_smoke_result.holdout_pareto_frame,
        )
        figures.append(fig_headline)

        for fig in figures:
            assert isinstance(fig, Figure)
            assert len(fig.axes) >= 1
    finally:
        for fig in figures:
            plt.close(fig)


def test_cli_llm_pareto_runs_and_writes_artifacts(
    llm_smoke_config: LLMParetoConfig,
    tmp_path: Path,
) -> None:
    exit_code = cli_main(
        [
            "llm-pareto",
            "--mode",
            "smoke",
            "--method",
            "MOTPE",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert exit_code == 0

    expected = {
        "runs.csv",
        "trials.csv",
        "pareto.csv",
        "summary.csv",
        "config.json",
        "environment.json",
        "knee_params.json",
        "llm-pareto-frontier.png",
        "llm-hypervolume-ci.png",
    }
    assert expected.issubset({path.name for path in tmp_path.iterdir()})
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert config["experiment"]["methods"] == ["MOTPE"]
    assert config["experiment"]["n_trials"] == llm_smoke_config.n_trials
    assert set(pd.read_csv(tmp_path / "summary.csv")["method"]) == {
        "Baseline",
        "MOTPE",
    }
    assert (tmp_path / "llm-pareto-frontier.png").stat().st_size > 0
    assert (tmp_path / "llm-hypervolume-ci.png").stat().st_size > 0


def test_cli_llm_pareto_rejects_invalid_method() -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli_main(
            [
                "llm-pareto",
                "--mode",
                "smoke",
                "--method",
                "CMA-ES",
            ]
        )
    assert exc_info.value.code == 2
