#!/usr/bin/env python
"""Render tracked tabular and LLM Pareto benchmarks and the headline chart."""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
import sys

from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
RUNS_PATH = ROOT / "benchmarks" / "quick" / "runs.csv"
CONFIG_PATH = ROOT / "benchmarks" / "quick" / "config.json"
ENVIRONMENT_PATH = ROOT / "benchmarks" / "quick" / "environment.json"
START = "<!-- benchmark-snapshot:start -->"
END = "<!-- benchmark-snapshot:end -->"

LLM_RUNS_PATH = ROOT / "benchmarks" / "llm_pareto" / "runs.csv"
LLM_PARETO_PATH = ROOT / "benchmarks" / "llm_pareto" / "pareto.csv"
LLM_CONFIG_PATH = ROOT / "benchmarks" / "llm_pareto" / "config.json"
LLM_ENVIRONMENT_PATH = ROOT / "benchmarks" / "llm_pareto" / "environment.json"
LLM_START = "<!-- llm-pareto-snapshot:start -->"
LLM_END = "<!-- llm-pareto-snapshot:end -->"

HEADLINE_CHART_PATH = ROOT / "pic" / "headline_pareto_benchmark.png"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_HEADLINE_CHART_BYTES = 250_000

TUNE_SHRINK_SERVE_URL = "https://github.com/hyeonsangjeon/tune-shrink-serve"
WHEN_REASONING_URL = "https://github.com/hyeonsangjeon/when-reasoning-pays-off"

GUIDANCE = {
    "en": {
        "Grid": "Small discrete spaces; transparent baseline",
        "TPE": "Mixed and conditional spaces",
        "GP": "Low-dimensional, expensive objectives",
        "CMA-ES": "Continuous parameters with interactions",
        "Random": "Space scouting and a strong baseline",
        "Baseline": "Untuned reference",
    },
    "ko": {
        "Grid": "작은 이산 공간과 투명한 기준선",
        "TPE": "혼합형·조건부 탐색공간",
        "GP": "저차원·고비용 목적함수",
        "CMA-ES": "상호작용하는 연속형 파라미터",
        "Random": "탐색 범위 점검과 강한 기준선",
        "Baseline": "튜닝하지 않은 참조점",
    },
}

LLM_GUIDANCE = {
    "en": {
        "Grid": "Compact categorical sweeps when grid_size == n_trials",
        "MOTPE": "Mixed discrete/continuous multi-objective spaces",
        "Random": "Parallelizable multi-objective scouting baseline",
        "NSGA-II": "Population-based Pareto search at larger budgets",
        "Baseline": "Untuned HF PEFT bf16 default (no reasoning)",
    },
    "ko": {
        "Grid": "grid_size == n_trials인 소규모 범주형 탐색",
        "MOTPE": "혼합 이산·연속 다목적 탐색공간",
        "Random": "병렬화가 쉬운 다목적 탐색 기준선",
        "NSGA-II": "충분한 예산에서의 집단 기반 Pareto 탐색",
        "Baseline": "튜닝 없는 HF PEFT bf16 기본값(추론 없음)",
    },
}

_LLM_NUMERIC_COLUMNS = (
    "cv_hypervolume",
    "holdout_hypervolume",
    "knee_holdout_accuracy",
    "knee_holdout_error",
    "knee_holdout_cost",
    "knee_holdout_vram_gib",
    "holdout_pareto_size",
    "search_seconds",
)


def load_snapshot() -> tuple[list[dict[str, str]], dict, dict]:
    with RUNS_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    environment = json.loads(ENVIRONMENT_PATH.read_text(encoding="utf-8"))
    validate(rows, config)
    return rows, config, environment


def validate(rows: list[dict[str, str]], config: dict) -> None:
    seeds = set(config["experiment"]["seeds"])
    grouped = group_by_method(rows)
    methods = {"Baseline", "Grid", "Random", "TPE", "GP", "CMA-ES"}
    if set(grouped) != methods:
        raise ValueError("Benchmark snapshot has an unexpected method set.")
    expected_pairs = {(method, seed) for method in methods for seed in seeds}
    actual_pairs = [(row["method"], int(row["seed"])) for row in rows]
    if len(actual_pairs) != len(set(actual_pairs)):
        raise ValueError("Each method/seed pair must occur exactly once.")
    if set(actual_pairs) != expected_pairs:
        raise ValueError("Every method must contain each configured seed exactly once.")

    experiment = config["experiment"]
    optimizer_fits = (
        experiment["trials_per_method"] * experiment["cv_folds"] + 1
    )
    baseline_fits = experiment["cv_folds"] + 1
    for row in rows:
        expected_fits = baseline_fits if row["method"] == "Baseline" else optimizer_fits
        try:
            actual_fits = Decimal(row["fit_count"])
        except InvalidOperation as error:
            raise ValueError("Fit counts must be numeric.") from error
        if actual_fits != expected_fits:
            raise ValueError(
                f"{row['method']} seed {row['seed']} must report "
                f"{expected_fits} fits."
            )


def group_by_method(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["method"], []).append(row)
    return grouped


def metrics(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped = group_by_method(rows)
    baseline = {
        int(row["seed"]): float(row["holdout_loss"])
        for row in grouped["Baseline"]
    }
    output = []
    for method, method_rows in grouped.items():
        losses = [float(row["holdout_loss"]) for row in method_rows]
        improvements = (
            []
            if method == "Baseline"
            else [
                (baseline[int(row["seed"])] - float(row["holdout_loss"]))
                / baseline[int(row["seed"])]
                * 100
                for row in method_rows
            ]
        )
        output.append(
            {
                "method": method,
                "mean_loss": mean(losses),
                "min_loss": min(losses),
                "max_loss": max(losses),
                "improvement": mean(improvements) if improvements else None,
                "seconds": mean(float(row["search_seconds"]) for row in method_rows),
                "fits": int(mean(float(row["fit_count"]) for row in method_rows)),
            }
        )
    return sorted(output, key=lambda row: (row["method"] == "Baseline", row["mean_loss"]))


def render(language: str, rows: list[dict[str, str]], config: dict, environment: dict) -> str:
    values = metrics(rows)
    experiment = config["experiment"]
    dataset = config["dataset"]
    seeds = ", ".join(str(seed) for seed in experiment["seeds"])
    python = environment["python"]
    commit = environment["source_commit"]
    commit_link = (
        "https://github.com/hyeonsangjeon/Hyperparameters-Optimization/commit/"
        f"{commit}"
    )
    if language == "ko":
        heading = "## ⚡ 재현 가능한 벤치마크 스냅샷"
        setup = (
            f"**{dataset['name']} · {dataset['samples']}개 샘플 · {dataset['features']}개 특성 · "
            f"{dataset['model']} · 방법당 {experiment['trials_per_method']} trials · "
            f"{experiment['cv_folds']}-fold CV · seeds {seeds}**"
        )
        headers = (
            "| 방법 | Holdout MSE ↓ | 관측 범위 | Baseline 대비 개선 ↑ | "
            "탐색시간 ↓ | Fit 수 | 적합한 상황 |\n"
            "|---|---:|---:|---:|---:|---:|---|"
        )
        note = (
            "> **해석:** 이것은 보편적 순위표가 아니라 동일 예산에서 얻은 재현 가능한 "
            "스냅샷입니다. 두 seed만 사용했으므로 평균과 관측 범위를 함께 보세요. "
            "탐색시간은 하드웨어와 병렬 설정에 따라 달라집니다."
        )
        source = (
            f"원본: [`runs.csv`](benchmarks/quick/runs.csv) · "
            f"[설정](benchmarks/quick/config.json) · "
            f"[환경](benchmarks/quick/environment.json) (Python {python})<br>\n"
            f"기준 커밋: [`{commit[:7]}`]({commit_link}) · "
            "재현: `uv run hpo-lab benchmark --mode quick`"
        )
    else:
        heading = "## ⚡ Reproducible benchmark snapshot"
        setup = (
            f"**{dataset['name']} · {dataset['samples']} samples · {dataset['features']} features · "
            f"{dataset['model']} · {experiment['trials_per_method']} trials/method · "
            f"{experiment['cv_folds']}-fold CV · seeds {seeds}**"
        )
        headers = (
            "| Method | Holdout MSE ↓ | Observed range | Improvement vs baseline ↑ | "
            "Search time ↓ | Fits | Good fit |\n"
            "|---|---:|---:|---:|---:|---:|---|"
        )
        note = (
            "> **Interpretation:** This is a reproducible equal-budget snapshot, not a "
            "universal leaderboard. With only two seeds, read the mean together with the "
            "observed range. Search time varies by hardware and parallel settings."
        )
        source = (
            f"Source: [`runs.csv`](benchmarks/quick/runs.csv) · "
            f"[config](benchmarks/quick/config.json) · "
            f"[environment](benchmarks/quick/environment.json) (Python {python})<br>\n"
            f"Source commit: [`{commit[:7]}`]({commit_link}) · "
            "Reproduce: `uv run hpo-lab benchmark --mode quick`"
        )

    table_rows = []
    for row in values:
        improvement = "—" if row["improvement"] is None else f"+{row['improvement']:.1f}%"
        table_rows.append(
            f"| **{row['method']}** | {row['mean_loss']:.1f} | "
            f"{row['min_loss']:.1f}–{row['max_loss']:.1f} | {improvement} | "
            f"{row['seconds']:.2f}s | {row['fits']} | {GUIDANCE[language][row['method']]} |"
        )
    return "\n\n".join(
        [heading, setup, headers + "\n" + "\n".join(table_rows), note, source]
    )


def _ci95(values: list[float]) -> float:
    if len(values) < 2:
        return float("nan")
    critical = float(t.ppf(0.975, df=len(values) - 1))
    return critical * stdev(values) / math.sqrt(len(values))


def _format_mean_ci(mean_value: float, ci_value: float, digits: int) -> str:
    if math.isfinite(ci_value):
        return f"{mean_value:.{digits}f} ± {ci_value:.{digits}f}"
    return f"{mean_value:.{digits}f}"


def load_llm_snapshot() -> tuple[list[dict[str, str]], dict, dict]:
    with LLM_RUNS_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    config = json.loads(LLM_CONFIG_PATH.read_text(encoding="utf-8"))
    environment = json.loads(LLM_ENVIRONMENT_PATH.read_text(encoding="utf-8"))
    validate_llm_snapshot(rows, config)
    return rows, config, environment


def validate_llm_snapshot(rows: list[dict[str, str]], config: dict) -> None:
    experiment = config["experiment"]
    seeds = set(experiment["seeds"])
    grouped = group_by_method(rows)
    expected_methods = {"Baseline", "Grid", "Random", "NSGA-II", "MOTPE"}
    configured_methods = {"Baseline", *experiment["methods"]}
    if configured_methods != expected_methods or set(grouped) != expected_methods:
        raise ValueError("LLM Pareto snapshot has an unexpected method set.")

    expected_pairs = {
        (method, seed) for method in expected_methods for seed in seeds
    }
    actual_pairs = [(row["method"], int(row["seed"])) for row in rows]
    if len(actual_pairs) != len(set(actual_pairs)):
        raise ValueError("Each method/seed pair must occur exactly once.")
    if set(actual_pairs) != expected_pairs:
        raise ValueError(
            "Every method must contain each configured seed exactly once."
        )

    baseline_evals = experiment["cv_folds"]
    optimizer_evals = experiment["n_trials"] * experiment["cv_folds"]
    for row in rows:
        expected_evals = (
            baseline_evals if row["method"] == "Baseline" else optimizer_evals
        )
        try:
            actual_evals = Decimal(row["cv_eval_count"])
        except (InvalidOperation, KeyError) as error:
            raise ValueError("CV eval counts must be numeric.") from error
        if actual_evals != expected_evals:
            raise ValueError(
                f"{row['method']} seed {row['seed']} must report "
                f"{expected_evals} CV evals."
            )
        for col in _LLM_NUMERIC_COLUMNS:
            try:
                value = float(row[col])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"{row['method']} seed {row['seed']} column {col!r} "
                    "must be numeric."
                ) from error
            if not math.isfinite(value):
                raise ValueError(
                    f"{row['method']} seed {row['seed']} column {col!r} "
                    "must be finite."
                )


def llm_metrics(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped = group_by_method(rows)
    output = []
    for method, method_rows in grouped.items():
        hvs = [float(row["holdout_hypervolume"]) for row in method_rows]
        accs = [
            float(row["knee_holdout_accuracy"]) * 100.0 for row in method_rows
        ]
        costs = [float(row["knee_holdout_cost"]) for row in method_rows]
        output.append(
            {
                "method": method,
                "hv_mean": mean(hvs),
                "hv_ci95": _ci95(hvs),
                "acc_mean": mean(accs),
                "acc_ci95": _ci95(accs),
                "cost_mean": mean(costs),
                "cost_ci95": _ci95(costs),
                "cv_evals": int(
                    mean(float(row["cv_eval_count"]) for row in method_rows)
                ),
            }
        )
    return sorted(
        output,
        key=lambda row: (row["method"] == "Baseline", -row["hv_mean"]),
    )


def render_llm_pareto(
    language: str,
    rows: list[dict[str, str]],
    config: dict,
    environment: dict,
) -> str:
    values = llm_metrics(rows)
    cohort = config["cohort"]
    experiment = config["experiment"]
    seeds = ", ".join(str(seed) for seed in experiment["seeds"])
    n_seeds = len(experiment["seeds"])
    n_workloads = len(cohort["workloads"])
    python = environment["python"]
    hv_ref_error = experiment["hv_ref_error"]
    hv_ref_cost = experiment["hv_ref_cost"]

    if language == "ko":
        heading = "## 🎯 재현 가능한 LLM Pareto 벤치마크 스냅샷"
        setup = (
            f"**{cohort['name']} · {cohort['n_items']}개 문항 ({n_workloads}개 워크로드) · "
            f"방법당 {experiment['n_trials']} trials · {experiment['cv_folds']}-fold CV · "
            f"{n_seeds}개 seeds ({seeds})**"
        )
        headers = (
            "| 방법 | Holdout HV ↑ (평균 ± 95% CI) | Knee 정확도 ↑ (평균 ± 95% CI) | "
            "Knee 비용/1k ↓ (평균 ± 95% CI) | CV 평가 수 | 적합한 상황 |\n"
            "|---|---:|---:|---:|---:|---|"
        )
        note = (
            "> **해석:** 이 표는 GPU 없는 CI에서도 100% 재현 가능하도록 설계된 "
            "**결정적 CPU 오프라인 문항 코호트 벤치마크** 결과입니다. "
            "모든 Pareto 프런티어와 Knee는 CV에서만 선택한 뒤 미사용 holdout에서 단 한 번 "
            f"평가합니다(`HV ref = ({hv_ref_error:.1f}, ${hv_ref_cost:.1f})`). "
            "`Grid`는 연속 변수를 합리적 기본값에 고정해 24개 범주 조합을 모두 탐색하고, "
            "적응형 탐색기는 8차원 전체 공간을 탐색하므로 평균과 95% 신뢰구간을 함께 읽으세요. "
            "실제 GPU·API 실측치는 "
            f"[`tune-shrink-serve`]({TUNE_SHRINK_SERVE_URL}) (H100 Unsloth LoRA → TorchAO INT4 → vLLM)와 "
            f"[`when-reasoning-pays-off`]({WHEN_REASONING_URL}) (Azure AI Foundry GPT-5.2 · Ollama)를 참고하세요."
        )
        source = (
            "원본: [`runs.csv`](benchmarks/llm_pareto/runs.csv) · "
            "[`pareto.csv`](benchmarks/llm_pareto/pareto.csv) · "
            "[`summary.csv`](benchmarks/llm_pareto/summary.csv) · "
            "[설정](benchmarks/llm_pareto/config.json) · "
            f"[환경](benchmarks/llm_pareto/environment.json) (Python {python})<br>\n"
            "재현: `uv run hpo-lab llm-pareto --mode quick`"
        )
    else:
        heading = "## 🎯 Reproducible LLM Pareto benchmark snapshot"
        setup = (
            f"**{cohort['name']} · {cohort['n_items']} items ({n_workloads} workloads) · "
            f"{experiment['n_trials']} trials/method · {experiment['cv_folds']}-fold CV · "
            f"{n_seeds} seeds ({seeds})**"
        )
        headers = (
            "| Method | Holdout HV ↑ (mean ± 95% CI) | Knee Acc ↑ (mean ± 95% CI) | "
            "Knee Cost/1k ↓ (mean ± 95% CI) | CV evals | Good fit |\n"
            "|---|---:|---:|---:|---:|---|"
        )
        note = (
            "> **Interpretation:** This is a **deterministic CPU offline item-cohort benchmark** "
            "built for zero-GPU CI reproducibility. Every Pareto frontier and knee is selected "
            "strictly on CV before a single unseen holdout evaluation "
            f"(`HV ref = ({hv_ref_error:.1f}, ${hv_ref_cost:.1f})`). "
            "`Grid` fixes continuous knobs to strong defaults across all 24 categorical cells "
            "while adaptive samplers explore all 8 dimensions, so read each mean alongside its "
            "Student-t 95% CI. For live hardware and API measurements, see "
            f"[`tune-shrink-serve`]({TUNE_SHRINK_SERVE_URL}) (H100 Unsloth LoRA → TorchAO INT4 → vLLM) and "
            f"[`when-reasoning-pays-off`]({WHEN_REASONING_URL}) (Azure AI Foundry GPT-5.2 & Ollama)."
        )
        source = (
            "Source: [`runs.csv`](benchmarks/llm_pareto/runs.csv) · "
            "[`pareto.csv`](benchmarks/llm_pareto/pareto.csv) · "
            "[`summary.csv`](benchmarks/llm_pareto/summary.csv) · "
            "[config](benchmarks/llm_pareto/config.json) · "
            f"[environment](benchmarks/llm_pareto/environment.json) (Python {python})<br>\n"
            "Reproduce: `uv run hpo-lab llm-pareto --mode quick`"
        )

    table_rows = []
    for row in values:
        hv_text = _format_mean_ci(row["hv_mean"], row["hv_ci95"], 3)
        acc_text = (
            f"{row['acc_mean']:.1f}% ± {row['acc_ci95']:.1f}%"
            if math.isfinite(row["acc_ci95"])
            else f"{row['acc_mean']:.1f}%"
        )
        cost_text = f"${_format_mean_ci(row['cost_mean'], row['cost_ci95'], 3)}"
        table_rows.append(
            f"| **{row['method']}** | {hv_text} | {acc_text} | {cost_text} | "
            f"{row['cv_evals']} | {LLM_GUIDANCE[language][row['method']]} |"
        )
    return "\n\n".join(
        [heading, setup, headers + "\n" + "\n".join(table_rows), note, source]
    )


def _replace_block(
    content: str,
    start: str,
    end: str,
    rendered: str,
    *,
    filename: str,
    label: str,
) -> str:
    if start not in content or end not in content:
        raise ValueError(f"{filename} is missing {label} markers.")
    prefix, remainder = content.split(start, 1)
    _, suffix = remainder.split(end, 1)
    return f"{prefix}{start}\n\n{rendered}\n\n{end}{suffix}"


def update_readme(path: Path, rendered: str) -> str:
    content = path.read_text(encoding="utf-8")
    return _replace_block(
        content,
        START,
        END,
        rendered,
        filename=path.name,
        label="benchmark snapshot",
    )


def update_readme_llm(content: str, rendered: str, *, filename: str) -> str:
    return _replace_block(
        content,
        LLM_START,
        LLM_END,
        rendered,
        filename=filename,
        label="LLM Pareto snapshot",
    )


def validate_headline_chart(path: Path = HEADLINE_CHART_PATH) -> None:
    if not path.is_file():
        raise ValueError(f"Headline chart is missing: {path}")
    data = path.read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError(f"Headline chart is not a valid PNG: {path}")
    if len(data) >= MAX_HEADLINE_CHART_BYTES:
        raise ValueError(
            f"Headline chart is {len(data)} bytes; must be < {MAX_HEADLINE_CHART_BYTES}."
        )


def render_headline_chart(output_path: Path = HEADLINE_CHART_PATH) -> Path:
    os.environ.setdefault("MPLBACKEND", "Agg")
    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import pandas as pd

    from hpo_lab.plots import plot_headline_summary

    tabular_runs = pd.read_csv(RUNS_PATH)
    llm_runs = pd.read_csv(LLM_RUNS_PATH)
    llm_pareto = pd.read_csv(LLM_PARETO_PATH)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, _ = plot_headline_summary(tabular_runs, llm_runs, llm_pareto)
    try:
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(figure)

    validate_headline_chart(output_path)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows, config, environment = load_snapshot()
    llm_rows, llm_config, llm_environment = load_llm_snapshot()
    stale = []
    for language, filename in (("en", "README.md"), ("ko", "README_KR.md")):
        path = ROOT / filename
        expected = update_readme(path, render(language, rows, config, environment))
        expected = update_readme_llm(
            expected,
            render_llm_pareto(
                language,
                llm_rows,
                llm_config,
                llm_environment,
            ),
            filename=filename,
        )
        if args.check:
            if path.read_text(encoding="utf-8") != expected:
                stale.append(filename)
        else:
            path.write_text(expected, encoding="utf-8")
            print(f"updated {filename}")

    if args.check:
        if stale:
            raise SystemExit(f"Stale benchmark tables: {', '.join(stale)}")
        try:
            validate_headline_chart(HEADLINE_CHART_PATH)
        except ValueError as error:
            raise SystemExit(str(error)) from error
    else:
        render_headline_chart(HEADLINE_CHART_PATH)
        print(f"updated {HEADLINE_CHART_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
