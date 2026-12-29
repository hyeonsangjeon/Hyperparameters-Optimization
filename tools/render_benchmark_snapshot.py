#!/usr/bin/env python
"""Check, render, or publish the two quick benchmarks without running a search."""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
from pathlib import Path
import shutil
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import t

from hpo_lab import (
    ExperimentConfig,
    LLMParetoConfig,
    LLMParetoRun,
    compute_hypervolume_2d,
    load_dataset,
    load_llm_cohort,
    pareto_mask_2d,
    select_pareto_knee,
    split_dataset,
)
from hpo_lab.data import DEFAULT_TEST_SIZE
from hpo_lab.llm_pareto import CATEGORICAL_CHOICES, PARAM_KEYS

ROOT = Path(__file__).resolve().parents[1]
TRACKED = ROOT / "benchmarks"
HEADLINE_CHART_PATH = ROOT / "pic" / "headline_pareto_benchmark.png"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_HEADLINE_CHART_BYTES = 250_000
COMMON_FILES = ("config.json", "environment.json", "runs.csv", "summary.csv")
PUBLIC_FILES = {
    "quick": (*COMMON_FILES, "history.csv"),
    "llm_pareto": (*COMMON_FILES, "trials.csv", "pareto.csv"),
}
Rows = list[dict[str, str]]
Snapshot = tuple[Rows, dict, dict]


def _load_run(folder: Path) -> Snapshot:
    with (folder / "runs.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if config["learning_rate_scale"] != "log":
        raise ValueError(f"{folder.name}: the quick search uses a log learning rate scale")
    environment = json.loads((folder / "environment.json").read_text(encoding="utf-8"))
    for key in ("captured_at", "python", "platform", "packages", "source_sha256", "lockfile_sha256"):
        if not environment.get(key):
            raise ValueError(f"{folder.name}/environment.json: missing {key}")
    return rows, config, environment


def load_snapshot(root: Path = TRACKED) -> Snapshot:
    snapshot = _load_run(root / "quick")
    validate(snapshot[0], snapshot[1])
    return snapshot


def load_llm_snapshot(root: Path = TRACKED) -> Snapshot:
    snapshot = _load_run(root / "llm_pareto")
    validate_llm_snapshot(snapshot[0], snapshot[1])
    return snapshot


def _validate_runs(
    rows: Rows,
    experiment: dict,
    preset: ExperimentConfig | LLMParetoConfig,
    kind: str,
    columns: tuple[str, ...],
) -> None:
    expected = json.loads(json.dumps(preset.as_dict()))
    for key, value in expected.items():
        if experiment.get(key) != value:
            raise ValueError(f"{kind}: expected the complete quick preset, different {key}")
    expected_pairs = {
        (method, seed) for method in ("Baseline", *preset.methods) for seed in preset.seeds
    }
    pairs = [(row["method"], int(row["seed"])) for row in rows]
    if len(pairs) != len(set(pairs)):
        raise ValueError("Each method/seed pair must occur exactly once.")
    if set(pairs) != expected_pairs:
        raise ValueError("Every method must contain each configured seed exactly once.")

    for row in rows:
        label = f"{row['method']} seed {row['seed']}"
        if row.get("evaluation_kind") != kind:
            raise ValueError(f"{label} must be marked {kind}")
        trials = 1 if row["method"] == "Baseline" else preset.n_trials
        count = trials * preset.cv_folds
        if kind == "measured":
            field, unit = "fit_count", "fits"
            count += 1
        else:
            field, unit = "cv_eval_count", "CV evals"
            if int(row["n_trials"]) != trials:
                raise ValueError(f"{label} must report {trials} trials")
        try:
            actual_count = Decimal(row[field])
        except (InvalidOperation, KeyError, TypeError) as error:
            raise ValueError(f"{label} {field} must be numeric.") from error
        if actual_count != count:
            raise ValueError(f"{label} must report {count} {unit}.")
        for col in ("search_seconds", *columns):
            try:
                value = float(row[col])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{label} {col} must be numeric.") from error
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{label} {col} must be finite and nonnegative.")


def validate(rows: Rows, config: dict) -> None:
    dataset = config["dataset"]
    preset = ExperimentConfig.for_mode("quick")
    diabetes = load_dataset()
    if (
        dataset["name"] != diabetes.name
        or dataset["scoring"] != diabetes.scoring
        or dataset["metric_name"] != diabetes.metric_name
        or dataset["model"] != "LightGBM"
        or (dataset["samples"], dataset["features"]) != diabetes.X.shape
        or dataset["test_size"] != DEFAULT_TEST_SIZE
        or dataset["split_digests"] != {
            str(seed): split_dataset(diabetes, seed=seed).digest() for seed in preset.seeds
        }
    ):
        raise ValueError("The tabular snapshot requires the default Diabetes split, MSE and LightGBM.")
    _validate_runs(
        rows, config["experiment"], preset, "measured",
        ("best_cv_loss", "best_cv_std", "holdout_loss", "holdout_metric", "requested_trees_cv"),
    )
    for row in rows:
        if float(row["holdout_metric"]) != float(row["holdout_loss"]):
            raise ValueError("Holdout MSE must equal the recorded loss.")
        if row["method"] == "Baseline" and not float(row["holdout_loss"]):
            raise ValueError("A zero baseline cannot be used for relative improvement.")


def validate_llm_snapshot(rows: Rows, config: dict) -> None:
    _validate_runs(
        rows, config["experiment"], LLMParetoConfig.for_mode("quick"), "simulated",
        (
            "cv_hypervolume", "holdout_hypervolume", "knee_holdout_accuracy",
            "knee_holdout_error", "knee_holdout_cost", "knee_holdout_vram_gib",
            "holdout_pareto_size", "knee_holdout_p95_latency_ms",
        ),
    )
    cohort = config["cohort"]
    reference = load_llm_cohort()
    if config["categorical_choices"] != {k: list(v) for k, v in CATEGORICAL_CHOICES.items()}:
        raise ValueError("The simulator's categorical search space has changed.")
    if (
        cohort["evaluation_kind"] != "simulated"
        or cohort["n_items"] != config["experiment"]["n_items"]
        or cohort["cohort_seed"] != reference.cohort_seed
        or cohort["digest"] != reference.digest
    ):
        raise ValueError("The synthetic cohort differs from the quick example.")
    for row in rows:
        if row["knee_rule"] != LLMParetoRun.knee_rule:
            raise ValueError("The recorded knee rule differs from the simulator.")
        if not math.isclose(float(row["knee_holdout_accuracy"]) + float(row["knee_holdout_error"]), 1):
            raise ValueError("Simulated accuracy and error must sum to one.")
        if not 1 <= int(row["holdout_pareto_size"]) <= int(row["holdout_eval_count"]):
            raise ValueError("Invalid number of holdout Pareto candidates.")


def _table(path: Path, kind: str) -> pd.DataFrame:
    frame = pd.read_csv(path, float_precision="round_trip")
    if frame.empty or not frame["evaluation_kind"].eq(kind).all():
        raise ValueError(f"{path}: expected {kind} results")
    numeric = frame.select_dtypes("number").drop(columns=["optuna_trial_id"], errors="ignore")
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError(f"{path}: non-finite value")
    return frame


def _check_selection(trials: pd.DataFrame, run: dict[str, str], experiment: dict) -> None:
    label = f"{run['method']} seed {run['seed']}"
    if sorted(trials["trial"]) != list(range(1, experiment["n_trials"] + 1)):
        raise ValueError(f"{label}: incomplete or duplicate trials")
    if run["evaluation_kind"] == "measured":
        best = trials.loc[trials["cv_loss"].idxmin()]
        if trials["cv_loss"].lt(0).any() or not math.isclose(
            best["cv_loss"], float(run["best_cv_loss"])
        ):
            raise ValueError(f"{label}: best CV loss does not match history")
        tree_count = (trials["n_estimators"] * trials["fit_count"]).sum()
        if not trials["fit_count"].eq(experiment["cv_folds"]).all() or tree_count != int(
            run["requested_trees_cv"]
        ):
            raise ValueError(f"{label}: inconsistent fits or requested tree count")
        params = json.loads(run["best_params"])
        keys = ("learning_rate", "max_depth", "n_estimators")
    else:
        mask = pareto_mask_2d(
            trials["cv_error_rate"].to_numpy(), trials["cv_cost_per_1k_usd"].to_numpy()
        )
        front = trials.loc[mask].sort_values(["cv_error_rate", "cv_cost_per_1k_usd"])
        if not np.array_equal(mask, trials["is_cv_pareto"]) or not (
            len(front) == int(run["cv_pareto_size"]) == int(run["holdout_eval_count"])
        ):
            raise ValueError(f"{label}: inconsistent CV frontier or holdout count")
        pos = select_pareto_knee(front, error_col="cv_error_rate", cost_col="cv_cost_per_1k_usd")
        best = front.iloc[pos]
        if int(run["knee_trial"]) != best["trial"] or not trials["is_knee"].equals(
            trials["trial"].eq(best["trial"])
        ):
            raise ValueError(f"{label}: knee does not match CV selection")
        params = json.loads(run["knee_params"])
        keys = PARAM_KEYS
    if set(params) != set(keys):
        raise ValueError(f"{label}: incomplete or unknown selected parameters")
    for name, value in params.items():
        same = best[name] == value if isinstance(value, str) else math.isclose(best[name], value)
        if not same:
            raise ValueError(f"{label}: selected {name} does not match the recorded trial")


def _check_tables(folder: Path, rows: Rows, config: dict) -> pd.DataFrame:
    kind = rows[0]["evaluation_kind"]
    simulated = kind == "simulated"
    trials = _table(folder / ("trials.csv" if simulated else "history.csv"), kind)
    summary = _table(folder / "summary.csv", kind).set_index("method")
    experiment = config["experiment"]
    methods = experiment["methods"]
    if not summary.index.is_unique or set(summary.index) != {"Baseline", *methods}:
        raise ValueError(f"{folder}: unexpected methods in summary")
    if len(trials) != len(methods) * len(experiment["seeds"]) * experiment["n_trials"]:
        raise ValueError(f"{folder}: unexpected trial count")
    if simulated:
        pareto = _table(folder / "pareto.csv", kind)
        if (
            len(pareto) != sum(int(r["holdout_pareto_size"]) for r in rows)
            or not pareto["is_holdout_pareto"].all()
            or not np.allclose(pareto["holdout_accuracy"] + pareto["holdout_error_rate"], 1)
        ):
            raise ValueError("Inconsistent holdout Pareto points")
    for row in rows:
        method, seed = row["method"], int(row["seed"])
        if method != "Baseline":
            group = trials.loc[(trials["method"] == method) & (trials["seed"] == seed)]
            _check_selection(group, row, experiment)
        if simulated:
            points = pareto.loc[(pareto["method"] == method) & (pareto["seed"] == seed)]
            hv = compute_hypervolume_2d(
                points["holdout_error_rate"].to_numpy(), points["holdout_cost_per_1k_usd"].to_numpy(),
                ref_error=experiment["hv_ref_error"], ref_cost=experiment["hv_ref_cost"],
            )
            if len(points) != int(row["holdout_pareto_size"]) or not math.isclose(
                hv, float(row["holdout_hypervolume"])
            ):
                raise ValueError(f"{method} seed {seed}: inconsistent holdout frontier")
    col, avg = (
        ("holdout_hypervolume", "holdout_hv_mean") if simulated
        else ("holdout_loss", "holdout_loss_mean")
    )
    for method, group in group_by_method(rows).items():
        if not math.isclose(summary.loc[method, avg], mean(float(r[col]) for r in group)):
            raise ValueError(f"{method}: {avg} does not match runs.csv")
    return trials


def group_by_method(rows: Rows) -> dict[str, Rows]:
    grouped: dict[str, Rows] = {}
    for row in rows:
        grouped.setdefault(row["method"], []).append(row)
    return grouped


def _source(folder: str, env: dict) -> str:
    files = " / ".join(f"[{name}](benchmarks/{folder}/{name})" for name in PUBLIC_FILES[folder])
    commit = env.get("source_commit")
    version = f"`{env['source_sha256'][:12]}`"
    if commit and not env.get("source_dirty"):
        version = f"[`{commit[:7]}`](https://github.com/hyeonsangjeon/Hyperparameters-Optimization/commit/{commit})"
    return f"{files}<br>\nPython {env['python']} / {env['captured_at'][:10]} UTC / `hpo_lab` {version}"


def render_intro(language: str, history: pd.DataFrame, rows: Rows) -> str:
    grid = history.loc[(history["method"] == "Grid") & (history["seed"] == 42)]
    subset = grid.loc[(grid["max_depth"] == 2) & (grid["n_estimators"] == 100)]
    rates = sorted(ExperimentConfig.for_mode("quick").grid_learning_rates)
    if sorted(subset["learning_rate"]) != rates:
        raise ValueError("The first exercise requires one Grid trial per learning rate.")
    scores = " | ".join(f"{v:,.1f}" for v in subset.sort_values("learning_rate")["cv_loss"])
    winner = next(r for r in rows if r["method"] == "Grid" and r["seed"] == "42")
    best = json.loads(winner["best_params"])
    holdout = float(winner["holdout_loss"])
    rate = subset.loc[subset["cv_loss"].idxmin(), "learning_rate"]
    if language == "ko":
        headers = "학습률", "검증 MSE ↓", "선택과 최종 점수 보기"
        answer = (
            f"세 값 중 `{rate:g}`의 오차가 가장 작습니다. 전체 {len(grid)}개 후보에서도 "
            f"검증 점수로 고른 설정은 학습률 {best['learning_rate']}, 깊이 {best['max_depth']}, "
            f"트리 {best['n_estimators']}개입니다. 이 설정으로 다시 학습한 모델의 홀드아웃 MSE는 "
            f"**{holdout:,.1f}**입니다."
        )
    else:
        headers = "Learning rate", "CV MSE ↓", "Reveal the choice and final score"
        answer = (
            f"Of these three, `{rate:g}` has the lowest error. Across all {len(grid)} candidates, "
            f"CV selected a learning rate of {best['learning_rate']}, depth {best['max_depth']} "
            f"and {best['n_estimators']} trees. After refitting, the holdout MSE was **{holdout:,.1f}**."
        )
    return (
        f"| {headers[0]} | {' | '.join(map(str, rates))} |\n"
        f"|---|{'---:|' * len(rates)}\n| {headers[1]} | {scores} |\n\n"
        f"<details><summary>{headers[2]}</summary>\n\n{answer}\n\n</details>"
    )


def render(language: str, rows: Rows, config: dict, environment: dict) -> str:
    grouped = group_by_method(rows)
    base = {r["seed"]: float(r["holdout_loss"]) for r in grouped["Baseline"]}
    exp, data = config["experiment"], config["dataset"]
    seeds = ", ".join(map(str, exp["seeds"]))
    if language == "ko":
        setup = (
            f"Diabetes 회귀 {data['samples']}건, 특성 {data['features']}개. "
            f"시드 {seeds}에서 탐색기마다 후보 {exp['n_trials']}개를 {exp['cv_folds']}분할로 평가했습니다."
        )
        header = "| 방법 | 검증 MSE ↓ | 홀드아웃 MSE ↓ | 홀드아웃 범위 | 개선율 | 학습 횟수 | 탐색(초) |"
    else:
        setup = (
            f"Diabetes regression, {data['samples']} rows, {data['features']} features. "
            f"Each optimizer used {exp['n_trials']} trials and {exp['cv_folds']}-fold CV per seed ({seeds})."
        )
        header = "| Method | CV MSE ↓ | Holdout MSE ↓ | Holdout range | Improvement | Fits | Search (s) |"
    table = [header, "|---|---:|---:|---:|---:|---:|---:|"]
    for method, group in grouped.items():
        cv = mean(float(r["best_cv_loss"]) for r in group)
        losses = [float(r["holdout_loss"]) for r in group]
        relative = mean(1 - loss / base[r["seed"]] for loss, r in zip(losses, group))
        change = "—" if method == "Baseline" else f"{relative:+.1%}"
        seconds = mean(float(r["search_seconds"]) for r in group)
        table.append(
            f"| {method} | {cv:,.1f} | {mean(losses):,.1f} | {min(losses):,.1f}–{max(losses):,.1f} "
            f"| {change} | {group[0]['fit_count']} | {seconds:.2f} |"
        )
    return "\n\n".join((setup, "\n".join(table), _source("quick", environment)))


def _mean_ci(values: list[float], digits: int, unit: str = "") -> str:
    half_width = t.ppf(0.975, df=len(values) - 1) * stdev(values) / math.sqrt(len(values))
    return f"{mean(values):.{digits}f}{unit} ± {half_width:.{digits}f}{unit}"


def render_llm_pareto(language: str, rows: Rows, config: dict, environment: dict) -> str:
    exp = config["experiment"]
    seeds = ", ".join(map(str, exp["seeds"]))
    n_items = config["cohort"]["n_items"]
    if language == "ko":
        setup = (
            f"가상 문항 {n_items}건, 시드 {seeds}. 탐색기마다 후보 {exp['n_trials']}개를 "
            f"{exp['cv_folds']}개 묶음에서 채점했습니다. 아래는 홀드아웃 모의평가 결과입니다."
        )
        header = "| 방법 | HV ↑ | 예상 정답률 ↑ | 추정 비용(USD/1천 건) ↓ | 채점 횟수 | 최종 후보 수 |"
    else:
        setup = (
            f"{n_items} synthetic items, seeds {seeds}. Each optimizer scored {exp['n_trials']} "
            f"candidates in {exp['cv_folds']} batches. The table shows simulated holdout results."
        )
        header = "| Method | HV ↑ | Expected accuracy ↑ | Modeled USD/1k ↓ | Batch scores | Final candidates |"
    table = [header, "|---|---:|---:|---:|---:|---:|"]
    for method, group in group_by_method(rows).items():
        hv = _mean_ci([float(r["holdout_hypervolume"]) for r in group], 3)
        acc = _mean_ci([100 * float(r["knee_holdout_accuracy"]) for r in group], 1, "%")
        cost = _mean_ci([float(r["knee_holdout_cost"]) for r in group], 3)
        counts = [int(r["holdout_eval_count"]) for r in group]
        span = str(min(counts)) if min(counts) == max(counts) else f"{min(counts)}–{max(counts)}"
        table.append(f"| {method} | {hv} | {acc} | {cost} | {group[0]['cv_eval_count']} | {span} |")
    return "\n\n".join((setup, "\n".join(table), _source("llm_pareto", environment)))


def _replace_block(content: str, name: str, rendered: str) -> str:
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if content.count(start) != 1 or content.count(end) != 1 or content.index(end) < content.index(start):
        raise ValueError(f"Expected exactly one ordered pair of {name} markers.")
    return f"{content.split(start)[0]}{start}\n\n{rendered}\n\n{end}{content.split(end)[1]}"


def _pages(root: Path) -> dict[Path, str]:
    tabular = load_snapshot(root)
    llm = load_llm_snapshot(root)
    for key in ("source_sha256", "lockfile_sha256"):
        if tabular[2][key] != llm[2][key]:
            raise ValueError(f"The two chapters have different {key} values. Rerun both together.")
    history = _check_tables(root / "quick", *tabular[:2])
    _check_tables(root / "llm_pareto", *llm[:2])
    pages = {}
    for language, name in (("en", "README.md"), ("ko", "README_KR.md")):
        path = ROOT / name
        content = path.read_text(encoding="utf-8")
        content = _replace_block(content, "first-grid", render_intro(language, history, tabular[0]))
        content = _replace_block(content, "benchmark-snapshot", render(language, *tabular))
        pages[path] = _replace_block(content, "llm-pareto-snapshot", render_llm_pareto(language, *llm))
    return pages


def validate_headline_chart(path: Path = HEADLINE_CHART_PATH) -> None:
    data = path.read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError(f"Headline chart is not a valid PNG: {path}")
    if len(data) >= MAX_HEADLINE_CHART_BYTES:
        raise ValueError(f"Headline chart must be < {MAX_HEADLINE_CHART_BYTES} bytes.")


def render_headline_chart(output_path: Path = HEADLINE_CHART_PATH, root: Path = TRACKED) -> Path:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from hpo_lab.plots import plot_headline_summary

    figure, _ = plot_headline_summary(
        pd.read_csv(root / "quick/runs.csv"),
        pd.read_csv(root / "llm_pareto/runs.csv"),
        pd.read_csv(root / "llm_pareto/pareto.csv"),
    )
    try:
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(figure)
    validate_headline_chart(output_path)
    return output_path


def _digests(root: Path, chart: Path) -> dict[str, str]:
    # Verify the published bytes and their inputs, not another machine's font rendering.
    paths = {f"{d}/{f}": root / d / f for d, names in PUBLIC_FILES.items() for f in names}
    paths["src/hpo_lab/plots.py"] = ROOT / "src/hpo_lab/plots.py"
    paths["tools/render_benchmark_snapshot.py"] = Path(__file__)
    hashes = {
        name: hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
        for name, path in paths.items()
    }
    hashes[HEADLINE_CHART_PATH.name] = hashlib.sha256(chart.read_bytes()).hexdigest()
    return hashes


def _comparable(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, float_precision="round_trip")
    for column in ("best_params", "knee_params"):
        if column in frame:
            frame = frame.join(pd.json_normalize(frame.pop(column).map(json.loads)))
    keys = [key for key in ("method", "seed", "trial") if key in frame]
    frame = frame.set_index(keys).sort_index()
    if not frame.index.is_unique:
        raise ValueError(f"{path}: duplicate key in {keys}")
    return frame.drop(columns=[col for col in frame if "seconds" in col])


def compare_runs(candidate: Path, reference: Path = TRACKED) -> None:
    for folder, names in PUBLIC_FILES.items():
        for name in names:
            actual = candidate / folder / name
            published = reference / folder / name
            if name == "config.json" and json.loads(actual.read_text()) != json.loads(published.read_text()):
                raise ValueError(f"{folder}/{name}: dataset or settings changed")
            if name.endswith(".csv"):
                try:
                    pd.testing.assert_frame_equal(
                        _comparable(actual), _comparable(published),
                        check_exact=False, rtol=1e-9, atol=1e-12,
                    )
                except AssertionError as error:
                    raise ValueError(f"{folder}/{name} differs from the snapshot: {error}") from error


def check(candidate: Path | None) -> None:
    for path, expected in _pages(TRACKED).items():
        if path.read_text(encoding="utf-8") != expected:
            raise ValueError(f"{path.name}: stale generated tables")
    validate_headline_chart(HEADLINE_CHART_PATH)
    recorded = json.loads((TRACKED / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in _digests(TRACKED, HEADLINE_CHART_PATH).items():
        if recorded.get(name) != digest:
            raise ValueError(f"{name}: stale published evidence; re-render the snapshot")
    if candidate is not None:
        _pages(candidate)
        compare_runs(candidate)


def publish(candidate: Path | None) -> None:
    # Prepare and validate both chapters before replacing any published file.
    with TemporaryDirectory(dir=ROOT) as workdir:
        stage = Path(workdir)
        source = TRACKED
        updates = []
        if candidate is not None:
            source = stage / "benchmarks"
            for folder, names in PUBLIC_FILES.items():
                (source / folder).mkdir(parents=True)
                for name in names:
                    staged = source / folder / name
                    shutil.copyfile(candidate / folder / name, staged)
                    updates.append((staged, TRACKED / folder / name))
        for path, content in _pages(source).items():
            staged = stage / path.name
            staged.write_text(content, encoding="utf-8")
            updates.append((staged, path))
        chart = render_headline_chart(stage / HEADLINE_CHART_PATH.name, source)
        updates.append((chart, HEADLINE_CHART_PATH))
        manifest = stage / "manifest.json"
        manifest.write_text(json.dumps(_digests(source, chart), indent=2) + "\n", encoding="utf-8")
        updates.append((manifest, TRACKED / manifest.name))
        for staged, target in updates:
            staged.replace(target)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify without writing.")
    parser.add_argument(
        "--from-runs", type=Path, metavar="DIR",
        help="Compare (--check) or publish DIR/quick and DIR/llm_pareto from the CLI.",
    )
    args = parser.parse_args()
    try:
        if args.check:
            check(args.from_runs)
            print("Published evidence matches the supplied runs." if args.from_runs else "Snapshot verified.")
        else:
            publish(args.from_runs)
            print("Updated both READMEs, the headline chart and the evidence manifest.")
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
