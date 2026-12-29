**English** | [한국어](README_KR.md) | [![CI](https://github.com/hyeonsangjeon/Hyperparameters-Optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/hyeonsangjeon/Hyperparameters-Optimization/actions/workflows/ci.yml)

# Hyperparameter optimization lab

A tree learns where to split from data. You choose its maximum depth and the learning rate before training. **Hyperparameter optimization (HPO)** tries different settings within a budget and uses validation scores to choose among them.

| I want to… | Start here |
|---|---|
| Learn HPO | [Choose among three learning rates](#is-a-smaller-learning-rate-always-better) |
| Tune a model on my data | [Run the regression example on a CSV](#use-your-own-data) |
| Check a published number | [Rebuild a table or rerun an experiment](#reproduce-the-results) |

## Is a smaller learning rate always better?

Set aside 89 of the 442 Diabetes records for the final evaluation. This is the **holdout**. Divide the remaining 353 into three folds. Train on two folds and score the third, rotating the validation fold. The cross-validation (CV) score below is the average of the three mean squared errors (MSE).

Keep seed 42, depth 2 and 100 trees fixed. **Which learning rate would you choose if lower error is better?**

<!-- first-grid:start -->

| Learning rate | 0.002 | 0.025 | 0.3 |
|---|---:|---:|---:|
| CV MSE ↓ | 5,305.9 | 3,293.0 | 3,552.7 |

<details><summary>Reveal the choice and final score</summary>

Of these three, `0.025` has the lowest error. Across all 12 candidates, CV selected a learning rate of 0.025, depth 2 and 100 trees. After refitting, the holdout MSE was **2,797.2**.

</details>

<!-- first-grid:end -->

![Measured LightGBM holdout MSE ranges across two seeds on the left, simulated LLM expected accuracy and modeled cost on the right](pic/headline_pareto_benchmark.png)

The left panel shows [fitted models](#chapter-1-measured-lightgbm-results). The right panel shows [a simulation](#chapter-2-simulated-llm-trade-offs).

## First run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run the commands below. The first run downloads dependencies. Neither chapter needs an account or GPU.

```bash
git clone https://github.com/hyeonsangjeon/Hyperparameters-Optimization.git
cd Hyperparameters-Optimization
uv run --locked --python 3.11 hpo-lab benchmark --mode quick --method Grid --output-dir artifacts/first-grid
```

Open `artifacts/first-grid/history.csv`. Its 24 rows cover two seeds. Filter for `seed=42`, `max_depth=2` and `n_estimators=100` to find the three scores above. `runs.csv` records the selected settings and holdout scores.

One `trial` tests one configuration. One `fit` trains one model. For each seed, Grid uses **12 trials × 3 folds + 1 final refit = 37 fits**. The untuned baseline takes four separate fits.

| Tutorial | English | 한국어 |
|---|---|---|
| Real model fits, search strategies, Hyperband, nested CV and SQLite resume | [Chapter 1](HyperParameterInspect_EN.ipynb) | [1장](HyperParameterInspect.ipynb) |
| Choosing among accuracy and cost trade-offs on synthetic items | [Chapter 2](LLMParetoSearch_EN.ipynb) | [2장](LLMParetoSearch.ipynb) |

Read the executed examples on GitHub or open `uv run --locked --extra notebook jupyter lab HyperParameterInspect_EN.ipynb`. For the second chapter, substitute `LLMParetoSearch_EN.ipynb`.

`smoke` checks the installation and omits the middle learning rate. The default `quick` mode uses the published budgets. `full` tries more candidates and adds classification to the first notebook. Set `HPO_MODE` and `HPO_N_JOBS` before starting Jupyter. On the CLI use `--mode` and, for tabular CV, `--n-jobs`.

## Use your own data

Without arguments, the [regression example](examples/tabular_csv.py) uses Diabetes. In the second command, replace `data.csv` and `price` with your file path and target column.

```bash
uv run --locked python examples/tabular_csv.py
uv run --locked python examples/tabular_csv.py --csv data.csv --target price --metric MAE
```

Use independent rows with numeric features and a numeric target. MSE penalizes large misses more heavily. Mean absolute error (MAE) stays in the target's units. Choose your metric **before** searching. Fit any imputation or encoding on each fold's training rows only. Time series and repeated observations of the same subject need a different split strategy.

```python
import pandas as pd
from hpo_lab import DatasetBundle, ExperimentConfig, run_benchmark

data = DatasetBundle.from_frame(pd.read_csv("data.csv"), target="price", metric="MAE")
result = run_benchmark(ExperimentConfig.for_mode("smoke"), dataset=data, methods=("TPE",))
print(result.runs_frame[["method", "best_cv_loss", "holdout_metric", "best_params"]])
result.save("artifacts/my-data")
```

After CV selects a configuration, the engine refits it on all training rows. `best_params` contains settings, not a trained model. For binary classification, try `uv run --locked hpo-lab benchmark --mode smoke --dataset breast_cancer`. Higher ROC AUC is better, so the optimizer minimizes `1 - ROC AUC`.

## Chapter 1: measured LightGBM results

Each method gets the same split and folds per seed. Grid tests a finite lattice. The other methods sample within the same outer bounds. Equal trial counts do not imply equal tree counts or elapsed time.

<!-- benchmark-snapshot:start -->

Diabetes regression, 442 rows, 10 features. Each optimizer used 12 trials and 3-fold CV per seed (17, 42).

| Method | CV MSE ↓ | Holdout MSE ↓ | Holdout range | Improvement | Fits | Search (s) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3,471.7 | 3,661.0 | 3,203.1–4,119.0 | — | 4 | 0.02 |
| Grid | 3,317.7 | 3,011.5 | 2,797.2–3,225.7 | +17.2% | 37 | 0.39 |
| Random | 3,227.6 | 3,294.2 | 2,875.3–3,713.1 | +10.0% | 37 | 0.37 |
| TPE | 3,266.4 | 3,149.9 | 2,884.8–3,415.0 | +13.5% | 37 | 0.43 |
| GP | 3,249.8 | 3,185.4 | 2,858.7–3,512.2 | +12.7% | 37 | 0.53 |
| CMA-ES | 3,271.5 | 3,273.4 | 2,892.7–3,654.1 | +10.5% | 37 | 0.48 |

[config.json](benchmarks/quick/config.json) / [environment.json](benchmarks/quick/environment.json) / [runs.csv](benchmarks/quick/runs.csv) / [summary.csv](benchmarks/quick/summary.csv) / [history.csv](benchmarks/quick/history.csv)<br>
Python 3.11.17 / 2026-12-29 UTC / `hpo_lab` [`e254ab4`](https://github.com/hyeonsangjeon/Hyperparameters-Optimization/commit/e254ab4974e1d02b8fb77f0b78e6c73cf4b67260)

<!-- benchmark-snapshot:end -->

Compare Grid and Random by CV MSE, then by holdout MSE. Their order reverses. If you use the holdout to pick a method, it can no longer give you an independent estimate of that choice. In the nested CV example in [Chapter 1](HyperParameterInspect_EN.ipynb), inner folds select settings and outer folds evaluate that procedure. You can see an example where tuning actually increases the error.

Scores and times are means across two seeds. We compute `(baseline MSE - tuned MSE) / baseline MSE` for each seed, then average those improvements. The range shows the two observations, not a confidence interval. Both the data split and the search randomness change with the seed. `requested_trees_cv` excludes the final refit. `timing_basis` describes what each timer includes. Hardware and parallelism affect elapsed time.

## Chapter 2: simulated LLM trade-offs

**This exercise neither trains nor calls an LLM.** The [simulator](src/hpo_lab/llm_pareto.py) uses synthetic features such as item difficulty and token counts to estimate probabilities of correct answers, latency, memory and cost. Accuracy is the mean probability, and cost combines serving and amortized training estimates. Equal accuracy across training backends is an assumption. Search and scoring times measure work on the local CPU.

Grid varies backend, quantization and reasoning effort, fixing five other parameters. Random, NSGA-II and MOTPE explore all eight. **The scoring counts match, not the search spaces.** Scoring three batches does not train three models. This comparison cannot isolate the optimizer's effect.

On the Pareto frontier, you cannot lower error or cost without increasing the other. Hypervolume (HV) measures the area the frontier dominates relative to an error rate of 1 and a cost of USD 8 per 1,000 requests. Higher is better for the same reference. Accuracy and cost describe **one selected compromise**, not the entire frontier.

<!-- llm-pareto-snapshot:start -->

360 synthetic items, seeds 17, 42, 91, 103, 211. Each optimizer scored 24 candidates in 3 batches. The table shows simulated holdout results.

| Method | HV ↑ | Expected accuracy ↑ | Modeled USD/1k ↓ | Batch scores | Final candidates |
|---|---:|---:|---:|---:|---:|
| Baseline | 3.096 ± 0.057 | 54.0% ± 1.0% | 2.263 ± 0.007 | 3 | 1 |
| Grid | 5.022 ± 0.045 | 75.1% ± 0.8% | 2.001 ± 0.004 | 72 | 7 |
| Random | 4.788 ± 0.169 | 67.3% ± 2.5% | 1.941 ± 0.568 | 72 | 3–10 |
| NSGA-II | 4.640 ± 0.255 | 69.0% ± 9.9% | 2.377 ± 0.594 | 72 | 3–7 |
| MOTPE | 4.966 ± 0.125 | 67.3% ± 4.1% | 1.988 ± 0.416 | 72 | 5–10 |

[config.json](benchmarks/llm_pareto/config.json) / [environment.json](benchmarks/llm_pareto/environment.json) / [runs.csv](benchmarks/llm_pareto/runs.csv) / [summary.csv](benchmarks/llm_pareto/summary.csv) / [trials.csv](benchmarks/llm_pareto/trials.csv) / [pareto.csv](benchmarks/llm_pareto/pareto.csv)<br>
Python 3.11.17 / 2026-12-29 UTC / `hpo_lab` [`e254ab4`](https://github.com/hyeonsangjeon/Hyperparameters-Optimization/commit/e254ab4974e1d02b8fb77f0b78e6c73cf4b67260)

<!-- llm-pareto-snapshot:end -->

On the selection frontier, normalize errors and costs separately to 0–1 and choose the point nearest the origin by Euclidean distance. Only then score each distinct candidate on that frontier once on the holdout. Final candidate counts show the range across seeds. The `±` values are half-widths of Student t 95% confidence intervals for means over five seeds. Read accuracy half-widths in percentage points. These intervals do not quantify uncertainty in production performance.

To trace the star in the first figure, find MOTPE with the seed shown in the plot in `runs.csv`. Match `knee_trial` to `trial` for that method and seed in `trials.csv`. The selected row has `is_knee` set to true. It may not appear in `pareto.csv`, which contains only points still on the frontier after holdout scoring.

## Reproduce the results

**1. Check the archived evidence.** `--check` reads without writing. Omit it to redraw the headline chart and regenerate both README tables from `benchmarks/` without fitting any models.

```bash
uv run --locked python tools/render_benchmark_snapshot.py --check
```

**2. Rerun and compare.** These commands leave the published files untouched. Reusing an explicit output directory replaces its result files. Omit `--output-dir` for a fresh directory under `artifacts/<command>/` on each run.

```bash
uv run --locked hpo-lab benchmark --mode quick --output-dir artifacts/recheck/quick
uv run --locked hpo-lab llm-pareto --mode quick --output-dir artifacts/recheck/llm_pareto
uv run --locked python tools/render_benchmark_snapshot.py --from-runs artifacts/recheck --check
```

The comparison covers settings, seeds, trials, selections and scores. Floating-point tolerances are `1e-9` relative and `1e-12` absolute. Timing and environment metadata are recorded separately. `evaluation_kind` distinguishes `measured` tabular scores from `simulated` LLM outcomes. SQLite resume fills the remaining trial budget. It does not guarantee the same subsequent candidates as an uninterrupted run.

**3. Only to replace the snapshot**, run `uv run --locked python tools/render_benchmark_snapshot.py --from-runs artifacts/recheck`. Supply complete default `quick` runs for both chapters. Review the evidence and chart together. Keep personal data and private results out of commits.

If comparison fails, check methods, seeds and split identifiers in `config.json` first. `n_estimators_step` sets the increment in tree count. In the simulator, `categorical_choices` lists all options available to the non-Grid methods. Then compare code and package versions in `environment.json` and inspect the trial histories for the reported method and seed. Replacing the snapshot before investigating would hide the difference.

### Edit the notebooks and code

Edit the [notebook source](tools/build_notebooks.py), not the `.ipynb` files. Prose-only changes keep the published outputs. When code or runtime inputs change, execute each Korean chapter once and copy the results to its identical English code cells.

```bash
uv sync --locked --extra dev --python 3.11
uv run --locked python tools/build_notebooks.py
uv run --locked python tools/execute_notebooks.py
uv run --locked --extra dev pytest
```

The package requires Python 3.10 or later. CI uses the lockfile on Python 3.11. With pip, install notebook support in a virtual environment using `python -m pip install -r requirements.txt`. Pip does not apply `uv.lock`. The original `python benchmark_hpo_algorithms.py --mode quick` entry point still works.

### Further reading

- The [agent skill](skills/hpo-experiment-design/SKILL.md) is a checklist for adapting the experiment design to another project. Enforce the rules with tests in that project.
- For actual hardware and model measurements, see [tune-shrink-serve](https://github.com/hyeonsangjeon/tune-shrink-serve) and [when-reasoning-pays-off](https://github.com/hyeonsangjeon/when-reasoning-pays-off).
- Hyeonsang Jeon, [Hyperparameter optimization in AI modeling](http://www.itdaily.kr/news/articleView.html?idxno=210339), ITDAILY (2022), and [AutoDL talk](https://youtu.be/QMorERxb1YY), AI Innovation (2020). The original PDFs in the repository root describe earlier experiments.

[Hyeonsang Jeon](https://github.com/hyeonsangjeon) / [MIT License](LICENSE)
