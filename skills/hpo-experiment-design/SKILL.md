---
name: hpo-experiment-design
description: Plan or audit hyperparameter optimization (HPO) experiments. Use for tabular benchmarks, Optuna studies, pruning, and LLM quality-cost Pareto search. Check for holdout leakage, mismatched budgets, seed sensitivity, and claims that confuse simulations with measurements.
---

# Design and audit an HPO experiment

## When to use this skill

Use this protocol to plan a search, review a notebook, or assess a claim that one optimizer beats another.
Start by naming the decision: are you choosing a search strategy, a model configuration, or a point on a quality-cost curve?
For a review, identify which results support that decision and what evidence is missing.

## Experiment invariants

- **Split before searching.** Within each seed, share the same selection folds and holdout across methods. Keep the holdout out of exploration, pruning, tuning and operating-point selection.
- **Name the budget unit.** Equal trial counts do not guarantee equal numbers of fits, training steps, tokens, dollars or seconds. Record the actual work.
- **Separate selection from reporting.** Choose candidates using cross-validation (CV) only. Score each selected candidate once on holdout per method and seed. Never use those scores to revise the selection.
- **Preserve the evidence.** Save the input fingerprint, exact settings, trial history, selected parameters, runtime versions and per-seed results. Identify measured and simulated quantities separately.

## Design protocol

### 1. Specify the comparison

Fix the objective, units, direction, stopping conditions and selection rule before running a trial.
Include an untuned baseline on the same splits. Report its work separately from the tuning budget.
Keep four choices distinct:

| Choice | Question | Examples |
|---|---|---|
| Search strategy | Which candidate comes next? | Grid, Random, TPE, GP, CMA-ES, NSGA-II, MOTPE |
| Resource allocation | Which trials get more work? | Successive Halving, Hyperband |
| Execution framework | What runs and stores the trials? | Optuna, Ray Tune |
| Evaluation protocol | Which data inform each decision? | Stratified splits, CV, nested CV, final holdout |

Choose splits that reflect deployment. Stratify by class or workload when appropriate; respect groups or time order when observations are dependent.
Use nested CV to estimate performance of the entire tuning procedure: repeat selection inside each outer training fold and score only on its untouched outer fold.

### 2. Check the search space and budget

List every varying and fixed parameter for each method. Use log scales for positive rates that span orders of magnitude.
Sample conditional parameters only on the branches that use them. Encode constraints such as `num_leaves <= 2^max_depth` for bounded trees and `lora_alpha = rank * ratio` for LoRA.

For a trial-matched comparison, require `grid_size == n_trials`, check every Grid value against the allowed domain, and reuse the same CV folds.
If methods vary different axes, describe the comparison as one between those search setups. It cannot isolate the sampler's effect.

Start with Random as a reference. Grid suits a small discrete space; TPE can handle mixed or conditional parameters.
Consider a Gaussian process (GP) for expensive low-dimensional searches, CMA-ES for interacting continuous variables, and NSGA-II or MOTPE for conflicting objectives.
Record how many trials each adaptive sampler spends on initial exploration.

### 3. Account for work

For a complete tabular search, count `n_trials * cv_folds` fits plus the final refit. Record parallelism and elapsed time.
For single-objective Optuna pruning, train incrementally. At each resource rung, call `trial.report(loss, step)` and raise `TrialPruned` if `trial.should_prune()` is true.
Count resources used by pruned trials too. A configured pruner alone proves no savings.

### 4. Freeze the selection

For one objective, select the best CV score in the declared direction. For multiple objectives, retain non-dominated candidates:
no other candidate is at least as good on every objective and strictly better on one.
Choose an operating point (the knee) with a rule fixed in advance. Keep the trial ID even if the point is later dominated on holdout.

In the lab's **tabular** two-objective example, complexity is `n_estimators * num_leaves`.
On the CV Pareto front, min-max scale CV loss and `log1p(complexity)` separately. Choose the point with the smallest **sum** of these values.
Refit only the chosen model on the full selection split before scoring it on holdout. The LLM example uses a different rule.

### 5. Report variation across seeds

Show per-seed results. For `n >= 2`, the Student-t 95% interval is the mean plus or minus `t_{0.975, n-1} * s / sqrt(n)`, where `s` is the sample standard deviation across seeds.
At `n = 2`, show both values or their range; the interval is unstable. One seed gives no across-seed interval.
Even five splits of one cohort reuse items. Treat the intervals as descriptive, not as proof that a ranking generalizes.

## Worked example: offline LLM Pareto search

The lab runs a **synthetic simulator** (`evaluation_kind=simulated`). It trains no model and calls no API.
Accuracy is the mean probability of correctness, not a fraction of observed answers.
Cost in USD per 1,000 requests combines assumed serving and amortized training costs. It is not a bill.
Hidden reasoning token counts, p95 latency in milliseconds and VRAM in GiB also come from formulas.
`search_seconds` measures local search time; `eval_seconds` times one trial's CV scoring. Neither measures inference latency.

### What quick mode matches

The cohort seed (2026) fixes 360 synthetic items. Five split seeds each reserve 20% for holdout, stratified by workload.
`evaluate_llm_cv` divides the selection items into stratified scoring batches. It averages batch estimates without training on any fold.
Use `analyze_llm_regimes` on selection items only to explore the assumptions by workload and backend.

The match is **evaluation count only**: 24 trials × 3 batches = 72 CV evaluations per optimizer per seed. The untuned baseline uses one configuration.
Grid varies three axes: backend (HF PEFT or Unsloth), quantization (BF16, INT4 PTQ or INT4 QAT), and reasoning effort.
Random, NSGA-II and MOTPE vary all eight, including LoRA rank, alpha ratio, learning rate, temperature and top-p.
Neither search-space coverage nor elapsed time is matched.

### How to trace the LLM knee

1. Minimize expected error and estimated cost. On each method's CV Pareto front for one seed, min-max normalize each axis separately. A zero-range axis contributes zero.
2. Pick `argmin(np.hypot(norm_error, norm_cost))`: the smallest Euclidean (L2) distance to the ideal point `(0, 0)`. Break ties by first position.
3. Score each distinct CV Pareto configuration once on holdout. Reuse the knee's score; do not pick a new knee. Holdout evaluation counts can differ across methods.
4. Report the non-dominated holdout subset and its hypervolume. Compare fronts using the same reference point, here `(1.0, 8.0)` in error and USD per 1,000 requests. Larger hypervolume is better.
5. For each optimizer, match `runs.csv` to `trials.csv` by method, seed and one-based `knee_trial` → `trial`. Check `knee_rule` and `is_knee`. A dominated knee still has a run and trial record but no row in `pareto.csv`. The untuned baseline has a run and a single point, not a search history.

For deployment, validate the shortlist on the intended model, workload and hardware. Check how the provider counts hidden tokens before estimating charges.
Examples of separate measurement studies: [LoRA and serving precision](https://github.com/hyeonsangjeon/tune-shrink-serve) and [reasoning effort](https://github.com/hyeonsangjeon/when-reasoning-pays-off).

## Failure modes to test

| Suspected problem | Check |
|---|---|
| Holdout leakage | Change only holdout features. CV scores, selected parameters and the knee trial must stay fixed. |
| Unequal work | Compare completed trial counts, folds, resource usage and any early stops. |
| Misleading frontier | Verify dominance and the hypervolume reference point; check whether the selected knee disappeared on holdout. |
| Unsupported performance claim | Trace each value to a measured run or simulator assumption and check the units. |

## Verification in this repository

Run smoke checks for both paths and the test suite:

```bash
uv run --locked --python 3.11 hpo-lab benchmark --mode smoke
uv run --locked --python 3.11 hpo-lab llm-pareto --mode smoke
uv run --locked --extra dev pytest
```

Each CLI run creates a fresh directory under `artifacts/benchmark/` or `artifacts/llm-pareto/` unless you pass `--output-dir`.
Check `config.json` for the `dataset` or `cohort` and the effective `experiment` settings (`methods`, `n_trials`, folds and seeds).
Use `environment.json` for runtime versions, `history.csv` (tabular) or `trials.csv` (LLM) for individual evaluations, and `runs.csv` to verify `summary.csv`.

## Reporting checklist

- [ ] State the decision, objective, units and optimization direction.
- [ ] Name the matched budget and disclose differences in search spaces or work.
- [ ] Separate CV selection scores from final holdout scores.
- [ ] Show individual seeds and explain what the uncertainty estimate covers.
- [ ] Label simulated quantities and identify which timings were measured.
- [ ] Link each reported result to its settings, trial records and environment.
