---
name: hpo-experiment-design
description: Design and audit leakage-free, equal-budget, multi-seed, 95%-CI hyperparameter optimization (HPO) experiments for tabular ML and LLM decoding, reasoning-effort, and LoRA multi-objective Pareto search. Use when setting up HPO benchmarks, reviewing optimizer comparisons, building Optuna/Hyperband studies, or tuning LLM cost-quality trade-offs.
---

# HPO Experiment Design & Audit

Design, execute, and audit hyperparameter optimization (HPO) experiments so optimizer comparisons are leakage-free, matched on evaluation budget, replicated across seeds, and honest about scope.

## When to Use / Do Not Use

**Use this skill when:**
- Setting up or reviewing HPO benchmarks comparing search strategies (Grid, Random, TPE, GP, CMA-ES, NSGA-II, MOTPE).
- Building Optuna or Ray Tune studies, Successive Halving / Hyperband multi-fidelity sweeps, or Nested CV evaluations.
- Designing multi-objective LLM decoding, reasoning-effort, or LoRA fine-tuning Pareto experiments balancing quality, cost, and latency.
- Auditing notebooks, scripts, benchmark tables, or PRs that claim one optimizer or tuning setup beats another.

**Do not use this skill when:**
- Debugging an unrelated data pipeline bug, syntax error, or single-run crash without hyperparameter search.
- Benchmarking general software micro-kernels that have no train/validation/holdout split or search space.
- Making production SLA or hardware sizing promises from offline surrogate models without live GPU or API validation.

## Five Non-Negotiable Experiment Invariants

1. **Zero Holdout Leakage**
   - Construct one fixed or stratified train/holdout split per seed before any search begins.
   - Perform hyperparameter selection, early-stopping decisions, and Pareto-knee selection strictly on cross-validation (CV) metrics.
   - Evaluate the unseen holdout split strictly once per completed `(method, seed)` run after CV selection finishes.
   - Use Nested CV whenever estimating tuning optimism bias or comparing distinct model families post-tuning.

2. **Matched Evaluation Budget**
   - Hold candidate trial count (`n_trials`), CV fold count, deterministic CV fold splits, and outer search bounds identical across all compared optimizers.
   - Enforce `grid_size == n_trials` whenever Grid search is compared against continuous or adaptive samplers.
   - Account explicitly for model-fit counts, resource units (epochs, boosting rounds, tokens), and parallelism (`n_jobs`); never compare wall-clock time without fit counts.

3. **Multi-Seed Replication & 95% CI**
   - Run `>= 3` independent seeds whenever compute permits; never crown a universal winner from a single seed.
   - Report the mean together with the Student-$t$ 95% confidence interval (`t_{0.975, n-1} * s / sqrt(n)`) for `n >= 2`.
   - When interactive or CI budgets constrain runs to `n = 2`, present the observed `[min, max]` range alongside the mean and label the table an equal-budget snapshot, not a universal leaderboard.

4. **Layer Separation**
   - Keep four architectural layers separate in code, tables, and prose:
     1. **Search strategy**: Grid, Random, TPE, Gaussian Process (GP), CMA-ES, NSGA-II, MOTPE.
     2. **Resource allocation**: Successive Halving, Hyperband (real intermediate pruning).
     3. **Execution framework**: Optuna, Ray Tune, storage backends (e.g., SQLite resume).
     4. **Evaluation protocol**: Train/holdout isolation, deterministic CV, Nested CV, multi-seed aggregation.
   - Never list a framework (such as Optuna) as a search algorithm or attribute pruner resource savings to a sampler.

5. **Reproducible Provenance**
   - Save the exact seed list, search bounds, CV fold count, split/objective fingerprint, lockfile or package versions, and machine-readable artifacts (`config.json`, `runs.csv`, `history.csv`, `summary.csv`, `best_params.json`).
   - Clearly distinguish offline surrogate or calibrated CPU benchmarks from live GPU or production API measurements.

## Step-by-Step Design Protocol

1. **Lock the objective contract and data splits**
   - Fix the primary metric, optimization direction (`minimize` or `maximize`), stratification target (`StratifiedKFold` for classification, `KFold` for regression), train/holdout split per seed, and deterministic CV fold indices.
   - Evaluate an untuned baseline under the exact same split and CV contract so relative improvement is always anchored to a shared reference.

2. **Define a valid, well-scaled search space**
   - Place learning rates, regularization penalties, and weight decay on log scales (`log=True`); keep depths, ranks, batch sizes, and discrete schedules on integer or categorical domains.
   - Encode domain constraints directly at sample time instead of discarding invalid trials post hoc:
     - GBDTs: `num_leaves <= 2^max_depth` (avoid redundant or over-parameterized trees).
     - LoRA adapters: `lora_alpha = rank * ratio` (couple scaling factor to rank cleanly).
     - Conditional parameters: sample branch-specific parameters only when their parent option is active.

3. **Match evaluation budgets and wire real multi-fidelity pruning**
   - Assert `grid_size == n_trials` and identical outer bounds for every compared method before starting a sweep.
   - Set startup exploration budgets explicitly for surrogate samplers (e.g., `n_startup_trials` for TPE or GP) and log sampler overhead separately from model training time.
   - When evaluating Successive Halving or Hyperband, train incrementally across explicit resource rungs (`min_resource -> ... -> max_resource`), report intermediate validation loss via `trial.report(loss, step)`, and stop weak trials via `trial.should_prune()` (`TrialPruned`); track both pruned counts and total resource units consumed.

4. **Execute across seeds and persist full provenance**
   - Run every `(method, seed)` cell independently with isolated RNG seeds on the shared per-seed train/holdout split and deterministic CV folds.
   - Use resumable storage (such as SQLite) for long studies and write machine-readable artifacts for every run:
     - `config.json` — mode, trial/fold budget, seed list, search bounds, and objective contract.
     - `history.csv` — per-trial hyperparameters, CV loss, prune state, resource units, and duration.
     - `runs.csv` — per-`(method, seed)` best CV loss, unseen holdout loss, fit count, and elapsed time.
     - `summary.csv` — multi-seed mean, standard deviation, Student-$t$ 95% CI, and observed range.
     - `best_params.json` & environment metadata — selected parameters plus Python/package versions.

5. **Select configurations and Pareto knees strictly on CV**
   - Pick single-objective winners exclusively by best CV loss (never by holdout score).
   - For multi-objective studies, extract the non-dominated CV Pareto frontier and choose the operating point via normalized knee selection (`argmin(norm_error + norm_cost)`) or an explicit pre-registered latency/cost SLA cap.

6. **Evaluate holdout once and report uncertainty honestly**
   - Refit each CV-selected configuration on the full training split, evaluate once on the unseen holdout set, and report mean plus Student-$t$ 95% CI (`t_{0.975, n-1} * s / sqrt(n)`) or observed `[min, max]` range at `n = 2`.
   - Use Nested CV when estimating tuning bias, and state dataset size, budget, seed count, hardware, and whether measurements are offline calibrated surrogates or live execution.

## LLM Decoding, Reasoning-Effort & LoRA Multi-Objective Pareto Rules

- **Optimize at least two objectives jointly**: Evaluate quality or error alongside cost (USD per 1k requests or tokens) or latency (TTFT, TPOT, p95 end-to-end) using non-dominated Pareto frontiers and 2D Hypervolume (`NSGA-II`, `MOTPE`, or matched Random baselines) rather than single-metric accuracy alone.
- **Account for billed hidden reasoning tokens across workload strata**:
  - Compute total output cost and latency from `visible_tokens + hidden_reasoning_tokens` when tuning `reasoning_effort`, `max_completion_tokens`, `temperature`, or `top_p`.
  - Evaluate separately across workload strata (short factual QA, multi-step reasoning, structured extraction, domain adaptation) because extra reasoning budget pays off on complex reasoning strata while inflating cost and latency on short factual tasks.
- **Separate training-backend efficiency from serving-precision trade-offs**:
  - Keep training-time hyperparameters and backends (HF PEFT vs Unsloth, LoRA `rank`, `lora_alpha = rank * ratio`, target modules, learning rate) distinct from serving-time precision and runtime choices (BF16 vs INT4 PTQ/QAT, KV-cache footprint, batch concurrency).
  - Do not attribute serving throughput gains from INT4 quantization to LoRA hyperparameter search, or vice versa.
- **Pair offline CPU Pareto search with hardware/API-measured companion benchmarks**:
  - Use offline surrogate or calibrated CPU Pareto sweeps to validate search spaces, multi-objective samplers, and knee-selection logic reproducibly on any machine.
  - Validate shortlisted Pareto frontier configurations against live GPU or API measurements before making deployment decisions:
    - [`hyeonsangjeon/tune-shrink-serve`](https://github.com/hyeonsangjeon/tune-shrink-serve) — H100 Unsloth LoRA → TorchAO INT4 → vLLM serving measurements.
    - [`hyeonsangjeon/when-reasoning-pays-off`](https://github.com/hyeonsangjeon/when-reasoning-pays-off) — measured reasoning-effort cost, latency, quality, and PTU↔PAYG capacity planning.

## Common Failure Modes & Anti-Patterns

| Anti-pattern | Symptom | Required fix |
|---|---|---|
| Holdout peeking | Parameters or Pareto knees chosen using test/holdout scores | Freeze holdout until final evaluation; select strictly on CV; use Nested CV for bias estimation |
| Mismatched Grid vs Random budgets | Grid evaluates 27 points while Random/TPE gets 50–100 trials | Enforce `grid_size == n_trials`, shared outer bounds, and identical CV fold counts |
| Calling Optuna an algorithm | Tables compare "Grid vs Random vs Optuna" as peer algorithms | Separate framework (Optuna/Ray Tune) from sampler (TPE/GP/CMA-ES/NSGA-II) and pruner (Hyperband) |
| Fake pruning | Hyperband enabled without `trial.report()` / `trial.should_prune()` or incremental rungs | Report intermediate loss at each resource rung and raise `TrialPruned` when `should_prune()` is true |
| Single-seed leaderboard claims | Universal optimizer ranking declared from 1 seed without error bars | Run `>= 3` seeds (or show observed range for `n = 2`), report 95% CI, and scope claims to the setup |
| CV-vs-holdout apples-to-oranges | Comparing one method's CV score against another method's holdout score | Report CV selection loss and unseen holdout loss in separate columns for every compared method |
| Hidden reasoning token omission | Cost or latency computed from visible output tokens only | Bill total output as visible + hidden reasoning tokens and report per-stratum quality/cost Pareto fronts |

## Optimizer & Pruner Selection Guide

Select search strategies and resource allocators by space geometry and evaluation cost — never by universal leaderboard folklore:

| Component | Layer | Best fit | Caution |
|---|---|---|---|
| Grid | Search strategy | Tiny discrete spaces (`<= 25` points); transparent baseline | Suffers curse of dimensionality; must satisfy `grid_size == n_trials` |
| Random | Search strategy | Broad initial scouting; strong parallelizable baseline | Does not exploit prior evaluations; keep as matched baseline |
| TPE | Search strategy | Mixed discrete/continuous and conditional search spaces | Needs startup exploration trials and multi-seed variance checks |
| GP (Bayesian) | Search strategy | Low-dimensional, smooth, expensive-to-evaluate objectives | Cubic surrogate scaling overhead as trial count grows |
| CMA-ES | Search strategy | Continuous parameters with strong pairwise interactions | Poor fit for unencoded categoricals or deep conditionals |
| NSGA-II / MOTPE | Search strategy | 2–3 conflicting objectives (error vs cost/latency Pareto front) | Track 2D Hypervolume and select knees on CV, never holdout |
| Hyperband / SHA | Resource allocator | Iterative models with meaningful early validation curves | Requires real `trial.report()` / `trial.should_prune()` rungs |

## Verification Commands (This Repository)

Run fast smoke verification and the test suite with `uv`:

```bash
uv run hpo-lab benchmark --mode smoke
uv run hpo-lab llm-pareto --mode smoke
uv run pytest
```

For multi-seed tabular benchmarks, use `--mode quick` (2 seeds, tutorial snapshot) or `--mode full` (3 seeds, 60 trials, 5-fold CV) and inspect generated CSV/JSON artifacts under `artifacts/latest/`.

## Pre-Claim Output Checklist

Before reporting any HPO conclusion or benchmark table, verify every item:

- [ ] Holdout split was fixed/stratified per seed and evaluated strictly once after CV selection.
- [ ] All compared methods share identical `n_trials` (`grid_size == n_trials`), CV folds, and outer bounds.
- [ ] Model-fit counts, resource units, and wall-clock time are reported alongside quality scores.
- [ ] Multi-seed mean plus Student-$t$ 95% CI (or observed range when `n = 2`) is reported without universal-winner claims.
- [ ] Search strategy, resource allocation, execution framework, and evaluation protocol are cleanly separated.
- [ ] Multi-objective LLM studies report non-dominated Pareto frontiers, 2D Hypervolume, billed hidden reasoning tokens, and workload strata.
- [ ] Provenance artifacts (`config.json`, `runs.csv`, `summary.csv`, versions, seeds) are persisted and offline vs live hardware/API measurements are explicitly labeled.
