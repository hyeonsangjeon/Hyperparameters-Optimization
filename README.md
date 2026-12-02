[**English**](README.md) | [한국어](README_KR.md)

# Hyperparameter Optimization Learning Lab

[![CI](https://github.com/hyeonsangjeon/Hyperparameters-Optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/hyeonsangjeon/Hyperparameters-Optimization/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Jupyter](https://img.shields.io/badge/Jupyter-ready-orange.svg)](HyperParameterInspect_EN.ipynb)

![Equal-budget HPO & LLM Pareto benchmark results](pic/headline_pareto_benchmark.png)

*Generated directly from tracked runs in [`benchmarks/quick/runs.csv`](benchmarks/quick/runs.csv) and [`benchmarks/llm_pareto/runs.csv`](benchmarks/llm_pareto/runs.csv) via `tools/render_benchmark_snapshot.py`.*

A reproducible, bilingual tutorial for learning **how to design and evaluate HPO
experiments** across both tabular ML and LLM decoding / reasoning-effort / LoRA
multi-objective search — not just how to call optimizer libraries.

## Two bilingual notebook chapters

| Chapter | Focus | English | 한국어 |
|---|---|---|---|
| **Chapter 1 — Core Tabular HPO Lab** | Equal-budget Grid/Random/TPE/GP/CMA-ES, Hyperband pruning, Nested CV, SQLite resume | [`HyperParameterInspect_EN.ipynb`](HyperParameterInspect_EN.ipynb) | [`HyperParameterInspect.ipynb`](HyperParameterInspect.ipynb) |
| **Chapter 2 — LLM Decoding, Reasoning Effort & LoRA (Unsloth) Pareto Search** | Multi-objective Grid/Random/NSGA-II/MOTPE across workloads, hidden reasoning tokens, HF PEFT vs Unsloth, and BF16/INT4 PTQ/QAT | [`LLMParetoSearch_EN.ipynb`](LLMParetoSearch_EN.ipynb) | [`LLMParetoSearch.ipynb`](LLMParetoSearch.ipynb) |

Each bilingual pair shares byte-identical code cells and differs only in
explanatory text. Committed `quick`-mode outputs let GitHub render all result
tables and charts without requiring visitors to run the cells first.

## What makes this tutorial different

- Separates **search algorithms**, **resource allocation**, **frameworks**, and
  **evaluation design**.
- Compares Grid, Random, TPE, Gaussian Process, and CMA-ES under matched trial,
  fold, split, and search-bound budgets.
- Extends the same leakage-free contract to **multi-objective LLM Pareto search**
  (Grid, Random, NSGA-II, MOTPE) covering decoding (`temperature`, `top_p`),
  `reasoning_effort` hidden tokens, Unsloth vs HF PEFT LoRA, and INT4 quantization.
- Reports CV selection metrics, unseen holdout performance, fit/CV-eval counts,
  wall-clock cost, multiple seeds, and Student-t 95% confidence intervals.
- Implements real Hyperband pruning with intermediate reporting and incremental
  LightGBM training.
- Includes conditional spaces, nested CV, multi-objective Pareto optimization,
  classification support, SQLite resume, CLI export, an agent skill (`SKILL.md`),
  and CI notebook execution.
- Avoids hard-coded claims that one optimizer is universally best.

<!-- benchmark-snapshot:start -->

## ⚡ Reproducible benchmark snapshot

**Diabetes regression · 442 samples · 10 features · LightGBM · 12 trials/method · 3-fold CV · seeds 17, 42**

| Method | Holdout MSE ↓ | Observed range | Improvement vs baseline ↑ | Search time ↓ | Fits | Good fit |
|---|---:|---:|---:|---:|---:|---|
| **Grid** | 3011.5 | 2797.2–3225.7 | +17.2% | 0.98s | 37 | Small discrete spaces; transparent baseline |
| **TPE** | 3149.9 | 2884.8–3415.0 | +13.5% | 1.77s | 37 | Mixed and conditional spaces |
| **GP** | 3185.4 | 2858.7–3512.2 | +12.7% | 1.43s | 37 | Low-dimensional, expensive objectives |
| **CMA-ES** | 3273.4 | 2892.7–3654.1 | +10.5% | 1.24s | 37 | Continuous parameters with interactions |
| **Random** | 3294.2 | 2875.3–3713.1 | +10.0% | 1.35s | 37 | Space scouting and a strong baseline |
| **Baseline** | 3661.0 | 3203.1–4119.0 | — | 0.06s | 4 | Untuned reference |

> **Interpretation:** This is a reproducible equal-budget snapshot, not a universal leaderboard. With only two seeds, read the mean together with the observed range. Search time varies by hardware and parallel settings.

Source: [`runs.csv`](benchmarks/quick/runs.csv) · [config](benchmarks/quick/config.json) · [environment](benchmarks/quick/environment.json) (Python 3.14.2)<br>
Source commit: [`8143cd2`](https://github.com/hyeonsangjeon/Hyperparameters-Optimization/commit/8143cd2ce9a01d3eda26ed4778741f94065af29c) · Reproduce: `uv run hpo-lab benchmark --mode quick`

<!-- benchmark-snapshot:end -->

<!-- llm-pareto-snapshot:start -->

## 🎯 Reproducible LLM Pareto benchmark snapshot

**LLM decoding, reasoning effort, and LoRA cohort · 360 items (3 workloads) · 24 trials/method · 3-fold CV · 5 seeds (17, 42, 91, 103, 211)**

| Method | Holdout HV ↑ (mean ± 95% CI) | Knee Acc ↑ (mean ± 95% CI) | Knee Cost/1k ↓ (mean ± 95% CI) | CV evals | Good fit |
|---|---:|---:|---:|---:|---|
| **Grid** | 5.022 ± 0.045 | 75.1% ± 0.8% | $2.001 ± 0.004 | 72 | Compact categorical sweeps when grid_size == n_trials |
| **MOTPE** | 4.966 ± 0.125 | 67.3% ± 4.1% | $1.988 ± 0.416 | 72 | Mixed discrete/continuous multi-objective spaces |
| **Random** | 4.788 ± 0.169 | 67.3% ± 2.5% | $1.941 ± 0.568 | 72 | Parallelizable multi-objective scouting baseline |
| **NSGA-II** | 4.640 ± 0.255 | 69.0% ± 9.9% | $2.377 ± 0.594 | 72 | Population-based Pareto search at larger budgets |
| **Baseline** | 3.096 ± 0.057 | 54.0% ± 1.0% | $2.263 ± 0.007 | 3 | Untuned HF PEFT bf16 default (no reasoning) |

> **Interpretation:** This is a **deterministic CPU offline item-cohort benchmark** built for zero-GPU CI reproducibility. Every Pareto frontier and knee is selected strictly on CV before a single unseen holdout evaluation (`HV ref = (1.0, $8.0)`). `Grid` fixes continuous knobs to strong defaults across all 24 categorical cells while adaptive samplers explore all 8 dimensions, so read each mean alongside its Student-t 95% CI. For live hardware and API measurements, see [`tune-shrink-serve`](https://github.com/hyeonsangjeon/tune-shrink-serve) (H100 Unsloth LoRA → TorchAO INT4 → vLLM) and [`when-reasoning-pays-off`](https://github.com/hyeonsangjeon/when-reasoning-pays-off) (Azure AI Foundry GPT-5.2 & Ollama).

Source: [`runs.csv`](benchmarks/llm_pareto/runs.csv) · [`pareto.csv`](benchmarks/llm_pareto/pareto.csv) · [`summary.csv`](benchmarks/llm_pareto/summary.csv) · [config](benchmarks/llm_pareto/config.json) · [environment](benchmarks/llm_pareto/environment.json) (Python 3.11.17)<br>
Reproduce: `uv run hpo-lab llm-pareto --mode quick`

<!-- llm-pareto-snapshot:end -->

## Agent Skill (`SKILL.md`)

Reuse the repository's experimental-design checklist directly inside coding
agents via [`skills/hpo-experiment-design/SKILL.md`](skills/hpo-experiment-design/SKILL.md):

- **Claude Code / GitHub Copilot CLI / Codex:** Install or point your agent at
  `skills/hpo-experiment-design/SKILL.md` to enforce zero-holdout-leakage,
  matched-budget, multi-seed 95% CI, and LLM Pareto-audit guardrails automatically.

## Related ecosystem / companion repositories

This lab focuses on **deterministic CPU-reproducible HPO methodology**. For live
hardware and API measurements on the same LLM optimization axes, see the two
companion repositories:

- [**`hyeonsangjeon/tune-shrink-serve`**](https://github.com/hyeonsangjeon/tune-shrink-serve) —
  Real H100 GPU measurements of Mi:dm 2.0 × KorMedMCQA Unsloth LoRA → TorchAO
  INT4 (PTQ/QAT) → vLLM serving throughput, memory, and accuracy.
- [**`hyeonsangjeon/when-reasoning-pays-off`**](https://github.com/hyeonsangjeon/when-reasoning-pays-off) —
  Chart-backed measurements of GPT-5.2 (Azure AI Foundry) & Ollama
  reasoning-effort cost, latency, quality, and PTU↔PAYG capacity planning.

## Quick start

### With uv

```bash
git clone https://github.com/hyeonsangjeon/Hyperparameters-Optimization.git
cd Hyperparameters-Optimization
uv sync --extra notebook
uv run jupyter lab HyperParameterInspect_EN.ipynb
```

### With pip

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab HyperParameterInspect_EN.ipynb
```

The notebooks default to `quick` mode. Select another mode before launching:

```bash
HPO_MODE=smoke uv run jupyter lab  # fastest installation check
HPO_MODE=full uv run jupyter lab   # deeper experiment
```

| Mode | Intended use | Core behavior |
|---|---|---|
| `smoke` | CI and environment check | Minimal trials and 1–2 seeds |
| `quick` | Interactive tutorial | All core optimizers and tracked snapshot budget |
| `full` | Deeper analysis | More trials, folds, seeds, and classification |

## Learning path

| Section | Topics |
|---|---|
| Experiment contract | Equal budgets, shared folds, holdout isolation |
| Black-box search | Grid, Random, TPE, GP + Expected Improvement, CMA-ES |
| Search-space design | Log scales, integer domains, constraints, conditional branches |
| Multi-fidelity | Successive Halving concepts, Hyperband, actual pruning |
| Reliable evaluation | Multiple seeds, confidence intervals, nested CV |
| Multi-objective HPO | Tabular complexity frontier & LLM decoding/reasoning/LoRA Pareto search (NSGA-II, MOTPE) |
| Operations | SQLite resume, CSV/JSON export, CLI, agent `SKILL.md`, reproducible environments |
| Transfer challenge | Regression, classification, and workload-stratified LLM cohort analysis |

## Reproducible CLI benchmark

```bash
# Chapter 1: Tabular LightGBM benchmark
uv run hpo-lab benchmark --mode smoke
uv run hpo-lab benchmark --mode quick --method Random --method TPE
uv run hpo-lab benchmark --mode full --dataset breast_cancer

# Chapter 2: LLM decoding, reasoning-effort & LoRA Pareto benchmark
uv run hpo-lab llm-pareto --mode smoke
uv run hpo-lab llm-pareto --mode quick
uv run hpo-lab llm-pareto --mode full --method Grid --method MOTPE
```

The compatibility command still works:

```bash
uv run python benchmark_hpo_algorithms.py --mode quick
```

Tabular runs write to `artifacts/latest/` and LLM Pareto runs write to `artifacts/llm-pareto/`:

```text
artifacts/latest/                    artifacts/llm-pareto/
├── best_params.json                 ├── config.json
├── config.json                      ├── knee_params.json
├── convergence.png                  ├── llm-hypervolume-ci.png
├── history.csv                      ├── llm-pareto-frontier.png
├── quality-vs-time.png              ├── pareto.csv
├── runs.csv                         ├── runs.csv
├── seed-stability.png               ├── summary.csv
└── summary.csv                      └── trials.csv
```

## Experimental design

The default tabular benchmark uses sklearn Diabetes regression and LightGBM, and
the LLM Pareto benchmark evaluates a deterministic 360-item, 3-workload cohort.
Every optimizer receives:

1. The same train/holdout split for a seed.
2. The same deterministic CV folds.
3. The same outer parameter bounds.
4. The same candidate count and fold count (`grid_size == n_trials`).
5. Holdout access only after CV has selected the best configuration or Pareto knee.

Grid uses a finite set of points while other optimizers sample continuous
domains, so candidate count alone cannot prove fairness. The tutorial therefore
also exposes model-fit / CV-eval counts, resource units, optimizer overhead,
elapsed time, seed sensitivity, 95% confidence intervals, and nested-CV estimates.

## Project structure

```text
.
├── HyperParameterInspect.ipynb           # Chapter 1: Korean tabular HPO tutorial
├── HyperParameterInspect_EN.ipynb        # Chapter 1: English tabular HPO tutorial (identical code)
├── LLMParetoSearch.ipynb                 # Chapter 2: Korean LLM Pareto search tutorial
├── LLMParetoSearch_EN.ipynb              # Chapter 2: English LLM Pareto search tutorial (identical code)
├── src/hpo_lab/                          # Tested tabular & LLM Pareto engine and plots
├── benchmarks/quick/                     # Tracked tabular README benchmark provenance
├── benchmarks/llm_pareto/                # Tracked LLM Pareto README benchmark provenance
├── skills/hpo-experiment-design/SKILL.md # Reusable coding-agent skill for HPO design & audits
├── tools/build_notebooks.py              # Deterministic bilingual notebook builder
├── tools/execute_notebooks.py            # Publish synchronized outputs and charts
├── tools/render_benchmark_snapshot.py    # Generated README benchmark tables & headline chart
├── tests/                                # Unit, chart, skill, and synchronization tests
├── benchmark_hpo_algorithms.py           # Backward-compatible CLI entry point
├── pyproject.toml                        # Package and dependency metadata
├── uv.lock                               # Reproducible dependency lock
├── README.md
├── README_KR.md
└── pic/
    └── headline_pareto_benchmark.png     # Auto-rendered two-panel headline benchmark chart
```

Regenerate, execute, and verify the notebooks and README snapshots:

```bash
uv run python tools/build_notebooks.py
uv run python tools/execute_notebooks.py
uv run python tools/render_benchmark_snapshot.py
uv run python tools/build_notebooks.py --check
uv run python tools/execute_notebooks.py --check
uv run python tools/render_benchmark_snapshot.py --check
```

`execute_notebooks.py` executes the Korean source once in `quick` mode and copies
the byte-identical code outputs into the English notebook. A runtime fingerprint
covering notebook code, `src/hpo_lab/`, `pyproject.toml`, and `uv.lock` makes stale
or stripped outputs fail tests and CI. Source-only regeneration preserves published
outputs whenever the code cells are unchanged.

## Historical context

This repository grew from HPO conference material and has now been rebuilt as
an executable learning lab.

- Hyeonsang Jeon, “Expert Lecture: Hyperparameter Optimization in AI
  Modeling,” *ITDAILY*, 2022 — [article](http://www.itdaily.kr/news/articleView.html?idxno=210339)
- Hyeonsang Jeon, “AutoDL with Hyperparameter Optimization in Deep Learning
  Platforms,” *AI Innovation 2020* — [video](https://youtu.be/QMorERxb1YY)
- Original presentation PDFs remain in the repository root.

## License

MIT License. See [LICENSE](LICENSE).

**Author:** [Hyeonsang Jeon](https://github.com/hyeonsangjeon)
