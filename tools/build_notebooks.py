#!/usr/bin/env python
"""Build the synchronized Korean and English tutorial notebooks."""

from __future__ import annotations

import argparse
from copy import copy, deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from textwrap import dedent

import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = {
    "ko": ROOT / "HyperParameterInspect.ipynb",
    "en": ROOT / "HyperParameterInspect_EN.ipynb",
}
LLM_PARETO_OUTPUTS = {
    "ko": ROOT / "LLMParetoSearch.ipynb",
    "en": ROOT / "LLMParetoSearch_EN.ipynb",
}
EXECUTION_MODE = "quick"
EXECUTION_ENV = {
    "HPO_MODE": EXECUTION_MODE,
    "HPO_N_JOBS": "1",
    "MPLBACKEND": "Agg",
}
EXECUTOR_SETTINGS = {
    "kernel_name": "python3",
    "allow_errors": False,
    "record_timing": False,
    "timeout": 1_200,
}
RUNTIME_INPUTS = (
    ROOT / "pyproject.toml",
    ROOT / "uv.lock",
    *sorted((ROOT / "src" / "hpo_lab").glob("*.py")),
)


@dataclass(frozen=True)
class CellSpec:
    kind: str
    ko: str
    en: str
    tags: tuple[str, ...] = ()


def md(ko: str, en: str) -> CellSpec:
    return CellSpec("markdown", dedent(ko).strip(), dedent(en).strip())


def code(source: str, *tags: str) -> CellSpec:
    normalized = dedent(source).strip()
    return CellSpec("code", normalized, normalized, tags)


CELLS = [
    md(
        """
        # 1장. 하이퍼파라미터는 어떻게 고를까요?

        LightGBM은 데이터를 보고 결정 트리의 가지를 나눌 기준값을 정합니다. 이렇게
        모델이 학습하는 값이 **모델 파라미터**입니다. 반면 트리를 얼마나 깊게 키울지,
        새 트리 하나가 예측값을 얼마나 바꿀지(학습률)는 학습 전에 정합니다. 이런
        **하이퍼파라미터**를 여러 가지로 조합해 시험하고 하나를 고르는 과정이
        하이퍼파라미터 최적화(HPO)입니다.

        GitHub에서는 `quick` 실행 결과를 보며 따라오세요. 직접 실행할 때는 첫 셀부터
        순서대로 실행하세요. [설치 안내](README_KR.md) | [English](HyperParameterInspect_EN.ipynb)
        | [2장. LLM 시뮬레이션](LLMParetoSearch.ipynb)
        """,
        """
        # Chapter 1. How do you choose a hyperparameter?

        LightGBM learns a threshold for each split in a decision tree. That
        threshold is a **model parameter**. Before training, you decide how deep
        the trees may grow and how much each new tree adjusts the prediction
        (the learning rate). Trying combinations of these **hyperparameters**
        and choosing one is called hyperparameter optimization (HPO).

        Follow the saved `quick` run on GitHub or run the cells in order.
        [Setup](README.md) | [한국어](HyperParameterInspect.ipynb)
        | [Chapter 2. LLM simulation](LLMParetoSearch_EN.ipynb)
        """,
    ),
    md(
        """
        ## 1. 학습률은 작을수록 좋을까요?

        scikit-learn의 당뇨병 데이터로 1년 뒤 질병 진행 정도를 예측해 봅시다.
        탐색을 시작하기 전에 세 가지를 정합니다.

        | 질문 | 이번 실험에서 정한 것 |
        |---|---|
        | 무엇을 바꿀까요? **탐색 공간** | 학습률, 트리의 최대 깊이, 요청할 트리 수 |
        | 어떤 값이 더 좋을까요? **목적함수** | 검증 데이터에서 예측 오차를 제곱해 평균한 값(평균제곱오차, MSE)이 작을수록 좋습니다. |
        | 몇 번 시도할까요? **예산** | 한 조합을 평가하는 일이 **trial**입니다. `quick`에서는 시드 하나당 각 방법으로 12번 시도합니다. |

        **검증 데이터**로 후보를 고릅니다. 따로 떼어 둔 **홀드아웃**은 선택을 끝낸 뒤
        새 데이터에서 오차가 얼마나 나는지 확인하는 데만 씁니다.
        """,
        """
        ## 1. Does a smaller learning rate always help?

        Let's predict disease progression one year later on scikit-learn's
        diabetes dataset. Before you start a search, answer three questions.

        | Question | Our choice |
        |---|---|
        | What can change? **Search space** | Learning rate, maximum tree depth and requested number of trees. |
        | What makes a prediction better? **Objective** | Square each prediction error on validation data and take the mean. Lower mean squared error (MSE) is better. |
        | How many attempts? **Budget** | Evaluating one combination is a **trial**. In `quick`, each search method gets 12 trials per seed. |

        Use **validation data** to choose a candidate. Set aside a **holdout**
        to check how well that choice works on new data after selection is over.
        """,
    ),
    code(
        """
        from dataclasses import replace
        import importlib.metadata as metadata
        from pathlib import Path
        import platform

        from IPython import get_ipython
        from IPython.display import Markdown, display
        import matplotlib.pyplot as plt
        import optuna
        import pandas as pd

        from hpo_lab import (
            ExperimentConfig,
            load_dataset,
            run_benchmark,
            run_conditional_search,
            run_multifidelity_demo,
            run_multiobjective_search,
            run_nested_validation,
            run_search,
            split_dataset,
        )
        from hpo_lab.plots import (
            plot_convergence,
            plot_pareto_front,
            plot_pruning_budget,
            plot_quality_vs_time,
            plot_seed_stability,
        )

        ipython = get_ipython()
        if ipython is not None:
            ipython.run_line_magic("matplotlib", "inline")

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        plt.style.use("seaborn-v0_8-whitegrid")
        pd.set_option("display.max_colwidth", 120)

        config = ExperimentConfig.from_env(default="quick")
        ARTIFACT_DIR = Path("artifacts") / f"notebook-{config.mode}"
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

        print(f"mode={config.mode} | trials={config.n_trials} | "
              f"folds={config.cv_folds} | seeds={config.seeds}")
        print(f"artifacts={ARTIFACT_DIR}")
        """,
        "setup",
    ),
    md(
        """
        ### `quick`에서 후보 한 개를 세 번 학습하는 이유

        먼저 시드(seed) 42로 데이터를 섞어 나눕니다. 시드는 같은 분할을 다시 만들 수 있게
        해 주는 숫자입니다. 아래에서 `train`과 `holdout`의 행 수를 확인하세요.

        `quick`에서는 `train`을 세 묶음(fold)으로 나눕니다. 두 묶음으로 학습하고
        나머지 한 묶음으로 검증합니다. 세 묶음이 한 번씩 검증을 맡도록 바꿔 가며
        구한 MSE의 평균이 **교차 검증(CV) 오차**입니다. 모델을 한 번 학습하는 일이
        **fit**이니, 여기서는 trial 한 번에 fit이 세 번 필요합니다.
        """,
        """
        ### Why one trial takes three fits in `quick`

        First, shuffle and split the rows with seed 42. A seed is a number that lets
        you reproduce the split. Check the sizes of `train` and `holdout` below.

        In `quick`, split `train` into three groups called folds. Fit the model on
        two folds and validate on the third. Rotate until each fold has served as
        validation data once. The mean of the three MSEs is the **cross-validation
        (CV) loss**. Training a model once is a **fit**, so one trial takes three fits.
        """,
    ),
    code(
        """
        dataset_name = "diabetes"
        dataset = load_dataset(dataset_name)
        example_seed = 42
        preview_split = split_dataset(dataset, seed=example_seed)
        print(f"{dataset.name}: {len(dataset.X)} rows, {dataset.X.shape[1]} features")
        print(f"train={len(preview_split.train_X)}, holdout={len(preview_split.test_X)}")
        display(preview_split.train_X.head(3))
        """,
    ),
    md(
        """
        ### 먼저 CV 오차만 보고 골라 보세요

        Grid는 미리 정한 값의 조합을 모두 시험합니다. 아래 셀에서 전체 비교 실험을
        한 번 실행한 뒤 그 기록에서 시드 42, `max_depth=2`, `n_estimators=100`인
        행만 꺼냅니다. 학습률만 다를 때 `cv_loss`가 가장 작은 행은 어느 것인가요?
        다음 셀을 보기 전에 학습률을 하나 골라 보세요.
        """,
        """
        ### Make your choice using only CV loss

        Grid tries every combination of a fixed set of values. The cell below runs
        the whole comparison once, then shows just the Grid trials with seed 42,
        `max_depth=2` and `n_estimators=100`. When only the learning rate changes,
        which row has the lowest `cv_loss`? Pick a rate before reading the next cell.
        """,
    ),
    code(
        """
        benchmark = run_benchmark(config, dataset=dataset)
        grid_run = next(
            run for run in benchmark.runs
            if run.method == "Grid" and run.seed == example_seed
        )
        rate_rows = (
            grid_run.history.query("max_depth == 2 and n_estimators == 100")
            .sort_values("learning_rate")[["learning_rate", "cv_loss"]]
            .reset_index(drop=True)
        )
        display(rate_rows.round(4))
        """,
        "benchmark",
    ),
    md(
        """
        ### 고른 학습률을 전체 Grid의 결과와 비교해 보세요

        방금 고른 값은 깊이와 트리 수를 고정했을 때의 답입니다. Grid는 같은 시드에서
        **모든 조합**(`quick`에서는 12개)의 CV 오차를 비교해 한 조합을 골랐습니다.
        그 설정으로 `train` 전체를 다시 학습하고 홀드아웃에서 한 번 잰 MSE를
        확인하세요. 아래 셀은 저장된 값을 읽을 뿐, 모델을 다시 학습하지 않습니다.
        """,
        """
        ### Compare your choice with the whole Grid

        Your choice applies to one depth and tree count. For the same seed, Grid
        chose the lowest CV loss across **all combinations** (12 in `quick`). The
        benchmark then refit that configuration on all of `train` and measured MSE
        once on the holdout. This cell reads those results without fitting again.
        """,
    ),
    code(
        """
        best_rate = rate_rows.loc[rate_rows["cv_loss"].idxmin(), "learning_rate"]
        print(f"Lowest CV MSE among these {len(rate_rows)} rates: learning_rate={best_rate:g}")
        grid_choice = {
            "seed": grid_run.seed,
            "Grid trials": len(grid_run.history),
            **grid_run.best_params,
            "CV MSE": grid_run.best_cv_loss,
            "holdout MSE": grid_run.holdout_metric,
        }
        display(pd.DataFrame([grid_choice]).round(4))
        """,
        "grid-choice",
    ),
    md(
        """
        학습률이 작다고 항상 좋은 건 아닙니다. 트리 하나가 예측을 조금씩만 고치면
        같은 수의 트리로는 충분히 학습하지 못할 수 있습니다. 다른 깊이에서도 같은
        답이 나올지 궁금하다면 `grid_run.history`의 **CV 오차**를 살펴보세요.
        홀드아웃 점수를 보고 설정을 다시 고르면 그 데이터도 튜닝에 쓴 셈입니다.

        ## 2. 다음 후보는 누가 고를까요?

        **후보 제안 → 학습과 검증 → 결과 기록 → 다음 후보 제안**을 예산만큼 반복합니다.

        | 역할 | 하는 일 | 이 노트북의 예 |
        |---|---|---|
        | 탐색기(searcher) | 다음 후보를 고릅니다. | Grid, Random, TPE, GP, CMA-ES |
        | 조기 중단 규칙(pruner) | 중간 점수를 보고 학습을 계속할지 정합니다. | 뒤에서 쓸 Hyperband |
        | 프레임워크 | 탐색기와 중단 규칙을 실행하고 기록을 관리합니다. | Optuna |
        | 평가 설계 | 선택할 때와 최종 점검할 때 쓸 데이터를 구분합니다. | CV와 홀드아웃 |

        **Random**은 앞선 결과와 무관하게 값을 뽑습니다. **TPE**(Tree-structured
        Parzen Estimator)는 점수가 좋은 후보와
        나머지 후보가 각각 어느 영역에 몰리는지 비교합니다. **CMA-ES**는 좋은 후보를
        따라 다음에 값을 뽑을 분포를 바꿉니다. 이 세 방법과 Grid는 Optuna로 실행합니다.
        **GP**는 따로 구현했습니다. 가우스 과정으로 오차와 불확실성을 추정한 뒤
        예상 개선량(EI)이 큰 후보를 고릅니다.
        """,
        """
        Smaller learning rates don't always help. When each tree makes only a tiny
        correction, the same number of trees may not be enough. Curious about a
        different depth? Look at **CV loss** in `grid_run.history`. If you change
        your choice after seeing the holdout score, you've used the holdout for tuning.

        ## 2. Who chooses the next candidate?

        **Propose → fit and validate → record the result → propose again** until the budget runs out.

        | Role | Job | Example here |
        |---|---|---|
        | Searcher | Choose the next candidate. | Grid, Random, TPE, GP, CMA-ES |
        | Pruner | Use intermediate scores to decide whether to keep training. | Hyperband later in the chapter |
        | Framework | Run the searcher and pruner and keep records. | Optuna |
        | Evaluation design | Separate data for selection from data for the final check. | CV and holdout |

        **Random** samples without using past scores. **TPE** (Tree-structured
        Parzen Estimator) compares where the
        better candidates cluster with where the others cluster. **CMA-ES** shifts
        its sampling distribution toward successful candidates. These three and Grid
        run in Optuna. Our separate **GP** implementation uses a Gaussian process to
        estimate loss and uncertainty, then chooses by expected improvement (EI).
        """,
    ),
    md(
        """
        ## 3. 학습 횟수가 같으면 시간도 같을까요?

        시드가 같으면 모든 방법이 같은 훈련 데이터, 홀드아웃, CV 폴드를 씁니다.
        시드를 바꾸면 데이터 분할과 탐색에 쓰는 난수가 함께 바뀝니다.
        탐색 범위는 같지만 Grid는 정해진 값만, 다른 방법은 그 사이 값도 시험합니다.
        트리의 깊이와 개수가 다르면 같은 횟수로 학습해도 걸리는 시간이 달라집니다.

        `quick`에서 탐색 방법 하나가 시드 하나에 쓰는 예산은 **12 × 3 + 1 = 37회**입니다.
        후보 12개를 세 번씩 학습하고 선택한 설정으로 한 번 더 학습합니다.
        `Baseline`은 튜닝하지 않은 LightGBM 설정 하나만 쓰므로 **1 × 3 + 1 = 4회**입니다.

        설치만 확인할 때는 `smoke`, 예산을 늘리려면 `full`을 쓰세요.
        Jupyter를 시작하기 전에 `HPO_MODE`를 설정합니다.
        """,
        """
        ## 3. Why the same fit count can take different amounts of time

        For a given seed, the methods share a train/holdout split and CV folds.
        Changing the seed changes both the split and the randomness in the search.
        The bounds are the same, but Grid tries only the listed values while
        other methods can try values in between. Deeper trees or more trees can
        take longer even when the fit counts match.

        In `quick`, each search method uses **12 × 3 + 1 = 37 fits per seed**:
        three fits for each of 12 trials and one refit of the chosen configuration.
        The untuned LightGBM `Baseline` has just one configuration, so it takes
        **1 × 3 + 1 = 4 fits**.

        Choose `smoke` for an installation check or `full` for a larger budget.
        Set `HPO_MODE` before starting Jupyter.
        """,
    ),
    code(
        """
        presets = [ExperimentConfig.for_mode(mode) for mode in ("smoke", "quick", "full")]
        display(pd.DataFrame([
            {
                "mode": preset.mode,
                "trials": preset.n_trials,
                "folds": preset.cv_folds,
                "fits per search": preset.n_trials * preset.cv_folds + 1,
                "seeds": preset.seeds,
                "Grid rates": preset.grid_learning_rates,
            }
            for preset in presets
        ]))
        benchmark_path = benchmark.save(ARTIFACT_DIR / "benchmark")
        print(f"Current Grid: {config.grid_space}")
        print(f"Saved tables to {benchmark_path}")
        """,
    ),
    md(
        """
        ### 같은 시드끼리 비교하세요

        `cv_loss_mean`은 시드별로 선택한 설정의 CV 오차를 평균한 값입니다.
        `holdout_metric_mean`은 그 설정을 홀드아웃에서 평가한 MSE의 평균입니다.
        같은 시드에서 기준 모델보다 오차가 줄었나요? 시드를 바꿔도 그런가요?
        이 표로 탐색 방법까지 고른다면 그 선택은 새 데이터로 평가해야 합니다.

        시드가 하나면 관측값 하나만, 둘이면 두 값과 그 범위만 보세요.
        `*_ci95`는 평균에 더하고 빼는 Student t 95% 신뢰구간의 **반폭**입니다.
        한 번으로는 구할 수 없고 두 번으로는 매우 불안정합니다. 시드별 분할도
        같은 데이터를 일부 공유하므로 신뢰구간으로 우열을 단정하지 마세요.
        """,
        """
        ### Compare methods on the same seed

        `cv_loss_mean` averages the selected CV losses across seeds.
        `holdout_metric_mean` averages the holdout MSEs for those choices.
        Did tuning beat the baseline on a given split? What if you change the seed?
        If you use these holdout results to choose a method, evaluate that choice
        on fresh data.

        With one seed, report the single observation. With two, look at both
        observations and their range. Each `*_ci95` value is a Student's t 95%
        confidence interval **half-width**: add and subtract it from the mean.
        It's undefined for one seed and unstable for two. Splits also reuse rows
        from the same dataset, so these intervals can't settle a ranking.
        """,
    ),
    code(
        """
        runs = benchmark.runs_frame
        summary = benchmark.summary.set_index("method").sort_index()
        score_columns = ["evaluation_kind", "runs", "cv_loss_mean", "holdout_metric_mean"]
        display(summary[score_columns].round(4))
        print("Holdout MSE by seed")
        display(runs.pivot(index="method", columns="seed", values="holdout_loss").round(2))
        if len(config.seeds) >= 3:
            display(summary[["cv_loss_ci95", "holdout_loss_ci95"]].round(2))

        expected_fits = config.n_trials * config.cv_folds + 1
        assert runs.loc[runs.method != "Baseline", "fit_count"].eq(expected_fits).all()
        """,
    ),
    md(
        """
        ### 그래프에서 무엇을 볼까요?

        첫 그림의 선은 각 시드에서 그때까지 가장 낮았던 CV 오차의 평균입니다.
        색을 칠한 범위는 시드별 최솟값부터 최댓값까지입니다. 신뢰구간과 구분하세요.
        이어서 탐색 시간과 홀드아웃 오차의 관계, 시드에 따른 차이를 살펴보세요.

        `requested_trees_cv`는 최종 학습을 빼고 CV에서 요청한 트리 수입니다.
        계산량을 대략 가늠할 수 있습니다. `search_seconds`에 포함되는 시간은
        방법마다 다릅니다. Optuna는 완료한 trial의 소요 시간을 합하고 GP는 탐색
        반복문에 걸린 시간을 잽니다. 기준 모델은 CV 시간만 잽니다. 여기서 CV 시간의
        합계(`evaluation_seconds`)를 빼면 탐색기 자체에 든 시간을 어림할 수 있습니다.
        최종 학습(`train_seconds`)과 홀드아웃 전체 예측(`predict_milliseconds`)은
        따로 잽니다. 실행 환경과 병렬 설정이 다르면 시간도 달라집니다.
        """,
        """
        ### What do the plots show?

        The first plot averages the lowest CV loss so far across seeds. Shading
        spans the observed minimum to maximum, not a confidence interval. Next,
        compare search time with holdout loss and see how scores vary across seeds.

        `requested_trees_cv` counts trees requested during CV, excluding the final
        refit. It's a rough guide to computation. `search_seconds` sums completed
        trial durations for Optuna, times the search loop for GP and times CV
        for the baseline. `evaluation_seconds` sums just the CV time.
        The difference is only an estimate of optimizer
        overhead. Final training (`train_seconds`) and prediction on the whole
        holdout (`predict_milliseconds`) are timed separately. Hardware and
        parallelism affect these times.
        """,
    ),
    code(
        """
        budget_columns = [
            "fit_count_mean", "requested_trees_cv_mean", "search_seconds_mean", "timing_basis"
        ]
        display(summary[budget_columns].round(4))
        figure, _ = plot_convergence(benchmark)
        figure.savefig(ARTIFACT_DIR / "convergence.png", dpi=160, bbox_inches="tight")
        plt.show()
        """,
    ),
    code(
        """
        figure, _ = plot_quality_vs_time(benchmark)
        figure.savefig(ARTIFACT_DIR / "quality-vs-time.png", dpi=160, bbox_inches="tight")
        plt.show()

        figure, _ = plot_seed_stability(benchmark)
        figure.savefig(ARTIFACT_DIR / "seed-stability.png", dpi=160, bbox_inches="tight")
        plt.show()
        """,
    ),
    md(
        """
        ## 4. TPE가 시험한 설정의 중요도

        첫 시드의 TPE 탐색 기록으로 어떤 하이퍼파라미터가 CV 오차의 차이를 많이
        설명하는지 추정합니다. 이 추정법(fANOVA)에도 시드를 지정합니다. 적은 수의
        후보로 얻은 중요도는 데이터나 탐색 범위, 시도한 조합이 달라지면 바뀔 수 있습니다.
        """,
        """
        ## 4. Hyperparameter importance in the TPE run

        Use the first seed's TPE history to estimate which hyperparameters explain
        the variation in CV loss. We set a seed for the estimator (fANOVA) too.
        With so few trials, the importance estimates can change with the data,
        the search bounds or the combinations sampled. They aren't a universal ranking.
        """,
    ),
    code(
        """
        first_seed = config.seeds[0]
        tpe_study = benchmark.studies[("TPE", first_seed)]
        evaluator = optuna.importance.FanovaImportanceEvaluator(seed=first_seed)
        importance = optuna.importance.get_param_importances(tpe_study, evaluator=evaluator)
        display(runs.loc[runs.method == "TPE", ["seed", "best_cv_loss", "best_params"]])
        display(pd.Series(importance, name=f"fANOVA (TPE seed {first_seed})").to_frame().round(4))
        """,
    ),
    md(
        """
        ## 5. 학습 방식에 따라 탐색 공간 나누기

        학습률은 몇 배로 달라지는지가 중요해 로그 척도에서 뽑습니다. 트리 깊이는
        정수로 정하고 잎 수는 `2 ** max_depth`를 넘지 않게 제한합니다.

        이번에는 TPE로 두 가지 학습 방식도 시험합니다. GBDT에는 훈련에 쓸 행의
        비율(`subsample`), DART에는 트리를 잠시 빼는 비율(`drop_rate`)만 제안합니다.
        아래 표에서 한쪽 값이 비어 있는 이유가 보이나요?
        """,
        """
        ## 5. A conditional search space for two kinds of boosting

        We sample learning rates on a log scale because ratios matter here. Tree
        depth is an integer, and a tree can have at most `2 ** max_depth` leaves.

        This time TPE also tries two kinds of boosting. Only GBDT gets a fraction
        of training rows to sample (`subsample`). Only DART gets a fraction of trees
        to drop temporarily (`drop_rate`). Can you explain the blanks in the table?
        """,
    ),
    code(
        """
        conditional = run_conditional_search(config, dataset_name=dataset_name)
        display(conditional.trials[[
            "trial", "boosting_type", "subsample", "drop_rate", "cv_loss"
        ]].head().round(4))
        print(f"Best CV MSE: {conditional.best_cv_loss:.2f}")
        print(f"Holdout MSE: {conditional.holdout_metric:.2f}")
        print(conditional.best_params)
        """,
        "advanced",
    ),
    md(
        """
        ## 6. Hyperband로 학습을 일찍 멈추기

        두 실험 모두 TPE가 후보를 고릅니다. 한쪽은 처음부터 트리 수를 최대로
        지정합니다. 다른 쪽은 적게 시작해 `trial.report()`로 중간 CV 오차를 알리고,
        Hyperband가 `trial.should_prune()`을 통해 중단할 후보를 가립니다.
        계속할 후보는 각 폴드에서 이미 학습한 모델에 새 트리를 더합니다.

        `resource_units`는 폴드마다 **추가로 요청한 트리 수**를 합한 값입니다.
        실제로 만든 트리 수나 연산량이 아니라 예산의 근삿값입니다. 여기서
        `search_seconds`는 각 단계의 CV 시간을 더한 값입니다. 둘 다 최종 학습은
        제외합니다. 일찍 멈추면 뒤늦게 좋아질 후보를 놓칠 수도 있습니다.
        중단 결과가 다음 후보 제안에 영향을 줄 수 있으므로, 같은 후보 목록에서
        중단 여부만 바꾼 비교는 아닙니다.
        """,
        """
        ## 6. Stopping early with Hyperband

        TPE proposes candidates in both runs. One run requests the maximum number
        of trees up front. The other starts small, reports intermediate CV loss
        with `trial.report()` and asks Hyperband whether to stop via
        `trial.should_prune()`. Survivors add trees to each fold's existing model.

        `resource_units` sums the **additional trees requested** across folds.
        It's an approximate budget, not a count of trees actually grown or a
        measure of computation. Here `search_seconds` sums the time spent on CV
        stages. Both exclude the final refit. A candidate that starts slowly might
        have done well if it had kept going. Pruning can also change which candidates
        TPE proposes next, so these runs don't replay one fixed candidate list.
        """,
    ),
    code(
        """
        print(f"Requested trees per fold at each checkpoint: {config.resource_steps}")
        multifidelity = run_multifidelity_demo(config, dataset_name=dataset_name)
        display(multifidelity.summary.round(4))
        display(
            multifidelity.trials.groupby(["strategy", "state"], as_index=False)
            .agg(trials=("trial", "count"), resource_units=("resource_units", "sum"))
        )
        """,
        "advanced",
    ),
    code(
        """
        figure, _ = plot_pruning_budget(multifidelity)
        figure.savefig(ARTIFACT_DIR / "hyperband-budget.png", dpi=160, bbox_inches="tight")
        plt.show()
        """,
    ),
    md(
        """
        ## 7. 튜닝하면 항상 나아질까요?

        후보를 고를 때 쓴 CV 오차를 그대로 최종 성적이라고 하면 지나치게 낙관적일 수
        있습니다. **중첩 교차 검증(Nested CV)**에서는 전체 데이터를 새로 나눕니다.
        바깥쪽 폴드 하나를 남겨 놓고 나머지 데이터 안에서만 TPE로 설정을 고릅니다.
        남겨 둔 폴드에서 기준 모델과 튜닝한 모델을 나란히 평가한 뒤 폴드를 바꿔 반복합니다.

        아래 `difference`는 튜닝한 모델의 MSE에서 기준 모델의 MSE를 뺀 값입니다.
        음수면 개선, 양수면 악화입니다. TPE는 앞의 비교와 별도로 정한 내부 탐색 예산을
        씁니다. 여기서는 이 예산으로 튜닝하는 절차 하나만 점검합니다. 모든 탐색 방법을
        다시 비교하는 실험은 아니며 튜닝이 성능 개선을 보장하지도 않습니다.
        """,
        """
        ## 7. Does tuning always help?

        Reporting the same CV loss you used to pick a candidate can give an
        optimistic estimate. **Nested CV** splits the full dataset afresh. Set
        aside one outer fold and let TPE choose a configuration by CV inside the
        remaining data. Evaluate that choice and the baseline on the same outer
        fold. Rotate the outer fold and repeat.

        `difference` is tuned MSE minus baseline MSE. Negative means better,
        positive means worse. TPE has its own inner budget here, separate from
        the earlier benchmark. This checks one tuning procedure under that
        budget. It doesn't compare all methods or guarantee an improvement.
        """,
    ),
    code(
        """
        print(f"Per outer fold: {config.nested_trials} TPE trials, "
              f"{config.nested_inner_folds} inner folds")
        nested = run_nested_validation(config, dataset_name=dataset_name)
        paired = nested.set_index("outer_fold")[["baseline_holdout_loss", "tuned_holdout_loss"]]
        paired["difference"] = paired["tuned_holdout_loss"] - paired["baseline_holdout_loss"]
        display(paired.round(2))
        display(paired.agg(["mean", "std"]).round(2))
        changes = paired["difference"]
        print(f"TPE lowered MSE on {(changes < 0).sum()} of {len(paired)} outer folds. "
              f"Mean change: {changes.mean():+.2f}")
        """,
        "advanced",
    ),
    md(
        """
        ## 8. 오차를 조금 줄이려고 더 큰 모델을 쓸 만할까요?

        CV 오차와 모델 복잡도를 함께 줄이고 싶습니다. 여기서 복잡도는 설정한
        `n_estimators × num_leaves`로 가늠합니다. 실제 모델 크기나 예측 시간은 아닙니다.

        두 후보를 비교해 보세요. 한쪽이 두 지표에서 모두 뒤처지지 않고 적어도 한
        지표에서 앞선다면 다른 쪽은 제외합니다. 이렇게 남는 후보들이 **파레토
        경계(Pareto frontier)**를 이룹니다.

        이 예제에서는 경계 위의 CV 오차와 `log1p(complexity)`를 각각 최솟값 0, 최댓값
        1이 되도록 바꾼 뒤 **두 값의 합**이 가장 작은 후보를 고릅니다. 값이 모두 같은
        지표는 0으로 둡니다. 이렇게 고른 절충안(knee)만 홀드아웃에서 평가하고,
        예측 시간도 따로 잽니다. [2장](LLMParetoSearch.ipynb)의 시뮬레이션에서는
        합 대신 거리를 씁니다.
        """,
        """
        ## 8. Is a small drop in error worth a larger model?

        We'd like to minimize both CV loss and model complexity. We approximate
        complexity with the configured `n_estimators × num_leaves`. This doesn't
        measure model size or prediction time.

        Discard a candidate if another is no worse on either objective and better
        on at least one. The remaining candidates form the **Pareto frontier**.

        On this frontier, min–max scale CV loss and `log1p(complexity)` separately
        to the range 0 to 1. A constant objective gets 0. Choose the candidate with
        the **smallest sum** of the two scaled values. We evaluate only this
        compromise (the knee) on the holdout and time its predictions separately.
        The [Chapter 2 simulation](LLMParetoSearch_EN.ipynb) uses distance instead.
        """,
    ),
    code(
        """
        multiobjective = run_multiobjective_search(config, dataset_name=dataset_name)
        display(multiobjective.pareto.sort_values("complexity"))
        display(
            pd.DataFrame(
                {
                    "selected trial": [multiobjective.selected_trial],
                    "holdout metric": [multiobjective.holdout_metric],
                    "prediction ms": [multiobjective.predict_milliseconds],
                    "selected params": [multiobjective.selected_params],
                }
            )
        )
        """,
        "advanced",
    ),
    code(
        """
        figure, _ = plot_pareto_front(multiobjective)
        figure.savefig(ARTIFACT_DIR / "pareto-front.png", dpi=160, bbox_inches="tight")
        plt.show()
        """,
    ),
    md(
        """
        ## 9. SQLite에서 탐색 이어가기

        Optuna는 한 탐색의 기록을 `study`라고 부릅니다. 아래 셀을 두 번 실행해도
        SQLite에 저장한 trial 수는 목표치를 넘지 않습니다. `run_search`가 이미 끝난
        trial을 세고 남은 만큼만 추가하기 때문입니다. 단, 마지막 모델 학습과 평가는
        다시 합니다.

        기록을 이어 쓴다고 처음부터 중단 없이 실행했을 때와 **같은 순서로 후보가
        나온다는 보장은 없습니다**. 재개할 때 TPE의 난수 시드가 바뀝니다.
        데이터나 목적함수가 달라졌거나 완료하지 못한 trial이 남았다면 새 이름으로 시작하세요.
        """,
        """
        ## 9. Resuming a search from SQLite

        Optuna calls the record of one search a `study`. Try running the next cell
        twice. The number of trials in SQLite stays within the target because
        `run_search` counts completed trials and adds only what's missing. It does
        repeat the final refit and evaluation.

        Resuming a study **doesn't guarantee the same sequence of candidates as an
        uninterrupted search**. TPE gets a new random seed on resume. Use a new
        study name if the data or objective changes or if any trial didn't complete.
        """,
    ),
    code(
        """
        resume_config = replace(
            config,
            n_trials=min(6, config.n_trials),
            cv_folds=min(3, config.cv_folds),
            methods=("TPE",),
        )
        resume_split = split_dataset(dataset, seed=first_seed)
        database_path = (ARTIFACT_DIR / "resume-study.db").resolve()
        resume_run = run_search(
            "TPE",
            dataset,
            resume_split,
            resume_config,
            seed=first_seed,
            storage=f"sqlite:///{database_path}",
            study_name=f"notebook-resume-{config.mode}",
        )
        print(
            f"study trials={len(resume_run.study.trials)} | "
            f"target={resume_config.n_trials} | "
            f"database={ARTIFACT_DIR / 'resume-study.db'}"
        )
        """,
        "operations",
    ),
    md(
        """
        ## 10. 내 데이터로 실행하기

        각 행이 같은 분포에서 독립적으로 뽑은 관측치라면 [수치형 CSV 회귀 예제](examples/tabular_csv.py)를
        실행해 보세요. 먼저 `uv run --locked python examples/tabular_csv.py`로 기본 데이터를
        시험하고 `--csv data.csv --target price`를 붙여 파일과 예측할 열을 지정하세요.
        같은 사람의 기록이 여러 행에 걸치거나 시간 순서가 중요하다면 무작위 분할을 쓰지 마세요.

        아래는 `full`에서만 실행하는 분류 예제입니다. 유방암 데이터에서
        Random과 TPE를 비교합니다. ROC AUC는 클수록 좋으므로 탐색기는
        `1 - ROC AUC`를 최소화합니다.
        """,
        """
        ## 10. Run the example on your own data

        For a numeric CSV of independent, identically distributed (i.i.d.) rows,
        try the [regression example](examples/tabular_csv.py). Run
        `uv run --locked python examples/tabular_csv.py` on the built-in data,
        then append `--csv data.csv --target price` with your file and target.
        Don't use random splits if the same person appears in multiple rows or
        if time order matters.

        The next example runs only in `full`. It compares Random and TPE on the
        breast cancer classification dataset. Higher ROC AUC is better, so the
        search minimizes `1 - ROC AUC`.
        """,
    ),
    code(
        """
        if config.mode == "full":
            classification = run_benchmark(
                config,
                dataset_name="breast_cancer",
                methods=("Random", "TPE"),
            )
            classification.save(ARTIFACT_DIR / "classification")
            display(classification.summary.sort_values("method").round(4))
        else:
            display(Markdown(
                "**Classification challenge skipped.** "
                "Set `HPO_MODE=full` before launching Jupyter to run it."
            ))
        """,
        "full-only",
    ),
    md(
        """
        ### 다시 실행하고 결과를 확인하는 법

        터미널에서는 `uv run --locked hpo-lab benchmark --mode quick`으로 기본 비교를 실행합니다.
        노트북의 표와 그림은 `artifacts/notebook-<mode>/`에 저장됩니다. 처음의 학습률
        비교는 `benchmark/history.csv`에서, 최종 설정과 홀드아웃 점수는
        `benchmark/runs.csv`에서 확인할 수 있습니다.

        다른 환경에서 결과를 비교할 때는 `benchmark/config.json`의 분할 식별값과
        `benchmark/environment.json`의 실행 환경을 함께 확인하세요. 이 작은 데이터에서
        얻은 결과가 다른 문제에도 그대로 맞지는 않습니다.
        """,
        """
        ### Reproduce the run and find the results

        Run `uv run --locked hpo-lab benchmark --mode quick` for the main comparison in a
        terminal. The notebook saves tables and figures under `artifacts/notebook-<mode>/`.
        Find the opening learning-rate comparison in `benchmark/history.csv` and
        the selected settings and holdout scores in `benchmark/runs.csv`.

        When comparing runs, check the split digests in `benchmark/config.json`
        and the runtime in `benchmark/environment.json`. Results on this small
        dataset need not carry over to another task.
        """,
    ),
    code(
        """
        packages = ["hpo-learning-lab", "numpy", "pandas", "scikit-learn", "lightgbm", "optuna"]
        environment = pd.DataFrame(
            {
                "component": ["Python", "platform", *packages],
                "version": [
                    platform.python_version(),
                    platform.platform(),
                    *[metadata.version(package) for package in packages],
                ],
            }
        )
        display(environment)
        """,
    ),
    md(
        """
        ### 더 읽어 보기

        다음 실험을 시작하기 전에 탐색 공간, 목적함수, 예산, 홀드아웃을 열 시점을
        적어 보세요. [실험 설계 체크리스트](skills/hpo-experiment-design/SKILL.md)도
        참고할 수 있습니다.

        - Bergstra & Bengio, *Random Search for Hyper-Parameter Optimization* (2012)
        - Bergstra et al., *Algorithms for Hyper-Parameter Optimization* (2011)
        - Snoek et al., *Practical Bayesian Optimization of Machine Learning Algorithms* (2012)
        - Li et al., *Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization* (2018)
        - Akiba et al., *Optuna: A Next-generation Hyperparameter Optimization Framework* (2019)

        """,
        """
        ### Further reading

        Before your next experiment, write down the search space, objective, budget
        and when you'll open the holdout. Here's a [design checklist](skills/hpo-experiment-design/SKILL.md).

        - Bergstra & Bengio, *Random Search for Hyper-Parameter Optimization* (2012)
        - Bergstra et al., *Algorithms for Hyper-Parameter Optimization* (2011)
        - Snoek et al., *Practical Bayesian Optimization of Machine Learning Algorithms* (2012)
        - Li et al., *Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization* (2018)
        - Akiba et al., *Optuna: A Next-generation Hyperparameter Optimization Framework* (2019)

        """,
    ),
]


LLM_PARETO_CELLS = [
    md(
        """
        # 2장. 합성 데이터로 배우는 LLM 파레토 탐색 시뮬레이션

        정답을 맞힐 확률이 조금 높아진다면 두 배의 비용을 내시겠어요?
        한 가지 설정을 고르기 전에 어떤 선택지가 있는지부터 살펴봅시다.

        **모의실험입니다.** [시뮬레이터](src/hpo_lab/llm_pareto.py)는 문항 360개의
        난이도, 추론 깊이, 토큰 수 같은 특성을 생성합니다. 실제 LLM을 학습하거나
        네트워크로 추론을 요청하지 않습니다. 청구서나 하드웨어 측정값도 쓰지 않습니다.

        [설치 안내](README_KR.md) | [1장. 실제 모델 학습](HyperParameterInspect.ipynb)
        | [English](LLMParetoSearch_EN.ipynb)
        """,
        """
        # Chapter 2. Simulated LLM Pareto search with synthetic data

        Would you pay twice as much for a slightly higher chance of a correct answer?
        Before picking a single setting, let's find out what choices we have.

        **This is a simulation.** The [simulator](src/hpo_lab/llm_pareto.py)
        generates features for 360 items, such as difficulty, reasoning depth and
        token counts. It never trains an LLM or sends inference requests over the
        network. It uses no invoices or hardware measurements.

        [Setup](README.md) | [Chapter 1. Fitting real models](HyperParameterInspect_EN.ipynb)
        | [한국어](LLMParetoSearch.ipynb)
        """,
    ),
    md(
        """
        ## 1. 어떤 값이 가정이고 어떤 값이 실측일까요?

        | 표에 나오는 값 | 계산 방법 |
        |---|---|
        | 예상 정답률(`accuracy`) | 문항마다 수식으로 구한 정답 확률의 평균입니다. 실제 답안을 채점한 비율이 아닙니다. |
        | 예상 비용(`cost_per_1k_usd`) | 요청 1,000건당 처리 비용에 학습 비용 일부를 더합니다. 두 비용 모두 가정한 값입니다. 숨은 추론 토큰은 출력 토큰에 한 번만 포함합니다. |
        | 지연 시간(p95), GPU 메모리(VRAM), 숨은 토큰 비율 | 모두 수식으로 추정합니다. |
        | `search_seconds`, `eval_seconds` | 이 컴퓨터에서 탐색과 후보 평가에 걸린 시간을 초 단위로 잽니다. 모델의 응답 시간과 다릅니다. |

        GitHub의 표와 그림은 `quick` 모드로 실행한 결과입니다. 아래 셀에서 문항을
        만들 때 쓴 시드와 데이터를 나눌 때 쓰는 시드가 다른지 확인해 보세요.
        """,
        """
        ## 1. What's assumed and what's measured?

        | Quantity | Where it comes from |
        |---|---|
        | Expected accuracy | Mean probability of a correct answer across items. We don't observe or grade answers. |
        | Modeled cost (`cost_per_1k_usd`) | Assumed serving cost plus a share of training cost, in USD per 1,000 requests. Output tokens include hidden reasoning tokens once. |
        | Latency (p95), GPU memory (VRAM), hidden token share | All come from formulas. |
        | `search_seconds`, `eval_seconds` | Time spent searching and scoring locally, measured in seconds. Neither measures model response time. |

        GitHub shows the `quick` run. In the next cell, compare the seed that
        generated the items with the seeds used to split them.
        """,
    ),
    code(
        """
        from dataclasses import replace
        import importlib.metadata as metadata
        from pathlib import Path
        import platform

        from IPython import get_ipython
        from IPython.display import display
        import matplotlib.pyplot as plt
        import numpy as np
        import optuna
        import pandas as pd

        from hpo_lab import (
            BACKENDS,
            BASELINE_PARAMS,
            LORA_ALPHA_RATIOS,
            LORA_RANKS,
            QUANTIZATIONS,
            REASONING_EFFORTS,
            LLMParetoConfig,
            analyze_llm_regimes,
            load_llm_cohort,
            run_llm_pareto_benchmark,
            run_llm_pareto_search,
            split_llm_cohort,
        )
        from hpo_lab.plots import (
            plot_llm_hypervolume_ci,
            plot_llm_pareto_frontier,
            plot_llm_workload_decomposition,
        )

        ipython = get_ipython()
        if ipython is not None:
            ipython.run_line_magic("matplotlib", "inline")

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        plt.style.use("seaborn-v0_8-whitegrid")
        pd.set_option("display.max_colwidth", 120)

        config = LLMParetoConfig.from_env(default="quick")
        cohort = load_llm_cohort(n_items=config.n_items)
        first_seed = config.seeds[0]
        ARTIFACT_DIR = Path("artifacts") / f"llm-pareto-{config.mode}"
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

        print(f"SIMULATED | {len(cohort.items)} synthetic items | generator seed={cohort.cohort_seed}")
        print(f"mode={config.mode} | split seeds={config.seeds} | artifacts={ARTIFACT_DIR}")
        """,
        "setup",
    ),
    md(
        """
        ### 모델을 학습하지 않는데 왜 CV라고 부를까요?

        시드마다 세 가지 문항 유형의 비율을 유지하면서 선택용 80%(`train_items`)와
        홀드아웃 20%(`holdout_items`)로 나눕니다. 같은 시드에서는 모든 방법이
        같은 문항을 받습니다.

        여기서 CV는 **묶음별로 점수를 계산해 평균하는 과정**입니다. `quick`에서는
        선택용 문항을 세 묶음으로 나눠 각 문항을 후보마다 한 번씩 채점합니다.
        1장과 달리 어떤 폴드에서도 모델을 학습하지 않습니다.
        """,
        """
        ### Why call it CV if we aren't fitting models?

        For each seed, set aside 20% of items for the holdout (`holdout_items`)
        and use 80% for selection (`train_items`), preserving the proportions of
        the three workloads. All methods see the same split for that seed.

        Here CV means **scoring groups of items and averaging the scores**.
        In `quick`, we divide the selection items into three folds and score each
        item once per candidate. Unlike Chapter 1, no fold trains a model.
        """,
    ),
    code(
        """
        split = split_llm_cohort(cohort, seed=first_seed, test_size=config.test_size)
        print(f"Synthetic items: selection={len(split.train_items)}, holdout={len(split.holdout_items)}")
        display(split.train_items.groupby("workload").agg(
            items=("item_id", "count"),
            mean_difficulty=("difficulty", "mean"),
            mean_reasoning_depth=("reasoning_depth", "mean"),
            mean_prompt_tokens=("prompt_tokens", "mean"),
        ).round(3))
        display(split.train_items.head(3))
        """,
    ),
    md(
        """
        ## 2. 시도 횟수가 같으면 탐색 조건도 같을까요?

        `quick`에서 Grid는 **백엔드 2개 × 양자화 방식 3개 × 추론 강도 4단계 = 24개**
        조합을 모두 시험합니다. 나머지 다섯 설정은 고정합니다. 모델을 조정하는
        LoRA의 크기와 배율, 학습률, 그리고 답을 생성할 때 쓰는 `temperature`와
        `top_p`입니다. 이 값들은 모두 시뮬레이터의 입력입니다.

        Random은 무작위로 후보를 뽑습니다. NSGA-II는 세대마다 후보 집단을 바꾸고
        MOTPE는 앞선 점수의 분포를 보고 후보를 고릅니다. 이 세 방법은 여덟 설정을
        모두 바꿀 수 있습니다.

        `quick`에서 시드 하나당 각 탐색 방법으로 **후보 24개 × 3묶음 = 72회** 평가합니다.
        횟수는 같아도 탐색 공간이 달라서 탐색기만의 효과를 분리할 수 없습니다.
        기준 설정(`Baseline`)은 한 조합만 평가합니다.
        """,
        """
        ## 2. Do equal trial counts mean equal search spaces?

        In `quick`, Grid varies three categorical settings: **2 backends ×
        3 quantization options × 4 reasoning effort levels = 24 trials**. It
        fixes the other five: the rank and scale of a LoRA adapter, learning rate
        and two decoding settings (`temperature` and `top_p`). All are simulator
        inputs.

        Random samples independently, NSGA-II evolves a population of candidates,
        and MOTPE uses distributions from earlier scores. Each of these methods can
        vary all eight settings.

        In `quick`, each search method gets **24 trials × 3 scoring batches =
        72 evaluations per seed**. The search spaces differ, so the comparison
        doesn't isolate the optimizer's effect. `Baseline` scores just one setting.
        """,
    ),
    code(
        """
        search_space = {
            "backend": BACKENDS,
            "lora_rank": LORA_RANKS,
            "lora_alpha_ratio": LORA_ALPHA_RATIOS,
            "learning_rate": f"{config.min_learning_rate} to {config.max_learning_rate} (log)",
            "quantization": QUANTIZATIONS,
            "reasoning_effort": REASONING_EFFORTS,
            "temperature": f"{config.min_temperature} to {config.max_temperature}",
            "top_p": f"{config.min_top_p} to {config.max_top_p}",
        }
        print(f"SIMULATED | {config.mode} | {config.n_trials} trials × {config.cv_folds} batches")
        display(pd.DataFrame({
            "Baseline": BASELINE_PARAMS,
            "Grid": config.grid_space,
            "Random, NSGA-II, MOTPE": search_space,
        }))
        """,
    ),
    md(
        """
        ## 3. 파레토 경계에서 절충안 고르기

        예상 오답률(`1 - accuracy`)과 예상 비용은 모두 낮을수록 좋습니다.
        비용이 같은 두 후보가 있다면 오답률이 더 높은 쪽은 뺄 수 있겠죠.
        두 지표 중 하나를 낮추려면 다른 하나를 높여야 하는 후보들이
        **파레토 경계(Pareto frontier)**를 이룹니다.

        첫 시드의 MOTPE 결과에서 절충안(knee)을 직접 찾아봅시다. **탐색 방법과 시드마다**
        CV로 구한 경계 안에서 오답률과 비용을 각각 최솟값 0, 최댓값 1이 되도록 바꿉니다.
        값이 모두 같은 지표는 0으로 둡니다. 두 지표가 모두 최솟값인 점 `(0, 0)`까지
        직선거리(유클리드 거리)가 가장 짧은 후보를 고릅니다. `np.hypot`이 이 거리를 구합니다.
        """,
        """
        ## 3. Choosing a compromise on the Pareto frontier

        We want both lower expected error (`1 - accuracy`) and lower modeled
        cost. Why keep a setting with more errors at the same cost? On the
        **Pareto frontier** you can't lower one objective without raising the other.

        Let's find a compromise (the knee) for MOTPE on the first seed.
        For **each method and seed**, use the minimum and maximum on that CV
        frontier to scale error and cost separately from 0 to 1. A constant
        axis gets 0.
        Pick the candidate with the shortest straight-line (Euclidean) distance
        to the ideal point `(0, 0)`. `np.hypot` computes that distance.
        """,
    ),
    code(
        """
        result = run_llm_pareto_benchmark(config)
        example = next(
            run for run in result.runs
            if run.method == "MOTPE" and run.seed == first_seed
        )
        front = example.cv_pareto.set_index("trial")[["cv_error_rate", "cv_cost_per_1k_usd"]]
        span = front.max() - front.min()
        scaled = (front - front.min()) / span.replace(0, 1)
        distance = np.hypot(scaled["cv_error_rate"], scaled["cv_cost_per_1k_usd"])
        print(f"SIMULATED | MOTPE | seed={first_seed} | cost in USD per 1,000 requests")
        display(front.assign(distance=distance, knee=front.index == distance.idxmin()).round(4))
        assert distance.idxmin() == example.knee_trial
        """,
        "benchmark",
    ),
    md(
        """
        ### 홀드아웃에서는 몇 번 채점할까요?

        먼저 CV에서 파레토 경계와 절충안을 확정합니다. 각 방법과 시드에서 경계 위의
        후보 중 중복을 뺀 뒤 **후보마다 한 번씩** 홀드아웃에서 채점합니다. 후보 수가
        다르니 방법마다 딱 한 번 채점하는 것은 아닙니다. 홀드아웃에서 경계의 모양이
        바뀌더라도 절충안을 다시 고르지 않습니다.

        아래 표에서 `cv_eval_count`는 묶음별 채점 횟수, `holdout_eval_count`는
        홀드아웃에서 채점한 설정 수입니다. `search_seconds`는 탐색 반복문에 걸린
        시간입니다. 기준 설정은 CV 시간만 재며, 어느 쪽도 홀드아웃 시간은 포함하지 않습니다.
        """,
        """
        ### How often do we score the holdout?

        First fix the frontier and knee using CV. Then score **each distinct
        configuration on that CV frontier once on the holdout, per method and
        seed**. That's not one evaluation per method. The number of candidates
        varies. Even if the holdout frontier changes shape, don't pick a new knee.

        In the table, `cv_eval_count` counts scoring batches. `holdout_eval_count`
        counts configurations scored on the holdout. `search_seconds` times the
        search loop, or just CV for the baseline. Both exclude holdout scoring.
        """,
    ),
    code(
        """
        runs = result.runs_frame
        first_split = runs.loc[runs.seed == first_seed].set_index("method")
        budget_columns = [
            "evaluation_kind", "n_trials", "cv_eval_count", "cv_pareto_size",
            "holdout_eval_count", "holdout_pareto_size", "search_seconds",
        ]
        display(first_split[budget_columns].round(4))
        expected_cv_evals = config.n_trials * config.cv_folds
        assert runs.loc[runs.method != "Baseline", "cv_eval_count"].eq(expected_cv_evals).all()
        benchmark_path = result.save(ARTIFACT_DIR / "benchmark")
        print(f"Saved simulation tables to {benchmark_path}")
        """,
    ),
    md(
        """
        ## 4. 절충안 하나와 경계 전체를 구분해 봅시다

        아래 그림의 세로축은 오답률 대신 **예상 정답률**입니다. 왼쪽으로 갈수록
        예상 비용이 낮고 위로 갈수록 정답 확률이 높습니다. CV에서 고른 절충안이
        홀드아웃에서 어디에 놓였는지 찾아보세요.

        경계 전체를 비교할 때는 **하이퍼볼륨(HV)**을 씁니다. 오답률과 비용을 축으로
        놓고 후보마다 기준점까지 직사각형을 그려 보세요. 두 값 모두 기준점보다
        낮은 후보만 포함하고, 겹치는 부분을 한 번만 센 넓이가 HV입니다. 같은 기준점에서
        넓을수록 좋습니다. 기준점을 바꾸면 비교 결과도 달라질 수 있습니다.
        """,
        """
        ## 4. One compromise or the whole frontier?

        The vertical axis below shows **expected accuracy**, not error. Left
        means lower modeled cost. Up means a higher probability of a correct
        answer. Find where the CV-selected knee landed on the holdout.

        To compare whole frontiers, use **hypervolume (HV)**. Imagine axes for
        error and cost. Draw a rectangle from each candidate to a reference point.
        Only candidates below the reference on both axes count. HV is the area
        covered, counting overlaps only once. Larger is better for a fixed
        reference. Changing the reference can change the comparison.
        """,
    ),
    code(
        """
        print(f"Simulation HV reference: error={config.hv_ref_error}, "
              f"cost=USD {config.hv_ref_cost} per 1,000 requests")
        figure, _ = plot_llm_pareto_frontier(result, method="MOTPE", seed=first_seed)
        figure.savefig(
            ARTIFACT_DIR / "llm-pareto-frontier.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.show()
        """,
    ),
    md(
        """
        시드별 점들이 얼마나 흩어져 있나요? `quick`에서는 같은 합성 문항을 다섯 번
        다르게 나눕니다. `*_ci95`는 시드별 값의 평균에 더하고 빼는 Student t 95%
        신뢰구간의 반폭입니다. 시드가 두 개인 `smoke`에서는 두 관측값의 범위를
        먼저 보세요. 이 구간으로 실제 서비스의 성능을 예측할 수는 없습니다.
        """,
        """
        How far apart are the dots for individual seeds? `quick` splits the same
        synthetic items five ways. The `*_ci95` columns give the half-widths of
        Student's t 95% confidence intervals for the means across seeds. In
        `smoke`, focus on the range of the two observations. These intervals
        don't predict performance in a real deployment.
        """,
    ),
    code(
        """
        summary = result.summary.set_index("method").sort_index()
        hv_columns = ["evaluation_kind", "runs", "cv_hv_mean", "holdout_hv_mean"]
        if len(config.seeds) >= 3:
            hv_columns += ["cv_hv_ci95", "holdout_hv_ci95"]
        display(summary[hv_columns].round(4))
        figure, _ = plot_llm_hypervolume_ci(result)
        figure.savefig(
            ARTIFACT_DIR / "llm-hypervolume-ci.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.show()
        """,
    ),
    md(
        """
        ## 5. HV가 크면 고른 설정도 저렴할까요?

        HV가 가장 커도 선택한 설정의 비용이 가장 낮다는 보장은 없습니다.
        첫 시드의 절충안만 비교해 보세요. 아래 정답률은 확률로, 비용은 요청
        1,000건당 달러로 표시합니다. 지연 시간의 95번째 백분위수와 VRAM을 포함해
        모두 시뮬레이션으로 구한 값입니다.
        """,
        """
        ## 5. Does a larger HV mean a cheaper knee?

        The largest HV need not yield the cheapest compromise. Compare just
        the selected knees for the first seed. Accuracy is a probability here,
        and cost is in USD per 1,000 requests. All outcomes, including the 95th
        percentile of latency and VRAM, come from the simulation.
        """,
    ),
    code(
        """
        print(f"SIMULATED | seed={first_seed} | MOTPE knee: {example.knee_params}")
        display(first_split[[
            "holdout_hypervolume", "knee_trial", "knee_holdout_accuracy",
            "knee_holdout_cost", "knee_holdout_p95_latency_ms", "knee_holdout_vram_gib",
        ]].round(4))
        """,
    ),
    md(
        """
        ## 6. 두 백엔드의 예상 정답률은 왜 같을까요?

        `analyze_llm_regimes()`는 첫 시드의 **선택용 문항**만 씁니다. 홀드아웃으로
        새 설정을 시험하지 않습니다.

        - 첫 표에서는 다른 설정을 고정하고 문항 유형별로 추론 강도만 바꿉니다.
          시뮬레이터는 추론 강도를 높이면 숨은 토큰이 늘고 짧은 사실 질문보다
          여러 단계를 거치는 문제에서 정답 확률이 더 많이 오른다고 가정합니다.
        - 둘째 표에서는 양자화 방식이 같은 두 행을 나란히 보세요. 수식에서
          `hf_peft`와 `unsloth`는 **정답 확률이 같고** `unsloth`의 학습 비용과
          VRAM은 더 낮습니다. INT4가 처리 비용과 오답률에 미치는 영향도 미리
          정해 두었습니다. 실제 제품을 비교해 얻은 결론이 아닙니다.
        """,
        """
        ## 6. Why do the two backends have identical expected accuracy?

        `analyze_llm_regimes()` uses only **selection items** from the first seed.
        It doesn't try new settings on the holdout.

        - The first table varies reasoning effort within each workload, keeping
          other settings fixed. The simulator assumes more hidden tokens at
          higher effort and a bigger gain in expected accuracy for multi-step
          problems than for short factual questions.
        - In the second table, compare two rows with the same quantization.
          The formulas assume **equal accuracy** for `hf_peft` and `unsloth`,
          with lower training cost and VRAM for `unsloth`. The effects of INT4
          on serving cost and error are also built in. These aren't findings
          about the real products.
        """,
    ),
    code(
        """
        workload_df, lora_df = analyze_llm_regimes(
            cohort, seed=first_seed, test_size=config.test_size
        )
        print("SIMULATED | selection items only")
        display(workload_df.round(4))
        display(lora_df.sort_values(["quantization", "backend"]).round(4))

        figure, _ = plot_llm_workload_decomposition(workload_df, lora_df)
        figure.savefig(
            ARTIFACT_DIR / "llm-regime-decomposition.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.show()
        """,
    ),
    md(
        """
        ## 7. 홀드아웃만 바꾸면 선택도 바뀔까요?

        `smoke` 예산으로 진행하는 별도 모의실험입니다. 선택용 문항과 시드는 그대로
        두고 홀드아웃의 난이도, 도메인 차이, 입력 토큰 수만 바꿔 MOTPE를 한 번 더 실행합니다.
        아래 검사는 **이 시드와 변경 조건에서** 홀드아웃 HV가 달라져도 CV의 HV와
        선택한 설정이 같았는지만 확인합니다. 다른 탐색 방법은 검사하지 않으며
        이 결과만으로 모든 데이터 누수 가능성을 배제할 수도 없습니다.
        """,
        """
        ## 7. Does changing the holdout change the choice?

        In a separate simulation with the `smoke` budget, keep the selection items
        and seed fixed. Change only holdout difficulty, domain shift and prompt token
        counts, then rerun MOTPE. We check whether CV hypervolume and the selected settings stay
        the same while holdout hypervolume changes **for this seed and mutation**.
        This can't rule out every kind of leakage or speak for other methods.
        """,
    ),
    code(
        """
        probe = LLMParetoConfig.for_mode("smoke")
        changed_items = split.holdout_items.copy()
        changed_items["difficulty"] = 0.99
        changed_items["domain_shift"] = 0.99
        changed_items["prompt_tokens"] *= 3
        changed_split = replace(split, holdout_items=changed_items)

        run_clean = run_llm_pareto_search("MOTPE", split, probe, seed=first_seed)
        run_mutated = run_llm_pareto_search("MOTPE", changed_split, probe, seed=first_seed)

        assert run_clean.cv_hypervolume == run_mutated.cv_hypervolume
        assert run_clean.knee_params == run_mutated.knee_params
        assert run_clean.knee_trial == run_mutated.knee_trial
        assert run_clean.holdout_hypervolume != run_mutated.holdout_hypervolume

        print(f"SIMULATED | MOTPE seed={first_seed}, {probe.n_trials} trials, "
              f"{probe.cv_folds} batches | same CV HV and knee parameters")
        check = pd.DataFrame(
            [run_clean.as_record(), run_mutated.as_record()],
            index=["original holdout", "changed holdout"],
        )
        display(check[["cv_hypervolume", "holdout_hypervolume", "knee_trial"]].round(4))
        """,
        "verification",
    ),
    md(
        """
        ## 8. 모의실험 다시 실행하기

        터미널에서는 `uv run --locked hpo-lab llm-pareto --mode quick`으로
        기본 모의실험을 다시 실행할 수 있습니다. 노트북 결과는 `artifacts/llm-pareto-<mode>/`에
        남습니다. `benchmark/trials.csv`의 `is_cv_pareto`와 `is_knee`를 확인해 보세요.
        `benchmark/runs.csv`에서 같은 방법과 시드를 찾으면 선택한 설정의 홀드아웃
        결과를 볼 수 있습니다.
        """,
        """
        ## 8. Reproduce the simulation

        From a terminal, run `uv run --locked hpo-lab llm-pareto --mode quick`
        to repeat the main simulation. Notebook results go under
        `artifacts/llm-pareto-<mode>/`. Find `is_cv_pareto` and `is_knee` in
        `benchmark/trials.csv`, then look up the same method and seed in
        `benchmark/runs.csv` to see how the choice scored on the holdout.
        """,
    ),
    code(
        """
        packages = [
            "hpo-learning-lab",
            "numpy",
            "pandas",
            "scikit-learn",
            "optuna",
            "scipy",
            "matplotlib",
        ]
        environment = pd.DataFrame(
            {
                "component": ["Python", "platform", *packages],
                "version": [
                    platform.python_version(),
                    platform.platform(),
                    *[metadata.version(package) for package in packages],
                ],
            }
        )
        display(environment)
        """,
    ),
    md(
        """
        ### 더 읽어 보기

        이 장에서 다른 문제에 적용할 수 있는 것은 후보를 고르고 평가하는 절차입니다.
        [실험 설계 체크리스트](skills/hpo-experiment-design/SKILL.md)를 참고하세요.
        실제 하드웨어와 모델을 사용한 사례는 [tune-shrink-serve](https://github.com/hyeonsangjeon/tune-shrink-serve)와
        [when-reasoning-pays-off](https://github.com/hyeonsangjeon/when-reasoning-pays-off)에서
        다룹니다. 이 모의실험의 입력값은 해당 실측 자료에서 가져온 것이 아닙니다.

        - Deb et al., *A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II* (2002)
        - Ozaki et al., *Multiobjective Tree-Structured Parzen Estimator for Computationally Expensive Optimization Problems* (2020)
        - Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2022)
        - Akiba et al., *Optuna: A Next-generation Hyperparameter Optimization Framework* (2019)
        """,
        """
        ### Further reading

        Take the selection and evaluation procedure to your next problem.
        This [design checklist](skills/hpo-experiment-design/SKILL.md) can help.
        For examples with actual hardware and models, see
        [tune-shrink-serve](https://github.com/hyeonsangjeon/tune-shrink-serve)
        and [when-reasoning-pays-off](https://github.com/hyeonsangjeon/when-reasoning-pays-off).
        This simulation doesn't load those measurements.

        - Deb et al., *A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II* (2002)
        - Ozaki et al., *Multiobjective Tree-Structured Parzen Estimator for Computationally Expensive Optimization Problems* (2020)
        - Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2022)
        - Akiba et al., *Optuna: A Next-generation Hyperparameter Optimization Framework* (2019)
        """,
    ),
]

CHAPTERS: dict[str, tuple[dict[str, Path], list[CellSpec]]] = {
    "core": (OUTPUTS, CELLS),
    "llm_pareto": (LLM_PARETO_OUTPUTS, LLM_PARETO_CELLS),
}
CHAPTER_OUTPUTS: dict[str, dict[str, Path]] = {
    chapter: outputs for chapter, (outputs, _) in CHAPTERS.items()
}


def build_notebook(
    language: str,
    chapter: str = "core",
) -> nbformat.NotebookNode:
    if chapter not in CHAPTERS:
        raise ValueError(
            f"Unknown chapter {chapter!r}; choose one of {tuple(CHAPTERS)}."
        )
    if language not in {"ko", "en"}:
        raise ValueError(
            f"Unknown language {language!r}; choose 'ko' or 'en'."
        )
    _, cell_specs = CHAPTERS[chapter]
    cells = []
    code_index = 0
    for index, spec in enumerate(cell_specs):
        source = spec.ko if language == "ko" else spec.en
        if spec.kind == "markdown":
            cell = nbformat.v4.new_markdown_cell(source)
            cell["id"] = f"{language}-markdown-{index:02d}"
        else:
            cell = nbformat.v4.new_code_cell(
                source,
                metadata={"tags": list(spec.tags)} if spec.tags else {},
                execution_count=None,
                outputs=[],
            )
            # Inserting a paragraph must not renumber executable cells.
            cell["id"] = f"shared-code-{code_index:02d}"
            code_index += 1
        cells.append(cell)

    notebook = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "pygments_lexer": "ipython3",
            },
            "hpo_lab": {
                "chapter": chapter,
                "language": language,
                "code_cells_synchronized": True,
                "generated_by": "tools/build_notebooks.py",
            },
        },
    )
    nbformat.validate(notebook)
    return notebook


def render(language: str, chapter: str = "core") -> str:
    return (
        nbformat.writes(
            build_notebook(language, chapter=chapter),
            version=4,
        )
        + "\n"
    )


def source_matches(
    actual: nbformat.NotebookNode,
    expected: nbformat.NotebookNode,
) -> bool:
    """Compare generated source while intentionally ignoring execution output."""

    actual_source = deepcopy(actual)
    for cell in actual_source.cells:
        if cell.cell_type == "code":
            cell.execution_count = None
            cell.outputs = []
    actual_source.metadata.get("hpo_lab", {}).pop("execution", None)
    return actual_source == expected


def normalized_text_bytes(path: Path) -> bytes:
    text = path.read_text(encoding="utf-8")
    return text.replace("\r\n", "\n").replace("\r", "\n").encode()


def runtime_fingerprint(notebook: nbformat.NotebookNode) -> str:
    digest = hashlib.sha256()
    execution_contract = {
        "mode": EXECUTION_MODE,
        "environment": EXECUTION_ENV,
        "executor": EXECUTOR_SETTINGS,
        "code_cells": [
            {
                "id": cell.get("id"),
                "source": cell.source,
                "metadata": cell.metadata,
            }
            for cell in notebook.cells
            if cell.cell_type == "code"
        ],
    }
    digest.update(
        json.dumps(
            execution_contract,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    )
    for path in RUNTIME_INPUTS:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(b"\0")
        digest.update(normalized_text_bytes(path))
        digest.update(b"\0")
    return digest.hexdigest()


def _without_prose(notebook: nbformat.NotebookNode) -> nbformat.NotebookNode:
    """Ignore plain Markdown only when deciding whether to reuse execution."""

    source = copy(notebook)
    source.cells = [
        cell
        for cell in notebook.cells
        if cell.cell_type != "markdown" or cell.metadata or cell.get("attachments")
    ]
    return source


def preserve_execution(
    existing: nbformat.NotebookNode,
    generated: nbformat.NotebookNode,
) -> None:
    """Keep published outputs when regeneration does not change code cells."""

    execution = existing.metadata.get("hpo_lab", {}).get("execution")
    if (
        not isinstance(execution, dict)
        or execution.get("mode") != EXECUTION_MODE
        or execution.get("outputs_synchronized") is not True
        or not source_matches(_without_prose(existing), _without_prose(generated))
        or execution.get("runtime_sha256") != runtime_fingerprint(generated)
    ):
        return

    existing_code = [
        cell for cell in existing.cells if cell.cell_type == "code"
    ]
    generated_code = [
        cell for cell in generated.cells if cell.cell_type == "code"
    ]
    for existing_cell, generated_cell in zip(existing_code, generated_code):
        generated_cell.execution_count = existing_cell.execution_count
        generated_cell.outputs = deepcopy(existing_cell.outputs)
    generated.metadata["hpo_lab"]["execution"] = deepcopy(execution)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if committed notebooks differ from generated content.",
    )
    args = parser.parse_args()

    stale: list[Path] = []
    for chapter, (outputs, _) in CHAPTERS.items():
        for language, path in outputs.items():
            expected_notebook = build_notebook(language, chapter=chapter)
            if args.check:
                if not path.exists():
                    stale.append(path)
                    continue
                actual_notebook = nbformat.read(path, as_version=4)
                if not source_matches(actual_notebook, expected_notebook):
                    stale.append(path)
            else:
                if path.exists():
                    preserve_execution(
                        nbformat.read(path, as_version=4),
                        expected_notebook,
                    )
                path.write_text(
                    nbformat.writes(expected_notebook, version=4) + "\n",
                    encoding="utf-8",
                )
                print(f"wrote {path.relative_to(ROOT)}")

    if stale:
        names = ", ".join(str(path.relative_to(ROOT)) for path in stale)
        raise SystemExit(f"Generated notebooks are stale: {names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
