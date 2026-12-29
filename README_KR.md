[English](README.md) | **한국어** | [![CI](https://github.com/hyeonsangjeon/Hyperparameters-Optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/hyeonsangjeon/Hyperparameters-Optimization/actions/workflows/ci.yml)

# 하이퍼파라미터 최적화 실습

트리의 분기 기준은 모델이 데이터에서 배우지만, 학습률이나 트리의 최대 깊이는 학습 전에 정합니다. **하이퍼파라미터 최적화(HPO)**는 주어진 횟수 안에서 이런 설정을 바꿔 가며 검증 성능이 좋은 조합을 찾는 과정입니다.

| 하고 싶은 일 | 시작할 곳 |
|---|---|
| 처음 배운다 | [학습률 세 개 중 하나 고르기](#학습률은-작을수록-좋을까) |
| 내 데이터에 적용한다 | [CSV로 회귀 모델 튜닝하기](#내-데이터로-실행하기) |
| 공개된 수치를 확인한다 | [표 다시 그리기와 실험 재실행 구분하기](#공개-결과-다시-만들기) |

## 학습률은 작을수록 좋을까?

Diabetes 회귀 데이터 442건 중 89건은 최종 평가용으로 따로 둡니다. 이 89건이 **홀드아웃**입니다. 나머지 353건을 세 묶음으로 나눠 두 묶음으로 학습하고 한 묶음으로 검증합니다. 검증 묶음을 바꿔 가며 세 번 잰 평균제곱오차(MSE)를 평균하면 아래 교차검증(CV) 점수가 나옵니다.

시드 42, 최대 깊이 2, 트리 100개로 고정했습니다. **오차가 작을수록 좋다면 어떤 학습률을 고르시겠어요?**

<!-- first-grid:start -->

| 학습률 | 0.002 | 0.025 | 0.3 |
|---|---:|---:|---:|
| 검증 MSE ↓ | 5,305.9 | 3,293.0 | 3,552.7 |

<details><summary>선택과 최종 점수 보기</summary>

세 값 중 `0.025`의 오차가 가장 작습니다. 전체 12개 후보에서도 검증 점수로 고른 설정은 학습률 0.025, 깊이 2, 트리 100개입니다. 이 설정으로 다시 학습한 모델의 홀드아웃 MSE는 **2,797.2**입니다.

</details>

<!-- first-grid:end -->

![왼쪽은 실제 LightGBM의 두 시드별 홀드아웃 오차 범위, 오른쪽은 합성 문항으로 모의계산한 LLM의 예상 정답률과 비용](pic/headline_pareto_benchmark.png)

왼쪽은 [실제로 학습한 모델의 오차](#1장-lightgbm-실측)입니다. 오른쪽은 [LLM 모의실험](#2장-llm-모의실험)으로, 표시된 비용은 실제 청구액이 아닙니다.

## 첫 실행

[uv](https://docs.astral.sh/uv/getting-started/installation/)를 설치한 뒤 실행하세요. 첫 설치에는 패키지 다운로드가 필요합니다. 이후 실습에는 계정이나 GPU가 필요하지 않습니다.

```bash
git clone https://github.com/hyeonsangjeon/Hyperparameters-Optimization.git
cd Hyperparameters-Optimization
uv run --locked --python 3.11 hpo-lab benchmark --mode quick --method Grid --output-dir artifacts/first-grid
```

`artifacts/first-grid/history.csv`에는 두 시드에서 시험한 24개 조합이 한 줄씩 있습니다. `seed=42`, `max_depth=2`, `n_estimators=100`인 세 행을 골라 위 표와 비교하세요. `runs.csv`에서는 최종 설정과 홀드아웃 점수를 확인할 수 있습니다.

한 조합을 시험하는 것이 `trial`, 모델을 한 번 학습하는 것이 `fit`입니다. 시드 하나에서 Grid는 **12개 조합 × 3분할 + 마지막 재학습 1회 = 37회** 학습합니다. 튜닝하지 않은 기본 모델(Baseline)은 별도로 4회 학습합니다.

| 실습 | 한국어 | English |
|---|---|---|
| 실제 학습, 탐색 전략, Hyperband, 중첩 교차검증, SQLite 재개 | [1장](HyperParameterInspect.ipynb) | [Chapter 1](HyperParameterInspect_EN.ipynb) |
| 합성 데이터로 배우는 비용과 정답률의 절충, Pareto 후보 선택 | [2장](LLMParetoSearch.ipynb) | [Chapter 2](LLMParetoSearch_EN.ipynb) |

GitHub에서 실행된 표와 그림을 바로 볼 수 있습니다. 직접 바꾸려면 `uv run --locked --extra notebook jupyter lab HyperParameterInspect.ipynb`로 여세요. 두 번째 장은 파일 이름을 `LLMParetoSearch.ipynb`로 바꿉니다.

`smoke`는 설치 확인용으로, 위 예제의 중간 학습률이 없습니다. 기본값 `quick`은 공개 실습 예산을 사용합니다. `full`은 더 많은 후보를 시험하고 1장 노트북에서 분류 실습도 실행합니다. 노트북은 Jupyter를 시작하기 전에 `HPO_MODE`와 `HPO_N_JOBS`를 설정하고, CLI에서는 `--mode`와 정형 데이터용 `--n-jobs`를 사용합니다.

## 내 데이터로 실행하기

[회귀 예제](examples/tabular_csv.py)는 인자를 주지 않으면 Diabetes 데이터로 실행됩니다. 두 번째 명령에서는 `data.csv`와 `price`를 내 파일 경로와 정답 열 이름으로 바꾸세요.

```bash
uv run --locked python examples/tabular_csv.py
uv run --locked python examples/tabular_csv.py --csv data.csv --target price --metric MAE
```

한 행이 독립된 관측값이고 정답과 특성이 모두 수치인 CSV를 사용합니다. MSE는 큰 오차에 더 큰 벌점을 주고, 평균절대오차(MAE)는 원래 정답과 같은 단위로 읽을 수 있습니다. 어떤 지표를 쓸지 **탐색 전에** 정하세요. 결측값이나 범주형 변수를 처리할 때는 각 분할의 훈련 부분에서만 전처리 규칙을 학습해야 합니다. 시간 순서가 있거나 한 사람의 기록이 여러 행이면 임의 분할을 그대로 쓰지 마세요.

```python
import pandas as pd
from hpo_lab import DatasetBundle, ExperimentConfig, run_benchmark

data = DatasetBundle.from_frame(pd.read_csv("data.csv"), target="price", metric="MAE")
result = run_benchmark(ExperimentConfig.for_mode("smoke"), dataset=data, methods=("TPE",))
print(result.runs_frame[["method", "best_cv_loss", "holdout_metric", "best_params"]])
result.save("artifacts/my-data")
```

검증 점수로 설정을 선택한 뒤 엔진이 훈련 데이터 전체로 다시 학습합니다. `best_params`는 선택한 설정이지 학습된 모델 파일이 아닙니다. 이진 분류 예제는 `uv run --locked hpo-lab benchmark --mode smoke --dataset breast_cancer`로 실행합니다. ROC AUC는 클수록 좋으므로 탐색기는 `1 - ROC AUC`를 최소화합니다.

## 1장 LightGBM 실측

모든 방법이 시드별로 같은 분할과 검증 묶음을 사용합니다. Grid는 격자점을, 다른 방법은 같은 바깥 범위 안의 값을 시험합니다. 후보 수가 같아도 트리 수와 소요 시간은 다릅니다.

<!-- benchmark-snapshot:start -->

Diabetes 회귀 442건, 특성 10개. 시드 17, 42에서 탐색기마다 후보 12개를 3분할로 평가했습니다.

| 방법 | 검증 MSE ↓ | 홀드아웃 MSE ↓ | 홀드아웃 범위 | 개선율 | 학습 횟수 | 탐색(초) |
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

Grid와 Random의 검증 MSE를 비교한 다음 홀드아웃 열을 보세요. 두 방법의 순서가 뒤집힙니다. 홀드아웃을 보고 방법을 다시 고르면 같은 점수로 최종 성능을 주장할 수 없습니다. [1장](HyperParameterInspect.ipynb)의 중첩 교차검증에서는 안쪽에서 설정을 고르고 바깥쪽에서 그 절차를 평가합니다. 이 실습에서는 튜닝 후 오히려 오차가 커진 경우도 볼 수 있습니다.

표의 점수와 시간은 두 시드의 평균입니다. 개선율은 시드별로 `(기본 MSE - 튜닝 MSE) / 기본 MSE`를 구해 평균합니다. 범위는 관측한 최솟값과 최댓값이지 신뢰구간이 아닙니다. 시드에 따라 데이터 분할과 탐색 난수가 함께 달라집니다. `requested_trees_cv`는 최종 재학습을 제외한 요청 트리 수입니다. `timing_basis`는 시간에 포함된 구간을 나타냅니다. 하드웨어나 병렬 설정이 다르면 시간도 달라집니다.

## 2장 LLM 모의실험

**실제 LLM을 학습하거나 호출하지 않습니다.** [시뮬레이터](src/hpo_lab/llm_pareto.py)는 난이도와 토큰 수 같은 가상 특성으로 정답 확률, 지연시간, 메모리, 비용을 계산합니다. 정답률은 확률의 평균이고 비용은 서빙 비용에 학습 비용 일부를 더한 추정값입니다. 백엔드 간 정답률이 같다는 것도 수식의 가정입니다. 탐색과 채점에 걸린 시간은 실행한 컴퓨터에서 직접 잽니다.

Grid는 백엔드, 양자화, 추론 강도만 바꾸고 나머지 다섯 값은 고정합니다. Random, NSGA-II, MOTPE는 여덟 값을 탐색합니다. **같은 것은 채점 횟수입니다.** 세 묶음으로 나눠 점수를 계산하지만 묶음마다 모델을 다시 학습하지는 않습니다. 이 비교로 탐색 방법만의 효과를 분리할 수 없습니다.

다른 한쪽을 악화시키지 않고는 오차나 비용을 더 낮출 수 없는 후보들이 Pareto 경계를 이룹니다. HV는 그 경계가 기준점(오차율 1, 요청 1,000건당 8달러)보다 나은 영역의 면적입니다. 같은 기준점에서 클수록 좋습니다. 정답률과 비용은 경계 전체가 아니라 **선택한 절충점 하나**의 값입니다.

<!-- llm-pareto-snapshot:start -->

가상 문항 360건, 시드 17, 42, 91, 103, 211. 탐색기마다 후보 24개를 3개 묶음에서 채점했습니다. 아래는 홀드아웃 모의평가 결과입니다.

| 방법 | HV ↑ | 예상 정답률 ↑ | 추정 비용(USD/1천 건) ↓ | 채점 횟수 | 최종 후보 수 |
|---|---:|---:|---:|---:|---:|
| Baseline | 3.096 ± 0.057 | 54.0% ± 1.0% | 2.263 ± 0.007 | 3 | 1 |
| Grid | 5.022 ± 0.045 | 75.1% ± 0.8% | 2.001 ± 0.004 | 72 | 7 |
| Random | 4.788 ± 0.169 | 67.3% ± 2.5% | 1.941 ± 0.568 | 72 | 3–10 |
| NSGA-II | 4.640 ± 0.255 | 69.0% ± 9.9% | 2.377 ± 0.594 | 72 | 3–7 |
| MOTPE | 4.966 ± 0.125 | 67.3% ± 4.1% | 1.988 ± 0.416 | 72 | 5–10 |

[config.json](benchmarks/llm_pareto/config.json) / [environment.json](benchmarks/llm_pareto/environment.json) / [runs.csv](benchmarks/llm_pareto/runs.csv) / [summary.csv](benchmarks/llm_pareto/summary.csv) / [trials.csv](benchmarks/llm_pareto/trials.csv) / [pareto.csv](benchmarks/llm_pareto/pareto.csv)<br>
Python 3.11.17 / 2026-12-29 UTC / `hpo_lab` [`e254ab4`](https://github.com/hyeonsangjeon/Hyperparameters-Optimization/commit/e254ab4974e1d02b8fb77f0b78e6c73cf4b67260)

<!-- llm-pareto-snapshot:end -->

선택용 데이터에서 Pareto 후보의 오차와 비용을 각각 0~1로 맞추고 원점까지 직선거리가 가장 짧은 점을 고릅니다. 그 뒤에만 중복을 뺀 후보마다 홀드아웃으로 한 번씩 평가합니다. 최종 후보 수는 시드별 평가 횟수의 범위입니다. `±`는 다섯 시드 평균에 대한 Student t 95% 신뢰구간의 반폭입니다. 정답률의 반폭은 퍼센트포인트로 읽습니다. 실제 서비스 성능의 불확실성을 나타내는 값은 아닙니다.

첫 그림의 별표를 따라가려면 `runs.csv`에서 MOTPE와 그림에 적힌 시드를 찾고 `knee_trial`을 `trials.csv`의 `trial`과 대조하세요. 같은 방법과 시드에서 `is_knee`가 참인 행이 선택한 설정입니다. `pareto.csv`는 홀드아웃에서도 경계에 남은 후보만 담으므로 선택한 점이 빠질 수도 있습니다.

## 공개 결과 다시 만들기

**1. 저장된 근거만 확인하기.** `--check`는 파일을 바꾸지 않습니다. 빼면 `benchmarks/`의 자료로 양쪽 README 표와 대표 그림을 다시 만듭니다. 모델을 학습하지 않습니다.

```bash
uv run --locked python tools/render_benchmark_snapshot.py --check
```

**2. 새로 실행해 비교하기.** 아래 명령은 공개본을 덮어쓰지 않습니다. 명시한 출력 폴더는 같은 경로를 다시 쓰면 파일이 교체됩니다. `--output-dir`을 생략하면 `artifacts/<명령>/` 아래 실행별 폴더를 만듭니다.

```bash
uv run --locked hpo-lab benchmark --mode quick --output-dir artifacts/recheck/quick
uv run --locked hpo-lab llm-pareto --mode quick --output-dir artifacts/recheck/llm_pareto
uv run --locked python tools/render_benchmark_snapshot.py --from-runs artifacts/recheck --check
```

설정, 시드, 후보, 선택값, 평가 결과를 비교합니다. 실수 비교 허용치는 상대 `1e-9`, 절대 `1e-12`입니다. 시간과 환경 정보는 따로 기록합니다. `evaluation_kind`는 정형 평가의 `measured`와 LLM 추정값의 `simulated`를 구분합니다. SQLite 재개는 목표 횟수까지 이어가는 기능입니다. 처음부터 돌린 순서와 이후 후보까지 같다는 뜻은 아닙니다.

**3. 공개본을 교체할 때만** `uv run --locked python tools/render_benchmark_snapshot.py --from-runs artifacts/recheck`를 사용하세요. 두 장 모두 기본 `quick`으로 실행한 결과가 필요합니다. 변경된 근거와 그림을 함께 검토하세요. 개인 데이터로 만든 결과는 커밋하지 마세요.

비교에 실패하면 두 `config.json`의 방법, 시드, 분할 식별값부터 대조하세요. 정형 데이터의 트리 수 간격은 `n_estimators_step`, 모의실험에서 Grid 외 방법이 고를 수 있는 범주 전체는 `categorical_choices`입니다. 설정이 같다면 `environment.json`에서 코드와 패키지 버전을 확인하고, 오류에 표시된 방법과 시드의 후보 이력을 비교하세요. 원인을 찾기 전에 공개본을 교체하면 차이가 사라집니다.

### 노트북과 코드 수정

`.ipynb` 대신 [생성 원본](tools/build_notebooks.py)을 수정하세요. 설명만 바꾸면 기존 출력을 보존합니다. 코드나 실행 환경이 바뀌면 각 장을 한국어로 한 번 실행해 동일한 코드 셀의 출력을 영어판에도 반영합니다.

```bash
uv sync --locked --extra dev --python 3.11
uv run --locked python tools/build_notebooks.py
uv run --locked python tools/execute_notebooks.py
uv run --locked --extra dev pytest
```

Python 3.10 이상을 지원하며 잠금 환경은 Python 3.11에서 확인합니다. pip를 쓴다면 가상환경에서 `python -m pip install -r requirements.txt`로 노트북을 설치하세요. pip는 `uv.lock`을 적용하지 않습니다. 기존 `python benchmark_hpo_algorithms.py --mode quick` 명령도 사용할 수 있습니다.

### 관련 자료

- [에이전트용 실험 설계 스킬](skills/hpo-experiment-design/SKILL.md)은 다른 프로젝트에서 참고할 점검표입니다. 실행 검사는 각 프로젝트에서 별도로 구현해야 합니다.
- 실제 하드웨어와 모델 측정 사례: [tune-shrink-serve](https://github.com/hyeonsangjeon/tune-shrink-serve), [when-reasoning-pays-off](https://github.com/hyeonsangjeon/when-reasoning-pays-off).
- 전현상, [AI 모델링에서의 하이퍼파라미터 최적화](http://www.itdaily.kr/news/articleView.html?idxno=210339), ITDAILY(2022). [AutoDL 발표](https://youtu.be/QMorERxb1YY), AI Innovation(2020). 저장소 루트의 발표 PDF는 당시 실험 자료입니다.

[전현상](https://github.com/hyeonsangjeon) / [MIT License](LICENSE)
