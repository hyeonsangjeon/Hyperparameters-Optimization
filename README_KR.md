[English](README.md) | [**한국어**](README_KR.md)

# 하이퍼파라미터 최적화 러닝 랩

[![CI](https://github.com/hyeonsangjeon/Hyperparameters-Optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/hyeonsangjeon/Hyperparameters-Optimization/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Jupyter](https://img.shields.io/badge/Jupyter-ready-orange.svg)](HyperParameterInspect.ipynb)

![동일 예산 HPO 및 LLM Pareto 벤치마크 결과](pic/headline_pareto_benchmark.png)

*[`benchmarks/quick/runs.csv`](benchmarks/quick/runs.csv)와 [`benchmarks/llm_pareto/runs.csv`](benchmarks/llm_pareto/runs.csv)의 추적된 실행 결과에서 `tools/render_benchmark_snapshot.py`로 자동 생성한 차트입니다.*

최적화 라이브러리 호출법만 나열하지 않고, 정형 ML부터 LLM 디코딩·추론 강도·LoRA
다목적 Pareto 탐색까지 **신뢰할 수 있는 HPO 실험을 설계하고 평가하는 방법**을
다루는 재현 가능한 한·영 튜토리얼입니다.

## 두 개의 한·영 튜토리얼 챕터

| 챕터 | 핵심 주제 | 한국어 | English |
|---|---|---|---|
| **Chapter 1 — 핵심 정형 데이터 HPO 랩** | 동일 예산 Grid/Random/TPE/GP/CMA-ES, Hyperband pruning, Nested CV, SQLite 재개 | [`HyperParameterInspect.ipynb`](HyperParameterInspect.ipynb) | [`HyperParameterInspect_EN.ipynb`](HyperParameterInspect_EN.ipynb) |
| **Chapter 2 — LLM 디코딩·추론 강도·LoRA (Unsloth) Pareto 탐색** | 워크로드·숨은 추론 토큰·HF PEFT vs Unsloth·BF16/INT4 PTQ/QAT에 대한 다목적 Grid/Random/NSGA-II/MOTPE | [`LLMParetoSearch.ipynb`](LLMParetoSearch.ipynb) | [`LLMParetoSearch_EN.ipynb`](LLMParetoSearch_EN.ipynb) |

각 한·영 쌍의 코드 셀은 바이트 단위로 동일하며 설명 언어만 다릅니다. 커밋된
`quick` 모드 실행 결과 덕분에 방문자가 셀을 실행하지 않아도 GitHub에서 모든
결과 표와 차트를 바로 볼 수 있습니다.

## 이 튜토리얼의 특징

- **탐색 알고리즘**, **자원 배분**, **실행 프레임워크**, **평가 설계**를 구분합니다.
- Grid, Random, TPE, Gaussian Process, CMA-ES를 같은 trial·fold·분할·범위
  예산에서 비교합니다.
- 동일한 무누수(zero-leakage) 계약을 **다목적 LLM Pareto 탐색**(Grid, Random,
  NSGA-II, MOTPE)으로 확장해 디코딩(`temperature`, `top_p`), `reasoning_effort`
  숨은 토큰, Unsloth vs HF PEFT LoRA, INT4 양자화를 함께 다룹니다.
- CV 선택 지표, 미사용 holdout 성능, model fit·CV 평가 수, 실행시간, 다중 seed,
  Student-t 95% 신뢰구간을 함께 보고합니다.
- 중간값 보고와 LightGBM 증분 학습을 사용해 Hyperband가 실제로 trial을 중단합니다.
- 조건부 공간, Nested CV, 다목적 Pareto 최적화, 분류 문제, SQLite 재개,
  CLI 내보내기, 코딩 에이전트 스킬(`SKILL.md`), CI 노트북 실행까지 포함합니다.
- 특정 optimizer가 항상 최고라는 고정 순위나 과장된 결론을 사용하지 않습니다.

<!-- benchmark-snapshot:start -->

## ⚡ 재현 가능한 벤치마크 스냅샷

**Diabetes regression · 442개 샘플 · 10개 특성 · LightGBM · 방법당 12 trials · 3-fold CV · seeds 17, 42**

| 방법 | Holdout MSE ↓ | 관측 범위 | Baseline 대비 개선 ↑ | 탐색시간 ↓ | Fit 수 | 적합한 상황 |
|---|---:|---:|---:|---:|---:|---|
| **Grid** | 3011.5 | 2797.2–3225.7 | +17.2% | 0.98s | 37 | 작은 이산 공간과 투명한 기준선 |
| **TPE** | 3149.9 | 2884.8–3415.0 | +13.5% | 1.77s | 37 | 혼합형·조건부 탐색공간 |
| **GP** | 3185.4 | 2858.7–3512.2 | +12.7% | 1.43s | 37 | 저차원·고비용 목적함수 |
| **CMA-ES** | 3273.4 | 2892.7–3654.1 | +10.5% | 1.24s | 37 | 상호작용하는 연속형 파라미터 |
| **Random** | 3294.2 | 2875.3–3713.1 | +10.0% | 1.35s | 37 | 탐색 범위 점검과 강한 기준선 |
| **Baseline** | 3661.0 | 3203.1–4119.0 | — | 0.06s | 4 | 튜닝하지 않은 참조점 |

> **해석:** 이것은 보편적 순위표가 아니라 동일 예산에서 얻은 재현 가능한 스냅샷입니다. 두 seed만 사용했으므로 평균과 관측 범위를 함께 보세요. 탐색시간은 하드웨어와 병렬 설정에 따라 달라집니다.

원본: [`runs.csv`](benchmarks/quick/runs.csv) · [설정](benchmarks/quick/config.json) · [환경](benchmarks/quick/environment.json) (Python 3.14.2)<br>
기준 커밋: [`8143cd2`](https://github.com/hyeonsangjeon/Hyperparameters-Optimization/commit/8143cd2ce9a01d3eda26ed4778741f94065af29c) · 재현: `uv run hpo-lab benchmark --mode quick`

<!-- benchmark-snapshot:end -->

<!-- llm-pareto-snapshot:start -->

## 🎯 재현 가능한 LLM Pareto 벤치마크 스냅샷

**LLM decoding, reasoning effort, and LoRA cohort · 360개 문항 (3개 워크로드) · 방법당 24 trials · 3-fold CV · 5개 seeds (17, 42, 91, 103, 211)**

| 방법 | Holdout HV ↑ (평균 ± 95% CI) | Knee 정확도 ↑ (평균 ± 95% CI) | Knee 비용/1k ↓ (평균 ± 95% CI) | CV 평가 수 | 적합한 상황 |
|---|---:|---:|---:|---:|---|
| **Grid** | 5.022 ± 0.045 | 75.1% ± 0.8% | $2.001 ± 0.004 | 72 | grid_size == n_trials인 소규모 범주형 탐색 |
| **MOTPE** | 4.966 ± 0.125 | 67.3% ± 4.1% | $1.988 ± 0.416 | 72 | 혼합 이산·연속 다목적 탐색공간 |
| **Random** | 4.788 ± 0.169 | 67.3% ± 2.5% | $1.941 ± 0.568 | 72 | 병렬화가 쉬운 다목적 탐색 기준선 |
| **NSGA-II** | 4.640 ± 0.255 | 69.0% ± 9.9% | $2.377 ± 0.594 | 72 | 충분한 예산에서의 집단 기반 Pareto 탐색 |
| **Baseline** | 3.096 ± 0.057 | 54.0% ± 1.0% | $2.263 ± 0.007 | 3 | 튜닝 없는 HF PEFT bf16 기본값(추론 없음) |

> **해석:** 이 표는 GPU 없는 CI에서도 100% 재현 가능하도록 설계된 **결정적 CPU 오프라인 문항 코호트 벤치마크** 결과입니다. 모든 Pareto 프런티어와 Knee는 CV에서만 선택한 뒤 미사용 holdout에서 단 한 번 평가합니다(`HV ref = (1.0, $8.0)`). `Grid`는 연속 변수를 합리적 기본값에 고정해 24개 범주 조합을 모두 탐색하고, 적응형 탐색기는 8차원 전체 공간을 탐색하므로 평균과 95% 신뢰구간을 함께 읽으세요. 실제 GPU·API 실측치는 [`tune-shrink-serve`](https://github.com/hyeonsangjeon/tune-shrink-serve) (H100 Unsloth LoRA → TorchAO INT4 → vLLM)와 [`when-reasoning-pays-off`](https://github.com/hyeonsangjeon/when-reasoning-pays-off) (Azure AI Foundry GPT-5.2 · Ollama)를 참고하세요.

원본: [`runs.csv`](benchmarks/llm_pareto/runs.csv) · [`pareto.csv`](benchmarks/llm_pareto/pareto.csv) · [`summary.csv`](benchmarks/llm_pareto/summary.csv) · [설정](benchmarks/llm_pareto/config.json) · [환경](benchmarks/llm_pareto/environment.json) (Python 3.11.17)<br>
재현: `uv run hpo-lab llm-pareto --mode quick`

<!-- llm-pareto-snapshot:end -->

## 코딩 에이전트 스킬 (`SKILL.md`)

이 저장소의 실험 설계·감사 규칙을 [`skills/hpo-experiment-design/SKILL.md`](skills/hpo-experiment-design/SKILL.md)로
코딩 에이전트에서 바로 재사용할 수 있습니다.

- **Claude Code / GitHub Copilot CLI / Codex:** 에이전트에
  `skills/hpo-experiment-design/SKILL.md`를 연결하면 무누수 holdout 격리, 동일 예산
  검증, 다중 seed 95% CI, LLM Pareto 감사 가드레일을 자동으로 적용합니다.

## 관련 생태계 / 연계 저장소

이 랩은 **결정적 CPU 재현이 가능한 HPO 방법론**에 집중합니다. 동일한 LLM 최적화
축의 실제 GPU·API 측정 결과는 아래 두 연계 저장소에서 확인할 수 있습니다.

- [**`hyeonsangjeon/tune-shrink-serve`**](https://github.com/hyeonsangjeon/tune-shrink-serve) —
  Mi:dm 2.0 × KorMedMCQA 대상 H100 실기기 Unsloth LoRA → TorchAO INT4(PTQ/QAT) →
  vLLM 서빙 처리량·메모리·정확도 실측.
- [**`hyeonsangjeon/when-reasoning-pays-off`**](https://github.com/hyeonsangjeon/when-reasoning-pays-off) —
  GPT-5.2(Azure AI Foundry) 및 Ollama 추론 강도별 비용·지연시간·품질 차트와
  PTU↔PAYG 용량 계획 실측.

## 빠른 시작

### uv 사용

```bash
git clone https://github.com/hyeonsangjeon/Hyperparameters-Optimization.git
cd Hyperparameters-Optimization
uv sync --extra notebook
uv run jupyter lab HyperParameterInspect.ipynb
```

### pip 사용

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab HyperParameterInspect.ipynb
```

기본 실행은 `quick` 모드입니다. Jupyter 실행 전에 모드를 바꿀 수 있습니다.

```bash
HPO_MODE=smoke uv run jupyter lab  # 가장 빠른 설치 확인
HPO_MODE=full uv run jupyter lab   # 심층 실험
```

| 모드 | 용도 | 핵심 동작 |
|---|---|---|
| `smoke` | CI와 환경 확인 | 최소 trial, 1~2개 seed |
| `quick` | 대화형 튜토리얼 | 모든 핵심 탐색기와 추적된 스냅샷 예산 |
| `full` | 심층 분석 | 더 많은 trial·fold·seed와 분류 실험 |

## 학습 흐름

| 구간 | 내용 |
|---|---|
| 실험 계약 | 동일 예산, 공통 fold, holdout 격리 |
| Black-box 탐색 | Grid, Random, TPE, GP + Expected Improvement, CMA-ES |
| 탐색공간 설계 | Log scale, 정수 영역, 제약식, 조건부 분기 |
| Multi-fidelity | Successive Halving 개념, Hyperband, 실제 pruning |
| 신뢰성 평가 | 다중 seed, 신뢰구간, Nested CV |
| 다목적 HPO | 정형 복잡도 프런티어 및 LLM 디코딩·추론·LoRA Pareto 탐색(NSGA-II, MOTPE) |
| 운영 | SQLite 재개, CSV/JSON, CLI, 에이전트 `SKILL.md`, 재현 가능한 환경 |
| 확장 과제 | 회귀·분류 벤치마크와 워크로드별 LLM 코호트 분석 |

## 재현 가능한 CLI 벤치마크

```bash
# Chapter 1: 정형 데이터 LightGBM 벤치마크
uv run hpo-lab benchmark --mode smoke
uv run hpo-lab benchmark --mode quick --method Random --method TPE
uv run hpo-lab benchmark --mode full --dataset breast_cancer

# Chapter 2: LLM 디코딩·추론 강도·LoRA Pareto 벤치마크
uv run hpo-lab llm-pareto --mode smoke
uv run hpo-lab llm-pareto --mode quick
uv run hpo-lab llm-pareto --mode full --method Grid --method MOTPE
```

기존 명령도 호환됩니다.

```bash
uv run python benchmark_hpo_algorithms.py --mode quick
```

정형 벤치마크는 `artifacts/latest/`, LLM Pareto 벤치마크는 `artifacts/llm-pareto/`에 저장됩니다.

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

## 실험 설계

기본 정형 벤치마크는 sklearn Diabetes 회귀 데이터와 LightGBM을 사용하며, LLM
Pareto 벤치마크는 360개 문항·3개 워크로드로 구성된 결정적 코호트를 평가합니다.
모든 탐색기는 다음 조건을 공유합니다.

1. seed별 동일 train/holdout 분할
2. 동일한 결정적 CV fold
3. 동일한 파라미터 바깥 경계
4. 동일한 후보 수와 fold 수 (`grid_size == n_trials`)
5. CV가 최적 구성 또는 Pareto knee를 선택한 뒤에만 holdout에 접근

Grid는 유한 격자를 사용하고 다른 탐색기는 연속 영역을 표본화하므로 후보 수만으로
공정성을 증명할 수 없습니다. 따라서 model fit·CV 평가 수, 자원 단위, optimizer
overhead, 실행시간, seed 민감도, 95% 신뢰구간, Nested CV 추정값도 함께 공개합니다.

## 프로젝트 구조

```text
.
├── HyperParameterInspect.ipynb           # Chapter 1: 한국어 정형 HPO 튜토리얼
├── HyperParameterInspect_EN.ipynb        # Chapter 1: 영어 정형 HPO 튜토리얼 (동일 코드)
├── LLMParetoSearch.ipynb                 # Chapter 2: 한국어 LLM Pareto 탐색 튜토리얼
├── LLMParetoSearch_EN.ipynb              # Chapter 2: 영어 LLM Pareto 탐색 튜토리얼 (동일 코드)
├── src/hpo_lab/                          # 테스트된 정형·LLM Pareto 실험 엔진과 시각화
├── benchmarks/quick/                     # 정형 README 벤치마크 추적 원본
├── benchmarks/llm_pareto/                # LLM Pareto README 벤치마크 추적 원본
├── skills/hpo-experiment-design/SKILL.md # HPO 설계·감사 재사용 코딩 에이전트 스킬
├── tools/build_notebooks.py              # 결정적 양언어 노트북 생성기
├── tools/execute_notebooks.py            # 동기화된 출력과 차트 게시
├── tools/render_benchmark_snapshot.py    # 자동 생성되는 README 벤치마크 표 및 대표 차트
├── tests/                                # 단위·차트·스킬·동기화 테스트
├── benchmark_hpo_algorithms.py           # 기존 CLI 호환 진입점
├── pyproject.toml                        # 패키지와 의존성 정의
├── uv.lock                               # 재현 가능한 의존성 잠금
├── README.md
├── README_KR.md
└── pic/
    └── headline_pareto_benchmark.png     # 자동 생성된 2패널 대표 벤치마크 차트
```

노트북과 README 스냅샷 생성·실행·동기화 확인:

```bash
uv run python tools/build_notebooks.py
uv run python tools/execute_notebooks.py
uv run python tools/render_benchmark_snapshot.py
uv run python tools/build_notebooks.py --check
uv run python tools/execute_notebooks.py --check
uv run python tools/render_benchmark_snapshot.py --check
```

`execute_notebooks.py`는 한국어 원본을 `quick` 모드로 한 번 실행한 뒤, 바이트 단위로
동일한 코드 출력을 영문 노트북에도 복제합니다. 노트북 코드, `src/hpo_lab/`,
`pyproject.toml`, `uv.lock`을 포함한 runtime fingerprint로 오래되거나 삭제된 출력은
테스트와 CI에서 실패합니다. 코드 셀이 바뀌지 않은 소스 재생성은 게시된 출력을
그대로 보존합니다.

## 프로젝트 배경

기존 HPO 발표·교육 자료를 실행 가능한 러닝 랩으로 전면 개편했습니다.

- 전현상, “AI 모델링에서의 하이퍼파라미터 최적화,” *ITDAILY*, 2022 —
  [기사](http://www.itdaily.kr/news/articleView.html?idxno=210339)
- 전현상, “딥러닝 플랫폼에서 HPO를 활용한 AutoDL,” *AI Innovation 2020* —
  [영상](https://youtu.be/QMorERxb1YY)
- 기존 발표 PDF는 저장소 루트에 보존되어 있습니다.

## 라이선스

MIT License. 자세한 내용은 [LICENSE](LICENSE)를 참조하세요.

**작성자:** [전현상 (Hyeonsang Jeon)](https://github.com/hyeonsangjeon)
