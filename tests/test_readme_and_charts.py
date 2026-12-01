from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HEADLINE_CHART = ROOT / "pic" / "headline_pareto_benchmark.png"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_CHART_BYTES = 250_000

SNAPSHOT_SPEC = importlib.util.spec_from_file_location(
    "render_benchmark_snapshot",
    ROOT / "tools" / "render_benchmark_snapshot.py",
)
if SNAPSHOT_SPEC is None or SNAPSHOT_SPEC.loader is None:
    raise RuntimeError("Unable to load benchmark snapshot renderer.")
SNAPSHOT_MODULE = importlib.util.module_from_spec(SNAPSHOT_SPEC)
SNAPSHOT_SPEC.loader.exec_module(SNAPSHOT_MODULE)


def test_headline_chart_exists_and_is_lightweight_png() -> None:
    assert HEADLINE_CHART.is_file(), "Headline chart PNG must be committed."
    data = HEADLINE_CHART.read_bytes()
    assert data.startswith(PNG_SIGNATURE), "Headline chart must have PNG magic bytes."
    assert 0 < len(data) < MAX_CHART_BYTES, (
        f"Headline chart is {len(data)} bytes; expected < {MAX_CHART_BYTES}."
    )
    SNAPSHOT_MODULE.validate_headline_chart(HEADLINE_CHART)


def test_render_headline_chart_regenerates_cleanly(tmp_path: Path) -> None:
    regenerated = SNAPSHOT_MODULE.render_headline_chart(tmp_path / "headline.png")
    assert regenerated.is_file()
    data = regenerated.read_bytes()
    assert data.startswith(PNG_SIGNATURE)
    assert 0 < len(data) < MAX_CHART_BYTES


@pytest.mark.parametrize("filename", ("README.md", "README_KR.md"))
def test_readmes_place_headline_chart_above_the_fold_and_link_ecosystem(
    filename: str,
) -> None:
    content = (ROOT / filename).read_text(encoding="utf-8")
    first_35_lines = "\n".join(content.splitlines()[:35])
    assert "pic/headline_pareto_benchmark.png" in first_35_lines, (
        f"{filename} must display pic/headline_pareto_benchmark.png within the first 35 lines."
    )
    assert "pic/hyperparameteroptimization.png" not in content, (
        f"{filename} should replace the legacy 1.6 MB illustration with the headline chart."
    )

    required_links = (
        "HyperParameterInspect.ipynb",
        "HyperParameterInspect_EN.ipynb",
        "LLMParetoSearch.ipynb",
        "LLMParetoSearch_EN.ipynb",
        "skills/hpo-experiment-design/SKILL.md",
        "https://github.com/hyeonsangjeon/tune-shrink-serve",
        "https://github.com/hyeonsangjeon/when-reasoning-pays-off",
        "<!-- benchmark-snapshot:start -->",
        "<!-- benchmark-snapshot:end -->",
        "<!-- llm-pareto-snapshot:start -->",
        "<!-- llm-pareto-snapshot:end -->",
    )
    for target in required_links:
        assert target in content, f"{filename} is missing required reference: {target}"


def test_llm_pareto_provenance_files_present_and_valid() -> None:
    llm_dir = ROOT / "benchmarks" / "llm_pareto"
    for name in ("runs.csv", "pareto.csv", "summary.csv", "config.json", "environment.json"):
        assert (llm_dir / name).is_file(), f"Missing tracked artifact: {llm_dir / name}"

    env_data = json.loads((llm_dir / "environment.json").read_text(encoding="utf-8"))
    for key in ("captured_at", "python", "platform", "packages"):
        assert key in env_data
    for pkg in ("numpy", "pandas", "scikit-learn", "optuna", "scipy", "matplotlib"):
        assert pkg in env_data["packages"]

    rows, config, _ = SNAPSHOT_MODULE.load_llm_snapshot()
    assert len(rows) == (len(config["experiment"]["methods"]) + 1) * len(
        config["experiment"]["seeds"]
    )


def test_validate_llm_snapshot_rejects_duplicates_and_wrong_budgets() -> None:
    rows, config, _ = SNAPSHOT_MODULE.load_llm_snapshot()

    duplicate = [*deepcopy(rows), deepcopy(rows[0])]
    with pytest.raises(ValueError, match="exactly once"):
        SNAPSHOT_MODULE.validate_llm_snapshot(duplicate, config)

    missing_seed = deepcopy(rows[:-1])
    with pytest.raises(ValueError, match="each configured seed exactly once"):
        SNAPSHOT_MODULE.validate_llm_snapshot(missing_seed, config)

    wrong_optimizer_budget = deepcopy(rows)
    opt_row = next(r for r in wrong_optimizer_budget if r["method"] != "Baseline")
    opt_row["cv_eval_count"] = "71"
    with pytest.raises(ValueError, match="must report 72 CV evals"):
        SNAPSHOT_MODULE.validate_llm_snapshot(wrong_optimizer_budget, config)

    wrong_baseline_budget = deepcopy(rows)
    base_row = next(r for r in wrong_baseline_budget if r["method"] == "Baseline")
    base_row["cv_eval_count"] = "4"
    with pytest.raises(ValueError, match="must report 3 CV evals"):
        SNAPSHOT_MODULE.validate_llm_snapshot(wrong_baseline_budget, config)

    non_numeric_budget = deepcopy(rows)
    non_numeric_budget[0]["cv_eval_count"] = "abc"
    with pytest.raises(ValueError, match="must be numeric"):
        SNAPSHOT_MODULE.validate_llm_snapshot(non_numeric_budget, config)

    non_finite_metric = deepcopy(rows)
    non_finite_metric[0]["holdout_hypervolume"] = "nan"
    with pytest.raises(ValueError, match="must be finite"):
        SNAPSHOT_MODULE.validate_llm_snapshot(non_finite_metric, config)
