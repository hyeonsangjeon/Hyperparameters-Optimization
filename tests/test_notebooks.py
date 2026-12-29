from __future__ import annotations

import importlib.util
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    ROOT / "HyperParameterInspect.ipynb",
    ROOT / "HyperParameterInspect_EN.ipynb",
)
CHAPTER_NOTEBOOK_PAIRS = (
    (
        "core",
        ROOT / "HyperParameterInspect.ipynb",
        ROOT / "HyperParameterInspect_EN.ipynb",
        5,
    ),
    (
        "llm_pareto",
        ROOT / "LLMParetoSearch.ipynb",
        ROOT / "LLMParetoSearch_EN.ipynb",
        3,
    ),
)
SNAPSHOT_SPEC = importlib.util.spec_from_file_location(
    "render_benchmark_snapshot",
    ROOT / "tools" / "render_benchmark_snapshot.py",
)
if SNAPSHOT_SPEC is None or SNAPSHOT_SPEC.loader is None:
    raise RuntimeError("Unable to load benchmark snapshot renderer.")
SNAPSHOT_MODULE = importlib.util.module_from_spec(SNAPSHOT_SPEC)
SNAPSHOT_SPEC.loader.exec_module(SNAPSHOT_MODULE)
BUILD_SPEC = importlib.util.spec_from_file_location(
    "build_notebooks",
    ROOT / "tools" / "build_notebooks.py",
)
if BUILD_SPEC is None or BUILD_SPEC.loader is None:
    raise RuntimeError("Unable to load notebook builder.")
BUILD_MODULE = importlib.util.module_from_spec(BUILD_SPEC)
sys.modules[BUILD_SPEC.name] = BUILD_MODULE
BUILD_SPEC.loader.exec_module(BUILD_MODULE)


def test_generated_notebooks_are_current() -> None:
    subprocess.run(
        [sys.executable, "tools/build_notebooks.py", "--check"],
        cwd=ROOT,
        check=True,
    )


def test_published_notebook_outputs_are_current() -> None:
    subprocess.run(
        [sys.executable, "tools/execute_notebooks.py", "--check"],
        cwd=ROOT,
        check=True,
    )


@pytest.mark.parametrize(
    ("chapter", "ko_path", "_en_path", "_min_charts"),
    CHAPTER_NOTEBOOK_PAIRS,
)
def test_source_regeneration_preserves_current_execution(
    chapter: str,
    ko_path: Path,
    _en_path: Path,
    _min_charts: int,
) -> None:
    existing = nbformat.read(ko_path, as_version=4)
    generated = BUILD_MODULE.build_notebook("ko", chapter=chapter)

    BUILD_MODULE.preserve_execution(existing, generated)

    existing_code = [
        cell for cell in existing.cells if cell.cell_type == "code"
    ]
    generated_code = [
        cell for cell in generated.cells if cell.cell_type == "code"
    ]
    assert [cell.execution_count for cell in generated_code] == [
        cell.execution_count for cell in existing_code
    ]
    assert [cell.outputs for cell in generated_code] == [
        cell.outputs for cell in existing_code
    ]
    assert (
        generated.metadata["hpo_lab"]["execution"]
        == existing.metadata["hpo_lab"]["execution"]
    )


@pytest.fixture
def published_example(monkeypatch: pytest.MonkeyPatch) -> nbformat.NotebookNode:
    specs = [BUILD_MODULE.md("설명", "Intro"), BUILD_MODULE.code("print(42)", "example")]
    monkeypatch.setitem(BUILD_MODULE.CHAPTERS, "example", ({}, specs))
    monkeypatch.setattr(BUILD_MODULE, "RUNTIME_INPUTS", ())
    existing = BUILD_MODULE.build_notebook("en", chapter="example")
    existing.cells[1].execution_count = 1
    existing.cells[1].outputs = [nbformat.v4.new_output("stream", text="42\n")]
    existing.metadata.hpo_lab.execution = {
        "mode": BUILD_MODULE.EXECUTION_MODE,
        "outputs_synchronized": True,
        "runtime_sha256": BUILD_MODULE.runtime_fingerprint(existing),
    }
    return existing


def test_regeneration_reuses_execution_for_prose_only(
    published_example: nbformat.NotebookNode,
) -> None:
    specs = BUILD_MODULE.CHAPTERS["example"][1]
    specs[0] = BUILD_MODULE.md("질문", "Question")
    specs.insert(1, BUILD_MODULE.md("힌트", "Hint"))
    revised = BUILD_MODULE.build_notebook("en", chapter="example")
    assert not BUILD_MODULE.source_matches(published_example, revised)
    BUILD_MODULE.preserve_execution(published_example, revised)
    assert revised.cells[1].source == "Hint"
    assert revised.cells[2].execution_count == 1
    assert revised.cells[2].outputs == published_example.cells[1].outputs
    assert revised.metadata.hpo_lab.execution == published_example.metadata.hpo_lab.execution


@pytest.mark.parametrize("change", ("code", "tags", "notebook_metadata", "runtime"))
def test_regeneration_drops_incompatible_execution(
    published_example: nbformat.NotebookNode,
    change: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    changed = BUILD_MODULE.build_notebook("en", chapter="example")
    if change == "code":
        changed.cells[-1].source = "print(43)"
    elif change == "tags":
        published_example.cells[-1].metadata.tags = ["skip-execution"]
    elif change == "notebook_metadata":
        changed.metadata.kernelspec.name = "another-kernel"
    else:
        monkeypatch.setitem(BUILD_MODULE.EXECUTION_ENV, "HPO_N_JOBS", "2")

    BUILD_MODULE.preserve_execution(published_example, changed)
    assert changed.cells[-1].outputs == []
    assert changed.cells[-1].execution_count is None
    assert "execution" not in changed.metadata.hpo_lab


@pytest.mark.parametrize("chapter", ("core", "llm_pareto"))
def test_execution_fingerprint_covers_cell_metadata(chapter: str) -> None:
    original = BUILD_MODULE.build_notebook("ko", chapter=chapter)
    changed = deepcopy(original)
    first_code = next(cell for cell in changed.cells if cell.cell_type == "code")
    first_code.metadata["tags"] = ["skip-execution"]

    assert (
        BUILD_MODULE.runtime_fingerprint(original)
        != BUILD_MODULE.runtime_fingerprint(changed)
    )


def test_runtime_fingerprint_normalizes_line_endings(tmp_path: Path) -> None:
    unix = tmp_path / "unix.txt"
    windows = tmp_path / "windows.txt"
    unix.write_bytes(b"first\nsecond\n")
    windows.write_bytes(b"first\r\nsecond\r\n")

    assert BUILD_MODULE.normalized_text_bytes(
        unix
    ) == BUILD_MODULE.normalized_text_bytes(windows)


@pytest.mark.parametrize("chapter", ("core", "llm_pareto"))
def test_source_validation_rejects_markdown_attachments(chapter: str) -> None:
    expected = BUILD_MODULE.build_notebook("ko", chapter=chapter)
    attached = deepcopy(expected)
    attached.cells[0]["attachments"] = {
        "local.txt": {"text/plain": "unexpected attachment"}
    }

    assert not BUILD_MODULE.source_matches(attached, expected)


def test_generated_benchmark_tables_are_current() -> None:
    subprocess.run(
        [sys.executable, "tools/render_benchmark_snapshot.py", "--check"],
        cwd=ROOT,
        check=True,
    )


def test_benchmark_snapshot_rejects_duplicate_rows_and_wrong_budgets() -> None:
    rows, config, _ = SNAPSHOT_MODULE.load_snapshot()

    duplicate = [*deepcopy(rows), deepcopy(rows[0])]
    with pytest.raises(ValueError, match="exactly once"):
        SNAPSHOT_MODULE.validate(duplicate, config)

    wrong_budget = deepcopy(rows)
    wrong_budget[1]["fit_count"] = "37.9"
    with pytest.raises(ValueError, match="must report 37 fits"):
        SNAPSHOT_MODULE.validate(wrong_budget, config)


@pytest.mark.parametrize(
    ("chapter", "ko_path", "en_path", "min_charts"),
    CHAPTER_NOTEBOOK_PAIRS,
)
def test_bilingual_notebooks_share_code_and_published_outputs(
    chapter: str,
    ko_path: Path,
    en_path: Path,
    min_charts: int,
) -> None:
    korean, english = [
        nbformat.read(path, as_version=4)
        for path in (ko_path, en_path)
    ]
    for notebook in (korean, english):
        nbformat.validate(notebook)
        code_cells = [
            cell for cell in notebook.cells if cell.cell_type == "code"
        ]
        assert [cell.execution_count for cell in code_cells] == list(
            range(1, len(code_cells) + 1)
        )
        assert all(cell.outputs for cell in code_cells)
        assert all(
            output.output_type != "error"
            for cell in code_cells
            for output in cell.outputs
        )
        image_count = sum(
            "image/png" in output.get("data", {})
            for cell in code_cells
            for output in cell.outputs
        )
        assert image_count >= min_charts

    korean_code = [
        cell.source for cell in korean.cells if cell.cell_type == "code"
    ]
    english_code = [
        cell.source for cell in english.cells if cell.cell_type == "code"
    ]
    assert korean_code == english_code
    korean_outputs = [
        cell.outputs for cell in korean.cells if cell.cell_type == "code"
    ]
    english_outputs = [
        cell.outputs for cell in english.cells if cell.cell_type == "code"
    ]
    assert korean_outputs == english_outputs
    assert korean.metadata["hpo_lab"]["chapter"] == chapter
    assert english.metadata["hpo_lab"]["chapter"] == chapter
    assert korean.metadata["hpo_lab"]["language"] == "ko"
    assert english.metadata["hpo_lab"]["language"] == "en"
