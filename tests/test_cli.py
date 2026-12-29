from pathlib import Path

import pytest

from hpo_lab.cli import main


def test_default_output_keeps_previous_experiments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    command = ["benchmark", "--mode", "smoke", "--method", "Random"]
    assert main(command) == 0
    first = next((tmp_path / "artifacts/benchmark").iterdir())
    original = (first / "runs.csv").read_bytes()
    assert main(command) == 0
    assert len(list(first.parent.glob("*/runs.csv"))) == 2
    assert (first / "runs.csv").read_bytes() == original


@pytest.mark.parametrize("option", [["--dataset", "diabetes"], ["--n-jobs", "2"]])
def test_simulation_does_not_silently_accept_tabular_flags(option: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["llm-pareto", *option])
    assert exc.value.code == 2
