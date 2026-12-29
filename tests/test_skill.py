from __future__ import annotations

from pathlib import Path
import re

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = REPO_ROOT / "skills" / "hpo-experiment-design"
SKILL_PATH = SKILL_DIR / "SKILL.md"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

FORBIDDEN_INVISIBLE_CHARS = (
    "\u200b",  # zero-width space
    "\u200c",  # zero-width non-joiner
    "\u200d",  # zero-width joiner
    "\u200e",  # left-to-right mark
    "\u200f",  # right-to-left mark
    "\ufeff",  # BOM / zero-width no-break space
    "\u2060",  # word joiner
    "\u00ad",  # soft hyphen
    "\u180e",  # mongolian vowel separator
    *(chr(cp) for cp in range(0x202A, 0x202F)),  # bidi embedding/override
    *(chr(cp) for cp in range(0x2066, 0x206A)),  # bidi isolates
)

SKILL_NAME_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Parse Agent Skills YAML frontmatter using stdlib only."""
    if not text.startswith("---\n"):
        raise ValueError("SKILL.md must start with a '---\\n' frontmatter delimiter.")

    closing_idx = text.find("\n---\n", 4)
    if closing_idx == -1:
        raise ValueError("SKILL.md is missing a closing '\\n---\\n' frontmatter delimiter.")

    raw_header = text[4:closing_idx]
    body = text[closing_idx + 5 :]

    metadata: dict[str, str] = {}
    current_key: str | None = None
    multiline_lines: list[str] = []

    for line in raw_header.splitlines():
        if not line.strip():
            continue
        if line[0].isspace():
            if current_key is None:
                raise ValueError(f"Unexpected indented frontmatter line: {line!r}")
            multiline_lines.append(line.strip())
            metadata[current_key] = " ".join(multiline_lines)
            continue

        if ":" not in line:
            raise ValueError(f"Malformed frontmatter line: {line!r}")

        key, raw_value = line.split(":", 1)
        key = key.strip()
        value = raw_value.strip()
        if not key:
            raise ValueError(f"Empty frontmatter key in line: {line!r}")

        if value in {">", "|", ">-", "|-"}:
            current_key = key
            multiline_lines = []
            metadata[key] = ""
        else:
            current_key = key
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            multiline_lines = [value] if value else []
            metadata[key] = value

    return metadata, body


def _load_skill() -> tuple[str, dict[str, str], str]:
    text = SKILL_PATH.read_text(encoding="utf-8")
    metadata, body = _parse_frontmatter(text)
    return text, metadata, body


def test_skill_exists_and_contains_no_invisible_unicode() -> None:
    assert SKILL_PATH.is_file(), f"Expected skill file at {SKILL_PATH}"
    text = SKILL_PATH.read_text(encoding="utf-8")
    assert "\r\n" not in text, "SKILL.md should use LF line endings."

    offending = [
        f"U+{ord(ch):04X}"
        for ch in FORBIDDEN_INVISIBLE_CHARS
        if ch in text
    ]
    assert not offending, f"Found forbidden invisible/bidi Unicode characters: {offending}"


def test_skill_frontmatter_schema() -> None:
    text, metadata, _ = _load_skill()
    assert text.startswith("---\n")
    assert "\n---\n" in text[3:]

    assert "name" in metadata
    assert "description" in metadata

    name = metadata["name"]
    description = metadata["description"]

    assert name == "hpo-experiment-design"
    assert name == SKILL_PATH.parent.name
    assert SKILL_NAME_PATTERN.fullmatch(name) is not None
    assert len(name) <= 64

    assert description, "Frontmatter description must be non-empty."
    assert len(description) <= 1024
    assert "<" not in description and ">" not in description

    desc_lower = description.lower()
    assert "leakage" in desc_lower
    assert "budget" in desc_lower
    assert "seed" in desc_lower or "95%" in desc_lower
    assert "pareto" in desc_lower or "hpo" in desc_lower


def test_skill_portability_conciseness_and_sections() -> None:
    text, _, body = _load_skill()
    lines = text.splitlines()
    assert 100 <= len(lines) <= 260, (
        f"Expected concise portable SKILL.md between 100 and 260 lines, got {len(lines)}."
    )

    headings = [
        line.lstrip("#").strip().lower()
        for line in body.splitlines()
        if line.startswith("## ")
    ]
    assert any("when to use" in h for h in headings)
    assert any("invariant" in h for h in headings)
    assert any("protocol" in h for h in headings)
    assert any("llm" in h for h in headings)
    assert any("anti-pattern" in h or "failure" in h for h in headings)
    assert any("verification" in h for h in headings)
    assert any("checklist" in h for h in headings)

    checklist_items = [
        line for line in body.splitlines() if line.strip().startswith("- [ ] ")
    ]
    assert len(checklist_items) >= 5


def test_skill_methodological_coverage() -> None:
    _, _, body = _load_skill()
    body_lower = body.lower()

    # Core HPO invariants
    assert "holdout" in body_lower
    assert "nested cv" in body_lower
    assert "grid_size == n_trials" in body
    assert "95%" in body
    assert "t_{0.975, n-1}" in body
    assert "n = 2" in body

    # Layer separation & real multi-fidelity pruning
    assert "search strategy" in body_lower
    assert "resource allocation" in body_lower
    assert "execution framework" in body_lower
    assert "evaluation protocol" in body_lower
    assert "trial.report" in body
    assert "should_prune" in body

    # Search-space constraints
    assert "num_leaves <= 2^max_depth" in body
    assert "lora_alpha = rank * ratio" in body

    # LLM multi-objective Pareto discipline
    assert "pareto" in body_lower
    assert "hypervolume" in body_lower
    assert "hidden reasoning token" in body_lower
    assert "strat" in body_lower
    assert "peft" in body_lower and "unsloth" in body_lower
    assert "bf16" in body_lower and "int4" in body_lower
    assert "np.hypot" in body and "log1p" in body
    assert "evaluation_kind=simulated" in body


def test_skill_companion_urls_and_cli_commands() -> None:
    _, _, body = _load_skill()

    assert "https://github.com/hyeonsangjeon/tune-shrink-serve" in body
    assert "https://github.com/hyeonsangjeon/when-reasoning-pays-off" in body

    assert "hpo-lab benchmark --mode smoke" in body
    assert "hpo-lab llm-pareto --mode smoke" in body
    assert "uv run --locked --extra dev pytest" in body


def test_sdist_includes_skills_directory() -> None:
    pyproject_text = PYPROJECT_PATH.read_text(encoding="utf-8")
    match = re.search(
        r"\[tool\.hatch\.build\.targets\.sdist\]\s*include\s*=\s*\[(?P<entries>[^\]]*)\]",
        pyproject_text,
        flags=re.DOTALL,
    )
    assert match is not None, "Missing [tool.hatch.build.targets.sdist] include list."
    assert '"/skills"' in match.group("entries")


@pytest.mark.parametrize(
    "bad_text",
    [
        "name: hpo-experiment-design\n---\nbody\n",
        "---\nname: hpo-experiment-design\nbody without closing delimiter\n",
        "---\nnot_a_valid_line\n---\nbody\n",
    ],
)
def test_frontmatter_parser_rejects_malformed_input(bad_text: str) -> None:
    with pytest.raises(ValueError):
        _parse_frontmatter(bad_text)
