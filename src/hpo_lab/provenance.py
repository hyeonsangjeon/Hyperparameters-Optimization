"""Record the runtime that produced an exported benchmark, without local paths."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import subprocess


def write_environment(output_dir: Path) -> None:
    package = Path(__file__).resolve().parent
    root = package.parents[1]
    digest = hashlib.sha256()
    for path in sorted(package.glob("*.py")):
        digest.update(path.name.encode() + b"\0")
        digest.update(path.read_text(encoding="utf-8").encode() + b"\0")

    # A wheel or a source archive need not have a Git checkout or a lockfile.
    commit = None
    dirty = None
    if (root / ".git").exists() and shutil.which("git"):
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src/hpo_lab", "pyproject.toml", "uv.lock"],
            cwd=root,
        )
        dirty = bool(status)
    lock = root / "uv.lock"
    packages = (
        "hpo-learning-lab", "numpy", "pandas", "scikit-learn", "lightgbm",
        "optuna", "cmaes", "scipy", "matplotlib",
    )
    environment = {
        "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_commit": commit,
        "source_dirty": dirty,
        "source_sha256": digest.hexdigest(),
        "lockfile_sha256": (
            hashlib.sha256(lock.read_text(encoding="utf-8").encode()).hexdigest()
            if lock.is_file() else None
        ),
        "python": platform.python_version(),
        "platform": f"{platform.system()}-{platform.release()}-{platform.machine()}",
        "packages": {name: version(name) for name in packages},
    }
    (output_dir / "environment.json").write_text(
        json.dumps(environment, indent=2) + "\n", encoding="utf-8"
    )
