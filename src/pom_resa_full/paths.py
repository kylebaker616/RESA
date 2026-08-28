"""Repository path resolution for the RESA-Full track."""

from __future__ import annotations

from pathlib import Path


def repo_root(start: Path | None = None) -> Path:
    """Return the repository root containing pyproject.toml and configs/resa_full."""
    candidates: list[Path] = []
    if start is not None:
        candidates.append(start.resolve())
    candidates.append(Path(__file__).resolve())
    candidates.append(Path.cwd().resolve())
    seen: set[Path] = set()
    for origin in candidates:
        for path in [origin, *origin.parents]:
            if path in seen:
                continue
            seen.add(path)
            if (path / "pyproject.toml").is_file() and (path / "configs" / "resa_full").is_dir():
                return path
    raise FileNotFoundError("Unable to locate RESA-Full repository root")


def artifacts_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "artifacts" / "resa_full"


def data_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "data" / "resa_full"


def environment_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "environment"
