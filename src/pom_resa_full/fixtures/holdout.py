"""Engineering-holdout seed derivation (not confirmatory, not for architecture tuning)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pom_resa_full.fixtures.firewall import FixturePartition, partition_root
from pom_resa_full.paths import repo_root

HOLDOUT_NAMESPACE = "resa-full-engineering-holdout-v0.1"


def derive_holdout_seed(index: int, *, namespace: str = HOLDOUT_NAMESPACE) -> str:
    """Derive a hidden holdout seed from the committed namespace + index.

    The canonical confirmatory seed space is intentionally not used here.
    """
    payload = f"{namespace}:{index}".encode()
    return hashlib.sha256(payload).hexdigest()


def regenerate_holdout_index(
    n: int = 8,
    *,
    root: Path | None = None,
    write: bool = False,
) -> list[dict[str, Any]]:
    """Regenerate engineering-holdout metadata. Generated payloads stay untracked."""
    items = [
        {
            "partition": FixturePartition.ENGINEERING_HOLDOUT.value,
            "index": i,
            "seed": derive_holdout_seed(i),
            "namespace": HOLDOUT_NAMESPACE,
        }
        for i in range(n)
    ]
    if write:
        out_dir = partition_root(FixturePartition.ENGINEERING_HOLDOUT, root or repo_root())
        generated = out_dir / "generated"
        generated.mkdir(parents=True, exist_ok=True)
        path = generated / "index.json"
        path.write_text(json.dumps({"items": items}, indent=2) + "\n", encoding="utf-8")
    return items
