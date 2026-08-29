from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from pom_resa_full.chassis import build_noop_chassis
from pom_resa_full.config import load_chassis_config
from pom_resa_full.interventions.restore import compare_logits, write_restore_snapshot
from pom_resa_full.paths import repo_root
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import empty_state
from pom_resa_full.state.serializer import load_state


def test_fresh_process_restore_matches_logits_and_state_hash(tmp_path: Path) -> None:
    cfg = load_chassis_config(repo_root() / "configs" / "resa_full" / "chassis.yaml")
    chassis = build_noop_chassis(cfg)
    input_ids = torch.randint(0, cfg.backbone.vocab_size, (1, 8))
    output = chassis.step(input_ids)
    snapshot = tmp_path / "snapshot"
    write_restore_snapshot(
        snapshot,
        state=output.state,
        input_ids=input_ids,
        logits=output.logits,
        backbone_state=chassis.decoder.state_dict(),
    )
    worker_out = tmp_path / "worker"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pom_resa_full",
            "restore-worker",
            "--snapshot",
            str(snapshot),
            "--out",
            str(worker_out),
            "--config",
            str(repo_root() / "configs" / "resa_full" / "chassis.yaml"),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(repo_root()),
        env={**os.environ, "PYTHONHASHSEED": "0"},
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads((worker_out / "worker_result.json").read_text(encoding="utf-8"))
    assert payload["restored_state_hash"] == output.child_hash
    assert payload["hidden_carriers"] == []
    restored_logits = torch.load(worker_out / "logits.pt", map_location="cpu", weights_only=True)
    compare_logits(
        output.logits,
        restored_logits,
        atol=cfg.restore_tolerance.logits_max_abs,
        rtol=cfg.restore_tolerance.logits_rtol,
    )
    assert payload["pid"] != os.getpid()
    restored_state = load_state(snapshot)
    assert hash_state(restored_state) == hash_state(output.state)
    assert restored_state.present() == empty_state().present()
