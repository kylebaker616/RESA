from __future__ import annotations

import json
from pathlib import Path

import torch

from pom_resa_full.f03_correction import audit_f03_snapshot
from pom_resa_full.memory.sparse_router import IndependentScoreTopKRouter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.telemetry.artifact_manifest import sha256_file


def test_f03_snapshot_does_not_contain_router_weights() -> None:
    snap = artifacts_dir() / "F03" / "snapshot"
    worker = artifacts_dir() / "F03" / "worker"
    if not (snap / "tensors.safetensors").is_file():
        return
    audit = audit_f03_snapshot(snap, worker)
    assert audit["recoverable"]["A_canonical_E_trajectory_state"] is True
    assert audit["recoverable"]["B_sparse_router_trainable_weights"] is False
    assert audit["recoverable"]["F_optimizer_state"] is False
    assert audit["recoverable"]["G_rng_state"] is False
    assert "E.keys" in audit["safetensors_keys"]
    assert not any("router" in k.lower() for k in audit["safetensors_keys"])
    assert audit["exact_original_router_identity_can_be_established"] is False


def test_phase_e_and_f02_r01_configs_unchanged() -> None:
    phase = repo_root() / "configs" / "resa_full" / "phase_e.yaml"
    repair = repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b_repair01.yaml"
    assert sha256_file(phase) == "56995ef4647ddc306a9a1986898e0ed5c60b457da19cb80c69987df3d9935a81"
    assert sha256_file(repair) == "5d267fd6042e4e070f4cc7511acf026b770540dae42608420dca4ad052379fb3"


def test_independent_router_state_dict_roundtrip(tmp_path: Path) -> None:
    from safetensors.torch import load_file, save_file

    router = IndependentScoreTopKRouter(hidden_dim=8, n_slots=4, top_k=1)
    with torch.no_grad():
        router.scorer.weight.fill_(0.25)
        router.scorer.bias.fill_(-0.5)
    path = tmp_path / "sparse_router.safetensors"
    save_file(router.state_dict(), str(path))
    clone = IndependentScoreTopKRouter(hidden_dim=8, n_slots=4, top_k=1)
    clone.load_state_dict(load_file(str(path), device="cpu"))
    assert torch.equal(router.scorer.weight.cpu(), clone.scorer.weight.cpu())
    assert torch.equal(router.scorer.bias.cpu(), clone.scorer.bias.cpu())


def test_historical_f03_summary_not_rewritten() -> None:
    summary = json.loads((artifacts_dir() / "F03" / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "PASS"
    assert summary["writer_holdout_accuracy"] == 1.0
    assert sha256_file(artifacts_dir() / "F03" / "summary.json") == (
        "9d44db2f8bc03e3e5a441cf5c42479f32f0f228d293fbb08cff403d3aa8a1804"
    )
