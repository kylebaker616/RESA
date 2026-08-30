from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from pom_resa_full.config import load_phase_s_config
from pom_resa_full.errors import BudgetExceededError
from pom_resa_full.eval.s_qualification import donor_swap_row, sham_state
from pom_resa_full.f05_correction import (
    F05_REPORT_COMMIT,
    F05_REPORT_SHA256,
    F05_REVIEW_CUMULATIVE_USD,
    F05_REVIEW_DELTA_USD,
    HISTORICAL_F05_SHA256,
    S_OFF_SHA256,
    apply_f05_billing,
    audit_qualified_s_persistence,
    merge_split_s_weights,
    run_s_hash_worker,
    split_combined_s_weights,
    verify_f05_report_unchanged,
    verify_historical_f05_hashes,
    verify_s_off_unchanged,
)
from pom_resa_full.memory.context_state import GatedDeltaNet2, GDN2ContextState
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.hashing import hash_state, hash_tensor
from pom_resa_full.state.schema import (
    ALLOWED_S_TENSORS,
    ContextState,
    IntegratedMemoryState,
    empty_episodic,
    replace_component,
)
from pom_resa_full.state.serializer import load_state, save_state
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import (
    HARD_STOP_USD,
    REVIEW_USD,
    ResourceLedger,
    SpendEntry,
    accounting_spend_entry,
)


def test_historical_f05_artifacts_unchanged() -> None:
    observed = verify_historical_f05_hashes()
    for rel, expected in HISTORICAL_F05_SHA256.items():
        assert observed[rel] == expected
    summary = json.loads((artifacts_dir() / "F05" / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "PASS"
    assert summary["squal"] == "SQUAL_PASS"
    assert summary["readout_accuracy"] == 1.0
    assert summary["donor_accuracy"] == 1.0
    report = repo_root() / "docs" / "progress" / "resa_full" / "p_f05_report.md"
    assert report.is_file()
    assert verify_f05_report_unchanged() == F05_REPORT_SHA256
    assert "Work package: F05" in report.read_text(encoding="utf-8")
    assert F05_REPORT_COMMIT  # historical report commit is recorded, not rewritten


def test_f05_s_off_checkpoint_unchanged() -> None:
    observed = verify_s_off_unchanged()
    for rel, expected in S_OFF_SHA256.items():
        assert observed[rel] == expected
    meta = json.loads(
        (artifacts_dir() / "checkpoints" / "F05_S_off_v1" / "metadata.json").read_text(
            encoding="utf-8"
        )
    )
    assert meta["s_enabled"] is False
    assert meta["checkpoint_name"] == "F05_S_off_v1"


def test_canonical_s_is_hidden_only() -> None:
    audit = audit_qualified_s_persistence()
    assert audit["canonical_s_is_hidden_only"] is True
    assert audit["allowed_s_tensors"] == ["hidden"]
    assert audit["conv_state_present"] is False
    assert audit["logical_s_bytes"] == 128
    assert audit["incomplete_historical_census"] is False
    assert list(ALLOWED_S_TENSORS) == ["hidden"]
    probe = GatedDeltaNet2(8, 4)
    assert list(probe.named_buffers()) == []
    state = ContextState(hidden=torch.zeros(32, dtype=torch.float32))
    assert list(state.tensor_map()) == ["S.hidden"]
    assert int(state.hidden.numel() * state.hidden.element_size()) == 128


def test_canonical_s_roundtrip(tmp_path: Path) -> None:
    hidden = torch.linspace(-1.0, 1.0, 32, dtype=torch.float32)
    original = IntegratedMemoryState(
        S=ContextState(hidden=hidden),
        work_package="F05",
    )
    save_state(original, tmp_path / "snap")
    restored = load_state(tmp_path / "snap")
    assert restored.S is not None
    assert torch.equal(restored.S.hidden, hidden)
    assert hash_state(restored) == hash_state(original)
    assert hash_tensor("S.hidden", restored.S.hidden) == hash_tensor("S.hidden", hidden)
    assert restored.E is None
    payload = json.loads((tmp_path / "snap" / "state.json").read_text(encoding="utf-8"))
    assert set(payload["tensors"]) == {"S.hidden"}
    tensors = load_file(str(tmp_path / "snap" / "tensors.safetensors"))
    assert set(tensors) == {"S.hidden"}
    assert "delta.W_k.weight" not in tensors
    assert "readout.cls.weight" not in tensors


def test_static_gdn2_readout_not_in_canonical_state(tmp_path: Path) -> None:
    module = GDN2ContextState(input_dim=8, state_dim=4, n_contexts=2)
    combined = module.state_dict()
    gdn2, readout, bias = split_combined_s_weights(combined)
    save_file(gdn2, str(tmp_path / "s_gdn2.safetensors"))
    save_file(readout, str(tmp_path / "s_readout.safetensors"))
    save_file(bias, str(tmp_path / "s_query_bias.safetensors"))
    canonical = IntegratedMemoryState(
        S=ContextState(hidden=torch.zeros(4, dtype=torch.float32)),
        work_package="F05",
    )
    save_state(canonical, tmp_path / "canonical")
    loaded = load_file(str(tmp_path / "canonical" / "tensors.safetensors"))
    assert set(loaded) == {"S.hidden"}
    reloaded = GDN2ContextState(input_dim=8, state_dim=4, n_contexts=2)
    reloaded.load_state_dict(merge_split_s_weights(gdn2, readout, bias))
    assert torch.equal(reloaded.delta.W_k.weight, module.delta.W_k.weight)
    assert torch.equal(reloaded.readout.cls.weight, module.readout.cls.weight)


def test_fresh_process_s_hash_equality(tmp_path: Path) -> None:
    hidden = torch.arange(32, dtype=torch.float32)
    state = IntegratedMemoryState(
        S=ContextState(hidden=hidden),
        work_package="F05",
    )
    snap = tmp_path / "s_a"
    save_state(state, snap)
    expected = hash_tensor("S.hidden", hidden)
    worker = run_s_hash_worker(snap, tmp_path / "worker")
    assert worker["s_hash"] == expected
    assert worker["s_present"] is True
    assert worker["e_present"] is False
    assert worker["canonical_s_tensors"] == ["S.hidden"]
    assert int(worker["pid"]) != 0


def test_e_hash_unchanged_under_restored_s_donor() -> None:
    e = empty_episodic(n_slots=4, key_dim=8, value_dim=8)
    s_a = ContextState(hidden=torch.ones(32, dtype=torch.float32))
    s_b = ContextState(hidden=-torch.ones(32, dtype=torch.float32))
    recipient = IntegratedMemoryState(E=e, S=s_a, work_package="F05")
    before = hash_state(replace_component(recipient, S=None))
    swapped = replace_component(recipient, S=s_b)
    after = hash_state(replace_component(swapped, S=None))
    assert before == after
    module = GDN2ContextState(input_dim=8, state_dim=32, n_contexts=2)
    row = donor_swap_row(module, recipient, s_b, expected_schema=1, kind="valid_S_B", seed=1)
    assert row["e_hash_unchanged"] == 1
    sham = sham_state(s_a, seed=7)
    sham_row = donor_swap_row(module, recipient, sham, expected_schema=0, kind="sham_vs_A", seed=7)
    assert sham_row["e_hash_unchanged"] == 1


def test_context_gate_remains_disabled() -> None:
    cfg = load_phase_s_config(repo_root() / "configs" / "resa_full" / "phase_s.yaml")
    assert cfg.chassis.flags.enable_context_gate is False
    assert cfg.chassis.flags.enable_S is True
    weights = artifacts_dir() / "F05" / "s_gdn2.safetensors"
    if weights.is_file():
        payload = load_file(str(weights), device="cpu")
        assert float(payload["context_gate_scale"].abs().max().item()) == 0.0
        assert float(payload["W_q.weight"].abs().max().item()) == 0.0
        assert float(payload["W_q.bias"].abs().max().item()) == 0.0


def test_f05_reconciliation_adds_zero_hours_and_usd_5_79(tmp_path: Path) -> None:
    ledger = ResourceLedger(tmp_path / "ledger.json")
    ledger.record(
        accounting_spend_entry(
            work_package="F04",
            description="prior F04 review",
            provider="RunPod",
            gpu_name="NVIDIA GeForce RTX 4090",
            quoted_usd_per_hour=0.74,
            charged_usd=3.48,
            stage_c_authorization=True,
        ),
        persist=False,
    )
    hours_before = ledger.state.cumulative_accelerator_hours
    result = apply_f05_billing(ledger)
    assert ledger.state.cumulative_rental_usd == pytest.approx(F05_REVIEW_CUMULATIVE_USD)
    assert ledger.state.cumulative_accelerator_hours == hours_before
    assert result["reconciliation_delta_usd"] == pytest.approx(F05_REVIEW_DELTA_USD)
    assert result["accelerator_hours_delta"] == 0.0
    payload = ledger.as_dict()
    assert payload["stage_c_authorized"] is True
    assert payload["review_authorized"] is False
    assert payload["review_ceiling_usd"] == REVIEW_USD
    assert payload["stage_c_ceiling_usd"] == REVIEW_USD
    assert payload["remaining_to_review_usd"] == pytest.approx(94.21)
    assert payload["remaining_to_hard_stop_usd"] == pytest.approx(194.21)
    assert payload["active_hard_ceiling_usd"] == HARD_STOP_USD
    with pytest.raises(BudgetExceededError, match=r"\$100 review"):
        ledger.record(
            SpendEntry(
                work_package="F06",
                description="over review",
                provider="RunPod",
                gpu_name="NVIDIA GeForce RTX 4090",
                accelerator_hours=0.0,
                quoted_usd_per_hour=0.74,
                charged_usd=95.0,
            ),
            persist=False,
        )
    ledger.record(
        SpendEntry(
            work_package="F06",
            description="to review ceiling",
            provider="RunPod",
            gpu_name="NVIDIA GeForce RTX 4090",
            accelerator_hours=0.0,
            quoted_usd_per_hour=0.74,
            charged_usd=94.21,
            review_authorization=True,
        ),
        persist=False,
    )
    with pytest.raises(BudgetExceededError, match=r"\$200 hard stop"):
        ledger.record(
            SpendEntry(
                work_package="F10",
                description="over hard stop",
                provider="RunPod",
                gpu_name="NVIDIA GeForce RTX 4090",
                accelerator_hours=0.0,
                quoted_usd_per_hour=0.74,
                charged_usd=101.0,
                review_authorization=True,
            ),
            persist=False,
        )


def test_phase_s_yaml_hash_still_sealed() -> None:
    path = repo_root() / "configs" / "resa_full" / "phase_s.yaml"
    assert sha256_file(path) == HISTORICAL_F05_SHA256["configs/resa_full/phase_s.yaml"]
