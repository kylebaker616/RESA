from __future__ import annotations

import re

import pytest
import torch

from pom_resa_full.backbone.read_interfaces import build_memory_interface, occupied_indices
from pom_resa_full.config import ReaderSpec
from pom_resa_full.eval.addressability_diagnosis import (
    BYPASS_VARIANT,
    MIX_EQ_V_MAX_ABS,
    MIX_EQ_V_REL_L2,
    CorrectSlotBypassInterface,
    gated_residual_read_dump,
    mix_identity_record,
)
from pom_resa_full.eval.oracle_payload import isolate_occupied_slot
from pom_resa_full.f02_diag_d02 import _classify_d02, run_d02
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.schema import EpisodicState


def test_mix_identity_tolerances_match_decision_record() -> None:
    text = (
        repo_root()
        / "docs"
        / "resa_full"
        / "DR-2026-08-29-RESA-FULL-003_O1_Semantics_and_Addressability_Diagnosis.md"
    ).read_text(encoding="utf-8")
    assert "1.0e-3" in text
    assert "1.0e-5" in text
    assert MIX_EQ_V_MAX_ABS == 1.0e-3
    assert MIX_EQ_V_REL_L2 == 1.0e-5


def test_isolate_occupied_slot_zeros_others() -> None:
    keys = torch.randn(8, 4)
    values = torch.randn(8, 4)
    occupancy = torch.ones(8)
    strength = torch.ones(8)
    bank = EpisodicState(keys=keys, values=values, occupancy=occupancy, strength=strength)
    isolated = isolate_occupied_slot(bank, 3)
    assert occupied_indices(isolated) == [3]
    assert float(isolated.occupancy.sum().item()) == 1.0
    assert torch.equal(isolated.keys[3], keys[3])
    assert torch.equal(isolated.values[3], values[3])
    for i in range(8):
        if i == 3:
            continue
        assert float(isolated.occupancy[i].item()) == 0.0
        assert float(isolated.keys[i].abs().sum().item()) == 0.0
        assert float(isolated.values[i].abs().sum().item()) == 0.0


def test_gated_residual_single_slot_mix_equals_v() -> None:
    dim = 8
    query = torch.randn(1, dim)
    keys = torch.zeros(4, dim)
    values = torch.zeros(4, dim)
    values[2] = torch.randn(dim)
    keys[2] = query.reshape(-1)
    occupancy = torch.tensor([0.0, 0.0, 1.0, 0.0])
    strength = occupancy.clone()
    episodic = EpisodicState(keys=keys, values=values, occupancy=occupancy, strength=strength)
    dump = gated_residual_read_dump(query, episodic, temperature=0.1, correct_slot=2)
    assert dump["occupied_slots"] == [2]
    assert dump["correct_slot_alpha"] == pytest.approx(1.0)
    assert dump["mix_identity"]["ok"]
    ident = mix_identity_record(torch.tensor(dump["alpha"]).unsqueeze(0) @ values, values[2])
    assert ident["ok"]


def test_bypass_is_not_a_candidate_interface() -> None:
    spec = ReaderSpec(interface="gated_residual")
    built = build_memory_interface(spec)
    assert built.variant != BYPASS_VARIANT
    iface = CorrectSlotBypassInterface(spec, {8: 0})
    assert iface.variant == BYPASS_VARIANT
    with pytest.raises(Exception, match="unknown reader.interface"):
        build_memory_interface(ReaderSpec(interface=BYPASS_VARIANT))


def test_d02_refuses_protected_artifact_dirs() -> None:
    cfg = repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b.yaml"
    for name in ("F02", "F02_qwen06b", "F02_diag_qwen_injection_001"):
        with pytest.raises(RuntimeError, match="must not overwrite"):
            run_d02(config_path=cfg, out_dir=artifacts_dir() / name)


def test_classify_d02_labels() -> None:
    assert (
        _classify_d02(
            gated_mix_ok=False,
            n_true_o1_gated=8,
            n_bypass=8,
            o2_intact_gated=0.125,
            n_bindings=8,
        )
        == "READER_IMPLEMENTATION_BUG"
    )
    assert (
        _classify_d02(
            gated_mix_ok=True,
            n_true_o1_gated=0,
            n_bypass=0,
            o2_intact_gated=0.0,
            n_bindings=8,
        )
        == "TRUE_SINGLE_O1_FAILURE"
    )
    assert (
        _classify_d02(
            gated_mix_ok=True,
            n_true_o1_gated=8,
            n_bypass=8,
            o2_intact_gated=0.125,
            n_bindings=8,
        )
        == "ADDRESSABILITY_FAILURE"
    )
    assert (
        _classify_d02(
            gated_mix_ok=True,
            n_true_o1_gated=5,
            n_bypass=5,
            o2_intact_gated=0.125,
            n_bindings=8,
        )
        == "VALUE_GENERALITY_FAILURE"
    )


def test_dr003_forbids_p_sep_and_f03() -> None:
    text = (
        repo_root()
        / "docs"
        / "resa_full"
        / "DR-2026-08-29-RESA-FULL-003_O1_Semantics_and_Addressability_Diagnosis.md"
    ).read_text(encoding="utf-8")
    assert "P_sep" in text
    assert re.search(r"does \*\*not\*\*", text)
    assert "P-F03" in text
    assert "F02_diag_qwen_injection_001" in text
