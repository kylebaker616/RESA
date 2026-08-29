from __future__ import annotations

import re
from dataclasses import replace

import pytest
import torch

from pom_resa_full.backbone.frozen_decoder import build_tiny_gpt2
from pom_resa_full.backbone.read_interfaces import (
    ADDRESS_MODE_COSINE_SOFTMAX_V1,
    ADDRESS_MODE_COSINE_TOP1_V1,
    content_addressed_mix,
    cosine_softmax_mix,
    cosine_top1_select,
    retrieve_memory,
)
from pom_resa_full.config import load_frozen_reader_config
from pom_resa_full.eval.oracle_payload import load_oracle_bindings
from pom_resa_full.eval.oracle_reader import SELECTIVE_PASS, qualify_interface
from pom_resa_full.eval.oracle_reader_r01 import (
    FREEZE_PREFERENCE,
    qualify_repair_candidate,
    select_frozen_repair,
)
from pom_resa_full.f02_repair_r01 import CANDIDATE_ORDER, run_r01
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.schema import EpisodicState


def test_dr004_seals_candidates_and_forbids_p_sep_and_f03() -> None:
    text = (
        repo_root()
        / "docs"
        / "resa_full"
        / "DR-2026-08-29-RESA-FULL-004_Deterministic_Addressability_Repair.md"
    ).read_text(encoding="utf-8")
    assert "cosine_softmax_v1" in text
    assert "cosine_top1_v1" in text
    assert "lowest slot" in text
    assert "index" in text
    assert "P_sep" in text
    assert "P-F03" in text
    assert "value_scale = 50.0" in text
    assert "execute F03" in text
    assert CANDIDATE_ORDER == ("cosine_softmax_v1", "cosine_top1_v1")
    assert FREEZE_PREFERENCE[0] == "cosine_top1_v1"


def test_repair_config_preserves_sealed_injection_path() -> None:
    sealed = load_frozen_reader_config(
        repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b.yaml"
    )
    repair = load_frozen_reader_config(
        repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b_repair01.yaml"
    )
    assert repair.oracle.value_scale == sealed.oracle.value_scale == 50.0
    assert repair.oracle.key_from == sealed.oracle.key_from
    assert repair.oracle.value_from == sealed.oracle.value_from
    assert repair.thresholds == sealed.thresholds
    assert repair.geometry == sealed.geometry
    assert repair.chassis.reader.interface == "gated_residual"
    assert repair.chassis.reader.gating == "fixed_one"
    assert repair.chassis.reader.gate == 1.0
    assert repair.chassis.reader.injection_layer == -1
    assert repair.chassis.reader.softmax_temperature == 0.1
    assert repair.chassis.reader.p_sep_enabled is False
    assert repair.chassis.reader.trainable_parameter_count == 0
    assert repair.chassis.reader.candidates == CANDIDATE_ORDER
    assert repair.chassis.reader.selected_interface in {None, "gated_residual"}
    assert repair.chassis.reader.selected_address_mode in {None, *CANDIDATE_ORDER}
    if repair.chassis.reader.selected_address_mode is not None:
        assert repair.chassis.reader.address_mode == repair.chassis.reader.selected_address_mode
    assert sealed.chassis.reader.selected_interface is None
    assert sealed.chassis.backbone.revision == repair.chassis.backbone.revision


def test_cosine_softmax_ignores_key_norm_dominance() -> None:
    query = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    keys = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [10.0, 10.0, 0.0, 0.0],
        ]
    )
    values = torch.tensor(
        [
            [3.0, 0.0, 0.0, 0.0],
            [0.0, 7.0, 0.0, 0.0],
        ]
    )
    occupancy = torch.tensor([1.0, 1.0])
    episodic = EpisodicState(
        keys=keys, values=values, occupancy=occupancy, strength=occupancy.clone()
    )
    raw, raw_alpha, _ = content_addressed_mix(query, episodic, temperature=0.1)
    cos, cos_alpha, _ = cosine_softmax_mix(query, episodic, temperature=0.1)
    assert int(raw_alpha[0].argmax().item()) == 1
    assert int(cos_alpha[0].argmax().item()) == 0
    assert float(raw[0, 1].item()) == pytest.approx(7.0)
    assert float(cos[0, 0].item()) > float(cos[0, 1].item())


def test_cosine_top1_tie_uses_lowest_index() -> None:
    query = torch.tensor([[1.0, 0.0]])
    keys = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    values = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    occupancy = torch.ones(3)
    episodic = EpisodicState(
        keys=keys, values=values, occupancy=occupancy, strength=occupancy.clone()
    )
    retrieved, alpha, occupied = cosine_top1_select(query, episodic)
    assert occupied == [0, 1, 2]
    assert int(alpha[0].argmax().item()) == 0
    assert torch.equal(retrieved[0], values[0])
    via_dispatch, _, _ = retrieve_memory(
        query, episodic, temperature=0.1, address_mode=ADDRESS_MODE_COSINE_TOP1_V1
    )
    assert torch.equal(via_dispatch[0], values[0])


def test_historical_qualify_interface_still_uses_raw_dot_default() -> None:
    frozen = load_frozen_reader_config(repo_root() / "configs" / "resa_full" / "frozen_reader.yaml")
    assert frozen.chassis.reader.address_mode == "raw_dot_softmax"
    decoder = build_tiny_gpt2(frozen.chassis.backbone)
    bindings = load_oracle_bindings(frozen.oracle)
    report = qualify_interface(frozen, decoder, bindings, "gated_residual")
    assert report["classification"] == SELECTIVE_PASS


def test_versioned_qualifier_true_single_o1_tiny_gpt2() -> None:
    frozen = load_frozen_reader_config(repo_root() / "configs" / "resa_full" / "frozen_reader.yaml")
    decoder = build_tiny_gpt2(frozen.chassis.backbone)
    bindings = load_oracle_bindings(frozen.oracle)
    for mode in (ADDRESS_MODE_COSINE_SOFTMAX_V1, ADDRESS_MODE_COSINE_TOP1_V1):
        report = qualify_repair_candidate(frozen, decoder, bindings, mode)
        assert report["o1"]["n_pass"] == 8
        assert report["o1"]["mix_identity_all_ok"] is True
        assert report["o1"]["passed"] is True
        assert report["intact_accuracy"] == 1.0
        assert report["classification"] == SELECTIVE_PASS
        assert report["trainable_parameter_count"] == 0
        assert report["key_norm_dominance"]["key_norm_dominance_disappears"] is True


def test_freeze_preference_selects_top1_when_both_pass() -> None:
    results = [
        {"candidate": "cosine_softmax_v1", "classification": SELECTIVE_PASS},
        {"candidate": "cosine_top1_v1", "classification": SELECTIVE_PASS},
    ]
    assert select_frozen_repair(results) == "cosine_top1_v1"
    only_a = [
        {"candidate": "cosine_softmax_v1", "classification": SELECTIVE_PASS},
        {"candidate": "cosine_top1_v1", "classification": "NONSELECTIVE_USE"},
    ]
    assert select_frozen_repair(only_a) == "cosine_softmax_v1"
    assert select_frozen_repair([]) is None


def test_r01_refuses_protected_dirs_and_sealed_config() -> None:
    cfg = repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b_repair01.yaml"
    sealed = repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b.yaml"
    for name in (
        "F02",
        "F02_qwen06b",
        "F02_diag_qwen_injection_001",
        "F02_diag_qwen_addressability_002",
    ):
        with pytest.raises(RuntimeError, match="must not overwrite"):
            run_r01(config_path=cfg, out_dir=artifacts_dir() / name, persist_ledger=False)
    with pytest.raises(RuntimeError, match="must not modify the historical sealed"):
        run_r01(
            config_path=sealed,
            out_dir=artifacts_dir() / "F02_repair_addressability_001",
            persist_ledger=False,
        )


def test_replace_keeps_historical_reader_fields() -> None:
    frozen = load_frozen_reader_config(repo_root() / "configs" / "resa_full" / "frozen_reader.yaml")
    updated = replace(frozen.chassis.reader, interface="gated_residual")
    assert updated.address_mode == "raw_dot_softmax"
    assert updated.l2_eps == 1.0e-12
    assert re.match(r"raw_dot_softmax", updated.address_mode)
