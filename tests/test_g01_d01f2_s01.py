from __future__ import annotations

import json

import torch

from pom_resa_full.config import load_g01_d01f2_s01_config, load_phase_s_config
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import GOVERNING_SEED_OFFSET as C01_GOV
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import GOVERNING_SEED_OFFSET as E01_GOV
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import GOVERNING_SEED_OFFSET as R01_OFFSET
from pom_resa_full.fixtures.g01_d01f2_s01_holdout import (
    GOVERNING_SEED_OFFSET,
    S01_HOLDOUT_NAMESPACE,
    TRAINING_DEV_OFFSET,
    VARIANT_SEED_OFFSET,
    assert_offset_collision_free,
    assign_context_tokens,
    freeze_generator_registration,
    iter_s01_dev_episodes,
    iter_s01_holdout_episodes,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2_c01 import CLASS_A as C01_CLASS_A
from pom_resa_full.g01_d01f2_e01 import CLASS_A as E01_CLASS_A
from pom_resa_full.g01_d01f2_e01 import inherited_compact_bytes
from pom_resa_full.g01_d01f2_r01 import CLASS_A as R01_CLASS_A
from pom_resa_full.g01_d01f2_s01 import (
    ALLOWED_CLASSES,
    C01_EVIDENCE_COMMIT,
    CAPABILITY_LABEL,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    EXPECTED_C01_CPSI_SHA256,
    REQUIRED_ARTIFACTS,
    S_HIDDEN_DIM,
    S_LOGICAL_BYTES,
    WORK_PACKAGE,
    assert_firewalls,
    assert_s01_provenance,
    audit_s_carrier,
    classify_s01,
    compact_es_bytes,
    discover_c01_report_commit,
    freeze_pass_thresholds,
    freeze_training_policy,
)
from pom_resa_full.memory.context_state import GatedDeltaNet2, GDN2ContextState
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES, prospective_tensor_bytes
from pom_resa_full.paths import repo_root
from pom_resa_full.state.schema import (
    ALLOWED_S_TENSORS,
    IntegratedMemoryState,
    empty_context,
    empty_episodic,
)
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def test_provenance_discovers_c01_report() -> None:
    pin = assert_s01_provenance()
    assert pin["c01_evidence_commit"] == C01_EVIDENCE_COMMIT
    assert pin["c01_report_commit"] == discover_c01_report_commit()
    assert pin["c01_report_commit"]
    assert pin["c01_report_commit"] != C01_EVIDENCE_COMMIT


def test_firewalls_remain_closed() -> None:
    assert_firewalls()
    assert G01_PROMOTED_OFFSET == 61000
    assert MT3_PROMOTED_NAMESPACE_START == 63000
    assert f12_complete_release_freeze_allowed() is False
    assert_promoted_61000_untouched()


def test_holdout_offsets_are_collision_free_and_disjoint() -> None:
    for offset in (GOVERNING_SEED_OFFSET, VARIANT_SEED_OFFSET, TRAINING_DEV_OFFSET):
        assert_offset_collision_free(offset)
        assert offset != R01_OFFSET
        assert offset != E01_GOV
        assert offset != C01_GOV
    frozen = freeze_generator_registration()
    assert frozen["holdout_namespace"] == S01_HOLDOUT_NAMESPACE
    assert frozen["governing_seed_offset"] == 67_000
    assert frozen["training_dev_offset"] == 67_200
    assert frozen["does_not_use_as_governing_s_evidence"]["61000"] is True
    assert frozen["does_not_use_as_governing_s_evidence"]["c01_66000"] is True
    assert frozen["does_not_use_as_governing_s_evidence"]["historical_f05_heldout"] is True
    assert frozen["copied_historical_f05_token_ids"] is False


def test_context_assignment_is_disjoint_and_shares_probe() -> None:
    train = list(range(100, 140))
    hold = list(range(200, 240))
    assignment = assign_context_tokens(train_pool=train, hold_pool=hold)
    assert assignment["schema_a_marker"] != assignment["schema_b_marker"]
    assert assignment["copied_historical_f05_token_ids"] is False
    train_set = set(assignment["train_fillers"][0]) | set(assignment["train_fillers"][1])
    hold_set = set(assignment["holdout_fillers"][0]) | set(assignment["holdout_fillers"][1])
    assert not (train_set & hold_set)
    dev = iter_s01_dev_episodes(assignment, seed=0)
    hold_eps = iter_s01_holdout_episodes(assignment)
    assert {ep.probe_token for ep in dev} == {assignment["ambiguous_probe_token"]}
    assert {ep.probe_token for ep in hold_eps} == {assignment["ambiguous_probe_token"]}
    assert {ep.variant for ep in hold_eps} == {"plain", "distractor", "delayed"}


def test_classification_tree_frozen() -> None:
    assert ALLOWED_CLASSES == (CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F)
    base = {
        "hidden_carrier": False,
        "native_4096": False,
        "compact_ok": True,
        "s_contract_ok": True,
        "readout_ok": True,
        "donor_ok": True,
        "empty_e_ok": True,
        "basic_e_ok": True,
        "restore_ok": True,
    }
    assert classify_s01(**base) == CLASS_A
    assert classify_s01(**{**base, "readout_ok": False}) == CLASS_B
    assert classify_s01(**{**base, "donor_ok": False}) == CLASS_C
    assert classify_s01(**{**base, "hidden_carrier": True}) == CLASS_F
    assert classify_s01(**{**base, "restore_ok": False}) == CLASS_E
    assert classify_s01(**{**base, "basic_e_ok": False}) == CLASS_D


def test_training_and_gates_frozen_before_results() -> None:
    policy = freeze_training_policy()
    assert policy["frozen_before_inspection"] is True
    assert policy["s_lr"] == 0.003
    assert policy["n_epochs"] == 20
    assert policy["tbptt_horizon"] == 1
    assert policy["learned_cpsi_parameter_utility"] == "NOT_EARNED"
    assert policy["broad_phi_search_repeated"] is False
    gates = freeze_pass_thresholds()
    assert gates["squal_readout_min_accuracy"] == 0.875
    assert gates["squal_donor_min_accuracy"] == 0.875
    assert gates["squal_sham_max_accuracy"] == 0.625
    assert gates["geometry_warning_is_not_failure"] is True
    assert gates["s_hidden_dim"] == 32


def test_compact_es_bytes_are_131584() -> None:
    prospective = prospective_tensor_bytes(
        n_slots=32,
        key_dim=1024,
        value_dim=1024,
        s_dim=32,
        kv_dtype=torch.bfloat16,
        context_dim=0,
    )
    assert prospective["E_total"] == 131456
    assert prospective["S.hidden"] == S_LOGICAL_BYTES
    assert prospective["E_total"] + prospective["S.hidden"] == 131584
    assert prospective["E_total"] + prospective["S.hidden"] <= HARD_CEILING_BYTES
    e = empty_episodic(
        n_slots=32,
        key_dim=1024,
        value_dim=1024,
        dtype=torch.float32,
        kv_dtype=torch.bfloat16,
    )
    s = empty_context(hidden_dim=32, dtype=torch.float32)
    state = IntegratedMemoryState(E=e, S=s, work_package=WORK_PACKAGE)
    assert inherited_compact_bytes(state) == 131456
    assert compact_es_bytes(state) == 131584
    assert s.hidden.dtype == torch.float32
    assert int(s.hidden.numel()) == S_HIDDEN_DIM


def test_s01_yaml_is_s_on_gate_off() -> None:
    cfg = load_g01_d01f2_s01_config(
        repo_root() / "configs" / "resa_full" / "g01" / "qwen3_8b_s01.yaml"
    )
    assert cfg.chassis.work_package == WORK_PACKAGE
    assert cfg.chassis.flags.enable_E is True
    assert cfg.chassis.flags.enable_Cpsi is True
    assert cfg.chassis.flags.enable_S is True
    assert cfg.chassis.flags.enable_context_gate is False
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.flags.freeze_E_writes is True
    assert cfg.chassis.context.hidden_dim == 32
    assert cfg.s_operator.kind == "gdn2"
    assert cfg.s_operator.write_init_bias == 1.0
    assert cfg.training.s_lr == 0.003
    assert cfg.training.n_epochs == 20
    assert cfg.thresholds.squal_readout_min_accuracy == 0.875
    assert cfg.chassis.reader.p_sep_enabled is False
    f05 = load_phase_s_config(repo_root() / "configs" / "resa_full" / "phase_s.yaml")
    assert f05.chassis.work_package == "F05"


def test_gdn2_4096_adapter_does_not_enlarge_s() -> None:
    module = GDN2ContextState(input_dim=4096, state_dim=32, write_init_bias=1.0)
    audit = audit_s_carrier(module)
    assert audit["contract_ok"] is True
    assert audit["s_hidden_dim"] == 32
    assert audit["phi_input_dim"] == 4096
    assert audit["adapter_does_not_enlarge_s"] is True
    assert audit["no_hidden_recurrent_buffer"] is True
    assert list(ALLOWED_S_TENSORS) == ["hidden"]
    probe = GatedDeltaNet2(4096, 32)
    assert list(probe.named_buffers()) == []
    s0 = torch.zeros(32)
    h = torch.randn(4096)
    s1 = module.recurrence(h, s0)
    assert s1.shape == (32,)
    assert s1.dtype == torch.float32


def test_required_artifacts_stage_and_pins() -> None:
    assert WORK_PACKAGE == "G01-D01F2-S01"
    assert "s_readout.csv" in REQUIRED_ARTIFACTS
    assert "s_donor_swap.csv" in REQUIRED_ARTIFACTS
    assert "s_off_comparator.json" in REQUIRED_ARTIFACTS
    assert len(REQUIRED_ARTIFACTS) == 20
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
    assert EXPECTED_C01_CPSI_SHA256.startswith("a2018bc5")
    assert R01_CLASS_A == "8B_READER_SELECTIVE_PASS_ALT_B"
    assert E01_CLASS_A == "8B_E_WRITER_PORTABILITY_PASS"
    assert C01_CLASS_A == "8B_CPSI_REVISION_PORTABILITY_PASS"
    assert CAPABILITY_LABEL == "contextual_state_discrimination_and_donor_sensitive_causal_use"


def test_c01_classification_file_still_sealed() -> None:
    path = (
        repo_root()
        / "artifacts"
        / "resa_full"
        / "G01_D01F2_C01_8B_Cpsi"
        / "scientific_classification.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["primary"] == C01_CLASS_A
    assert payload["learned_cpsi_parameter_utility"] == "NOT_EARNED"
