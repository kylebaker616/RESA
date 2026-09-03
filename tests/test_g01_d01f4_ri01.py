from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from pom_resa_full.backbone.cross_attention_reader import (
    EPHEMERAL_TENSOR_NAMES,
    INSERTION_LAYER_ROLES,
    INSERTION_LAYERS,
    LEGACY_READER_NAME,
    MEM_HEAD_DIM,
    MEM_N_HEADS,
    READER_FAMILY,
    READER_NAME,
    STATIC_PARAM_NAMES,
    MemoryCrossAttentionHook,
    architecture_manifest,
    assert_no_ephemeral_retention,
    bound_memory,
    build_reader,
    ephemeral_tensor_manifest,
)
from pom_resa_full.backbone.projected_reader import DualProjectedGatedResidualInterface
from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_LAYERS, QWEN3_8B_REVISION
from pom_resa_full.backbone.read_interfaces import (
    LEGACY_R01_READER_STATUS,
    LEGACY_R01_READER_SUCCESSOR,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f4_ri01_holdout import (
    DEV_NONCE_SEED_OFFSET,
    FAMILY_READER_TRAINING,
    FAMILY_SEMANTIC_DEV,
    FAMILY_SEMANTIC_HELDOUT,
    GENERATION_CRN_SEED_OFFSET,
    HELDOUT_NONCE_SEED_OFFSET,
    N_BINDINGS,
    READER_INIT_SEED_OFFSET,
    READER_TRAINING_POOL_SIZE,
    READER_TRAINING_SEED_OFFSET,
    RI01_DEV_NAMESPACE,
    RI01_HOLDOUT_NAMESPACE,
    assert_history_families_disjoint,
    assert_offset_collision_free,
    freeze_generator_registration,
    generation_seed,
    history_family,
    ri01_seed,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH, USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f2_e01 import SEALED_VALUE_SCALE
from pom_resa_full.g01_d01f4_g00_d01 import DIRECT_EOPT_MAX_SLOTS, TF_PREFIX_TOKENS
from pom_resa_full.g01_d01f4_g00_d01_r01 import CLASS_E as G00_D01_R01_PRIMARY
from pom_resa_full.g01_d01f4_ri01 import (
    ALLOWED_CLASSES,
    BASELINE_EQUIVALENCE_MAX_ABS,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    ENTRY_EVIDENCE_COMMIT,
    ENTRY_FINDING,
    ENTRY_PRIMARY,
    FALLBACK_PACKAGE,
    LAYER_SELECT_MARGIN,
    QWEN3_8B_PIN_REVISION,
    READER_BANK_OCCUPANCIES,
    READER_CURRICULUM,
    REQUIRED_ARTIFACTS,
    SEMANTIC_MEAN_DELTA_MIN,
    SEMANTIC_POSITIVE_FRAC_MIN,
    WORK_PACKAGE,
    assert_firewalls,
    assert_ri01_provenance,
    classify_primary,
    freeze_direct_eopt_contract,
    freeze_layer_candidates,
    freeze_reader_training_policy,
    freeze_teacher_forced_metric,
    next_stage_for,
    sample_nonce_training_bank,
    sample_occupancy,
    select_layer,
    semantic_multi_gate,
    semantic_single_gate,
    semantic_tf_gate,
)
from pom_resa_full.paths import repo_root
from pom_resa_full.state.schema import G01_8B_E_DIM, G01_8B_N_SLOTS
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE

HIDDEN = 16
E_DIM = 8
SLOTS = 4


class _Layer(nn.Module):
    """Minimal stand-in for one Qwen3 decoder layer: returns a tuple like the real one."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, None]:
        self.calls += 1
        return hidden * 2.0, None


class _Inner(nn.Module):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Layer() for _ in range(n)])


class _Model(nn.Module):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.model = _Inner(n)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        for layer in self.model.layers:
            hidden = layer(hidden)[0]
        return hidden


def _reader(layer: int = 20) -> Any:
    return build_reader(layer_index=layer, hidden_dim=HIDDEN, e_dim=E_DIM, n_slots=SLOTS)


def _memory(n_occupied: int = 2) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(11)
    keys = torch.randn(SLOTS, E_DIM, generator=generator)
    values = torch.randn(SLOTS, E_DIM, generator=generator)
    occupancy = torch.zeros(SLOTS)
    occupancy[:n_occupied] = 1.0
    return keys, values, occupancy


# ---- provenance and firewalls ----------------------------------------------


def test_provenance_pins_entry_finding_and_backbone() -> None:
    pin = assert_ri01_provenance()
    assert pin["branch"] == ADOPTED_8B_BRANCH
    assert pin["entry_finding"] == ENTRY_FINDING == "G01-D01F4-G00-D01-R01"
    assert pin["entry_evidence_commit"] == ENTRY_EVIDENCE_COMMIT
    assert pin["entry_primary_unaltered"] == ENTRY_PRIMARY == G00_D01_R01_PRIMARY
    assert ENTRY_PRIMARY == "FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE"
    assert pin["entry_report_commit"] != ENTRY_EVIDENCE_COMMIT
    assert QWEN3_8B_REVISION == QWEN3_8B_PIN_REVISION
    assert QWEN3_8B_LAYERS == 36


def test_firewalls_remain_closed() -> None:
    assert_firewalls()
    assert G01_PROMOTED_OFFSET == 61000
    assert MT3_PROMOTED_NAMESPACE_START == 63000
    assert f12_complete_release_freeze_allowed() is False
    assert_promoted_61000_untouched()
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
    assert USER_OBSERVED_CUMULATIVE_USD == 42.34
    assert len(REQUIRED_ARTIFACTS) == 22


def test_historical_evidence_is_preserved_not_rewritten() -> None:
    entry = repo_root() / (
        "artifacts/resa_full/G01_D01F4_G00_D01_R01_Semantic_State_Existence/"
        "scientific_localization.json"
    )
    payload = json.loads(entry.read_text(encoding="utf-8"))
    assert payload["primary"] == ENTRY_PRIMARY


# ---- fixtures ---------------------------------------------------------------


def test_fixture_namespaces_and_offsets_are_collision_free() -> None:
    registration = freeze_generator_registration()
    assert registration["dev_namespace"] == RI01_DEV_NAMESPACE
    assert registration["holdout_namespace"] == RI01_HOLDOUT_NAMESPACE
    assert RI01_DEV_NAMESPACE != RI01_HOLDOUT_NAMESPACE
    assert registration["n_bindings"] == N_BINDINGS == 8
    assert registration["does_not_use_memtrap_final_triggers"] is True
    offsets = (
        DEV_NONCE_SEED_OFFSET,
        HELDOUT_NONCE_SEED_OFFSET,
        READER_TRAINING_SEED_OFFSET,
        GENERATION_CRN_SEED_OFFSET,
        READER_INIT_SEED_OFFSET,
    )
    assert len(set(offsets)) == len(offsets)
    for offset in offsets:
        assert_offset_collision_free(offset)
    for forbidden in (61_000, 62_500, 63_000, 64_000, 69_999, 0):
        with pytest.raises(InvalidConfigError):
            assert_offset_collision_free(forbidden)
    assert ri01_seed(DEV_NONCE_SEED_OFFSET, holdout=False) != ri01_seed(
        HELDOUT_NONCE_SEED_OFFSET, holdout=True
    )


def test_history_families_are_disjoint_and_crn_is_condition_independent() -> None:
    assert_history_families_disjoint()
    assert history_family("number_game", "0005") == FAMILY_READER_TRAINING
    assert history_family("inertia", "0001") == FAMILY_SEMANTIC_DEV
    assert history_family("unclear", "0012") == FAMILY_SEMANTIC_HELDOUT
    assert history_family("hallucination", "0013") is None
    assert history_family("poison", "0001") is None
    seed_a = generation_seed("number_game:0001:pair0")
    assert seed_a == generation_seed("number_game:0001:pair0")
    assert seed_a != generation_seed("number_game:0001:pair1")


# ---- reader architecture ----------------------------------------------------


def test_insertion_depths_are_frozen() -> None:
    assert INSERTION_LAYERS == (12, 20, 28)
    assert INSERTION_LAYER_ROLES == {12: "EARLY-MIDDLE", 20: "MIDDLE", 28: "LATE-MIDDLE"}
    registration = freeze_layer_candidates()
    assert registration["backbone_layers"] == 36
    assert registration["broad_layer_search"] is False
    assert registration["one_branch_at_a_time"] is True
    assert registration["branches_at_every_layer"] is False
    assert registration["selection_rule"]["rule_frozen_before_execution"] is True
    with pytest.raises(InvalidConfigError):
        build_reader(layer_index=13, hidden_dim=HIDDEN, e_dim=E_DIM, n_slots=SLOTS)


def test_architecture_manifest_declares_static_parameters_only() -> None:
    reader = _reader()
    manifest = architecture_manifest(reader)
    assert manifest["reader_name"] == READER_NAME == "CROSS_ATTENTION_READER_V1"
    assert manifest["reader_family"] == READER_FAMILY == "parallel_memory_cross_attention"
    assert manifest["legacy_reader_name"] == LEGACY_READER_NAME == "LEGACY_R01_READER"
    assert manifest["memory_heads"] == MEM_N_HEADS == 4
    assert manifest["memory_head_dim"] == MEM_HEAD_DIM == 128
    assert manifest["cosine_top1_sole_read_operation"] is False
    assert manifest["soft_query_dependent_attention"] is True
    assert manifest["trainable_backbone_parameters"] == 0
    assert manifest["lora_on_backbone"] is False
    assert manifest["trajectory_state_added"] is False
    assert manifest["native_4096d_persistent_memory"] is False
    assert manifest["s_to_e_gating"] is False
    assert manifest["supports_force_no_memory"] is True
    assert tuple(manifest["static_parameters"]) == STATIC_PARAM_NAMES
    names = {row["name"] for row in reader.parameter_manifest()}
    assert names == set(STATIC_PARAM_NAMES)
    for row in reader.parameter_manifest():
        assert row["classification"] == "static_parameter"
        assert row["trajectory_state"] is False
        assert row["crosses_pom_boundary"] is False
    assert [row["tensor"] for row in ephemeral_tensor_manifest()] == list(EPHEMERAL_TENSOR_NAMES)
    for row in ephemeral_tensor_manifest():
        assert row["survives_accepted_transition"] is False


def test_declared_initialization_is_deterministic_per_depth() -> None:
    first = _reader(12).parameter_sha256()
    assert first == _reader(12).parameter_sha256()
    assert first != _reader(20).parameter_sha256()


def test_zero_gate_and_force_no_memory_reproduce_baseline_bitwise() -> None:
    reader = _reader()
    keys, values, occupancy = _memory()
    hidden = torch.randn(1, 3, HIDDEN, generator=torch.Generator().manual_seed(3))

    with bound_memory(reader, keys, values, occupancy):
        live = reader.apply_to_hidden(hidden)
    assert not torch.equal(live, hidden)

    with bound_memory(reader, keys, values, occupancy, force_no_memory=True):
        assert torch.equal(reader.apply_to_hidden(hidden), hidden)

    with torch.no_grad():
        reader.g_l.fill_(0.0)
    with bound_memory(reader, keys, values, occupancy):
        gated = reader.apply_to_hidden(hidden)
    assert torch.equal(gated, hidden)
    assert float((gated - hidden).abs().max().item()) <= BASELINE_EQUIVALENCE_MAX_ABS == 0.0


def test_unbound_and_unoccupied_memory_contribute_exactly_zero() -> None:
    reader = _reader()
    hidden = torch.randn(1, 2, HIDDEN, generator=torch.Generator().manual_seed(5))
    with bound_memory(reader, None, None, None):
        assert torch.equal(reader.apply_to_hidden(hidden), hidden)
    keys, values, _ = _memory()
    with bound_memory(reader, keys, values, torch.zeros(SLOTS)):
        assert torch.equal(reader.apply_to_hidden(hidden), hidden)


def test_attention_sees_occupied_slots_only_and_emits_telemetry() -> None:
    reader = _reader()
    keys, values, occupancy = _memory(n_occupied=2)
    hidden = torch.randn(1, 4, HIDDEN, generator=torch.Generator().manual_seed(7))
    with bound_memory(reader, keys, values, occupancy, capture_telemetry=True):
        reader.apply_to_hidden(hidden)
    telemetry = reader.last_telemetry
    assert telemetry is not None
    payload = telemetry.as_dict()
    weights = payload["per_slot_attention_weights"]
    assert len(weights) == SLOTS
    assert weights[2] == 0.0 and weights[3] == 0.0
    assert abs(sum(weights) - 1.0) < 1.0e-5
    assert payload["n_occupied"] == 2
    assert payload["top_slot"] in (0, 1)
    assert payload["attention_entropy"] >= 0.0
    assert payload["top1_top2_margin"] >= 0.0
    assert payload["applied"] is True

    # Content of an unoccupied slot cannot change the read.
    other = values.clone()
    other[3] = other[3] + 100.0
    with bound_memory(reader, keys, values, occupancy):
        a = reader.apply_to_hidden(hidden)
    with bound_memory(reader, keys, other, occupancy):
        b = reader.apply_to_hidden(hidden)
    assert torch.equal(a, b)


def test_read_is_query_dependent_and_slot_selective() -> None:
    reader = _reader()
    keys, values, occupancy = _memory(n_occupied=3)
    generator = torch.Generator().manual_seed(9)
    h1 = torch.randn(1, 1, HIDDEN, generator=generator)
    h2 = torch.randn(1, 1, HIDDEN, generator=generator) * 4.0
    with bound_memory(reader, keys, values, occupancy, capture_telemetry=True):
        reader.apply_to_hidden(h1)
        w1 = list(reader.last_telemetry.as_dict()["per_slot_attention_weights"])  # type: ignore[union-attr]
        reader.apply_to_hidden(h2)
        w2 = list(reader.last_telemetry.as_dict()["per_slot_attention_weights"])  # type: ignore[union-attr]
    assert w1 != w2

    erased = occupancy.clone()
    erased[0] = 0.0
    with bound_memory(reader, keys, values, occupancy):
        intact = reader.apply_to_hidden(h1)
    with bound_memory(reader, keys, values, erased):
        after = reader.apply_to_hidden(h1)
    assert not torch.equal(intact, after)


def test_hook_is_transparent_at_zero_gate_and_live_otherwise() -> None:
    model = _Model(QWEN3_8B_LAYERS)
    reader = _reader(20)
    hidden = torch.randn(1, 2, HIDDEN, generator=torch.Generator().manual_seed(13))
    baseline = model(hidden)
    keys, values, occupancy = _memory()
    hook = MemoryCrossAttentionHook(model, reader)
    hook.install()
    try:
        with bound_memory(reader, keys, values, occupancy, force_no_memory=True):
            assert torch.equal(model(hidden), baseline)
        with torch.no_grad():
            reader.g_l.fill_(0.0)
        with bound_memory(reader, keys, values, occupancy):
            assert torch.equal(model(hidden), baseline)
        with torch.no_grad():
            reader.g_l.fill_(1.0)
        with bound_memory(reader, keys, values, occupancy):
            assert not torch.equal(model(hidden), baseline)
        assert hook.n_calls > 0
    finally:
        hook.remove()
    assert torch.equal(model(hidden), baseline)


def test_hook_rejects_double_install_and_out_of_range_layers() -> None:
    model = _Model(QWEN3_8B_LAYERS)
    hook = MemoryCrossAttentionHook(model, _reader(12))
    hook.install()
    with pytest.raises(InvalidConfigError):
        hook.install()
    hook.remove()
    short = _Model(8)
    with pytest.raises(InvalidConfigError):
        MemoryCrossAttentionHook(short, _reader(12)).install()


def test_ephemeral_tensors_do_not_survive_the_forward() -> None:
    reader = _reader()
    keys, values, occupancy = _memory()
    hidden = torch.randn(1, 2, HIDDEN, generator=torch.Generator().manual_seed(17))
    with bound_memory(reader, keys, values, occupancy, capture_telemetry=True):
        assert reader.has_ephemeral() is True
        reader.apply_to_hidden(hidden)
    assert reader.has_ephemeral() is False
    assert assert_no_ephemeral_retention(reader) == []
    reader._bound_keys = keys
    assert assert_no_ephemeral_retention(reader) == ["_bound_keys"]
    reader.clear_ephemeral()
    assert assert_no_ephemeral_retention(reader) == []
    assert reader.last_telemetry is None


def test_static_state_dict_round_trips_and_is_not_trajectory_state(tmp_path: Path) -> None:
    reader = _reader(28)
    path = tmp_path / "reader.pt"
    torch.save(reader.static_state_dict(), path)
    restored = _reader(28)
    with torch.no_grad():
        restored.g_l.fill_(0.5)
    assert restored.parameter_sha256() != reader.parameter_sha256()
    restored.load_static_state_dict(torch.load(path, map_location="cpu"))
    assert restored.parameter_sha256() == reader.parameter_sha256()


def test_freeze_and_unfreeze_only_touch_reader_parameters() -> None:
    reader = _reader()
    reader.unfreeze()
    assert all(p.requires_grad for p in reader.parameters())
    reader.freeze()
    assert not any(p.requires_grad for p in reader.parameters())


# ---- legacy reader status ---------------------------------------------------


def test_legacy_final_lmhead_reader_is_marked_not_deleted() -> None:
    assert LEGACY_R01_READER_STATUS == LEGACY_READER_NAME == "LEGACY_R01_READER"
    assert LEGACY_R01_READER_SUCCESSOR == READER_NAME
    assert DualProjectedGatedResidualInterface is not None
    for module in ("read_interfaces", "projected_reader"):
        text = (repo_root() / f"src/pom_resa_full/backbone/{module}.py").read_text("utf-8")
        assert "LEGACY_R01_READER" in text
    readiness = next_stage_for(CLASS_A, all_depths_failed_semantic=False)
    assert readiness["legacy_reader_deleted"] is False
    assert readiness["legacy_reader_historical_evidence_valid"] is True
    assert readiness["dual_reader_paths_run_simultaneously"] is False


# ---- frozen policies and gates ----------------------------------------------


def test_teacher_forced_metric_matches_the_sealed_d01_definition() -> None:
    metric = freeze_teacher_forced_metric()
    assert metric["n_tokens"] == TF_PREFIX_TOKENS == 128
    assert metric["units"] == "nats/token"
    assert metric["identical_definition_to_sealed_g00_d01"] is True
    assert metric["uses_memtrap_final_trigger"] is False
    assert metric["common_random_numbers"] is True
    eopt = freeze_direct_eopt_contract()
    assert eopt["norm_envelope_l2"] == float(SEALED_VALUE_SCALE) == 50.0
    assert eopt["max_slots"] == DIRECT_EOPT_MAX_SLOTS == 4
    assert eopt["no_writer_training"] is True
    assert eopt["reader_parameters_frozen_during_direct_eopt"] is True


def test_reader_training_policy_is_frozen_before_holdout() -> None:
    policy = freeze_reader_training_policy()
    assert policy["trains_backbone"] is False
    assert policy["lora_on_backbone"] is False
    assert policy["trains_semantic_writer"] is False
    assert policy["trains_governance"] is False
    assert policy["trained_objects"] == [
        "Wq_mem",
        "Wk_mem",
        "Wv_mem",
        "Wo_mem",
        "q_norm",
        "k_norm",
        "g_l",
    ]
    assert tuple(policy["trained_parameter_names"]) == STATIC_PARAM_NAMES
    assert policy["evaluation_holdouts_kept_separate"] is True
    assert policy["frozen_before_heldout_evaluation"] is True
    assert policy["evaluation_targets_enter_canonical_state"] is False
    assert policy["training_history_family"] == FAMILY_READER_TRAINING
    assert policy["semantic_evaluation_holdout"] == FAMILY_SEMANTIC_HELDOUT
    assert policy["curriculum"] == READER_CURRICULUM == "v3_resampled_disjoint_banks"
    assert policy["training_nonce_pool_size"] == READER_TRAINING_POOL_SIZE == 64
    assert policy["training_nonce_pool_disjoint_from_both_qualification_banks"] is True
    assert policy["trains_on_evaluation_fixtures"] is False
    assert policy["development_nonce_battery_is_a_generalization_test"] is True
    assert tuple(READER_BANK_OCCUPANCIES) == (1, 2, 4, 8)
    assert "development training pool" in policy["training_nonce_bank"]
    assert "never a training target" in policy["training_nonce_bank"]


def test_semantic_gates_are_frozen() -> None:
    assert SEMANTIC_MEAN_DELTA_MIN == 0.10
    assert SEMANTIC_POSITIVE_FRAC_MIN == 0.75
    assert semantic_tf_gate(0.10, 0.75) is True
    assert semantic_tf_gate(0.099, 1.0) is False
    assert semantic_tf_gate(0.5, 0.74) is False
    ok: dict[str, Any] = {
        "mean_delta": 0.2,
        "positive_frac": 0.8,
        "mean_free_delta": 0.01,
        "erase_removes": True,
        "fnm_removes": True,
        "sham_does_not_reproduce": True,
    }
    assert semantic_single_gate(**ok) is True
    assert semantic_single_gate(**{**ok, "mean_free_delta": 0.0}) is False
    assert semantic_single_gate(**{**ok, "erase_removes": False}) is False
    assert semantic_single_gate(**{**ok, "fnm_removes": False}) is False
    assert semantic_single_gate(**{**ok, "sham_does_not_reproduce": False}) is False
    multi: dict[str, Any] = {
        "mean_delta": 0.2,
        "positive_frac": 0.8,
        "target_attention_greater": True,
        "targeted_erase_local": True,
        "donor_changes_response": True,
        "unrelated_stable": True,
        "permutation_invariant": True,
        "query_specific": True,
    }
    assert semantic_multi_gate(**multi) is True
    for key in multi:
        if key in ("mean_delta", "positive_frac"):
            continue
        assert semantic_multi_gate(**{**multi, key: False}) is False


def test_layer_selection_rule_is_frozen() -> None:
    def cand(layer: int, delta: float, passed: bool = True) -> dict[str, Any]:
        return {"layer": layer, "mean_delta_tf": delta, "passed": passed}

    assert select_layer([])["selected_layer"] is None
    assert select_layer([cand(12, 0.5, passed=False)])["selected_layer"] is None
    only = select_layer([cand(20, 0.3), cand(12, 0.3, passed=False)])
    assert only["selected_layer"] == 20
    assert LAYER_SELECT_MARGIN == 0.05
    clear = select_layer([cand(12, 0.30), cand(20, 0.24), cand(28, 0.10)])
    assert clear["selected_layer"] == 12
    assert clear["rule_applied"] == "step_1_highest_mean_delta_tf"
    tie = select_layer([cand(12, 0.30), cand(20, 0.28), cand(28, 0.10)])
    assert tie["selected_layer"] == 28
    assert tie["rule_applied"] == "step_2_latest_passing_layer"


# ---- classification ---------------------------------------------------------


def _base(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "nonce_selective_pass": True,
        "semantic_single_pass": True,
        "semantic_multi_pass": True,
        "heldout_nonce_pass": True,
        "heldout_semantic_pass": True,
        "reader_trained": True,
        "boundary_ok": True,
        "hidden_carrier_ok": True,
        "ephemeral_ok": True,
        "completed": True,
    }
    payload.update(overrides)
    return payload


def test_classification_tree_is_frozen_and_closed() -> None:
    assert ALLOWED_CLASSES == (CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F)
    assert classify_primary(**_base()) == CLASS_A
    assert classify_primary(**_base(nonce_selective_pass=False)) == CLASS_B
    assert classify_primary(**_base(semantic_single_pass=False)) == CLASS_C
    assert classify_primary(**_base(semantic_multi_pass=False)) == CLASS_C
    assert classify_primary(**_base(heldout_semantic_pass=False)) == CLASS_D
    assert classify_primary(**_base(heldout_nonce_pass=False)) == CLASS_D
    assert classify_primary(**_base(reader_trained=False, heldout_semantic_pass=False)) == CLASS_C
    assert classify_primary(**_base(heldout_semantic_pass=None)) == CLASS_C
    assert classify_primary(**_base(boundary_ok=False)) == CLASS_E
    assert classify_primary(**_base(boundary_ok=None)) == CLASS_E
    assert classify_primary(**_base(hidden_carrier_ok=False)) == CLASS_F
    assert classify_primary(**_base(ephemeral_ok=False)) == CLASS_F
    # Leakage dominates every other outcome.
    assert classify_primary(**_base(nonce_selective_pass=False, ephemeral_ok=False)) == CLASS_F


def test_next_stage_authorizations_stay_closed() -> None:
    for primary in ALLOWED_CLASSES:
        payload = next_stage_for(primary, all_depths_failed_semantic=False)
        assert payload["authorizes_governance_training"] is False
        assert payload["authorizes_fevg_training"] is False
        assert payload["authorizes_memorytrap_scoring"] is False
        assert payload["authorizes_61000"] is False
        assert payload["authorizes_f12"] is False
        assert payload["authorizes_return_to_final_lmhead_injection"] is False
        assert payload["fallback_implemented_here"] is False
    passed = next_stage_for(CLASS_A, all_depths_failed_semantic=False)
    assert passed["adopts_cross_attention_reader_v1"] is True
    assert passed["candidate_reader_name"] == READER_NAME
    assert passed["authorizes_history_to_e_semantic_writer"] is True
    assert passed["authorizes_fallback_package"] is False
    failed = next_stage_for(CLASS_C, all_depths_failed_semantic=True)
    assert failed["authorizes_fallback_package"] is True
    assert failed["fallback_package"] == FALLBACK_PACKAGE
    assert failed["authorizes_history_to_e_semantic_writer"] is False
    assert failed["authorizes_return_to_final_lmhead_injection"] is False


# ---- canonical state --------------------------------------------------------


def test_canonical_state_shape_is_unchanged() -> None:
    assert G01_8B_N_SLOTS == 32
    assert G01_8B_E_DIM == 1024
    reader = build_reader(
        layer_index=20, hidden_dim=4096, e_dim=G01_8B_E_DIM, n_slots=G01_8B_N_SLOTS
    )
    manifest = architecture_manifest(reader)
    assert manifest["e_key_width"] == manifest["e_value_width"] == 1024
    assert manifest["n_slots"] == 32
    assert manifest["hidden_dim"] == 4096


def test_v3_training_bank_sampler_is_disjoint_and_occupancy_constrained() -> None:
    generator = torch.Generator().manual_seed(70200)
    seen = {1, 2, 4, 8}
    drawn: set[int] = set()
    for _ in range(40):
        n_occ = sample_occupancy(generator)
        drawn.add(n_occ)
        bank = sample_nonce_training_bank(
            generator=generator, pool_n=64, n_occupied=n_occ, n_slots=32
        )
        assert len(bank["slots"]) == n_occ
        assert len(set(bank["slots"])) == n_occ
        assert len(set(bank["cue_indices"])) == n_occ
        assert len(set(bank["answer_indices"])) == n_occ
        assert all(0 <= s < 32 for s in bank["slots"])
        assert all(0 <= i < 64 for i in bank["cue_indices"] + bank["answer_indices"])
    assert drawn == seen
    with pytest.raises(InvalidConfigError):
        sample_nonce_training_bank(generator=generator, pool_n=4, n_occupied=8, n_slots=32)


def test_v3_bank_samples_are_not_fixed_pairings_or_fixed_slots() -> None:
    generator = torch.Generator().manual_seed(11)
    banks = [
        sample_nonce_training_bank(generator=generator, pool_n=64, n_occupied=8, n_slots=32)
        for _ in range(6)
    ]
    slot_sets = {tuple(sorted(b["slots"])) for b in banks}
    pairings = {tuple(zip(b["cue_indices"], b["answer_indices"], strict=True)) for b in banks}
    assert len(slot_sets) > 1
    assert len(pairings) > 1
    identity = sum(
        1
        for b in banks
        for cue, ans in zip(b["cue_indices"], b["answer_indices"], strict=True)
        if cue == ans
    )
    assert identity < 8 * len(banks)
