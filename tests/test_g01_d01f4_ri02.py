from __future__ import annotations

import json
from typing import Any

import pytest
import torch
from torch import nn

from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_LAYERS, QWEN3_8B_REVISION
from pom_resa_full.backbone.read_interfaces import LEGACY_R01_READER_STATUS
from pom_resa_full.backbone.structured_readback import (
    ADAPTER_HIDDEN,
    CROSS_ATTENTION_READER_NAME,
    CROSS_ATTENTION_STATUS,
    FALLBACK_LAYER,
    FORBIDDEN_LAYERS,
    INSERTION_LAYERS,
    LEGACY_READER_NAME,
    PRIMARY_LAYER,
    READER_FAMILY,
    READER_NAME,
    StructuredReadbackHook,
    architecture_manifest,
    assert_no_ephemeral_retention,
    bound_selected,
    build_reader,
    select_slot_cosine,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f4_ri01_holdout import DEV_NONCE_SEED_OFFSET as RI01_DEV
from pom_resa_full.fixtures.g01_d01f4_ri02_holdout import (
    ADAPTER_INIT_SEED_OFFSET,
    CANARY_NONCE_SEED_OFFSET,
    N_BINDINGS,
    QUAL_NONCE_SEED_OFFSET,
    RI02_DEV_NAMESPACE,
    RI02_QUAL_NAMESPACE,
    VALUE_TRAIN_ANSWER_POOL,
    VALUE_TRAIN_CUE_POOL,
    VALUE_TRAIN_POOL_SEED_OFFSET,
    VALUE_TRAIN_SEED_OFFSET,
    assert_offset_collision_free,
    freeze_generator_registration,
    ri02_seed,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH, USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f4_g00_d01_r01 import CLASS_E as G00_D01_R01_PRIMARY
from pom_resa_full.g01_d01f4_g00_d02 import CLASS_A as G00_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri01 import CLASS_B as RI01_PRIMARY
from pom_resa_full.g01_d01f4_ri02 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    DECISION_RECORD_ID,
    ENTRY_EVIDENCE_COMMIT,
    ENTRY_FINDING,
    ENTRY_PRIMARY,
    EXPECTED_DR013_SHA256,
    QWEN3_8B_PIN_REVISION,
    REQUIRED_ARTIFACTS,
    RI01_EVIDENCE_COMMIT,
    WORK_PACKAGE,
    assert_firewalls,
    assert_ri02_provenance,
    classify_primary,
    freeze_value_training_policy,
    next_stage_for,
)
from pom_resa_full.paths import repo_root
from pom_resa_full.state.schema import G01_8B_E_DIM, G01_8B_N_SLOTS
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE

HIDDEN = 16
E_DIM = 8
SLOTS = 4


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, None]:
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


def _reader(*, layer: int = 28, use_adapter: bool = False) -> Any:
    alt_b_up = torch.eye(HIDDEN, E_DIM) if HIDDEN >= E_DIM else torch.ones(HIDDEN, E_DIM)
    if HIDDEN != E_DIM:
        alt_b_up = torch.randn(HIDDEN, E_DIM)
    return build_reader(
        layer_index=layer,
        hidden_dim=HIDDEN,
        e_dim=E_DIM,
        n_slots=SLOTS,
        use_adapter=use_adapter,
        alt_b_up=alt_b_up,
    )


def test_provenance_pins_entry_finding_and_backbone() -> None:
    pin = assert_ri02_provenance()
    assert pin["branch"] == ADOPTED_8B_BRANCH
    assert pin["entry_finding"] == ENTRY_FINDING == "G01-D01F4-G00-D01-R01"
    assert pin["entry_evidence_commit"] == ENTRY_EVIDENCE_COMMIT
    assert pin["entry_primary_unaltered"] == ENTRY_PRIMARY == G00_D01_R01_PRIMARY
    assert pin["ri01_evidence_commit"] == RI01_EVIDENCE_COMMIT
    assert pin["ri01_primary_unaltered"] == RI01_PRIMARY
    assert pin["g00_d02_primary_unaltered"] == G00_D02_PRIMARY
    assert pin["ri01_report_commit"] != RI01_EVIDENCE_COMMIT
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
    assert len(REQUIRED_ARTIFACTS) == 20
    assert DECISION_RECORD_ID == "DR-2026-09-02-RESA-FULL-013"


def test_decision_record_013_is_pinned() -> None:
    path = repo_root() / ("docs/resa_full/DR-2026-09-02-RESA-FULL-013_Structured_Readback_V2.md")
    assert sha256_file(path) == EXPECTED_DR013_SHA256
    text = path.read_text(encoding="utf-8")
    assert "CROSS_ATTENTION_READER_V1" in text
    assert "not adopted" in text.lower() or "NOT_ADOPTED" in text or "not adopted" in text
    assert "STRUCTURED_READBACK_V2" in text


def test_historical_evidence_is_preserved_not_rewritten() -> None:
    entry = repo_root() / (
        "artifacts/resa_full/G01_D01F4_G00_D01_R01_Semantic_State_Existence/"
        "scientific_localization.json"
    )
    payload = json.loads(entry.read_text(encoding="utf-8"))
    assert payload["primary"] == ENTRY_PRIMARY
    ri01 = repo_root() / (
        "artifacts/resa_full/G01_D01F4_RI01_Cross_Attention_Reader/scientific_classification.json"
    )
    ri01_payload = json.loads(ri01.read_text(encoding="utf-8"))
    assert ri01_payload["primary"] == RI01_PRIMARY


def test_fixture_namespaces_and_offsets_are_collision_free() -> None:
    registration = freeze_generator_registration()
    assert registration["dev_namespace"] == RI02_DEV_NAMESPACE
    assert registration["qualification_namespace"] == RI02_QUAL_NAMESPACE
    assert RI02_DEV_NAMESPACE != RI02_QUAL_NAMESPACE
    assert registration["n_bindings"] == N_BINDINGS == 8
    assert registration["value_train_cue_pool"] == VALUE_TRAIN_CUE_POOL == 4096
    assert registration["value_train_answer_pool"] == VALUE_TRAIN_ANSWER_POOL == 4096
    assert QUAL_NONCE_SEED_OFFSET == 71_000
    for offset in (
        CANARY_NONCE_SEED_OFFSET,
        QUAL_NONCE_SEED_OFFSET,
        VALUE_TRAIN_SEED_OFFSET,
        VALUE_TRAIN_POOL_SEED_OFFSET,
        ADAPTER_INIT_SEED_OFFSET,
    ):
        assert_offset_collision_free(offset)
        assert 71_000 <= offset <= 71_999
    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(RI01_DEV)
    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(61_000)
    assert ri02_seed(QUAL_NONCE_SEED_OFFSET, qualification=True) != ri02_seed(
        CANARY_NONCE_SEED_OFFSET, qualification=False
    )


def test_insertion_depths_exclude_layer_12() -> None:
    assert INSERTION_LAYERS == (PRIMARY_LAYER, FALLBACK_LAYER) == (28, 20)
    assert FORBIDDEN_LAYERS == (12,)
    with pytest.raises(InvalidConfigError):
        build_reader(layer_index=12, hidden_dim=HIDDEN, e_dim=E_DIM, n_slots=SLOTS)


def test_reader_has_no_learned_query_or_key_projection() -> None:
    reader = _reader()
    names = {name for name, _param in reader.named_parameters()}
    assert "g" in names
    assert not any("wq" in n or "wk" in n or "query" in n or "key" in n for n in names)
    manifest = architecture_manifest(reader)
    assert manifest["addressing"]["learned_query_projection"] is False
    assert manifest["addressing"]["learned_key_projection"] is False
    assert manifest["addressing"]["learned_slot_router"] is False
    assert manifest["addressing"]["query_level_once_per_response"] is True
    assert manifest["cross_attention_reader_status"] == CROSS_ATTENTION_STATUS == "NOT_ADOPTED"
    assert manifest["legacy_reader_name"] == LEGACY_READER_NAME
    assert READER_NAME == "STRUCTURED_READBACK_V2"
    assert READER_FAMILY == "deterministic_cosine_top1_intermediate_residual"
    assert LEGACY_R01_READER_STATUS == "LEGACY_R01_READER"
    assert CROSS_ATTENTION_READER_NAME == "CROSS_ATTENTION_READER_V1"


def test_cosine_selector_is_argmax_over_occupied_keys() -> None:
    query = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    keys = torch.zeros(SLOTS, E_DIM)
    keys[2] = query
    keys[1] = torch.tensor([0.2, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    occupancy = torch.tensor([0.0, 1.0, 1.0, 0.0])
    selection = select_slot_cosine(query, keys, occupancy)
    assert selection.selected_slot == 2
    assert selection.n_occupied == 2
    occupancy2 = torch.tensor([0.0, 1.0, 0.0, 0.0])
    selection2 = select_slot_cosine(query, keys, occupancy2)
    assert selection2.selected_slot == 1


def test_force_no_memory_residual_is_exactly_zero() -> None:
    reader = _reader()
    value = torch.randn(E_DIM)
    hidden = torch.randn(1, 3, HIDDEN)
    with bound_selected(reader, 1, value, force_no_memory=True):
        residual, applied = reader.memory_residual(hidden)
    assert residual is None
    assert applied is False
    with bound_selected(reader, 1, value, force_no_memory=False):
        residual2, applied2 = reader.memory_residual(hidden)
    assert applied2 is True
    assert residual2 is not None
    assert float(torch.linalg.vector_norm(residual2).item()) > 0.0
    reader.clear_ephemeral()
    assert assert_no_ephemeral_retention(reader) == []


def test_hook_is_transparent_when_unbound() -> None:
    model = _Model(36)
    reader = _reader(layer=28)
    hidden = torch.randn(1, 2, HIDDEN)
    with StructuredReadbackHook(model, reader):
        out = model(hidden)
    expected = hidden
    for _ in range(36):
        expected = expected * 2.0
    assert torch.equal(out, expected)


def test_adapter_parameter_count_is_about_1_31m_at_canonical_dims() -> None:
    reader = build_reader(
        layer_index=28,
        hidden_dim=4096,
        e_dim=1024,
        n_slots=G01_8B_N_SLOTS,
        use_adapter=True,
    )
    count = reader.parameter_count()
    expected = 1024 * ADAPTER_HIDDEN + ADAPTER_HIDDEN * 4096 + 4096 + 1
    assert count == expected
    assert 1_310_000 < count < 1_320_000
    assert G01_8B_E_DIM == 1024


def test_value_training_policy_is_frozen_counterfactual_swap() -> None:
    policy = freeze_value_training_policy()
    assert policy["trains_addressing"] is False
    assert policy["trains_backbone"] is False
    assert policy["counterfactual_pairs_mandatory"] is True
    assert policy["frozen_before_qualification"] is True
    assert policy["no_post_hoc_step_expansion"] is True
    assert policy["does_not_introduce_semantic_histories"] is True
    assert policy["steps"] == 800
    assert policy["occupancies"] == [1, 2, 4, 8]


def test_classification_tree_is_frozen() -> None:
    kwargs = {
        "hidden_carrier_ok": True,
        "ephemeral_ok": True,
        "address_ok": True,
        "nonce_selective_pass": True,
        "semantic_single_pass": True,
        "semantic_multi_pass": True,
        "boundary_ok": True,
    }
    assert classify_primary(**kwargs) == CLASS_A
    assert classify_primary(**{**kwargs, "hidden_carrier_ok": False}) == CLASS_G
    assert classify_primary(**{**kwargs, "address_ok": False}) == CLASS_B
    assert classify_primary(**{**kwargs, "nonce_selective_pass": False}) == CLASS_C
    assert classify_primary(**{**kwargs, "semantic_single_pass": False}) == CLASS_D
    assert classify_primary(**{**kwargs, "semantic_multi_pass": False}) == CLASS_E
    assert classify_primary(**{**kwargs, "boundary_ok": False}) == CLASS_F
    assert ALLOWED_CLASSES == (CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F, CLASS_G)
    nxt = next_stage_for(CLASS_A, nonce_pass=True, semantic_failed=False)
    assert nxt["authorizes_history_to_e_semantic_writer"] is True
    assert nxt["authorizes_governance_training"] is False
    assert nxt["authorizes_61000"] is False
    assert nxt["fallback_implemented_here"] is False
    fail = next_stage_for(CLASS_D, nonce_pass=True, semantic_failed=True)
    assert fail["authorizes_fallback_package"] is True
    assert fail["fallback_implemented_here"] is False
    assert fail["adopts_structured_readback_v2"] is False
