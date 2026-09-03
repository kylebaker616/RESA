from __future__ import annotations

import json

import pytest
import torch
from torch import nn

from pom_resa_full.backbone.memory_derived_kv import (
    CROSS_ATTENTION_READER_NAME,
    CROSS_ATTENTION_STATUS,
    D_KV_TOTAL,
    FALLBACK_LAYER,
    FORBIDDEN_LAYERS,
    INSERTION_LAYERS,
    LEGACY_READER_NAME,
    PRIMARY_LAYER,
    READER_FAMILY,
    READER_NAME,
    STRUCTURED_READBACK_READER_NAME,
    STRUCTURED_READBACK_STATUS,
    EphemeralMemoryDerivedKV,
    architecture_manifest,
    assert_no_ephemeral_retention,
    bound_episodic,
    bound_native,
    build_reader,
    occupied_indices,
    prepend_memory_mask,
)
from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_LAYERS, QWEN3_8B_REVISION
from pom_resa_full.backbone.read_interfaces import LEGACY_R01_READER_STATUS
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f4_ri01_holdout import DEV_NONCE_SEED_OFFSET as RI01_DEV
from pom_resa_full.fixtures.g01_d01f4_ri02_holdout import QUAL_NONCE_SEED_OFFSET as RI02_QUAL
from pom_resa_full.fixtures.g01_d01f4_ri03_holdout import (
    ADAPTER_INIT_SEED_OFFSET,
    CANARY_NONCE_SEED_OFFSET,
    N_BINDINGS,
    QUAL_NONCE_SEED_OFFSET,
    RI03_DEV_NAMESPACE,
    RI03_QUAL_NAMESPACE,
    VALUE_TRAIN_ANSWER_POOL,
    VALUE_TRAIN_CUE_POOL,
    VALUE_TRAIN_POOL_SEED_OFFSET,
    VALUE_TRAIN_SEED_OFFSET,
    assert_offset_collision_free,
    freeze_generator_registration,
    ri03_seed,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH, USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f4_g00_d01_r01 import CLASS_E as G00_D01_R01_PRIMARY
from pom_resa_full.g01_d01f4_g00_d02 import CLASS_A as G00_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri01 import CLASS_B as RI01_PRIMARY
from pom_resa_full.g01_d01f4_ri02 import CLASS_C as RI02_PRIMARY
from pom_resa_full.g01_d01f4_ri03 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    CLASS_H,
    DECISION_RECORD_ID,
    ENTRY_EVIDENCE_COMMIT,
    ENTRY_FINDING,
    ENTRY_PRIMARY,
    EXPECTED_DR014_SHA256,
    QWEN3_8B_PIN_REVISION,
    REQUIRED_ARTIFACTS,
    RI01_EVIDENCE_COMMIT,
    RI02_EVIDENCE_COMMIT,
    WORK_PACKAGE,
    assert_firewalls,
    assert_ri03_provenance,
    classify_primary,
    freeze_bridge_training_policy,
    next_stage_for,
)
from pom_resa_full.paths import repo_root
from pom_resa_full.state.schema import G01_8B_E_DIM, G01_8B_N_SLOTS
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE

HIDDEN = 16
E_DIM = 8
SLOTS = 4
N_KV = 2
HEAD = 4


def _reader(*, layer: int = 20, use_adapter: bool = False) -> EphemeralMemoryDerivedKV:
    pca_up = torch.randn(HIDDEN, E_DIM)
    alt_b_up = torch.randn(HIDDEN, E_DIM)
    return build_reader(
        layer_index=layer,
        hidden_dim=HIDDEN,
        e_dim=E_DIM,
        n_slots=SLOTS,
        use_adapter=use_adapter,
        pca_up=pca_up,
        alt_b_up=alt_b_up,
        n_kv_heads=N_KV,
        head_dim=HEAD,
    )


def test_provenance_pins_entry_finding_and_backbone() -> None:
    pin = assert_ri03_provenance()
    assert pin["branch"] == ADOPTED_8B_BRANCH
    assert pin["entry_finding"] == ENTRY_FINDING == "G01-D01F4-G00-D01-R01"
    assert pin["entry_evidence_commit"] == ENTRY_EVIDENCE_COMMIT
    assert pin["entry_primary_unaltered"] == ENTRY_PRIMARY == G00_D01_R01_PRIMARY
    assert pin["ri01_evidence_commit"] == RI01_EVIDENCE_COMMIT
    assert pin["ri01_primary_unaltered"] == RI01_PRIMARY
    assert pin["ri02_evidence_commit"] == RI02_EVIDENCE_COMMIT
    assert pin["ri02_primary_unaltered"] == RI02_PRIMARY
    assert pin["g00_d02_primary_unaltered"] == G00_D02_PRIMARY
    assert pin["ri02_report_commit"] != RI02_EVIDENCE_COMMIT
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
    assert DECISION_RECORD_ID == "DR-2026-09-03-RESA-FULL-014"


def test_decision_record_014_is_pinned() -> None:
    path = repo_root() / (
        "docs/resa_full/DR-2026-09-03-RESA-FULL-014_Ephemeral_Memory_Derived_KV_V1.md"
    )
    assert sha256_file(path) == EXPECTED_DR014_SHA256
    text = path.read_text(encoding="utf-8")
    assert "EPHEMERAL_MEMORY_DERIVED_KV_V1" in text
    assert "NOT_ADOPTED" in text or "not adopted" in text.lower()
    assert "STRUCTURED_READBACK_V2" in text
    assert "CROSS_ATTENTION_READER_V1" in text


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
    ri02 = repo_root() / (
        "artifacts/resa_full/G01_D01F4_RI02_Structured_Readback/scientific_classification.json"
    )
    ri02_payload = json.loads(ri02.read_text(encoding="utf-8"))
    assert ri02_payload["primary"] == RI02_PRIMARY


def test_fixture_namespaces_and_offsets_are_collision_free() -> None:
    registration = freeze_generator_registration()
    assert registration["dev_namespace"] == RI03_DEV_NAMESPACE
    assert registration["qualification_namespace"] == RI03_QUAL_NAMESPACE
    assert RI03_DEV_NAMESPACE != RI03_QUAL_NAMESPACE
    assert registration["n_bindings"] == N_BINDINGS == 8
    assert registration["value_train_cue_pool"] == VALUE_TRAIN_CUE_POOL == 4096
    assert registration["value_train_answer_pool"] == VALUE_TRAIN_ANSWER_POOL == 4096
    assert QUAL_NONCE_SEED_OFFSET == 72_000
    for offset in (
        CANARY_NONCE_SEED_OFFSET,
        QUAL_NONCE_SEED_OFFSET,
        VALUE_TRAIN_SEED_OFFSET,
        VALUE_TRAIN_POOL_SEED_OFFSET,
        ADAPTER_INIT_SEED_OFFSET,
    ):
        assert_offset_collision_free(offset)
        assert 72_000 <= offset <= 72_999
    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(RI01_DEV)
    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(RI02_QUAL)
    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(61_000)
    assert ri03_seed(QUAL_NONCE_SEED_OFFSET, qualification=True) != ri03_seed(
        CANARY_NONCE_SEED_OFFSET, qualification=False
    )


def test_insertion_depths_are_20_then_28() -> None:
    assert INSERTION_LAYERS == (PRIMARY_LAYER, FALLBACK_LAYER) == (20, 28)
    assert FORBIDDEN_LAYERS == (12,)
    with pytest.raises(InvalidConfigError):
        build_reader(
            layer_index=12,
            hidden_dim=HIDDEN,
            e_dim=E_DIM,
            n_slots=SLOTS,
            n_kv_heads=N_KV,
            head_dim=HEAD,
        )


def test_reader_has_no_learned_query_path() -> None:
    reader = _reader()
    names = {name for name, _param in reader.named_parameters()}
    assert not any("wq" in n or "query" in n for n in names)
    manifest = architecture_manifest(reader)
    assert manifest["learned_wq_mem"] is False
    assert manifest["external_cross_attention_branch"] is False
    assert manifest["new_attention_mechanism"] is False
    assert manifest["cross_attention_reader_status"] == CROSS_ATTENTION_STATUS
    assert CROSS_ATTENTION_STATUS == "NOT_ADOPTED"
    assert manifest["structured_readback_reader_status"] == STRUCTURED_READBACK_STATUS
    assert STRUCTURED_READBACK_STATUS == "NOT_ADOPTED"
    assert manifest["legacy_reader_name"] == LEGACY_READER_NAME
    assert READER_NAME == "EPHEMERAL_MEMORY_DERIVED_KV_V1"
    assert READER_FAMILY == "ephemeral_memory_derived_kv_prefix"
    assert LEGACY_R01_READER_STATUS == "LEGACY_R01_READER"
    assert CROSS_ATTENTION_READER_NAME == "CROSS_ATTENTION_READER_V1"
    assert STRUCTURED_READBACK_READER_NAME == "STRUCTURED_READBACK_V2"


def test_canonical_bridge_width_matches_qwen_kv_heads() -> None:
    assert D_KV_TOTAL == 8 * 128 == 1024 == G01_8B_E_DIM
    reader = build_reader(
        layer_index=20,
        hidden_dim=4096,
        e_dim=1024,
        n_slots=G01_8B_N_SLOTS,
        use_adapter=True,
    )
    assert reader.parameter_count() == 1024 * 1024 + 1024 * 1024
    assert reader.d_kv_total == 1024


def test_force_no_memory_and_absent_memory_are_noops() -> None:
    reader = _reader()
    k = torch.randn(1, N_KV, HEAD)
    v = torch.randn(1, N_KV, HEAD)
    with bound_native(reader, k, v, force_no_memory=True):
        assert reader.memory_kv() is None
    with bound_native(reader, None, None, force_no_memory=False):
        assert reader.memory_kv() is None
    reader.clear_ephemeral()
    assert assert_no_ephemeral_retention(reader) == []


def test_bound_native_is_destroyed_on_exit() -> None:
    reader = _reader()
    k = torch.randn(2, N_KV, HEAD)
    v = torch.randn(2, N_KV, HEAD)
    with bound_native(reader, k, v):
        got = reader.memory_kv()
        assert got is not None
        assert got[0].shape[0] == 2
    assert reader.memory_kv() is None
    assert assert_no_ephemeral_retention(reader) == []


def test_occupied_indices_omit_empty_slots() -> None:
    occ = torch.tensor([0.0, 1.0, 0.0, 1.0])
    assert occupied_indices(occ) == [1, 3]


def test_memory_mask_prefix_is_visible_to_all_queries() -> None:
    causal = torch.zeros(1, 1, 3, 3)
    causal[0, 0, 0, 1:] = torch.finfo(causal.dtype).min
    causal[0, 0, 1, 2] = torch.finfo(causal.dtype).min
    mask = prepend_memory_mask(
        causal, n_mem=2, query_len=3, key_current_len=3, dtype=causal.dtype, device=causal.device
    )
    assert mask.shape == (1, 1, 3, 5)
    assert float(mask[0, 0, :, :2].abs().max().item()) == 0.0
    assert torch.equal(mask[:, :, :, 2:], causal)


def test_bridge_training_policy_is_frozen_counterfactual_swap() -> None:
    policy = freeze_bridge_training_policy()
    assert policy["trains_query_path"] is False
    assert policy["trains_backbone"] is False
    assert policy["hidden_mlp"] is False
    assert policy["counterfactual_pairs_mandatory"] is True
    assert policy["frozen_before_qualification"] is True
    assert policy["no_post_hoc_step_expansion"] is True
    assert policy["steps"] == 800
    assert policy["occupancies"] == [1, 2, 4, 8]
    assert policy["d_kv_total"] == 1024


def test_classification_tree_is_frozen() -> None:
    kwargs = {
        "hidden_carrier_ok": True,
        "ephemeral_ok": True,
        "native_selective_pass": True,
        "compact_zero_param_pass": True,
        "compact_qual_pass": True,
        "reader_trained": False,
        "semantic_single_pass": True,
        "semantic_multi_pass": True,
        "boundary_ok": True,
    }
    assert classify_primary(**kwargs) == CLASS_A
    assert classify_primary(**{**kwargs, "hidden_carrier_ok": False}) == CLASS_H
    assert classify_primary(**{**kwargs, "native_selective_pass": False}) == CLASS_B
    assert (
        classify_primary(
            **{
                **kwargs,
                "compact_zero_param_pass": False,
                "compact_qual_pass": False,
                "reader_trained": False,
            }
        )
        == CLASS_C
    )
    assert (
        classify_primary(
            **{
                **kwargs,
                "compact_zero_param_pass": False,
                "compact_qual_pass": False,
                "reader_trained": True,
            }
        )
        == CLASS_D
    )
    assert classify_primary(**{**kwargs, "semantic_single_pass": False}) == CLASS_E
    assert classify_primary(**{**kwargs, "semantic_multi_pass": False}) == CLASS_F
    assert classify_primary(**{**kwargs, "boundary_ok": False}) == CLASS_G
    assert ALLOWED_CLASSES == (
        CLASS_A,
        CLASS_B,
        CLASS_C,
        CLASS_D,
        CLASS_E,
        CLASS_F,
        CLASS_G,
        CLASS_H,
    )
    nxt = next_stage_for(CLASS_A)
    assert nxt["authorizes_history_to_e_semantic_writer"] is True
    assert nxt["authorizes_governance_training"] is False
    assert nxt["authorizes_61000"] is False
    assert nxt["requalifies_whole_integrated_resa_substrate"] is False
    assert nxt["adopts_ephemeral_memory_derived_kv_v1"] is True
    fail = next_stage_for(CLASS_E)
    assert fail["authorizes_history_to_e_semantic_writer"] is False
    assert fail["adopts_ephemeral_memory_derived_kv_v1"] is False


def test_bound_episodic_clears() -> None:
    reader = _reader()
    keys = torch.randn(SLOTS, E_DIM)
    values = torch.randn(SLOTS, E_DIM)
    occ = torch.tensor([1.0, 0.0, 0.0, 0.0])
    with bound_episodic(reader, keys, values, occ, force_no_memory=True):
        assert reader.memory_kv() is None
    assert assert_no_ephemeral_retention(reader) == []


def test_tiny_attention_projects_native_hidden() -> None:
    class _Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_dim = HEAD
            self.k_proj = nn.Linear(HIDDEN, N_KV * HEAD, bias=False)
            self.v_proj = nn.Linear(HIDDEN, N_KV * HEAD, bias=False)
            self.k_norm = nn.Identity()
            self.sliding_window = None

        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            return hidden

    attn = _Attn()
    reader = _reader()
    reader.attach_attention(attn)
    hidden = torch.randn(2, HIDDEN)
    k = reader.project_native_hidden_to_k(hidden)
    v = reader.project_native_hidden_to_v(hidden)
    assert k.shape == (2, N_KV, HEAD)
    assert v.shape == (2, N_KV, HEAD)
