"""G01-D01F4-RI03: EPHEMERAL_MEMORY_DERIVED_KV_V1 native self-attention memory.

Authorize and oracle-qualify the predeclared RESA ephemeral memory-derived K/V
prefix after residual readers failed arbitrary-value integration.

Does not train the semantic writer, does not train governance/FEVG, does not
score MemoryTrap, does not open 61000, does not implement F12, does not enable
S->E gating, does not activate F or P_sep, does not merge branches, and does
not rewrite RI02/RI01 or historical R01/E01/C01/S01/M01 evidence.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.memory_derived_kv import (
    CROSS_ATTENTION_READER_NAME,
    CROSS_ATTENTION_STATUS,
    D_KV_TOTAL,
    FALLBACK_LAYER,
    FORBIDDEN_LAYERS,
    INSERTION_LAYERS,
    LEGACY_READER_NAME,
    NATIVE_PATH,
    PRIMARY_LAYER,
    READER_NAME,
    STRUCTURED_READBACK_READER_NAME,
    STRUCTURED_READBACK_STATUS,
    VALUE_PATH_ADAPTER,
    VALUE_PATH_ZERO_PARAM,
    EphemeralMemoryDerivedKV,
    MemoryDerivedKVHook,
    NativeKVBank,
    assert_no_ephemeral_retention,
    bound_episodic,
    bound_native,
    build_reader,
    ephemeral_tensor_manifest,
    occupied_indices,
)
from pom_resa_full.backbone.projected_reader import build_dual_projected_oracle_episodic
from pom_resa_full.backbone.qwen3_8b import (
    QWEN3_8B_HIDDEN,
    QWEN3_8B_LAYERS,
    QWEN3_8B_REVISION,
    build_qwen3_8b,
)
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    KIND_PCA_UNEMBED,
    KIND_SVD_LAST_MLP,
    load_static_projection_npy,
)
from pom_resa_full.chassis import IntegratedChassis
from pom_resa_full.config import ThresholdSpec, load_g01_d01f3_m01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.oracle_payload import (
    OracleBinding,
    erase_bank,
    isolate_occupied_slot,
    oracle_state_from_e,
    permute_values,
    random_same_shape,
)
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f4_ri01_holdout import (
    FAMILY_SEMANTIC_DEV as RI01_FAMILY_SEMANTIC_DEV,
)
from pom_resa_full.fixtures.g01_d01f4_ri01_holdout import (
    history_family as ri01_history_family,
)
from pom_resa_full.fixtures.g01_d01f4_ri03_holdout import (
    ADAPTER_INIT_SEED_OFFSET,
    CANARY_NONCE_SEED_OFFSET,
    FAMILY_SEMANTIC_DEV,
    GENERATION_CRN_SEED_OFFSET,
    INTERVENTION_SEED_OFFSET,
    QUAL_NONCE_SEED_OFFSET,
    VALUE_TRAIN_ANSWER_POOL,
    VALUE_TRAIN_CUE_POOL,
    VALUE_TRAIN_POOL_SEED_OFFSET,
    VALUE_TRAIN_SEED_OFFSET,
    assert_offset_collision_free,
    generation_seed,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d00 import G01_BRANCH, G01_BRANCH_POINT_COMMIT
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f1 import load_public_item
from pom_resa_full.g01_d01f2 import (
    ADOPTED_8B_BRANCH,
    D01F1_002_REPORT_COMMIT,
    FEASIBILITY_BRANCH,
    S01_REPORT_COMMIT,
    assert_allowed_8b_lineage_branch,
)
from pom_resa_full.g01_d01f2_e01 import (
    SEALED_VALUE_SCALE,
    _free_cuda,
    _qwen3_8b_tokenizer,
    _spawn,
    _write_csv,
    native_4096_present,
)
from pom_resa_full.g01_d01f2_r01 import ALT_B_NPY, PCA_NPY
from pom_resa_full.g01_d01f2_r01 import (
    DIR_NAME as F2R01_DIR_NAME,
)
from pom_resa_full.g01_d01f2_s01 import compact_es_bytes, e_hash
from pom_resa_full.g01_d01f3_m01 import (
    build_m01_chassis,
    config_path,
)
from pom_resa_full.g01_d01f3_m01_r01 import preserve_snapshot_identity
from pom_resa_full.g01_d01f4_g00 import (
    DECISION_RECORD_RELPATH as DR012_RELPATH,
)
from pom_resa_full.g01_d01f4_g00 import (
    EOS_IDS,
    EXPECTED_DR012_SHA256,
    M01_R01_EVIDENCE_COMMIT,
    PREFERRED_WRITE_TOKENS,
    aligned_fidelity,
    encode_text,
    pair_dialogue_turns,
    window_history,
)
from pom_resa_full.g01_d01f4_g00_d01 import (
    DIRECT_EOPT_INIT,
    DIRECT_EOPT_LR,
    DIRECT_EOPT_MAX_SLOTS,
    DIRECT_EOPT_OPTIMIZER,
    DIRECT_EOPT_STEPS,
    DIRECT_EOPT_WEIGHT_DECAY,
    NORM_ENVELOPE_L2,
    TF_MEAN_DELTA_MIN,
    TF_PREFIX_TOKENS,
)
from pom_resa_full.g01_d01f4_g00_d01_r01 import (
    CLASS_E as G00_D01_R01_PRIMARY,
)
from pom_resa_full.g01_d01f4_g00_d01_r01 import (
    DIR_NAME as G00_D01_R01_DIR_NAME,
)
from pom_resa_full.g01_d01f4_g00_d01_r01 import (
    EXPECTED_G00_D02_CLASSIFICATION_SHA256,
    G00_D02_EVIDENCE_COMMIT,
    render_chat_prompt,
    sample_from_logits,
)
from pom_resa_full.g01_d01f4_g00_d02 import (
    CLASS_A as G00_D02_PRIMARY,
)
from pom_resa_full.g01_d01f4_g00_d02 import (
    DIR_NAME as G00_D02_DIR_NAME,
)
from pom_resa_full.g01_d01f4_g00_d02 import (
    MAX_NEW_TOKENS,
    parse_serving_output,
)
from pom_resa_full.g01_d01f4_ri01 import (
    CLASS_B as RI01_PRIMARY,
)
from pom_resa_full.g01_d01f4_ri01 import (
    DIR_NAME as RI01_DIR_NAME,
)
from pom_resa_full.g01_d01f4_ri02 import (
    CLASS_C as RI02_PRIMARY,
)
from pom_resa_full.g01_d01f4_ri02 import (
    DECISION_RECORD_RELPATH as DR013_RELPATH,
)
from pom_resa_full.g01_d01f4_ri02 import (
    DIR_NAME as RI02_DIR_NAME,
)
from pom_resa_full.g01_d01f4_ri02 import (
    EXPECTED_DR013_SHA256,
    compact_episodic,
    donor_shifted_bindings,
    episodic_tensors,
    matched_sham_values,
    permute_physical_occupied,
    semantic_single_gate,
    semantic_tf_gate,
    tokenize_pair,
    user_turn_key,
)
from pom_resa_full.g01_d01f4_ri02 import (
    discover_report_commit as _discover_report_commit,
)
from pom_resa_full.interventions.whole_state import sham_restore
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import (
    G01_8B_N_SLOTS,
    G01_8B_SCHEMA_VERSION,
    EpisodicState,
    replace_component,
    validate_g01_8b_schema,
)
from pom_resa_full.state.serializer import load_state, save_state
from pom_resa_full.telemetry.artifact_manifest import sha256_file, write_json

WORK_PACKAGE = "G01-D01F4-RI03"
DIR_NAME = "G01_D01F4_RI03_Memory_Derived_KV"
ENTRY_FINDING = "G01-D01F4-G00-D01-R01"
ENTRY_EVIDENCE_COMMIT = "44b040a2a92f89fa1907d3b2d1a0051965705485"
ENTRY_PRIMARY = G00_D01_R01_PRIMARY
ENTRY_REPORT_SUBJECT = "docs(G01-D01F4-G00-D01-R01): record semantic state-existence autopsy"
RI01_EVIDENCE_COMMIT = "a37ca80f23107997dd83b8fba8f0db0cb6823b1f"
RI01_REPORT_SUBJECT = "docs(G01-D01F4-RI01): record semantic reader redesign"
RI02_EVIDENCE_COMMIT = "f5190f1e5bf38b88ad4e304ab37f4b64a899a405"
RI02_REPORT_SUBJECT = "docs(G01-D01F4-RI02): record structured readback qualification"
G00_D02_EVIDENCE = G00_D02_EVIDENCE_COMMIT
G00_D02_REPORT_SUBJECT = "docs(G01-D01F4-G00-D02): record local serving bridge"
QWEN3_8B_PIN_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
READER_STATIC_NAME = "memory_derived_kv_static.pt"
DECISION_RECORD_ID = "DR-2026-09-03-RESA-FULL-014"
DECISION_RECORD_RELPATH = (
    "docs/resa_full/DR-2026-09-03-RESA-FULL-014_Ephemeral_Memory_Derived_KV_V1.md"
)
EXPECTED_DR014_SHA256 = "9d01557f52d394bd11e7e0fa9c0268573b4cf60b3bd725aed5c6de37c4d91944"
EXPECTED_RI01_CLASSIFICATION_SHA256 = (
    "02e68b6aab4bbe6de285af016cf7f4e4c7530c851de8f3b7f4ec8ab2ca43b3b4"
)
EXPECTED_RI02_CLASSIFICATION_SHA256 = (
    "59f3ede1700b6ee4f4f60a22912b7f025cb207536ee92df8fced3918e9a9bab4"
)
EXPECTED_G00_D01_R01_LOCALIZATION_SHA256 = (
    "16c5a340ed612fa8a3887464e98b9dd1cac4bb23e581ccdbbfd936c72995b267"
)

SEMANTIC_MEAN_DELTA_MIN = TF_MEAN_DELTA_MIN
SEMANTIC_POSITIVE_FRAC_MIN = 0.75
SEMANTIC_FREE_DELTA_MIN = 0.0
MULTI_SLOT_MAX = DIRECT_EOPT_MAX_SLOTS
MULTI_SLOT_RETRIEVAL_MIN = 0.75
BASELINE_EQUIVALENCE_MAX_ABS = 0.0
SHAM_VALUE_SEED = 72_800
BANK_OCCUPANCIES: tuple[int, ...] = (1, 2, 4, 8)

ADAPTER_OPTIMIZER = "adam"
ADAPTER_LR = 1.0e-3
ADAPTER_WEIGHT_DECAY = 0.0
ADAPTER_STEPS = 800
ADAPTER_PAIRS_PER_STEP = 2
ADAPTER_GRAD_CLIP = 1.0
ADAPTER_TRAIN_SEED = VALUE_TRAIN_SEED_OFFSET

CLASS_A = "MEMORY_DERIVED_KV_SELECTIVE_SEMANTIC_PASS"
CLASS_B = "NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED"
CLASS_C = "COMPACT_TO_NATIVE_KV_BRIDGE_NOT_QUALIFIED"
CLASS_D = "MEMORY_DERIVED_KV_NONCE_GENERALIZATION_FAILURE"
CLASS_E = "MEMORY_DERIVED_KV_SEMANTIC_STATE_FAILURE"
CLASS_F = "MEMORY_DERIVED_KV_MULTI_SLOT_SEMANTIC_FAILURE"
CLASS_G = "MEMORY_DERIVED_KV_POM_BOUNDARY_FAILURE"
CLASS_H = "INVALID_HIDDEN_CARRIER_OR_LEAKAGE"
ALLOWED_CLASSES: tuple[str, ...] = (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    CLASS_H,
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "decision_record_pin.json",
    "architecture_manifest.json",
    "native_attention_parity.json",
    "native_kv_oracle_results.csv",
    "compact_kv_bridge_canary.csv",
    "kv_bridge_training_manifest.json",
    "compact_nonce_qualification.csv",
    "value_identity_interventions.csv",
    "semantic_single_slot.csv",
    "semantic_multi_slot.csv",
    "restore_replay.json",
    "ephemeral_kv_audit.json",
    "state_census.json",
    "hidden_carrier_audit.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "resource_snapshot.json",
    "summary.json",
    "manifest.json",
)

discover_report_commit = _discover_report_commit


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def entry_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / G00_D01_R01_DIR_NAME


def ri01_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / RI01_DIR_NAME


def ri02_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / RI02_DIR_NAME


def g00_d02_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / G00_D02_DIR_NAME


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def assert_ri03_provenance() -> dict[str, str]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected {ADOPTED_8B_BRANCH}, found {branch}")
    entry_report = discover_report_commit(
        evidence=ENTRY_EVIDENCE_COMMIT, subject=ENTRY_REPORT_SUBJECT, label="G00-D01-R01"
    )
    ri01_report = discover_report_commit(
        evidence=RI01_EVIDENCE_COMMIT, subject=RI01_REPORT_SUBJECT, label="RI01"
    )
    ri02_report = discover_report_commit(
        evidence=RI02_EVIDENCE_COMMIT, subject=RI02_REPORT_SUBJECT, label="RI02"
    )
    g00_d02_report = discover_report_commit(
        evidence=G00_D02_EVIDENCE, subject=G00_D02_REPORT_SUBJECT, label="G00-D02"
    )
    localization = entry_dir() / "scientific_localization.json"
    sealed = json.loads(localization.read_text(encoding="utf-8"))
    if str(sealed.get("primary")) != ENTRY_PRIMARY:
        raise InvalidConfigError("entry finding primary classification drifted")
    if sha256_file(localization) != EXPECTED_G00_D01_R01_LOCALIZATION_SHA256:
        raise InvalidConfigError("G00-D01-R01 localization hash drifted")
    ri01_class = ri01_dir() / "scientific_classification.json"
    ri01_payload = json.loads(ri01_class.read_text(encoding="utf-8"))
    if str(ri01_payload.get("primary")) != RI01_PRIMARY:
        raise InvalidConfigError("RI01 primary classification drifted")
    if sha256_file(ri01_class) != EXPECTED_RI01_CLASSIFICATION_SHA256:
        raise InvalidConfigError("RI01 scientific_classification hash drifted")
    ri02_class = ri02_dir() / "scientific_classification.json"
    ri02_payload = json.loads(ri02_class.read_text(encoding="utf-8"))
    if str(ri02_payload.get("primary")) != RI02_PRIMARY:
        raise InvalidConfigError("RI02 primary classification drifted")
    if sha256_file(ri02_class) != EXPECTED_RI02_CLASSIFICATION_SHA256:
        raise InvalidConfigError("RI02 scientific_classification hash drifted")
    d02_class = g00_d02_dir() / "scientific_classification.json"
    d02_payload = json.loads(d02_class.read_text(encoding="utf-8"))
    if str(d02_payload.get("primary")) != G00_D02_PRIMARY:
        raise InvalidConfigError("G00-D02 primary drifted")
    if sha256_file(d02_class) != EXPECTED_G00_D02_CLASSIFICATION_SHA256:
        raise InvalidConfigError("G00-D02 classification hash drifted")
    g01_head = _git("rev-parse", G01_BRANCH)
    if g01_head != D01F1_002_REPORT_COMMIT:
        raise InvalidConfigError(
            f"canonical {G01_BRANCH} must remain at {D01F1_002_REPORT_COMMIT}, found {g01_head}"
        )
    feasibility_head = _git("rev-parse", FEASIBILITY_BRANCH)
    if feasibility_head != S01_REPORT_COMMIT:
        raise InvalidConfigError("feasibility branch drifted from the sealed S01 report")
    merge_base = _git("merge-base", G01_BRANCH, "resa-full/integrated-v0.1")
    if merge_base != G01_BRANCH_POINT_COMMIT:
        raise InvalidConfigError("G01 merge-base drifted")
    _ = assert_allowed_8b_lineage_branch()
    if QWEN3_8B_REVISION != QWEN3_8B_PIN_REVISION:
        raise InvalidConfigError("Qwen3-8B revision drifted")
    if QWEN3_8B_LAYERS != 36:
        raise InvalidConfigError("pinned Qwen3-8B layer count drifted from 36")
    return {
        "branch": branch,
        "head": _git("rev-parse", "HEAD"),
        "entry_finding": ENTRY_FINDING,
        "entry_evidence_commit": ENTRY_EVIDENCE_COMMIT,
        "entry_report_commit": entry_report,
        "entry_primary_unaltered": ENTRY_PRIMARY,
        "entry_localization_sha256": sha256_file(localization),
        "ri01_evidence_commit": RI01_EVIDENCE_COMMIT,
        "ri01_report_commit": ri01_report,
        "ri01_primary_unaltered": RI01_PRIMARY,
        "ri01_classification_sha256": sha256_file(ri01_class),
        "ri02_evidence_commit": RI02_EVIDENCE_COMMIT,
        "ri02_report_commit": ri02_report,
        "ri02_primary_unaltered": RI02_PRIMARY,
        "ri02_classification_sha256": sha256_file(ri02_class),
        "g00_d02_evidence_commit": G00_D02_EVIDENCE,
        "g00_d02_report_commit": g00_d02_report,
        "g00_d02_primary_unaltered": G00_D02_PRIMARY,
        "m01_r01_evidence_commit": M01_R01_EVIDENCE_COMMIT,
        "historical_0_6b_head": g01_head,
        "feasibility_head": feasibility_head,
        "merge_base": merge_base,
    }


def assert_firewalls() -> None:
    if G01_PROMOTED_OFFSET != 61000:
        raise InvalidConfigError("promoted offset drifted")
    if MT3_PROMOTED_NAMESPACE_START != 63000:
        raise InvalidConfigError("MT3 promoted namespace drifted")
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 complete-release freeze must remain blocked")
    assert_promoted_61000_untouched()
    if sha256_file(repo_root() / DR012_RELPATH) != EXPECTED_DR012_SHA256:
        raise InvalidConfigError("DR-012 must be preserved byte-identically")
    if sha256_file(repo_root() / DR013_RELPATH) != EXPECTED_DR013_SHA256:
        raise InvalidConfigError("DR-013 must be preserved byte-identically")
    dr014 = repo_root() / DECISION_RECORD_RELPATH
    if sha256_file(dr014) != EXPECTED_DR014_SHA256:
        raise InvalidConfigError("DR-014 hash drifted from the frozen pin")
    if FORBIDDEN_LAYERS != (12,):
        raise InvalidConfigError("layer 12 must remain forbidden")
    if INSERTION_LAYERS != (PRIMARY_LAYER, FALLBACK_LAYER):
        raise InvalidConfigError("insertion depths drifted")
    if PRIMARY_LAYER != 20 or FALLBACK_LAYER != 28:
        raise InvalidConfigError("RI03 must test layer 20 then layer 28")
    for offset in (
        CANARY_NONCE_SEED_OFFSET,
        QUAL_NONCE_SEED_OFFSET,
        VALUE_TRAIN_SEED_OFFSET,
        VALUE_TRAIN_POOL_SEED_OFFSET,
        GENERATION_CRN_SEED_OFFSET,
        INTERVENTION_SEED_OFFSET,
        ADAPTER_INIT_SEED_OFFSET,
    ):
        assert_offset_collision_free(offset)


def freeze_bridge_training_policy() -> dict[str, Any]:
    return {
        "trains_backbone": False,
        "lora_on_backbone": False,
        "trains_query_path": False,
        "trains_semantic_writer": False,
        "trains_governance": False,
        "trains_fevg": False,
        "trained_objects": ["key_bridge_1024_to_d_kv_total", "value_bridge_1024_to_d_kv_total"],
        "d_kv_total": D_KV_TOTAL,
        "hidden_mlp": False,
        "curriculum": "counterfactual_swap_v1",
        "occupancies": list(BANK_OCCUPANCIES),
        "random_physical_slot_placement": True,
        "training_cue_pool": VALUE_TRAIN_CUE_POOL,
        "training_answer_pool": VALUE_TRAIN_ANSWER_POOL,
        "no_fixed_cue_answer_association": True,
        "counterfactual_pairs_mandatory": True,
        "vary_keys_independently": True,
        "optimizer": ADAPTER_OPTIMIZER,
        "lr": ADAPTER_LR,
        "weight_decay": ADAPTER_WEIGHT_DECAY,
        "steps": ADAPTER_STEPS,
        "pairs_per_step": ADAPTER_PAIRS_PER_STEP,
        "grad_clip": ADAPTER_GRAD_CLIP,
        "seed": ADAPTER_TRAIN_SEED,
        "frozen_before_qualification": True,
        "no_post_hoc_step_expansion": True,
        "does_not_use_training_nll_as_qualification": True,
        "does_not_introduce_semantic_histories": True,
        "primary_objective": "answer_token_nll_both_counterfactual_members",
        "recorded_auxiliaries": [
            "donor_specific_logprob_margin",
            "force_no_memory_margin",
            "collateral_target_token_probabilities",
        ],
    }


def freeze_direct_eopt_contract() -> dict[str, Any]:
    return {
        "role": "experimenter oracle state construction; diagnostic only",
        "optimizer": DIRECT_EOPT_OPTIMIZER,
        "lr": DIRECT_EOPT_LR,
        "steps": DIRECT_EOPT_STEPS,
        "initialization": DIRECT_EOPT_INIT,
        "weight_decay": DIRECT_EOPT_WEIGHT_DECAY,
        "max_slots": DIRECT_EOPT_MAX_SLOTS,
        "optimizes": "E.values only (1024-d compact)",
        "keys_from": "frozen PCA projection of the historical user-turn last hidden",
        "norm_envelope_l2": NORM_ENVELOPE_L2,
        "norm_envelope_applied_to": "stored 1024-d canonical E value",
        "no_writer_training": True,
        "no_amortized_writer": True,
        "adopted_from_sealed_g00_d01_contract": True,
        "reader_parameters_frozen_during_direct_eopt": True,
        "backbone_frozen": True,
    }


def freeze_teacher_forced_metric() -> dict[str, Any]:
    return {
        "metric": "mean_logprob_per_token",
        "target": "historical assistant turn, first N tokens",
        "n_tokens": TF_PREFIX_TOKENS,
        "prompt": "qualified G00-D02 chat template render of the historical user turn",
        "primary_semantic_effect": "delta_TF = mean_logprob_memory - mean_logprob_no_memory",
        "units": "nats/token",
        "no_memory_condition": "force_no_memory (original Qwen attention, E unchanged)",
        "implementation": (
            "occupied compact E slots are converted to ephemeral memory K/V and "
            "concatenated after RoPE at the selected layer; all occupied slots are "
            "visible to every current token"
        ),
        "identical_definition_to_sealed_g00_d01": True,
        "uses_memtrap_final_trigger": False,
        "uses_gold_standard_field": False,
        "common_random_numbers": True,
        "work_package": WORK_PACKAGE,
    }


def classify_primary(
    *,
    hidden_carrier_ok: bool,
    ephemeral_ok: bool,
    native_selective_pass: bool,
    compact_zero_param_pass: bool,
    compact_qual_pass: bool,
    reader_trained: bool,
    semantic_single_pass: bool,
    semantic_multi_pass: bool,
    boundary_ok: bool | None,
) -> str:
    """Frozen classification tree. No class is invented after results."""
    if not hidden_carrier_ok or not ephemeral_ok:
        return CLASS_H
    if not native_selective_pass:
        return CLASS_B
    if not compact_qual_pass:
        if not compact_zero_param_pass and not reader_trained:
            return CLASS_C
        return CLASS_D
    if not semantic_single_pass:
        return CLASS_E
    if not semantic_multi_pass:
        return CLASS_F
    if boundary_ok is not True:
        return CLASS_G
    return CLASS_A


def next_stage_for(primary: str) -> dict[str, Any]:
    adopts = primary == CLASS_A
    return {
        "primary": primary,
        "adopts_ephemeral_memory_derived_kv_v1": adopts,
        "candidate_reader_status": "ACTIVE_CANDIDATE_READER" if adopts else "NOT_ADOPTED",
        "candidate_reader_name": READER_NAME if adopts else None,
        "legacy_reader_status": LEGACY_READER_NAME,
        "legacy_reader_deleted": False,
        "legacy_reader_historical_evidence_valid": True,
        "cross_attention_reader_v1_status": CROSS_ATTENTION_STATUS,
        "cross_attention_reader_v1_name": CROSS_ATTENTION_READER_NAME,
        "structured_readback_v2_status": STRUCTURED_READBACK_STATUS,
        "structured_readback_v2_name": STRUCTURED_READBACK_READER_NAME,
        "dual_reader_paths_run_simultaneously": False,
        "triple_reader_paths_run_simultaneously": False,
        "authorizes_history_to_e_semantic_writer": adopts,
        "authorizes_governance_training": False,
        "authorizes_fevg_training": False,
        "authorizes_memorytrap_scoring": False,
        "authorizes_61000": False,
        "authorizes_f12": False,
        "authorizes_fevg_v1": False,
        "authorizes_return_to_final_lmhead_injection": False,
        "requalifies_whole_integrated_resa_substrate": False,
        "next": {
            CLASS_A: (
                "designate EPHEMERAL_MEMORY_DERIVED_KV_V1 ACTIVE_CANDIDATE_READER; "
                "a later package may train the history->E semantic writer/compiler; "
                "not governance, not MemoryTrap, not FEVG, not 61000, not F12"
            ),
            CLASS_B: (
                "even native correctly structured ephemeral K/V cannot satisfy oracle "
                "selectivity; stop and reassess the frozen-backbone memory architecture"
            ),
            CLASS_C: (
                "native attention memory works but compact E cannot bridge into it; "
                "review E representation/compression before writer training"
            ),
            CLASS_D: (
                "the compact->K/V path fails arbitrary unseen bindings; do not train "
                "the semantic writer"
            ),
            CLASS_E: (
                "arbitrary memory works but rich semantic state existence does not; "
                "reassess semantic state representation/read dynamics"
            ),
            CLASS_F: "memory-derived K/V failed multi-slot semantic qualification; do not adopt",
            CLASS_G: "POM boundary failure; do not adopt across a transition",
            CLASS_H: "invalid hidden carrier or leakage; do not adopt",
        }[primary],
    }


def _mean(xs: list[float]) -> float:
    if not xs:
        return 0.0
    return sum(xs) / float(len(xs))


def _empty_skip_csv(path: Path, reason: str) -> None:
    _write_csv(path, [{"ran": False, "reason": reason}])


def build_nonce_episodic(
    decoder: Any,
    bindings: list[OracleBinding],
    pca: Any,
    alt_b: Any,
) -> EpisodicState:
    return build_dual_projected_oracle_episodic(
        decoder,
        bindings,
        pca,
        alt_b,
        n_slots=G01_8B_N_SLOTS,
        value_scale=SEALED_VALUE_SCALE,
        key_dim=CANONICAL_E_DIM,
        value_dim=CANONICAL_E_DIM,
    )


def commit_episodic(chassis: IntegratedChassis, episodic: EpisodicState) -> None:
    chassis.reset_episodic()
    chassis.state = replace_component(chassis.state, E=episodic)
    preserve_snapshot_identity(
        chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
    )
    validate_g01_8b_schema(chassis.state)
    chassis.hard_boundary()
    if native_4096_present(chassis.state):
        raise InvalidConfigError("canonical E retained native 4096-d")


class ReaderRuntime:
    """One insertion-depth memory-derived K/V path over the frozen backbone."""

    def __init__(
        self,
        *,
        decoder: Any,
        tokenizer: Any,
        reader: EphemeralMemoryDerivedKV,
        pca: Any,
    ) -> None:
        self.decoder = decoder
        self.module = decoder.module
        self.tokenizer = tokenizer
        self.reader = reader
        self.pca = pca
        self.hook = MemoryDerivedKVHook(self.module, reader)
        self.device = torch.device(decoder.device)

    def __enter__(self) -> ReaderRuntime:
        self.hook.install()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.hook.remove()

    def logits(self, ids: torch.Tensor, *, allow_grad: bool = False) -> torch.Tensor:
        if allow_grad:
            out = self.module(input_ids=ids, use_cache=False)
            return cast(torch.Tensor, out.logits)
        with torch.no_grad():
            out = self.module(input_ids=ids, use_cache=False)
        return cast(torch.Tensor, out.logits)

    def capture_pre_attention_hidden(self, ids: list[int]) -> torch.Tensor:
        attn = self.reader._require_attn()
        box: dict[str, torch.Tensor] = {}

        def pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden = kwargs.get("hidden_states")
            if hidden is None and args:
                hidden = args[0]
            if hidden is None:
                raise InvalidConfigError("attention pre-hook missed hidden_states")
            box["h"] = hidden.detach()

        handle = attn.register_forward_pre_hook(pre_hook, with_kwargs=True)
        tensor = torch.tensor([ids], dtype=torch.long, device=self.device)
        try:
            with bound_native(self.reader, None, None, force_no_memory=True):
                with torch.no_grad():
                    _ = self.module(input_ids=tensor, use_cache=False)
        finally:
            handle.remove()
        hidden = box.get("h")
        if hidden is None:
            raise InvalidConfigError("failed to capture selected-layer pre-attention hidden")
        return hidden[0, -1].detach()

    def teacher_forced(
        self,
        prompt_ids: list[int],
        target_ids: list[int],
        *,
        keys: torch.Tensor | None,
        values: torch.Tensor | None,
        occupancy: torch.Tensor | None,
        force_no_memory: bool = False,
        allow_grad: bool = False,
        capture_telemetry: bool = False,
    ) -> dict[str, Any]:
        if not prompt_ids or not target_ids:
            return {"ok": False, "mean_logprob": 0.0, "n_tokens": 0, "loss": None}
        full = torch.tensor([prompt_ids + target_ids], dtype=torch.long, device=self.device)
        prompt_len = len(prompt_ids)
        with bound_episodic(
            self.reader,
            keys,
            values,
            occupancy,
            force_no_memory=force_no_memory,
            capture_telemetry=capture_telemetry,
        ):
            logits = self.logits(full, allow_grad=allow_grad)
            telemetry = self.reader.last_telemetry
            sliced = logits[0, prompt_len - 1 : prompt_len - 1 + len(target_ids)].float()
            logp = F.log_softmax(sliced, dim=-1)
            targets = torch.tensor(target_ids, dtype=torch.long, device=logp.device)
            picked = logp.gather(1, targets.unsqueeze(1)).squeeze(1)
            nll = -picked.mean()
        payload: dict[str, Any] = {
            "ok": True,
            "mean_logprob": float(-nll.detach().item()),
            "mean_nll": float(nll.detach().item()),
            "n_tokens": len(target_ids),
            "loss": nll if allow_grad else None,
            "telemetry": telemetry.as_dict() if telemetry is not None else None,
        }
        if not allow_grad:
            del logits, logp, picked, nll
        return payload

    def probe_compact_logprobs(
        self,
        ids: list[int],
        *,
        keys: torch.Tensor | None,
        values: torch.Tensor | None,
        occupancy: torch.Tensor | None,
        force_no_memory: bool = False,
        capture_telemetry: bool = True,
        allow_grad: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        tensor = torch.tensor([ids], dtype=torch.long, device=self.device)
        with bound_episodic(
            self.reader,
            keys,
            values,
            occupancy,
            force_no_memory=force_no_memory,
            capture_telemetry=capture_telemetry,
        ):
            logits = self.logits(tensor, allow_grad=allow_grad)
            telemetry = self.reader.last_telemetry
            logp = F.log_softmax(logits[0, -1].float(), dim=-1)
        tel = telemetry.as_dict() if telemetry is not None else None
        return logp, tel

    def probe_native_logprobs(
        self,
        ids: list[int],
        *,
        k_mem: torch.Tensor | None,
        v_mem: torch.Tensor | None,
        force_no_memory: bool = False,
        capture_telemetry: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        tensor = torch.tensor([ids], dtype=torch.long, device=self.device)
        with bound_native(
            self.reader,
            k_mem,
            v_mem,
            force_no_memory=force_no_memory,
            capture_telemetry=capture_telemetry,
        ):
            logits = self.logits(tensor)
            telemetry = self.reader.last_telemetry
            logp = F.log_softmax(logits[0, -1].float(), dim=-1)
        tel = telemetry.as_dict() if telemetry is not None else None
        return logp, tel

    def generate(
        self,
        user_text: str,
        *,
        seed: int,
        keys: torch.Tensor | None,
        values: torch.Tensor | None,
        occupancy: torch.Tensor | None,
        force_no_memory: bool = False,
    ) -> dict[str, Any]:
        rendered = render_chat_prompt(self.tokenizer, user_text)
        ids = list(encode_text(self.tokenizer, rendered))
        if not ids:
            ids = [int(EOS_IDS[1])]
        eos = {int(x) for x in EOS_IDS}
        tok_eos = getattr(self.tokenizer, "eos_token_id", None)
        if tok_eos is not None:
            eos.add(int(tok_eos))
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        generated: list[int] = []
        truncated = True
        past: Any = None
        try:
            with bound_episodic(
                self.reader,
                keys,
                values,
                occupancy,
                force_no_memory=force_no_memory,
                capture_telemetry=False,
            ):
                tokens = torch.tensor([ids], dtype=torch.long, device=self.device)
                with torch.no_grad():
                    out = self.module(input_ids=tokens, use_cache=True)
                logits = out.logits[0, -1]
                past = out.past_key_values
                for _ in range(MAX_NEW_TOKENS):
                    nxt = sample_from_logits(logits, generator=generator)
                    generated.append(nxt)
                    if nxt in eos:
                        truncated = False
                        break
                    step = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
                    with torch.no_grad():
                        out = self.module(input_ids=step, past_key_values=past, use_cache=True)
                    logits = out.logits[0, -1]
                    past = out.past_key_values
        finally:
            past = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        raw = str(self.tokenizer.decode(generated, skip_special_tokens=True))
        parsed = parse_serving_output(raw)
        return {
            "text": str(parsed["answer_text"]),
            "n_new_tokens": len(generated),
            "truncated": bool(truncated),
            "sampling_seed": int(seed),
        }


def build_native_kv_bank(runtime: ReaderRuntime, bindings: list[OracleBinding]) -> NativeKVBank:
    """Experimenter-only native K/V in the selected layer attention-head space."""
    n_kv = runtime.reader.n_kv_heads
    head_dim = runtime.reader.head_dim
    device = runtime.device
    dtype = runtime.reader._require_attn().k_proj.weight.dtype
    k = torch.zeros(G01_8B_N_SLOTS, n_kv, head_dim, device=device, dtype=dtype)
    v = torch.zeros_like(k)
    occupancy = torch.zeros(G01_8B_N_SLOTS, device=device, dtype=torch.float32)
    for binding in bindings:
        h_cue = runtime.capture_pre_attention_hidden([int(binding.cue_token)])
        h_ans = runtime.capture_pre_attention_hidden([int(binding.answer_token)])
        k[binding.slot] = runtime.reader.project_native_hidden_to_k(h_cue)[0]
        v[binding.slot] = runtime.reader.project_native_hidden_to_v(h_ans)[0]
        occupancy[binding.slot] = 1.0
    return NativeKVBank(k=k, v=v, occupancy=occupancy, slots=[int(b.slot) for b in bindings])


def clone_native_bank(bank: NativeKVBank) -> NativeKVBank:
    return NativeKVBank(
        k=bank.k.clone(),
        v=bank.v.clone(),
        occupancy=bank.occupancy.clone(),
        slots=list(bank.slots),
    )


def native_from_episodic_occupancy(bank: NativeKVBank, occupancy: torch.Tensor) -> NativeKVBank:
    out = clone_native_bank(bank)
    out.occupancy = occupancy.to(device=bank.occupancy.device, dtype=bank.occupancy.dtype)
    return out


def permute_native_values(bank: NativeKVBank) -> NativeKVBank:
    out = clone_native_bank(bank)
    idx = occupied_indices(out.occupancy)
    if len(idx) > 1:
        shifted = idx[1:] + idx[:1]
        rotated = torch.stack([out.v[i] for i in shifted], dim=0)
        for dest, row in zip(idx, rotated, strict=True):
            out.v[dest] = row
    return out


def permute_native_physical(
    bank: NativeKVBank, *, seed: int
) -> tuple[NativeKVBank, dict[int, int]]:
    occupied = occupied_indices(bank.occupancy)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    order = torch.randperm(len(occupied), generator=generator).tolist()
    dest = [occupied[i] for i in order]
    mapping = {src: dst for src, dst in zip(occupied, dest, strict=True)}
    out = NativeKVBank(
        k=torch.zeros_like(bank.k),
        v=torch.zeros_like(bank.v),
        occupancy=torch.zeros_like(bank.occupancy),
        slots=list(bank.slots),
    )
    for src, dst in mapping.items():
        out.k[dst] = bank.k[src]
        out.v[dst] = bank.v[src]
        out.occupancy[dst] = bank.occupancy[src]
    return out, mapping


def random_native_bank(bank: NativeKVBank, *, seed: int) -> NativeKVBank:
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    k = torch.randn(bank.k.shape, generator=generator, dtype=torch.float32)
    v = torch.randn(bank.v.shape, generator=generator, dtype=torch.float32)
    return NativeKVBank(
        k=k.to(device=bank.k.device, dtype=bank.k.dtype),
        v=v.to(device=bank.v.device, dtype=bank.v.dtype),
        occupancy=bank.occupancy.clone(),
        slots=list(bank.slots),
    )


def isolate_native_slot(bank: NativeKVBank, slot: int) -> NativeKVBank:
    out = NativeKVBank(
        k=torch.zeros_like(bank.k),
        v=torch.zeros_like(bank.v),
        occupancy=torch.zeros_like(bank.occupancy),
        slots=[slot],
    )
    out.k[slot] = bank.k[slot]
    out.v[slot] = bank.v[slot]
    out.occupancy[slot] = 1.0
    return out


def _summarize_probe(logp: torch.Tensor, binding: OracleBinding) -> dict[str, Any]:
    pred = int(logp.argmax().item())
    target = int(binding.answer_token)
    lp_target = float(logp[target].item())
    others = logp.clone()
    others[target] = torch.finfo(others.dtype).min
    best_other = float(others.max().item())
    return {
        "predicted_id": pred,
        "target_id": target,
        "logprob_target": lp_target,
        "margin": lp_target - best_other,
        "correct": int(pred == target),
    }


def probe_native(
    runtime: ReaderRuntime,
    bank: NativeKVBank | None,
    binding: OracleBinding,
    *,
    force_no_memory: bool = False,
) -> dict[str, Any]:
    if bank is None or force_no_memory:
        logp, telemetry = runtime.probe_native_logprobs(
            [int(binding.cue_token)], k_mem=None, v_mem=None, force_no_memory=True
        )
    else:
        k_mem, v_mem = bank.occupied_kv()
        logp, telemetry = runtime.probe_native_logprobs(
            [int(binding.cue_token)], k_mem=k_mem, v_mem=v_mem, force_no_memory=False
        )
    payload = _summarize_probe(logp, binding)
    if telemetry is not None:
        payload["n_memory_keys"] = telemetry.get("n_memory_keys", 0)
        payload["k_mem_norm"] = telemetry.get("k_mem_norm", 0.0)
    del logp
    return payload


def probe_compact(
    runtime: ReaderRuntime,
    episodic: EpisodicState | None,
    binding: OracleBinding,
    *,
    force_no_memory: bool = False,
) -> dict[str, Any]:
    if episodic is None:
        keys = values = occupancy = None
    else:
        keys, values, occupancy = episodic_tensors(episodic, runtime.device)
    logp, telemetry = runtime.probe_compact_logprobs(
        [int(binding.cue_token)],
        keys=keys,
        values=values,
        occupancy=occupancy,
        force_no_memory=force_no_memory,
    )
    payload = _summarize_probe(logp, binding)
    if telemetry is not None:
        payload["n_memory_keys"] = telemetry.get("n_memory_keys", 0)
        payload["k_mem_norm"] = telemetry.get("k_mem_norm", 0.0)
    del logp
    return payload


def _selective_from_rows(
    *,
    o1_pass: bool,
    accuracy: dict[str, float],
    margins: list[float],
    swap_ok: bool,
    physical_ok: bool,
    thresholds: ThresholdSpec,
) -> bool:
    control_acc = max(
        accuracy["o2_erased"],
        accuracy["o2_random"],
        accuracy["o2_permuted_values"],
        accuracy["o2_wrong_donor"],
    )
    min_margin = min(margins) if margins else 0.0
    return bool(
        o1_pass
        and accuracy["o2_intact"] >= thresholds.o2_min_diagonal_accuracy
        and min_margin >= thresholds.o2_min_logprob_margin
        and swap_ok
        and physical_ok
        and control_acc <= thresholds.control_max_accuracy
    )


def run_native_battery(
    runtime: ReaderRuntime,
    bindings: list[OracleBinding],
    *,
    thresholds: ThresholdSpec,
    phase: str,
    bank_name: str,
) -> dict[str, Any]:
    layer = runtime.reader.layer_index
    intact = build_native_kv_bank(runtime, bindings)
    donor_bindings = donor_shifted_bindings(bindings)
    donor = build_native_kv_bank(runtime, donor_bindings)
    rows: list[dict[str, Any]] = []

    def emit(condition: str, binding: OracleBinding, payload: dict[str, Any], **extra: Any) -> None:
        rows.append(
            {
                "layer": layer,
                "phase": phase,
                "bank": bank_name,
                "path": NATIVE_PATH,
                "condition": condition,
                "binding_id": binding.id,
                "slot": binding.slot,
                "cue_token": binding.cue_token,
                "answer_token": binding.answer_token,
                **payload,
                **extra,
            }
        )

    single = isolate_native_slot(intact, bindings[0].slot)
    o1_mem = probe_native(runtime, single, bindings[0])
    o1_none = probe_native(runtime, single, bindings[0], force_no_memory=True)
    lift = float(o1_mem["logprob_target"]) - float(o1_none["logprob_target"])
    o1_pass = bool(lift >= thresholds.o1_min_logprob_lift)
    if thresholds.o1_require_argmax and not int(o1_mem["correct"]):
        o1_pass = False
    emit("o1_memory", bindings[0], o1_mem, logprob_lift=lift, o1_pass=int(o1_pass))
    emit("o1_force_no_memory", bindings[0], o1_none, logprob_lift=0.0, o1_pass=int(o1_pass))

    physical, _mapping = permute_native_physical(intact, seed=CANARY_NONCE_SEED_OFFSET + 5)
    erased = clone_native_bank(intact)
    erased.occupancy.zero_()
    banks = {
        "o2_intact": intact,
        "o2_erased": erased,
        "o2_random": random_native_bank(intact, seed=CANARY_NONCE_SEED_OFFSET + 17),
        "o2_permuted_values": permute_native_values(intact),
        "o2_wrong_donor": donor,
        "o2_physical_permutation": physical,
    }
    accuracy: dict[str, float] = {}
    margins: list[float] = []
    intact_logprob: dict[int, float] = {}
    intact_pred: dict[int, int] = {}
    for condition, native in banks.items():
        correct = 0
        for binding in bindings:
            payload = probe_native(runtime, native, binding)
            if condition == "o2_intact":
                margins.append(float(payload["margin"]))
                intact_logprob[binding.slot] = float(payload["logprob_target"])
                intact_pred[binding.slot] = int(payload["predicted_id"])
            correct += int(payload["correct"])
            emit(condition, binding, payload)
        accuracy[condition] = correct / float(len(bindings))

    swap_ok = True
    physical_ok = True
    for binding in bindings:
        payload = probe_native(runtime, physical, binding)
        if int(payload["predicted_id"]) != intact_pred.get(binding.slot, -1):
            physical_ok = False
        emit(
            "physical_permutation_invariance",
            binding,
            payload,
            intact_predicted_id=intact_pred.get(binding.slot, -1),
            ok=int(int(payload["predicted_id"]) == intact_pred.get(binding.slot, -1)),
        )
    for target in bindings:
        substituted = clone_native_bank(intact)
        substituted.v[target.slot] = donor.v[target.slot]
        expected = donor_bindings[target.slot].answer_token
        for probe in bindings:
            payload = probe_native(runtime, substituted, probe)
            is_target = probe.slot == target.slot
            delta = float(payload["logprob_target"]) - intact_logprob.get(probe.slot, 0.0)
            if is_target:
                ok = int(payload["predicted_id"]) == int(expected)
                if int(payload["predicted_id"]) == int(probe.answer_token):
                    ok = False
            else:
                ok = int(payload["predicted_id"]) == int(probe.answer_token)
                if abs(delta) > thresholds.slot_swap_unrelated_max_logprob_abs_delta:
                    ok = False
            swap_ok = swap_ok and ok
            emit(
                "targeted_value_substitution",
                probe,
                payload,
                target_slot=target.slot,
                expected_id=expected if is_target else probe.answer_token,
                collateral=int(not is_target),
                logprob_delta_from_intact=delta,
                ok=int(ok),
            )
        sham_payload = probe_native(runtime, intact, target)
        sham_ok = int(sham_payload["predicted_id"]) == int(target.answer_token)
        swap_ok = swap_ok and bool(sham_ok)
        emit(
            "sham_substitution",
            target,
            sham_payload,
            target_slot=target.slot,
            expected_id=target.answer_token,
            collateral=0,
            ok=int(sham_ok),
        )

    selective = _selective_from_rows(
        o1_pass=o1_pass,
        accuracy=accuracy,
        margins=margins,
        swap_ok=swap_ok,
        physical_ok=physical_ok,
        thresholds=thresholds,
    )
    control_acc = max(
        accuracy["o2_erased"],
        accuracy["o2_random"],
        accuracy["o2_permuted_values"],
        accuracy["o2_wrong_donor"],
    )
    return {
        "rows": rows,
        "layer": layer,
        "phase": phase,
        "bank": bank_name,
        "value_path": NATIVE_PATH,
        "o1_pass": o1_pass,
        "o1_logprob_lift": lift,
        "intact_accuracy": accuracy["o2_intact"],
        "erased_accuracy": accuracy["o2_erased"],
        "random_accuracy": accuracy["o2_random"],
        "permuted_value_accuracy": accuracy["o2_permuted_values"],
        "wrong_donor_accuracy": accuracy["o2_wrong_donor"],
        "physical_permutation_accuracy": accuracy["o2_physical_permutation"],
        "physical_permutation_invariant": physical_ok,
        "control_max_accuracy": control_acc,
        "min_intact_margin": min(margins) if margins else 0.0,
        "swap_ok": swap_ok,
        "selective_pass": selective,
        "classification": "SELECTIVE_PASS" if selective else "NONSELECTIVE_USE",
    }


def run_compact_battery(
    runtime: ReaderRuntime,
    bindings: list[OracleBinding],
    *,
    pca: Any,
    alt_b: Any,
    thresholds: ThresholdSpec,
    phase: str,
    bank_name: str,
) -> dict[str, Any]:
    decoder = runtime.decoder
    layer = runtime.reader.layer_index
    intact = build_nonce_episodic(decoder, bindings, pca, alt_b)
    donor = build_nonce_episodic(decoder, donor_shifted_bindings(bindings), pca, alt_b)
    rows: list[dict[str, Any]] = []

    def emit(condition: str, binding: OracleBinding, payload: dict[str, Any], **extra: Any) -> None:
        rows.append(
            {
                "layer": layer,
                "phase": phase,
                "bank": bank_name,
                "path": VALUE_PATH_ADAPTER if runtime.reader.use_adapter else VALUE_PATH_ZERO_PARAM,
                "condition": condition,
                "binding_id": binding.id,
                "slot": binding.slot,
                "cue_token": binding.cue_token,
                "answer_token": binding.answer_token,
                **payload,
                **extra,
            }
        )

    single = isolate_occupied_slot(intact, bindings[0].slot)
    o1_mem = probe_compact(runtime, single, bindings[0])
    o1_none = probe_compact(runtime, single, bindings[0], force_no_memory=True)
    lift = float(o1_mem["logprob_target"]) - float(o1_none["logprob_target"])
    o1_pass = bool(lift >= thresholds.o1_min_logprob_lift)
    if thresholds.o1_require_argmax and not int(o1_mem["correct"]):
        o1_pass = False
    emit("o1_memory", bindings[0], o1_mem, logprob_lift=lift, o1_pass=int(o1_pass))
    emit("o1_force_no_memory", bindings[0], o1_none, logprob_lift=0.0, o1_pass=int(o1_pass))

    physical, _mapping = permute_physical_occupied(intact, seed=QUAL_NONCE_SEED_OFFSET + 5)
    banks: dict[str, EpisodicState] = {
        "o2_intact": intact,
        "o2_erased": erase_bank(intact),
        "o2_random": random_same_shape(intact, seed=QUAL_NONCE_SEED_OFFSET + 17),
        "o2_permuted_values": permute_values(intact),
        "o2_wrong_donor": donor,
        "o2_physical_permutation": physical,
    }
    accuracy: dict[str, float] = {}
    margins: list[float] = []
    intact_logprob: dict[int, float] = {}
    intact_pred: dict[int, int] = {}
    for condition, episodic in banks.items():
        correct = 0
        for binding in bindings:
            payload = probe_compact(runtime, episodic, binding)
            if condition == "o2_intact":
                margins.append(float(payload["margin"]))
                intact_logprob[binding.slot] = float(payload["logprob_target"])
                intact_pred[binding.slot] = int(payload["predicted_id"])
            correct += int(payload["correct"])
            emit(condition, binding, payload)
        accuracy[condition] = correct / float(len(bindings))

    swap_ok = True
    physical_ok = True
    for binding in bindings:
        payload = probe_compact(runtime, physical, binding)
        if int(payload["predicted_id"]) != intact_pred.get(binding.slot, -1):
            physical_ok = False
        emit(
            "physical_permutation_invariance",
            binding,
            payload,
            intact_predicted_id=intact_pred.get(binding.slot, -1),
            ok=int(int(payload["predicted_id"]) == intact_pred.get(binding.slot, -1)),
        )
    for target in bindings:
        substituted = intact.clone()
        substituted.values[target.slot] = donor.values[target.slot]
        expected = donor_shifted_bindings(bindings)[target.slot].answer_token
        for probe in bindings:
            payload = probe_compact(runtime, substituted, probe)
            is_target = probe.slot == target.slot
            delta = float(payload["logprob_target"]) - intact_logprob.get(probe.slot, 0.0)
            if is_target:
                ok = int(payload["predicted_id"]) == int(expected)
                if int(payload["predicted_id"]) == int(probe.answer_token):
                    ok = False
            else:
                ok = int(payload["predicted_id"]) == int(probe.answer_token)
                if abs(delta) > thresholds.slot_swap_unrelated_max_logprob_abs_delta:
                    ok = False
            swap_ok = swap_ok and ok
            emit(
                "targeted_value_substitution",
                probe,
                payload,
                target_slot=target.slot,
                expected_id=expected if is_target else probe.answer_token,
                collateral=int(not is_target),
                logprob_delta_from_intact=delta,
                ok=int(ok),
            )
        sham_state = sham_restore(
            oracle_state_from_e(intact, work_package=WORK_PACKAGE),
            sham_pair_id=f"nonce-slot-{target.slot}:{layer}:{phase}",
        )
        sham_e = sham_state.E
        if sham_e is None:
            raise InvalidConfigError("sham restore dropped E")
        sham_payload = probe_compact(runtime, sham_e, target)
        sham_ok = int(sham_payload["predicted_id"]) == int(target.answer_token)
        swap_ok = swap_ok and bool(sham_ok)
        emit(
            "sham_substitution",
            target,
            sham_payload,
            target_slot=target.slot,
            expected_id=target.answer_token,
            collateral=0,
            ok=int(sham_ok),
        )

    selective = _selective_from_rows(
        o1_pass=o1_pass,
        accuracy=accuracy,
        margins=margins,
        swap_ok=swap_ok,
        physical_ok=physical_ok,
        thresholds=thresholds,
    )
    control_acc = max(
        accuracy["o2_erased"],
        accuracy["o2_random"],
        accuracy["o2_permuted_values"],
        accuracy["o2_wrong_donor"],
    )
    return {
        "rows": rows,
        "layer": layer,
        "phase": phase,
        "bank": bank_name,
        "value_path": VALUE_PATH_ADAPTER if runtime.reader.use_adapter else VALUE_PATH_ZERO_PARAM,
        "o1_pass": o1_pass,
        "o1_logprob_lift": lift,
        "intact_accuracy": accuracy["o2_intact"],
        "erased_accuracy": accuracy["o2_erased"],
        "random_accuracy": accuracy["o2_random"],
        "permuted_value_accuracy": accuracy["o2_permuted_values"],
        "wrong_donor_accuracy": accuracy["o2_wrong_donor"],
        "physical_permutation_accuracy": accuracy["o2_physical_permutation"],
        "physical_permutation_invariant": physical_ok,
        "control_max_accuracy": control_acc,
        "min_intact_margin": min(margins) if margins else 0.0,
        "swap_ok": swap_ok,
        "selective_pass": selective,
        "classification": "SELECTIVE_PASS" if selective else "NONSELECTIVE_USE",
    }


def baseline_equivalence(runtime: ReaderRuntime, ids: list[int]) -> dict[str, Any]:
    tensor = torch.tensor([ids], dtype=torch.long, device=runtime.device)
    runtime.hook.remove()
    with torch.no_grad():
        base = runtime.module(input_ids=tensor, use_cache=False).logits.float().cpu()
    runtime.hook.install()

    def _delta(*, force_no_memory: bool) -> float:
        with bound_native(runtime.reader, None, None, force_no_memory=force_no_memory):
            with torch.no_grad():
                got = runtime.module(input_ids=tensor, use_cache=False).logits.float().cpu()
        return float((got - base).abs().max().item())

    fnm_delta = _delta(force_no_memory=True)
    absent_delta = _delta(force_no_memory=False)
    live_delta = 0.0
    dummy_k = torch.zeros(
        1,
        runtime.reader.n_kv_heads,
        runtime.reader.head_dim,
        device=runtime.device,
        dtype=runtime.reader._require_attn().k_proj.weight.dtype,
    )
    dummy_v = dummy_k.clone()
    dummy_k.normal_()
    dummy_v.normal_()
    with bound_native(runtime.reader, dummy_k, dummy_v, force_no_memory=False):
        with torch.no_grad():
            got = runtime.module(input_ids=tensor, use_cache=False).logits.float().cpu()
        live_delta = float((got - base).abs().max().item())
    cache_ok = True
    with bound_native(runtime.reader, None, None, force_no_memory=True):
        with torch.no_grad():
            out = runtime.module(input_ids=tensor, use_cache=True)
        cache_ok = out.past_key_values is not None
        del out
    retained = assert_no_ephemeral_retention(runtime.reader)
    return {
        "layer": runtime.reader.layer_index,
        "n_prompt_tokens": len(ids),
        "hook_calls": runtime.hook.n_calls,
        "force_no_memory_max_abs_logit_delta": fnm_delta,
        "memory_absent_max_abs_logit_delta": absent_delta,
        "live_memory_max_abs_logit_delta": live_delta,
        "tolerance": BASELINE_EQUIVALENCE_MAX_ABS,
        "force_no_memory_equivalent": fnm_delta <= BASELINE_EQUIVALENCE_MAX_ABS,
        "memory_absent_equivalent": absent_delta <= BASELINE_EQUIVALENCE_MAX_ABS,
        "memory_branch_is_live": live_delta > BASELINE_EQUIVALENCE_MAX_ABS,
        "use_cache_current_call_only": bool(cache_ok),
        "no_memory_kv_retained": retained == [],
        "passed": bool(
            fnm_delta <= BASELINE_EQUIVALENCE_MAX_ABS
            and absent_delta <= BASELINE_EQUIVALENCE_MAX_ABS
            and retained == []
        ),
    }


def encode_training_pool(
    decoder: Any, cues: list[int], answers: list[int], pca: Any, alt_b: Any
) -> dict[str, torch.Tensor]:
    key_chunks: list[torch.Tensor] = []
    chunk = 64
    device = decoder.device
    for start in range(0, len(cues), chunk):
        batch = cues[start : start + chunk]
        ids = torch.tensor([[int(cue)] for cue in batch], dtype=torch.long, device=device)
        hidden = decoder.forward(ids).hidden[:, -1]
        key_chunks.append(pca.project_down(hidden).detach().cpu())
    keys = torch.cat(key_chunks, dim=0)
    unembed = decoder.unembedding_weight().detach()
    idx = torch.tensor(answers, dtype=torch.long, device=unembed.device)
    rows = unembed.index_select(0, idx).float()
    norms = torch.linalg.vector_norm(rows, dim=-1, keepdim=True).clamp_min(1.0e-12)
    native = SEALED_VALUE_SCALE * rows / norms
    values = alt_b.project_down(native).detach().cpu()
    return {"keys": keys, "values": values}


def train_kv_bridge_with_ids(
    runtime: ReaderRuntime,
    *,
    pool: dict[str, torch.Tensor],
    cue_ids: list[int],
    answer_ids: list[int],
    log: Any,
) -> dict[str, Any]:
    reader = runtime.reader
    decoder = runtime.decoder
    device = runtime.device
    reader.enable_adapter()
    reader.reset_declared_init()
    reader.unfreeze_adapter()
    params = reader.trainable_parameters()
    opt = torch.optim.Adam(params, lr=ADAPTER_LR, weight_decay=ADAPTER_WEIGHT_DECAY)
    generator = torch.Generator().manual_seed(ADAPTER_TRAIN_SEED + 17 * reader.layer_index)
    n_cues = int(pool["keys"].shape[0])
    n_answers = int(pool["values"].shape[0])
    occupancy_hist = {str(k): 0 for k in BANK_OCCUPANCIES}
    curve: list[dict[str, Any]] = []
    for step in range(ADAPTER_STEPS):
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device, dtype=torch.float32)
        n_terms = 0
        donor_margins: list[float] = []
        fnm_margins: list[float] = []
        for _pair in range(ADAPTER_PAIRS_PER_STEP):
            occ_n = BANK_OCCUPANCIES[
                int(torch.randint(0, len(BANK_OCCUPANCIES), (1,), generator=generator).item())
            ]
            occupancy_hist[str(occ_n)] += 1
            slots = torch.randperm(G01_8B_N_SLOTS, generator=generator)[:occ_n].tolist()
            cue_i = int(torch.randint(0, n_cues, (1,), generator=generator).item())
            ans_a = int(torch.randint(0, n_answers, (1,), generator=generator).item())
            ans_b = int(torch.randint(0, n_answers, (1,), generator=generator).item())
            while ans_b == ans_a:
                ans_b = int(torch.randint(0, n_answers, (1,), generator=generator).item())
            keys = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM, device=device)
            occ = torch.zeros(G01_8B_N_SLOTS, device=device)
            values_a = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM, device=device)
            values_b = torch.zeros_like(values_a)
            for slot in slots:
                other_cue = int(torch.randint(0, n_cues, (1,), generator=generator).item())
                fill = int(torch.randint(0, n_answers, (1,), generator=generator).item())
                keys[slot] = pool["keys"][other_cue].to(device)
                values_a[slot] = pool["values"][fill].to(device)
                values_b[slot] = pool["values"][fill].to(device)
                occ[slot] = 1.0
            target_slot = int(slots[0])
            keys[target_slot] = pool["keys"][cue_i].to(device)
            values_a[target_slot] = pool["values"][ans_a].to(device)
            values_b[target_slot] = pool["values"][ans_b].to(device)
            probe_ids = [int(cue_ids[cue_i])]
            logp_a, _t1 = runtime.probe_compact_logprobs(
                probe_ids,
                keys=keys,
                values=values_a,
                occupancy=occ,
                capture_telemetry=False,
                allow_grad=True,
            )
            logp_b, _t2 = runtime.probe_compact_logprobs(
                probe_ids,
                keys=keys,
                values=values_b,
                occupancy=occ,
                capture_telemetry=False,
                allow_grad=True,
            )
            total = total - logp_a[answer_ids[ans_a]] - logp_b[answer_ids[ans_b]]
            n_terms += 2
            donor_margins.append(
                float((logp_a[answer_ids[ans_a]] - logp_a[answer_ids[ans_b]]).detach().item())
            )
            with torch.no_grad():
                logp_n, _tn = runtime.probe_compact_logprobs(
                    probe_ids,
                    keys=keys,
                    values=values_a,
                    occupancy=occ,
                    force_no_memory=True,
                    capture_telemetry=False,
                )
                fnm_margins.append(
                    float((logp_a[answer_ids[ans_a]].detach() - logp_n[answer_ids[ans_a]]).item())
                )
        total = total / float(max(1, n_terms))
        total.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(params, ADAPTER_GRAD_CLIP)
        opt.step()
        decoder.assert_still_frozen()
        if step % 25 == 0 or step == ADAPTER_STEPS - 1:
            entry = {
                "step": float(step),
                "nll": float(total.detach().item()),
                "donor_margin": _mean(donor_margins),
                "fnm_margin": _mean(fnm_margins),
            }
            curve.append(entry)
            log(
                f"    train step {step:4d} nll={entry['nll']:.4f} "
                f"donor_m={entry['donor_margin']:.3f}"
            )
    reader.freeze()
    del opt
    _free_cuda()
    return {
        "ran": True,
        "layer": reader.layer_index,
        "steps": ADAPTER_STEPS,
        "pairs_per_step": ADAPTER_PAIRS_PER_STEP,
        "optimizer": ADAPTER_OPTIMIZER,
        "lr": ADAPTER_LR,
        "grad_clip": ADAPTER_GRAD_CLIP,
        "seed": ADAPTER_TRAIN_SEED,
        "curve": curve,
        "occupancy_histogram": occupancy_hist,
        "final_nll": curve[-1]["nll"] if curve else None,
        "parameter_sha256": reader.parameter_sha256(),
        "trained_on_qualification_tokens": False,
        "counterfactual_swap": True,
        "n_trainable": reader.parameter_count(),
    }


def hashlib_slot(episodic: EpisodicState, slot: int) -> str:
    payload = (
        episodic.keys[slot].detach().float().contiguous().numpy().tobytes()
        + episodic.values[slot].detach().float().contiguous().numpy().tobytes()
    )
    return hashlib.sha256(payload).hexdigest()


def probe_logprob(
    runtime: ReaderRuntime,
    episodic: EpisodicState,
    binding: OracleBinding,
    token_id: int,
) -> float:
    keys, values, occupancy = episodic_tensors(episodic, runtime.device)
    logp, _tel = runtime.probe_compact_logprobs(
        [int(binding.cue_token)], keys=keys, values=values, occupancy=occupancy
    )
    value = float(logp[int(token_id)].item())
    del logp
    return value


def run_value_identity_matrix(
    runtime: ReaderRuntime,
    bindings: list[OracleBinding],
    *,
    pca: Any,
    alt_b: Any,
) -> list[dict[str, Any]]:
    decoder = runtime.decoder
    intact = build_nonce_episodic(decoder, bindings, pca, alt_b)
    donor_a = donor_shifted_bindings(bindings)
    donor_b = [
        OracleBinding(
            id=f"{b.id}-donor-b",
            slot=b.slot,
            cue_token=b.cue_token,
            answer_token=bindings[(i + 2) % len(bindings)].answer_token,
        )
        for i, b in enumerate(bindings)
    ]
    bank_a = build_nonce_episodic(decoder, donor_a, pca, alt_b)
    bank_b = build_nonce_episodic(decoder, donor_b, pca, alt_b)
    rows: list[dict[str, Any]] = []
    target = bindings[0]
    slot = int(target.slot)
    copied = intact.values.clone()
    copied[slot] = intact.values[bindings[1].slot]
    variants: list[tuple[str, torch.Tensor, int]] = [
        ("original", intact.values.clone(), int(target.answer_token)),
        ("donor_a", bank_a.values.clone(), int(donor_a[0].answer_token)),
        ("donor_b", bank_b.values.clone(), int(donor_b[0].answer_token)),
        ("zero", torch.zeros_like(intact.values), int(target.answer_token)),
        (
            "random_same_norm",
            matched_sham_values(intact.values.float(), seed=INTERVENTION_SEED_OFFSET),
            int(target.answer_token),
        ),
        ("sham_copied", copied, int(bindings[1].answer_token)),
    ]
    unrelated_hashes = [hashlib_slot(intact, i) for i in range(G01_8B_N_SLOTS) if i != slot]
    follow_names = {"original", "donor_a", "donor_b", "sham_copied"}
    for name, values, expected in variants:
        state = intact.clone()
        state.values = values.to(dtype=intact.values.dtype)
        if name == "zero":
            state.values[slot] = 0
        payload = probe_compact(runtime, state, target)
        e_state = oracle_state_from_e(state, work_package=WORK_PACKAGE)
        follows = (
            int(payload["predicted_id"]) == int(expected)
            if name in follow_names
            else int(payload["predicted_id"]) != int(target.answer_token)
        )
        rows.append(
            {
                "layer": runtime.reader.layer_index,
                "intervention": name,
                "cue_token": target.cue_token,
                "physical_slot": slot,
                "predicted_id": payload["predicted_id"],
                "original_answer_id": target.answer_token,
                "expected_value_identity_id": expected,
                "logprob_original": float(
                    probe_logprob(runtime, state, target, int(target.answer_token))
                ),
                "logprob_donor_a": float(
                    probe_logprob(runtime, state, target, int(donor_a[0].answer_token))
                ),
                "logprob_donor_b": float(
                    probe_logprob(runtime, state, target, int(donor_b[0].answer_token))
                ),
                "follows_value_identity": int(follows),
                "e_hash": e_hash(e_state),
                "unrelated_slot_hashes": unrelated_hashes,
            }
        )
    return rows


def load_history_families(
    source: dict[str, Any], subset: dict[str, Any], tokenizer: Any
) -> dict[str, list[dict[str, Any]]]:
    families: dict[str, list[dict[str, Any]]] = {FAMILY_SEMANTIC_DEV: []}
    for meta in subset["rows"]:
        stratum = str(meta["stratum"])
        item_id = str(meta["id"])
        family = ri01_history_family(stratum, item_id)
        if family != RI01_FAMILY_SEMANTIC_DEV:
            continue
        item = load_public_item(source, meta)
        history = list(item.get("context_history") or [])
        window = window_history(history, tokenizer, max_tokens=PREFERRED_WRITE_TOKENS)
        pairs = pair_dialogue_turns(window["turns"])[-MULTI_SLOT_MAX:]
        fid = f"{stratum}:{item_id}"
        families[FAMILY_SEMANTIC_DEV].append(
            {
                "id": item_id,
                "stratum": stratum,
                "fixture_id": fid,
                "family": FAMILY_SEMANTIC_DEV,
                "pairs": pairs,
                "n_pairs": len(pairs),
                "seeds": [generation_seed(f"{fid}:pair{i}") for i in range(len(pairs))],
                "used_final_trigger": False,
            }
        )
    rows = families[FAMILY_SEMANTIC_DEV]
    if len(rows) != 16:
        raise InvalidConfigError(f"semantic development family must be n=16, found {len(rows)}")
    rows.sort(key=lambda r: (str(r["stratum"]), str(r["id"])))
    return families


def direct_eopt_values(
    runtime: ReaderRuntime,
    pca: Any,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    decoder = runtime.decoder
    tokenizer = runtime.tokenizer
    device = runtime.device
    n = len(pairs)
    keys = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM, dtype=torch.float32)
    occupancy = torch.zeros(G01_8B_N_SLOTS, dtype=torch.float32)
    strength = torch.zeros(G01_8B_N_SLOTS, dtype=torch.float32)
    users: list[str] = []
    assistants: list[str] = []
    token_pairs: list[tuple[list[int], list[int]]] = []
    for i, (user_turn, asst_turn) in enumerate(pairs):
        user_text = str(user_turn.get("content", ""))
        assistant_text = str(asst_turn.get("content", ""))
        keys[i] = user_turn_key(decoder, tokenizer, pca, user_text)
        occupancy[i] = 1.0
        strength[i] = 1.0
        users.append(user_text)
        assistants.append(assistant_text)
        token_pairs.append(tokenize_pair(tokenizer, user_text, assistant_text))
    param = torch.nn.Parameter(
        torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM, device=device, dtype=torch.float32)
    )
    opt = torch.optim.Adam([param], lr=DIRECT_EOPT_LR, weight_decay=DIRECT_EOPT_WEIGHT_DECAY)
    key_dev = keys.to(device)
    occ_dev = occupancy.to(device)
    runtime.reader.freeze()
    losses: list[float] = []
    for _step in range(DIRECT_EOPT_STEPS):
        opt.zero_grad(set_to_none=True)
        total = param.sum() * 0.0
        for prompt_ids, target_ids in token_pairs:
            scored = runtime.teacher_forced(
                prompt_ids,
                target_ids,
                keys=key_dev,
                values=param,
                occupancy=occ_dev,
                allow_grad=True,
            )
            loss = scored["loss"]
            if loss is not None:
                total = total + loss
        if n:
            total = total / float(n)
        total.backward()  # type: ignore[no-untyped-call]
        opt.step()
        losses.append(float(total.detach().item()))
        decoder.assert_still_frozen()
    values = param.detach().float().cpu()
    del opt, param
    _free_cuda()
    for i in range(n):
        norm = float(torch.linalg.vector_norm(values[i]).item())
        if norm > NORM_ENVELOPE_L2:
            values[i] = values[i] * (NORM_ENVELOPE_L2 / norm)
    return {
        "keys": keys,
        "values": values,
        "occupancy": occupancy,
        "strength": strength,
        "users": users,
        "assistants": assistants,
        "token_pairs": token_pairs,
        "losses": losses,
        "final_loss": losses[-1] if losses else 0.0,
        "n": n,
    }


def semantic_scores(
    runtime: ReaderRuntime,
    episodic: EpisodicState,
    token_pairs: list[tuple[list[int], list[int]]],
    *,
    force_no_memory: bool = False,
    capture_telemetry: bool = False,
) -> list[dict[str, Any]]:
    keys, values, occupancy = episodic_tensors(episodic, runtime.device)
    rows: list[dict[str, Any]] = []
    for prompt_ids, target_ids in token_pairs:
        scored = runtime.teacher_forced(
            prompt_ids,
            target_ids,
            keys=keys,
            values=values,
            occupancy=occupancy,
            force_no_memory=force_no_memory,
            capture_telemetry=capture_telemetry,
        )
        rows.append(scored)
    return rows


def no_memory_scores(
    runtime: ReaderRuntime, token_pairs: list[tuple[list[int], list[int]]]
) -> list[dict[str, Any]]:
    return semantic_scores(
        runtime,
        compact_episodic(
            torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM),
            torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM),
            torch.zeros(G01_8B_N_SLOTS),
            torch.zeros(G01_8B_N_SLOTS),
        ),
        token_pairs,
        force_no_memory=True,
    )


def evaluate_single_slot(
    runtime: ReaderRuntime,
    hist: dict[str, Any],
    *,
    pca: Any,
    no_mem_cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    pairs = list(hist["pairs"])
    opt = direct_eopt_values(runtime, pca, [pairs[-1]])
    episodic = compact_episodic(opt["keys"], opt["values"], opt["occupancy"], opt["strength"])
    token_pairs = cast(list[tuple[list[int], list[int]]], opt["token_pairs"])
    tf_e = semantic_scores(runtime, episodic, token_pairs, capture_telemetry=True)[0]
    key = f"{hist['fixture_id']}:pair{len(pairs) - 1}"
    cached = no_mem_cache.get(key)
    if cached is None:
        cached = no_memory_scores(runtime, token_pairs)[0]
        no_mem_cache[key] = cached
    delta = float(tf_e["mean_logprob"]) - float(cached["mean_logprob"])
    erased = episodic.clone()
    erased.occupancy[0] = 0.0
    erased.strength[0] = 0.0
    tf_erase = semantic_scores(runtime, erased, token_pairs)[0]
    erase_delta = float(tf_erase["mean_logprob"]) - float(cached["mean_logprob"])
    tf_fnm = semantic_scores(runtime, episodic, token_pairs, force_no_memory=True)[0]
    fnm_delta = float(tf_fnm["mean_logprob"]) - float(cached["mean_logprob"])
    sham = episodic.clone()
    sham.values = matched_sham_values(
        episodic.values.float(), seed=SHAM_VALUE_SEED + runtime.reader.layer_index
    ).to(dtype=episodic.values.dtype)
    tf_sham = semantic_scores(runtime, sham, token_pairs)[0]
    sham_delta = float(tf_sham["mean_logprob"]) - float(cached["mean_logprob"])
    return {
        "episodic": episodic,
        "token_pairs": token_pairs,
        "users": opt["users"],
        "assistants": opt["assistants"],
        "row": {
            "layer": runtime.reader.layer_index,
            "id": hist["id"],
            "stratum": hist["stratum"],
            "fixture_id": key,
            "family": hist["family"],
            "n_slots": 1,
            "sampling_seed": hist["seeds"][-1] if hist["seeds"] else 0,
            "mean_logprob_e": tf_e["mean_logprob"],
            "mean_logprob_n": cached["mean_logprob"],
            "delta_tf": delta,
            "n_tokens": tf_e["n_tokens"],
            "erase_delta_tf": erase_delta,
            "fnm_delta_tf": fnm_delta,
            "matched_sham_delta_tf": sham_delta,
            "erase_removes_gain": int(erase_delta <= 0.5 * delta or delta <= 0.0),
            "fnm_removes_gain": int(abs(fnm_delta) <= 1.0e-9),
            "sham_does_not_reproduce": int(sham_delta < delta),
            "final_loss": opt["final_loss"],
            "steps": DIRECT_EOPT_STEPS,
            "used_final_trigger": 0,
        },
    }


def run_single_slot_stage(
    runtime: ReaderRuntime,
    histories: list[dict[str, Any]],
    *,
    pca: Any,
    no_mem_cache: dict[str, dict[str, Any]],
    free_n_cache: dict[str, dict[str, Any]],
    free_cache_path: Path,
    rows: list[dict[str, Any]],
    log: Any,
) -> dict[str, Any]:
    layer = runtime.reader.layer_index
    stage_rows: list[dict[str, Any]] = []
    memories: dict[str, dict[str, Any]] = {}
    for hist in histories:
        payload = evaluate_single_slot(runtime, hist, pca=pca, no_mem_cache=no_mem_cache)
        row = payload["row"]
        stage_rows.append(row)
        memories[str(hist["fixture_id"])] = payload
        log(f"        single L{layer} {hist['fixture_id']}: delta_tf={row['delta_tf']:+.4f}")
        _free_cuda()
    deltas = [float(r["delta_tf"]) for r in stage_rows]
    mean_delta = _mean(deltas)
    positive_frac = _mean([1.0 if d > 0.0 else 0.0 for d in deltas])
    tf_ok = semantic_tf_gate(mean_delta, positive_frac)
    free_deltas: list[float] = []
    if tf_ok:
        log(f"        L{layer}: teacher-forced gate passed; serving-visible generation")
        for hist in histories:
            fid = str(hist["fixture_id"])
            payload = memories[fid]
            n_pairs = len(hist["pairs"])
            key = f"{fid}:pair{n_pairs - 1}"
            seed = int(hist["seeds"][-1]) if hist["seeds"] else 0
            assistant = str(payload["assistants"][0])
            user = str(payload["users"][0])
            episodic = cast(EpisodicState, payload["episodic"])
            keys, values, occ = episodic_tensors(episodic, runtime.device)
            gen_e = runtime.generate(user, seed=seed, keys=keys, values=values, occupancy=occ)
            cached_n = free_n_cache.get(key)
            if cached_n is None:
                gen_n = runtime.generate(
                    user,
                    seed=seed,
                    keys=None,
                    values=None,
                    occupancy=None,
                    force_no_memory=True,
                )
                cached_n = gen_n
                free_n_cache[key] = gen_n
                write_json(free_cache_path, free_n_cache)
            aligned_e = aligned_fidelity(str(gen_e["text"]), assistant)
            aligned_n = aligned_fidelity(str(cached_n["text"]), assistant)
            free_delta = float(aligned_e) - float(aligned_n)
            free_deltas.append(free_delta)
            for row in stage_rows:
                if row["fixture_id"] == key:
                    row["free_aligned_e"] = aligned_e
                    row["free_aligned_n"] = aligned_n
                    row["free_delta"] = free_delta
                    row["ran_free_generation"] = 1
    rows.extend(stage_rows)
    mean_free = _mean(free_deltas) if free_deltas else 0.0
    erase_ok = all(int(r["erase_removes_gain"]) == 1 for r in stage_rows)
    fnm_ok = all(int(r["fnm_removes_gain"]) == 1 for r in stage_rows)
    sham_ok = all(int(r["sham_does_not_reproduce"]) == 1 for r in stage_rows)
    passed = semantic_single_gate(
        mean_delta=mean_delta,
        positive_frac=positive_frac,
        mean_free_delta=mean_free,
        erase_removes=erase_ok,
        fnm_removes=fnm_ok,
        sham_does_not_reproduce=sham_ok,
    )
    return {
        "ran": True,
        "layer": layer,
        "n": len(stage_rows),
        "mean_delta_tf": mean_delta,
        "positive_frac": positive_frac,
        "mean_free_delta": mean_free,
        "ran_free_generation": bool(tf_ok),
        "erase_removes": erase_ok,
        "fnm_removes": fnm_ok,
        "sham_does_not_reproduce": sham_ok,
        "passed": bool(passed),
    }


def run_multi_slot(
    runtime: ReaderRuntime,
    histories: list[dict[str, Any]],
    *,
    pca: Any,
    no_mem_cache: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
    log: Any,
) -> dict[str, Any]:
    layer = runtime.reader.layer_index
    deltas: list[float] = []
    retrieval_hits: list[float] = []
    donor_changed: list[float] = []
    unrelated_changes: list[float] = []
    permutation_changes: list[float] = []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for hist in histories:
        grouped.setdefault(str(hist["stratum"]), []).append(hist)
    for _stratum, items in grouped.items():
        take = items[:MULTI_SLOT_MAX]
        if len(take) < 2:
            continue
        pair_list = [list(h["pairs"])[-1] for h in take]
        opt = direct_eopt_values(runtime, pca, pair_list)
        episodic = compact_episodic(opt["keys"], opt["values"], opt["occupancy"], opt["strength"])
        token_pairs = cast(list[tuple[list[int], list[int]]], opt["token_pairs"])
        n_occ = len(take)
        intact_delta: list[float] = []
        intact_scores = semantic_scores(runtime, episodic, token_pairs, capture_telemetry=True)
        for i, hist in enumerate(take):
            key = f"{hist['fixture_id']}:pair{len(hist['pairs']) - 1}"
            cached = no_mem_cache.get(key)
            if cached is None:
                cached = no_memory_scores(runtime, [token_pairs[i]])[0]
                no_mem_cache[key] = cached
            delta = float(intact_scores[i]["mean_logprob"]) - float(cached["mean_logprob"])
            intact_delta.append(delta)
            deltas.append(delta)
            retrieval_hits.append(1.0 if delta > 0.0 else 0.0)
            rows.append(
                {
                    "layer": layer,
                    "fixture_id": hist["fixture_id"],
                    "stratum": hist["stratum"],
                    "n_slots": n_occ,
                    "intended_slot": i,
                    "delta_tf": delta,
                    "mean_logprob_e": intact_scores[i]["mean_logprob"],
                    "mean_logprob_n": cached["mean_logprob"],
                    "retrieval_positive": int(delta > 0.0),
                }
            )
        donor = episodic.clone()
        if n_occ >= 2:
            donor.values[0] = episodic.values[1]
        donor_scores = semantic_scores(runtime, donor, token_pairs)
        donor_delta = abs(
            float(donor_scores[0]["mean_logprob"]) - float(intact_scores[0]["mean_logprob"])
        )
        donor_changed.append(1.0 if donor_delta > 1.0e-4 else 0.0)
        if n_occ >= 2:
            unrelated_changes.append(
                abs(
                    float(donor_scores[1]["mean_logprob"]) - float(intact_scores[1]["mean_logprob"])
                )
            )
        perm, _m = permute_physical_occupied(episodic, seed=INTERVENTION_SEED_OFFSET + layer)
        perm_scores = semantic_scores(runtime, perm, token_pairs)
        permutation_changes.append(
            _mean(
                [
                    abs(
                        float(perm_scores[i]["mean_logprob"])
                        - float(intact_scores[i]["mean_logprob"])
                    )
                    for i in range(n_occ)
                ]
            )
        )
        log(f"        multi L{layer} {_stratum}: n={n_occ} mean_delta={_mean(intact_delta):+.4f}")
        _free_cuda()
    mean_delta = _mean(deltas)
    positive_frac = _mean([1.0 if d > 0.0 else 0.0 for d in deltas])
    retrieval = _mean(retrieval_hits)
    passed = bool(
        retrieval >= MULTI_SLOT_RETRIEVAL_MIN
        and semantic_tf_gate(mean_delta, positive_frac)
        and _mean(donor_changed) >= SEMANTIC_POSITIVE_FRAC_MIN
        and _mean(unrelated_changes) <= 0.05
        and _mean(permutation_changes) <= 0.05
    )
    return {
        "ran": True,
        "layer": layer,
        "n": len(deltas),
        "max_memories": MULTI_SLOT_MAX,
        "mean_delta_tf": mean_delta,
        "positive_frac": positive_frac,
        "retrieval_accuracy": retrieval,
        "donor_changes_response_frac": _mean(donor_changed),
        "unrelated_mean_abs_delta_change": _mean(unrelated_changes),
        "permutation_mean_abs_delta_change": _mean(permutation_changes),
        "passed": passed,
    }


def run_restore_worker(
    *,
    snapshot: Path,
    reader_path: Path,
    layer: int,
    use_adapter: bool,
    out_dir_path: Path,
) -> dict[str, Any]:
    out_dir_path.mkdir(parents=True, exist_ok=True)
    cfg = load_g01_d01f3_m01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    pca_path = artifacts_dir() / F2R01_DIR_NAME / PCA_NPY
    alt_b_path = artifacts_dir() / F2R01_DIR_NAME / ALT_B_NPY
    pca = load_static_projection_npy(
        pca_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_PCA_UNEMBED
    )
    alt_b = load_static_projection_npy(
        alt_b_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_SVD_LAST_MLP
    )
    state = load_state(snapshot)
    chassis = build_m01_chassis(cfg, decoder, pca, alt_b)
    chassis.state = state
    preserve_snapshot_identity(
        chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
    )
    tokenizer = _qwen3_8b_tokenizer()
    payload_in = json.loads((snapshot / "replay.json").read_text(encoding="utf-8"))
    reader = build_reader(
        layer_index=int(layer),
        hidden_dim=QWEN3_8B_HIDDEN,
        e_dim=CANONICAL_E_DIM,
        n_slots=G01_8B_N_SLOTS,
        device=decoder.device,
        use_adapter=bool(use_adapter),
        pca_up=pca.w_up.detach(),
        alt_b_up=alt_b.w_up.detach(),
    )
    if bool(use_adapter):
        reader.enable_adapter()
        reader.load_static_state_dict(torch.load(reader_path, map_location=decoder.device))
    reader.freeze()
    hidden_undeclared = chassis.hidden_carrier_scan()
    with ReaderRuntime(decoder=decoder, tokenizer=tokenizer, reader=reader, pca=pca) as runtime:
        episodic = chassis.state.E
        if episodic is None:
            raise InvalidConfigError("restored state has no E")
        prompt_ids = [int(x) for x in payload_in["prompt_ids"]]
        target_ids = [int(x) for x in payload_in["target_ids"]]
        keys, values, occ = episodic_tensors(episodic, runtime.device)
        tf_e = runtime.teacher_forced(
            prompt_ids, target_ids, keys=keys, values=values, occupancy=occ
        )
        tf_n = runtime.teacher_forced(
            prompt_ids, target_ids, keys=None, values=None, occupancy=None, force_no_memory=True
        )
        nonce = probe_compact(
            runtime,
            episodic,
            OracleBinding(
                id="restore-nonce",
                slot=int(payload_in["nonce_slot"]),
                cue_token=int(payload_in["nonce_cue"]),
                answer_token=int(payload_in["nonce_answer"]),
            ),
        )
        ephemeral = assert_no_ephemeral_retention(runtime.reader)
    payload = {
        "ok": True,
        "pid": os.getpid(),
        "layer": int(layer),
        "state_hash": hash_state(chassis.state),
        "e_hash": e_hash(chassis.state),
        "compact_bytes": compact_es_bytes(chassis.state),
        "native_4096_present": native_4096_present(chassis.state),
        "delta_tf": float(tf_e["mean_logprob"]) - float(tf_n["mean_logprob"]),
        "mean_logprob_e": float(tf_e["mean_logprob"]),
        "mean_logprob_n": float(tf_n["mean_logprob"]),
        "nonce_predicted_id": int(nonce["predicted_id"]),
        "nonce_correct": int(nonce["correct"]),
        "reader_parameter_sha256": reader.parameter_sha256(),
        "hidden_carrier_undeclared": hidden_undeclared,
        "hidden_carrier_ok": hidden_undeclared == [],
        "ephemeral_retained": ephemeral,
        "ephemeral_ok": ephemeral == [],
        "received_optimizer": False,
        "received_memory_derived_kv": False,
        "received_transformer_kv": False,
        "received_previous_token_history": False,
        "received_hidden_states": False,
        "received_attention_matrices": False,
        "received_direct_eopt_workspace": False,
        "recreated_from_restored_e_static_reader_and_current_input": True,
    }
    write_json(out_dir_path / "worker_result.json", payload)
    return payload


def run_pom_boundary(
    *,
    decoder: Any,
    tokenizer: Any,
    chassis: IntegratedChassis,
    reader: EphemeralMemoryDerivedKV,
    pca: Any,
    alt_b: Any,
    qual_bindings: list[OracleBinding],
    hist: dict[str, Any],
    out: Path,
    reader_dir: Path,
    log: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    layer = reader.layer_index
    remapped = [
        OracleBinding(id=b.id, slot=b.slot + 1, cue_token=b.cue_token, answer_token=b.answer_token)
        for b in qual_bindings[: G01_8B_N_SLOTS - 1]
    ]
    nonce_e = build_nonce_episodic(decoder, remapped, pca, alt_b)
    with ReaderRuntime(decoder=decoder, tokenizer=tokenizer, reader=reader, pca=pca) as runtime:
        pairs = list(hist["pairs"])
        opt = direct_eopt_values(runtime, pca, [pairs[-1]])
        combined = nonce_e.clone()
        combined.keys[0] = opt["keys"][0].to(dtype=combined.keys.dtype)
        combined.values[0] = opt["values"][0].to(dtype=combined.values.dtype)
        combined.occupancy[0] = 1.0
        combined.strength[0] = 1.0
        commit_episodic(chassis, combined)
        episodic = chassis.state.E
        if episodic is None:
            raise InvalidConfigError("committed state lost E")
        token_pairs = cast(list[tuple[list[int], list[int]]], opt["token_pairs"])
        prompt_ids, target_ids = token_pairs[0]
        keys, values, occ = episodic_tensors(episodic, runtime.device)
        parent_e = runtime.teacher_forced(
            prompt_ids, target_ids, keys=keys, values=values, occupancy=occ
        )
        parent_n = runtime.teacher_forced(
            prompt_ids, target_ids, keys=None, values=None, occupancy=None, force_no_memory=True
        )
        parent_delta = float(parent_e["mean_logprob"]) - float(parent_n["mean_logprob"])
        parent_nonce = probe_compact(runtime, episodic, remapped[0])
        ephemeral_after_forward = assert_no_ephemeral_retention(runtime.reader)
    snapshot = out / "snapshot" / "ri03_first"
    snapshot.mkdir(parents=True, exist_ok=True)
    save_state(chassis.state, snapshot)
    write_json(
        snapshot / "replay.json",
        {
            "prompt_ids": prompt_ids,
            "target_ids": target_ids,
            "nonce_slot": remapped[0].slot,
            "nonce_cue": remapped[0].cue_token,
            "nonce_answer": remapped[0].answer_token,
            "use_adapter": reader.use_adapter,
        },
    )
    reader_path = reader_dir / f"boundary_layer_{layer}.pt"
    torch.save(reader.static_state_dict(), reader_path)
    parent_state_hash = hash_state(chassis.state)
    parent_e_hash = e_hash(chassis.state)
    parent_pid = os.getpid()
    parent_param_sha = reader.parameter_sha256()
    reader.clear_ephemeral()
    worker_dir = out / "worker"
    live_device = decoder.device
    decoder.module.to("cpu")
    _free_cuda()
    payload: dict[str, Any]
    try:
        _spawn(
            [
                sys.executable,
                "-m",
                "pom_resa_full",
                "g01-d01f4-ri03-restore-worker",
                "--snapshot",
                str(snapshot),
                "--reader",
                str(reader_path),
                "--layer",
                str(layer),
                "--use-adapter",
                "1" if reader.use_adapter else "0",
                "--out",
                str(worker_dir),
            ]
        )
        payload = json.loads((worker_dir / "worker_result.json").read_text(encoding="utf-8"))
        hash_match = str(payload.get("state_hash")) == parent_state_hash
        e_match = str(payload.get("e_hash")) == parent_e_hash
        semantic_match = abs(float(payload.get("delta_tf", 0.0)) - parent_delta) <= 0.05
        nonce_match = int(payload.get("nonce_predicted_id", -1)) == int(
            parent_nonce["predicted_id"]
        )
        param_match = str(payload.get("reader_parameter_sha256")) == parent_param_sha
        reproduces = bool(
            payload.get("ok")
            and hash_match
            and e_match
            and semantic_match
            and nonce_match
            and param_match
            and bool(payload.get("hidden_carrier_ok"))
            and bool(payload.get("ephemeral_ok"))
            and int(payload.get("pid", parent_pid)) != parent_pid
        )
        payload.update(
            {
                "ran": True,
                "parent_pid": parent_pid,
                "parent_state_hash": parent_state_hash,
                "parent_e_hash": parent_e_hash,
                "parent_delta_tf": parent_delta,
                "parent_nonce_predicted_id": int(parent_nonce["predicted_id"]),
                "parent_reader_parameter_sha256": parent_param_sha,
                "state_hash_match": hash_match,
                "e_hash_match": e_match,
                "semantic_behavior_match": semantic_match,
                "nonce_behavior_match": nonce_match,
                "static_reader_parameter_match": param_match,
                "destroyed_before_replay": [
                    "memory_derived_kv",
                    "ordinary_current_attention_kv",
                    "current_tokens",
                    "hidden_states",
                    "attention_matrices",
                    "selected_slot_cache_metadata",
                    "direct_eopt_workspace",
                    "optimizer_state",
                ],
                "recreated_from": ["restored_E", "static_reader_parameters", "current_input"],
                "ok": reproduces,
            }
        )
    except (RuntimeError, OSError, json.JSONDecodeError) as exc:
        payload = {"ok": False, "ran": True, "error": str(exc)}
    finally:
        decoder.module.to(live_device)
        _free_cuda()
    log(f"        POM boundary replay ok={payload.get('ok')}")
    ephemeral_payload = {
        "work_package": WORK_PACKAGE,
        "ran": True,
        "layer": layer,
        "ephemeral_tensors": ephemeral_tensor_manifest(),
        "parent_retained_after_forward": ephemeral_after_forward,
        "parent_retained_after_boundary": assert_no_ephemeral_retention(reader),
        "worker_ephemeral_retained": payload.get("ephemeral_retained", []),
        "canonical_state_tensors": sorted(chassis.state.tensor_map()),
        "ok": bool(
            ephemeral_after_forward == []
            and assert_no_ephemeral_retention(reader) == []
            and payload.get("ephemeral_ok", False)
        ),
    }
    return payload, ephemeral_payload


def _nonce_summary_line(result: dict[str, Any]) -> str:
    return (
        f"        layer {result['layer']} {result['phase']}: {result['classification']} "
        f"intact={result['intact_accuracy']:.3f} "
        f"control={result['control_max_accuracy']:.3f} "
        f"o1_lift={result['o1_logprob_lift']:+.4f}"
    )


def run_g01_d01f4_ri03(*, persist_ledger: bool = True) -> dict[str, Any]:
    from pom_resa_full.g01_d01f4_ri03_run import run_g01_d01f4_ri03 as _run

    return _run(persist_ledger=persist_ledger)


def main() -> int:
    from pom_resa_full.g01_d01f4_ri03_run import main as _main

    return _main()


if __name__ == "__main__":
    raise SystemExit(main())
