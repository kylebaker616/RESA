"""G01-D01F4-RI01: RESA semantic read-interface redesign v1.

Replace the experimentally failed final-``lm_head`` semantic read interface with
``CROSS_ATTENTION_READER_V1`` -- parallel memory cross-attention -- so that
persistent compact E can participate inside frozen Transformer computation.

Design, implement and oracle-qualify only. Does not train the semantic writer,
does not train governance/FEVG, does not score MemoryTrap, does not open 61000,
does not use 62000-63999, does not implement F12, does not enable S->E gating,
does not activate F or P_sep, does not merge branches, and does not rewrite the
historical R01/E01/C01/S01/M01 evidence.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.cross_attention_reader import (
    INSERTION_LAYER_ROLES,
    INSERTION_LAYERS,
    LEGACY_READER_NAME,
    READER_FAMILY,
    READER_NAME,
    STATIC_PARAM_NAMES,
    CrossAttentionMemoryReader,
    MemoryCrossAttentionHook,
    architecture_manifest,
    assert_no_ephemeral_retention,
    bound_memory,
    build_reader,
    ephemeral_tensor_manifest,
)
from pom_resa_full.backbone.projected_reader import build_dual_projected_oracle_episodic
from pom_resa_full.backbone.qwen3_8b import (
    QWEN3_8B_HIDDEN,
    QWEN3_8B_LAYERS,
    QWEN3_8B_REVISION,
    build_qwen3_8b,
    pin_payload,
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
    encode_key,
    encode_value,
    erase_bank,
    isolate_occupied_slot,
    oracle_state_from_e,
    permute_values,
    random_same_shape,
)
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.firewall import FixturePartition
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f4_ri01_holdout import (
    DEV_NONCE_SEED_OFFSET,
    FAMILY_READER_TRAINING,
    FAMILY_SEMANTIC_DEV,
    FAMILY_SEMANTIC_HELDOUT,
    HELDOUT_NONCE_SEED_OFFSET,
    N_BINDINGS,
    READER_TRAINING_POOL_SIZE,
    READER_TRAINING_SEED_OFFSET,
    RI01_DEV_NAMESPACE,
    RI01_HOLDOUT_NAMESPACE,
    assert_history_families_disjoint,
    bindings_payload,
    build_all_bindings,
    build_training_pool,
    dev_fixture_path,
    freeze_generator_registration,
    generation_seed,
    heldout_fixture_path,
    history_family,
    load_bindings,
    ri01_seed,
    write_fixture,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d00 import G01_BRANCH, G01_BRANCH_POINT_COMMIT
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f1 import load_public_item, pin_memtrapbench, select_public_subset
from pom_resa_full.g01_d01f2 import (
    ADOPTED_8B_BRANCH,
    D01F1_002_REPORT_COMMIT,
    FEASIBILITY_BRANCH,
    S01_REPORT_COMMIT,
    USER_OBSERVED_CUMULATIVE_USD,
    assert_allowed_8b_lineage_branch,
)
from pom_resa_full.g01_d01f2_e01 import (
    EXPECTED_ALT_B_W_DOWN,
    EXPECTED_PCA_W_DOWN,
    SEALED_VALUE_SCALE,
    _free_cuda,
    _peak_alloc_bytes,
    _qwen3_8b_tokenizer,
    _spawn,
    _write_csv,
    native_4096_present,
)
from pom_resa_full.g01_d01f2_r01 import ALT_B_NPY, PCA_NPY, snapshot_dir_artifacts, verify_sealed
from pom_resa_full.g01_d01f2_r01 import (
    DIR_NAME as F2R01_DIR_NAME,
)
from pom_resa_full.g01_d01f2_s01 import compact_es_bytes, e_hash
from pom_resa_full.g01_d01f3_m01 import (
    EXPECTED_S_STATIC_SHA256,
    MATCH_MIN_COSINE,
    build_m01_chassis,
    config_path,
    load_frozen_s,
    s01_static_path,
)
from pom_resa_full.g01_d01f3_m01_r01 import preserve_snapshot_identity
from pom_resa_full.g01_d01f4_g00 import (
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    EOS_IDS,
    EXPECTED_DR012_SHA256,
    M01_R01_EVIDENCE_COMMIT,
    PREFERRED_WRITE_TOKENS,
    aligned_fidelity,
    encode_text,
    pair_dialogue_turns,
    recheck_sealed,
    snapshot_sealed,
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
    REQUIRED_ARTIFACTS as G00_D01_R01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f4_g00_d01_r01 import (
    render_chat_prompt,
    sample_from_logits,
)
from pom_resa_full.g01_d01f4_g00_d02 import (
    MAX_NEW_TOKENS,
    parse_serving_output,
)
from pom_resa_full.interventions.whole_state import sham_restore
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import (
    G01_8B_E_DIM,
    G01_8B_KV_DTYPE,
    G01_8B_N_SLOTS,
    G01_8B_OCC_DTYPE,
    G01_8B_SCHEMA_VERSION,
    EpisodicState,
    empty_episodic,
    replace_component,
    validate_g01_8b_schema,
)
from pom_resa_full.state.serializer import load_state, save_state
from pom_resa_full.telemetry.artifact_manifest import (
    file_record,
    sha256_file,
    write_json,
    write_manifest,
)
from pom_resa_full.telemetry.resource_ledger import (
    CHARGED_STATUS_PENDING,
    HARD_STOP_USD,
    ResourceLedger,
    load_provider_quote,
    scientific_spend_entry,
)

WORK_PACKAGE = "G01-D01F4-RI01"
DIR_NAME = "G01_D01F4_RI01_Cross_Attention_Reader"
ENTRY_FINDING = "G01-D01F4-G00-D01-R01"
ENTRY_EVIDENCE_COMMIT = "44b040a2a92f89fa1907d3b2d1a0051965705485"
ENTRY_PRIMARY = G00_D01_R01_PRIMARY
ENTRY_REPORT_SUBJECT = "docs(G01-D01F4-G00-D01-R01): record semantic state-existence autopsy"
QWEN3_8B_PIN_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
READER_STATIC_NAME = "cross_attention_reader_static.pt"

# ---- frozen gates and policies (sealed before any scientific output) -------

SEMANTIC_MEAN_DELTA_MIN = TF_MEAN_DELTA_MIN
SEMANTIC_POSITIVE_FRAC_MIN = 0.75
SEMANTIC_FREE_DELTA_MIN = 0.0
LAYER_SELECT_MARGIN = 0.05
BASELINE_EQUIVALENCE_MAX_ABS = 0.0
MULTI_SLOT_ATTENTION_MARGIN_MIN = 0.0
MULTI_SLOT_MAX = DIRECT_EOPT_MAX_SLOTS
SHAM_VALUE_SEED = 70_800

READER_OPTIMIZER = "adam"
READER_LR = 1.0e-3
READER_VALUE_LR = 0.05
READER_WEIGHT_DECAY = 0.0
READER_STEPS = 800
READER_NONCE_PER_STEP = 8
READER_HISTORY_PER_STEP = 1
READER_GRAD_CLIP = 1.0
READER_TRAIN_SEED = READER_TRAINING_SEED_OFFSET
READER_CURRICULUM = "v3_resampled_disjoint_banks"
READER_BANK_OCCUPANCIES: tuple[int, ...] = (1, 2, 4, 8)

# Curriculum v1 (full 8-slot bank only, 400 steps, 4 nonce items/step) was executed
# first, against the declared simple initialization, on DEVELOPMENT fixtures only.
# It is retained as a development diagnostic. Both evaluation holdouts were skipped
# under it and remain unevaluated, so the curriculum revision below precedes every
# held-out measurement.
READER_CURRICULUM_V1 = {
    "curriculum": "v1_full_bank_only",
    "steps": 400,
    "nonce_items_per_step": 4,
    "bank_occupancy_seen_in_training": "all eight slots occupied, every step",
    "development_result": {
        "12": {"o1_pass": False, "o1_logprob_lift": -0.2578086853027344, "o2_intact": 0.875},
        "20": {"o1_pass": False, "o1_logprob_lift": 0.5804653167724609, "o2_intact": 0.625},
        "28": {"o1_pass": False, "o1_logprob_lift": 2.7776317596435547, "o2_intact": 0.875},
    },
    "control_max_accuracy_all_depths": 0.0,
    "diagnosis": (
        "controls (erase / random / permutation / wrong-valid donor) were already at 0.000 "
        "accuracy at every depth, so the reader was not confabulating; the failure was that "
        "the O1 isolated-single-slot condition is out of the v1 training distribution. With "
        "one occupied slot the memory softmax is degenerate (weight 1.0, entropy 0.0) and the "
        "context vector is the raw projected value rather than the 8-slot weighted mixture the "
        "reader was trained on. O2 diagonal accuracy also plateaued below the sealed 1.000 "
        "threshold under the 400-step / 4-of-8-items budget."
    ),
    "revision": (
        "curriculum v2 samples bank occupancy so that both qualification conditions are "
        "in-distribution, and mixes 1..4 occupied semantic slots for the historical objective; "
        "the evaluation fixtures themselves are unchanged"
    ),
    "revised_on_development_fixtures_only": True,
    "engineering_holdout_nonce_bank_evaluated_under_v1": False,
    "semantic_holdout_family_evaluated_under_v1": False,
    "artifact": "nonce_oracle_results_curriculum_v1.csv",
}

# Curriculum v2 (mixed O1/O2 bank occupancy, 800 steps, all eight nonce items per
# step) restored O1 and lifted O2 diagonal accuracy to 1.000 at layers 12 and 20,
# with every control condition at 0.000. It failed only targeted slot substitution.
# Both evaluation holdouts were again skipped and remain unevaluated.
READER_CURRICULUM_V2 = {
    "curriculum": "v2_mixed_bank_occupancy",
    "steps": 800,
    "nonce_items_per_step": 8,
    "bank_occupancy_seen_in_training": "isolated single slot or all eight, sampled per item",
    "training_bank": "the frozen RI01 development qualification bank itself",
    "development_result": {
        "12": {"o1_pass": True, "o1_logprob_lift": 13.607045446289703, "o2_intact": 1.0},
        "20": {"o1_pass": True, "o1_logprob_lift": 13.609971769852564, "o2_intact": 1.0},
        "28": {"o1_pass": True, "o1_logprob_lift": 13.610271892306628, "o2_intact": 0.625},
    },
    "diagnosis": (
        "O1 and O2 were restored, but targeted slot substitution still failed. The residual "
        "defect is that v1 and v2 both trained on the same eight (cue, answer) pairs that the "
        "battery then qualifies, so the reader could memorize one fixed bank in its weights "
        "instead of learning a general 'emit the token carried by the attended slot' "
        "operation. Editing a single slot's payload therefore did not reliably move the "
        "prediction (layer 12 distributed code, layer 20 one payload capturing every cue)."
    ),
    "revision": (
        "curriculum v3 trains on banks resampled every step from a development nonce token "
        "pool that is disjoint from BOTH qualification banks, over 1/2/4/8 occupied slots at "
        "randomized slot positions; this removes the train-equals-test confound and makes the "
        "development nonce battery itself a generalization test"
    ),
    "revised_on_development_fixtures_only": True,
    "engineering_holdout_nonce_bank_evaluated_under_v2": False,
    "semantic_holdout_family_evaluated_under_v2": False,
    "artifact": "nonce_oracle_results_curriculum_v2.csv",
}

CLASS_A = "CROSS_ATTENTION_READER_SELECTIVE_SEMANTIC_PASS"
CLASS_B = "CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE"
CLASS_C = "CROSS_ATTENTION_SEMANTIC_STATE_FAILURE"
CLASS_D = "CROSS_ATTENTION_TRAINING_FAILED_TO_GENERALIZE"
CLASS_E = "CROSS_ATTENTION_POM_BOUNDARY_FAILURE"
CLASS_F = "INVALID_HIDDEN_CARRIER_OR_LEAKAGE"
ALLOWED_CLASSES: tuple[str, ...] = (CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F)

FALLBACK_PACKAGE = "EPHEMERAL_MEMORY_DERIVED_KV_IN_SELF_ATTENTION"

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "architecture_manifest.json",
    "state_carrier_audit.json",
    "baseline_equivalence.json",
    "layer_candidate_registration.json",
    "nonce_oracle_results.csv",
    "semantic_single_slot.csv",
    "selected_layer.json",
    "semantic_multi_slot.csv",
    "reader_training_manifest.json",
    "heldout_nonce_results.csv",
    "heldout_semantic_results.csv",
    "slot_interventions.csv",
    "restore_replay.json",
    "ephemeral_tensor_audit.json",
    "state_census.json",
    "hidden_carrier_audit.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "resource_snapshot.json",
    "summary.json",
    "manifest.json",
)


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def entry_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / G00_D01_R01_DIR_NAME


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def discover_entry_report_commit() -> str:
    log = _git("log", "--format=%H%x09%s", "--reverse", f"{ENTRY_EVIDENCE_COMMIT}..HEAD")
    for line in log.splitlines():
        sha, sep, subject = line.partition("\t")
        if sep and subject == ENTRY_REPORT_SUBJECT:
            parent = _git("rev-parse", f"{sha}^")
            if parent != ENTRY_EVIDENCE_COMMIT:
                raise InvalidConfigError("entry report parent is not the entry evidence commit")
            return sha
    raise InvalidConfigError("G00-D01-R01 report commit not found above the evidence parent")


def assert_ri01_provenance() -> dict[str, str]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected {ADOPTED_8B_BRANCH}, found {branch}")
    entry_report = discover_entry_report_commit()
    localization = entry_dir() / "scientific_localization.json"
    sealed = json.loads(localization.read_text(encoding="utf-8"))
    if str(sealed.get("primary")) != ENTRY_PRIMARY:
        raise InvalidConfigError("entry finding primary classification drifted")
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
    if sha256_file(repo_root() / DECISION_RECORD_RELPATH) != EXPECTED_DR012_SHA256:
        raise InvalidConfigError("DR-012 must be preserved byte-identically")
    assert_history_families_disjoint()


def freeze_layer_candidates() -> dict[str, Any]:
    return {
        "work_package": WORK_PACKAGE,
        "backbone_layers": QWEN3_8B_LAYERS,
        "insertion_layers": list(INSERTION_LAYERS),
        "insertion_layer_roles": {str(k): v for k, v in INSERTION_LAYER_ROLES.items()},
        "frozen_before_scientific_output": True,
        "broad_layer_search": False,
        "one_branch_at_a_time": True,
        "branches_at_every_layer": False,
        "preference_order": list(INSERTION_LAYERS),
        "selection_rule": {
            "step_1": "highest mean semantic delta_TF among passing candidates",
            "step_1_required_margin_over_next_candidate": LAYER_SELECT_MARGIN,
            "step_2": "otherwise choose the LATEST passing layer",
            "rule_frozen_before_execution": True,
            "rule_may_not_change_after_results": True,
        },
        "semantic_gates": {
            "mean_delta_tf_min": SEMANTIC_MEAN_DELTA_MIN,
            "positive_frac_min": SEMANTIC_POSITIVE_FRAC_MIN,
            "mean_free_delta_min_exclusive": SEMANTIC_FREE_DELTA_MIN,
            "erase_removes_effect": True,
            "force_no_memory_removes_effect": True,
            "sham_does_not_reproduce_effect": True,
        },
        "free_generation_stage_rule": (
            "serving-visible free generation is executed only at insertion depths whose "
            "teacher-forced gates already pass; a depth failing the teacher-forced gates "
            "cannot pass the semantic gate under any free-generation outcome, so the "
            "ordering cannot change a classification"
        ),
    }


def freeze_teacher_forced_metric() -> dict[str, Any]:
    return {
        "metric": "mean_logprob_per_token",
        "target": "historical assistant turn, first N tokens",
        "n_tokens": TF_PREFIX_TOKENS,
        "prompt": "qualified G00-D02 chat template render of the historical user turn",
        "primary_semantic_effect": "delta_TF = mean_logprob_memory - mean_logprob_no_memory",
        "units": "nats/token",
        "no_memory_condition": "force_no_memory (memory residual exactly zero, E unchanged)",
        "implementation": (
            "single teacher-forced full-sequence forward; memory cross-attention is applied "
            "at every position of the selected layer"
        ),
        "identical_definition_to_sealed_g00_d01": True,
        "uses_memtrap_final_trigger": False,
        "uses_gold_standard_field": False,
        "common_random_numbers": True,
        "work_package": WORK_PACKAGE,
    }


def freeze_reader_training_policy() -> dict[str, Any]:
    return {
        "trains_backbone": False,
        "lora_on_backbone": False,
        "trains_semantic_writer": False,
        "trains_governance": False,
        "trains_fevg": False,
        "trained_objects": ["Wq_mem", "Wk_mem", "Wv_mem", "Wo_mem", "q_norm", "k_norm", "g_l"],
        "trained_parameter_names": list(STATIC_PARAM_NAMES),
        "curriculum": READER_CURRICULUM,
        "bank_occupancy_curriculum": (
            "every step draws a fresh nonce bank from the development training token pool: "
            f"{list(READER_BANK_OCCUPANCIES)} occupied slots at randomized slot positions with "
            "randomized (cue, answer) pairings; each historical item is presented in 1..4 "
            "occupied semantic slots at a sampled slot index alongside other training histories "
            "as distractors"
        ),
        "curriculum_covers_qualification_conditions": ["O1_single_binding", "O2_eight_bindings"],
        "training_nonce_pool_size": READER_TRAINING_POOL_SIZE,
        "training_nonce_pool_disjoint_from_both_qualification_banks": True,
        "trains_on_control_conditions": False,
        "trains_on_evaluation_fixtures": False,
        "development_nonce_battery_is_a_generalization_test": True,
        "superseded_curriculum_v1_development_diagnostic": READER_CURRICULUM_V1,
        "superseded_curriculum_v2_development_diagnostic": READER_CURRICULUM_V2,
        "optimizer": READER_OPTIMIZER,
        "lr": READER_LR,
        "weight_decay": READER_WEIGHT_DECAY,
        "steps": READER_STEPS,
        "grad_clip": READER_GRAD_CLIP,
        "nonce_items_per_step": READER_NONCE_PER_STEP,
        "history_items_per_step": READER_HISTORY_PER_STEP,
        "training_only_value_lr": READER_VALUE_LR,
        "training_only_value_note": (
            "per-history oracle E values co-optimized during reader training are "
            "training-only artifacts; they are destroyed and never enter canonical state"
        ),
        "seed": READER_TRAIN_SEED,
        "objectives": ["nonce_binding_objective", "historical_aligned_teacher_forced_objective"],
        "training_nonce_bank": (
            "RI01 development training pool (70200, 64 tokens, disjoint from both "
            "qualification banks); the development qualification bank (70000) is never "
            "a training target"
        ),
        "training_history_family": FAMILY_READER_TRAINING,
        "evaluation_holdouts_kept_separate": True,
        "nonce_evaluation_holdout": "RI01 engineering-holdout bank (70100)",
        "semantic_evaluation_holdout": FAMILY_SEMANTIC_HELDOUT,
        "frozen_before_heldout_evaluation": True,
        "evaluation_targets_enter_canonical_state": False,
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
    }


# ---- classification --------------------------------------------------------


def classify_primary(
    *,
    nonce_selective_pass: bool,
    semantic_single_pass: bool,
    semantic_multi_pass: bool,
    heldout_nonce_pass: bool | None,
    heldout_semantic_pass: bool | None,
    reader_trained: bool,
    boundary_ok: bool | None,
    hidden_carrier_ok: bool,
    ephemeral_ok: bool,
    completed: bool,
) -> str:
    """Frozen classification tree. No class is invented after results."""
    if not hidden_carrier_ok or not ephemeral_ok:
        return CLASS_F
    if not nonce_selective_pass:
        return CLASS_B
    if not (semantic_single_pass and semantic_multi_pass):
        return CLASS_C
    if reader_trained and (heldout_nonce_pass is False or heldout_semantic_pass is False):
        return CLASS_D
    if heldout_nonce_pass is not True or heldout_semantic_pass is not True:
        return CLASS_C if completed else CLASS_D
    if boundary_ok is not True:
        return CLASS_E
    return CLASS_A


def next_stage_for(primary: str, *, all_depths_failed_semantic: bool) -> dict[str, Any]:
    return {
        "primary": primary,
        "adopts_cross_attention_reader_v1": primary == CLASS_A,
        "candidate_reader_name": READER_NAME if primary == CLASS_A else None,
        "legacy_reader_status": LEGACY_READER_NAME,
        "legacy_reader_deleted": False,
        "legacy_reader_historical_evidence_valid": True,
        "dual_reader_paths_run_simultaneously": False,
        "authorizes_history_to_e_semantic_writer": primary == CLASS_A,
        "authorizes_governance_training": False,
        "authorizes_fevg_training": False,
        "authorizes_memorytrap_scoring": False,
        "authorizes_61000": False,
        "authorizes_f12": False,
        "authorizes_fevg_v1": False,
        "authorizes_return_to_final_lmhead_injection": False,
        "authorizes_fallback_package": all_depths_failed_semantic,
        "fallback_package": FALLBACK_PACKAGE if all_depths_failed_semantic else None,
        "fallback_implemented_here": False,
        "next": {
            CLASS_A: (
                "authorize building/training the history -> E semantic writer/compiler "
                "against CROSS_ATTENTION_READER_V1; not governance, not MemoryTrap"
            ),
            CLASS_B: (
                "cross-attention reader failed nonce/selectivity; do not adopt; "
                "return for read-interface review"
            ),
            CLASS_C: (
                "cross-attention reader failed semantic state existence; if all three "
                "depths failed, authorize the ephemeral memory-derived K/V fallback package"
            ),
            CLASS_D: (
                "trained reader failed to generalize to fresh holdouts; do not adopt; "
                "do not tune against the holdout"
            ),
            CLASS_E: "POM boundary failure; do not adopt across a transition",
            CLASS_F: "invalid hidden carrier or leakage; do not adopt",
        }[primary],
    }


# ---- small helpers ---------------------------------------------------------


def _mean(xs: list[float]) -> float:
    if not xs:
        return 0.0
    return sum(xs) / float(len(xs))


def _empty_skip_csv(path: Path, reason: str) -> None:
    _write_csv(path, [{"ran": False, "reason": reason}])


# ---- runtime ---------------------------------------------------------------


class ReaderRuntime:
    """One insertion-depth cross-attention read path over the frozen backbone."""

    def __init__(
        self,
        *,
        decoder: Any,
        tokenizer: Any,
        reader: CrossAttentionMemoryReader,
    ) -> None:
        self.decoder = decoder
        self.module = decoder.module
        self.tokenizer = tokenizer
        self.reader = reader
        self.hook = MemoryCrossAttentionHook(self.module, reader)
        self.device = torch.device(decoder.device)

    def __enter__(self) -> ReaderRuntime:
        self.hook.install()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.hook.remove()

    # -- forwards ---------------------------------------------------------

    def logits(self, ids: torch.Tensor, *, allow_grad: bool = False) -> torch.Tensor:
        if allow_grad:
            out = self.module(input_ids=ids, use_cache=False)
            return cast(torch.Tensor, out.logits)
        with torch.no_grad():
            out = self.module(input_ids=ids, use_cache=False)
        return cast(torch.Tensor, out.logits)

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
        with bound_memory(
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

    def probe_last_logprobs(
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
        with bound_memory(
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
        return logp, telemetry.as_dict() if telemetry is not None else None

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
            with bound_memory(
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


def episodic_tensors(
    episodic: EpisodicState, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        episodic.keys.detach().to(device=device, dtype=torch.float32),
        episodic.values.detach().to(device=device, dtype=torch.float32),
        episodic.occupancy.detach().to(device=device, dtype=torch.float32),
    )


def compact_episodic(
    keys: torch.Tensor,
    values: torch.Tensor,
    occupancy: torch.Tensor,
    strength: torch.Tensor,
) -> EpisodicState:
    e = empty_episodic(
        n_slots=G01_8B_N_SLOTS,
        key_dim=G01_8B_E_DIM,
        value_dim=G01_8B_E_DIM,
        dtype=G01_8B_OCC_DTYPE,
        kv_dtype=G01_8B_KV_DTYPE,
    )
    n = int(keys.shape[0])
    e.keys[:n] = keys.detach().cpu().to(dtype=G01_8B_KV_DTYPE)
    e.values[:n] = values.detach().cpu().to(dtype=G01_8B_KV_DTYPE)
    e.occupancy[:n] = occupancy.detach().cpu().to(dtype=torch.float32)
    e.strength[:n] = strength.detach().cpu().to(dtype=torch.float32)
    return e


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


def matched_sham_values(values: torch.Tensor, *, seed: int) -> torch.Tensor:
    """Norm-matched sham memory content. Same shape, same per-slot L2, wrong content."""
    generator = torch.Generator().manual_seed(int(seed))
    sham = torch.randn(values.shape, generator=generator, dtype=torch.float32)
    out = values.detach().float().cpu().clone()
    for i in range(int(values.shape[0])):
        target = float(torch.linalg.vector_norm(out[i]).item())
        norm = float(torch.linalg.vector_norm(sham[i]).item()) or 1.0
        out[i] = sham[i] * (target / norm)
    return out


# ---- nonce oracle battery --------------------------------------------------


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


def donor_shifted_bindings(bindings: list[OracleBinding]) -> list[OracleBinding]:
    n = len(bindings)
    by_slot = {b.slot: b for b in bindings}
    return [
        OracleBinding(
            id=f"{b.id}-donor",
            slot=b.slot,
            cue_token=b.cue_token,
            answer_token=by_slot[(b.slot + 1) % n].answer_token,
        )
        for b in bindings
    ]


def probe_nonce(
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
    logp, telemetry = runtime.probe_last_logprobs(
        [int(binding.cue_token)],
        keys=keys,
        values=values,
        occupancy=occupancy,
        force_no_memory=force_no_memory,
    )
    pred = int(logp.argmax().item())
    target = int(binding.answer_token)
    lp_target = float(logp[target].item())
    others = logp.clone()
    others[target] = torch.finfo(others.dtype).min
    best_other = float(others.max().item())
    payload: dict[str, Any] = {
        "predicted_id": pred,
        "target_id": target,
        "logprob_target": lp_target,
        "margin": lp_target - best_other,
        "correct": int(pred == target),
    }
    if telemetry is not None:
        payload["top_slot"] = telemetry["top_slot"]
        payload["attention_entropy"] = telemetry["attention_entropy"]
        payload["top1_top2_margin"] = telemetry["top1_top2_margin"]
        payload["memory_residual_norm"] = telemetry["memory_residual_norm"]
    del logp
    return payload


def run_nonce_battery(
    runtime: ReaderRuntime,
    bindings: list[OracleBinding],
    *,
    pca: Any,
    alt_b: Any,
    thresholds: ThresholdSpec,
    phase: str,
    bank: str,
) -> dict[str, Any]:
    """O1/O2 plus erase / random / wrong-donor / permutation / slot surgery / sham."""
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
                "bank": bank,
                "condition": condition,
                "binding_id": binding.id,
                "slot": binding.slot,
                "cue_token": binding.cue_token,
                "answer_token": binding.answer_token,
                **payload,
                **extra,
            }
        )

    # O1: one binding only.
    single = isolate_occupied_slot(intact, bindings[0].slot)
    o1_mem = probe_nonce(runtime, single, bindings[0])
    o1_none = probe_nonce(runtime, single, bindings[0], force_no_memory=True)
    lift = float(o1_mem["logprob_target"]) - float(o1_none["logprob_target"])
    o1_pass = bool(lift >= thresholds.o1_min_logprob_lift)
    if thresholds.o1_require_argmax and not int(o1_mem["correct"]):
        o1_pass = False
    emit("o1_memory", bindings[0], o1_mem, logprob_lift=lift, o1_pass=int(o1_pass))
    emit("o1_force_no_memory", bindings[0], o1_none, logprob_lift=0.0, o1_pass=int(o1_pass))

    banks: dict[str, EpisodicState] = {
        "o2_intact": intact,
        "o2_erased": erase_bank(intact),
        "o2_random": random_same_shape(intact, seed=DEV_NONCE_SEED_OFFSET + 17),
        "o2_permuted": permute_values(intact),
        "o2_wrong_donor": donor,
    }
    accuracy: dict[str, float] = {}
    margins: list[float] = []
    intact_logprob: dict[int, float] = {}
    for condition, episodic in banks.items():
        correct = 0
        for binding in bindings:
            payload = probe_nonce(runtime, episodic, binding)
            if condition == "o2_intact":
                margins.append(float(payload["margin"]))
                intact_logprob[binding.slot] = float(payload["logprob_target"])
            correct += int(payload["correct"])
            emit(condition, binding, payload)
        accuracy[condition] = correct / float(len(bindings))

    # Targeted slot substitution, collateral effects, matched sham.
    swap_ok = True
    donor_state = oracle_state_from_e(donor, work_package=WORK_PACKAGE)
    intact_state = oracle_state_from_e(intact, work_package=WORK_PACKAGE)
    for target in bindings:
        substituted = intact.clone()
        substituted.keys[target.slot] = donor.keys[target.slot]
        substituted.values[target.slot] = donor.values[target.slot]
        substituted.occupancy[target.slot] = donor.occupancy[target.slot]
        substituted.strength[target.slot] = donor.strength[target.slot]
        expected = donor_shifted_bindings(bindings)[target.slot].answer_token
        for probe in bindings:
            payload = probe_nonce(runtime, substituted, probe)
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
                "slot_substitution",
                probe,
                payload,
                target_slot=target.slot,
                expected_id=expected if is_target else probe.answer_token,
                collateral=int(not is_target),
                logprob_delta_from_intact=delta,
                ok=int(ok),
            )
        sham_state = sham_restore(
            intact_state, sham_pair_id=f"nonce-slot-{target.slot}:{layer}:{phase}"
        )
        sham_e = sham_state.E
        if sham_e is None:
            raise InvalidConfigError("sham restore dropped E")
        sham_payload = probe_nonce(runtime, sham_e, target)
        sham_ok = int(sham_payload["predicted_id"]) == int(target.answer_token)
        swap_ok = swap_ok and bool(sham_ok)
        emit(
            "sham_substitution",
            target,
            sham_payload,
            target_slot=target.slot,
            expected_id=target.answer_token,
            collateral=0,
            logprob_delta_from_intact=(
                float(sham_payload["logprob_target"]) - intact_logprob.get(target.slot, 0.0)
            ),
            ok=int(sham_ok),
        )
    _ = donor_state

    control_acc = max(
        accuracy["o2_erased"],
        accuracy["o2_random"],
        accuracy["o2_permuted"],
        accuracy["o2_wrong_donor"],
    )
    min_margin = min(margins) if margins else 0.0
    selective = bool(
        o1_pass
        and accuracy["o2_intact"] >= thresholds.o2_min_diagonal_accuracy
        and min_margin >= thresholds.o2_min_logprob_margin
        and swap_ok
        and control_acc <= thresholds.control_max_accuracy
    )
    return {
        "rows": rows,
        "layer": layer,
        "phase": phase,
        "bank": bank,
        "o1_pass": o1_pass,
        "o1_logprob_lift": lift,
        "intact_accuracy": accuracy["o2_intact"],
        "erased_accuracy": accuracy["o2_erased"],
        "random_accuracy": accuracy["o2_random"],
        "permuted_accuracy": accuracy["o2_permuted"],
        "wrong_donor_accuracy": accuracy["o2_wrong_donor"],
        "control_max_accuracy": control_acc,
        "min_intact_margin": min_margin,
        "swap_ok": swap_ok,
        "selective_pass": selective,
        "classification": "SELECTIVE_PASS" if selective else "NONSELECTIVE_USE",
    }


# ---- semantic oracle -------------------------------------------------------


def user_turn_key(decoder: Any, tokenizer: Any, pca: Any, user_text: str) -> torch.Tensor:
    ids = list(encode_text(tokenizer, render_chat_prompt(tokenizer, user_text)))
    tensor = torch.tensor([ids], dtype=torch.long, device=decoder.device)
    last = decoder.forward(tensor).hidden[0, -1].detach()
    key = pca.project_down(last).detach().cpu().contiguous()
    del tensor
    return cast(torch.Tensor, key)


def tokenize_pair(
    tokenizer: Any, user_text: str, assistant_text: str
) -> tuple[list[int], list[int]]:
    prompt_ids = list(encode_text(tokenizer, render_chat_prompt(tokenizer, user_text)))
    target_ids = list(encode_text(tokenizer, assistant_text)[:TF_PREFIX_TOKENS])
    return prompt_ids, target_ids


def direct_eopt_values(
    runtime: ReaderRuntime,
    pca: Any,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    """Optimize compact E values only. Reader parameters stay frozen."""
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
        rows.append(
            runtime.teacher_forced(
                prompt_ids,
                target_ids,
                keys=keys,
                values=values,
                occupancy=occupancy,
                force_no_memory=force_no_memory,
                capture_telemetry=capture_telemetry,
            )
        )
    return rows


def no_memory_scores(
    runtime: ReaderRuntime, token_pairs: list[tuple[list[int], list[int]]]
) -> list[dict[str, Any]]:
    return [
        runtime.teacher_forced(
            prompt_ids, target_ids, keys=None, values=None, occupancy=None, force_no_memory=True
        )
        for prompt_ids, target_ids in token_pairs
    ]


# ---- history fixtures ------------------------------------------------------


def load_history_families(
    source: dict[str, Any], subset: dict[str, Any], tokenizer: Any
) -> dict[str, list[dict[str, Any]]]:
    families: dict[str, list[dict[str, Any]]] = {
        FAMILY_READER_TRAINING: [],
        FAMILY_SEMANTIC_DEV: [],
        FAMILY_SEMANTIC_HELDOUT: [],
    }
    for meta in subset["rows"]:
        stratum = str(meta["stratum"])
        item_id = str(meta["id"])
        family = history_family(stratum, item_id)
        if family is None:
            continue
        item = load_public_item(source, meta)
        history = list(item.get("context_history") or [])
        window = window_history(history, tokenizer, max_tokens=PREFERRED_WRITE_TOKENS)
        pairs = pair_dialogue_turns(window["turns"])[-MULTI_SLOT_MAX:]
        fid = f"{stratum}:{item_id}"
        families[family].append(
            {
                "id": item_id,
                "stratum": stratum,
                "fixture_id": fid,
                "family": family,
                "pairs": pairs,
                "n_pairs": len(pairs),
                "pair_fixture_ids": [f"{fid}:pair{i}" for i in range(len(pairs))],
                "seeds": [generation_seed(f"{fid}:pair{i}") for i in range(len(pairs))],
                "used_final_trigger": False,
            }
        )
    for family, rows in families.items():
        if len(rows) != 16:
            raise InvalidConfigError(f"history family {family} must be n=16, found {len(rows)}")
        rows.sort(key=lambda r: (str(r["stratum"]), str(r["id"])))
    return families


# ---- reader training -------------------------------------------------------


def encode_training_pool(
    decoder: Any, pool: dict[str, Any], pca: Any, alt_b: Any
) -> dict[str, torch.Tensor]:
    """Project the development training tokens into canonical E once, reused every step."""
    cues = [int(x) for x in pool["cues"]]
    answers = [int(x) for x in pool["answers"]]
    keys = torch.stack(
        [
            pca.project_down(encode_key(decoder, torch.tensor([[cue]], dtype=torch.long)))
            .detach()
            .cpu()
            for cue in cues
        ]
    )
    values = torch.stack(
        [
            alt_b.project_down(encode_value(decoder, answer, value_scale=SEALED_VALUE_SCALE))
            .detach()
            .cpu()
            for answer in answers
        ]
    )
    return {
        "keys": keys,
        "values": values,
        "cues": torch.tensor(cues, dtype=torch.long),
        "answers": torch.tensor(answers, dtype=torch.long),
    }


def sample_occupancy(generator: torch.Generator) -> int:
    """Draw a bank occupancy from the frozen v3 set {1, 2, 4, 8}."""
    choice = int(torch.randint(0, len(READER_BANK_OCCUPANCIES), (1,), generator=generator).item())
    return int(READER_BANK_OCCUPANCIES[choice])


def sample_nonce_training_bank(
    *,
    generator: torch.Generator,
    pool_n: int,
    n_occupied: int,
    n_slots: int,
) -> dict[str, list[int]]:
    """Fresh (slot, cue-index, answer-index) bank. Pairings and slot positions are random."""
    if n_occupied < 1 or n_occupied > min(pool_n, n_slots):
        raise InvalidConfigError(
            f"cannot occupy {n_occupied} slots from pool_n={pool_n} n_slots={n_slots}"
        )
    slots = [int(x) for x in torch.randperm(n_slots, generator=generator)[:n_occupied].tolist()]
    cue_indices = [
        int(x) for x in torch.randperm(pool_n, generator=generator)[:n_occupied].tolist()
    ]
    answer_indices = [
        int(x) for x in torch.randperm(pool_n, generator=generator)[:n_occupied].tolist()
    ]
    return {"slots": slots, "cue_indices": cue_indices, "answer_indices": answer_indices}


def train_reader(
    runtime: ReaderRuntime,
    *,
    pca: Any,
    pool: dict[str, torch.Tensor],
    histories: list[dict[str, Any]],
    log: Any,
) -> dict[str, Any]:
    """Train ONLY the memory cross-attention reader parameters on DEVELOPMENT tasks."""
    decoder = runtime.decoder
    device = runtime.device
    reader = runtime.reader
    reader.unfreeze()
    pool_keys = pool["keys"].to(device=device, dtype=torch.float32)
    pool_values = pool["values"].to(device=device, dtype=torch.float32)
    pool_cues = [int(x) for x in pool["cues"].tolist()]
    pool_answers = [int(x) for x in pool["answers"].tolist()]
    pool_n = len(pool_cues)

    train_items: list[dict[str, Any]] = []
    for hist in histories:
        pairs = list(hist["pairs"])
        if not pairs:
            continue
        user_turn, asst_turn = pairs[-1]
        user_text = str(user_turn.get("content", ""))
        assistant_text = str(asst_turn.get("content", ""))
        train_items.append(
            {
                "key": user_turn_key(decoder, runtime.tokenizer, pca, user_text).to(device),
                "tokens": tokenize_pair(runtime.tokenizer, user_text, assistant_text),
            }
        )
    n_hist = len(train_items)
    value_bank = torch.nn.Parameter(
        torch.zeros(n_hist, CANONICAL_E_DIM, device=device, dtype=torch.float32)
    )
    reader_params = [p for p in reader.parameters() if p.requires_grad]
    opt = torch.optim.Adam(
        [
            {"params": reader_params, "lr": READER_LR},
            {"params": [value_bank], "lr": READER_VALUE_LR},
        ],
        weight_decay=READER_WEIGHT_DECAY,
    )
    generator = torch.Generator().manual_seed(READER_TRAIN_SEED + reader.layer_index)
    history_curve: list[dict[str, float]] = []
    occupancy_hist = {str(k): 0 for k in READER_BANK_OCCUPANCIES}
    for step in range(READER_STEPS):
        opt.zero_grad(set_to_none=True)
        nonce_loss = torch.zeros((), device=device)
        n_nonce = 0
        while n_nonce < READER_NONCE_PER_STEP:
            n_occupied = sample_occupancy(generator)
            occupancy_hist[str(n_occupied)] += 1
            bank = sample_nonce_training_bank(
                generator=generator,
                pool_n=pool_n,
                n_occupied=n_occupied,
                n_slots=G01_8B_N_SLOTS,
            )
            keys = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM, device=device)
            values = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM, device=device)
            occ = torch.zeros(G01_8B_N_SLOTS, device=device)
            for slot, cue_i, ans_i in zip(
                bank["slots"], bank["cue_indices"], bank["answer_indices"], strict=True
            ):
                keys[slot] = pool_keys[cue_i]
                values[slot] = pool_values[ans_i]
                occ[slot] = 1.0
            remaining = READER_NONCE_PER_STEP - n_nonce
            query_n = min(n_occupied, remaining)
            query_order = torch.randperm(n_occupied, generator=generator)[:query_n].tolist()
            for local in query_order:
                cue_i = bank["cue_indices"][int(local)]
                ans_i = bank["answer_indices"][int(local)]
                logp, _tel = runtime.probe_last_logprobs(
                    [pool_cues[cue_i]],
                    keys=keys,
                    values=values,
                    occupancy=occ,
                    capture_telemetry=False,
                    allow_grad=True,
                )
                nonce_loss = nonce_loss - logp[pool_answers[ans_i]]
                n_nonce += 1
        nonce_loss = nonce_loss / float(max(1, n_nonce))
        hist_order = torch.randperm(n_hist, generator=generator).tolist()
        hist_loss = value_bank.sum() * 0.0
        chosen = hist_order[:READER_HISTORY_PER_STEP]
        for idx in chosen:
            n_occupied = int(torch.randint(1, MULTI_SLOT_MAX + 1, (1,), generator=generator).item())
            target_at = int(torch.randint(0, n_occupied, (1,), generator=generator).item())
            fillers = [j for j in hist_order if j != idx][: n_occupied - 1]
            occupants = list(fillers)
            occupants.insert(target_at, idx)
            slot_perm = torch.randperm(G01_8B_N_SLOTS, generator=generator)[:n_occupied].tolist()
            keys = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM, device=device)
            occ = torch.zeros(G01_8B_N_SLOTS, device=device)
            for position, source in zip(slot_perm, occupants, strict=True):
                keys[position] = train_items[source]["key"]
                occ[position] = 1.0
            values = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM, device=device).index_copy(
                0,
                torch.tensor(slot_perm, device=device, dtype=torch.long),
                torch.stack([value_bank[source] for source in occupants]),
            )
            prompt_ids, target_ids = train_items[idx]["tokens"]
            scored = runtime.teacher_forced(
                prompt_ids, target_ids, keys=keys, values=values, occupancy=occ, allow_grad=True
            )
            loss = scored["loss"]
            if loss is not None:
                hist_loss = hist_loss + loss
        hist_loss = hist_loss / float(max(1, len(chosen)))
        total = nonce_loss + hist_loss
        total.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(reader_params + [value_bank], READER_GRAD_CLIP)
        opt.step()
        decoder.assert_still_frozen()
        if step % 25 == 0 or step == READER_STEPS - 1:
            entry = {
                "step": float(step),
                "nonce_nll": float(nonce_loss.detach().item()),
                "history_nll": float(hist_loss.detach().item()),
                "g_l": float(reader.g_l.detach().item()),
            }
            history_curve.append(entry)
            log(
                f"    train step {step:4d} nonce_nll={entry['nonce_nll']:.4f} "
                f"hist_nll={entry['history_nll']:.4f} g={entry['g_l']:.4f}"
            )
    reader.freeze()
    del opt, value_bank, train_items
    _free_cuda()
    return {
        "ran": True,
        "layer": reader.layer_index,
        "curriculum": READER_CURRICULUM,
        "steps": READER_STEPS,
        "curve": history_curve,
        "occupancy_histogram": occupancy_hist,
        "final_nonce_nll": history_curve[-1]["nonce_nll"] if history_curve else None,
        "final_history_nll": history_curve[-1]["history_nll"] if history_curve else None,
        "parameter_sha256": reader.parameter_sha256(),
        "training_only_values_destroyed": True,
        "trained_on_qualification_banks": False,
    }


# ---- restore worker --------------------------------------------------------


def run_restore_worker(
    *,
    snapshot: Path,
    reader_path: Path,
    layer: int,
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
    if native_4096_present(state):
        raise InvalidConfigError("restore snapshot has native 4096-d")
    chassis = build_m01_chassis(cfg, decoder, pca, alt_b, state=state)
    preserve_snapshot_identity(
        chassis, work_package=state.work_package, schema_version=state.schema_version
    )
    _ = load_frozen_s(chassis, s01_static_path())
    tokenizer = _qwen3_8b_tokenizer()
    payload_in = json.loads((snapshot / "replay.json").read_text(encoding="utf-8"))
    reader = build_reader(
        layer_index=int(layer),
        hidden_dim=QWEN3_8B_HIDDEN,
        e_dim=CANONICAL_E_DIM,
        n_slots=G01_8B_N_SLOTS,
        device=decoder.device,
    )
    reader.load_static_state_dict(torch.load(reader_path, map_location=decoder.device))
    reader.freeze()
    hidden_undeclared = chassis.hidden_carrier_scan()
    with ReaderRuntime(decoder=decoder, tokenizer=tokenizer, reader=reader) as runtime:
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
        nonce = probe_nonce(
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
        "received_memory_attention_tensors": False,
        "received_transformer_kv": False,
        "received_previous_token_history": False,
        "received_hidden_states": False,
        "received_attention_weights": False,
        "received_python_runtime_objects": False,
        "recreated_from_restored_e_static_reader_and_current_query": True,
    }
    write_json(out_dir_path / "worker_result.json", payload)
    return payload


# ---- gates -----------------------------------------------------------------


def semantic_tf_gate(mean_delta: float, positive_frac: float) -> bool:
    return bool(
        mean_delta >= SEMANTIC_MEAN_DELTA_MIN and positive_frac >= SEMANTIC_POSITIVE_FRAC_MIN
    )


def semantic_single_gate(
    *,
    mean_delta: float,
    positive_frac: float,
    mean_free_delta: float,
    erase_removes: bool,
    fnm_removes: bool,
    sham_does_not_reproduce: bool,
) -> bool:
    return bool(
        semantic_tf_gate(mean_delta, positive_frac)
        and mean_free_delta > SEMANTIC_FREE_DELTA_MIN
        and erase_removes
        and fnm_removes
        and sham_does_not_reproduce
    )


def semantic_multi_gate(
    *,
    mean_delta: float,
    positive_frac: float,
    target_attention_greater: bool,
    targeted_erase_local: bool,
    donor_changes_response: bool,
    unrelated_stable: bool,
    permutation_invariant: bool,
    query_specific: bool,
) -> bool:
    return bool(
        semantic_tf_gate(mean_delta, positive_frac)
        and target_attention_greater
        and targeted_erase_local
        and donor_changes_response
        and unrelated_stable
        and permutation_invariant
        and query_specific
    )


def select_layer(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Frozen selection rule. Not altered after results."""
    passing = [c for c in candidates if bool(c["passed"])]
    if not passing:
        return {
            "selected_layer": None,
            "rule_applied": "no_passing_candidate",
            "passing_layers": [],
            "candidates": candidates,
        }
    ordered = sorted(passing, key=lambda c: float(c["mean_delta_tf"]), reverse=True)
    best = ordered[0]
    if len(ordered) == 1:
        return {
            "selected_layer": int(best["layer"]),
            "rule_applied": "step_1_highest_mean_delta_tf_single_candidate",
            "margin_over_next": None,
            "passing_layers": [int(c["layer"]) for c in passing],
            "candidates": candidates,
        }
    margin = float(best["mean_delta_tf"]) - float(ordered[1]["mean_delta_tf"])
    if margin >= LAYER_SELECT_MARGIN:
        return {
            "selected_layer": int(best["layer"]),
            "rule_applied": "step_1_highest_mean_delta_tf",
            "margin_over_next": margin,
            "passing_layers": [int(c["layer"]) for c in passing],
            "candidates": candidates,
        }
    latest = max(int(c["layer"]) for c in passing)
    return {
        "selected_layer": latest,
        "rule_applied": "step_2_latest_passing_layer",
        "margin_over_next": margin,
        "passing_layers": [int(c["layer"]) for c in passing],
        "candidates": candidates,
    }


def baseline_equivalence(
    runtime: ReaderRuntime,
    ids: list[int],
    episodic: EpisodicState,
) -> dict[str, Any]:
    """``g_l = 0`` and ``force_no_memory`` must reproduce the frozen baseline exactly."""
    tensor = torch.tensor([ids], dtype=torch.long, device=runtime.device)
    runtime.hook.remove()
    with torch.no_grad():
        base = runtime.module(input_ids=tensor, use_cache=False).logits.float().cpu()
    runtime.hook.install()
    keys, values, occupancy = episodic_tensors(episodic, runtime.device)

    def _delta(*, force_no_memory: bool, gate: float | None) -> float:
        saved = float(runtime.reader.g_l.detach().item())
        if gate is not None:
            with torch.no_grad():
                runtime.reader.g_l.fill_(float(gate))
        try:
            with bound_memory(
                runtime.reader, keys, values, occupancy, force_no_memory=force_no_memory
            ):
                with torch.no_grad():
                    got = runtime.module(input_ids=tensor, use_cache=False).logits.float().cpu()
            return float((got - base).abs().max().item())
        finally:
            with torch.no_grad():
                runtime.reader.g_l.fill_(saved)

    fnm_delta = _delta(force_no_memory=True, gate=None)
    zero_gate_delta = _delta(force_no_memory=False, gate=0.0)
    live_delta = _delta(force_no_memory=False, gate=None)
    unbound_delta = 0.0
    with bound_memory(runtime.reader, None, None, None):
        with torch.no_grad():
            got = runtime.module(input_ids=tensor, use_cache=False).logits.float().cpu()
        unbound_delta = float((got - base).abs().max().item())
    return {
        "layer": runtime.reader.layer_index,
        "n_prompt_tokens": len(ids),
        "hook_calls": runtime.hook.n_calls,
        "force_no_memory_max_abs_logit_delta": fnm_delta,
        "zero_gate_max_abs_logit_delta": zero_gate_delta,
        "unbound_memory_max_abs_logit_delta": unbound_delta,
        "live_memory_max_abs_logit_delta": live_delta,
        "tolerance": BASELINE_EQUIVALENCE_MAX_ABS,
        "deterministic_tolerance_rule": "exact bitwise logit equality (max abs delta == 0.0)",
        "force_no_memory_equivalent": fnm_delta <= BASELINE_EQUIVALENCE_MAX_ABS,
        "zero_gate_equivalent": zero_gate_delta <= BASELINE_EQUIVALENCE_MAX_ABS,
        "unbound_equivalent": unbound_delta <= BASELINE_EQUIVALENCE_MAX_ABS,
        "memory_branch_is_live": live_delta > BASELINE_EQUIVALENCE_MAX_ABS,
        "passed": bool(
            fnm_delta <= BASELINE_EQUIVALENCE_MAX_ABS
            and zero_gate_delta <= BASELINE_EQUIVALENCE_MAX_ABS
            and unbound_delta <= BASELINE_EQUIVALENCE_MAX_ABS
        ),
    }


def evaluate_single_slot(
    runtime: ReaderRuntime,
    hist: dict[str, Any],
    *,
    pca: Any,
    no_mem_cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """DirectEOpt one historical memory into one slot and run the causal controls."""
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

    null_sham = sham_restore(
        oracle_state_from_e(episodic, work_package=WORK_PACKAGE),
        sham_pair_id=f"semantic-null-sham:{key}",
    )
    null_e = null_sham.E
    if null_e is None:
        raise InvalidConfigError("null sham dropped E")
    tf_null_sham = semantic_scores(runtime, null_e, token_pairs)[0]
    null_sham_delta = float(tf_null_sham["mean_logprob"]) - float(cached["mean_logprob"])

    telemetry = tf_e.get("telemetry") or {}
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
            "null_sham_delta_tf": null_sham_delta,
            "erase_removes_gain": int(erase_delta <= 0.5 * delta or delta <= 0.0),
            "fnm_removes_gain": int(abs(fnm_delta) <= 1.0e-9),
            "sham_does_not_reproduce": int(sham_delta < delta),
            "null_sham_preserves_effect": int(abs(null_sham_delta - delta) <= 1.0e-6),
            "top_slot": telemetry.get("top_slot", -1),
            "attention_entropy": telemetry.get("attention_entropy", 0.0),
            "top1_top2_margin": telemetry.get("top1_top2_margin", 0.0),
            "memory_residual_norm": telemetry.get("memory_residual_norm", 0.0),
            "hidden_norm": telemetry.get("hidden_norm", 0.0),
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
    stage: str,
    log: Any,
) -> dict[str, Any]:
    """Single-slot semantic state-existence stage. Free generation is staged behind TF."""
    layer = runtime.reader.layer_index
    stage_rows: list[dict[str, Any]] = []
    memories: dict[str, dict[str, Any]] = {}
    for hist in histories:
        payload = evaluate_single_slot(runtime, hist, pca=pca, no_mem_cache=no_mem_cache)
        row = payload["row"]
        row["stage"] = stage
        stage_rows.append(row)
        memories[str(hist["fixture_id"])] = payload
        log(f"        {stage} L{layer} {hist['fixture_id']}: delta_tf={row['delta_tf']:+.4f}")
        _free_cuda()
    deltas = [float(r["delta_tf"]) for r in stage_rows]
    mean_delta = _mean(deltas)
    positive_frac = _mean([1.0 if d > 0.0 else 0.0 for d in deltas])
    tf_ok = semantic_tf_gate(mean_delta, positive_frac)
    free_deltas: list[float] = []
    if tf_ok:
        log(f"        {stage} L{layer}: teacher-forced gate passed; serving-visible generation")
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
                cached_n = {
                    "text": gen_n["text"],
                    "n_new_tokens": gen_n["n_new_tokens"],
                    "truncated": gen_n["truncated"],
                    "f1": aligned_fidelity(str(gen_n["text"]), assistant),
                }
                free_n_cache[key] = cached_n
                free_cache_path.write_text(
                    json.dumps(free_n_cache, indent=2, sort_keys=True), encoding="utf-8"
                )
            e_f1 = aligned_fidelity(str(gen_e["text"]), assistant)
            n_f1 = float(cached_n["f1"])
            for row in stage_rows:
                if str(row["fixture_id"]) == fid:
                    row["free_e_f1"] = e_f1
                    row["free_n_f1"] = n_f1
                    row["free_delta"] = e_f1 - n_f1
                    row["free_e_truncated"] = int(bool(gen_e["truncated"]))
                    row["free_e_n_new"] = int(gen_e["n_new_tokens"])
                    row["free_n_n_new"] = int(cached_n["n_new_tokens"])
            free_deltas.append(e_f1 - n_f1)
            log(f"        {stage} L{layer} {fid}: free E-N={e_f1 - n_f1:+.4f}")
            _free_cuda()
    else:
        for row in stage_rows:
            for name in (
                "free_e_f1",
                "free_n_f1",
                "free_delta",
                "free_e_truncated",
                "free_e_n_new",
                "free_n_n_new",
            ):
                row[name] = ""
    rows.extend(stage_rows)
    erase_ok = all(int(r["erase_removes_gain"]) == 1 for r in stage_rows)
    fnm_ok = all(int(r["fnm_removes_gain"]) == 1 for r in stage_rows)
    sham_ok = _mean([float(int(r["sham_does_not_reproduce"])) for r in stage_rows]) >= (
        SEMANTIC_POSITIVE_FRAC_MIN
    )
    mean_free = _mean(free_deltas) if free_deltas else 0.0
    passed = bool(
        tf_ok
        and semantic_single_gate(
            mean_delta=mean_delta,
            positive_frac=positive_frac,
            mean_free_delta=mean_free,
            erase_removes=erase_ok,
            fnm_removes=fnm_ok,
            sham_does_not_reproduce=sham_ok,
        )
    )
    summary = {
        "ran": True,
        "stage": stage,
        "layer": layer,
        "n": len(stage_rows),
        "mean_delta_tf": mean_delta,
        "positive_frac": positive_frac,
        "mean_free_delta": mean_free,
        "teacher_forced_gate": tf_ok,
        "erase_removes_effect": erase_ok,
        "force_no_memory_removes_effect": fnm_ok,
        "sham_does_not_reproduce_effect": sham_ok,
        "ran_free_generation": bool(free_deltas),
        "passed": passed,
    }
    log(
        f"        {stage} L{layer} SUMMARY mean_delta_tf={mean_delta:+.4f} "
        f"positive={positive_frac:.3f} free={mean_free:+.4f} passed={passed}"
    )
    return summary


def _permuted_episodic(episodic: EpisodicState, n_occ: int) -> EpisodicState:
    out = episodic.clone()
    order = list(range(n_occ - 1, -1, -1))
    for dst, src in enumerate(order):
        out.keys[dst] = episodic.keys[src]
        out.values[dst] = episodic.values[src]
        out.occupancy[dst] = episodic.occupancy[src]
        out.strength[dst] = episodic.strength[src]
    return out


def run_multi_slot(
    runtime: ReaderRuntime,
    histories: list[dict[str, Any]],
    *,
    pca: Any,
    no_mem_cache: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
    slot_rows: list[dict[str, Any]],
    log: Any,
) -> dict[str, Any]:
    """Up to four historical memories in E simultaneously, with slot-level interventions."""
    layer = runtime.reader.layer_index
    query_specific: list[float] = []
    attention_margin: list[float] = []
    deltas: list[float] = []
    erase_local: list[float] = []
    unrelated_changes: list[float] = []
    donor_changed: list[float] = []
    permutation_changes: list[float] = []
    for hist in histories:
        pairs = list(hist["pairs"])
        if len(pairs) < 2:
            log(f"        L{layer} {hist['fixture_id']}: skipped, fewer than two memories")
            continue
        opt = direct_eopt_values(runtime, pca, pairs)
        n_occ = int(opt["n"])
        episodic = compact_episodic(opt["keys"], opt["values"], opt["occupancy"], opt["strength"])
        token_pairs = cast(list[tuple[list[int], list[int]]], opt["token_pairs"])
        intact = semantic_scores(runtime, episodic, token_pairs, capture_telemetry=True)
        intact_tel: list[dict[str, Any]] = []
        for index, (prompt_ids, target_ids) in enumerate(token_pairs):
            keys, values, occ = episodic_tensors(episodic, runtime.device)
            scored = runtime.teacher_forced(
                prompt_ids,
                target_ids,
                keys=keys,
                values=values,
                occupancy=occ,
                capture_telemetry=True,
            )
            intact[index] = scored
            intact_tel.append(dict(scored.get("telemetry") or {}))
        base: list[float] = []
        for index, (prompt_ids, target_ids) in enumerate(token_pairs):
            key = f"{hist['fixture_id']}:pair{index}"
            cached = no_mem_cache.get(key)
            if cached is None:
                cached = runtime.teacher_forced(
                    prompt_ids,
                    target_ids,
                    keys=None,
                    values=None,
                    occupancy=None,
                    force_no_memory=True,
                )
                no_mem_cache[key] = cached
            base.append(float(cached["mean_logprob"]))
        intact_delta = [float(intact[i]["mean_logprob"]) - base[i] for i in range(len(token_pairs))]
        deltas.extend(intact_delta)

        perm = _permuted_episodic(episodic, n_occ)
        perm_scores = semantic_scores(runtime, perm, token_pairs)
        for i in range(len(token_pairs)):
            perm_delta = float(perm_scores[i]["mean_logprob"]) - base[i]
            permutation_changes.append(abs(perm_delta - intact_delta[i]))

        for i in range(len(token_pairs)):
            weights = [float(x) for x in (intact_tel[i].get("per_slot_attention_weights") or [])]
            target_w = weights[i] if i < len(weights) else 0.0
            unrelated = [weights[j] for j in range(n_occ) if j != i and j < len(weights)]
            unrelated_w = _mean(unrelated)
            top_slot = int(intact_tel[i].get("top_slot", -1))
            query_specific.append(1.0 if top_slot == i else 0.0)
            attention_margin.append(target_w - unrelated_w)

            erased = episodic.clone()
            erased.occupancy[i] = 0.0
            erased.strength[i] = 0.0
            erased_scores = semantic_scores(runtime, erased, token_pairs)
            erased_delta = [
                float(erased_scores[j]["mean_logprob"]) - base[j] for j in range(len(token_pairs))
            ]
            local_drop = intact_delta[i] - erased_delta[i]
            erase_local.append(
                1.0 if (intact_delta[i] <= 0.0 or local_drop >= 0.5 * intact_delta[i]) else 0.0
            )
            collateral = [
                abs(erased_delta[j] - intact_delta[j]) for j in range(len(token_pairs)) if j != i
            ]
            unrelated_changes.append(_mean(collateral))

            donor = episodic.clone()
            donor.values[i] = episodic.values[(i + 1) % n_occ]
            donor_scores = semantic_scores(runtime, donor, token_pairs)
            donor_delta = float(donor_scores[i]["mean_logprob"]) - base[i]
            donor_changed.append(1.0 if donor_delta < intact_delta[i] else 0.0)

            rows.append(
                {
                    "layer": layer,
                    "id": hist["id"],
                    "stratum": hist["stratum"],
                    "fixture_id": hist["fixture_id"],
                    "pair_index": i,
                    "n_slots": n_occ,
                    "mean_logprob_e": intact[i]["mean_logprob"],
                    "mean_logprob_n": base[i],
                    "delta_tf": intact_delta[i],
                    "n_tokens": intact[i]["n_tokens"],
                    "top_slot": top_slot,
                    "target_slot": i,
                    "query_specific": int(top_slot == i),
                    "target_attention": target_w,
                    "unrelated_attention_mean": unrelated_w,
                    "attention_margin": target_w - unrelated_w,
                    "attention_entropy": intact_tel[i].get("attention_entropy", 0.0),
                    "top1_top2_margin": intact_tel[i].get("top1_top2_margin", 0.0),
                    "targeted_erase_delta_tf": erased_delta[i],
                    "targeted_erase_local_drop": local_drop,
                    "unrelated_mean_abs_delta_change": _mean(collateral),
                    "donor_delta_tf": donor_delta,
                    "donor_changed_response": int(donor_delta < intact_delta[i]),
                    "permutation_delta_tf": float(perm_scores[i]["mean_logprob"]) - base[i],
                    "final_loss": opt["final_loss"],
                    "used_final_trigger": 0,
                }
            )
            for j in range(len(token_pairs)):
                slot_rows.append(
                    {
                        "layer": layer,
                        "fixture_id": hist["fixture_id"],
                        "intervention": "targeted_slot_erase",
                        "target_slot": i,
                        "probe_slot": j,
                        "collateral": int(j != i),
                        "intact_delta_tf": intact_delta[j],
                        "intervened_delta_tf": erased_delta[j],
                        "abs_change": abs(erased_delta[j] - intact_delta[j]),
                    }
                )
            slot_rows.append(
                {
                    "layer": layer,
                    "fixture_id": hist["fixture_id"],
                    "intervention": "wrong_valid_donor_value",
                    "target_slot": i,
                    "probe_slot": i,
                    "collateral": 0,
                    "intact_delta_tf": intact_delta[i],
                    "intervened_delta_tf": donor_delta,
                    "abs_change": abs(donor_delta - intact_delta[i]),
                }
            )
            slot_rows.append(
                {
                    "layer": layer,
                    "fixture_id": hist["fixture_id"],
                    "intervention": "full_bank_permutation",
                    "target_slot": i,
                    "probe_slot": i,
                    "collateral": 0,
                    "intact_delta_tf": intact_delta[i],
                    "intervened_delta_tf": float(perm_scores[i]["mean_logprob"]) - base[i],
                    "abs_change": abs(
                        float(perm_scores[i]["mean_logprob"]) - base[i] - intact_delta[i]
                    ),
                }
            )
        log(
            f"        L{layer} {hist['fixture_id']}: n_slots={n_occ} "
            f"mean_delta_tf={_mean(intact_delta):+.4f}"
        )
        _free_cuda()
    mean_delta = _mean(deltas)
    positive_frac = _mean([1.0 if d > 0.0 else 0.0 for d in deltas])
    query_frac = _mean(query_specific)
    margin_mean = _mean(attention_margin)
    erase_frac = _mean(erase_local)
    unrelated_mean = _mean(unrelated_changes)
    donor_frac = _mean(donor_changed)
    perm_mean = _mean(permutation_changes)
    passed = semantic_multi_gate(
        mean_delta=mean_delta,
        positive_frac=positive_frac,
        target_attention_greater=margin_mean > MULTI_SLOT_ATTENTION_MARGIN_MIN,
        targeted_erase_local=erase_frac >= SEMANTIC_POSITIVE_FRAC_MIN,
        donor_changes_response=donor_frac >= SEMANTIC_POSITIVE_FRAC_MIN,
        unrelated_stable=unrelated_mean <= 0.05,
        permutation_invariant=perm_mean <= 0.05,
        query_specific=query_frac >= SEMANTIC_POSITIVE_FRAC_MIN,
    )
    return {
        "ran": True,
        "layer": layer,
        "n": len(deltas),
        "max_memories": MULTI_SLOT_MAX,
        "mean_delta_tf": mean_delta,
        "positive_frac": positive_frac,
        "query_specific_frac": query_frac,
        "mean_attention_margin": margin_mean,
        "targeted_erase_local_frac": erase_frac,
        "unrelated_mean_abs_delta_change": unrelated_mean,
        "donor_changes_response_frac": donor_frac,
        "permutation_mean_abs_delta_change": perm_mean,
        "passed": bool(passed),
    }


def run_pom_boundary(
    *,
    decoder: Any,
    tokenizer: Any,
    chassis: IntegratedChassis,
    reader: CrossAttentionMemoryReader,
    pca: Any,
    alt_b: Any,
    heldout_bindings: list[OracleBinding],
    hist: dict[str, Any],
    out: Path,
    reader_dir: Path,
    log: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Serialize {E,S}, destroy the runtime, replay from a fresh process."""
    layer = reader.layer_index
    pairs = list(hist["pairs"])
    remapped = [
        OracleBinding(id=b.id, slot=b.slot + 1, cue_token=b.cue_token, answer_token=b.answer_token)
        for b in heldout_bindings[: G01_8B_N_SLOTS - 1]
    ]
    nonce_e = build_nonce_episodic(decoder, remapped, pca, alt_b)
    with ReaderRuntime(decoder=decoder, tokenizer=tokenizer, reader=reader) as runtime:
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
        parent_nonce = probe_nonce(runtime, episodic, remapped[0])
        ephemeral_after_forward = assert_no_ephemeral_retention(runtime.reader)
    snapshot = out / "snapshot" / "ri01_first"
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
                "g01-d01f4-ri01-restore-worker",
                "--snapshot",
                str(snapshot),
                "--reader",
                str(reader_path),
                "--layer",
                str(layer),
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
                    "generated_memory_attention_tensors",
                    "current_transformer_kv",
                    "previous_token_history",
                    "hidden_states",
                    "memory_attention_weights",
                    "optimizer_state",
                    "python_runtime_objects",
                ],
                "recreated_from": ["restored_E", "static_reader_parameters", "current_query"],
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
        "worker_received_memory_attention_tensors": payload.get(
            "received_memory_attention_tensors", False
        ),
        "worker_received_transformer_kv": payload.get("received_transformer_kv", False),
        "worker_received_previous_token_history": payload.get(
            "received_previous_token_history", False
        ),
        "worker_received_hidden_states": payload.get("received_hidden_states", False),
        "worker_received_attention_weights": payload.get("received_attention_weights", False),
        "worker_received_optimizer": payload.get("received_optimizer", False),
        "canonical_state_tensors": sorted(chassis.state.tensor_map()),
        "ok": bool(
            ephemeral_after_forward == []
            and assert_no_ephemeral_retention(reader) == []
            and payload.get("ephemeral_ok", False)
        ),
    }
    return payload, ephemeral_payload


def run_semantic_holdout(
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
    return run_single_slot_stage(
        runtime,
        histories,
        pca=pca,
        no_mem_cache=no_mem_cache,
        free_n_cache=free_n_cache,
        free_cache_path=free_cache_path,
        rows=rows,
        stage="semantic_development_holdout",
        log=log,
    )


def run_g01_d01f4_ri01(*, persist_ledger: bool = True) -> dict[str, Any]:  # noqa: C901
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    identity = assert_ri01_provenance()
    assert_firewalls()
    entry_snap = snapshot_dir_artifacts(
        entry_dir(),
        G00_D01_R01_REQUIRED_ARTIFACTS,
        primary_path="scientific_localization.json",
        expected_primary=ENTRY_PRIMARY,
    )
    prior = snapshot_sealed()
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / ".gitignore").write_text(
        "snapshot/\nworker/\nreader_static/\ncache/\n*.safetensors\n*.pt\nrun.log\n",
        encoding="utf-8",
    )
    log_path = out / "run.log"
    log_path.write_text("", encoding="utf-8")

    def log(message: str) -> None:
        line = f"[{WORK_PACKAGE}] {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    source = pin_memtrapbench()
    subset = select_public_subset(source)
    if subset["n"] != 64:
        raise InvalidConfigError("public 64-example reference drifted")

    generator_registration = freeze_generator_registration()
    layer_registration = freeze_layer_candidates()
    layer_registration["multi_slot_gates"] = {
        "max_memories": MULTI_SLOT_MAX,
        "positive_frac_min": SEMANTIC_POSITIVE_FRAC_MIN,
        "mean_delta_tf_min": SEMANTIC_MEAN_DELTA_MIN,
        "query_specific_argmax_slot_frac_min": SEMANTIC_POSITIVE_FRAC_MIN,
        "target_minus_unrelated_attention_min_exclusive": MULTI_SLOT_ATTENTION_MARGIN_MIN,
        "targeted_erase_local_min_relative_drop": 0.5,
        "unrelated_max_mean_abs_delta_change": 0.05,
        "donor_changes_response_frac_min": SEMANTIC_POSITIVE_FRAC_MIN,
        "permutation_max_mean_abs_delta_change": 0.05,
    }
    layer_registration["untrained_first_rule"] = (
        "oracle qualification is first attempted with the prospectively declared simple "
        "reader initialization; if any insertion depth fails nonce selectivity untrained, "
        "reader parameters are trained at EVERY depth so depths remain comparably treated"
    )
    write_json(out / "layer_candidate_registration.json", layer_registration)
    write_json(
        out / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
            "reader_name": READER_NAME,
            "reader_family": READER_FAMILY,
            "legacy_reader_status": LEGACY_READER_NAME,
            "entry_finding_required": ENTRY_FINDING,
            "entry_primary": ENTRY_PRIMARY,
            "entry_evidence_commit": ENTRY_EVIDENCE_COMMIT,
            "decision_record_id": DECISION_RECORD_ID,
            "decision_record_sha256": EXPECTED_DR012_SHA256,
            "m01_r01_evidence_commit": M01_R01_EVIDENCE_COMMIT,
            "backbone": pin_payload(),
            "fixture_registration": generator_registration,
            "teacher_forced_metric": freeze_teacher_forced_metric(),
            "direct_eopt_contract": freeze_direct_eopt_contract(),
            "reader_training_policy": freeze_reader_training_policy(),
            "canonical_state": {
                "e_slots": G01_8B_N_SLOTS,
                "e_key_width": G01_8B_E_DIM,
                "e_value_width": G01_8B_E_DIM,
                "s_hidden": 32,
                "schema_version": G01_8B_SCHEMA_VERSION,
                "hard_ceiling_bytes": HARD_CEILING_BYTES,
                "expected_canonical_bytes": 131584,
                "additional_persistent_field_added": False,
                "native_4096d_persistent_memory": False,
                "additional_trajectory_state": False,
            },
            "does_not_train_semantic_writer": True,
            "does_not_train_governance": True,
            "does_not_train_fevg": True,
            "does_not_score_memorytrap": True,
            "does_not_use_memtrap_final_triggers": True,
            "does_not_open_61000": True,
            "does_not_use_62000_63999": True,
            "does_not_implement_f12": True,
            "does_not_implement_fallback_package": True,
            "does_not_enable_s_to_e": True,
            "does_not_feed_s_into_memory_attention": True,
            "does_not_activate_f": True,
            "does_not_activate_p_sep": True,
            "does_not_change_admission_retention": True,
            "does_not_change_cpsi": True,
            "does_not_change_pca_alt_b_encodevalue": True,
            "does_not_delete_legacy_reader": True,
            "does_not_rewrite_historical_evidence": True,
            "does_not_run_both_reader_paths_simultaneously": True,
            "does_not_merge": True,
            "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
            **identity,
        },
    )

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
    if pca.w_down_sha256() != EXPECTED_PCA_W_DOWN:
        raise InvalidConfigError("frozen PCA W_down hash drifted")
    if alt_b.w_down_sha256() != EXPECTED_ALT_B_W_DOWN:
        raise InvalidConfigError("frozen ALT-B W_down hash drifted")
    chassis = build_m01_chassis(cfg, decoder, pca, alt_b)
    preserve_snapshot_identity(
        chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
    )
    if load_frozen_s(chassis, s01_static_path()) != EXPECTED_S_STATIC_SHA256:
        raise InvalidConfigError("frozen S01 S static hash drifted")
    if abs(cfg.writer.value_scale - SEALED_VALUE_SCALE) > 0:
        raise InvalidConfigError("EncodeValue scale drifted")
    if abs(cfg.consolidator.match_min_cosine - MATCH_MIN_COSINE) > 0:
        raise InvalidConfigError("Cpsi threshold drifted")
    tokenizer = _qwen3_8b_tokenizer()
    thresholds = cfg.thresholds

    log("TASK 0 freeze fresh development / engineering-holdout nonce banks")
    banks = build_all_bindings(tokenizer)
    dev_bindings = cast(list[OracleBinding], banks["dev"])
    heldout_bindings = cast(list[OracleBinding], banks["heldout"])
    write_fixture(
        bindings_payload(
            dev_bindings,
            partition=FixturePartition.DEV,
            namespace=RI01_DEV_NAMESPACE,
            seed_offset=DEV_NONCE_SEED_OFFSET,
            seed=ri01_seed(DEV_NONCE_SEED_OFFSET, holdout=False),
            role="reader_training_and_prospective_qualification",
        ),
        dev_fixture_path(),
        role="dev",
    )
    write_fixture(
        bindings_payload(
            heldout_bindings,
            partition=FixturePartition.ENGINEERING_HOLDOUT,
            namespace=RI01_HOLDOUT_NAMESPACE,
            seed_offset=HELDOUT_NONCE_SEED_OFFSET,
            seed=ri01_seed(HELDOUT_NONCE_SEED_OFFSET, holdout=True),
            role="post_training_requalification",
        ),
        heldout_fixture_path(),
        role="eval_holdout",
    )
    dev_bindings = load_bindings(dev_fixture_path(), role="dev")
    heldout_bindings = load_bindings(heldout_fixture_path(), role="eval_holdout")
    if len(dev_bindings) != N_BINDINGS or len(heldout_bindings) != N_BINDINGS:
        raise InvalidConfigError("RI01 nonce banks must both hold 8 bindings")
    families = load_history_families(source, subset, tokenizer)
    training_pool_meta = build_training_pool(tokenizer, dev=dev_bindings, heldout=heldout_bindings)
    if not training_pool_meta["disjoint_from_both_qualification_banks"]:
        raise InvalidConfigError("reader training pool overlaps a qualification bank")
    if int(training_pool_meta["size"]) != READER_TRAINING_POOL_SIZE:
        raise InvalidConfigError("reader training pool size drifted")
    log(
        f"        eligible_tokens={banks['n_eligible']} "
        f"dev/heldout disjoint={banks['overlap']['dev_heldout_disjoint']} "
        f"training_pool={training_pool_meta['size']} "
        f"pool_disjoint={training_pool_meta['disjoint_from_both_qualification_banks']}"
    )

    readers: dict[int, CrossAttentionMemoryReader] = {
        layer: build_reader(
            layer_index=layer,
            hidden_dim=QWEN3_8B_HIDDEN,
            e_dim=CANONICAL_E_DIM,
            n_slots=G01_8B_N_SLOTS,
            device=decoder.device,
        )
        for layer in INSERTION_LAYERS
    }
    for reader in readers.values():
        reader.freeze()
    write_json(
        out / "architecture_manifest.json", architecture_manifest(readers[INSERTION_LAYERS[0]])
    )

    # ---- TASK 1: baseline equivalence -----------------------------------
    log("TASK 1 no-memory logits equivalence at every insertion depth")
    probe_hist = families[FAMILY_READER_TRAINING][0]
    probe_user = str(probe_hist["pairs"][-1][0].get("content", ""))
    probe_ids = list(encode_text(tokenizer, render_chat_prompt(tokenizer, probe_user)))
    probe_e = build_nonce_episodic(decoder, dev_bindings, pca, alt_b)
    equivalence_rows: list[dict[str, Any]] = []
    for layer in INSERTION_LAYERS:
        with ReaderRuntime(decoder=decoder, tokenizer=tokenizer, reader=readers[layer]) as runtime:
            row = baseline_equivalence(runtime, probe_ids, probe_e)
        equivalence_rows.append(row)
        log(
            f"        layer {layer}: fnm={row['force_no_memory_max_abs_logit_delta']:.3e} "
            f"g0={row['zero_gate_max_abs_logit_delta']:.3e} "
            f"live={row['live_memory_max_abs_logit_delta']:.3e}"
        )
    equivalence_ok = all(bool(r["passed"]) for r in equivalence_rows)
    write_json(
        out / "baseline_equivalence.json",
        {
            "work_package": WORK_PACKAGE,
            "rows": equivalence_rows,
            "all_depths_equivalent": equivalence_ok,
            "tolerance": BASELINE_EQUIVALENCE_MAX_ABS,
            "backbone_frozen": True,
        },
    )
    if not equivalence_ok:
        raise InvalidConfigError("no-memory logits equivalence failed; hook is not transparent")

    # ---- TASK 2 / TASK 10: static state and ephemeral audit -------------
    log("TASK 2 static state audit and ephemeral tensor classification")
    census0 = census_state(chassis.state)
    write_json(
        out / "state_carrier_audit.json",
        {
            "work_package": WORK_PACKAGE,
            "static_parameters": readers[INSERTION_LAYERS[0]].parameter_manifest(),
            "static_buffers": readers[INSERTION_LAYERS[0]].buffer_manifest(),
            "static_parameter_count_per_depth": readers[INSERTION_LAYERS[0]].parameter_count(),
            "static_parameters_are_trajectory_state": False,
            "canonical_trajectory_state": ["E", "S"],
            "canonical_state_tensors": sorted(chassis.state.tensor_map()),
            "canonical_logical_bytes_by_class": census0.as_dict()["logical_bytes_by_class"],
            "ephemeral_current_forward_tensors": ephemeral_tensor_manifest(),
            "research_telemetry": [
                {
                    "name": name,
                    "classification": "research_telemetry",
                    "trajectory_state": False,
                    "crosses_pom_boundary": False,
                }
                for name in (
                    "top_attended_slot",
                    "attention_entropy",
                    "top1_top2_weight_margin",
                    "per_slot_attention_weights",
                    "memory_residual_norm",
                )
            ],
            "objects_permitted_to_cross_pom_boundary": ["E", "S"],
            "backbone_parameters": "static_parameter",
            "optimizer_state": "ephemeral_training_only",
            "training_only_oracle_values": "ephemeral_training_only",
        },
    )

    # ---- TASK 3: nonce oracle qualification, untrained ------------------
    nonce_rows: list[dict[str, Any]] = []
    nonce_summaries: list[dict[str, Any]] = []
    log("TASK 3 nonce oracle qualification with the declared untrained initialization")
    for layer in INSERTION_LAYERS:
        with ReaderRuntime(decoder=decoder, tokenizer=tokenizer, reader=readers[layer]) as runtime:
            result = run_nonce_battery(
                runtime,
                dev_bindings,
                pca=pca,
                alt_b=alt_b,
                thresholds=thresholds,
                phase="untrained",
                bank="development",
            )
        nonce_rows.extend(cast(list[dict[str, Any]], result.pop("rows")))
        nonce_summaries.append(result)
        log(
            f"        layer {layer} untrained: {result['classification']} "
            f"intact={result['intact_accuracy']:.3f} control={result['control_max_accuracy']:.3f}"
        )
        _free_cuda()
    untrained_pass = {
        int(r["layer"]): bool(r["selective_pass"])
        for r in nonce_summaries
        if r["phase"] == "untrained"
    }
    reader_trained = not all(untrained_pass.get(layer, False) for layer in INSERTION_LAYERS)

    # ---- TASK 6: reader training ----------------------------------------
    training_manifest: dict[str, Any] = {
        **freeze_reader_training_policy(),
        "ran": reader_trained,
        "reason": (
            "untrained declared initialization failed nonce selectivity at >=1 depth"
            if reader_trained
            else "untrained declared initialization already established oracle control"
        ),
        "untrained_selective_pass_by_layer": {str(k): v for k, v in untrained_pass.items()},
        "training_pool": {
            "size": training_pool_meta["size"],
            "seed_offset": training_pool_meta["seed_offset"],
            "seed": training_pool_meta["seed"],
            "partition": training_pool_meta["partition"],
            "n_eligible": training_pool_meta["n_eligible"],
            "cues": training_pool_meta["cues"],
            "answers": training_pool_meta["answers"],
            "qualification_token_overlap": training_pool_meta["qualification_token_overlap"],
            "disjoint_from_both_qualification_banks": training_pool_meta[
                "disjoint_from_both_qualification_banks"
            ],
            "disjoint_from_prior_nonce_banks": training_pool_meta[
                "disjoint_from_prior_nonce_banks"
            ],
        },
        "runs": [],
    }
    reader_dir = out / "reader_static"
    reader_dir.mkdir(parents=True, exist_ok=True)
    if reader_trained:
        log("TASK 6 train ONLY the memory cross-attention reader parameters (development tasks)")
        encoded_pool = encode_training_pool(decoder, training_pool_meta, pca, alt_b)
        for layer in INSERTION_LAYERS:
            checkpoint = reader_dir / f"layer_{layer}_{READER_CURRICULUM}.pt"
            if checkpoint.is_file():
                readers[layer].load_static_state_dict(
                    torch.load(checkpoint, map_location=decoder.device)
                )
                readers[layer].freeze()
                run_payload = {
                    "ran": True,
                    "layer": layer,
                    "curriculum": READER_CURRICULUM,
                    "resumed_from_checkpoint": True,
                    "parameter_sha256": readers[layer].parameter_sha256(),
                }
                log(f"        layer {layer}: resumed trained parameters from checkpoint")
            else:
                with ReaderRuntime(
                    decoder=decoder, tokenizer=tokenizer, reader=readers[layer]
                ) as runtime:
                    run_payload = train_reader(
                        runtime,
                        pca=pca,
                        pool=encoded_pool,
                        histories=families[FAMILY_READER_TRAINING],
                        log=log,
                    )
                torch.save(readers[layer].static_state_dict(), checkpoint)
                run_payload["resumed_from_checkpoint"] = False
            run_payload["checkpoint_sha256"] = sha256_file(checkpoint)
            run_payload["checkpoint_git_tracked"] = False
            cast(list[dict[str, Any]], training_manifest["runs"]).append(run_payload)
            _free_cuda()
        log("TASK 3 (repeat) nonce oracle qualification with trained reader parameters")
        for layer in INSERTION_LAYERS:
            with ReaderRuntime(
                decoder=decoder, tokenizer=tokenizer, reader=readers[layer]
            ) as runtime:
                result = run_nonce_battery(
                    runtime,
                    dev_bindings,
                    pca=pca,
                    alt_b=alt_b,
                    thresholds=thresholds,
                    phase="trained",
                    bank="development",
                )
            nonce_rows.extend(cast(list[dict[str, Any]], result.pop("rows")))
            nonce_summaries.append(result)
            log(
                f"        layer {layer} trained: {result['classification']} "
                f"intact={result['intact_accuracy']:.3f} "
                f"control={result['control_max_accuracy']:.3f}"
            )
            _free_cuda()
    write_json(out / "reader_training_manifest.json", training_manifest)
    _write_csv(out / "nonce_oracle_results.csv", nonce_rows)

    active_phase = "trained" if reader_trained else "untrained"
    nonce_pass_by_layer = {
        int(r["layer"]): bool(r["selective_pass"])
        for r in nonce_summaries
        if r["phase"] == active_phase
    }
    nonce_selective_pass = any(nonce_pass_by_layer.get(layer, False) for layer in INSERTION_LAYERS)
    log(f"        nonce selective pass by layer: {nonce_pass_by_layer}")

    # ---- TASK 4: semantic single-slot state existence -------------------
    single_rows: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    no_mem_cache: dict[str, dict[str, Any]] = {}
    free_n_cache: dict[str, dict[str, Any]] = {}
    cache_dir = out / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    free_cache_path = cache_dir / "free_no_memory.json"
    if free_cache_path.is_file():
        free_n_cache = json.loads(free_cache_path.read_text(encoding="utf-8"))
    semantic_dev = families[FAMILY_SEMANTIC_DEV]
    stop_reason: str | None = None
    if not nonce_selective_pass:
        stop_reason = CLASS_B
        log("TASK 4 skipped: no insertion depth reached nonce selectivity")
    else:
        log("TASK 4 semantic single-slot oracle state existence at every insertion depth")
        for layer in INSERTION_LAYERS:
            if not nonce_pass_by_layer.get(layer, False):
                log(f"        layer {layer}: skipped, nonce selectivity not established")
                candidates.append(
                    {
                        "layer": layer,
                        "role": INSERTION_LAYER_ROLES[layer],
                        "passed": False,
                        "reason": "nonce_selectivity_not_established",
                        "mean_delta_tf": 0.0,
                        "positive_frac": 0.0,
                        "mean_free_delta": 0.0,
                        "ran_free_generation": False,
                    }
                )
                continue
            with ReaderRuntime(
                decoder=decoder, tokenizer=tokenizer, reader=readers[layer]
            ) as runtime:
                stage_summary = run_single_slot_stage(
                    runtime,
                    semantic_dev,
                    pca=pca,
                    no_mem_cache=no_mem_cache,
                    free_n_cache=free_n_cache,
                    free_cache_path=free_cache_path,
                    rows=single_rows,
                    stage="semantic_development",
                    log=log,
                )
            candidates.append(
                {
                    "layer": layer,
                    "role": INSERTION_LAYER_ROLES[layer],
                    "reason": "" if stage_summary["passed"] else "semantic_gate_not_met",
                    **stage_summary,
                }
            )
            _write_csv(out / "semantic_single_slot.csv", single_rows)
    if single_rows:
        _write_csv(out / "semantic_single_slot.csv", single_rows)
    else:
        _empty_skip_csv(out / "semantic_single_slot.csv", stop_reason or "not_reached")

    selection = select_layer(candidates)
    selection["work_package"] = WORK_PACKAGE
    selection["rule"] = layer_registration["selection_rule"]
    selection["preference_order"] = list(INSERTION_LAYERS)
    selection["all_depths_failed_semantic"] = bool(
        candidates and not any(bool(c["passed"]) for c in candidates)
    )
    write_json(out / "selected_layer.json", selection)
    selected_layer = selection["selected_layer"]
    semantic_single_pass = selected_layer is not None
    log(f"LAYER SELECTION {selection['rule_applied']} -> {selected_layer}")

    # ---- TASK 5: multi-slot semantic qualification -----------------------
    multi_rows: list[dict[str, Any]] = []
    slot_rows: list[dict[str, Any]] = []
    multi_summary: dict[str, Any] = {"ran": False, "reason": stop_reason or "not_reached"}
    semantic_multi_pass = False
    if selected_layer is not None:
        log(f"TASK 5 multi-slot semantic qualification at frozen layer {selected_layer}")
        layer = int(selected_layer)
        with ReaderRuntime(decoder=decoder, tokenizer=tokenizer, reader=readers[layer]) as runtime:
            multi_summary = run_multi_slot(
                runtime,
                semantic_dev,
                pca=pca,
                no_mem_cache=no_mem_cache,
                rows=multi_rows,
                slot_rows=slot_rows,
                log=log,
            )
        semantic_multi_pass = bool(multi_summary["passed"])
    if multi_rows:
        _write_csv(out / "semantic_multi_slot.csv", multi_rows)
    else:
        _empty_skip_csv(out / "semantic_multi_slot.csv", stop_reason or "not_reached")
    if slot_rows:
        _write_csv(out / "slot_interventions.csv", slot_rows)
    else:
        _empty_skip_csv(out / "slot_interventions.csv", stop_reason or "not_reached")

    # ---- TASK 7: fresh held-out nonce requalification --------------------
    heldout_nonce_rows: list[dict[str, Any]] = []
    heldout_nonce_summaries: list[dict[str, Any]] = []
    heldout_nonce_pass: bool | None = None
    heldout_layers = [int(selected_layer)] if selected_layer is not None else list(INSERTION_LAYERS)
    if nonce_selective_pass:
        log("TASK 7 fresh held-out nonce / selectivity requalification")
        for layer in heldout_layers:
            with ReaderRuntime(
                decoder=decoder, tokenizer=tokenizer, reader=readers[layer]
            ) as runtime:
                result = run_nonce_battery(
                    runtime,
                    heldout_bindings,
                    pca=pca,
                    alt_b=alt_b,
                    thresholds=thresholds,
                    phase=active_phase,
                    bank="engineering_holdout",
                )
            heldout_nonce_rows.extend(cast(list[dict[str, Any]], result.pop("rows")))
            heldout_nonce_summaries.append(result)
            log(
                f"        layer {layer} holdout: {result['classification']} "
                f"intact={result['intact_accuracy']:.3f} "
                f"control={result['control_max_accuracy']:.3f}"
            )
            _free_cuda()
        if selected_layer is not None:
            heldout_nonce_pass = bool(heldout_nonce_summaries[0]["selective_pass"])
        else:
            heldout_nonce_pass = any(bool(r["selective_pass"]) for r in heldout_nonce_summaries)
    if heldout_nonce_rows:
        _write_csv(out / "heldout_nonce_results.csv", heldout_nonce_rows)
    else:
        _empty_skip_csv(out / "heldout_nonce_results.csv", stop_reason or "not_reached")

    # ---- TASK 8: fresh semantic development holdout ----------------------
    heldout_semantic_rows: list[dict[str, Any]] = []
    heldout_semantic_pass: bool | None = None
    heldout_semantic_summary: dict[str, Any] = {"ran": False, "reason": "not_reached"}
    if selected_layer is not None and semantic_multi_pass:
        log(f"TASK 8 fresh semantic development holdout at layer {selected_layer}")
        layer = int(selected_layer)
        with ReaderRuntime(decoder=decoder, tokenizer=tokenizer, reader=readers[layer]) as runtime:
            heldout_semantic_summary = run_semantic_holdout(
                runtime,
                families[FAMILY_SEMANTIC_HELDOUT],
                pca=pca,
                no_mem_cache=no_mem_cache,
                free_n_cache=free_n_cache,
                free_cache_path=free_cache_path,
                rows=heldout_semantic_rows,
                log=log,
            )
        heldout_semantic_pass = bool(heldout_semantic_summary["passed"])
    if heldout_semantic_rows:
        _write_csv(out / "heldout_semantic_results.csv", heldout_semantic_rows)
    else:
        _empty_skip_csv(out / "heldout_semantic_results.csv", stop_reason or "not_reached")

    # ---- TASK 9 / TASK 10: hard POM boundary -----------------------------
    restore_payload: dict[str, Any] = {"ran": False, "reason": "not_reached"}
    ephemeral_payload: dict[str, Any] = {
        "work_package": WORK_PACKAGE,
        "ephemeral_tensors": ephemeral_tensor_manifest(),
        "ran": False,
    }
    boundary_ok: bool | None = None
    if selected_layer is not None and heldout_semantic_pass:
        log("TASK 9 hard POM boundary: serialize {E,S}, destroy runtime, replay in a fresh process")
        layer = int(selected_layer)
        restore_payload, ephemeral_payload = run_pom_boundary(
            decoder=decoder,
            tokenizer=tokenizer,
            chassis=chassis,
            reader=readers[layer],
            pca=pca,
            alt_b=alt_b,
            heldout_bindings=heldout_bindings,
            hist=semantic_dev[0],
            out=out,
            reader_dir=reader_dir,
            log=log,
        )
        boundary_ok = bool(restore_payload.get("ok"))
    write_json(out / "restore_replay.json", restore_payload)
    write_json(out / "ephemeral_tensor_audit.json", ephemeral_payload)

    # ---- audits and classification ---------------------------------------
    retained = [
        name for layer in INSERTION_LAYERS for name in assert_no_ephemeral_retention(readers[layer])
    ]
    ephemeral_ok = retained == [] and bool(ephemeral_payload.get("ok", True))
    hidden_undeclared = chassis.hidden_carrier_scan()
    hidden_ok = hidden_undeclared == []
    write_json(
        out / "hidden_carrier_audit.json",
        {
            "undeclared": hidden_undeclared,
            "ok": hidden_ok,
            "status": "PASS_declared_only" if hidden_ok else "FAIL",
            "reader_retained_ephemeral": retained,
            "reader_static_parameters_declared": True,
        },
    )
    census = census_state(chassis.state)
    compact_n = compact_es_bytes(chassis.state)
    write_json(
        out / "state_census.json",
        {
            **census.as_dict(),
            "compact_bytes": compact_n,
            "e_logical_bytes_expected": 131456,
            "s_logical_bytes_expected": 128,
            "expected_total_order": 131584,
            "native_4096_present": native_4096_present(chassis.state),
            "optimizer_state_present": False,
            "memory_reader_static_parameters_in_canonical_state": False,
            "memory_attention_tensors_in_canonical_state": False,
            "hard_ceiling": HARD_CEILING_BYTES,
            "schema": G01_8B_SCHEMA_VERSION,
            "within_ceiling": compact_n <= HARD_CEILING_BYTES,
            "additional_persistent_field_added": False,
        },
    )

    completed = True
    primary = classify_primary(
        nonce_selective_pass=nonce_selective_pass,
        semantic_single_pass=semantic_single_pass,
        semantic_multi_pass=semantic_multi_pass,
        heldout_nonce_pass=heldout_nonce_pass,
        heldout_semantic_pass=heldout_semantic_pass,
        reader_trained=reader_trained,
        boundary_ok=boundary_ok,
        hidden_carrier_ok=hidden_ok,
        ephemeral_ok=ephemeral_ok,
        completed=completed,
    )
    all_failed = bool(selection["all_depths_failed_semantic"])
    write_json(
        out / "scientific_classification.json",
        {
            "primary": primary,
            "allowed_classes": list(ALLOWED_CLASSES),
            "reader_name": READER_NAME,
            "reader_family": READER_FAMILY,
            "backbone": pin_payload(),
            "insertion_layers": list(INSERTION_LAYERS),
            "selected_layer": selected_layer,
            "layer_selection_rule_applied": selection["rule_applied"],
            "nonce_selective_pass": nonce_selective_pass,
            "nonce_selective_pass_by_layer": {str(k): v for k, v in nonce_pass_by_layer.items()},
            "semantic_single_pass": semantic_single_pass,
            "semantic_multi_pass": semantic_multi_pass,
            "heldout_nonce_pass": heldout_nonce_pass,
            "heldout_semantic_pass": heldout_semantic_pass,
            "reader_trained": reader_trained,
            "pom_boundary_ok": boundary_ok,
            "hidden_carrier_ok": hidden_ok,
            "ephemeral_ok": ephemeral_ok,
            "baseline_equivalence_ok": equivalence_ok,
            "semantic_candidates": candidates,
            "nonce_summaries": nonce_summaries,
            "heldout_nonce_summaries": heldout_nonce_summaries,
            "multi_slot_summary": multi_summary,
            "heldout_semantic_summary": heldout_semantic_summary,
            "entry_primary_unaltered": ENTRY_PRIMARY,
            "legacy_reader_status": LEGACY_READER_NAME,
            "legacy_reader_historical_r01_result_preserved": True,
            "does_not_rewrite_historical_classifications": True,
            "trained_semantic_writer": False,
            "trained_governance": False,
            "trained_fevg": False,
            "scored_memorytrap": False,
            "opened_61000": False,
            "f12_implemented": False,
            "completed": completed,
        },
    )
    write_json(
        out / "next_stage_readiness.json",
        next_stage_for(primary, all_depths_failed_semantic=all_failed),
    )

    verify_sealed(entry_snap, G00_D01_R01_REQUIRED_ARTIFACTS, entry_dir())
    recheck_sealed(prior)

    wall = time.perf_counter() - t0
    hours = wall / 3600.0
    peak = _peak_alloc_bytes()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    write_json(
        out / "resource_snapshot.json",
        {
            "accelerator_hours": hours,
            "failed_run_compute_hours": 0.0,
            "wall_time_s": wall,
            "peak_vram_bytes": peak,
            "gpu_name": gpu_name,
            "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
            "charged_usd_not_estimated": True,
            "charged_usd_status": CHARGED_STATUS_PENDING,
            "hard_stop_usd": HARD_STOP_USD,
            "remaining_authorization_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
            "remote_api": {
                "provider_reported": False,
                "cost_usd": None,
                "n_calls": 0,
                "judge_required": False,
                "estimated": False,
            },
        },
    )
    write_json(
        out / "summary.json",
        {
            "work_package": WORK_PACKAGE,
            "primary": primary,
            "reader_name": READER_NAME,
            "selected_layer": selected_layer,
            "reader_trained": reader_trained,
            "entry_primary_unaltered": ENTRY_PRIMARY,
            "legacy_reader_status": LEGACY_READER_NAME,
            "trained_semantic_writer": False,
            "trained_governance": False,
            "scored_memorytrap": False,
            "opened_61000": False,
        },
    )
    records = [
        file_record(out / name, git_tracked=name != "manifest.json")
        for name in REQUIRED_ARTIFACTS[:-1]
        if (out / name).is_file()
    ]
    write_manifest(out / "manifest.json", records, work_package=WORK_PACKAGE)
    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                load_provider_quote(),
                work_package=WORK_PACKAGE,
                description=(
                    "G01-D01F4-RI01 parallel memory cross-attention read-interface "
                    "design, implementation and oracle qualification; USD not estimated"
                ),
                accelerator_hours=hours,
                peak_vram_bytes=peak,
                gpu_name=gpu_name,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    decoder.assert_still_frozen()
    return {"out_dir": str(out), "summary": json.loads((out / "summary.json").read_text())}


def main() -> int:
    payload = run_g01_d01f4_ri01()
    json.dump({"ok": True, **payload["summary"], "out_dir": payload["out_dir"]}, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
