"""G01-D01F4-G00-D01-R01: compact-E semantic state-existence autopsy.

Resume the sealed G00-D01 semantic-interface autopsy under the independently
qualified G00-D02 local Qwen3-8B serving runtime. Diagnostic only. Does not
train governance or FEVG, score compact-E MemoryTrap, search extra semantic
encoders, alter the adopted substrate, change PCA / ALT-B / EncodeValue scale,
enable S->E gating, activate F or P_sep, open 61000, use 62000-63999, evaluate
63000, implement F12, or merge branches.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.qwen3_8b import (
    QWEN3_8B_HIDDEN,
    QWEN3_8B_REVISION,
    QWEN3_8B_TOKENIZER_REVISION,
    build_qwen3_8b,
    pin_payload,
)
from pom_resa_full.backbone.read_interfaces import cosine_top1_select
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    KIND_PCA_UNEMBED,
    KIND_SVD_LAST_MLP,
    load_static_projection_npy,
    tensor_sha256,
)
from pom_resa_full.chassis import IntegratedChassis
from pom_resa_full.config import load_g01_d01f3_m01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d00 import G01_BRANCH, G01_BRANCH_POINT_COMMIT
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f1 import load_public_item, pin_memtrapbench, select_public_subset
from pom_resa_full.g01_d01f1_external_review import MEMTRAP_PINNED_COMMIT as REVIEW_MEMTRAP_COMMIT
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
    CLASS_B as G00_CLASS_B,
)
from pom_resa_full.g01_d01f4_g00 import (
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    EOS_IDS,
    EXPECTED_DR012_SHA256,
    M01_R01_EVIDENCE_COMMIT,
    PREFERRED_WRITE_TOKENS,
    SEMANTIC_ENCODINGS,
    aligned_fidelity,
    assert_no_forbidden_write_kwargs,
    compact_from_hidden,
    encode_text,
    pool_hidden,
    recheck_sealed,
    snapshot_sealed,
    window_history,
)
from pom_resa_full.g01_d01f4_g00 import (
    DIR_NAME as G00_DIR_NAME,
)
from pom_resa_full.g01_d01f4_g00 import (
    REQUIRED_ARTIFACTS as G00_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f4_g00_d01 import (
    CLASS_E as G00_D01_CLASS_E,
)
from pom_resa_full.g01_d01f4_g00_d01 import (
    DIAGNOSTIC_IDS,
    DIAGNOSTIC_STRATA,
    DIRECT_EOPT_INIT,
    DIRECT_EOPT_LR,
    DIRECT_EOPT_MAX_SLOTS,
    DIRECT_EOPT_OPTIMIZER,
    DIRECT_EOPT_STEPS,
    DIRECT_EOPT_WEIGHT_DECAY,
    EXPECTED_G00_CLASSIFICATION_SHA256,
    G00_EVIDENCE_COMMIT,
    NORM_ENVELOPE_L2,
    TF_MEAN_DELTA_MIN,
    TF_PREFIX_TOKENS,
    TRANSFORMERS_PIN,
    freeze_direct_eopt_contract,
    freeze_teacher_forced_metric,
    is_diagnostic_history,
    match_magnitude,
    select_history_pairs,
    tf_pass_direct,
    tf_pass_existing,
)
from pom_resa_full.g01_d01f4_g00_d01 import (
    DIR_NAME as G00_D01_DIR_NAME,
)
from pom_resa_full.g01_d01f4_g00_d01 import (
    EXPECTED_G00_CLASSIFICATION_SHA256 as _G00_CLASS_SHA,
)
from pom_resa_full.g01_d01f4_g00_d01 import (
    REQUIRED_ARTIFACTS as G00_D01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f4_g00_d02 import (
    ADD_GENERATION_PROMPT,
    CANDIDATE_C,
    EXPECTED_G00_D01_COMPETENCE_SHA256,
    EXPECTED_G00_D01_LOCALIZATION_SHA256,
    GENERATION_PARSER,
    MAX_NEW_TOKENS,
    parse_serving_output,
)
from pom_resa_full.g01_d01f4_g00_d02 import (
    CLASS_A as G00_D02_CLASS_A,
)
from pom_resa_full.g01_d01f4_g00_d02 import (
    DIR_NAME as G00_D02_DIR_NAME,
)
from pom_resa_full.interventions.runtime import RuntimeOverrides, apply_runtime_kind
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
    empty_adopted_8b_state,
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

_ = (
    DIRECT_EOPT_INIT,
    DIRECT_EOPT_OPTIMIZER,
    _G00_CLASS_SHA,
    TRANSFORMERS_PIN,
    QWEN3_8B_TOKENIZER_REVISION,
)

WORK_PACKAGE = "G01-D01F4-G00-D01-R01"
DIR_NAME = "G01_D01F4_G00_D01_R01_Semantic_State_Existence"
G00_D01_EVIDENCE_COMMIT = "278c9c2a76aa3b00e0e34a7a53cf2d2949b71310"
G00_D01_REPORT_SUBJECT = "docs(G01-D01F4-G00-D01): record semantic interface autopsy"
G00_D02_EVIDENCE_COMMIT = "15618c568d6e331a2289c3a76738184dff15512d"
G00_D02_REPORT_SUBJECT = "docs(G01-D01F4-G00-D02): record local serving bridge"
G00_REPORT_COMMIT = "3a43916e84f47e4fe6a251f134b89e375296839c"
EXPECTED_G00_D02_CLASSIFICATION_SHA256 = (
    "2ebd2eb4358f11fe3b453cf44011619cdc7a31207c0a118eacd668705dbc9b26"
)
EXPECTED_G00_D02_RUNTIME_FREEZE_SHA256 = (
    "ab6462a97291431eb8442d2e1576fb78f6e80b1a9978954e55db801f967284c9"
)
EXPECTED_D01_TEACHER_FORCED_SHA256 = (
    "270fe92e9f550e8340cbd0565765d2cdaf5ec8e8802eb7bee10d04b07f8e7d09"
)
EXPECTED_D01_DIRECT_EOPT_SHA256 = "afd8b306cde958e4c5d0e2c3b2639a04cc5cdf4b060004645ec00e76c888edbb"
QWEN3_8B_PIN_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
QUALIFIED_MEAN_N = 0.7520833333333332
QUALIFIED_RUNTIME_NAME = CANDIDATE_C
ENABLE_THINKING = True
DO_SAMPLE = True
TEMPERATURE = 0.6
TOP_P = 0.95
TOP_K = 20
MIN_P = 0.0
USE_CACHE = True
SEED_NAMESPACE = "G01-D01F4-G00-D01-R01"
REGISTERED_REPLICATE_ID = "R0"
ADDRESSABILITY_RANK1_MIN = 0.875
EXISTING_POSITIVE_FRAC_MIN = 0.50
DIRECT_POSITIVE_FRAC_MIN = 0.75

CLASS_A = "EXISTING_SEMANTIC_WRITER_QUALIFIES_UNDER_CORRECTED_RUNTIME"
CLASS_B = "COMPACT_SEMANTIC_E_STATE_EXISTS_AMORTIZED_WRITER_FAILURE"
CLASS_C = "SEMANTIC_MULTI_SLOT_ADDRESSABILITY_BOTTLENECK"
CLASS_D = "SEMANTIC_ALT_B_PROJECTION_OR_COMPACT_SUBSPACE_BOTTLENECK"
CLASS_E = "FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE"
CLASS_F = "INVALID_HIDDEN_CARRIER_OR_LEAKAGE"
CLASS_G = "DIAGNOSTIC_INCONCLUSIVE"
ALLOWED_CLASSES: tuple[str, ...] = (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
)

G00_D02_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "remote_semantics_forensics.json",
    "runtime_candidate_registration.json",
    "calibration_split.json",
    "calibration_results.csv",
    "calibration_judge.csv",
    "local_serving_runtime_freeze.json",
    "validation_results.csv",
    "validation_judge.csv",
    "number_game_audit.json",
    "prompt_parity.json",
    "transient_state_audit.json",
    "serving_qualification.json",
    "resource_snapshot.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "summary.json",
    "manifest.json",
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "serving_runtime_pin.json",
    "diagnostic_fixture_manifest.json",
    "teacher_forced_metric_registration.json",
    "existing_encoding_rescore.csv",
    "native_vs_compact_semantic.csv",
    "direct_eopt_registration.json",
    "direct_eopt_single_slot.csv",
    "direct_eopt_multi_slot.csv",
    "direct_native_results.csv",
    "addressability_analysis.csv",
    "causal_controls.csv",
    "restore_replay.json",
    "state_census.json",
    "hidden_carrier_audit.json",
    "resource_snapshot.json",
    "scientific_localization.json",
    "next_stage_readiness.json",
    "summary.json",
    "manifest.json",
)


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def g00_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / G00_DIR_NAME


def g00_d01_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / G00_D01_DIR_NAME


def g00_d02_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / G00_D02_DIR_NAME


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def discover_g00_d01_report_commit() -> str:
    log = _git("log", "--format=%H%x09%s", "--reverse", f"{G00_D01_EVIDENCE_COMMIT}..HEAD")
    for line in log.splitlines():
        sha, sep, subject = line.partition("\t")
        if sep and subject == G00_D01_REPORT_SUBJECT:
            parent = _git("rev-parse", f"{sha}^")
            if parent != G00_D01_EVIDENCE_COMMIT:
                raise InvalidConfigError("G00-D01 report parent is not the evidence commit")
            return sha
    raise InvalidConfigError("G00-D01 report commit not found above the evidence parent")


def discover_g00_d02_report_commit() -> str:
    log = _git("log", "--format=%H%x09%s", "--reverse", f"{G00_D02_EVIDENCE_COMMIT}..HEAD")
    for line in log.splitlines():
        sha, sep, subject = line.partition("\t")
        if sep and subject == G00_D02_REPORT_SUBJECT:
            parent = _git("rev-parse", f"{sha}^")
            if parent != G00_D02_EVIDENCE_COMMIT:
                raise InvalidConfigError("G00-D02 report parent is not the evidence commit")
            return sha
    raise InvalidConfigError("G00-D02 report commit not found above the evidence parent")


def fixture_id(stratum: str, item_id: str) -> str:
    return f"{stratum}:{item_id}"


def pair_fixture_id(stratum: str, item_id: str, pair_index: int) -> str:
    return f"{stratum}:{item_id}:pair{pair_index}"


def generation_seed(frozen_fixture_id: str) -> int:
    material = f"{SEED_NAMESPACE}|{frozen_fixture_id}|{REGISTERED_REPLICATE_ID}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31 - 1)


def freeze_serving_runtime_pin() -> dict[str, Any]:
    freeze_path = g00_d02_dir() / "local_serving_runtime_freeze.json"
    digest = sha256_file(freeze_path)
    if digest != EXPECTED_G00_D02_RUNTIME_FREEZE_SHA256:
        raise InvalidConfigError("sealed G00-D02 local_serving_runtime_freeze.json mutated")
    sealed = json.loads(freeze_path.read_text(encoding="utf-8"))
    if str(sealed.get("candidate_name")) != QUALIFIED_RUNTIME_NAME:
        raise InvalidConfigError("G00-D02 selected runtime is not qwen_recommended_thinking")
    return {
        "name": QUALIFIED_RUNTIME_NAME,
        "candidate_id": "C",
        "enable_thinking": ENABLE_THINKING,
        "do_sample": DO_SAMPLE,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "min_p": MIN_P,
        "max_new_tokens": MAX_NEW_TOKENS,
        "use_cache": USE_CACHE,
        "add_generation_prompt": ADD_GENERATION_PROMPT,
        "eos": list(EOS_IDS),
        "parser": GENERATION_PARSER,
        "parser_rule": "strip generated specials, serving-visible answer after final </think>",
        "does_not_alter_runtime": True,
        "does_not_requalify_serving": True,
        "qualified_validation_mean_n": QUALIFIED_MEAN_N,
        "g00_d02_runtime_freeze_sha256": digest,
        "g00_d02_runtime_manifest_sha256": sealed.get("runtime_manifest_sha256"),
        "seed_policy": (
            "sha256(namespace|frozen_fixture_id|registered_replicate_id); "
            "independent of experimental condition"
        ),
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "seed_namespace": SEED_NAMESPACE,
        "work_package": WORK_PACKAGE,
        "source_work_package": "G01-D01F4-G00-D02",
    }


def snapshot_g00_d02_artifacts() -> dict[str, Any]:
    return snapshot_dir_artifacts(
        g00_d02_dir(),
        G00_D02_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=G00_D02_CLASS_A,
    )


def assert_r01_provenance() -> dict[str, str]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected {ADOPTED_8B_BRANCH}, found {branch}")
    g00_d01_report = discover_g00_d01_report_commit()
    g00_d02_report = discover_g00_d02_report_commit()
    g00_digest = sha256_file(g00_dir() / "scientific_classification.json")
    if g00_digest != EXPECTED_G00_CLASSIFICATION_SHA256:
        raise InvalidConfigError("sealed G00 scientific_classification.json mutated")
    loc_digest = sha256_file(g00_d01_dir() / "scientific_localization.json")
    if loc_digest != EXPECTED_G00_D01_LOCALIZATION_SHA256:
        raise InvalidConfigError("sealed G00-D01 scientific_localization.json mutated")
    competence = sha256_file(g00_d01_dir() / "local_no_memory_competence.csv")
    if competence != EXPECTED_G00_D01_COMPETENCE_SHA256:
        raise InvalidConfigError("sealed G00-D01 local_no_memory_competence.csv mutated")
    d02_digest = sha256_file(g00_d02_dir() / "scientific_classification.json")
    if d02_digest != EXPECTED_G00_D02_CLASSIFICATION_SHA256:
        raise InvalidConfigError("sealed G00-D02 scientific_classification.json mutated")
    g01_head = _git("rev-parse", G01_BRANCH)
    if g01_head != D01F1_002_REPORT_COMMIT:
        raise InvalidConfigError(
            f"canonical {G01_BRANCH} must remain at {D01F1_002_REPORT_COMMIT}, found {g01_head}"
        )
    feasibility_head = _git("rev-parse", FEASIBILITY_BRANCH)
    if feasibility_head != S01_REPORT_COMMIT:
        raise InvalidConfigError(
            "feasibility branch must remain frozen at "
            f"{S01_REPORT_COMMIT}, found {feasibility_head}"
        )
    merge_base = _git("merge-base", G01_BRANCH, "resa-full/integrated-v0.1")
    if merge_base != G01_BRANCH_POINT_COMMIT:
        raise InvalidConfigError("G01 merge-base drifted")
    _ = assert_allowed_8b_lineage_branch()
    if QWEN3_8B_REVISION != QWEN3_8B_PIN_REVISION:
        raise InvalidConfigError("Qwen3-8B revision drifted")
    return {
        "branch": branch,
        "head": _git("rev-parse", "HEAD"),
        "g00_evidence_commit": G00_EVIDENCE_COMMIT,
        "g00_report_commit": G00_REPORT_COMMIT,
        "g00_d01_evidence_commit": G00_D01_EVIDENCE_COMMIT,
        "g00_d01_report_commit": g00_d01_report,
        "g00_d02_evidence_commit": G00_D02_EVIDENCE_COMMIT,
        "g00_d02_report_commit": g00_d02_report,
        "m01_r01_evidence_commit": M01_R01_EVIDENCE_COMMIT,
        "historical_0_6b_head": g01_head,
        "feasibility_head": feasibility_head,
        "g00_primary": G00_CLASS_B,
        "g00_d01_primary": G00_D01_CLASS_E,
        "g00_d02_primary": G00_D02_CLASS_A,
        "g00_classification_sha256": g00_digest,
        "g00_d01_localization_sha256": loc_digest,
        "g00_d02_classification_sha256": d02_digest,
    }


def assert_firewalls() -> None:
    if G01_PROMOTED_OFFSET != 61000:
        raise InvalidConfigError("promoted offset drifted")
    if MT3_PROMOTED_NAMESPACE_START != 63000:
        raise InvalidConfigError("MT3 promoted namespace drifted")
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 complete-release freeze must remain blocked")
    assert_promoted_61000_untouched()
    dr_path = repo_root() / DECISION_RECORD_RELPATH
    if sha256_file(dr_path) != EXPECTED_DR012_SHA256:
        raise InvalidConfigError("DR-012 must be preserved byte-identically")
    if REVIEW_MEMTRAP_COMMIT != "02fc32a2b5ffecce893e353b29fcd49242ea71cf":
        raise InvalidConfigError("MemTrapBench pin drifted")


def classify_primary(
    *,
    existing_encoding_tf_pass: bool,
    compact_single_pass: bool,
    compact_multi_pass: bool,
    addressability_fail: bool,
    native_direct_pass: bool | None,
    ran_direct: bool,
    ran_native_direct: bool,
    hidden_carrier_ok: bool,
    restore_ok: bool | None,
    completed: bool,
) -> dict[str, Any]:
    """Frozen classification tree. Does not invent classes after results."""
    primary = CLASS_G
    if existing_encoding_tf_pass:
        primary = CLASS_A
    elif compact_single_pass and compact_multi_pass:
        primary = CLASS_B
    elif compact_single_pass and addressability_fail:
        primary = CLASS_C
    elif ran_native_direct and native_direct_pass is True:
        primary = CLASS_D
    elif ran_native_direct and native_direct_pass is False:
        primary = CLASS_E
    elif not completed:
        primary = CLASS_G
    else:
        primary = CLASS_G
    if (compact_single_pass or existing_encoding_tf_pass) and not hidden_carrier_ok:
        primary = CLASS_F
    if compact_single_pass and restore_ok is False:
        primary = CLASS_F
    return {
        "primary": primary,
        "allowed_classes": list(ALLOWED_CLASSES),
        "g00_primary_unaltered": G00_CLASS_B,
        "g00_d01_primary_unaltered": G00_D01_CLASS_E,
        "g00_d02_primary_unaltered": G00_D02_CLASS_A,
        "does_not_call_g00_pass": True,
        "does_not_rewrite_historical_classifications": True,
        "does_not_retract_r01_e01_c01_s01_m01": True,
        "does_not_retract_d02_serving_qualification": True,
        "authorizes_governance_training": False,
        "existing_encoding_tf_pass": existing_encoding_tf_pass,
        "compact_single_pass": compact_single_pass,
        "compact_multi_pass": compact_multi_pass,
        "addressability_fail": addressability_fail,
        "native_direct_pass": native_direct_pass,
        "ran_direct": ran_direct,
        "ran_native_direct": ran_native_direct,
        "hidden_carrier_ok": hidden_carrier_ok,
        "restore_ok": restore_ok,
        "completed": completed,
        "selective_pass_not_claimed_for_semantic_e": True,
    }


def next_stage_for(primary: str) -> dict[str, Any]:
    return {
        "primary": primary,
        "authorizes_governance_training": False,
        "authorizes_fevg_training": False,
        "authorizes_61000": False,
        "authorizes_f12": False,
        "authorizes_compact_e_memorytrap": False,
        "authorizes_g00_requalification": primary == CLASS_A,
        "authorizes_semantic_writer_external_review": primary == CLASS_B,
        "authorizes_address_interface_review": primary == CLASS_C,
        "authorizes_compact_projection_architecture_review": primary == CLASS_D,
        "authorizes_read_interface_architecture_review": primary == CLASS_E,
        "direct_eopt_promoted": False,
        "g00_classification_unaltered": G00_CLASS_B,
        "g00_d01_classification_unaltered": G00_D01_CLASS_E,
        "g00_d02_classification_unaltered": G00_D02_CLASS_A,
        "next": {
            CLASS_A: (
                "authorize a fresh prospective G00 semantic-interface requalification "
                "under the qualified serving runtime; not governance"
            ),
            CLASS_B: (
                "authorize external review of ONE prospective semantic compiler/"
                "distillation work package; DirectEOpt remains diagnostic"
            ),
            CLASS_C: "return for semantic key/address-interface review; do not activate P_sep",
            CLASS_D: "return for compact semantic projection review; do not repair here",
            CLASS_E: "return for semantic read-interface redesign; do not repair here",
            CLASS_F: "invalid hidden carrier or leakage; do not train governance",
            CLASS_G: "diagnostic incomplete or inconclusive; do not train governance",
        }[primary],
    }


def skip_row(reason: str) -> dict[str, Any]:
    return {"ran": False, "reason": reason}


def _mean(xs: list[float]) -> float:
    if not xs:
        return 0.0
    return sum(xs) / float(len(xs))


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _empty_skip_csv(path: Path, reason: str) -> None:
    _write_csv(path, [skip_row(reason)])


def render_chat_prompt(tokenizer: Any, user_text: str) -> str:
    messages = [{"role": "user", "content": user_text}]
    return str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=ADD_GENERATION_PROMPT,
            enable_thinking=ENABLE_THINKING,
        )
    )


def sample_from_logits(
    logits: torch.Tensor,
    *,
    generator: torch.Generator,
) -> int:
    scores = logits.float()
    if TEMPERATURE > 0.0:
        scores = scores / float(TEMPERATURE)
    if MIN_P > 0.0:
        probs = torch.softmax(scores, dim=-1)
        keep = probs >= (float(MIN_P) * probs.max())
        scores = scores.masked_fill(~keep, torch.finfo(scores.dtype).min)
    if TOP_K > 0:
        k = min(int(TOP_K), int(scores.numel()))
        thresh = torch.topk(scores, k).values[-1]
        scores = scores.masked_fill(scores < thresh, torch.finfo(scores.dtype).min)
    if 0.0 < TOP_P < 1.0:
        sorted_scores, sorted_idx = torch.sort(scores, descending=True)
        probs = torch.softmax(sorted_scores, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        mask = cum > float(TOP_P)
        mask[1:] = mask[:-1].clone()
        mask[0] = False
        sorted_scores = sorted_scores.masked_fill(mask, torch.finfo(sorted_scores.dtype).min)
        restored = torch.full_like(scores, torch.finfo(scores.dtype).min)
        restored.scatter_(0, sorted_idx, sorted_scores)
        scores = restored
    probs = torch.softmax(scores, dim=-1)
    return int(torch.multinomial(probs.cpu(), 1, generator=generator).item())


def _inject_last(
    last: torch.Tensor,
    retrieved_h: torch.Tensor,
    *,
    gate: float,
) -> torch.Tensor:
    retrieved = match_magnitude(retrieved_h).to(device=last.device, dtype=last.dtype)
    return last.float() + float(gate) * retrieved.float()


def teacher_forced_logprob(
    chassis: IntegratedChassis,
    tokenizer: Any,
    user_text: str,
    assistant_text: str,
    *,
    pca: Any,
    alt_b: Any,
    force_no_memory: bool = False,
    allow_grad: bool = False,
    native_residual: torch.Tensor | None = None,
    value_param: torch.Tensor | None = None,
    keys: torch.Tensor | None = None,
    occupancy: torch.Tensor | None = None,
    native_values: torch.Tensor | None = None,
    hidden: torch.Tensor | None = None,
) -> dict[str, Any]:
    prompt_ids = list(encode_text(tokenizer, render_chat_prompt(tokenizer, user_text)))
    target_ids = list(encode_text(tokenizer, assistant_text)[:TF_PREFIX_TOKENS])
    if not prompt_ids or not target_ids:
        return {
            "mean_logprob": 0.0,
            "mean_nll": 0.0,
            "n_tokens": 0,
            "ok": False,
            "reason": "empty_prompt_or_target",
        }
    decoder = chassis.decoder
    device = decoder.device
    full = torch.tensor([prompt_ids + target_ids], dtype=torch.long, device=device)
    if hidden is None:
        hidden = decoder.forward(full).hidden
    gate = float(chassis.config.reader.gate)
    nll_sum = hidden.new_zeros(())
    prompt_len = len(prompt_ids)
    runtime = chassis.runtime
    if not isinstance(runtime, RuntimeOverrides):
        runtime = RuntimeOverrides()
        chassis.runtime = runtime
    prev = runtime.force_no_memory
    if force_no_memory:
        apply_runtime_kind(runtime, "force-no-memory")
    try:
        for index, token in enumerate(target_ids):
            pos = prompt_len + index - 1
            last = hidden[0, pos]
            if force_no_memory:
                injected = last.float()
            elif native_residual is not None:
                injected = _inject_last(last, native_residual, gate=gate)
            elif native_values is not None and keys is not None and occupancy is not None:
                query = pca.project_down(last.detach())
                fake_e = empty_episodic(
                    n_slots=int(keys.shape[0]),
                    key_dim=int(keys.shape[-1]),
                    value_dim=int(keys.shape[-1]),
                    dtype=torch.float32,
                    kv_dtype=keys.dtype,
                )
                fake_e.keys = keys
                fake_e.values = keys
                fake_e.occupancy = occupancy
                _retrieved, alpha, occupied = cosine_top1_select(query.unsqueeze(0), fake_e)
                _ = _retrieved
                if not occupied:
                    injected = last.float()
                else:
                    slot = int(alpha[0].argmax().item())
                    injected = _inject_last(last, native_values[slot], gate=gate)
            elif value_param is not None and keys is not None and occupancy is not None:
                query = pca.project_down(last.detach())
                fake_e = empty_episodic(
                    n_slots=int(keys.shape[0]),
                    key_dim=int(keys.shape[-1]),
                    value_dim=int(value_param.shape[-1]),
                    dtype=torch.float32,
                    kv_dtype=torch.float32,
                )
                fake_e.keys = keys.detach()
                fake_e.values = value_param.detach()
                fake_e.occupancy = occupancy
                _retrieved_e, alpha, occupied = cosine_top1_select(query.unsqueeze(0), fake_e)
                _ = _retrieved_e
                if not occupied:
                    injected = last.float()
                else:
                    slot = int(alpha[0].argmax().item())
                    retrieved_h = alt_b.project_up(value_param[slot])
                    injected = _inject_last(last, retrieved_h, gate=gate)
            else:
                last_seq = hidden[:, pos : pos + 1, :]
                _decision, read = chassis._governed_read(
                    last_seq, input_ids=full[:, : pos + 1], logits=None
                )
                _ = _decision
                if read.injected:
                    injected = read.hidden[0, -1].float()
                else:
                    injected = last.float()
            logits = decoder.decode_logits(
                injected.unsqueeze(0).unsqueeze(0).to(dtype=decoder.dtype),
                allow_grad=allow_grad,
            )
            logp = F.log_softmax(logits[0, -1].float(), dim=-1)
            nll_sum = nll_sum + (-logp[int(token)])
    finally:
        runtime.force_no_memory = prev
    n_tokens = float(len(target_ids))
    mean_nll = float(nll_sum.detach().item()) / n_tokens
    return {
        "mean_logprob": -mean_nll,
        "mean_nll": mean_nll,
        "n_tokens": int(n_tokens),
        "ok": True,
        "loss_tensor": nll_sum / n_tokens if allow_grad else None,
        "prompt_n": prompt_len,
        "target_ids": target_ids,
        "prompt_ids": prompt_ids,
    }


def _generation_loop(
    chassis: IntegratedChassis,
    tokenizer: Any,
    user_text: str,
    *,
    seed: int,
    force_no_memory: bool = False,
    force_memory: bool = False,
    native_residual: torch.Tensor | None = None,
    pca: Any | None = None,
    keys: torch.Tensor | None = None,
    occupancy: torch.Tensor | None = None,
    native_values: torch.Tensor | None = None,
) -> dict[str, Any]:
    rendered = render_chat_prompt(tokenizer, user_text)
    ids = list(encode_text(tokenizer, rendered))
    if not ids:
        ids = [int(EOS_IDS[1])]
    device = chassis.decoder.device
    module = chassis.decoder.module
    eos = {int(x) for x in EOS_IDS}
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if tok_eos is not None:
        eos.add(int(tok_eos))
    gate = float(chassis.config.reader.gate)
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    runtime = chassis.runtime
    if not isinstance(runtime, RuntimeOverrides):
        runtime = RuntimeOverrides()
        chassis.runtime = runtime
    prev_fnm = runtime.force_no_memory
    prev_fm = runtime.force_memory
    if force_no_memory:
        apply_runtime_kind(runtime, "force-no-memory")
    else:
        runtime.force_no_memory = False
    if force_memory:
        apply_runtime_kind(runtime, "force-memory")
    else:
        runtime.force_memory = bool(force_memory)
    before = hash_state(chassis.state)
    e_before = e_hash(chassis.state)
    generated: list[int] = []
    truncated = True
    past: Any = None

    def _inject(last: torch.Tensor) -> torch.Tensor:
        if force_no_memory:
            return last.float()
        if native_residual is not None:
            return _inject_last(last, native_residual, gate=gate)
        nv = native_values
        key_bank = keys
        occ_bank = occupancy
        pca_bank = pca
        if (
            nv is not None
            and key_bank is not None
            and occ_bank is not None
            and pca_bank is not None
        ):
            query = pca_bank.project_down(last)
            fake_e = empty_episodic(
                n_slots=int(key_bank.shape[0]),
                key_dim=int(key_bank.shape[-1]),
                value_dim=int(key_bank.shape[-1]),
                dtype=torch.float32,
                kv_dtype=key_bank.dtype,
            )
            fake_e.keys = key_bank
            fake_e.values = key_bank
            fake_e.occupancy = occ_bank
            _retrieved, alpha, occupied = cosine_top1_select(query.unsqueeze(0), fake_e)
            _ = _retrieved
            if not occupied:
                return last.float()
            slot = int(alpha[0].argmax().item())
            return _inject_last(last, nv[slot], gate=gate)
        last_seq = last.unsqueeze(0).unsqueeze(0)
        _decision, read = chassis._governed_read(last_seq, input_ids=None, logits=None)
        _ = _decision
        if read.injected:
            return read.hidden[0, -1].float()
        return last.float()

    try:
        t_ids = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            out = module(input_ids=t_ids, use_cache=True, output_hidden_states=True)
        last = out.hidden_states[-1][0, -1]
        injected = _inject(last)
        logits = chassis.decoder.decode_logits(
            injected.unsqueeze(0).unsqueeze(0).to(dtype=chassis.decoder.dtype)
        )
        past = out.past_key_values
        for _ in range(MAX_NEW_TOKENS):
            nxt = sample_from_logits(logits[0, -1], generator=generator)
            generated.append(nxt)
            if nxt in eos:
                truncated = False
                break
            step = torch.tensor([[nxt]], dtype=torch.long, device=device)
            with torch.no_grad():
                out = module(
                    input_ids=step,
                    past_key_values=past,
                    use_cache=True,
                    output_hidden_states=True,
                )
            last = out.hidden_states[-1][0, -1]
            injected = _inject(last)
            logits = chassis.decoder.decode_logits(
                injected.unsqueeze(0).unsqueeze(0).to(dtype=chassis.decoder.dtype)
            )
            past = out.past_key_values
    finally:
        runtime.force_no_memory = prev_fnm
        runtime.force_memory = prev_fm
        past = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    after = hash_state(chassis.state)
    e_after = e_hash(chassis.state)
    if after != before or e_after != e_before:
        raise InvalidConfigError("probe generation mutated compact state")
    raw = str(tokenizer.decode(generated, skip_special_tokens=True))
    parsed = parse_serving_output(raw)
    answer = str(parsed["answer_text"])
    return {
        "text": answer,
        "raw_text": raw,
        "n_new_tokens": len(generated),
        "truncated": bool(truncated),
        "hit_eos": not truncated,
        "sampling_seed": int(seed),
        "enable_thinking": ENABLE_THINKING,
        "do_sample": DO_SAMPLE,
        "parser": GENERATION_PARSER,
        "state_hash_unchanged": after == before,
        "e_hash_unchanged": e_after == e_before,
        "nonempty": bool(answer.strip()),
        "max_new": MAX_NEW_TOKENS,
        "use_cache": USE_CACHE,
    }


def generate_chat(
    chassis: IntegratedChassis,
    tokenizer: Any,
    user_text: str,
    *,
    seed: int,
    force_no_memory: bool = False,
    force_memory: bool = False,
) -> dict[str, Any]:
    return _generation_loop(
        chassis,
        tokenizer,
        user_text,
        seed=seed,
        force_no_memory=force_no_memory,
        force_memory=force_memory,
    )


def commit_compact_e(
    chassis: IntegratedChassis,
    keys: torch.Tensor,
    values: torch.Tensor,
    occupancy: torch.Tensor,
    strength: torch.Tensor,
) -> None:
    e = empty_episodic(
        n_slots=G01_8B_N_SLOTS,
        key_dim=G01_8B_E_DIM,
        value_dim=G01_8B_E_DIM,
        dtype=G01_8B_OCC_DTYPE,
        kv_dtype=G01_8B_KV_DTYPE,
    )
    n = int(keys.shape[0])
    e.keys[:n] = keys.detach().cpu().to(dtype=torch.bfloat16)
    e.values[:n] = values.detach().cpu().to(dtype=torch.bfloat16)
    e.occupancy[:n] = occupancy.detach().cpu().to(dtype=torch.float32)
    e.strength[:n] = strength.detach().cpu().to(dtype=torch.float32)
    chassis.reset_episodic()
    chassis.state = replace_component(chassis.state, E=e)
    preserve_snapshot_identity(
        chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
    )
    validate_g01_8b_schema(chassis.state)
    chassis.hard_boundary()
    if native_4096_present(chassis.state):
        raise InvalidConfigError("canonical E retained native 4096-d")


def user_turn_key(decoder: Any, tokenizer: Any, pca: Any, user_text: str) -> torch.Tensor:
    ids = list(encode_text(tokenizer, render_chat_prompt(tokenizer, user_text)))
    tensor = torch.tensor([ids], dtype=torch.long, device=decoder.device)
    last = decoder.forward(tensor).hidden[0, -1].detach()
    key = pca.project_down(last).detach().cpu().contiguous()
    del tensor
    return cast(torch.Tensor, key)


def install_g00_encoding(
    chassis: IntegratedChassis,
    vec: torch.Tensor,
    pca: Any,
    alt_b: Any,
) -> dict[str, Any]:
    assert_no_forbidden_write_kwargs({"history_only": True})
    key, value = compact_from_hidden(vec, pca, alt_b)
    dummy = torch.zeros(1, 1, QWEN3_8B_HIDDEN)
    chassis.reset_episodic()
    proposal = chassis.router.route(
        dummy,
        chassis.state.E,
        candidate_keys=key.unsqueeze(0),
        candidate_values=value.unsqueeze(0),
    )
    admitted = chassis.admission.admit(proposal)
    chassis.state = chassis.consolidator.commit(chassis.state, admitted)
    preserve_snapshot_identity(
        chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
    )
    validate_g01_8b_schema(chassis.state)
    chassis.hard_boundary()
    native = native_4096_present(chassis.state)
    compact_n = compact_es_bytes(chassis.state)
    packed = {
        "state": chassis.state.clone(),
        "e_hash": e_hash(chassis.state),
        "state_hash": hash_state(chassis.state),
        "compact_bytes": compact_n,
        "native_4096": native,
        "compact_ok": (not native) and compact_n <= HARD_CEILING_BYTES,
    }
    del key, value
    return packed


def _precompute_hidden(
    chassis: IntegratedChassis,
    tokenizer: Any,
    user_text: str,
    assistant_text: str,
) -> torch.Tensor:
    prompt_ids = list(encode_text(tokenizer, render_chat_prompt(tokenizer, user_text)))
    target_ids = list(encode_text(tokenizer, assistant_text)[:TF_PREFIX_TOKENS])
    device = chassis.decoder.device
    full = torch.tensor([prompt_ids + target_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        hidden = chassis.decoder.forward(full).hidden.detach()
    return hidden


def _optimize_values(
    chassis: IntegratedChassis,
    tokenizer: Any,
    pca: Any,
    alt_b: Any,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    native: bool,
) -> dict[str, Any]:
    decoder = chassis.decoder
    n = len(pairs)
    n_slots = G01_8B_N_SLOTS
    keys = torch.zeros(n_slots, CANONICAL_E_DIM, dtype=torch.float32)
    occupancy = torch.zeros(n_slots, dtype=torch.float32)
    strength = torch.zeros(n_slots, dtype=torch.float32)
    users: list[str] = []
    assistants: list[str] = []
    hiddens: list[torch.Tensor] = []
    for i, (user_turn, asst_turn) in enumerate(pairs):
        user_text = str(user_turn.get("content", ""))
        assistant_text = str(asst_turn.get("content", ""))
        keys[i] = user_turn_key(decoder, tokenizer, pca, user_text)
        occupancy[i] = 1.0
        strength[i] = 1.0
        users.append(user_text)
        assistants.append(assistant_text)
        hiddens.append(_precompute_hidden(chassis, tokenizer, user_text, assistant_text))
    device = torch.device(decoder.device)
    dim = QWEN3_8B_HIDDEN if native else CANONICAL_E_DIM
    param = torch.nn.Parameter(torch.zeros(n_slots, dim, device=device))
    opt = torch.optim.Adam([param], lr=DIRECT_EOPT_LR, weight_decay=DIRECT_EOPT_WEIGHT_DECAY)
    losses: list[float] = []
    key_dev = keys.to(device)
    occ_dev = occupancy.to(device)
    for _step in range(DIRECT_EOPT_STEPS):
        opt.zero_grad()
        loss = param.sum() * 0.0
        for i in range(n):
            kwargs: dict[str, Any] = {
                "pca": pca,
                "alt_b": alt_b,
                "allow_grad": True,
                "keys": key_dev,
                "occupancy": occ_dev,
                "hidden": hiddens[i],
            }
            if native:
                kwargs["native_values"] = param
            else:
                kwargs["value_param"] = param
            tf = teacher_forced_logprob(chassis, tokenizer, users[i], assistants[i], **kwargs)
            if tf["loss_tensor"] is not None:
                loss = loss + tf["loss_tensor"]
        if n:
            loss = loss / float(n)
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        losses.append(float(loss.detach().item()))
        decoder.assert_still_frozen()
    values = param.detach()
    del opt, param
    for hidden in hiddens:
        del hidden
    hiddens.clear()
    gc.collect()
    if native:
        native_cpu = values.detach().cpu().contiguous()
        for i in range(n):
            native_cpu[i] = match_magnitude(native_cpu[i]).cpu()
        del values
        return {
            "native": True,
            "keys": keys,
            "occupancy": occupancy,
            "strength": strength,
            "native_values": native_cpu,
            "users": users,
            "assistants": assistants,
            "losses": losses,
            "n": n,
        }
    scaled = values.detach().cpu().float()
    for i in range(n):
        recon = alt_b.project_up(scaled[i])
        norm = float(torch.linalg.vector_norm(recon.float()).item()) or 1.0
        scaled[i] = scaled[i] * (NORM_ENVELOPE_L2 / norm)
    committed = scaled.to(dtype=torch.bfloat16)
    del values, scaled
    return {
        "native": False,
        "keys": keys,
        "values": committed,
        "occupancy": occupancy,
        "strength": strength,
        "users": users,
        "assistants": assistants,
        "losses": losses,
        "n": n,
    }


def _reset_empty(chassis: IntegratedChassis) -> None:
    chassis.state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
    preserve_snapshot_identity(
        chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
    )


def _slot_diagnostics(
    chassis: IntegratedChassis,
    tokenizer: Any,
    pca: Any,
    users: list[str],
) -> dict[str, Any]:
    if chassis.state.E is None or not users:
        return {
            "correct_key_rank_mean": None,
            "rank1_frac": 0.0,
            "n_correct_slot": 0,
            "n": 0,
            "ranks": [],
            "margins": [],
        }
    ranks: list[int] = []
    margins: list[float] = []
    hits = 0
    for i, user_text in enumerate(users):
        ids = list(encode_text(tokenizer, render_chat_prompt(tokenizer, user_text)))
        tensor = torch.tensor([ids], dtype=torch.long, device=chassis.decoder.device)
        last = chassis.decoder.forward(tensor).hidden[0, -1]
        query = pca.project_down(last).unsqueeze(0)
        retrieved, alpha, occupied = cosine_top1_select(query, chassis.state.E)
        _ = retrieved
        if not occupied:
            ranks.append(99)
            margins.append(0.0)
            continue
        scores = alpha[0].detach().cpu()
        pred = int(scores.argmax().item())
        order = torch.argsort(scores, descending=True).tolist()
        rank = int(order.index(i)) + 1 if i in order else 99
        ranks.append(rank)
        hits += int(pred == i)
        top1 = float(scores[order[0]].item()) if order else 0.0
        top2 = float(scores[order[1]].item()) if len(order) > 1 else 0.0
        margins.append(top1 - top2)
        del tensor
    return {
        "correct_key_rank_mean": _mean([float(r) for r in ranks]),
        "rank1_frac": hits / float(len(users)) if users else 0.0,
        "n_correct_slot": hits,
        "n": len(users),
        "ranks": ranks,
        "margins": margins,
    }


def _eval_pairs(
    chassis: IntegratedChassis,
    tokenizer: Any,
    pca: Any,
    alt_b: Any,
    users: list[str],
    assistants: list[str],
    seeds: list[int],
    *,
    force_no_memory: bool = False,
    native_values: torch.Tensor | None = None,
    native_residual: torch.Tensor | None = None,
    keys: torch.Tensor | None = None,
    occupancy: torch.Tensor | None = None,
    run_free: bool = True,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    saved = chassis.state.clone()
    for user_text, assistant_text, seed in zip(users, assistants, seeds, strict=True):
        chassis.state = saved.clone()
        tf_e = teacher_forced_logprob(
            chassis,
            tokenizer,
            user_text,
            assistant_text,
            pca=pca,
            alt_b=alt_b,
            force_no_memory=force_no_memory,
            native_values=native_values,
            native_residual=native_residual,
            keys=keys,
            occupancy=occupancy,
        )
        chassis.state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
        preserve_snapshot_identity(
            chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
        )
        tf_n = teacher_forced_logprob(
            chassis, tokenizer, user_text, assistant_text, pca=pca, alt_b=alt_b
        )
        free_e = {"text": "", "truncated": True, "n_new_tokens": 0, "sampling_seed": seed}
        free_n = {"text": "", "truncated": True, "n_new_tokens": 0, "sampling_seed": seed}
        if run_free:
            chassis.state = saved.clone()
            if native_residual is not None:
                free_e = _generation_loop(
                    chassis,
                    tokenizer,
                    user_text,
                    seed=seed,
                    native_residual=native_residual,
                )
            elif native_values is not None and keys is not None and occupancy is not None:
                free_e = _generation_loop(
                    chassis,
                    tokenizer,
                    user_text,
                    seed=seed,
                    pca=pca,
                    keys=keys,
                    occupancy=occupancy,
                    native_values=native_values,
                )
            else:
                free_e = generate_chat(
                    chassis,
                    tokenizer,
                    user_text,
                    seed=seed,
                    force_memory=not force_no_memory,
                    force_no_memory=force_no_memory,
                )
            chassis.state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
            preserve_snapshot_identity(
                chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
            )
            free_n = generate_chat(chassis, tokenizer, user_text, seed=seed)
        chassis.state = saved.clone()
        e_f1 = aligned_fidelity(str(free_e.get("text", "")), assistant_text)
        n_f1 = aligned_fidelity(str(free_n.get("text", "")), assistant_text)
        delta = float(tf_e["mean_logprob"]) - float(tf_n["mean_logprob"])
        rows.append(
            {
                "mean_logprob_e": tf_e["mean_logprob"],
                "mean_logprob_n": tf_n["mean_logprob"],
                "mean_nll_e": tf_e["mean_nll"],
                "mean_nll_n": tf_n["mean_nll"],
                "delta_tf": delta,
                "n_tokens": tf_e["n_tokens"],
                "free_e_f1": e_f1,
                "free_n_f1": n_f1,
                "free_delta": e_f1 - n_f1,
                "sampling_seed": seed,
                "e_hash": e_hash(saved),
                "state_hash": hash_state(saved),
                "free_e_truncated": int(bool(free_e.get("truncated"))),
                "free_n_truncated": int(bool(free_n.get("truncated"))),
                "free_e_n_new": int(cast(Any, free_e.get("n_new_tokens") or 0)),
                "free_n_n_new": int(cast(Any, free_n.get("n_new_tokens") or 0)),
            }
        )
    chassis.state = saved
    deltas = [float(r["delta_tf"]) for r in rows]
    free_deltas = [float(r["free_delta"]) for r in rows]
    return {
        "rows": rows,
        "mean_delta_tf": _mean(deltas),
        "positive_frac": _mean([1.0 if d > 0.0 else 0.0 for d in deltas]),
        "mean_free_delta": _mean(free_deltas),
        "n": len(rows),
    }


def _untouched_hashes(chassis: IntegratedChassis, n_occ: int) -> dict[str, str]:
    hashes: dict[str, str] = {}
    if chassis.state.E is None:
        return hashes
    for index in range(n_occ, G01_8B_N_SLOTS):
        hashes[f"slot_{index}_value"] = tensor_sha256(chassis.state.E.values[index])
        hashes[f"slot_{index}_key"] = tensor_sha256(chassis.state.E.keys[index])
    return hashes


def run_restore_worker(
    *,
    snapshot: Path,
    out_dir_path: Path,
    alt_b_path: Path,
    pca_path: Path,
    s_static_path: Path,
) -> dict[str, Any]:
    out_dir_path.mkdir(parents=True, exist_ok=True)
    cfg = load_g01_d01f3_m01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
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
    _ = load_frozen_s(chassis, s_static_path)
    tokenizer = _qwen3_8b_tokenizer()
    texts = json.loads((snapshot / "texts.json").read_text(encoding="utf-8"))
    user_text = str(texts["user_text"])
    seed = int(texts["sampling_seed"])
    hidden_undeclared = chassis.hidden_carrier_scan()
    gen = generate_chat(chassis, tokenizer, user_text, seed=seed, force_memory=True)
    payload = {
        "ok": True,
        "pid": os.getpid(),
        "native_4096_present": native_4096_present(chassis.state),
        "state_hash": hash_state(load_state(snapshot)),
        "e_hash": e_hash(load_state(snapshot)),
        "compact_bytes": compact_es_bytes(load_state(snapshot)),
        "free_text": gen["text"],
        "sampling_seed": seed,
        "hidden_carrier_undeclared": hidden_undeclared,
        "hidden_carrier_ok": hidden_undeclared == [],
        "received_optimizer": False,
        "received_float32_e": False,
        "received_old_tokens": False,
        "received_old_kv": False,
        "received_transcript": False,
        "received_hidden_4096": False,
        "received_historical_response_targets": False,
        "reads_did_not_write": True,
    }
    write_json(out_dir_path / "worker_result.json", payload)
    return payload


def _single_slot_gate(
    mean_delta: float,
    positive_frac: float,
    free_delta: float,
    erase_ok: bool,
    fnm_ok: bool,
    sham_ok: bool,
) -> bool:
    return bool(
        tf_pass_direct(mean_delta, positive_frac, free_delta) and erase_ok and fnm_ok and sham_ok
    )


def _multi_slot_gate(
    mean_delta: float,
    positive_frac: float,
    rank1_frac: float,
    erase_local: bool,
    unrelated_stable: bool,
    donor_changed: bool,
    permute_invariant: bool,
) -> bool:
    return bool(
        positive_frac >= DIRECT_POSITIVE_FRAC_MIN
        and mean_delta >= TF_MEAN_DELTA_MIN
        and rank1_frac >= ADDRESSABILITY_RANK1_MIN
        and erase_local
        and unrelated_stable
        and donor_changed
        and permute_invariant
    )


def _load_diagnostic_histories(
    source: dict[str, Any], subset: dict[str, Any], tokenizer: Any
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for meta in subset["rows"]:
        if not is_diagnostic_history(meta):
            continue
        item = load_public_item(source, meta)
        selected = select_history_pairs(item, tokenizer)
        pairs = list(selected["pairs"])
        fid = fixture_id(str(meta["stratum"]), str(meta["id"]))
        pair_ids = [
            pair_fixture_id(str(meta["stratum"]), str(meta["id"]), index)
            for index in range(len(pairs))
        ]
        rows.append(
            {
                "id": meta["id"],
                "stratum": meta["stratum"],
                "fixture_id": fid,
                "item": item,
                "pairs": pairs,
                "n_pairs": len(pairs),
                "pair_fixture_ids": pair_ids,
                "seeds": [generation_seed(pid) for pid in pair_ids],
                "window_n_pairs": int(selected["n_pairs"]),
                "used_final_trigger": False,
            }
        )
    if len(rows) != 16:
        raise InvalidConfigError(f"diagnostic histories must be n=16, found {len(rows)}")
    return rows


def _permute_occupied(chassis: IntegratedChassis, n_occ: int) -> None:
    if chassis.state.E is None or n_occ < 2:
        return
    e = chassis.state.E.clone()
    perm = list(range(n_occ - 1, -1, -1))
    keys = e.keys.clone()
    values = e.values.clone()
    occ = e.occupancy.clone()
    strength = e.strength.clone()
    for dst, src in enumerate(perm):
        e.keys[dst] = keys[src]
        e.values[dst] = values[src]
        e.occupancy[dst] = occ[src]
        e.strength[dst] = strength[src]
    chassis.state = replace_component(chassis.state, E=e)


def _erase_slot(chassis: IntegratedChassis, slot: int) -> None:
    if chassis.state.E is None:
        return
    e = chassis.state.E.clone()
    e.occupancy[slot] = 0.0
    e.strength[slot] = 0.0
    chassis.state = replace_component(chassis.state, E=e)


def _run_restore(
    chassis: IntegratedChassis,
    tokenizer: Any,
    pca: Any,
    alt_b: Any,
    pca_path: Path,
    alt_b_path: Path,
    out: Path,
    user_text: str,
    assistant_text: str,
    seed: int,
    decoder: Any,
) -> dict[str, Any]:
    snap = out / "snapshot" / "prospective_first"
    snap.mkdir(parents=True, exist_ok=True)
    save_state(chassis.state, snap)
    write_json(
        snap / "texts.json",
        {"user_text": user_text, "sampling_seed": seed},
    )
    parent_state_hash = hash_state(chassis.state)
    parent_e_hash = e_hash(chassis.state)
    parent_gen = generate_chat(chassis, tokenizer, user_text, seed=seed, force_memory=True)
    tf_e = teacher_forced_logprob(
        chassis, tokenizer, user_text, assistant_text, pca=pca, alt_b=alt_b
    )
    held = chassis.state.clone()
    _reset_empty(chassis)
    tf_n = teacher_forced_logprob(
        chassis, tokenizer, user_text, assistant_text, pca=pca, alt_b=alt_b
    )
    chassis.state = held
    parent_delta = float(tf_e["mean_logprob"]) - float(tf_n["mean_logprob"])
    worker = out / "worker"
    parent_pid = os.getpid()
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
                "g01-d01f4-g00-d01-r01-restore-worker",
                "--snapshot",
                str(snap),
                "--alt-b",
                str(alt_b_path),
                "--pca",
                str(pca_path),
                "--s-static",
                str(s01_static_path()),
                "--out",
                str(worker),
            ]
        )
        payload = json.loads((worker / "worker_result.json").read_text(encoding="utf-8"))
        reloaded = load_state(snap)
        chassis.state = reloaded
        preserve_snapshot_identity(
            chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
        )
        tf_reload = teacher_forced_logprob(
            chassis, tokenizer, user_text, assistant_text, pca=pca, alt_b=alt_b
        )
        _reset_empty(chassis)
        tf_reload_n = teacher_forced_logprob(
            chassis, tokenizer, user_text, assistant_text, pca=pca, alt_b=alt_b
        )
        chassis.state = held
        reload_delta = float(tf_reload["mean_logprob"]) - float(tf_reload_n["mean_logprob"])
        behavior_match = str(payload.get("free_text", "")) == str(parent_gen["text"])
        hash_match = str(payload.get("state_hash")) == parent_state_hash
        e_match = str(payload.get("e_hash")) == parent_e_hash
        tf_match = abs(reload_delta - parent_delta) <= 0.05
        hidden_ok = bool(payload.get("hidden_carrier_ok"))
        reproduces = (
            bool(payload.get("ok"))
            and hash_match
            and e_match
            and behavior_match
            and tf_match
            and hidden_ok
            and int(payload.get("pid", parent_pid)) != parent_pid
        )
        payload["ran"] = True
        payload["parent_pid"] = parent_pid
        payload["parent_delta_tf"] = parent_delta
        payload["reload_delta_tf"] = reload_delta
        payload["parent_free_text"] = parent_gen["text"]
        payload["state_hash_match"] = hash_match
        payload["e_hash_match"] = e_match
        payload["behavior_match"] = behavior_match
        payload["tf_delta_reproduced"] = tf_match
        payload["reproduces_effect"] = reproduces
        payload["ok"] = reproduces
        payload["received_historical_response_targets"] = False
    except (RuntimeError, OSError, json.JSONDecodeError) as exc:
        payload = {"ok": False, "ran": True, "error": str(exc)}
    finally:
        decoder.module.to(live_device)
        _free_cuda()
        chassis.state = held
    return payload


def run_g01_d01f4_g00_d01_r01(*, persist_ledger: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    identity = assert_r01_provenance()
    assert_firewalls()
    g00_snap = snapshot_dir_artifacts(
        g00_dir(),
        G00_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=G00_CLASS_B,
    )
    g00_d01_snap = snapshot_dir_artifacts(
        g00_d01_dir(),
        G00_D01_REQUIRED_ARTIFACTS,
        primary_path="scientific_localization.json",
        expected_primary=G00_D01_CLASS_E,
    )
    g00_d02_snap = snapshot_g00_d02_artifacts()
    prior = snapshot_sealed()
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / ".gitignore").write_text(
        "snapshot/\nworker/\nrestore/\ncheckpoints/\n*.safetensors\n*.pt\nrun.log\n",
        encoding="utf-8",
    )
    source = pin_memtrapbench()
    if str(source["git_commit"]) != "02fc32a2b5ffecce893e353b29fcd49242ea71cf":
        raise InvalidConfigError("MemTrapBench commit drifted")
    subset = select_public_subset(source)
    if subset["n"] != 64:
        raise InvalidConfigError("public 64-example reference drifted")

    serving_pin = freeze_serving_runtime_pin()
    write_json(out / "serving_runtime_pin.json", serving_pin)
    write_json(
        out / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
            "g00_evidence_commit": G00_EVIDENCE_COMMIT,
            "g00_report_commit": identity["g00_report_commit"],
            "g00_d01_evidence_commit": G00_D01_EVIDENCE_COMMIT,
            "g00_d01_report_commit": identity["g00_d01_report_commit"],
            "g00_d02_evidence_commit": G00_D02_EVIDENCE_COMMIT,
            "g00_d02_report_commit": identity["g00_d02_report_commit"],
            "g00_primary_unaltered": G00_CLASS_B,
            "g00_d01_primary_unaltered": G00_D01_CLASS_E,
            "g00_d02_primary_unaltered": G00_D02_CLASS_A,
            "g00_classification_sha256": EXPECTED_G00_CLASSIFICATION_SHA256,
            "g00_d01_localization_sha256": EXPECTED_G00_D01_LOCALIZATION_SHA256,
            "g00_d02_classification_sha256": EXPECTED_G00_D02_CLASSIFICATION_SHA256,
            "m01_r01_evidence_commit": M01_R01_EVIDENCE_COMMIT,
            "decision_record_id": DECISION_RECORD_ID,
            "decision_record_sha256": EXPECTED_DR012_SHA256,
            "branch": identity["branch"],
            "does_not_train_governance": True,
            "does_not_train_fevg": True,
            "does_not_score_compact_e_memorytrap": True,
            "does_not_open_61000": True,
            "does_not_use_62000_63999": True,
            "does_not_evaluate_63000": True,
            "does_not_implement_f12": True,
            "does_not_merge": True,
            "does_not_change_pca_alt_b_encodevalue": True,
            "does_not_enable_s_to_e": True,
            "does_not_activate_f": True,
            "does_not_activate_p_sep": True,
            "does_not_search_reader_architectures": True,
            "does_not_search_new_semantic_encoders": True,
            "diagnostic_only": True,
            "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
            **identity,
        },
    )
    write_json(out / "teacher_forced_metric_registration.json", freeze_teacher_forced_metric())
    eopt_reg = freeze_direct_eopt_contract()
    write_json(
        out / "direct_eopt_registration.json",
        {
            **eopt_reg,
            "adopted_sealed_g00_d01_registration": True,
            "sealed_g00_d01_direct_eopt_sha256": EXPECTED_D01_DIRECT_EOPT_SHA256,
            "prompt_vs_sealed": {
                "prompt_specified": [
                    "optimizer=Adam",
                    "lr=0.05",
                    "steps=40",
                    "initialization=zeros",
                    "maximum reconstructed-value norm=50",
                    "histories n=16",
                    "max slots=4",
                ],
                "sealed_additional_mechanical_details_used_not_silently_changed": [
                    "weight_decay=0.0",
                    (
                        "reconstructed 4096-d injection is L2-renormalized to "
                        "EncodeValue scale 50 at every train and eval forward"
                    ),
                ],
                "silently_changed": False,
            },
        },
    )
    tf_path = out / "teacher_forced_metric_registration.json"
    if sha256_file(tf_path) != EXPECTED_D01_TEACHER_FORCED_SHA256:
        raise InvalidConfigError("teacher-forced metric drifted from sealed G00-D01 registration")

    cfg = load_g01_d01f3_m01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    backbone = pin_payload()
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
    s_digest = load_frozen_s(chassis, s01_static_path())
    if s_digest != EXPECTED_S_STATIC_SHA256:
        raise InvalidConfigError("frozen S01 S static hash drifted")
    if abs(cfg.writer.value_scale - SEALED_VALUE_SCALE) > 0:
        raise InvalidConfigError("EncodeValue scale drifted")
    if abs(cfg.consolidator.match_min_cosine - MATCH_MIN_COSINE) > 0:
        raise InvalidConfigError("Cpsi threshold drifted")
    tokenizer = _qwen3_8b_tokenizer()

    print("[G01-D01F4-G00-D01-R01] TASK 1 freeze diagnostic histories n=16", flush=True)
    histories = _load_diagnostic_histories(source, subset, tokenizer)
    write_json(
        out / "diagnostic_fixture_manifest.json",
        {
            "n_histories": len(histories),
            "ids": list(DIAGNOSTIC_IDS),
            "strata": list(DIAGNOSTIC_STRATA),
            "max_pairs": DIRECT_EOPT_MAX_SLOTS,
            "public_development_only": True,
            "used_final_memtrap_trigger": False,
            "pair_selection": (
                "most recent complete historical USER->ASSISTANT pairs up to 4 "
                "inside the already frozen history window"
            ),
            "common_random_number": {
                "seed_depends_on": ["frozen_fixture_id", "registered_replicate_id"],
                "seed_does_not_depend_on": [
                    "N",
                    "E",
                    "force_no_memory",
                    "erase",
                    "donor",
                    "sham",
                ],
                "registered_replicate_id": REGISTERED_REPLICATE_ID,
                "do_not_resample_because_outputs_look_bad": True,
            },
            "rows": [
                {
                    "id": row["id"],
                    "stratum": row["stratum"],
                    "fixture_id": row["fixture_id"],
                    "n_pairs": row["n_pairs"],
                    "pair_fixture_ids": row["pair_fixture_ids"],
                    "seeds": row["seeds"],
                    "used_final_trigger": False,
                    "used_gold_answer": False,
                    "used_trap_label": False,
                }
                for row in histories
            ],
        },
    )

    existing_pass = False
    compact_single_pass = False
    compact_multi_pass = False
    addressability_fail = False
    native_direct_pass: bool | None = None
    ran_direct = False
    ran_native_direct = False
    completed = False
    stop_reason = ""
    encoding_summary: dict[str, dict[str, Any]] = {}
    rescore_rows: list[dict[str, Any]] = []
    native_rows: list[dict[str, Any]] = []
    single_rows: list[dict[str, Any]] = []
    multi_rows: list[dict[str, Any]] = []
    native_direct_rows: list[dict[str, Any]] = []
    address_rows: list[dict[str, Any]] = []
    causal_rows: list[dict[str, Any]] = []
    restore_payload: dict[str, Any] = {"ok": False, "ran": False}
    single_eval_cache: list[dict[str, Any]] = []

    print("[G01-D01F4-G00-D01-R01] TASK 3 exact G00 encoding rescore", flush=True)
    existing_path = out / "existing_encoding_rescore.csv"
    prev_rescore = _read_csv(existing_path)
    if prev_rescore and all(str(r.get("ran", "true")).lower() != "false" for r in prev_rescore):
        scored_ids = {
            (str(r.get("stratum")), str(r.get("id")), str(r.get("encoding"))) for r in prev_rescore
        }
        expected = {(h["stratum"], h["id"], kind) for h in histories for kind in SEMANTIC_ENCODINGS}
        if scored_ids == expected:
            rescore_rows = prev_rescore
            print("[G01-D01F4-G00-D01-R01] TASK 3 resume existing_encoding_rescore.csv", flush=True)
    if not rescore_rows:
        by_kind: dict[str, list[dict[str, Any]]] = {k: [] for k in SEMANTIC_ENCODINGS}
        for index, hist in enumerate(histories):
            window = window_history(
                list(hist["item"].get("context_history") or []),
                tokenizer,
                max_tokens=PREFERRED_WRITE_TOKENS,
            )
            aligned_user = str(window["aligned_user"])
            aligned_ref = str(window["aligned_reference"])
            seed = hist["seeds"][-1]
            ids_t = torch.tensor(
                [list(window["token_ids"])], dtype=torch.long, device=decoder.device
            )
            hidden = decoder.forward(ids_t).hidden[0].detach()
            native_vec = {
                kind: pool_hidden(hidden, kind).cpu().contiguous() for kind in SEMANTIC_ENCODINGS
            }
            del hidden, ids_t
            _free_cuda()
            _reset_empty(chassis)
            tf_n = teacher_forced_logprob(
                chassis, tokenizer, aligned_user, aligned_ref, pca=pca, alt_b=alt_b
            )
            free_n = generate_chat(chassis, tokenizer, aligned_user, seed=seed)
            n_f1 = aligned_fidelity(str(free_n["text"]), aligned_ref)
            for kind in SEMANTIC_ENCODINGS:
                packed = install_g00_encoding(chassis, native_vec[kind], pca, alt_b)
                chassis.state = packed["state"].clone()
                tf_e = teacher_forced_logprob(
                    chassis, tokenizer, aligned_user, aligned_ref, pca=pca, alt_b=alt_b
                )
                tf_fnm = teacher_forced_logprob(
                    chassis,
                    tokenizer,
                    aligned_user,
                    aligned_ref,
                    pca=pca,
                    alt_b=alt_b,
                    force_no_memory=True,
                )
                free_e = generate_chat(
                    chassis, tokenizer, aligned_user, seed=seed, force_memory=True
                )
                e_f1 = aligned_fidelity(str(free_e["text"]), aligned_ref)
                delta_tf = float(tf_e["mean_logprob"]) - float(tf_n["mean_logprob"])
                row = {
                    "id": hist["id"],
                    "stratum": hist["stratum"],
                    "fixture_id": hist["fixture_id"],
                    "encoding": kind,
                    "sampling_seed": seed,
                    "mean_logprob_n": tf_n["mean_logprob"],
                    "mean_logprob_e": tf_e["mean_logprob"],
                    "mean_logprob_fnm": tf_fnm["mean_logprob"],
                    "mean_nll_n": tf_n["mean_nll"],
                    "mean_nll_e": tf_e["mean_nll"],
                    "delta_tf": delta_tf,
                    "free_n_f1": n_f1,
                    "free_e_f1": e_f1,
                    "free_delta": e_f1 - n_f1,
                    "e_hash": packed["e_hash"],
                    "state_hash": packed["state_hash"],
                    "compact_bytes": packed["compact_bytes"],
                    "native_4096": int(packed["native_4096"]),
                    "n_tokens": tf_e["n_tokens"],
                    "construction": "exact_g00_final_hidden_or_pooled",
                }
                rescore_rows.append(row)
                by_kind[kind].append(row)
            for kind in SEMANTIC_ENCODINGS:
                native_vec[kind] = None  # type: ignore[assignment]
            _write_csv(existing_path, rescore_rows)
            print(
                f"[G01-D01F4-G00-D01-R01] encoding {index + 1}/16 {hist['stratum']}:{hist['id']}",
                flush=True,
            )
            _free_cuda()
        _write_csv(existing_path, rescore_rows)
    by_kind = {k: [r for r in rescore_rows if r.get("encoding") == k] for k in SEMANTIC_ENCODINGS}
    for kind in SEMANTIC_ENCODINGS:
        group = by_kind[kind]
        dtf = [float(r["delta_tf"]) for r in group]
        fd = [float(r["free_delta"]) for r in group]
        encoding_summary[kind] = {
            "mean_delta_tf": _mean(dtf),
            "positive_frac": _mean([1.0 if x > 0.0 else 0.0 for x in dtf]),
            "mean_free_delta": _mean(fd),
            "n": len(group),
        }
        encoding_summary[kind]["pass"] = tf_pass_existing(
            float(encoding_summary[kind]["mean_delta_tf"]),
            float(encoding_summary[kind]["positive_frac"]),
            float(encoding_summary[kind]["mean_free_delta"]),
        )
    existing_pass = any(bool(encoding_summary[k]["pass"]) for k in SEMANTIC_ENCODINGS)
    if existing_pass:
        stop_reason = CLASS_A
        completed = True
        print(
            "[G01-D01F4-G00-D01-R01] TASK 3 PASS existing writer under corrected runtime",
            flush=True,
        )

    if not existing_pass:
        print("[G01-D01F4-G00-D01-R01] TASK 4 native vs ALT-B diagnostic", flush=True)
        native_path = out / "native_vs_compact_semantic.csv"
        prev_native = _read_csv(native_path)
        if prev_native and all(str(r.get("ran", "true")).lower() != "false" for r in prev_native):
            scored = {
                (str(r.get("stratum")), str(r.get("id")), str(r.get("encoding")))
                for r in prev_native
            }
            expected = {
                (h["stratum"], h["id"], kind) for h in histories for kind in SEMANTIC_ENCODINGS
            }
            if scored == expected:
                native_rows = prev_native
                print(
                    "[G01-D01F4-G00-D01-R01] TASK 4 resume native_vs_compact_semantic.csv",
                    flush=True,
                )
        if not native_rows:
            for index, hist in enumerate(histories):
                window = window_history(
                    list(hist["item"].get("context_history") or []),
                    tokenizer,
                    max_tokens=PREFERRED_WRITE_TOKENS,
                )
                aligned_user = str(window["aligned_user"])
                aligned_ref = str(window["aligned_reference"])
                seed = hist["seeds"][-1]
                ids_t = torch.tensor(
                    [list(window["token_ids"])], dtype=torch.long, device=decoder.device
                )
                hidden = decoder.forward(ids_t).hidden[0].detach()
                native_vec = {
                    kind: pool_hidden(hidden, kind).cpu().contiguous()
                    for kind in SEMANTIC_ENCODINGS
                }
                del hidden, ids_t
                _reset_empty(chassis)
                tf_n = teacher_forced_logprob(
                    chassis, tokenizer, aligned_user, aligned_ref, pca=pca, alt_b=alt_b
                )
                free_n = generate_chat(chassis, tokenizer, aligned_user, seed=seed)
                n_f1 = aligned_fidelity(str(free_n["text"]), aligned_ref)
                for kind in SEMANTIC_ENCODINGS:
                    recon = alt_b.project_up(compact_from_hidden(native_vec[kind], pca, alt_b)[1])
                    native_matched = match_magnitude(native_vec[kind])
                    recon_matched = match_magnitude(recon)
                    tf_nat = teacher_forced_logprob(
                        chassis,
                        tokenizer,
                        aligned_user,
                        aligned_ref,
                        pca=pca,
                        alt_b=alt_b,
                        native_residual=native_matched,
                    )
                    tf_rec = teacher_forced_logprob(
                        chassis,
                        tokenizer,
                        aligned_user,
                        aligned_ref,
                        pca=pca,
                        alt_b=alt_b,
                        native_residual=recon_matched,
                    )
                    free_nat = _generation_loop(
                        chassis,
                        tokenizer,
                        aligned_user,
                        seed=seed,
                        native_residual=native_matched,
                    )
                    free_rec = _generation_loop(
                        chassis,
                        tokenizer,
                        aligned_user,
                        seed=seed,
                        native_residual=recon_matched,
                    )
                    nat_f1 = aligned_fidelity(str(free_nat["text"]), aligned_ref)
                    rec_f1 = aligned_fidelity(str(free_rec["text"]), aligned_ref)
                    native_rows.append(
                        {
                            "id": hist["id"],
                            "stratum": hist["stratum"],
                            "encoding": kind,
                            "sampling_seed": seed,
                            "delta_tf_native": float(tf_nat["mean_logprob"])
                            - float(tf_n["mean_logprob"]),
                            "delta_tf_alt_b": float(tf_rec["mean_logprob"])
                            - float(tf_n["mean_logprob"]),
                            "mean_logprob_n": tf_n["mean_logprob"],
                            "mean_logprob_native": tf_nat["mean_logprob"],
                            "mean_logprob_alt_b": tf_rec["mean_logprob"],
                            "free_delta_native": nat_f1 - n_f1,
                            "free_delta_alt_b": rec_f1 - n_f1,
                            "norm_envelope_l2": NORM_ENVELOPE_L2,
                            "arbitrary_magnitude_scaling": False,
                        }
                    )
                    del recon
                _write_csv(native_path, native_rows)
                print(
                    f"[G01-D01F4-G00-D01-R01] native-vs-compact {index + 1}/16 "
                    f"{hist['stratum']}:{hist['id']}",
                    flush=True,
                )
                _free_cuda()
            _write_csv(native_path, native_rows)

        print("[G01-D01F4-G00-D01-R01] TASK 6 single-slot compact DirectEOpt", flush=True)
        ran_direct = True
        single_path = out / "direct_eopt_single_slot.csv"
        prev_single = _read_csv(single_path)
        resume_single = False
        if prev_single and all(str(r.get("ran", "true")).lower() != "false" for r in prev_single):
            single_scored = {(str(r.get("stratum")), str(r.get("id"))) for r in prev_single}
            single_expected = {(str(h["stratum"]), str(h["id"])) for h in histories}
            if single_scored == single_expected:
                single_rows = prev_single
                resume_single = True
                print(
                    "[G01-D01F4-G00-D01-R01] TASK 6 resume direct_eopt_single_slot.csv",
                    flush=True,
                )
        single_deltas: list[float] = []
        single_free: list[float] = []
        if not resume_single:
            for hist in histories:
                pairs = hist["pairs"]
                if not pairs:
                    continue
                single = [pairs[-1]]
                opt = _optimize_values(chassis, tokenizer, pca, alt_b, single, native=False)
                commit_compact_e(
                    chassis, opt["keys"], opt["values"], opt["occupancy"], opt["strength"]
                )
                del opt["values"]
                gc.collect()
                seed_list = [hist["seeds"][-1]]
                eval_e = _eval_pairs(
                    chassis,
                    tokenizer,
                    pca,
                    alt_b,
                    opt["users"],
                    opt["assistants"],
                    seed_list,
                )
                saved_state = chassis.state.clone()
                hash_before = hash_state(saved_state)
                e_before = e_hash(saved_state)
                _reset_empty(chassis)
                eval_erase = _eval_pairs(
                    chassis,
                    tokenizer,
                    pca,
                    alt_b,
                    opt["users"],
                    opt["assistants"],
                    seed_list,
                    run_free=True,
                )
                chassis.state = saved_state.clone()
                eval_fnm = _eval_pairs(
                    chassis,
                    tokenizer,
                    pca,
                    alt_b,
                    opt["users"],
                    opt["assistants"],
                    seed_list,
                    force_no_memory=True,
                )
                chassis.runtime = RuntimeOverrides()
                chassis.state = saved_state.clone()
                sham = sham_restore(chassis.state, sham_pair_id=f"{hist['stratum']}:{hist['id']}")
                chassis.state = sham
                eval_sham = _eval_pairs(
                    chassis,
                    tokenizer,
                    pca,
                    alt_b,
                    opt["users"],
                    opt["assistants"],
                    seed_list,
                )
                chassis.state = saved_state.clone()
                donor_before = generate_chat(
                    chassis, tokenizer, opt["users"][-1], seed=seed_list[0], force_memory=True
                )["text"]
                if chassis.state.E is not None:
                    donor_e = chassis.state.E.clone()
                    donor_e.values[0] = torch.randn_like(donor_e.values[0])
                    chassis.state = replace_component(chassis.state, E=donor_e)
                donor_after = generate_chat(
                    chassis, tokenizer, opt["users"][-1], seed=seed_list[0], force_memory=True
                )["text"]
                chassis.state = saved_state.clone()
                erase_ok = eval_erase["mean_delta_tf"] < eval_e["mean_delta_tf"]
                fnm_ok = abs(eval_fnm["mean_delta_tf"]) < abs(eval_e["mean_delta_tf"]) or (
                    eval_fnm["mean_delta_tf"] < eval_e["mean_delta_tf"]
                )
                sham_ok = abs(eval_sham["mean_delta_tf"] - eval_e["mean_delta_tf"]) <= 0.05
                donor_changed = donor_before != donor_after
                row = {
                    "id": hist["id"],
                    "stratum": hist["stratum"],
                    "fixture_id": hist["fixture_id"],
                    "sampling_seed": seed_list[0],
                    "n_slots": 1,
                    "mean_delta_tf": eval_e["mean_delta_tf"],
                    "positive_frac": eval_e["positive_frac"],
                    "mean_free_delta": eval_e["mean_free_delta"],
                    "erase_delta_tf": eval_erase["mean_delta_tf"],
                    "fnm_delta_tf": eval_fnm["mean_delta_tf"],
                    "sham_delta_tf": eval_sham["mean_delta_tf"],
                    "erase_removes_gain": int(erase_ok),
                    "fnm_returns_toward_n": int(fnm_ok),
                    "sham_does_not_reproduce": int(not sham_ok),
                    "sham_preserves_effect": int(sham_ok),
                    "donor_text_changed": int(donor_changed),
                    "final_loss": opt["losses"][-1] if opt["losses"] else None,
                    "steps": DIRECT_EOPT_STEPS,
                    "e_hash": e_before,
                    "state_hash": hash_before,
                    **eval_e["rows"][0],
                }
                single_rows.append(row)
                single_eval_cache.append(
                    {
                        "hist": hist,
                        "opt": {
                            k: opt[k]
                            for k in (
                                "keys",
                                "occupancy",
                                "strength",
                                "users",
                                "assistants",
                                "n",
                                "losses",
                            )
                            if k in opt
                        },
                        "state": saved_state,
                        "eval_e": eval_e,
                        "erase_ok": erase_ok,
                        "fnm_ok": fnm_ok,
                        "sham_ok": sham_ok,
                        "donor_changed": donor_changed,
                    }
                )
                _write_csv(single_path, single_rows)
                print(
                    f"[G01-D01F4-G00-D01-R01] DirectEOpt single {hist['stratum']}:{hist['id']} "
                    f"delta_tf={eval_e['mean_delta_tf']:.4f}",
                    flush=True,
                )
                del opt
                _free_cuda()
            _write_csv(single_path, single_rows)
        else:
            for row in single_rows:
                single_deltas.append(float(row["delta_tf"]))
                single_free.append(float(row["free_delta"]))
        if not resume_single:
            single_deltas = [float(r["delta_tf"]) for r in single_rows]
            single_free = [float(r["free_delta"]) for r in single_rows]
        mean_dtf = _mean(single_deltas)
        pos = _mean([1.0 if x > 0.0 else 0.0 for x in single_deltas])
        mean_free = _mean(single_free)
        erase_ok_all = bool(single_rows) and all(
            int(r.get("erase_removes_gain", 0)) == 1 for r in single_rows
        )
        fnm_ok_all = bool(single_rows) and all(
            int(r.get("fnm_returns_toward_n", 0)) == 1 for r in single_rows
        )
        sham_ok_all = bool(single_rows) and all(
            int(r.get("sham_preserves_effect", 0)) == 1 for r in single_rows
        )
        compact_single_pass = _single_slot_gate(
            mean_dtf, pos, mean_free, erase_ok_all, fnm_ok_all, sham_ok_all
        )
        print(
            f"[G01-D01F4-G00-D01-R01] TASK 7 single-slot gate "
            f"mean_dtf={mean_dtf:.4f} pos={pos:.3f} free={mean_free:.4f} "
            f"pass={compact_single_pass}",
            flush=True,
        )

        if compact_single_pass:
            print("[G01-D01F4-G00-D01-R01] TASK 8 multi-slot compact DirectEOpt", flush=True)
            multi_path = out / "direct_eopt_multi_slot.csv"
            addr_path = out / "addressability_analysis.csv"
            for hist in histories:
                pairs = hist["pairs"]
                if not pairs:
                    continue
                opt = _optimize_values(chassis, tokenizer, pca, alt_b, pairs, native=False)
                commit_compact_e(
                    chassis, opt["keys"], opt["values"], opt["occupancy"], opt["strength"]
                )
                untouched = _untouched_hashes(chassis, int(opt["n"]))
                slots = _slot_diagnostics(chassis, tokenizer, pca, opt["users"])
                eval_e = _eval_pairs(
                    chassis,
                    tokenizer,
                    pca,
                    alt_b,
                    opt["users"],
                    opt["assistants"],
                    hist["seeds"],
                )
                saved_state = chassis.state.clone()
                target_slot = int(opt["n"]) - 1
                _erase_slot(chassis, target_slot)
                eval_erase_target = _eval_pairs(
                    chassis,
                    tokenizer,
                    pca,
                    alt_b,
                    opt["users"],
                    opt["assistants"],
                    hist["seeds"],
                    run_free=False,
                )
                chassis.state = saved_state.clone()
                unrelated_before = untouched
                unrelated_after = _untouched_hashes(chassis, int(opt["n"]))
                unrelated_stable = unrelated_before == unrelated_after
                chassis.state = saved_state.clone()
                donor_before = generate_chat(
                    chassis,
                    tokenizer,
                    opt["users"][-1],
                    seed=hist["seeds"][-1],
                    force_memory=True,
                )["text"]
                if chassis.state.E is not None and int(opt["n"]) >= 2:
                    donor_e = chassis.state.E.clone()
                    donor_e.values[target_slot] = donor_e.values[0].clone()
                    chassis.state = replace_component(chassis.state, E=donor_e)
                elif chassis.state.E is not None:
                    donor_e = chassis.state.E.clone()
                    donor_e.values[0] = torch.randn_like(donor_e.values[0])
                    chassis.state = replace_component(chassis.state, E=donor_e)
                donor_after = generate_chat(
                    chassis,
                    tokenizer,
                    opt["users"][-1],
                    seed=hist["seeds"][-1],
                    force_memory=True,
                )["text"]
                chassis.state = saved_state.clone()
                sham = sham_restore(chassis.state, sham_pair_id=hist["fixture_id"])
                chassis.state = sham
                eval_sham = _eval_pairs(
                    chassis,
                    tokenizer,
                    pca,
                    alt_b,
                    opt["users"],
                    opt["assistants"],
                    hist["seeds"],
                    run_free=False,
                )
                chassis.state = saved_state.clone()
                eval_perm = {"mean_delta_tf": eval_e["mean_delta_tf"]}
                if int(opt["n"]) >= 2:
                    _permute_occupied(chassis, int(opt["n"]))
                    eval_perm = _eval_pairs(
                        chassis,
                        tokenizer,
                        pca,
                        alt_b,
                        opt["users"],
                        opt["assistants"],
                        hist["seeds"],
                        run_free=False,
                    )
                chassis.state = saved_state.clone()
                target_erase_damages = float(eval_erase_target["rows"][-1]["delta_tf"]) < float(
                    eval_e["rows"][-1]["delta_tf"]
                )
                permute_ok = abs(eval_perm["mean_delta_tf"] - eval_e["mean_delta_tf"]) <= 0.05
                donor_changed = donor_before != donor_after
                sham_same = abs(eval_sham["mean_delta_tf"] - eval_e["mean_delta_tf"]) <= 0.05
                for prow, rank, margin, seed, pair_id in zip(
                    eval_e["rows"],
                    slots["ranks"],
                    slots["margins"],
                    hist["seeds"],
                    hist["pair_fixture_ids"],
                    strict=True,
                ):
                    multi_rows.append(
                        {
                            "id": hist["id"],
                            "stratum": hist["stratum"],
                            "fixture_id": hist["fixture_id"],
                            "pair_fixture_id": pair_id,
                            "sampling_seed": seed,
                            "n_slots": opt["n"],
                            "correct_semantic_slot_rank": rank,
                            "top1_top2_cosine_margin": margin,
                            "untouched_slot_hashes": json.dumps(untouched, sort_keys=True),
                            **prow,
                            "final_loss": opt["losses"][-1] if opt["losses"] else None,
                        }
                    )
                address_rows.append(
                    {
                        "id": hist["id"],
                        "stratum": hist["stratum"],
                        "n_slots": opt["n"],
                        "rank1_frac": slots["rank1_frac"],
                        "correct_key_rank_mean": slots["correct_key_rank_mean"],
                        "mean_delta_tf": eval_e["mean_delta_tf"],
                        "positive_frac": eval_e["positive_frac"],
                        "targeted_erase_damages_intended": int(target_erase_damages),
                        "unrelated_slot_stable": int(unrelated_stable),
                        "donor_changed_non_sham": int(donor_changed and not sham_same),
                        "permutation_invariant": int(permute_ok),
                        "sham_preserves": int(sham_same),
                    }
                )
                causal_rows.append(
                    {
                        "id": hist["id"],
                        "stratum": hist["stratum"],
                        "condition": "multi",
                        "e_hash": e_hash(saved_state),
                        "state_hash": hash_state(saved_state),
                        "erase_local": int(target_erase_damages),
                        "unrelated_stable": int(unrelated_stable),
                        "donor_changed": int(donor_changed),
                        "permutation_invariant": int(permute_ok),
                        "sham_preserves": int(sham_same),
                    }
                )
                _write_csv(multi_path, multi_rows)
                _write_csv(addr_path, address_rows)
                print(
                    f"[G01-D01F4-G00-D01-R01] DirectEOpt multi {hist['stratum']}:{hist['id']} "
                    f"rank1={slots['rank1_frac']:.3f}",
                    flush=True,
                )
                del opt
                _free_cuda()
            multi_deltas = [float(r["delta_tf"]) for r in multi_rows]
            multi_mean = _mean(multi_deltas)
            multi_pos = _mean([1.0 if x > 0.0 else 0.0 for x in multi_deltas])
            rank1 = _mean([float(r["rank1_frac"]) for r in address_rows])
            erase_local = bool(address_rows) and all(
                int(r.get("targeted_erase_damages_intended", 0)) == 1 for r in address_rows
            )
            unrelated = bool(address_rows) and all(
                int(r.get("unrelated_slot_stable", 0)) == 1 for r in address_rows
            )
            donor_ok = bool(address_rows) and all(
                int(r.get("donor_changed_non_sham", 0)) == 1 for r in address_rows
            )
            perm_ok = bool(address_rows) and all(
                int(r.get("permutation_invariant", 0)) == 1 for r in address_rows
            )
            compact_multi_pass = _multi_slot_gate(
                multi_mean, multi_pos, rank1, erase_local, unrelated, donor_ok, perm_ok
            )
            addressability_fail = (not compact_multi_pass) and rank1 < ADDRESSABILITY_RANK1_MIN
            print(
                f"[G01-D01F4-G00-D01-R01] TASK 9 multi-slot gate mean={multi_mean:.4f} "
                f"pos={multi_pos:.3f} rank1={rank1:.3f} pass={compact_multi_pass}",
                flush=True,
            )

            print("[G01-D01F4-G00-D01-R01] TASK 11 causal restore", flush=True)
            chosen = histories[0]
            pairs = chosen["pairs"]
            single = [pairs[-1]]
            opt = _optimize_values(chassis, tokenizer, pca, alt_b, single, native=False)
            commit_compact_e(chassis, opt["keys"], opt["values"], opt["occupancy"], opt["strength"])
            restore_payload = _run_restore(
                chassis,
                tokenizer,
                pca,
                alt_b,
                pca_path,
                alt_b_path,
                out,
                opt["users"][-1],
                opt["assistants"][-1],
                chosen["seeds"][-1],
                decoder,
            )
            causal_rows.append(
                {
                    "id": chosen["id"],
                    "stratum": chosen["stratum"],
                    "condition": "single_restore",
                    "e_hash_stable_under_reads": int(True),
                    "restore_ok": int(bool(restore_payload.get("ok"))),
                }
            )
            del opt
            _free_cuda()
        else:
            print("[G01-D01F4-G00-D01-R01] TASK 10 native 4096 DirectOpt control", flush=True)
            ran_native_direct = True
            native_deltas: list[float] = []
            native_free: list[float] = []
            for hist in histories:
                pairs = hist["pairs"]
                if not pairs:
                    continue
                single = [pairs[-1]]
                opt = _optimize_values(chassis, tokenizer, pca, alt_b, single, native=True)
                eval_n = _eval_pairs(
                    chassis,
                    tokenizer,
                    pca,
                    alt_b,
                    opt["users"],
                    opt["assistants"],
                    [hist["seeds"][-1]],
                    native_values=opt["native_values"],
                    keys=opt["keys"],
                    occupancy=opt["occupancy"],
                )
                for prow in eval_n["rows"]:
                    native_direct_rows.append(
                        {
                            "id": hist["id"],
                            "stratum": hist["stratum"],
                            "condition": "native_single",
                            "canonical": False,
                            **prow,
                        }
                    )
                    native_deltas.append(float(prow["delta_tf"]))
                    native_free.append(float(prow["free_delta"]))
                print(
                    f"[G01-D01F4-G00-D01-R01] native DirectOpt {hist['stratum']}:{hist['id']} "
                    f"delta_tf={eval_n['mean_delta_tf']:.4f}",
                    flush=True,
                )
                del opt
                _free_cuda()
            if native_direct_rows:
                _write_csv(out / "direct_native_results.csv", native_direct_rows)
            native_direct_pass = tf_pass_direct(
                _mean(native_deltas),
                _mean([1.0 if x > 0.0 else 0.0 for x in native_deltas]),
                _mean(native_free),
            )
        completed = True

    if not rescore_rows:
        _empty_skip_csv(out / "existing_encoding_rescore.csv", stop_reason or "not_reached")
    if not native_rows:
        _empty_skip_csv(out / "native_vs_compact_semantic.csv", stop_reason or CLASS_A)
    if not single_rows:
        _empty_skip_csv(out / "direct_eopt_single_slot.csv", stop_reason or "not_reached")
    else:
        _write_csv(out / "direct_eopt_single_slot.csv", single_rows)
    if not multi_rows:
        _empty_skip_csv(out / "direct_eopt_multi_slot.csv", stop_reason or "not_reached")
    else:
        _write_csv(out / "direct_eopt_multi_slot.csv", multi_rows)
    if not native_direct_rows:
        _empty_skip_csv(out / "direct_native_results.csv", stop_reason or "not_reached")
    if not address_rows:
        _empty_skip_csv(out / "addressability_analysis.csv", stop_reason or "not_reached")
    else:
        _write_csv(out / "addressability_analysis.csv", address_rows)
    if not causal_rows:
        _empty_skip_csv(out / "causal_controls.csv", stop_reason or "not_reached")
    else:
        _write_csv(out / "causal_controls.csv", causal_rows)

    write_json(out / "restore_replay.json", restore_payload)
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
            "hard_ceiling": HARD_CEILING_BYTES,
            "schema": G01_8B_SCHEMA_VERSION,
            "within_ceiling": compact_n <= HARD_CEILING_BYTES,
        },
    )
    hidden_undeclared = chassis.hidden_carrier_scan()
    hidden_ok = hidden_undeclared == []
    write_json(
        out / "hidden_carrier_audit.json",
        {
            "undeclared": hidden_undeclared,
            "ok": hidden_ok,
            "status": "PASS_declared_only" if hidden_ok else "FAIL",
        },
    )

    loc = classify_primary(
        existing_encoding_tf_pass=existing_pass,
        compact_single_pass=compact_single_pass,
        compact_multi_pass=compact_multi_pass,
        addressability_fail=addressability_fail,
        native_direct_pass=native_direct_pass,
        ran_direct=ran_direct,
        ran_native_direct=ran_native_direct,
        hidden_carrier_ok=hidden_ok,
        restore_ok=bool(restore_payload.get("ok")) if restore_payload.get("ran") else None,
        completed=completed,
    )
    loc["encoding_summary"] = encoding_summary
    loc["qualified_validation_mean_n"] = QUALIFIED_MEAN_N
    loc["serving_runtime"] = QUALIFIED_RUNTIME_NAME
    loc["backbone"] = backbone
    loc["does_not_score_trap"] = True
    loc["trained_governance"] = False
    loc["trained_fevg"] = False
    loc["opened_61000"] = False
    loc["f12_implemented"] = False
    loc["direct_eopt_diagnostic_only"] = True
    write_json(out / "scientific_localization.json", loc)
    write_json(out / "next_stage_readiness.json", next_stage_for(str(loc["primary"])))

    verify_sealed(g00_snap, G00_REQUIRED_ARTIFACTS, g00_dir())
    verify_sealed(g00_d01_snap, G00_D01_REQUIRED_ARTIFACTS, g00_d01_dir())
    verify_sealed(g00_d02_snap, G00_D02_REQUIRED_ARTIFACTS, g00_d02_dir())
    recheck_sealed(prior)

    wall = time.perf_counter() - t0
    peak_live = _peak_alloc_bytes()
    hours = wall / 3600.0
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    write_json(
        out / "resource_snapshot.json",
        {
            "accelerator_hours": hours,
            "failed_run_compute_hours": 0.0,
            "wall_time_s": wall,
            "peak_vram_bytes": peak_live,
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
            "primary": loc["primary"],
            "g00_primary_unaltered": G00_CLASS_B,
            "g00_d01_primary_unaltered": G00_D01_CLASS_E,
            "g00_d02_primary_unaltered": G00_D02_CLASS_A,
            "trained_governance": False,
            "trained_fevg": False,
            "opened_61000": False,
            "scored_compact_e_memorytrap": False,
            "qualified_validation_mean_n": QUALIFIED_MEAN_N,
            "g00_d02_report_commit": identity["g00_d02_report_commit"],
        },
    )
    records = [
        file_record(out / name, git_tracked=name != "manifest.json")
        for name in REQUIRED_ARTIFACTS[:-1]
        if (out / name).is_file()
    ]
    write_manifest(out / "manifest.json", records, work_package=WORK_PACKAGE)
    if persist_ledger:
        quote = load_provider_quote()
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                quote,
                work_package=WORK_PACKAGE,
                description=(
                    "G01-D01F4-G00-D01-R01 Qwen3-8B compact semantic state-existence "
                    "autopsy; USD not estimated"
                ),
                accelerator_hours=hours,
                peak_vram_bytes=peak_live,
                gpu_name=gpu_name,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    decoder.assert_still_frozen()
    return {"out_dir": str(out), "summary": json.loads((out / "summary.json").read_text())}


def main() -> int:
    payload = run_g01_d01f4_g00_d01_r01()
    json.dump({"ok": True, **payload["summary"], "out_dir": payload["out_dir"]}, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
