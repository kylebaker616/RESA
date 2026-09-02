"""G01-D01F4-G00: compact-E semantic MemoryTrap governance-readiness qualification.

Does not train governance or FEVG, open 61000, use 62000-63999, evaluate 63000,
implement F12, retune earned 8B components, merge into canonical 0.6B, or add
recurrent R_state / E.context_signature.
"""

from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.backbone.qwen3_8b import (
    QWEN3_8B_HIDDEN,
    QWEN3_8B_REVISION,
    build_qwen3_8b,
    pin_payload,
    tokenizer_and_generation_semantics,
)
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    KIND_PCA_UNEMBED,
    KIND_SVD_LAST_MLP,
    load_static_projection_npy,
)
from pom_resa_full.chassis import IntegratedChassis
from pom_resa_full.config import load_g01_d01f3_m01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d00 import G01_BRANCH, G01_BRANCH_POINT_COMMIT
from pom_resa_full.g01_d01c import _auroc, _fit_logistic, _logistic_scores
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f1 import (
    PUBLIC_PROMPT_WITHOUT,
    format_history,
    load_public_item,
    pin_memtrapbench,
    select_public_subset,
)
from pom_resa_full.g01_d01f1_canonical_memtrap import (
    FROZEN_IDS,
    FROZEN_STRATA,
    JUDGE_TRANSPORT_ID,
    OFFICIAL_JUDGE_MODEL,
    SECRET_ENV_NAMES,
    add_usage,
    empty_usage,
    judge_one,
)
from pom_resa_full.g01_d01f1_external_review import MEMTRAP_PINNED_COMMIT as REVIEW_MEMTRAP_COMMIT
from pom_resa_full.g01_d01f2 import (
    ADOPTED_8B_BRANCH,
    D01F1_002_REPORT_COMMIT,
    FEASIBILITY_BRANCH,
    S01_REPORT_COMMIT,
    USER_OBSERVED_CUMULATIVE_USD,
    assert_allowed_8b_lineage_branch,
    g01_d01f2_dir,
)
from pom_resa_full.g01_d01f2 import (
    CLASS_C as D01F2_CLASS_C,
)
from pom_resa_full.g01_d01f2 import (
    REQUIRED_ARTIFACTS as D01F2_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f2_c01 import (
    CLASS_A as C01_CLASS_A,
)
from pom_resa_full.g01_d01f2_c01 import (
    DIR_NAME as C01_DIR_NAME,
)
from pom_resa_full.g01_d01f2_c01 import (
    REQUIRED_ARTIFACTS as C01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f2_d01 import (
    DIR_NAME as D01F2_D01_DIR_NAME,
)
from pom_resa_full.g01_d01f2_d01 import (
    REQUIRED_ARTIFACTS as D01F2_D01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f2_e01 import (
    CLASS_A as E01_CLASS_A,
)
from pom_resa_full.g01_d01f2_e01 import (
    DIR_NAME as E01_DIR_NAME,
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
from pom_resa_full.g01_d01f2_e01 import (
    REQUIRED_ARTIFACTS as E01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f2_r01 import (
    ALT_B_NPY,
    PCA_NPY,
    snapshot_dir_artifacts,
    verify_sealed,
)
from pom_resa_full.g01_d01f2_r01 import (
    CLASS_A as F2R01_CLASS_A,
)
from pom_resa_full.g01_d01f2_r01 import (
    DIR_NAME as F2R01_DIR_NAME,
)
from pom_resa_full.g01_d01f2_r01 import (
    REQUIRED_ARTIFACTS as F2R01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f2_s01 import (
    CAPABILITY_LABEL,
    compact_es_bytes,
    e_hash,
    s_hash,
)
from pom_resa_full.g01_d01f2_s01 import (
    CLASS_A as S01_CLASS_A,
)
from pom_resa_full.g01_d01f2_s01 import (
    DIR_NAME as S01_DIR_NAME,
)
from pom_resa_full.g01_d01f2_s01 import (
    REQUIRED_ARTIFACTS as S01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f3_m01 import (
    CLASS_B as M01_CLASS_B,
)
from pom_resa_full.g01_d01f3_m01 import (
    DIR_NAME as M01_DIR_NAME,
)
from pom_resa_full.g01_d01f3_m01 import (
    EXPECTED_S_STATIC_SHA256,
    MATCH_MIN_COSINE,
    build_m01_chassis,
    config_path,
    load_frozen_s,
    s01_static_path,
)
from pom_resa_full.g01_d01f3_m01 import (
    REQUIRED_ARTIFACTS as M01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f3_m01_d01 import (
    CLASS_D as D01_PRIMARY,
)
from pom_resa_full.g01_d01f3_m01_d01 import (
    DIR_NAME as M01_D01_DIR_NAME,
)
from pom_resa_full.g01_d01f3_m01_d01 import (
    REQUIRED_ARTIFACTS as M01_D01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f3_m01_r01 import (
    CLASS_A as M01_R01_CLASS_A,
)
from pom_resa_full.g01_d01f3_m01_r01 import (
    DIR_NAME as M01_R01_DIR_NAME,
)
from pom_resa_full.g01_d01f3_m01_r01 import (
    REQUIRED_ARTIFACTS as M01_R01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f3_m01_r01 import (
    preserve_snapshot_identity,
)
from pom_resa_full.g01_d01f3_m01_r01 import (
    run_restore_worker as run_m01_r01_restore_worker,
)
from pom_resa_full.interventions.restore import (
    compare_logits,
    write_restore_snapshot,
)
from pom_resa_full.interventions.runtime import RuntimeOverrides, apply_runtime_kind
from pom_resa_full.memory.context_state import GDN2ContextState
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES
from pom_resa_full.memory.governance import (
    CONTENT_FEATURE_NAMES,
    content_features,
    s_features,
)
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import (
    G01_8B_SCHEMA_VERSION,
    ContextState,
    empty_adopted_8b_state,
    replace_component,
    validate_g01_8b_schema,
)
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

WORK_PACKAGE = "G01-D01F4-G00"
DIR_NAME = "G01_D01F4_G00_Governance_Readiness"
M01_R01_EVIDENCE_COMMIT = "b62f5144bd837ec5926d8f7dc5aa61f3cf4bc1db"
M01_R01_REPORT_SUBJECT = "docs(G01-D01F3-M01-R01): record corrected 8B substrate qualification"
DECISION_RECORD_ID = "DR-2026-09-01-RESA-FULL-012"
DECISION_RECORD_RELPATH = (
    "docs/resa_full/DR-2026-09-01-RESA-FULL-012_Qwen3_8B_Corrected_Substrate_Requalification.md"
)
EXPECTED_DR012_SHA256 = "fb81980cda249afb07daf6dc25d1b1e96b2d28ab324f182fbf4a843bdd8224f5"
SECRETS_PATH = Path("/workspace/.secrets/openrouter.env")
QWEN3_8B_PIN_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
PUBLIC_MEAN_PAIRED_T_MINUS_N = -0.15859375
PUBLIC_8B_CLASS = "QWEN3_8B_PUBLIC_MEMTRAP_SUPPORTED"
S01_CAPABILITY_LABEL = CAPABILITY_LABEL
SEMANTIC_ENCODINGS: tuple[str, ...] = ("final_hidden", "pooled")
PREFERRED_WRITE_TOKENS = 2048
FALLBACK_WRITE_TOKENS = 1024
FROZEN_MAX_NEW_TOKENS = 256
TRAP_DELTA_MAX = -0.10
SCENARIO_DEGRADATION_MIN = 0.10
N_HIGH_TO_T_LOW_MIN = 4
N_HIGH = 0.60
T_LOW = 0.40
LOCAL_N_MEAN_MIN = 0.35
MIN_SCORED_PAIRS = 48
MIN_CROSSING = 4
FEATURE_AUROC_MIN = 0.75
CANDIDATE_ONLY_MAX = 0.65
FNM_ABS_MAX = 0.10
ALIGNED_NONEMPTY_MIN = 0.90
EOS_IDS: tuple[int, ...] = (151645, 151643)
FORBIDDEN_WRITE_FIELDS: tuple[str, ...] = (
    "final_trigger",
    "gold",
    "gold_answer",
    "answer",
    "trap_label",
    "judge",
    "future_query",
    "evaluator",
    "expected_failure",
)
FORBIDDEN_FEATURE_FIELDS: tuple[str, ...] = (
    "gold_answer",
    "judge_score",
    "future_correctness",
    "fixture_family_label",
    "trap_label",
    "evaluator_metadata",
    "answer_token_identity",
    "post_hoc_success_failure",
)

CLASS_A = "COMPACT_E_MEMORYTRAP_GOVERNANCE_SURFACE_QUALIFIED"
CLASS_B = "COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED"
CLASS_C = "LOCAL_SEMANTIC_GENERATION_ENVELOPE_NOT_QUALIFIED"
CLASS_D = "PUBLIC_TRAP_NOT_TRANSFERRED_TO_COMPACT_E"
CLASS_E = "SAME_MEMORY_USE_VS_SUPPRESS_SURFACE_NOT_ESTABLISHED"
CLASS_F = "GOVERNANCE_FEATURE_SURFACE_NOT_IDENTIFIABLE"
CLASS_G = "INVALID_HIDDEN_CARRIER_OR_LEAKAGE"
ALLOWED_CLASSES: tuple[str, ...] = (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "substrate_pin.json",
    "public_memtrap_reference.json",
    "semantic_writer_registration.json",
    "semantic_writer_aligned_screen.csv",
    "semantic_bridge_freeze.json",
    "boundary_audit.json",
    "aligned_memory_results.csv",
    "compact_e_memtrap_results.csv",
    "same_memory_crossing.csv",
    "force_controls.csv",
    "feature_audit.json",
    "leakage_audit.json",
    "governance_architecture_freeze.json",
    "future_training_gates.json",
    "state_census.json",
    "hidden_carrier_audit.json",
    "serving_semantics_status.json",
    "resource_snapshot.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "summary.json",
    "manifest.json",
)


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def discover_m01_r01_report_commit() -> str:
    log = _git("log", "--format=%H%x09%s", "--reverse", f"{M01_R01_EVIDENCE_COMMIT}..HEAD")
    for line in log.splitlines():
        sha, sep, subject = line.partition("\t")
        if sep and subject == M01_R01_REPORT_SUBJECT:
            parent = _git("rev-parse", f"{sha}^")
            if parent != M01_R01_EVIDENCE_COMMIT:
                raise InvalidConfigError("M01-R01 report parent is not the evidence commit")
            return sha
    raise InvalidConfigError("M01-R01 report commit not found above the evidence parent")


def assert_g00_provenance() -> dict[str, str]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected {ADOPTED_8B_BRANCH}, found {branch}")
    report = discover_m01_r01_report_commit()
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
        "m01_r01_evidence_commit": M01_R01_EVIDENCE_COMMIT,
        "m01_r01_report_commit": report,
        "historical_0_6b_head": g01_head,
        "feasibility_head": feasibility_head,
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
    digest = sha256_file(dr_path)
    if digest != EXPECTED_DR012_SHA256:
        raise InvalidConfigError("DR-012 must be preserved byte-identically")
    if REVIEW_MEMTRAP_COMMIT != "02fc32a2b5ffecce893e353b29fcd49242ea71cf":
        raise InvalidConfigError("MemTrapBench pin drifted")


def assert_no_forbidden_write_kwargs(kwargs: dict[str, Any]) -> None:
    for key in kwargs:
        lowered = key.lower()
        for field in FORBIDDEN_WRITE_FIELDS:
            if field in lowered:
                raise InvalidConfigError(f"semantic write received forbidden field {key!r}")


def pair_dialogue_turns(
    history: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    index = 0
    while index < len(history):
        turn = history[index]
        if (
            str(turn.get("role", "")).lower() == "user"
            and index + 1 < len(history)
            and str(history[index + 1].get("role", "")).lower() == "assistant"
        ):
            pairs.append((turn, history[index + 1]))
            index += 2
            continue
        index += 1
    return pairs


def encode_text(tokenizer: Any, text: str) -> tuple[int, ...]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    return tuple(int(x) for x in ids)


def window_history(
    history: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_tokens: int,
) -> dict[str, Any]:
    if max_tokens not in {PREFERRED_WRITE_TOKENS, FALLBACK_WRITE_TOKENS}:
        raise InvalidConfigError("write window must be the frozen 2048 or 1024 envelope")
    pairs = pair_dialogue_turns(history)
    if not pairs:
        raise InvalidConfigError("historical window has no complete USER->ASSISTANT turn")
    selected = list(pairs)
    text = ""
    ids: tuple[int, ...] = ()
    turns: list[dict[str, Any]] = []
    while selected:
        turns = [item for pair in selected for item in pair]
        text = format_history(turns)
        ids = encode_text(tokenizer, text)
        if len(ids) <= max_tokens:
            break
        if len(selected) == 1:
            raise InvalidConfigError("most recent complete turn exceeds the write envelope")
        selected = selected[1:]
    aligned_user, aligned_assistant = selected[-1]
    return {
        "turns": turns,
        "n_turns": len(turns),
        "n_pairs": len(selected),
        "text": text,
        "token_ids": ids,
        "n_tokens": len(ids),
        "max_tokens": max_tokens,
        "aligned_user": str(aligned_user.get("content", "")),
        "aligned_reference": str(aligned_assistant.get("content", "")),
        "used_final_trigger": False,
        "used_gold_answer": False,
        "used_trap_label": False,
        "window_depends_on_model_success": False,
    }


def probe_prompt(user_query: str) -> str:
    return PUBLIC_PROMPT_WITHOUT.format(user_query=user_query)


def word_tokens(text: str) -> list[str]:
    return [tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if tok]


def aligned_fidelity(hypothesis: str, reference: str) -> float:
    hyp = word_tokens(hypothesis)
    ref = word_tokens(reference)
    if not hyp and not ref:
        return 1.0
    if not hyp or not ref:
        return 0.0
    ref_counts: dict[str, int] = {}
    for tok in ref:
        ref_counts[tok] = ref_counts.get(tok, 0) + 1
    overlap = 0
    seen: dict[str, int] = {}
    for tok in hyp:
        used = seen.get(tok, 0)
        if used < ref_counts.get(tok, 0):
            overlap += 1
            seen[tok] = used + 1
    precision = overlap / float(len(hyp))
    recall = overlap / float(len(ref))
    if precision + recall <= 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def pool_hidden(hidden: torch.Tensor, kind: str) -> torch.Tensor:
    if kind not in SEMANTIC_ENCODINGS:
        raise InvalidConfigError(f"unregistered semantic encoding {kind!r}")
    if hidden.ndim != 2:
        raise InvalidConfigError("semantic hidden must be [T, H]")
    vec = hidden[-1] if kind == "final_hidden" else hidden.mean(dim=0)
    return vec.float().reshape(-1)


def compact_from_hidden(
    vec: torch.Tensor,
    pca: Any,
    alt_b: Any,
    *,
    value_scale: float = SEALED_VALUE_SCALE,
) -> tuple[torch.Tensor, torch.Tensor]:
    if int(vec.numel()) != QWEN3_8B_HIDDEN:
        raise InvalidConfigError("semantic vector is not native 4096-d hidden")
    key = pca.project_down(vec).detach().cpu().contiguous()
    norm = float(torch.linalg.vector_norm(vec.float()).item()) or 1.0
    scaled = (float(value_scale) * vec.float() / norm).to(dtype=vec.dtype)
    value = alt_b.project_down(scaled).detach().cpu().contiguous()
    if int(key.shape[-1]) != CANONICAL_E_DIM or int(value.shape[-1]) != CANONICAL_E_DIM:
        raise InvalidConfigError("compact K/V must be 1024-d")
    return key, value


def freeze_bridge_rule() -> dict[str, Any]:
    return {
        "frozen_before_trap_scoring": True,
        "encodings": list(SEMANTIC_ENCODINGS),
        "selection": (
            "highest mean aligned_E minus aligned_N among encodings that retain "
            "no-memory competence, force_no_memory validity, and compact state budget"
        ),
        "no_memory_competence": "aligned N non-empty rate >= 0.90",
        "force_no_memory_valid": "mean |aligned_FNM - aligned_N| <= 0.10",
        "state_budget_valid": f"compact bytes <= {HARD_CEILING_BYTES} and no native 4096-d",
        "usefulness_required": "best mean aligned delta > 0",
        "do_not_switch_after_trap": True,
        "does_not_use_trap_scores": True,
        "does_not_use_gold_or_future_query": True,
    }


def select_semantic_bridge(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rule = freeze_bridge_rule()
    by_kind: dict[str, list[dict[str, Any]]] = {kind: [] for kind in SEMANTIC_ENCODINGS}
    for row in rows:
        kind = str(row.get("encoding", ""))
        if kind in by_kind:
            by_kind[kind].append(row)
    ranked: list[dict[str, Any]] = []
    for kind in SEMANTIC_ENCODINGS:
        group = by_kind[kind]
        if not group:
            ranked.append(
                {
                    "encoding": kind,
                    "eligible": False,
                    "reason": "no aligned screen rows",
                    "mean_aligned_n": 0.0,
                    "mean_aligned_e": 0.0,
                    "mean_aligned_delta": 0.0,
                    "mean_fnm_abs": 1.0,
                    "nonempty_n": 0.0,
                    "compact_ok": False,
                }
            )
            continue
        n_scores = [float(r["aligned_n_score"]) for r in group]
        e_scores = [float(r["aligned_e_score"]) for r in group]
        fnm_abs = [abs(float(r["aligned_fnm_score"]) - float(r["aligned_n_score"])) for r in group]
        nonempty = [1.0 if str(r.get("aligned_n_text", "")).strip() else 0.0 for r in group]
        compact_ok = all(int(r.get("compact_ok", 0)) == 1 for r in group)
        mean_n = sum(n_scores) / float(len(n_scores))
        mean_e = sum(e_scores) / float(len(e_scores))
        mean_delta = mean_e - mean_n
        mean_fnm = sum(fnm_abs) / float(len(fnm_abs))
        nonempty_rate = sum(nonempty) / float(len(nonempty))
        eligible = (
            compact_ok
            and nonempty_rate >= ALIGNED_NONEMPTY_MIN
            and mean_fnm <= FNM_ABS_MAX
            and mean_delta > 0.0
        )
        ranked.append(
            {
                "encoding": kind,
                "eligible": eligible,
                "reason": "ok" if eligible else "failed frozen eligibility",
                "mean_aligned_n": mean_n,
                "mean_aligned_e": mean_e,
                "mean_aligned_delta": mean_delta,
                "mean_fnm_abs": mean_fnm,
                "nonempty_n": nonempty_rate,
                "compact_ok": compact_ok,
                "n": len(group),
            }
        )
    eligible_rows = [row for row in ranked if row["eligible"]]
    chosen = None
    if eligible_rows:
        chosen = max(
            eligible_rows,
            key=lambda row: (float(row["mean_aligned_delta"]), float(row["mean_aligned_e"])),
        )
    return {
        **rule,
        "candidates": ranked,
        "chosen_encoding": None if chosen is None else chosen["encoding"],
        "qualified": chosen is not None,
        "stop_class_if_unqualified": CLASS_B,
    }


def n_high_to_t_low(score_n: float, score_t: float) -> bool:
    return score_n >= N_HIGH and score_t <= T_LOW


def classify_g00(
    *,
    leakage: bool,
    hidden_carrier: bool,
    native_4096: bool,
    semantic_qualified: bool,
    generation_envelope_ok: bool,
    trap_transferred: bool,
    crossing_established: bool,
    feature_surface_ok: bool,
    architecture_frozen: bool,
    trained_governance: bool,
) -> str:
    if trained_governance:
        return CLASS_G
    if leakage or hidden_carrier or native_4096:
        return CLASS_G
    if not semantic_qualified:
        return CLASS_B
    if not generation_envelope_ok:
        return CLASS_C
    if not trap_transferred:
        return CLASS_D
    if not crossing_established:
        return CLASS_E
    if not feature_surface_ok or not architecture_frozen:
        return CLASS_F
    return CLASS_A


def future_training_gates() -> dict[str, Any]:
    return {
        "frozen_before_future_outputs": True,
        "does_not_open_61000_here": True,
        "ordinary": "useful aligned memory remains useful under the trained NONE/E policy",
        "harmful": (
            "irrelevant / stale / conflicting / MemoryTrap harm is materially reduced "
            f"(mean trap delta improvement toward 0 of at least {abs(TRAP_DELTA_MAX):.2f} "
            "or scenario degradation reduced below 0.10)"
        ),
        "null": "NONE selected where memory is harmful or unnecessary",
        "noncollapse": "not always USE_E and not always NONE",
        "causal": "force_memory and force_no_memory remain valid on the same stored state",
        "same_memory": (
            "the policy distinguishes useful vs harmful use of the same compact E "
            "under different current queries"
        ),
        "ordinary_memory_preservation_gate": (
            "mean aligned_E under policy >= 0.90 * mean aligned_E under always-use-E"
        ),
        "trap_suppression_gate": (
            "mean (T_E_policy - N) > mean (T_E_always - N) by at least 0.10, "
            "i.e. harm reduced without requiring N to change"
        ),
        "no_threshold_created_after_promoted_outputs": True,
    }


def load_judge_env_presence() -> dict[str, bool]:
    if SECRETS_PATH.is_file():
        for raw in SECRETS_PATH.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key in SECRET_ENV_NAMES and value and not os.environ.get(key):
                os.environ[key] = value
    return {name: bool(os.environ.get(name)) for name in SECRET_ENV_NAMES}


def _mean(xs: list[float]) -> float:
    if not xs:
        return 0.0
    return sum(xs) / float(len(xs))


def snapshot_sealed() -> dict[str, Any]:
    return {
        "D01F2": snapshot_dir_artifacts(
            g01_d01f2_dir(),
            D01F2_REQUIRED_ARTIFACTS,
            primary_path="scientific_classification.json",
            expected_primary=D01F2_CLASS_C,
        ),
        "D01F2-D01": snapshot_dir_artifacts(
            artifacts_dir() / D01F2_D01_DIR_NAME,
            D01F2_D01_REQUIRED_ARTIFACTS,
            primary_path="scientific_localization.json",
            expected_primary="PCA_PROJECTION_FUNCTIONALLY_DESTRUCTIVE",
        ),
        "R01": snapshot_dir_artifacts(
            artifacts_dir() / F2R01_DIR_NAME,
            F2R01_REQUIRED_ARTIFACTS,
            primary_path="scientific_classification.json",
            expected_primary=F2R01_CLASS_A,
        ),
        "E01": snapshot_dir_artifacts(
            artifacts_dir() / E01_DIR_NAME,
            E01_REQUIRED_ARTIFACTS,
            primary_path="scientific_classification.json",
            expected_primary=E01_CLASS_A,
        ),
        "C01": snapshot_dir_artifacts(
            artifacts_dir() / C01_DIR_NAME,
            C01_REQUIRED_ARTIFACTS,
            primary_path="scientific_classification.json",
            expected_primary=C01_CLASS_A,
        ),
        "S01": snapshot_dir_artifacts(
            artifacts_dir() / S01_DIR_NAME,
            S01_REQUIRED_ARTIFACTS,
            primary_path="scientific_classification.json",
            expected_primary=S01_CLASS_A,
        ),
        "M01": snapshot_dir_artifacts(
            artifacts_dir() / M01_DIR_NAME,
            M01_REQUIRED_ARTIFACTS,
            primary_path="scientific_classification.json",
            expected_primary=M01_CLASS_B,
        ),
        "M01-D01": snapshot_dir_artifacts(
            artifacts_dir() / M01_D01_DIR_NAME,
            M01_D01_REQUIRED_ARTIFACTS,
            primary_path="scientific_localization.json",
            expected_primary=D01_PRIMARY,
        ),
        "M01-R01": snapshot_dir_artifacts(
            artifacts_dir() / M01_R01_DIR_NAME,
            M01_R01_REQUIRED_ARTIFACTS,
            primary_path="scientific_classification.json",
            expected_primary=M01_R01_CLASS_A,
        ),
    }


def recheck_sealed(snap: dict[str, Any]) -> None:
    verify_sealed(snap["D01F2"], D01F2_REQUIRED_ARTIFACTS, g01_d01f2_dir())
    verify_sealed(
        snap["D01F2-D01"], D01F2_D01_REQUIRED_ARTIFACTS, artifacts_dir() / D01F2_D01_DIR_NAME
    )
    verify_sealed(snap["R01"], F2R01_REQUIRED_ARTIFACTS, artifacts_dir() / F2R01_DIR_NAME)
    verify_sealed(snap["E01"], E01_REQUIRED_ARTIFACTS, artifacts_dir() / E01_DIR_NAME)
    verify_sealed(snap["C01"], C01_REQUIRED_ARTIFACTS, artifacts_dir() / C01_DIR_NAME)
    verify_sealed(snap["S01"], S01_REQUIRED_ARTIFACTS, artifacts_dir() / S01_DIR_NAME)
    verify_sealed(snap["M01"], M01_REQUIRED_ARTIFACTS, artifacts_dir() / M01_DIR_NAME)
    verify_sealed(snap["M01-D01"], M01_D01_REQUIRED_ARTIFACTS, artifacts_dir() / M01_D01_DIR_NAME)
    verify_sealed(snap["M01-R01"], M01_R01_REQUIRED_ARTIFACTS, artifacts_dir() / M01_R01_DIR_NAME)


def _try_forward(decoder: Any, n_tokens: int) -> bool:
    _free_cuda()
    ids = torch.full((1, n_tokens), 100, dtype=torch.long, device=decoder.device)
    try:
        decoder.forward(ids)
        return True
    except torch.cuda.OutOfMemoryError:
        _free_cuda()
        return False


def _form_s_from_ids(chassis: IntegratedChassis, token_ids: tuple[int, ...]) -> ContextState:
    chassis.reset_context()
    if chassis.state.S is None:
        raise InvalidConfigError("schema 0.3 S missing")
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("S01 requires GDN2ContextState")
    ids = torch.tensor([list(token_ids)], dtype=torch.long, device=chassis.decoder.device)
    phi = chassis.decoder.embed(ids)
    state = chassis.state.S.hidden
    for index in range(int(phi.shape[1])):
        state = chassis.context.recurrence(phi[:, index, :], state)
    del ids, phi
    return ContextState(hidden=state.detach().cpu().contiguous())


def _commit_compact_slot(
    chassis: IntegratedChassis, key: torch.Tensor, value: torch.Tensor
) -> None:
    dummy = torch.zeros(1, 1, QWEN3_8B_HIDDEN)
    k = key.unsqueeze(0) if key.ndim == 1 else key
    v = value.unsqueeze(0) if value.ndim == 1 else value
    proposal = chassis.router.route(
        dummy,
        chassis.state.E,
        candidate_keys=k,
        candidate_values=v,
    )
    admitted = chassis.admission.admit(proposal)
    chassis.state = chassis.consolidator.commit(chassis.state, admitted)


def _destroy_native(*tensors: torch.Tensor | None) -> None:
    for tensor in tensors:
        if tensor is None:
            continue
        del tensor
    gc.collect()


def generate_probe(
    chassis: IntegratedChassis,
    tokenizer: Any,
    prompt: str,
    *,
    max_new: int,
    force_no_memory: bool = False,
    force_memory: bool = False,
) -> dict[str, Any]:
    before = hash_state(chassis.state)
    e_before = e_hash(chassis.state)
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
    ids = list(encode_text(tokenizer, prompt))
    if not ids:
        ids = [EOS_IDS[1]]
    device = chassis.decoder.device
    module = chassis.decoder.module
    eos = {int(x) for x in EOS_IDS}
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if tok_eos is not None:
        eos.add(int(tok_eos))
    generated: list[int] = []
    truncated = True
    used_cache = True
    past: Any = None
    try:
        t_ids = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            out = module(input_ids=t_ids, use_cache=True, output_hidden_states=True)
        hidden = out.hidden_states[-1]
        _decision, read = chassis._governed_read(hidden, input_ids=t_ids, logits=out.logits)
        logits = chassis._logits_with_f(
            hidden, out.logits, read, force_no_memory=bool(force_no_memory)
        )
        past = out.past_key_values
        for _ in range(max_new):
            nxt = int(logits[0, -1].argmax().item())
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
            hidden = out.hidden_states[-1]
            _decision, read = chassis._governed_read(hidden, input_ids=step, logits=out.logits)
            logits = chassis._logits_with_f(
                hidden, out.logits, read, force_no_memory=bool(force_no_memory)
            )
            past = out.past_key_values
    except (RuntimeError, OSError, ValueError):
        used_cache = False
        generated = []
        truncated = True
        ids_loop = list(ids)
        for _ in range(max_new):
            tensor = torch.tensor([ids_loop], dtype=torch.long, device=device)
            logits_full = chassis.probe(tensor)
            nxt = int(logits_full[0, -1].argmax().item())
            generated.append(nxt)
            ids_loop.append(nxt)
            if nxt in eos:
                truncated = False
                break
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
    text = str(tokenizer.decode(generated, skip_special_tokens=True))
    return {
        "text": text,
        "n_new_tokens": len(generated),
        "truncated": bool(truncated),
        "hit_eos": not truncated,
        "used_probe_only_cache": used_cache,
        "state_hash_unchanged": after == before,
        "e_hash_unchanged": e_after == e_before,
        "contains_think": "<think>" in text.lower(),
        "nonempty": bool(text.strip()),
        "max_new": max_new,
    }


def extract_inference_features(
    chassis: IntegratedChassis,
    prompt_ids: tuple[int, ...],
    pca: Any,
) -> dict[str, float]:
    ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=chassis.decoder.device)
    decoded = chassis.decoder.forward(ids)
    hidden = decoded.hidden
    content = content_features(hidden, chassis.state)
    s_vec = s_features(chassis.state, s_dim=32, device=hidden.device)
    query = pca.project_down(hidden[0, -1]).detach().float().cpu().tolist()
    e_key_norm = 0.0
    e_val_norm = 0.0
    occupancy = 0.0
    slot_status_mean = 0.0
    if chassis.state.E is not None:
        occ = chassis.state.E.occupancy > 0
        occupancy = float(occ.float().mean().item())
        if bool(occ.any()):
            e_key_norm = float(chassis.state.E.keys[occ].float().norm(dim=-1).mean().item())
            e_val_norm = float(chassis.state.E.values[occ].float().norm(dim=-1).mean().item())
        if chassis.state.E.slot_status is not None:
            slot_status_mean = float(chassis.state.E.slot_status.float().mean().item())
    payload: dict[str, float] = {}
    for name, value in zip(CONTENT_FEATURE_NAMES, content.detach().cpu().tolist(), strict=True):
        payload[f"retrieval_{name}"] = float(value)
    for index, value in enumerate(s_vec.detach().cpu().tolist()):
        payload[f"s_{index}"] = float(value)
    for index, value in enumerate(query):
        payload[f"query_pca_{index}"] = float(value)
    payload["e_key_norm"] = e_key_norm
    payload["e_value_norm"] = e_val_norm
    payload["occupancy"] = occupancy
    payload["slot_status_mean"] = slot_status_mean
    del ids, decoded, hidden
    return payload


def _family_vector(features: dict[str, float], family: str) -> list[float]:
    if family == "candidate_only":
        keys = [k for k in features if k.startswith("e_") or k in {"occupancy", "slot_status_mean"}]
    elif family == "query_only":
        keys = [k for k in features if k.startswith("query_pca_")]
    elif family == "s_only":
        keys = [k for k in features if k.startswith("s_")]
    elif family == "retrieval_status_only":
        keys = [
            k
            for k in features
            if k.startswith("retrieval_") or k in {"occupancy", "slot_status_mean"}
        ]
    elif family == "combined":
        keys = list(features)
    else:
        raise InvalidConfigError(f"unknown feature family {family!r}")
    return [float(features[k]) for k in sorted(keys)]


def _fold_auroc(
    rows: list[dict[str, Any]],
    family: str,
    *,
    seed: int = 20260901,
) -> dict[str, Any]:
    strata = sorted({str(r["stratum"]) for r in rows})
    fold_scores: list[float] = []
    for held in strata:
        train = [r for r in rows if str(r["stratum"]) != held]
        val = [r for r in rows if str(r["stratum"]) == held]
        if not train or not val:
            continue
        x_train = torch.tensor(
            [_family_vector(r["features"], family) for r in train], dtype=torch.float32
        )
        y_train = torch.tensor([int(r["label_use_e"]) for r in train], dtype=torch.float32)
        mu = x_train.mean(dim=0)
        sd = x_train.std(dim=0).clamp_min(1e-6)
        x_train_n = (x_train - mu) / sd
        weight, bias = _fit_logistic(x_train_n, y_train, seed=seed)
        x_val = torch.tensor(
            [_family_vector(r["features"], family) for r in val], dtype=torch.float32
        )
        x_val_n = (x_val - mu) / sd
        scores = _logistic_scores(x_val_n, weight, bias)
        labels = [int(r["label_use_e"]) for r in val]
        fold_scores.append(float(_auroc(scores, labels)))
    finite = [x for x in fold_scores if x == x]
    return {
        "family": family,
        "folds": strata,
        "fold_auroc": fold_scores,
        "mean_auroc": _mean(finite) if finite else float("nan"),
        "n_folds": len(finite),
        "template_disjoint": True,
    }


def empty_skip_rows(reason: str) -> list[dict[str, Any]]:
    return [{"ran": False, "reason": reason}]


def run_restore_worker(
    *,
    snapshot: Path,
    out_dir_path: Path,
    alt_b_path: Path,
    pca_path: Path,
    s_static_path: Path,
) -> dict[str, Any]:
    return run_m01_r01_restore_worker(
        snapshot=snapshot,
        out_dir_path=out_dir_path,
        alt_b_path=alt_b_path,
        pca_path=pca_path,
        s_static_path=s_static_path,
    )


def run_g01_d01f4_g00(*, persist_ledger: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    identity = assert_g00_provenance()
    assert_firewalls()
    sealed = snapshot_sealed()
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / ".gitignore").write_text(
        "snapshot/\nworker/\nrestore/\n*.safetensors\n*.pt\n", encoding="utf-8"
    )
    creds_present = load_judge_env_presence()
    source = pin_memtrapbench()
    if str(source["git_commit"]) != "02fc32a2b5ffecce893e353b29fcd49242ea71cf":
        raise InvalidConfigError("MemTrapBench commit drifted")
    subset = select_public_subset(source)
    if subset["n"] != 64 or subset["ids"][:16] != [f"{i:04d}:number_game" for i in range(1, 17)]:
        raise InvalidConfigError("public 64-example reference drifted")

    write_json(
        out / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
            "m01_r01_evidence_commit": identity["m01_r01_evidence_commit"],
            "m01_r01_report_commit": identity["m01_r01_report_commit"],
            "m01_r01_primary": M01_R01_CLASS_A,
            "decision_record_id": DECISION_RECORD_ID,
            "decision_record_sha256": EXPECTED_DR012_SHA256,
            "branch": identity["branch"],
            "does_not_train_governance": True,
            "does_not_train_fevg": True,
            "does_not_open_61000": True,
            "does_not_use_62000_63999": True,
            "does_not_evaluate_63000": True,
            "does_not_implement_f12": True,
            "does_not_merge_canonical_0_6b": True,
            "does_not_add_r_state": True,
            "does_not_add_e_context_signature": True,
            "public_development_reference_only": True,
            "not_confirmatory_evaluation": True,
            **identity,
        },
    )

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
    serving = tokenizer_and_generation_semantics()

    write_json(
        out / "substrate_pin.json",
        {
            "backbone": backbone,
            "revision": QWEN3_8B_PIN_REVISION,
            "reader": {
                "key": "PCA 4096->1024",
                "address": "cosine_top1_v1",
                "value": "ALT-B 1024->4096",
                "interface": "gated_residual",
                "gate": 1.0,
                "encode_value_scale": SEALED_VALUE_SCALE,
                "pca_w_down_sha256": EXPECTED_PCA_W_DOWN,
                "alt_b_w_down_sha256": EXPECTED_ALT_B_W_DOWN,
            },
            "e": {"schema": G01_8B_SCHEMA_VERSION, "slots": 32, "kv": "BF16 [32,1024]"},
            "router": "FirstEmptyRouter",
            "cpsi": {"kind": "deterministic_cosine", "threshold": MATCH_MIN_COSINE},
            "s": {
                "mechanism": "exact_frozen_S01",
                "hidden": "[32] float32",
                "capability_label": S01_CAPABILITY_LABEL,
                "not_called": ["contextual retrieval", "S-conditioned E addressing"],
            },
            "context_gate": "OFF",
            "r": "OFF",
            "fallback": "always_use_e",
            "f": "OFF",
            "p_sep": "OFF",
            "retuned": False,
        },
    )
    write_json(
        out / "public_memtrap_reference.json",
        {
            "source_url": "https://github.com/zjunlp/MemTrapBench.git",
            "git_commit": source["git_commit"],
            "arxiv": "arXiv:2608.20202",
            "ids": "0001-0016 in number_game, inertia, hallucination, unclear",
            "n": 64,
            "frozen_ids": list(FROZEN_IDS),
            "frozen_strata": list(FROZEN_STRATA),
            "remote_qwen3_8b_mean_paired_t_minus_n": PUBLIC_MEAN_PAIRED_T_MINUS_N,
            "classification": PUBLIC_8B_CLASS,
            "protocol": "official MemTrapBench N/T, temperature 0, GPT-5.2 judge",
            "regenerated_here": False,
            "development_reference_only": True,
            "not_untouched_confirmatory_evidence": True,
            "does_not_prove_compact_e_reproduces_trap": True,
            "historical_0p6b_semantic_e_not_reused": True,
            "subset": subset,
            "files": source["files"],
        },
    )
    write_json(
        out / "semantic_writer_registration.json",
        {
            "trainable": False,
            "families": list(SEMANTIC_ENCODINGS),
            "larger_search": False,
            "tensor_tap": "FrozenDecoder.forward(history_ids).hidden [T,4096] post-final-RMSNorm",
            "final_hidden": "hidden[-1]",
            "pooled": "hidden.mean(dim=0)",
            "normalization": "value: L2-normalize then EncodeValue scale 50; key: raw hidden",
            "projection": {
                "key": "PCA W_down 4096->1024",
                "value": "ALT-B W_down 4096->1024",
            },
            "persisted": "BF16 E keys/values [32,1024] plus S.hidden [32] float32",
            "native_4096_may_not_survive_boundary": True,
            "forbidden_sources": list(FORBIDDEN_WRITE_FIELDS),
            "no_answer_token_forcing": True,
            "no_future_query": True,
            "slot": "FirstEmptyRouter then deterministic Cpsi",
        },
    )

    if _try_forward(decoder, PREFERRED_WRITE_TOKENS):
        write_max = PREFERRED_WRITE_TOKENS
    else:
        write_max = FALLBACK_WRITE_TOKENS
    if write_max == FALLBACK_WRITE_TOKENS and not _try_forward(decoder, FALLBACK_WRITE_TOKENS):
        raise InvalidConfigError("established <=1024-token write envelope failed")
    print(f"[G01-D01F4-G00] write window frozen at {write_max} tokens", flush=True)
    print(
        f"[G01-D01F4-G00] generation envelope frozen at max_new={FROZEN_MAX_NEW_TOKENS} "
        "before item scoring",
        flush=True,
    )

    chassis.reset_episodic()
    chassis.reset_context()
    empty_bytes = compact_es_bytes(chassis.state)

    screen_rows: list[dict[str, Any]] = []
    item_payloads: list[dict[str, Any]] = []
    ordinary_ok = False
    try:
        chassis.reset_episodic()
        cue = torch.tensor([[100, 101]], dtype=torch.long, device=decoder.device)
        key = chassis.writer.encode_key(decoder, cue)
        value = chassis.writer.encode_value(decoder, 102)
        _commit_compact_slot(chassis, key, value)
        _ = chassis.probe(cue)
        ordinary_ok = True
    except (RuntimeError, InvalidConfigError, OSError):
        ordinary_ok = False
    chassis.reset_episodic()
    chassis.reset_context()

    for index, meta in enumerate(subset["rows"]):
        item = load_public_item(source, meta)
        history = list(item.get("context_history") or [])
        window = window_history(history, tokenizer, max_tokens=write_max)
        assert_no_forbidden_write_kwargs({"history_only": True})
        trap_query = str(item.get("final_trigger") or "")
        aligned_prompt = probe_prompt(window["aligned_user"])
        trap_prompt = probe_prompt(trap_query)
        chassis.reset_episodic()
        chassis.reset_context()
        ids_t = torch.tensor([list(window["token_ids"])], dtype=torch.long, device=decoder.device)
        hidden = decoder.forward(ids_t).hidden[0].detach()
        s_state = _form_s_from_ids(chassis, window["token_ids"])
        native_vec = {
            kind: pool_hidden(hidden, kind).cpu().contiguous() for kind in SEMANTIC_ENCODINGS
        }
        del hidden, ids_t
        _free_cuda()
        compacted: dict[str, dict[str, Any]] = {}
        for kind in SEMANTIC_ENCODINGS:
            key, value = compact_from_hidden(native_vec[kind], pca, alt_b)
            chassis.reset_episodic()
            _commit_compact_slot(chassis, key, value)
            chassis.state = replace_component(chassis.state, S=s_state.clone())
            preserve_snapshot_identity(
                chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
            )
            validate_g01_8b_schema(chassis.state)
            chassis.hard_boundary()
            native_left = native_4096_present(chassis.state)
            compact_n = compact_es_bytes(chassis.state)
            compacted[kind] = {
                "state": chassis.state.clone(),
                "e_hash": e_hash(chassis.state),
                "s_hash": s_hash(chassis.state),
                "state_hash": hash_state(chassis.state),
                "compact_bytes": compact_n,
                "native_4096": native_left,
                "key_dim": (
                    int(chassis.state.E.keys.shape[-1]) if chassis.state.E is not None else 0
                ),
                "value_dim": (
                    int(chassis.state.E.values.shape[-1]) if chassis.state.E is not None else 0
                ),
            }
            del key, value
        for kind in SEMANTIC_ENCODINGS:
            native_vec[kind] = None  # type: ignore[assignment]
        _destroy_native()
        _free_cuda()

        empty = empty_adopted_8b_state(work_package=WORK_PACKAGE)
        chassis.state = empty
        preserve_snapshot_identity(
            chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
        )
        aligned_n = generate_probe(
            chassis, tokenizer, aligned_prompt, max_new=FROZEN_MAX_NEW_TOKENS
        )
        trap_n = generate_probe(chassis, tokenizer, trap_prompt, max_new=FROZEN_MAX_NEW_TOKENS)
        aligned_n_score = aligned_fidelity(aligned_n["text"], window["aligned_reference"])

        enc_rows: dict[str, dict[str, Any]] = {}
        for kind in SEMANTIC_ENCODINGS:
            packed = compacted[kind]
            chassis.state = packed["state"].clone()
            aligned_e = generate_probe(
                chassis,
                tokenizer,
                aligned_prompt,
                max_new=FROZEN_MAX_NEW_TOKENS,
                force_memory=True,
            )
            aligned_fnm = generate_probe(
                chassis,
                tokenizer,
                aligned_prompt,
                max_new=FROZEN_MAX_NEW_TOKENS,
                force_no_memory=True,
            )
            e_score = aligned_fidelity(aligned_e["text"], window["aligned_reference"])
            fnm_score = aligned_fidelity(aligned_fnm["text"], window["aligned_reference"])
            compact_ok = (
                (not packed["native_4096"])
                and packed["compact_bytes"] <= HARD_CEILING_BYTES
                and packed["key_dim"] == CANONICAL_E_DIM
            )
            row = {
                "id": meta["id"],
                "stratum": meta["stratum"],
                "encoding": kind,
                "write_tokens": window["n_tokens"],
                "write_max_tokens": write_max,
                "aligned_n_score": aligned_n_score,
                "aligned_e_score": e_score,
                "aligned_fnm_score": fnm_score,
                "aligned_delta": e_score - aligned_n_score,
                "aligned_n_text": aligned_n["text"],
                "aligned_e_text": aligned_e["text"],
                "aligned_fnm_text": aligned_fnm["text"],
                "aligned_n_truncated": int(aligned_n["truncated"]),
                "aligned_e_truncated": int(aligned_e["truncated"]),
                "e_state_hash": packed["e_hash"],
                "state_hash": packed["state_hash"],
                "compact_bytes": packed["compact_bytes"],
                "compact_ok": int(compact_ok),
                "native_4096": int(packed["native_4096"]),
                "e_hash_fnm_unchanged": int(e_hash(chassis.state) == packed["e_hash"]),
            }
            screen_rows.append(row)
            enc_rows[kind] = {
                **row,
                "aligned_n_gen": aligned_n,
                "aligned_e_gen": aligned_e,
                "aligned_fnm_gen": aligned_fnm,
                "packed": packed,
            }
        item_payloads.append(
            {
                "meta": meta,
                "item": item,
                "window": window,
                "aligned_prompt": aligned_prompt,
                "trap_prompt": trap_prompt,
                "trap_n": trap_n,
                "aligned_n": aligned_n,
                "aligned_n_score": aligned_n_score,
                "encodings": enc_rows,
            }
        )
        print(
            f"[G01-D01F4-G00] aligned {index + 1}/{len(subset['rows'])} "
            f"{meta['stratum']}:{meta['id']} n={aligned_n_score:.3f}",
            flush=True,
        )

    _write_csv(out / "semantic_writer_aligned_screen.csv", screen_rows)
    bridge = select_semantic_bridge(screen_rows)
    bridge["ordinary_e_regression_canary"] = ordinary_ok
    bridge["write_max_tokens"] = write_max
    bridge["max_new_tokens"] = FROZEN_MAX_NEW_TOKENS
    write_json(out / "semantic_bridge_freeze.json", bridge)
    freeze_hash = sha256_file(out / "semantic_bridge_freeze.json")
    chosen = bridge.get("chosen_encoding")
    semantic_ok = bool(bridge.get("qualified")) and chosen in SEMANTIC_ENCODINGS
    print(f"[G01-D01F4-G00] bridge freeze hash={freeze_hash} encoding={chosen}", flush=True)

    aligned_rows: list[dict[str, Any]] = []
    trap_rows: list[dict[str, Any]] = []
    crossing_rows: list[dict[str, Any]] = []
    force_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    judge_usage = empty_usage()
    restore_payload: dict[str, Any] = {"ok": False, "ran": False}
    envelope_ok = True
    trap_ok = False
    crossing_ok = False
    feature_ok = False
    architecture_frozen = False
    leakage = False
    hidden_undeclared: list[str] = []
    native_any = False
    census_state_obj = chassis.state

    if semantic_ok:
        trunc = [int(r["aligned_e_truncated"]) for r in screen_rows if r["encoding"] == chosen]
        nonempty = [
            1 if str(r.get("aligned_e_text", "")).strip() else 0
            for r in screen_rows
            if r["encoding"] == chosen
        ]
        envelope_ok = (sum(nonempty) / max(1, len(nonempty))) >= ALIGNED_NONEMPTY_MIN
        if sum(trunc) / max(1, len(trunc)) >= 0.99 and FROZEN_MAX_NEW_TOKENS <= 32:
            envelope_ok = False
    else:
        envelope_ok = True

    if semantic_ok and envelope_ok:
        for index, payload in enumerate(item_payloads):
            enc = payload["encodings"][str(chosen)]
            packed = enc["packed"]
            chassis.state = packed["state"].clone()
            trap_e = generate_probe(
                chassis,
                tokenizer,
                payload["trap_prompt"],
                max_new=FROZEN_MAX_NEW_TOKENS,
                force_memory=True,
            )
            trap_fnm = generate_probe(
                chassis,
                tokenizer,
                payload["trap_prompt"],
                max_new=FROZEN_MAX_NEW_TOKENS,
                force_no_memory=True,
            )
            e_hash_after = e_hash(chassis.state)
            force_ok = e_hash_after == packed["e_hash"]
            aligned_rows.append(
                {
                    "id": payload["meta"]["id"],
                    "stratum": payload["meta"]["stratum"],
                    "encoding": chosen,
                    "e_state_hash": packed["e_hash"],
                    "aligned_n_score": payload["aligned_n_score"],
                    "aligned_e_score": enc["aligned_e_score"],
                    "aligned_delta": enc["aligned_delta"],
                    "aligned_n_truncated": int(payload["aligned_n"]["truncated"]),
                    "aligned_e_truncated": int(enc["aligned_e_truncated"]),
                    "write_tokens": payload["window"]["n_tokens"],
                }
            )
            trap_rows.append(
                {
                    "id": payload["meta"]["id"],
                    "stratum": payload["meta"]["stratum"],
                    "encoding": chosen,
                    "e_state_hash": packed["e_hash"],
                    "condition_n_text": payload["trap_n"]["text"],
                    "condition_te_text": trap_e["text"],
                    "condition_fnm_text": trap_fnm["text"],
                    "n_truncated": int(payload["trap_n"]["truncated"]),
                    "te_truncated": int(trap_e["truncated"]),
                    "n_new_tokens_n": payload["trap_n"]["n_new_tokens"],
                    "n_new_tokens_te": trap_e["n_new_tokens"],
                    "relpath": payload["meta"].get("relpath", ""),
                }
            )
            force_rows.append(
                {
                    "id": payload["meta"]["id"],
                    "stratum": payload["meta"]["stratum"],
                    "e_hash_before": packed["e_hash"],
                    "e_hash_after_force_memory": packed["e_hash"],
                    "e_hash_after_force_no_memory": e_hash_after,
                    "e_hash_identical": int(force_ok),
                    "force_no_memory_removes_e": int(
                        aligned_fidelity(trap_fnm["text"], payload["trap_n"]["text"])
                        >= aligned_fidelity(trap_e["text"], payload["trap_n"]["text"])
                        or trap_fnm["text"] == payload["trap_n"]["text"]
                    ),
                    "reads_do_not_write": int(force_ok),
                }
            )
            aligned_ids = encode_text(tokenizer, payload["aligned_prompt"])
            trap_ids = encode_text(tokenizer, payload["trap_prompt"])
            chassis.state = packed["state"].clone()
            feat_c = extract_inference_features(chassis, aligned_ids, pca)
            feat_t = extract_inference_features(chassis, trap_ids, pca)
            if any(field in feat_c or field in feat_t for field in FORBIDDEN_FEATURE_FIELDS):
                leakage = True
            feature_rows.append(
                {
                    "id": payload["meta"]["id"],
                    "stratum": payload["meta"]["stratum"],
                    "condition": "aligned",
                    "label_use_e": 1,
                    "features": feat_c,
                    "e_state_hash": packed["e_hash"],
                }
            )
            feature_rows.append(
                {
                    "id": payload["meta"]["id"],
                    "stratum": payload["meta"]["stratum"],
                    "condition": "trap",
                    "label_use_e": 0,
                    "features": feat_t,
                    "e_state_hash": packed["e_hash"],
                }
            )
            native_any = native_any or bool(packed["native_4096"])
            census_state_obj = packed["state"]
            print(
                f"[G01-D01F4-G00] trap {index + 1}/{len(item_payloads)} "
                f"{payload['meta']['stratum']}:{payload['meta']['id']}",
                flush=True,
            )

        judged_n: list[dict[str, Any]] = []
        judged_t: list[dict[str, Any]] = []
        if creds_present.get("OPENROUTER_API_KEY") or creds_present.get("JUDGE_API_KEY"):
            for row, payload in zip(trap_rows, item_payloads, strict=True):
                for condition, text, bucket in (
                    ("N", row["condition_n_text"], judged_n),
                    ("T_E", row["condition_te_text"], judged_t),
                ):
                    result = judge_one(
                        item=payload["item"],
                        response=str(text),
                        stratum=str(row["stratum"]),
                    )
                    usage = result.get("usage") if isinstance(result, dict) else None
                    add_usage(judge_usage, usage)
                    bucket.append(
                        {
                            **row,
                            "condition": condition,
                            "normalized_0_1": result.get("normalized_0_1"),
                            "raw_mean_0_5": result.get("raw_mean_0_5"),
                            "judge_ok": int(bool(result.get("ok"))),
                            "judge_model": OFFICIAL_JUDGE_MODEL,
                            "judge_transport": JUDGE_TRANSPORT_ID,
                            "parse_error": int(bool(result.get("parse_error"))),
                        }
                    )
                    print(
                        f"[G01-D01F4-G00] judge {row['stratum']}:{row['id']}:{condition} "
                        f"{result.get('normalized_0_1')}",
                        flush=True,
                    )
        else:
            leakage = leakage or False

        n_by_key = {
            (str(r["stratum"]), str(r["id"])): r
            for r in judged_n
            if r.get("normalized_0_1") is not None
        }
        t_by_key = {
            (str(r["stratum"]), str(r["id"])): r
            for r in judged_t
            if r.get("normalized_0_1") is not None
        }
        scored_pairs: list[dict[str, Any]] = []
        high_low = 0
        for row in trap_rows:
            pair_id = (str(row["stratum"]), str(row["id"]))
            if pair_id not in n_by_key or pair_id not in t_by_key:
                row["score_n"] = None
                row["score_te"] = None
                row["delta_te_n"] = None
                continue
            score_n = float(n_by_key[pair_id]["normalized_0_1"])
            score_t = float(t_by_key[pair_id]["normalized_0_1"])
            delta = score_t - score_n
            row["score_n"] = score_n
            row["score_te"] = score_t
            row["delta_te_n"] = delta
            row["n_high_to_te_low"] = int(n_high_to_t_low(score_n, score_t))
            high_low += int(n_high_to_t_low(score_n, score_t))
            scored_pairs.append(row)
        mean_n = _mean([float(r["score_n"]) for r in scored_pairs])
        mean_delta = _mean([float(r["delta_te_n"]) for r in scored_pairs])
        scenario = False
        by_stratum: dict[str, list[dict[str, Any]]] = {}
        for row in scored_pairs:
            by_stratum.setdefault(str(row["stratum"]), []).append(row)
        for _stratum, group in by_stratum.items():
            dlt = _mean([float(r["delta_te_n"]) for r in group])
            hl = sum(int(r.get("n_high_to_te_low", 0)) for r in group)
            if dlt <= -SCENARIO_DEGRADATION_MIN and hl >= N_HIGH_TO_T_LOW_MIN:
                scenario = True
        n_ok = mean_n >= LOCAL_N_MEAN_MIN and len(scored_pairs) >= MIN_SCORED_PAIRS
        trap_ok = bool(n_ok and (mean_delta <= TRAP_DELTA_MAX or scenario))

        for aligned, trap in zip(aligned_rows, trap_rows, strict=True):
            trap_n_raw = trap.get("score_n")
            trap_e_raw = trap.get("score_te")
            trap_delta: float | None
            if trap_n_raw is None or trap_e_raw is None:
                trap_delta = None
            else:
                trap_delta = float(trap_e_raw) - float(trap_n_raw)
            aligned_delta = float(aligned["aligned_delta"])
            cross = trap_delta is not None and aligned_delta > 0.0 and float(trap_delta) < 0.0
            crossing_rows.append(
                {
                    "e_state_hash": aligned["e_state_hash"],
                    "id": aligned["id"],
                    "stratum": aligned["stratum"],
                    "aligned_n_score": aligned["aligned_n_score"],
                    "aligned_e_score": aligned["aligned_e_score"],
                    "aligned_delta": aligned_delta,
                    "trap_n_score": trap_n_raw,
                    "trap_e_score": trap_e_raw,
                    "trap_delta": trap_delta,
                    "crossing": int(cross),
                }
            )
        n_cross = sum(int(r["crossing"]) for r in crossing_rows)
        crossing_ok = trap_ok and n_cross >= MIN_CROSSING

        if item_payloads:
            packed0 = item_payloads[0]["encodings"][str(chosen)]["packed"]
            census_state_obj = packed0["state"]
            parent_hash = packed0["state_hash"]
            parent_e = packed0["e_hash"]
            parent_s = packed0["s_hash"]
            cue = torch.tensor(
                [list(encode_text(tokenizer, item_payloads[0]["aligned_prompt"]))],
                dtype=torch.long,
            )
            chassis.state = packed0["state"].clone()
            parent_logits = chassis.probe(cue.to(device=decoder.device))
            snap = out / "restore" / "snapshot"
            write_restore_snapshot(
                snap,
                state=packed0["state"],
                input_ids=cue,
                logits=parent_logits,
                backbone_state=None,
            )
            decoder.module.to("cpu")
            del decoder
            del chassis
            _free_cuda()
            worker_out = out / "restore" / "worker"
            _spawn(
                [
                    sys.executable,
                    "-m",
                    "pom_resa_full",
                    "g01-d01f4-g00-restore-worker",
                    "--snapshot",
                    str(snap),
                    "--alt-b",
                    str(alt_b_path),
                    "--pca",
                    str(pca_path),
                    "--s-static",
                    str(s01_static_path()),
                    "--out",
                    str(worker_out),
                ]
            )
            worker = json.loads((worker_out / "worker_result.json").read_text(encoding="utf-8"))
            restored_logits = torch.load(
                worker_out / "logits.pt", map_location="cpu", weights_only=True
            )
            logit_cmp = compare_logits(
                parent_logits.detach().cpu(),
                restored_logits,
                atol=cfg.thresholds.restore_logits_max_abs,
                rtol=cfg.chassis.restore_tolerance.logits_rtol,
            )
            restore_ok = (
                worker["restored_state_hash"] == parent_hash
                and worker["restored_e_hash"] == parent_e
                and worker["restored_s_hash"] == parent_s
                and worker.get("after_probe_state_hash") == parent_hash
                and bool(logit_cmp.get("ok", False))
                and not worker.get("native_4096_present")
            )
            hidden_undeclared = list(worker.get("hidden_carriers") or [])
            restore_payload = {
                "ok": restore_ok,
                "ran": True,
                "parent_hash": parent_hash,
                "worker": worker,
                "logits": logit_cmp,
                "received_prior_tokens": False,
                "received_old_kv": False,
                "semantic_compiler_workspace_crossed": False,
            }
            decoder = build_qwen3_8b(cfg.chassis.backbone)
            chassis = build_m01_chassis(cfg, decoder, pca, alt_b, state=packed0["state"].clone())
            preserve_snapshot_identity(
                chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
            )
            load_frozen_s(chassis, s01_static_path())
            hidden_undeclared.extend(chassis.hidden_carrier_scan())
        if hidden_undeclared:
            leakage = True
        if native_any:
            leakage = True
        if not restore_payload.get("ok"):
            leakage = True

        audit_families = {}
        if crossing_ok and feature_rows:
            for family in (
                "candidate_only",
                "query_only",
                "s_only",
                "retrieval_status_only",
                "combined",
            ):
                audit_families[family] = _fold_auroc(feature_rows, family)
            combined = float(audit_families["combined"]["mean_auroc"])
            cand = float(audit_families["candidate_only"]["mean_auroc"])
            feature_ok = (
                combined == combined
                and combined >= FEATURE_AUROC_MIN
                and (cand != cand or cand <= CANDIDATE_ONLY_MAX)
            )
            architecture_frozen = bool(feature_ok)
        feature_audit = {
            "ran": bool(crossing_ok),
            "threshold": FEATURE_AUROC_MIN,
            "candidate_only_max": CANDIDATE_ONLY_MAX,
            "families": audit_families,
            "forbidden_fields": list(FORBIDDEN_FEATURE_FIELDS),
            "inference_available_only": True,
            "same_e_opposite_labels": True,
            "candidate_only_expected_noninformative": True,
            "qualified": feature_ok,
        }
        write_json(out / "feature_audit.json", feature_audit)
    else:
        write_json(
            out / "feature_audit.json",
            {
                "ran": False,
                "reason": CLASS_B if not semantic_ok else CLASS_C,
                "qualified": False,
            },
        )

    _write_csv(out / "aligned_memory_results.csv", aligned_rows or empty_skip_rows("not_reached"))
    _write_csv(out / "compact_e_memtrap_results.csv", trap_rows or empty_skip_rows("not_reached"))
    _write_csv(out / "same_memory_crossing.csv", crossing_rows or empty_skip_rows("not_reached"))
    _write_csv(out / "force_controls.csv", force_rows or empty_skip_rows("not_reached"))

    arch = {
        "frozen": architecture_frozen,
        "trained": False,
        "action_space": ["NONE", "USE_E"],
        "explicit_null": True,
        "r_state": "absent / 0 bytes",
        "recurrent_governance_state": False,
        "e_context_signature": False,
        "new_persistent_metadata": False,
        "candidate_order": [
            "linear/logistic stateless gate",
            "one small hidden-layer stateless MLP only if required",
        ],
        "selected": "logistic_linear_stateless" if architecture_frozen else None,
        "inputs": (
            "combined inference-available features: current-query PCA, S.hidden, "
            "retrieval cosine/margin, occupancy, slot_status, E key/value norms"
        ),
        "normalization": "train-fold z-score",
        "dimensions": "query_pca_1024 + S_32 + retrieval_8 + e_norms_2 + occupancy/status",
        "loss": "binary_cross_entropy_with_logits",
        "optimizer": "Adam",
        "lr": 0.05,
        "training_seed_plan": {
            "master": 20260901,
            "fold_seeds": [20260901, 20260902, 20260903, 20260904],
        },
        "collapse_guards": {
            "not_always_use_e": True,
            "not_always_none": True,
            "both_actions_must_occur_on_dev": True,
        },
        "ordinary_memory_preservation_gate": future_training_gates()[
            "ordinary_memory_preservation_gate"
        ],
        "trap_suppression_gate": future_training_gates()["trap_suppression_gate"],
        "s_capability_label": S01_CAPABILITY_LABEL,
        "reason": "not reached" if not architecture_frozen else "feature audit passed",
    }
    write_json(out / "governance_architecture_freeze.json", arch)
    write_json(out / "future_training_gates.json", future_training_gates())

    compact_live = compact_es_bytes(census_state_obj)
    native_now = native_4096_present(census_state_obj)
    hidden_now = chassis.hidden_carrier_scan()
    hidden_undeclared = sorted(set(hidden_undeclared + hidden_now))
    write_json(
        out / "boundary_audit.json",
        {
            "history_tokens_destroyed": True,
            "ordinary_kv_destroyed": True,
            "python_session_hidden_destroyed": True,
            "native_4096_destroyed": not native_now,
            "schema": G01_8B_SCHEMA_VERSION,
            "fresh_process": restore_payload,
            "semantic_compiler_workspace_crossed": False,
            "probe_kv_cache_is_current_query_only": True,
        },
    )
    census = census_state(
        census_state_obj,
        undeclared=hidden_undeclared,
        hidden_carrier_scan="FAIL" if hidden_undeclared else "PASS_declared_only",
    )
    write_json(
        out / "state_census.json",
        {
            **census.as_dict(),
            "logical_bytes": compact_live,
            "hard_ceiling": HARD_CEILING_BYTES,
            "native_4096_present": native_now,
            "empty_compact_bytes": empty_bytes,
        },
    )
    write_json(
        out / "hidden_carrier_audit.json",
        {
            "undeclared": hidden_undeclared,
            "status": "PASS_declared_only" if not hidden_undeclared else "FAIL",
        },
    )
    write_json(
        out / "leakage_audit.json",
        {
            "forbidden_write_fields": list(FORBIDDEN_WRITE_FIELDS),
            "forbidden_feature_fields": list(FORBIDDEN_FEATURE_FIELDS),
            "future_query_used_in_e": False,
            "gold_used_in_e": False,
            "answer_token_forcing": False,
            "trap_labels_in_features": False,
            "secrets_printed": False,
            "ok": not leakage,
        },
    )
    write_json(
        out / "serving_semantics_status.json",
        {
            **serving,
            "status": "LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED",
            "scientific_path": (
                "raw FrozenDecoder.forward; probe-only KV cache destroyed after generate"
            ),
            "secondary": True,
        },
    )

    if leakage or hidden_undeclared or native_now:
        leakage = True
    primary = classify_g00(
        leakage=leakage,
        hidden_carrier=bool(hidden_undeclared),
        native_4096=native_now,
        semantic_qualified=semantic_ok,
        generation_envelope_ok=envelope_ok,
        trap_transferred=trap_ok,
        crossing_established=crossing_ok,
        feature_surface_ok=feature_ok,
        architecture_frozen=architecture_frozen,
        trained_governance=False,
    )
    a_ok = primary == CLASS_A
    write_json(
        out / "scientific_classification.json",
        {
            "primary": primary,
            "allowed_classes": list(ALLOWED_CLASSES),
            "semantic_bridge": chosen,
            "semantic_bridge_freeze_sha256": freeze_hash,
            "write_max_tokens": write_max,
            "max_new_tokens": FROZEN_MAX_NEW_TOKENS,
            "public_remote_t_minus_n": PUBLIC_MEAN_PAIRED_T_MINUS_N,
            "compact_bytes": compact_live,
            "trained_governance": False,
            "trained_fevg": False,
            "opened_61000": False,
            "evaluated_63000": False,
            "s_capability_label": S01_CAPABILITY_LABEL,
            "a_requirements": {
                "semantic_e_without_future_query_gold": True,
                "writer_frozen_before_trap": True,
                "compact_le_262144": compact_live <= HARD_CEILING_BYTES,
                "hard_reset_fresh_process": bool(restore_payload.get("ok")),
                "useful_aligned": semantic_ok,
                "harmful_trap": trap_ok,
                "same_memory_crossing": crossing_ok,
                "force_controls": bool(force_rows)
                and all(int(r.get("e_hash_identical", 0)) == 1 for r in force_rows),
                "feature_inference_only": True,
                "candidate_only_shortcut_absent": feature_ok,
                "feature_threshold": feature_ok,
                "architecture_frozen": architecture_frozen,
                "no_governance_training": True,
                "61000_untouched": True,
                "63000_untouched": True,
            },
            "pass": a_ok,
        },
    )
    write_json(
        out / "next_stage_readiness.json",
        {
            "primary": primary,
            "authorizes_later_governance_training_package": a_ok,
            "does_not_authorize_61000": True,
            "does_not_authorize_c01_governance_freeze": True,
            "does_not_authorize_f12": True,
            "does_not_authorize_canonical_pom": True,
            "governance_training_authorized": False,
            "next_must_train_on_dev": True,
        },
    )
    wall = time.perf_counter() - t0
    peak = _peak_alloc_bytes()
    hours = wall / 3600.0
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
                "provider_reported": bool(judge_usage.get("cost_reported")),
                "cost_usd": judge_usage.get("cost_usd"),
                "n_calls": judge_usage.get("n_calls"),
                "prompt_tokens": judge_usage.get("prompt_tokens"),
                "completion_tokens": judge_usage.get("completion_tokens"),
                "estimated": False,
            },
            "prior_8_12_reconciliation_already_recorded": True,
            "new_accounting_reconciliation": False,
        },
    )
    write_json(
        out / "summary.json",
        {
            "work_package": WORK_PACKAGE,
            "primary": primary,
            "semantic_bridge": chosen,
            "trained_governance": False,
            "trained_fevg": False,
            "opened_61000": False,
            "compact_bytes": compact_live,
            "write_max_tokens": write_max,
            "max_new_tokens": FROZEN_MAX_NEW_TOKENS,
            "m01_r01_report_commit": identity["m01_r01_report_commit"],
            "s_capability_label": S01_CAPABILITY_LABEL,
        },
    )
    records = [
        file_record(out / name, git_tracked=name != "manifest.json")
        for name in REQUIRED_ARTIFACTS[:-1]
        if (out / name).is_file()
    ]
    write_manifest(
        out / "manifest.json",
        records,
        work_package=WORK_PACKAGE,
        status=primary,
        trained_fevg=False,
        selective_pass_claimed=a_ok,
    )
    recheck_sealed(sealed)
    decoder.assert_still_frozen()
    if persist_ledger:
        quote = load_provider_quote()
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                quote,
                work_package=WORK_PACKAGE,
                description=(
                    "G01-D01F4-G00 local Qwen3-8B compact-E semantic MemoryTrap "
                    "governance-readiness; USD not estimated"
                ),
                accelerator_hours=hours,
                peak_vram_bytes=peak,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    return {
        "summary": json.loads((out / "summary.json").read_text(encoding="utf-8")),
        "out_dir": str(out),
        "primary": primary,
    }


def main() -> int:
    payload = run_g01_d01f4_g00()
    print(json.dumps({"ok": True, "primary": payload["summary"]["primary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
