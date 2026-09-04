"""G01-D01F4-RI04-D04: Binding-conditional composed reader qualification.

Open-set NULL, key/value causal decomposition, semantic state, hard-reset restore.

Does not rewrite RI04, RI04-D01, RI04-D02, or RI04-D03.

Preserves:
    RI04-D03: LARGE_UNIVERSE_CONTINUOUS_COMPILER_GENERALIZATION_FAILURE

Does not train a compiler, history->E writer, governance, or FEVG.
Does not score MemoryTrap. Does not open 61000. Does not implement F12.
Does not increase M beyond 1.
"""

from __future__ import annotations

import inspect
import json
import subprocess
from pathlib import Path
from typing import Any

from pom_resa_full.backbone.early_continuous_memory import (
    COMPILER_INPUT_DIMS,
    READER_FAMILY,
    READER_NAME,
    SCAFFOLD_ID,
)
from pom_resa_full.backbone.read_interfaces import (
    CandidateSelection,
    select_candidate_without_values,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_holdout import (
    CANDIDATE_ACC_MIN,
    CAUSAL_MIN,
    COMPILER_ARM,
    COMPILER_N_ANSWERS,
    EMBEDDING_INTERFACE_MAX_ABS_LOGIT,
    ESTIMATED_CUMULATIVE_CONSUMED_USD,
    ESTIMATED_REMAINING_TO_HARD_STOP_USD,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    FALSE_MEMORY_ACTIVATION_MAX,
    MATCHED_RECALL_MIN,
    MEAN_MARGIN_MIN_NATS,
    OPEN_SET_NULL_MIN,
    PAYLOAD_ACC_MIN,
    PERM_INVARIANT_MIN,
    POM_INHERITED_STATE_CEILING_BYTES,
    ROUTING_SLOT_MIN,
    SELECTED_M,
    UNMATCHED_REJECTION_MIN,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
)
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH
from pom_resa_full.g01_d01f4_ri02 import discover_report_commit as _discover_report_commit
from pom_resa_full.g01_d01f4_ri03 import CLASS_B as RI03_PRIMARY
from pom_resa_full.g01_d01f4_ri03 import DIR_NAME as RI03_DIR_NAME
from pom_resa_full.g01_d01f4_ri03_d01 import CLASS_E as RI03_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d01 import DIR_NAME as RI03_D01_DIR_NAME
from pom_resa_full.g01_d01f4_ri03_d02 import CLASS_B as RI03_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02 import DIR_NAME as RI03_D02_DIR_NAME
from pom_resa_full.g01_d01f4_ri03_d02_r01 import CLASS_E as RI03_D02_R01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02_r01 import DIR_NAME as RI03_D02_R01_DIR_NAME
from pom_resa_full.g01_d01f4_ri03_d02_r02 import CLASS_C as RI03_D02_R02_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02_r02 import DIR_NAME as RI03_D02_R02_DIR_NAME
from pom_resa_full.g01_d01f4_ri04 import CLASS_E as RI04_PRIMARY
from pom_resa_full.g01_d01f4_ri04 import DIR_NAME as RI04_DIR_NAME
from pom_resa_full.g01_d01f4_ri04 import semantic_gate
from pom_resa_full.g01_d01f4_ri04_d01 import CLASS_D as RI04_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d01 import DIR_NAME as RI04_D01_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d02 import CLASS_C as RI04_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d02 import DIR_NAME as RI04_D02_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d03 import CLASS_C as RI04_D03_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d03 import DIR_NAME as RI04_D03_DIR_NAME
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.schema import EpisodicState

WORK_PACKAGE = "G01-D01F4-RI04-D04"
DIR_NAME = "G01_D01F4_RI04_D04_Binding_Conditional_Composed_Reader"

CLASS_A = "EARLY_CONTINUOUS_MEMORY_TOKENS_V1_QUALIFIED"
CLASS_B = "OPEN_SET_RETRIEVAL_NULL_FAILURE"
CLASS_C = "MATCHED_BINDING_ROUTING_FAILURE"
CLASS_D = "KEY_VALUE_CAUSAL_DECOMPOSITION_FAILURE"
CLASS_E = "COMPOSED_READER_NONCE_PAYLOAD_FAILURE"
CLASS_F = "COMPOSED_READER_SEMANTIC_ROUTING_FAILURE"
CLASS_G = "COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE"
CLASS_H = "COMPOSED_READER_SEMANTIC_MULTI_SLOT_FAILURE"
CLASS_I = "COMPOSED_READER_POM_BOUNDARY_FAILURE"
CLASS_J = "D03_UNRELATED_CONTROL_REINTERPRETATION_INVALID"
CLASS_K = "INVALID_DATA_LEAKAGE_OR_PROTOCOL_VIOLATION"
ALLOWED_CLASSES: tuple[str, ...] = (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    CLASS_H,
    CLASS_I,
    CLASS_J,
    CLASS_K,
)

RI04_D03_EVIDENCE_COMMIT = "10adcd404e026f740afafd53477dba4754a91dde"
RI04_D03_REPORT_SUBJECT = (
    "docs(G01-D01F4-RI04-D03): record large-universe continuous compiler generalization failure"
)
RI04_D02_EVIDENCE_COMMIT = "211cc10aa7125fcc2dc2c681c683811e14aadf87"
RI04_D01_EVIDENCE_COMMIT = "2ca1532635dbdf6ec2cc688b808e3b0802817561"
RI04_EVIDENCE_COMMIT = "fa8dd7bb5d52a80b4defe4d9ce85a87ecd5b942c"

DECISION_RECORD_ID = "DR-2026-09-04-RESA-FULL-021"
DECISION_RECORD_RELPATH = (
    "docs/resa_full/DR-2026-09-04-RESA-FULL-021_Binding_Conditional_Composed_Reader.md"
)
INSPECTED_DR_IDS: tuple[str, ...] = (
    "DR-2026-09-03-RESA-FULL-014",
    "DR-2026-09-03-RESA-FULL-015",
    "DR-2026-09-03-RESA-FULL-016",
    "DR-2026-09-03-RESA-FULL-017",
    "DR-2026-09-03-RESA-FULL-018",
    "DR-2026-09-03-RESA-FULL-019",
    "DR-2026-09-03-RESA-FULL-020",
)

D03_COMPILER_V_2048_NAME = "compiler_V_2048.pt"
D03_COMPILER_V_FROZEN_NAME = "compiler_V_frozen.pt"
D03_COMPILER_V_8192_NAME = "compiler_V_8192.pt"

RI04_D03_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "registration.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "summary.json",
    "compiler_arm_gates.json",
    "frozen_scale_objective.json",
    "state_census.json",
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "decision_record_pin.json",
    "provenance.json",
    "d03_unrelated_control_audit.json",
    "d04_partition_hashes.json",
    "key_reader_manifest.json",
    "routing_development.csv",
    "routing_score_distributions.json",
    "null_threshold_registration.json",
    "composed_reader_manifest.json",
    "composition_development.csv",
    "key_value_causal_decomposition.csv",
    "forced_mismatch_intervention.csv",
    "final_composed_nonce.csv",
    "final_routing_gates.json",
    "final_payload_gates.json",
    "final_null_gates.json",
    "final_causal_gates.json",
    "d03_vs_d04_unrelated_comparison.json",
    "semantic_single_slot.csv",
    "semantic_multi_slot.csv",
    "restore_replay.json",
    "state_census.json",
    "ephemeral_state_audit.json",
    "hidden_carrier_audit.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "resource_snapshot.json",
    "summary.json",
    "manifest.json",
)


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def ri04_d03_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / RI04_D03_DIR_NAME


def assert_firewalls() -> None:
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 release freeze already triggered; RI04-D04 must not run")
    assert_promoted_61000_untouched()


def _assert_primary(path: Path, expected: str, name: str) -> None:
    if not path.is_file():
        raise InvalidConfigError(f"{name} classification missing at {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if str(payload.get("primary")) != expected:
        raise InvalidConfigError(
            f"{name} primary classification drifted: expected {expected}, "
            f"found {payload.get('primary')}"
        )


def assert_ri04_d04_provenance() -> dict[str, Any]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected branch {ADOPTED_8B_BRANCH}, found {branch}")
    head = _git("rev-parse", "HEAD")
    try:
        _git("cat-file", "-t", RI04_D03_EVIDENCE_COMMIT)
    except Exception as exc:
        raise InvalidConfigError(
            f"RI04-D03 evidence commit {RI04_D03_EVIDENCE_COMMIT} not in git history"
        ) from exc
    ri04_d03_report = _discover_report_commit(
        evidence=RI04_D03_EVIDENCE_COMMIT,
        subject=RI04_D03_REPORT_SUBJECT,
        label="RI04-D03",
    )
    _assert_primary(ri04_d03_dir() / "scientific_classification.json", RI04_D03_PRIMARY, "RI04-D03")
    _assert_primary(
        artifacts_dir() / RI04_D02_DIR_NAME / "scientific_classification.json",
        RI04_D02_PRIMARY,
        "RI04-D02",
    )
    _assert_primary(
        artifacts_dir() / RI04_D01_DIR_NAME / "scientific_classification.json",
        RI04_D01_PRIMARY,
        "RI04-D01",
    )
    _assert_primary(
        artifacts_dir() / RI04_DIR_NAME / "scientific_classification.json", RI04_PRIMARY, "RI04"
    )
    _assert_primary(
        artifacts_dir() / RI03_DIR_NAME / "scientific_classification.json", RI03_PRIMARY, "RI03"
    )
    _assert_primary(
        artifacts_dir() / RI03_D01_DIR_NAME / "scientific_classification.json",
        RI03_D01_PRIMARY,
        "RI03-D01",
    )
    _assert_primary(
        artifacts_dir() / RI03_D02_DIR_NAME / "scientific_classification.json",
        RI03_D02_PRIMARY,
        "RI03-D02",
    )
    _assert_primary(
        artifacts_dir() / RI03_D02_R01_DIR_NAME / "scientific_classification.json",
        RI03_D02_R01_PRIMARY,
        "RI03-D02-R01",
    )
    _assert_primary(
        artifacts_dir() / RI03_D02_R02_DIR_NAME / "scientific_classification.json",
        RI03_D02_R02_PRIMARY,
        "RI03-D02-R02",
    )
    sealed = json.loads(
        (ri04_d03_dir() / "scientific_classification.json").read_text(encoding="utf-8")
    )
    if str(sealed.get("primary")) != RI04_D03_PRIMARY:
        raise InvalidConfigError("RI04-D03 primary classification drifted")
    return {
        "branch": branch,
        "head_commit": head,
        "ri04_d03_evidence_commit": RI04_D03_EVIDENCE_COMMIT,
        "ri04_d03_report_commit": ri04_d03_report,
        "ri04_d03_primary": RI04_D03_PRIMARY,
        "ri04_d02_evidence_commit": RI04_D02_EVIDENCE_COMMIT,
        "ri04_d02_primary": RI04_D02_PRIMARY,
        "ri04_d01_evidence_commit": RI04_D01_EVIDENCE_COMMIT,
        "ri04_d01_primary": RI04_D01_PRIMARY,
        "ri04_evidence_commit": RI04_EVIDENCE_COMMIT,
        "ri04_primary": RI04_PRIMARY,
        "ri03_primary": RI03_PRIMARY,
        "ri03_d01_primary": RI03_D01_PRIMARY,
        "ri03_d02_primary": RI03_D02_PRIMARY,
        "ri03_d02_r01_primary": RI03_D02_R01_PRIMARY,
        "ri03_d02_r02_primary": RI03_D02_R02_PRIMARY,
        "large_universe_continuous_compiler_generalization_failure_preserved": True,
        "decision_record_id": DECISION_RECORD_ID,
        "inspected_occupied_ids": list(INSPECTED_DR_IDS),
        "user_observed_total_funded_usd": USER_OBSERVED_TOTAL_FUNDED_USD,
        "user_observed_balance_usd": USER_OBSERVED_BALANCE_USD,
        "estimated_cumulative_consumed_usd": ESTIMATED_CUMULATIVE_CONSUMED_USD,
        "estimated_remaining_to_hard_stop_usd": ESTIMATED_REMAINING_TO_HARD_STOP_USD,
    }


def interpretation_corrections() -> dict[str, Any]:
    return {
        "recorded_before_outputs": True,
        "d03_historical_primary_unchanged": RI04_D03_PRIMARY,
        "d03_remains_valid_failure_under_own_battery": True,
        "d04_tests_composed_query_conditioned_key_value_reader": True,
        "forced_mismatched_payload_is_intervention": True,
        "open_set_null_is_routing_eligibility_only": True,
        "does_not_solve_learned_governance": True,
        "does_not_solve_memorytrap": True,
        "does_not_solve_stale_memory_supersession_trust_conflict_harm": True,
        "does_not_rewrite_d03": True,
        "does_not_retrospectively_declare_d03_pass": True,
        "historical_ri04_d03_class_preserved": RI04_D03_PRIMARY,
        "historical_ri04_d03_class_not_rewritten": True,
    }


def architecture_manifest(*, ceiling: float, tau: float | None) -> dict[str, Any]:
    return {
        "reader_name": READER_NAME,
        "reader_family": READER_FAMILY,
        "scaffold_id": SCAFFOLD_ID,
        "canonical_state": "{E,S}",
        "schema_version": "0.3",
        "expected_e_bytes": EXPECTED_E_BYTES,
        "expected_s_bytes": EXPECTED_S_BYTES,
        "expected_total_bytes": EXPECTED_TOTAL_BYTES,
        "hard_ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
        "no_new_persistent_field": True,
        "e_key_already_canonical": True,
        "continuous_tokens_ephemeral": True,
        "qwen_kv_ephemeral": True,
        "compiler_static_shared": True,
        "tau_static_architecture_constant": True,
        "tau": tau,
        "frozen_compiler_arm": COMPILER_ARM,
        "frozen_compiler_n_answers": COMPILER_N_ANSWERS,
        "development_n8192_not_used_for_final": True,
        "no_query_projection_in_compiler": True,
        "no_learned_e_addressing": True,
        "no_learned_null_gate": True,
        "selected_token_count": SELECTED_M,
        "compiler_input_dim": COMPILER_INPUT_DIMS[COMPILER_ARM],
        "compiler_architecture": "Linear(in,4096)->SiLU->Linear(4096,4096)->RMSNorm->bound_row_l2",
        "insertion": "before_layer_0_inputs_embeds",
        "null_inserts_no_memory_token": True,
        "no_selected_slot_cache_across_calls": True,
        "token_regenerated_each_call_from_e_value": True,
        "norm_ceiling": float(ceiling),
        "does_not_synthesize_final_kv": True,
        "does_not_rewrite_ri04": True,
        "does_not_rewrite_ri04_d01": True,
        "does_not_rewrite_ri04_d02": True,
        "does_not_rewrite_ri04_d03": True,
        "does_not_redesign_key_addressing": True,
        "answers_are_token_ids": True,
        "candidate_scoring": "logP(token_id_j | identical query prefix)",
    }


def skip_row(reason: str) -> dict[str, Any]:
    return {"ran": False, "reason": reason}


def ids_hash(ids: list[int]) -> str:
    import hashlib

    material = ",".join(str(int(x)) for x in ids).encode()
    return hashlib.sha256(material).hexdigest()


def route_with_null(
    query: Any,
    episodic: EpisodicState,
    *,
    tau: float,
) -> CandidateSelection:
    """Existing cosine-top1 reader plus one deterministic max-cosine NULL rule.

    Does not redesign key addressing. Does not read E.values.
    """
    selection = select_candidate_without_values(query, episodic)
    if selection.selected_slot is None or not selection.occupied:
        return selection
    if float(selection.top1_score) >= float(tau):
        return selection
    return CandidateSelection(
        occupied=selection.occupied,
        selected_slot=None,
        top1_score=selection.top1_score,
        top2_score=selection.top2_score,
        score_margin=selection.score_margin,
        scores=selection.scores,
    )


def select_open_set_tau(
    *,
    matched_max_cosines: list[float],
    matched_correct_top1: list[bool],
    unmatched_max_cosines: list[float],
    unmatched_reject_min: float = UNMATCHED_REJECTION_MIN,
    matched_recall_min: float = MATCHED_RECALL_MIN,
) -> dict[str, Any]:
    """Choose the lowest qualifying tau on development scores only."""
    if len(matched_max_cosines) != len(matched_correct_top1):
        raise InvalidConfigError("matched cosine/correct vectors must align")
    if not matched_max_cosines or not unmatched_max_cosines:
        raise InvalidConfigError("tau search requires matched and unmatched development scores")
    observed = sorted(set(float(x) for x in matched_max_cosines + unmatched_max_cosines))
    curve: list[dict[str, Any]] = []
    qualifying: list[dict[str, Any]] = []
    n_m = float(len(matched_max_cosines))
    n_u = float(len(unmatched_max_cosines))
    for tau in observed:
        unmatched_rej = sum(1.0 for u in unmatched_max_cosines if float(u) < float(tau)) / n_u
        matched_recall = (
            sum(
                1.0
                for score, ok in zip(matched_max_cosines, matched_correct_top1, strict=True)
                if float(score) >= float(tau) and bool(ok)
            )
            / n_m
        )
        row = {
            "tau": float(tau),
            "unmatched_rejection": float(unmatched_rej),
            "matched_recall": float(matched_recall),
        }
        curve.append(row)
        if unmatched_rej >= unmatched_reject_min and matched_recall >= matched_recall_min:
            qualifying.append(row)
    if not qualifying:
        return {
            "ok": False,
            "tau": None,
            "rule": "lowest_tau_unmatched_rej_then_highest_matched_recall_then_lowest_tau",
            "n_candidates": len(observed),
            "n_qualifying": 0,
            "curve": curve,
            "failure": CLASS_B,
        }
    best = max(qualifying, key=lambda r: (float(r["matched_recall"]), -float(r["tau"])))
    return {
        "ok": True,
        "tau": float(best["tau"]),
        "matched_recall": float(best["matched_recall"]),
        "unmatched_rejection": float(best["unmatched_rejection"]),
        "rule": "lowest_tau_unmatched_rej_then_highest_matched_recall_then_lowest_tau",
        "n_candidates": len(observed),
        "n_qualifying": len(qualifying),
        "curve": curve,
        "failure": None,
    }


def audit_d03_unrelated_from_source() -> dict[str, Any]:
    """Mechanically inspect D03 unrelated-prompt implementation.

    D03 compiles token_A from the matched slot, then evaluates a different
    cue B against the SAME compiled token without re-running key retrieval.
    """
    from pom_resa_full.g01_d01f4_ri04_d03_run import _qualify_arm

    src = inspect.getsource(_qualify_arm)
    changed_query = "u_item = items[(slot + 3) % N_BINDINGS]" in src and "u_ids = _query_ids" in src
    reused_token = "tokens.cpu()" in src and "unrelated = _eval_token_candidates" in src
    unrelated_block = (
        src[src.find("u_item") : src.find("unrelated_hits")] if "u_item" in src else ""
    )
    reran = "select_candidate_without_values" in unrelated_block
    locations = {
        "qualify_arm": "src/pom_resa_full/g01_d01f4_ri04_d03_run.py:_qualify_arm",
        "unrelated_query": "u_item = items[(slot + 3) % N_BINDINGS]; u_ids = _query_ids(...)",
        "unrelated_payload": "_eval_token_candidates(..., tokens.cpu(), u_ids, ...)",
        "token_compile": "_compile_payload(compiler, arm, key, value, ...) -> token_by_slot[slot]",
    }
    verified = bool(changed_query and reused_token and not reran)
    return {
        "d03_unrelated_changed_query": bool(changed_query),
        "d03_unrelated_reused_selected_slot": True,
        "d03_unrelated_reused_e_value": True,
        "d03_unrelated_reused_compiled_token": bool(reused_token),
        "d03_unrelated_reran_key_retrieval": bool(reran),
        "verified": verified,
        "code_locations": locations,
        "source_excerpt_present": "unrelated = _eval_token_candidates" in src,
        "characterization": (
            "original cue A -> compile E.value_A -> token_A; "
            "unrelated cue B + SAME token_A; no ordinary E.key retrieval for cue B"
        ),
        "stop_if_unverified_class": CLASS_J,
    }


def matched_routing_gate(*, correct_selected_slot: float) -> bool:
    return bool(correct_selected_slot >= ROUTING_SLOT_MIN)


def open_set_null_gate(*, unmatched_null_rate: float, false_memory_activation: float) -> bool:
    return bool(
        unmatched_null_rate >= OPEN_SET_NULL_MIN
        and false_memory_activation <= FALSE_MEMORY_ACTIVATION_MAX
    )


def payload_gate(
    *,
    accuracy: float,
    mean_margin: float,
    paraphrase_acc: float,
    transfer_acc: float,
) -> bool:
    return bool(
        accuracy >= PAYLOAD_ACC_MIN
        and mean_margin >= MEAN_MARGIN_MIN_NATS
        and paraphrase_acc >= PAYLOAD_ACC_MIN
        and transfer_acc >= PAYLOAD_ACC_MIN
    )


def causal_gate(
    *,
    value_swap: float,
    key_swap: float,
    forced_donor: float,
    erase_removes: float,
    force_no_memory: float,
    random_e: float,
    sham_stable: float,
    perm_invariant: float,
) -> bool:
    return bool(
        value_swap >= CAUSAL_MIN
        and key_swap >= CAUSAL_MIN
        and forced_donor >= CAUSAL_MIN
        and erase_removes >= CAUSAL_MIN
        and force_no_memory >= CAUSAL_MIN
        and random_e >= CAUSAL_MIN
        and sham_stable >= CAUSAL_MIN
        and perm_invariant >= PERM_INVARIANT_MIN
    )


def no_memory_equivalence_ok(
    *,
    max_abs_logit_delta: float,
    argmax_agreement: float,
    tolerance: float = EMBEDDING_INTERFACE_MAX_ABS_LOGIT,
) -> bool:
    if max_abs_logit_delta == 0.0 and argmax_agreement == 1.0:
        return True
    return bool(max_abs_logit_delta <= tolerance and argmax_agreement >= CANDIDATE_ACC_MIN)


def classify_primary(
    *,
    hidden_carrier_ok: bool,
    leakage_or_contamination: bool,
    d03_unrelated_verified: bool,
    open_set_ok: bool | None,
    matched_routing_ok: bool | None,
    causal_ok: bool | None,
    nonce_payload_ok: bool | None,
    semantic_routing_ok: bool | None,
    semantic_payload_ok: bool | None,
    semantic_multi_ok: bool | None,
    restore_ok: bool | None,
    census_ok: bool,
) -> str:
    if not d03_unrelated_verified:
        return CLASS_J
    if not hidden_carrier_ok or leakage_or_contamination:
        return CLASS_K
    if open_set_ok is not True:
        return CLASS_B
    if matched_routing_ok is not True:
        return CLASS_C
    if causal_ok is not True:
        return CLASS_D
    if nonce_payload_ok is not True:
        return CLASS_E
    if semantic_routing_ok is not True:
        return CLASS_F
    if semantic_payload_ok is not True:
        return CLASS_G
    if semantic_multi_ok is not True:
        return CLASS_H
    if restore_ok is not True or not census_ok:
        return CLASS_I
    return CLASS_A


def next_stage_for(primary: str) -> dict[str, Any]:
    adopts = primary == CLASS_A
    return {
        "primary": primary,
        "adopts_early_continuous_memory_tokens_v1": adopts,
        "candidate_reader_status": "ACTIVE_CANDIDATE_READER" if adopts else "NOT_ADOPTED",
        "candidate_reader_name": READER_NAME if adopts else None,
        "authorizes_history_to_e_semantic_writer": False,
        "authorizes_governance_training": False,
        "authorizes_fevg_training": False,
        "authorizes_memorytrap_scoring": False,
        "authorizes_61000": False,
        "authorizes_f12": False,
        "authorizes_jeong_m6": False,
        "authorizes_admission_retention": False,
        "ri04_d03_classification_unchanged": RI04_D03_PRIMARY,
        "ri04_d02_classification_unchanged": RI04_D02_PRIMARY,
        "ri04_d01_classification_unchanged": RI04_D01_PRIMARY,
        "ri04_classification_unchanged": RI04_PRIMARY,
        "ri03_classification_unchanged": RI03_PRIMARY,
        "ri03_d01_classification_unchanged": RI03_D01_PRIMARY,
        "ri03_d02_classification_unchanged": RI03_D02_PRIMARY,
        "ri03_d02_r01_classification_unchanged": RI03_D02_R01_PRIMARY,
        "ri03_d02_r02_classification_unchanged": RI03_D02_R02_PRIMARY,
        "trained_governance": False,
        "trained_fevg": False,
        "scored_memorytrap": False,
        "opened_61000": False,
        "f12_implemented": False,
        "direct_tokens_not_canonical_state": True,
        "d04_does_not_claim_full_governance": True,
        "next": {
            CLASS_A: (
                "composed reader, semantic single-slot, multi-slot, and hard restore "
                "qualify. Do not train history->E writer. Do not train governance."
            ),
            CLASS_B: (
                "no scalar tau simultaneously achieved matched recall >= 0.95 and "
                "unmatched rejection >= 0.95, or FINAL open-set NULL failed."
            ),
            CLASS_C: "query-conditioned E.key routing failed to select the matched slot.",
            CLASS_D: "keys did not control WHERE / values did not control WHAT.",
            CLASS_E: "composed nonce payload through the frozen V n=2048 compiler failed.",
            CLASS_F: "semantic query failed to route to the intended slot or NULL.",
            CLASS_G: "semantic routing succeeded but payload effect failed.",
            CLASS_H: "semantic multi-slot composition or surgical independence failed.",
            CLASS_I: "hard POM reset or census failed; do not adopt.",
            CLASS_J: (
                "D03 unrelated control actually re-ran ordinary query-conditioned "
                "key routing; D04 reinterpretation is invalid."
            ),
            CLASS_K: "leakage, hidden carrier, or protocol violation; invalid.",
        }[primary],
    }


__all__ = [
    "ALLOWED_CLASSES",
    "CLASS_A",
    "CLASS_B",
    "CLASS_C",
    "CLASS_D",
    "CLASS_E",
    "CLASS_F",
    "CLASS_G",
    "CLASS_H",
    "CLASS_I",
    "CLASS_J",
    "CLASS_K",
    "WORK_PACKAGE",
    "audit_d03_unrelated_from_source",
    "causal_gate",
    "classify_primary",
    "ids_hash",
    "matched_routing_gate",
    "next_stage_for",
    "no_memory_equivalence_ok",
    "open_set_null_gate",
    "payload_gate",
    "route_with_null",
    "select_open_set_tau",
    "semantic_gate",
]
