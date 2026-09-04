"""G01-D01F4-RI04-D01: Continuous Memory Token Compiler Autopsy.

Binding content, conditioning, and nonlinear distillation.

RI04 established direct M=1 continuous memory state (PASS) and deterministic
E addressing (32/32), but E.value -> Linear -> token generalized only 17/32.

This package does not rewrite RI04. It preserves
E_TO_CONTINUOUS_TOKEN_COMPILER_GENERALIZATION_FAILURE and the successful
direct M=1 state-existence finding separately from the failed linear compiler.

Does not train the history->E writer, governance, or FEVG.
Does not score MemoryTrap. Does not open 61000. Does not implement F12.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from pom_resa_full.backbone.early_continuous_memory import (
    COMPILER_ARMS,
    COMPILER_INPUT_DIMS,
    READER_FAMILY,
    READER_NAME,
    SCAFFOLD_ID,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01_d01f4_ri04_d01_holdout import (
    CANDIDATE_ACC_MIN,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    MEAN_MARGIN_MIN_NATS,
    POM_INHERITED_STATE_CEILING_BYTES,
    SELECTED_M,
    SLOT_SELECTION_MIN,
)
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH, USER_OBSERVED_CUMULATIVE_USD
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
from pom_resa_full.g01_d01f4_ri04 import nonce_gate, semantic_gate
from pom_resa_full.paths import artifacts_dir, repo_root

WORK_PACKAGE = "G01-D01F4-RI04-D01"
DIR_NAME = "G01_D01F4_RI04_D01_Continuous_Memory_Token_Compiler_Autopsy"

CLASS_A = "VALUE_ONLY_CONTINUOUS_COMPILER_PASS"
CLASS_B = "KEY_VALUE_CONTINUOUS_COMPILER_PASS"
CLASS_C = "CONTINUOUS_COMPILER_NONLINEAR_GENERALIZATION_FAILURE"
CLASS_D = "ORACLE_CONTINUOUS_STATE_NONIDENTIFIABLE"
CLASS_E = "COMPACT_E_INFORMATION_INSUFFICIENT_FOR_CONTINUOUS_STATE"
CLASS_F = "COMPACT_E_CONTINUOUS_SEMANTIC_STATE_FAILURE"
CLASS_G = "CONTINUOUS_READER_MULTI_SLOT_FAILURE"
CLASS_H = "CONTINUOUS_READER_POM_BOUNDARY_FAILURE"
CLASS_I = "INVALID_LEAKAGE_OR_TRAIN_TEST_CONTAMINATION"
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
)

RI04_EVIDENCE_COMMIT = "fa8dd7bb5d52a80b4defe4d9ce85a87ecd5b942c"
RI04_REPORT_SUBJECT = "docs(G01-D01F4-RI04): record continuous memory token qualification"

DECISION_RECORD_ID = "DR-2026-09-03-RESA-FULL-018"
DECISION_RECORD_RELPATH = (
    "docs/resa_full/DR-2026-09-03-RESA-FULL-018_Continuous_Memory_Token_Compiler_Autopsy.md"
)
INSPECTED_DR_IDS: tuple[str, ...] = (
    "DR-2026-09-03-RESA-FULL-014",
    "DR-2026-09-03-RESA-FULL-015",
    "DR-2026-09-03-RESA-FULL-016",
    "DR-2026-09-03-RESA-FULL-017",
)

RI04_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "registration.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "summary.json",
    "direct_token_nonce.csv",
    "direct_token_semantic.csv",
    "compact_nonce_qualification.csv",
    "decompressor_manifest.json",
    "state_census.json",
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "decision_record_pin.json",
    "architecture_manifest.json",
    "oracle_token_factorization.csv",
    "oracle_geometry.json",
    "oracle_cross_use.csv",
    "oracle_transfer_interpretation.json",
    "compiler_manifest.json",
    "compiler_training_census.json",
    "compiler_training.csv",
    "compiler_qualification.csv",
    "compiler_arm_gates.json",
    "winner_rule.json",
    "task6_learnability.json",
    "compact_semantic_single_slot.csv",
    "compact_semantic_multi_slot.csv",
    "restore_replay.json",
    "ephemeral_state_audit.json",
    "state_census.json",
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


def ri04_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / RI04_DIR_NAME


def assert_firewalls() -> None:
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 release freeze already triggered; RI04-D01 must not run")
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


def assert_ri04_d01_provenance() -> dict[str, Any]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected branch {ADOPTED_8B_BRANCH}, found {branch}")
    head = _git("rev-parse", "HEAD")
    try:
        _git("cat-file", "-t", RI04_EVIDENCE_COMMIT)
    except Exception as exc:
        raise InvalidConfigError(
            f"RI04 evidence commit {RI04_EVIDENCE_COMMIT} not in git history"
        ) from exc
    ri04_report = _discover_report_commit(
        evidence=RI04_EVIDENCE_COMMIT, subject=RI04_REPORT_SUBJECT, label="RI04"
    )
    _assert_primary(ri04_dir() / "scientific_classification.json", RI04_PRIMARY, "RI04")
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
    sealed = json.loads((ri04_dir() / "scientific_classification.json").read_text(encoding="utf-8"))
    if sealed.get("direct_nonce_ok") is not True or sealed.get("direct_semantic_ok") is not True:
        raise InvalidConfigError("RI04 direct M=1 continuous-token state-existence finding drifted")
    if sealed.get("compact_nonce_ok") is not False:
        raise InvalidConfigError("RI04 linear-compiler failure finding drifted")
    if int(sealed.get("selected_m") or 0) != SELECTED_M:
        raise InvalidConfigError("RI04 selected M drifted from sealed M=1")
    return {
        "branch": branch,
        "head_commit": head,
        "ri04_evidence_commit": RI04_EVIDENCE_COMMIT,
        "ri04_report_commit": ri04_report,
        "ri04_primary": RI04_PRIMARY,
        "ri03_primary": RI03_PRIMARY,
        "ri03_d01_primary": RI03_D01_PRIMARY,
        "ri03_d02_primary": RI03_D02_PRIMARY,
        "ri03_d02_r01_primary": RI03_D02_R01_PRIMARY,
        "ri03_d02_r02_primary": RI03_D02_R02_PRIMARY,
        "direct_m1_state_existence_preserved": True,
        "linear_compiler_failure_preserved": True,
        "decision_record_id": DECISION_RECORD_ID,
        "inspected_occupied_ids": list(INSPECTED_DR_IDS),
        "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
    }


def architecture_manifest(*, ceiling: float) -> dict[str, Any]:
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
        "kv_compiler_input_adds_zero_inherited_bytes": True,
        "continuous_tokens_ephemeral": True,
        "qwen_kv_ephemeral": True,
        "compiler_static_shared": True,
        "no_query_projection_in_compiler": True,
        "no_learned_e_addressing": True,
        "selected_token_count": SELECTED_M,
        "compiler_arms": list(COMPILER_ARMS),
        "compiler_input_dims": dict(COMPILER_INPUT_DIMS),
        "compiler_architecture": "Linear(in,4096)->SiLU->Linear(4096,4096)->RMSNorm->bound_row_l2",
        "norm_ceiling": float(ceiling),
        "does_not_synthesize_final_kv": True,
        "does_not_rewrite_ri04_linear_decompressor": True,
    }


def skip_row(reason: str) -> dict[str, Any]:
    return {"ran": False, "reason": reason}


def mean_value(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / float(len(values)))


def compact_nonce_gate(
    *,
    slot_selection: float,
    accuracy: float,
    mean_margin: float,
    paraphrase_acc: float,
    donor_follows: bool,
    erase_removes: bool,
    random_does_not_reproduce: bool,
    sham_stable: bool,
    perm_invariant: bool,
    unrelated_stable: bool,
) -> bool:
    return bool(
        slot_selection >= SLOT_SELECTION_MIN
        and accuracy >= CANDIDATE_ACC_MIN
        and mean_margin >= MEAN_MARGIN_MIN_NATS
        and paraphrase_acc >= CANDIDATE_ACC_MIN
        and donor_follows
        and erase_removes
        and random_does_not_reproduce
        and sham_stable
        and perm_invariant
        and unrelated_stable
    )


def choose_winner(*, v_ok: bool, k_ok: bool, kv_ok: bool, k_leakage: bool) -> str | None:
    if k_ok and k_leakage:
        return None
    if v_ok:
        return "V"
    if kv_ok:
        return "KV"
    return None


def interpret_oracle_transfer(
    *,
    same_answer_acc: float,
    same_cue_wrong_answer_acc: float,
    donor_acc: float,
) -> dict[str, Any]:
    by_answer = bool(same_answer_acc >= CANDIDATE_ACC_MIN and same_cue_wrong_answer_acc < 0.50)
    by_binding = bool(same_answer_acc < 0.50 and donor_acc < 0.50)
    if by_answer and not by_binding:
        primary = "answer_identity"
    elif by_binding and not by_answer:
        primary = "complete_binding_identity"
    else:
        primary = "mixed_or_inconclusive"
    return {
        "same_answer_different_cue_accuracy": float(same_answer_acc),
        "same_cue_wrong_answer_accuracy": float(same_cue_wrong_answer_acc),
        "donor_binding_accuracy": float(donor_acc),
        "transfers_by_answer_identity": by_answer,
        "transfers_by_complete_binding_identity": by_binding,
        "primary": primary,
        "geometry_not_used_for_this_conclusion": True,
    }


def classify_primary(
    *,
    hidden_carrier_ok: bool,
    leakage_or_contamination: bool,
    v_ok: bool,
    k_ok: bool,
    kv_ok: bool,
    k_leakage: bool,
    compact_semantic_ok: bool | None,
    semantic_address_ok: bool | None,
    restore_ok: bool | None,
    census_ok: bool,
    oracle_nonidentifiable: bool | None,
    e_upper_bound_ok: bool | None,
) -> str:
    if not hidden_carrier_ok or leakage_or_contamination:
        return CLASS_I
    if k_ok and not v_ok and not kv_ok:
        return CLASS_I
    if k_ok and k_leakage:
        return CLASS_I
    winner = choose_winner(v_ok=v_ok, k_ok=k_ok, kv_ok=kv_ok, k_leakage=k_leakage)
    if winner is not None:
        if compact_semantic_ok is not True:
            return CLASS_F
        if semantic_address_ok is False:
            return CLASS_G
        if restore_ok is not True or not census_ok:
            return CLASS_H
        if winner == "V":
            return CLASS_A
        return CLASS_B
    if oracle_nonidentifiable is True:
        return CLASS_D
    if e_upper_bound_ok is False:
        return CLASS_E
    return CLASS_C


def next_stage_for(primary: str) -> dict[str, Any]:
    adopts = primary in {CLASS_A, CLASS_B}
    return {
        "primary": primary,
        "adopts_early_continuous_memory_tokens_v1": adopts,
        "candidate_reader_status": "ACTIVE_CANDIDATE_READER" if adopts else "NOT_ADOPTED",
        "candidate_reader_name": READER_NAME if adopts else None,
        "compiler_input": "V" if primary == CLASS_A else ("KV" if primary == CLASS_B else None),
        "authorizes_history_to_e_semantic_writer": adopts,
        "authorizes_governance_training": False,
        "authorizes_fevg_training": False,
        "authorizes_memorytrap_scoring": False,
        "authorizes_61000": False,
        "authorizes_f12": False,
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
        "direct_tokens_are_experimenter_only_oracles": True,
        "direct_tokens_not_canonical_state": True,
        "next": {
            CLASS_A: (
                "E.value contains sufficient information; adopt V-input nonlinear "
                "compiler. Do not train governance."
            ),
            CLASS_B: (
                "oracle continuous state requires binding context; adopt "
                "E.key+E.value as static compiler input. Zero inherited bytes added. "
                "Do not train governance."
            ),
            CLASS_C: (
                "all nonlinear compiler arms failed; do not immediately enlarge the compiler again."
            ),
            CLASS_D: (
                "oracle representation is non-identifiable; future compilers should "
                "be trained behaviorally rather than against a canonical oracle vector."
            ),
            CLASS_E: (
                "compact E has lost information needed to construct a functional continuous token."
            ),
            CLASS_F: "compiler nonce passed but compact semantic DirectEOpt failed.",
            CLASS_G: "compact semantic single-slot passed but multi-slot failed.",
            CLASS_H: "hard POM reset or census failed; do not adopt.",
            CLASS_I: "leakage, K-only anomaly, or train/test contamination; invalid.",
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
    "WORK_PACKAGE",
    "classify_primary",
    "choose_winner",
    "compact_nonce_gate",
    "next_stage_for",
    "nonce_gate",
    "semantic_gate",
]
