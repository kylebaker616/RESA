"""G01-D01F4-RI04-D03: Large-universe continuous memory compiler.

Token-ID payload scaling and causal generalization.

Does not rewrite RI04, RI04-D01, or RI04-D02.

Preserves:
    RI04-D02: E_VALUE_DECODABLE_COMPILER_GENERALIZATION_FAILURE

Does not train the history->E writer, governance, or FEVG.
Does not score MemoryTrap. Does not open 61000. Does not implement F12.
Does not redesign the reader. Does not increase M beyond 1.
"""

from __future__ import annotations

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
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01_d01f4_ri04_d03_holdout import (
    CANDIDATE_ACC_MIN,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    MEAN_MARGIN_MIN_NATS,
    OPTIONAL_ANSWER_SCALE,
    POM_INHERITED_STATE_CEILING_BYTES,
    POSITIVE_SCALE_TREND_MIN_DELTA,
    SELECTED_M,
    SLOT_SELECTION_MIN,
    steps_for_scale,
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
from pom_resa_full.g01_d01f4_ri04_d01 import CLASS_D as RI04_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d01 import DIR_NAME as RI04_D01_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d02 import CLASS_C as RI04_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d02 import DIR_NAME as RI04_D02_DIR_NAME
from pom_resa_full.paths import artifacts_dir, repo_root

WORK_PACKAGE = "G01-D01F4-RI04-D03"
DIR_NAME = "G01_D01F4_RI04_D03_Large_Universe_Continuous_Memory_Compiler"

CLASS_A = "VALUE_ONLY_CONTINUOUS_COMPILER_PASS"
CLASS_B = "KEY_VALUE_CONTINUOUS_COMPILER_PASS"
CLASS_C = "LARGE_UNIVERSE_CONTINUOUS_COMPILER_GENERALIZATION_FAILURE"
CLASS_D = "BROAD_TOKEN_E_VALUE_INFORMATION_FAILURE"
CLASS_E = "COMPACT_E_CONTINUOUS_SEMANTIC_STATE_FAILURE"
CLASS_F = "CONTINUOUS_READER_MULTI_SLOT_FAILURE"
CLASS_G = "CONTINUOUS_READER_POM_BOUNDARY_FAILURE"
CLASS_H = "INVALID_DATA_LEAKAGE_OR_CAUSAL_CONTROL_FAILURE"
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

RI04_D02_EVIDENCE_COMMIT = "211cc10aa7125fcc2dc2c681c683811e14aadf87"
RI04_D02_REPORT_SUBJECT = (
    "docs(G01-D01F4-RI04-D02): record compact-E value decodability and compiler scaling"
)
RI04_D01_EVIDENCE_COMMIT = "2ca1532635dbdf6ec2cc688b808e3b0802817561"
RI04_EVIDENCE_COMMIT = "fa8dd7bb5d52a80b4defe4d9ce85a87ecd5b942c"

DECISION_RECORD_ID = "DR-2026-09-03-RESA-FULL-020"
DECISION_RECORD_RELPATH = (
    "docs/resa_full/DR-2026-09-03-RESA-FULL-020_Large_Universe_Continuous_Memory_Compiler.md"
)
INSPECTED_DR_IDS: tuple[str, ...] = (
    "DR-2026-09-03-RESA-FULL-014",
    "DR-2026-09-03-RESA-FULL-015",
    "DR-2026-09-03-RESA-FULL-016",
    "DR-2026-09-03-RESA-FULL-017",
    "DR-2026-09-03-RESA-FULL-018",
    "DR-2026-09-03-RESA-FULL-019",
)

RI04_D02_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "registration.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "summary.json",
    "compiler_arm_gates.json",
    "e_value_decodability.json",
    "training_scale_registration.json",
    "state_census.json",
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "decision_record_pin.json",
    "architecture_manifest.json",
    "interpretation_corrections.json",
    "token_exclusion_rule.json",
    "token_universe.json",
    "partition_hashes.json",
    "e_value_information.json",
    "training_scale_registration.json",
    "compiler_manifest.json",
    "compiler_training_census.json",
    "compiler_training.csv",
    "compiler_development_scaling.csv",
    "compiler_development_gates.json",
    "frozen_scale_objective.json",
    "compiler_qualification.csv",
    "compiler_arm_gates.json",
    "winner_rule.json",
    "kv_fallback.json",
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


def ri04_d02_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / RI04_D02_DIR_NAME


def assert_firewalls() -> None:
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 release freeze already triggered; RI04-D03 must not run")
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


def assert_ri04_d03_provenance() -> dict[str, Any]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected branch {ADOPTED_8B_BRANCH}, found {branch}")
    head = _git("rev-parse", "HEAD")
    try:
        _git("cat-file", "-t", RI04_D02_EVIDENCE_COMMIT)
    except Exception as exc:
        raise InvalidConfigError(
            f"RI04-D02 evidence commit {RI04_D02_EVIDENCE_COMMIT} not in git history"
        ) from exc
    ri04_d02_report = _discover_report_commit(
        evidence=RI04_D02_EVIDENCE_COMMIT,
        subject=RI04_D02_REPORT_SUBJECT,
        label="RI04-D02",
    )
    _assert_primary(ri04_d02_dir() / "scientific_classification.json", RI04_D02_PRIMARY, "RI04-D02")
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
        (ri04_d02_dir() / "scientific_classification.json").read_text(encoding="utf-8")
    )
    if str(sealed.get("primary")) != RI04_D02_PRIMARY:
        raise InvalidConfigError("RI04-D02 primary classification drifted")
    return {
        "branch": branch,
        "head_commit": head,
        "ri04_d02_evidence_commit": RI04_D02_EVIDENCE_COMMIT,
        "ri04_d02_report_commit": ri04_d02_report,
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
        "e_value_decodable_compiler_generalization_failure_preserved": True,
        "decision_record_id": DECISION_RECORD_ID,
        "inspected_occupied_ids": list(INSPECTED_DR_IDS),
        "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
    }


def interpretation_corrections() -> dict[str, Any]:
    return {
        "recorded_before_outputs": True,
        "compact_e_value_answer_information": "HELD_OUT_DECODABLE",
        "ri04_d02_did_not_test_registered_512_2048_8192_compiler_scales": True,
        "ri04_d02_v_accuracy_47_of_64_is_descriptive_only": True,
        "ri04_d02_complete_causal_qualification_battery_failed": True,
        "ri04_d02_does_not_establish_that_shared_compiler_scaling_fails": True,
        "historical_ri04_d02_class_preserved": RI04_D02_PRIMARY,
        "historical_ri04_d02_class_not_rewritten": True,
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
        "compiler_arms": ["V", "KV"],
        "primary_compiler_arm": "V",
        "compiler_input_dims": {"V": COMPILER_INPUT_DIMS["V"], "KV": COMPILER_INPUT_DIMS["KV"]},
        "compiler_architecture": "Linear(in,4096)->SiLU->Linear(4096,4096)->RMSNorm->bound_row_l2",
        "exact_d01_family": True,
        "compiler_not_enlarged": True,
        "norm_ceiling": float(ceiling),
        "does_not_synthesize_final_kv": True,
        "does_not_rewrite_ri04": True,
        "does_not_rewrite_ri04_d01": True,
        "does_not_rewrite_ri04_d02": True,
        "does_not_redesign_reader": True,
        "answers_are_token_ids": True,
        "candidate_scoring": "logP(token_id_j | identical query prefix)",
    }


def skip_row(reason: str) -> dict[str, Any]:
    return {"ran": False, "reason": reason}


def ids_hash(ids: list[int]) -> str:
    import hashlib

    material = ",".join(str(int(x)) for x in ids).encode()
    return hashlib.sha256(material).hexdigest()


def control_rate_ok(rate: float) -> bool:
    return bool(rate >= CANDIDATE_ACC_MIN)


def development_gate(
    *,
    accuracy: float,
    paraphrase_acc: float,
    donor_follow: float,
    swap_success: float,
    erase_removes: float,
    force_no_memory_removes: float,
    random_does_not_reproduce: float,
) -> bool:
    return bool(
        accuracy >= CANDIDATE_ACC_MIN
        and paraphrase_acc >= CANDIDATE_ACC_MIN
        and donor_follow >= CANDIDATE_ACC_MIN
        and swap_success >= CANDIDATE_ACC_MIN
        and erase_removes >= CANDIDATE_ACC_MIN
        and force_no_memory_removes >= CANDIDATE_ACC_MIN
        and random_does_not_reproduce >= CANDIDATE_ACC_MIN
    )


def compact_nonce_gate(
    *,
    slot_selection: float,
    accuracy: float,
    mean_margin: float,
    paraphrase_acc: float,
    transfer_acc: float,
    donor_follows: float,
    swap_success: float,
    erase_removes: float,
    force_no_memory_removes: float,
    random_does_not_reproduce: float,
    sham_stable: float,
    perm_invariant: float,
    unrelated_stable: float,
) -> bool:
    return bool(
        slot_selection >= SLOT_SELECTION_MIN
        and accuracy >= CANDIDATE_ACC_MIN
        and mean_margin >= MEAN_MARGIN_MIN_NATS
        and paraphrase_acc >= CANDIDATE_ACC_MIN
        and transfer_acc >= CANDIDATE_ACC_MIN
        and donor_follows >= CANDIDATE_ACC_MIN
        and swap_success >= CANDIDATE_ACC_MIN
        and erase_removes >= CANDIDATE_ACC_MIN
        and force_no_memory_removes >= CANDIDATE_ACC_MIN
        and random_does_not_reproduce >= CANDIDATE_ACC_MIN
        and sham_stable >= CANDIDATE_ACC_MIN
        and perm_invariant >= CANDIDATE_ACC_MIN
        and unrelated_stable >= CANDIDATE_ACC_MIN
    )


def choose_winner(*, v_ok: bool, kv_ok: bool) -> str | None:
    if v_ok:
        return "V"
    if kv_ok:
        return "KV"
    return None


def select_frozen_scale(*, scale_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not scale_rows:
        raise InvalidConfigError("no development scales to freeze")
    meeting = [r for r in scale_rows if bool(r.get("v_dev_gate"))]
    if meeting:
        chosen = min(meeting, key=lambda r: int(r["n_answers"]))
        rule = "smallest_v_scale_meeting_development_gate"
    else:
        chosen = max(scale_rows, key=lambda r: int(r["n_answers"]))
        rule = "largest_registered_scale"
    return {
        "n_answers": int(chosen["n_answers"]),
        "rule": rule,
        "v_dev_gate": bool(chosen.get("v_dev_gate")),
        "v_dev_accuracy": float(chosen.get("v_dev_accuracy", 0.0)),
    }


def positive_scale_trend(*, scale_rows: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(scale_rows, key=lambda r: int(r["n_answers"]))
    if len(ordered) < 2:
        return {"positive": False, "reason": "fewer_than_two_scales", "delta": 0.0}
    first = float(ordered[0].get("v_dev_accuracy", 0.0))
    last = float(ordered[-1].get("v_dev_accuracy", 0.0))
    second = float(ordered[-2].get("v_dev_accuracy", 0.0))
    delta = last - first
    positive = bool(delta >= POSITIVE_SCALE_TREND_MIN_DELTA and last >= second)
    return {
        "positive": positive,
        "delta": delta,
        "smallest_n": int(ordered[0]["n_answers"]),
        "largest_n": int(ordered[-1]["n_answers"]),
        "smallest_acc": first,
        "largest_acc": last,
        "second_largest_acc": second,
        "min_delta": POSITIVE_SCALE_TREND_MIN_DELTA,
    }


def should_open_optional_16384(
    *, scale_rows: list[dict[str, Any]], wall_s: float
) -> dict[str, Any]:
    by_n = {int(r["n_answers"]): r for r in scale_rows}
    acc_8192 = by_n.get(8192)
    acc_2048 = by_n.get(2048)
    improving = False
    if acc_8192 is not None and acc_2048 is not None:
        improving = float(acc_8192.get("v_dev_accuracy", 0.0)) > float(
            acc_2048.get("v_dev_accuracy", 0.0)
        )
    wall_ok = float(wall_s) < 10_800.0
    open_it = bool(improving and wall_ok)
    return {
        "open": open_it,
        "improving": improving,
        "wall_ok": wall_ok,
        "wall_s": float(wall_s),
        "optional_scale": OPTIONAL_ANSWER_SCALE,
        "registered_before_outcomes": True,
    }


def classify_primary(
    *,
    hidden_carrier_ok: bool,
    leakage_or_contamination: bool,
    e_value_info_ok: bool,
    compiler_ran: bool,
    v_ok: bool,
    kv_ok: bool,
    compact_semantic_ok: bool | None,
    semantic_address_ok: bool | None,
    restore_ok: bool | None,
    census_ok: bool,
) -> str:
    if not hidden_carrier_ok or leakage_or_contamination:
        return CLASS_H
    if not e_value_info_ok:
        return CLASS_D
    if not compiler_ran:
        return CLASS_D
    winner = choose_winner(v_ok=v_ok, kv_ok=kv_ok)
    if winner is not None:
        if compact_semantic_ok is not True:
            return CLASS_E
        if semantic_address_ok is False:
            return CLASS_F
        if restore_ok is not True or not census_ok:
            return CLASS_G
        if winner == "V":
            return CLASS_A
        return CLASS_B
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
        "next": {
            CLASS_A: (
                "value-only shared compiler qualifies on a large token-ID "
                "universe. Do not train governance."
            ),
            CLASS_B: (
                "key context aids shared compilation on the large token-ID "
                "universe. Zero inherited bytes added. Do not train governance."
            ),
            CLASS_C: (
                "large-universe shared compilation to a nonce-qualifying M=1 "
                "token failed. Compact E.value remains held-out decodable. "
                "Do not immediately enlarge the reader."
            ),
            CLASS_D: (
                "canonical E.value does not retain answer identity on the "
                "broad token-ID universe under the sealed writer."
            ),
            CLASS_E: "compiler nonce passed but compact semantic DirectEOpt failed.",
            CLASS_F: "compact semantic single-slot passed but multi-slot failed.",
            CLASS_G: "hard POM reset or census failed; do not adopt.",
            CLASS_H: "leakage or invalid causal-control execution; invalid.",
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
    "WORK_PACKAGE",
    "classify_primary",
    "choose_winner",
    "compact_nonce_gate",
    "development_gate",
    "next_stage_for",
    "nonce_gate",
    "positive_scale_trend",
    "select_frozen_scale",
    "semantic_gate",
    "should_open_optional_16384",
    "steps_for_scale",
]
