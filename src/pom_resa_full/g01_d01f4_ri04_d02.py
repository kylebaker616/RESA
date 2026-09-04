"""G01-D01F4-RI04-D02: Compact-E value decodability and shared compiler scaling.

Canonical payload targets. Does not rewrite RI04 or RI04-D01.

Preserves:
    RI04-D01: ORACLE_CONTINUOUS_STATE_NONIDENTIFIABLE
    RI04: E_TO_CONTINUOUS_TOKEN_COMPILER_GENERALIZATION_FAILURE

Does not train the history->E writer, governance, or FEVG.
Does not score MemoryTrap. Does not open 61000. Does not implement F12.
Does not redesign the reader. Does not increase M beyond 1.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from pom_resa_full.backbone.early_continuous_memory import (
    COMPILER_INPUT_DIMS,
    READER_FAMILY,
    READER_NAME,
    SCAFFOLD_ID,
)
from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_HIDDEN
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01_d01f4_ri04_d02_holdout import (
    CANDIDATE_ACC_MIN,
    DECODE_EVAL_ANSWERS_MIN,
    DECODE_SUBSTANTIAL_COSINE_MIN,
    DECODE_SUBSTANTIAL_NN_MIN,
    DECODE_SUBSTANTIAL_TOP1_MIN,
    DECODE_SUBSTANTIAL_TOP8_MIN,
    DECODE_TRAIN_ANSWERS_MIN,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    MAX_TRAIN_ANSWERS,
    MEAN_MARGIN_MIN_NATS,
    POM_INHERITED_STATE_CEILING_BYTES,
    PROBE_HIDDEN,
    REGISTERED_ANSWER_SCALES,
    SELECTED_M,
    SLOT_SELECTION_MIN,
    UNIQUE_CUES_PER_ANSWER,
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
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.schema import G01_8B_E_DIM

WORK_PACKAGE = "G01-D01F4-RI04-D02"
DIR_NAME = "G01_D01F4_RI04_D02_Compact_E_Value_Decodability_and_Compiler_Scaling"

CLASS_A = "VALUE_ONLY_CONTINUOUS_COMPILER_PASS"
CLASS_B = "KEY_VALUE_CONTINUOUS_COMPILER_PASS"
CLASS_C = "E_VALUE_DECODABLE_COMPILER_GENERALIZATION_FAILURE"
CLASS_D = "COMPACT_E_VALUE_INFORMATION_NOT_QUALIFIED"
CLASS_E = "COMPACT_E_CONTINUOUS_SEMANTIC_STATE_FAILURE"
CLASS_F = "CONTINUOUS_READER_MULTI_SLOT_FAILURE"
CLASS_G = "CONTINUOUS_READER_POM_BOUNDARY_FAILURE"
CLASS_H = "INVALID_LEAKAGE_OR_DATA_CONTAMINATION"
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

RI04_D01_EVIDENCE_COMMIT = "2ca1532635dbdf6ec2cc688b808e3b0802817561"
RI04_D01_REPORT_SUBJECT = (
    "docs(G01-D01F4-RI04-D01): record continuous memory token compiler autopsy"
)
RI04_EVIDENCE_COMMIT = "fa8dd7bb5d52a80b4defe4d9ce85a87ecd5b942c"

DECISION_RECORD_ID = "DR-2026-09-03-RESA-FULL-019"
DECISION_RECORD_RELPATH = (
    "docs/resa_full/DR-2026-09-03-RESA-FULL-019_"
    "Compact_E_Value_Decodability_and_Shared_Compiler_Scaling.md"
)
INSPECTED_DR_IDS: tuple[str, ...] = (
    "DR-2026-09-03-RESA-FULL-014",
    "DR-2026-09-03-RESA-FULL-015",
    "DR-2026-09-03-RESA-FULL-016",
    "DR-2026-09-03-RESA-FULL-017",
    "DR-2026-09-03-RESA-FULL-018",
)

ENTRY_COMPACT_E_INFORMATION_SUFFICIENCY = "UNRESOLVED"

RI04_D01_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "registration.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "summary.json",
    "compiler_arm_gates.json",
    "compiler_training_census.json",
    "task6_learnability.json",
    "state_census.json",
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "decision_record_pin.json",
    "architecture_manifest.json",
    "interpretation_corrections.json",
    "answer_embedding_positive_control.json",
    "answer_embedding_nonce.csv",
    "e_value_decodability.json",
    "e_value_decodability.csv",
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


def ri04_d01_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / RI04_D01_DIR_NAME


def assert_firewalls() -> None:
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 release freeze already triggered; RI04-D02 must not run")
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


def assert_ri04_d02_provenance() -> dict[str, Any]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected branch {ADOPTED_8B_BRANCH}, found {branch}")
    head = _git("rev-parse", "HEAD")
    try:
        _git("cat-file", "-t", RI04_D01_EVIDENCE_COMMIT)
    except Exception as exc:
        raise InvalidConfigError(
            f"RI04-D01 evidence commit {RI04_D01_EVIDENCE_COMMIT} not in git history"
        ) from exc
    ri04_d01_report = _discover_report_commit(
        evidence=RI04_D01_EVIDENCE_COMMIT,
        subject=RI04_D01_REPORT_SUBJECT,
        label="RI04-D01",
    )
    _assert_primary(ri04_d01_dir() / "scientific_classification.json", RI04_D01_PRIMARY, "RI04-D01")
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
        (ri04_d01_dir() / "scientific_classification.json").read_text(encoding="utf-8")
    )
    if str(sealed.get("primary")) != RI04_D01_PRIMARY:
        raise InvalidConfigError("RI04-D01 primary classification drifted")
    if sealed.get("v_ok") is True or sealed.get("kv_ok") is True:
        raise InvalidConfigError("RI04-D01 compiler-failure finding drifted")
    return {
        "branch": branch,
        "head_commit": head,
        "ri04_d01_evidence_commit": RI04_D01_EVIDENCE_COMMIT,
        "ri04_d01_report_commit": ri04_d01_report,
        "ri04_d01_primary": RI04_D01_PRIMARY,
        "ri04_evidence_commit": RI04_EVIDENCE_COMMIT,
        "ri04_primary": RI04_PRIMARY,
        "ri03_primary": RI03_PRIMARY,
        "ri03_d01_primary": RI03_D01_PRIMARY,
        "ri03_d02_primary": RI03_D02_PRIMARY,
        "ri03_d02_r01_primary": RI03_D02_R01_PRIMARY,
        "ri03_d02_r02_primary": RI03_D02_R02_PRIMARY,
        "oracle_nonidentifiable_preserved": True,
        "decision_record_id": DECISION_RECORD_ID,
        "inspected_occupied_ids": list(INSPECTED_DR_IDS),
        "entry_compact_e_information_sufficiency": ENTRY_COMPACT_E_INFORMATION_SUFFICIENCY,
        "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
    }


def interpretation_corrections() -> dict[str, Any]:
    return {
        "recorded_before_outputs": True,
        "oracle_nonidentifiability_demonstrated": True,
        "oracle_nonidentifiability_does_not_explain_shared_compiler_failure": True,
        "d01_compiler_objective_was_behavioral_nll": True,
        "per_binding_nonlinear_upper_bound_does_not_establish_compact_e_sufficiency": True,
        "per_binding_parameters_can_memorize_independently_of_input": True,
        "compact_e_information_sufficiency_at_entry": ENTRY_COMPACT_E_INFORMATION_SUFFICIENCY,
        "historical_ri04_d01_class_preserved": RI04_D01_PRIMARY,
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
        "diagnostic_e_value_decoders_not_part_of_resa": True,
        "no_query_projection_in_compiler": True,
        "no_learned_e_addressing": True,
        "selected_token_count": SELECTED_M,
        "compiler_arms": ["V", "KV"],
        "compiler_input_dims": {"V": COMPILER_INPUT_DIMS["V"], "KV": COMPILER_INPUT_DIMS["KV"]},
        "compiler_architecture": "Linear(in,4096)->SiLU->Linear(4096,4096)->RMSNorm->bound_row_l2",
        "exact_d01_family": True,
        "compiler_not_enlarged": True,
        "k_only_not_repeated": True,
        "norm_ceiling": float(ceiling),
        "does_not_synthesize_final_kv": True,
        "does_not_rewrite_ri04": True,
        "does_not_rewrite_ri04_d01": True,
    }


def skip_row(reason: str) -> dict[str, Any]:
    return {"ran": False, "reason": reason}


def mean_value(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / float(len(values)))


def decode_split_sizes(n_available: int) -> dict[str, Any]:
    """Largest disjoint TASK 2 train/eval split the eligible pool permits.

    Registered targets are 4096 train and >=512 eval when the tokenizer
    firewall yields at least 4608 unused eligible answers. Otherwise the
    split is tokenizer-capped: both sides nonempty whenever n_available>=2,
    with eval = min(512, max(1, n_available // 5)).
    """
    target_train = DECODE_TRAIN_ANSWERS_MIN
    target_eval = DECODE_EVAL_ANSWERS_MIN
    n = max(0, int(n_available))
    if n >= target_train + target_eval:
        return {
            "n_train": target_train,
            "n_eval": n - target_train,
            "tokenizer_capped": False,
        }
    if n < 2:
        return {"n_train": 0, "n_eval": n, "tokenizer_capped": True}
    n_eval = max(1, min(target_eval, n // 5))
    n_train = n - n_eval
    if n_train < 1:
        n_train = 1
        n_eval = n - 1
    return {
        "n_train": n_train,
        "n_eval": n_eval,
        "tokenizer_capped": True,
    }


def compiler_scale_plan(
    *,
    n_leftover_answers: int,
    n_leftover_cues: int,
    n_hold_dev_answers: int,
    n_hold_dev_cues: int,
) -> dict[str, Any]:
    """Largest registered nested scales that leave development-eval surfaces free.

    The train universe is capped at the largest registered scale that fits after
    holding `n_hold_dev_answers` disjoint answers for development nonce banks.
    """
    n_budget = min(
        MAX_TRAIN_ANSWERS,
        max(0, int(n_leftover_answers) - int(n_hold_dev_answers)),
    )
    while n_budget > 0:
        need = UNIQUE_CUES_PER_ANSWER * n_budget + (n_budget + 1) // 2
        if need + int(n_hold_dev_cues) <= int(n_leftover_cues):
            break
        n_budget //= 2
    scales = [s for s in REGISTERED_ANSWER_SCALES if s <= n_budget]
    return {
        "n_budget": n_budget,
        "n_train": int(scales[-1]) if scales else 0,
        "scales": scales,
    }


def decode_substantial(
    *,
    top1: float,
    top8: float,
    nn_identity: float,
    mean_cosine: float,
) -> bool:
    return bool(
        top1 >= DECODE_SUBSTANTIAL_TOP1_MIN
        or top8 >= DECODE_SUBSTANTIAL_TOP8_MIN
        or nn_identity >= DECODE_SUBSTANTIAL_NN_MIN
        or mean_cosine >= DECODE_SUBSTANTIAL_COSINE_MIN
    )


def compact_nonce_gate(
    *,
    slot_selection: float,
    accuracy: float,
    mean_margin: float,
    paraphrase_acc: float,
    transfer_acc: float,
    donor_follows: bool,
    erase_removes: bool,
    force_no_memory_removes: bool,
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
        and transfer_acc >= CANDIDATE_ACC_MIN
        and donor_follows
        and erase_removes
        and force_no_memory_removes
        and random_does_not_reproduce
        and sham_stable
        and perm_invariant
        and unrelated_stable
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
        chosen = max(
            scale_rows,
            key=lambda r: (float(r.get("v_dev_accuracy", 0.0)), int(r["n_answers"])),
        )
        rule = "highest_v_development_accuracy_ties_larger"
    return {
        "n_answers": int(chosen["n_answers"]),
        "rule": rule,
        "v_dev_gate": bool(chosen.get("v_dev_gate")),
        "v_dev_accuracy": float(chosen.get("v_dev_accuracy", 0.0)),
        "train_kv": not bool(chosen.get("v_dev_gate")),
    }


def classify_primary(
    *,
    hidden_carrier_ok: bool,
    leakage_or_contamination: bool,
    task1_pass: bool,
    task2_substantial: bool,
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
    if task2_substantial:
        return CLASS_C
    _ = task1_pass
    return CLASS_D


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
        "diagnostic_decoders_not_part_of_resa": True,
        "direct_tokens_not_canonical_state": True,
        "next": {
            CLASS_A: (
                "compact E.value is sufficient for nonce content; previous "
                "failures were compiler/data/generalization failures. "
                "Do not train governance."
            ),
            CLASS_B: (
                "key context aids shared compilation; adopt E.key+E.value as "
                "static compiler input. Zero inherited bytes added. "
                "Do not train governance."
            ),
            CLASS_C: (
                "E.value is held-out decodable but shared compilation to a "
                "behaviorally usable continuous token failed. Do not immediately "
                "enlarge the reader."
            ),
            CLASS_D: (
                "compact-E information sufficiency remains a real blocker and "
                "must be revisited before more compiler scaling."
            ),
            CLASS_E: "compiler nonce passed but compact semantic DirectEOpt failed.",
            CLASS_F: "compact semantic single-slot passed but multi-slot failed.",
            CLASS_G: "hard POM reset or census failed; do not adopt.",
            CLASS_H: "leakage or train/test contamination; invalid.",
        }[primary],
    }


class SmallNonlinearEValueProbe(nn.Module):
    """Diagnostic only. Not part of RESA. E.value[1024] -> input embedding[4096]."""

    def __init__(self, *, e_dim: int = G01_8B_E_DIM, hidden: int = PROBE_HIDDEN) -> None:
        super().__init__()
        self.e_dim = int(e_dim)
        self.hidden = int(hidden)
        self.out_dim = int(QWEN3_8B_HIDDEN)
        self.fc1 = nn.Linear(self.e_dim, self.hidden, bias=False)
        self.fc2 = nn.Linear(self.hidden, self.out_dim, bias=False)
        self.activation = nn.SiLU()

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def forward(self, e_value: torch.Tensor) -> torch.Tensor:
        if e_value.ndim == 1:
            x = e_value.unsqueeze(0)
            squeeze = True
        else:
            x = e_value
            squeeze = False
        out = self.fc2(self.activation(self.fc1(x.float())))
        if squeeze:
            return cast(torch.Tensor, out[0])
        return cast(torch.Tensor, out)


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
    "SmallNonlinearEValueProbe",
    "classify_primary",
    "choose_winner",
    "compact_nonce_gate",
    "decode_substantial",
    "next_stage_for",
    "nonce_gate",
    "select_frozen_scale",
    "semantic_gate",
]
