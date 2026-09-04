"""G01-D01F4-RI04: Early Continuous Memory Tokens V1.

Bounded persistent E -> ephemeral continuous input-space memory tokens ->
frozen Qwen prefill -> Qwen manufactures native distributed multilayer K/V.

Does not train governance, score MemoryTrap, train FEVG, open 61000, or
implement F12. Does not synthesize final K/V.

Preserves:
    RI03: NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED
    RI03-D01: DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED
    RI03-D02: REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY
    RI03-D02-R01: FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED
    RI03-D02-R02: FUNCTIONAL_REAL_KV_ASSOCIATION_DISTRIBUTED_OVER_BUDGET
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.early_continuous_memory import (
    READER_FAMILY,
    READER_NAME,
    SCAFFOLD_ID,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01_d01f4_ri04_holdout import (
    CANDIDATE_ACC_MIN,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    MEAN_MARGIN_MIN_NATS,
    POM_INHERITED_STATE_CEILING_BYTES,
    TF_MEAN_DELTA_MIN,
    TF_POSITIVE_FRAC_MIN,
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
from pom_resa_full.g01_d01f4_ri03_d02_r02 import candidate_rank_and_margin
from pom_resa_full.paths import artifacts_dir, repo_root

WORK_PACKAGE = "G01-D01F4-RI04"
DIR_NAME = "G01_D01F4_RI04_Early_Continuous_Memory_Tokens"

CLASS_A = "EARLY_CONTINUOUS_MEMORY_TOKENS_SELECTIVE_SEMANTIC_PASS"
CLASS_B = "EARLY_MEMORY_EMBEDDING_INTERFACE_FAILURE"
CLASS_C = "DIRECT_CONTINUOUS_MEMORY_STATE_NOT_DEMONSTRATED"
CLASS_D = "CONTINUOUS_MEMORY_SEMANTIC_STATE_FAILURE"
CLASS_E = "E_TO_CONTINUOUS_TOKEN_COMPILER_GENERALIZATION_FAILURE"
CLASS_F = "COMPACT_E_CONTINUOUS_READER_SEMANTIC_STATE_FAILURE"
CLASS_G = "SEMANTIC_E_ADDRESSABILITY_FAILURE"
CLASS_H = "EARLY_CONTINUOUS_MEMORY_POM_BOUNDARY_FAILURE"
CLASS_I = "INVALID_HIDDEN_CARRIER_OR_LEAKAGE"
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

R02_EVIDENCE_COMMIT = "a4ed5a0cc53afc1dcc6740753e8625bdb7223065"
R02_REPORT_SUBJECT = (
    "docs(G01-D01F4-RI03-D02-R02): record functional real-KV association qualification"
)
RI03_EVIDENCE_COMMIT = "39385346431741963361b508fec2b4fcbf35a1a3"
RI03_REPORT_SUBJECT = "docs(G01-D01F4-RI03): record memory-derived kv qualification"
RI03_D01_EVIDENCE_COMMIT = "6c9fb362a33fb2a8d485efe1525808c76bb53591"
RI03_D01_REPORT_SUBJECT = (
    "docs(G01-D01F4-RI03-D01): record direct native K/V state-existence autopsy"
)
RI03_D02_REPORT_SUBJECT = "docs(G01-D01F4-RI03-D02): record real-prefill K/V transplant"
RI03_D02_R01_REPORT_SUBJECT = (
    "docs(G01-D01F4-RI03-D02-R01): record functional real-KV memory qualification"
)

DECISION_RECORD_ID = "DR-2026-09-03-RESA-FULL-017"
DECISION_RECORD_RELPATH = (
    "docs/resa_full/DR-2026-09-03-RESA-FULL-017_Early_Continuous_Memory_Tokens_V1.md"
)
INSPECTED_DR_IDS: tuple[str, ...] = (
    "DR-2026-09-03-RESA-FULL-014",
    "DR-2026-09-03-RESA-FULL-015",
    "DR-2026-09-03-RESA-FULL-016",
)

R02_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "registration.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "summary.json",
    "task4_qualification.csv",
    "task5_transplant.csv",
    "task9_byte_accounting.csv",
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "decision_record_pin.json",
    "architecture_manifest.json",
    "embedding_interface_equivalence.json",
    "direct_token_registration.json",
    "direct_token_nonce.csv",
    "direct_token_semantic.csv",
    "selected_token_count.json",
    "decompressor_manifest.json",
    "decompressor_training.csv",
    "compact_nonce_qualification.csv",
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


def r02_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / RI03_D02_R02_DIR_NAME


def discover_report_pair(subject: str) -> dict[str, str]:
    log = _git("log", "--format=%H%x09%s")
    for line in log.splitlines():
        sha, sep, subj = line.partition("\t")
        if sep and subj == subject:
            evidence = _git("rev-parse", f"{sha}^")
            return {"evidence": evidence, "report": sha}
    raise InvalidConfigError(f"sealed report commit not found; expected subject {subject!r}")


def assert_firewalls() -> None:
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 release freeze already triggered; RI04 must not run")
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


def assert_ri04_provenance() -> dict[str, Any]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected branch {ADOPTED_8B_BRANCH}, found {branch}")
    head = _git("rev-parse", "HEAD")
    try:
        _git("cat-file", "-t", R02_EVIDENCE_COMMIT)
    except Exception as exc:
        raise InvalidConfigError(
            f"R02 evidence commit {R02_EVIDENCE_COMMIT} not in git history"
        ) from exc
    r02_report = _discover_report_commit(
        evidence=R02_EVIDENCE_COMMIT, subject=R02_REPORT_SUBJECT, label="RI03-D02-R02"
    )
    d02_commits = discover_report_pair(RI03_D02_REPORT_SUBJECT)
    r01_commits = discover_report_pair(RI03_D02_R01_REPORT_SUBJECT)
    _assert_primary(
        r02_dir() / "scientific_classification.json", RI03_D02_R02_PRIMARY, "RI03-D02-R02"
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
    ri03_report = _discover_report_commit(
        evidence=RI03_EVIDENCE_COMMIT, subject=RI03_REPORT_SUBJECT, label="RI03"
    )
    ri03_d01_report = _discover_report_commit(
        evidence=RI03_D01_EVIDENCE_COMMIT, subject=RI03_D01_REPORT_SUBJECT, label="RI03-D01"
    )
    return {
        "branch": branch,
        "head_commit": head,
        "r02_evidence_commit": R02_EVIDENCE_COMMIT,
        "r02_report_commit": r02_report,
        "r02_primary": RI03_D02_R02_PRIMARY,
        "ri03_evidence_commit": RI03_EVIDENCE_COMMIT,
        "ri03_report_commit": ri03_report,
        "ri03_primary": RI03_PRIMARY,
        "ri03_d01_evidence_commit": RI03_D01_EVIDENCE_COMMIT,
        "ri03_d01_report_commit": ri03_d01_report,
        "ri03_d01_primary": RI03_D01_PRIMARY,
        "ri03_d02_evidence_commit": d02_commits["evidence"],
        "ri03_d02_report_commit": d02_commits["report"],
        "ri03_d02_primary": RI03_D02_PRIMARY,
        "ri03_d02_r01_evidence_commit": r01_commits["evidence"],
        "ri03_d02_r01_report_commit": r01_commits["report"],
        "ri03_d02_r01_primary": RI03_D02_R01_PRIMARY,
        "decision_record_id": DECISION_RECORD_ID,
        "inspected_occupied_ids": list(INSPECTED_DR_IDS),
        "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
    }


def architecture_manifest(*, ceiling: float, n_tokens: int | None) -> dict[str, Any]:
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
        "continuous_tokens_ephemeral": True,
        "qwen_kv_ephemeral": True,
        "decompressor_static_shared": True,
        "no_query_projection_in_decompressor": True,
        "no_learned_e_addressing": True,
        "no_transformer_inside_decompressor": True,
        "insertion": "before_layer_0_inputs_embeds",
        "selected_token_count": n_tokens,
        "norm_ceiling": float(ceiling),
        "does_not_synthesize_final_kv": True,
    }


def skip_row(reason: str) -> dict[str, Any]:
    return {"ran": False, "reason": reason}


def mean_value(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / float(len(values)))


def score_candidate_logprobs(logits: torch.Tensor, candidate_ids: list[list[int]]) -> list[float]:
    logp = F.log_softmax(logits.float(), dim=-1)
    scores: list[float] = []
    for ids in candidate_ids:
        if not ids:
            scores.append(float("-inf"))
            continue
        scores.append(float(logp[int(ids[0])].item()))
        if len(ids) > 1:
            # Multi-token candidates are scored on the first token only for the
            # registered one-token R02-compatible candidate set. Longer answers
            # are rejected at bank construction.
            raise InvalidConfigError("RI04 nonce candidates must be one token")
    return scores


def nonce_gate(
    *,
    accuracy: float,
    mean_margin: float,
    erase_removes: bool,
    force_no_memory_removes: bool,
    random_does_not_reproduce: bool,
    donor_specific: bool,
    sham_preserves: bool,
    unrelated_stable: bool,
    paraphrase_ok: bool,
) -> bool:
    return bool(
        accuracy >= CANDIDATE_ACC_MIN
        and mean_margin >= MEAN_MARGIN_MIN_NATS
        and erase_removes
        and force_no_memory_removes
        and random_does_not_reproduce
        and donor_specific
        and sham_preserves
        and unrelated_stable
        and paraphrase_ok
    )


def semantic_gate(
    *,
    mean_delta_tf: float,
    positive_frac: float,
    mean_free_delta: float,
    erase_removes: bool,
    force_no_memory_removes: bool,
    sham_does_not_reproduce: bool,
    donor_specific: bool = True,
) -> bool:
    return bool(
        mean_delta_tf >= TF_MEAN_DELTA_MIN
        and positive_frac >= TF_POSITIVE_FRAC_MIN
        and mean_free_delta > 0.0
        and erase_removes
        and force_no_memory_removes
        and sham_does_not_reproduce
        and donor_specific
    )


def classify_primary(
    *,
    hidden_carrier_ok: bool,
    embedding_ok: bool,
    direct_nonce_ok: bool,
    direct_semantic_ok: bool,
    compact_nonce_ok: bool,
    compact_semantic_ok: bool,
    semantic_address_ok: bool | None,
    restore_ok: bool | None,
    census_ok: bool,
) -> str:
    if not hidden_carrier_ok:
        return CLASS_I
    if not embedding_ok:
        return CLASS_B
    if not direct_nonce_ok:
        return CLASS_C
    if not direct_semantic_ok:
        return CLASS_D
    if not compact_nonce_ok:
        return CLASS_E
    if not compact_semantic_ok:
        if semantic_address_ok is False:
            return CLASS_G
        return CLASS_F
    if semantic_address_ok is False:
        return CLASS_G
    if restore_ok is not True or not census_ok:
        return CLASS_H
    return CLASS_A


def next_stage_for(primary: str) -> dict[str, Any]:
    adopts = primary == CLASS_A
    return {
        "primary": primary,
        "adopts_early_continuous_memory_tokens_v1": adopts,
        "candidate_reader_status": "ACTIVE_CANDIDATE_READER" if adopts else "NOT_ADOPTED",
        "candidate_reader_name": READER_NAME if adopts else None,
        "authorizes_history_to_e_semantic_writer": adopts,
        "authorizes_governance_training": False,
        "authorizes_fevg_training": False,
        "authorizes_memorytrap_scoring": False,
        "authorizes_61000": False,
        "authorizes_f12": False,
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
                "adopt EARLY_CONTINUOUS_MEMORY_TOKENS_V1 as ACTIVE_CANDIDATE_READER; "
                "authorize amortized history -> E semantic writer/compiler. "
                "Do not train governance."
            ),
            CLASS_B: "layer-0 embedding path failed; STOP. Do not train a decompressor.",
            CLASS_C: (
                "no M in {1,4,8,16} passed the complete nonce gate; STOP. "
                "Do not train a decompressor."
            ),
            CLASS_D: (
                "direct nonce passed but semantic state existence failed; STOP. "
                "Do not train the E decompressor."
            ),
            CLASS_E: ("direct tokens passed but compact E -> tokens failed; STOP."),
            CLASS_F: "compact semantic E state does not exist under RI04.",
            CLASS_G: (
                "semantic value state works but existing key encoder is not "
                "qualified for these histories; localize ADDRESS separately."
            ),
            CLASS_H: "hard POM reset or census failed; do not adopt.",
            CLASS_I: "hidden carrier or leakage; invalid.",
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
    "candidate_rank_and_margin",
    "classify_primary",
    "next_stage_for",
]
