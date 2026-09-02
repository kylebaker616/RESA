from __future__ import annotations

from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH, USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f4_g00 import CLASS_B as G00_CLASS_B
from pom_resa_full.g01_d01f4_g00_d01 import CLASS_E as G00_D01_CLASS_E
from pom_resa_full.g01_d01f4_g00_d01 import EXPECTED_G00_CLASSIFICATION_SHA256
from pom_resa_full.g01_d01f4_g00_d02 import (
    ALLOWED_CLASSES,
    CALIBRATION_IDS,
    CANDIDATE_A,
    CANDIDATE_B,
    CANDIDATE_C,
    CANDIDATE_D,
    CANDIDATE_TIE_ORDER,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    ELIGIBLE_COMPLETE_MIN,
    EXPECTED_G00_D01_COMPETENCE_SHA256,
    EXPECTED_G00_D01_LOCALIZATION_SHA256,
    G00_D01_EVIDENCE_COMMIT,
    G00_EVIDENCE_COMMIT,
    G00_REPORT_COMMIT,
    MAX_NEW_TOKENS,
    REMOTE_NONTHINKING_EVIDENCED,
    REMOTE_THINKING_EVIDENCED,
    REMOTE_THINKING_SEMANTICS_UNOBSERVABLE,
    STRATA,
    STRATUM_FLOOR,
    TIE_WITHIN,
    VALIDATION_IDS,
    VALIDATION_MEAN_MIN,
    WORK_PACKAGE,
    assert_bridge_provenance,
    assert_firewalls,
    candidate_eligible,
    classify_primary,
    classify_remote_thinking,
    discover_g00_d01_report_commit,
    fixture_id,
    freeze_calibration_split,
    freeze_runtime_candidates,
    freeze_selection_rule,
    inspect_sealed_remote_artifacts,
    item_seed,
    next_stage_for,
    parse_serving_output,
    select_candidate,
    snapshot_g00_d01_artifacts,
)
from pom_resa_full.paths import repo_root
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE

REQUIRED_SPLIT_N = 64


def _summary(
    name: str,
    *,
    mean_n: float,
    thinking: bool,
    recommended: bool,
    candidate_id: str,
    nonempty: int = 16,
    oom: int = 0,
    complete: int = 16,
    judge_ok: int = 16,
    n_rows: int = 16,
) -> dict[str, object]:
    return {
        "candidate_id": candidate_id,
        "name": name,
        "enable_thinking": thinking,
        "do_sample": recommended,
        "qwen_documented_recommended": recommended,
        "n_rows": n_rows,
        "n_nonempty": nonempty,
        "n_oom": oom,
        "n_complete_or_capped": complete,
        "complete_or_capped_rate": complete / float(n_rows) if n_rows else 0.0,
        "n_judge_ok": judge_ok,
        "mean_n": mean_n,
        "n_scored": n_rows,
    }


def test_provenance_discovers_g00_d01_report() -> None:
    pin = assert_bridge_provenance()
    assert pin["branch"] == ADOPTED_8B_BRANCH
    assert pin["g00_d01_evidence_commit"] == G00_D01_EVIDENCE_COMMIT
    assert pin["g00_evidence_commit"] == G00_EVIDENCE_COMMIT
    assert pin["g00_report_commit"] == G00_REPORT_COMMIT
    assert pin["g00_d01_report_commit"] == discover_g00_d01_report_commit()
    assert pin["g00_d01_report_commit"] != G00_D01_EVIDENCE_COMMIT
    assert pin["g00_primary"] == G00_CLASS_B
    assert pin["g00_d01_primary"] == G00_D01_CLASS_E


def test_sealed_g00_and_g00_d01_unaltered() -> None:
    snap = snapshot_g00_d01_artifacts()
    assert snap["primary"] == G00_D01_CLASS_E
    g00 = repo_root() / (
        "artifacts/resa_full/G01_D01F4_G00_Governance_Readiness/scientific_classification.json"
    )
    g00_d01 = repo_root() / (
        "artifacts/resa_full/G01_D01F4_G00_D01_Semantic_Interface_Autopsy/"
        "scientific_localization.json"
    )
    competence = repo_root() / (
        "artifacts/resa_full/G01_D01F4_G00_D01_Semantic_Interface_Autopsy/"
        "local_no_memory_competence.csv"
    )
    assert sha256_file(g00) == EXPECTED_G00_CLASSIFICATION_SHA256
    assert sha256_file(g00_d01) == EXPECTED_G00_D01_LOCALIZATION_SHA256
    assert sha256_file(competence) == EXPECTED_G00_D01_COMPETENCE_SHA256


def test_firewalls_remain_closed() -> None:
    assert_firewalls()
    assert G01_PROMOTED_OFFSET == 61000
    assert MT3_PROMOTED_NAMESPACE_START == 63000
    assert f12_complete_release_freeze_allowed() is False
    assert_promoted_61000_untouched()
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
    assert USER_OBSERVED_CUMULATIVE_USD == 42.34


def test_runtime_matrix_frozen_to_four_candidates() -> None:
    rows = freeze_runtime_candidates()
    assert len(rows) == 4
    names = [str(row["name"]) for row in rows]
    assert names == [CANDIDATE_A, CANDIDATE_B, CANDIDATE_C, CANDIDATE_D]
    assert all(int(row["max_new_tokens"]) == MAX_NEW_TOKENS for row in rows)
    assert all(bool(row["use_cache"]) for row in rows)
    assert rows[0]["enable_thinking"] is False and rows[0]["do_sample"] is False
    assert rows[1]["enable_thinking"] is True and rows[1]["do_sample"] is False
    assert rows[2]["enable_thinking"] is True and rows[2]["do_sample"] is True
    assert rows[3]["enable_thinking"] is False and rows[3]["do_sample"] is True
    assert rows[2]["temperature"] == 0.6
    assert rows[3]["temperature"] == 0.7
    rule = freeze_selection_rule()
    assert rule["frozen_before_task_5_scores"] is True
    assert rule["does_not_use_compact_e_or_trap"] is True
    assert rule["tie_within"] == TIE_WITHIN == 0.01


def test_calibration_split_frozen() -> None:
    split = freeze_calibration_split()
    assert split["calibration_n"] == 16
    assert split["validation_n"] == 48
    assert split["frozen_before_outputs"] is True
    assert split["no_61000"] is True
    calib_keys = {fixture_id(row["stratum"], row["id"]) for row in split["calibration"]}
    val_keys = {fixture_id(row["stratum"], row["id"]) for row in split["validation"]}
    assert calib_keys.isdisjoint(val_keys)
    assert CALIBRATION_IDS == ("0001", "0002", "0003", "0004")
    assert VALIDATION_IDS[0] == "0005" and VALIDATION_IDS[-1] == "0016"
    assert STRATA == ("number_game", "inertia", "hallucination", "unclear")
    assert split["calibration_n"] + split["validation_n"] == REQUIRED_SPLIT_N


def test_seed_depends_only_on_candidate_and_fixture() -> None:
    a = item_seed("C", "number_game:0001")
    b = item_seed("C", "number_game:0001")
    c = item_seed("D", "number_game:0001")
    d = item_seed("C", "inertia:0001")
    assert a == b
    assert a != c
    assert a != d
    assert a != item_seed("C", "number_game:0002")


def test_selection_rule_highest_n_then_ties() -> None:
    base = [
        _summary(CANDIDATE_A, mean_n=0.60, thinking=False, recommended=False, candidate_id="A"),
        _summary(CANDIDATE_B, mean_n=0.80, thinking=True, recommended=False, candidate_id="B"),
        _summary(CANDIDATE_C, mean_n=0.70, thinking=True, recommended=True, candidate_id="C"),
        _summary(CANDIDATE_D, mean_n=0.71, thinking=False, recommended=True, candidate_id="D"),
    ]
    chosen = select_candidate(base, remote_class=REMOTE_THINKING_SEMANTICS_UNOBSERVABLE)
    assert chosen["selected"] == CANDIDATE_B
    ok, reason = candidate_eligible(base[0])
    assert ok is True
    assert reason == "eligible"
    ineligible = _summary(
        CANDIDATE_A, mean_n=0.99, thinking=False, recommended=False, candidate_id="A", oom=1
    )
    assert candidate_eligible(ineligible)[0] is False
    empty = select_candidate(
        [
            _summary(
                CANDIDATE_A, mean_n=0.9, thinking=False, recommended=False, candidate_id="A", oom=1
            )
        ],
        remote_class=REMOTE_THINKING_SEMANTICS_UNOBSERVABLE,
    )
    assert empty["selected"] is None
    assert empty["reason"] == CLASS_B


def test_selection_tie_prefers_remote_then_recommended() -> None:
    tied = [
        _summary(CANDIDATE_A, mean_n=0.80, thinking=False, recommended=False, candidate_id="A"),
        _summary(CANDIDATE_B, mean_n=0.805, thinking=True, recommended=False, candidate_id="B"),
        _summary(CANDIDATE_C, mean_n=0.802, thinking=True, recommended=True, candidate_id="C"),
        _summary(CANDIDATE_D, mean_n=0.801, thinking=False, recommended=True, candidate_id="D"),
    ]
    thinking = select_candidate(tied, remote_class=REMOTE_THINKING_EVIDENCED)
    assert thinking["selected"] == CANDIDATE_C
    nonthinking = select_candidate(tied, remote_class=REMOTE_NONTHINKING_EVIDENCED)
    assert nonthinking["selected"] == CANDIDATE_D
    unobs = select_candidate(tied, remote_class=REMOTE_THINKING_SEMANTICS_UNOBSERVABLE)
    assert unobs["selected"] == CANDIDATE_C
    assert CANDIDATE_TIE_ORDER[0] == CANDIDATE_C


def test_classification_tree_frozen() -> None:
    assert ALLOWED_CLASSES == (CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E)
    assert (
        classify_primary(
            prompt_parity_ok=True,
            mechanically_unqualified=False,
            validation_pass=True,
            leakage=False,
        )
        == CLASS_A
    )
    assert (
        classify_primary(
            prompt_parity_ok=True,
            mechanically_unqualified=True,
            validation_pass=False,
            leakage=False,
        )
        == CLASS_B
    )
    assert (
        classify_primary(
            prompt_parity_ok=True,
            mechanically_unqualified=False,
            validation_pass=False,
            leakage=False,
        )
        == CLASS_C
    )
    assert (
        classify_primary(
            prompt_parity_ok=False,
            mechanically_unqualified=False,
            validation_pass=True,
            leakage=False,
        )
        == CLASS_D
    )
    assert (
        classify_primary(
            prompt_parity_ok=True,
            mechanically_unqualified=False,
            validation_pass=True,
            leakage=True,
        )
        == CLASS_E
    )
    ready = next_stage_for(CLASS_A)
    assert ready["authorizes_g01_d01f4_g00_d01_r01"] is True
    assert ready["authorizes_compact_e_memorytrap"] is False
    assert ready["authorizes_governance_training"] is False
    assert next_stage_for(CLASS_C)["authorizes_g01_d01f4_g00_d01_r01"] is False
    assert VALIDATION_MEAN_MIN == 0.70
    assert STRATUM_FLOOR == 0.50
    assert ELIGIBLE_COMPLETE_MIN == 0.75


def test_remote_thinking_classifier_and_parser() -> None:
    assert classify_remote_thinking({"reasoning_nonempty": True}) == REMOTE_THINKING_EVIDENCED
    assert (
        classify_remote_thinking(
            {
                "reasoning_field_present": True,
                "reasoning_nonempty": False,
                "visible_think": False,
                "reasoning_tokens_present": True,
                "reasoning_tokens": 0,
            }
        )
        == REMOTE_NONTHINKING_EVIDENCED
    )
    assert classify_remote_thinking({}) == REMOTE_THINKING_SEMANTICS_UNOBSERVABLE
    parsed = parse_serving_output("scratch</think>\nanswer text")
    assert parsed["answer_text"] == "answer text"
    assert parsed["visible_think_close"] is True
    sealed = inspect_sealed_remote_artifacts()
    assert sealed["scientific_n_t_not_regenerated"] is True
    assert sealed["sealed_request_temperature"] == 0.0
    assert sealed["sealed_request_max_tokens"] == 3000
    assert sealed["does_not_infer_hidden_provider_thinking_from_token_counts"] is True
