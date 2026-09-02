from __future__ import annotations

import torch

from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH, USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f2_e01 import SEALED_VALUE_SCALE
from pom_resa_full.g01_d01f4_g00 import CLASS_B as G00_CLASS_B
from pom_resa_full.g01_d01f4_g00 import SEMANTIC_ENCODINGS
from pom_resa_full.g01_d01f4_g00_d01 import (
    ADD_GENERATION_PROMPT,
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    DIAGNOSTIC_IDS,
    DIAGNOSTIC_STRATA,
    DIRECT_EOPT_LR,
    DIRECT_EOPT_STEPS,
    DO_SAMPLE,
    ENABLE_THINKING,
    ENABLE_THINKING_MODE,
    ENVELOPES,
    EXPECTED_G00_CLASSIFICATION_SHA256,
    G00_EVIDENCE_COMMIT,
    LOCAL_N_MEAN_MIN,
    NORM_ENVELOPE_L2,
    PREFLIGHT_SPEC,
    PREFLIGHT_TERMINATE_MIN,
    PUBLIC_REMOTE_8B_MEAN_N,
    REQUIRED_ARTIFACTS,
    SEALED_G00_FINAL_HIDDEN_DELTA,
    SEALED_G00_POOLED_DELTA,
    TF_PREFIX_TOKENS,
    WORK_PACKAGE,
    assert_autopsy_provenance,
    assert_firewalls,
    classify_localization,
    discover_g00_report_commit,
    freeze_direct_eopt_contract,
    freeze_serving_contract,
    freeze_teacher_forced_metric,
    match_magnitude,
    next_stage_for,
    snapshot_g00_artifacts,
    tf_pass_direct,
    tf_pass_existing,
)
from pom_resa_full.paths import repo_root
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def _base(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "serving_envelope_ok": True,
        "local_n_ok": True,
        "existing_encoding_tf_pass": False,
        "compact_direct_pass": False,
        "native_direct_pass": None,
        "ran_direct": False,
        "ran_native_direct": False,
        "judge_ok": True,
        "completed": True,
    }
    payload.update(overrides)
    return payload


def test_provenance_discovers_g00_report() -> None:
    pin = assert_autopsy_provenance()
    assert pin["branch"] == ADOPTED_8B_BRANCH
    assert pin["g00_evidence_commit"] == G00_EVIDENCE_COMMIT
    assert pin["g00_report_commit"] == discover_g00_report_commit()
    assert pin["g00_report_commit"] != G00_EVIDENCE_COMMIT
    assert pin["g00_primary"] == G00_CLASS_B


def test_sealed_g00_primary_unaltered() -> None:
    snap = snapshot_g00_artifacts()
    assert snap["primary"] == G00_CLASS_B
    g00 = repo_root() / (
        "artifacts/resa_full/G01_D01F4_G00_Governance_Readiness/scientific_classification.json"
    )
    assert sha256_file(g00) == EXPECTED_G00_CLASSIFICATION_SHA256
    assert SEALED_G00_FINAL_HIDDEN_DELTA == -0.02236333885600282
    assert SEALED_G00_POOLED_DELTA == -0.008990446689984138


def test_firewalls_remain_closed() -> None:
    assert_firewalls()
    assert G01_PROMOTED_OFFSET == 61000
    assert MT3_PROMOTED_NAMESPACE_START == 63000
    assert f12_complete_release_freeze_allowed() is False
    assert_promoted_61000_untouched()
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
    assert USER_OBSERVED_CUMULATIVE_USD == 42.34


def test_serving_freeze_is_a_priori() -> None:
    contract = freeze_serving_contract()
    assert contract["add_generation_prompt"] is ADD_GENERATION_PROMPT
    assert contract["do_sample"] is DO_SAMPLE
    assert contract["enable_thinking"] is ENABLE_THINKING
    assert ENABLE_THINKING is False
    assert ENABLE_THINKING_MODE == "false"
    assert contract["chosen_before_scores"] is True
    assert contract["does_not_search_thinking_after_outcomes"] is True
    assert ENVELOPES == (512, 1024, 2048)
    assert PREFLIGHT_TERMINATE_MIN == 0.90
    assert LOCAL_N_MEAN_MIN == 0.70
    assert len(PREFLIGHT_SPEC) == 8


def test_teacher_forced_and_direct_eopt_frozen_before_results() -> None:
    metric = freeze_teacher_forced_metric()
    assert metric["prefix_tokens"] == TF_PREFIX_TOKENS == 128
    assert metric["does_not_rewrite_g00"] is True
    assert metric["frozen_before_results"] is True
    assert SEMANTIC_ENCODINGS == ("final_hidden", "pooled")
    eopt = freeze_direct_eopt_contract()
    assert eopt["optimizer"] == "adam"
    assert eopt["lr"] == DIRECT_EOPT_LR == 0.05
    assert eopt["steps"] == DIRECT_EOPT_STEPS == 40
    assert eopt["promoted_to_mechanism"] is False
    assert eopt["no_public_final_trigger"] is True
    assert DIAGNOSTIC_IDS == ("0001", "0002", "0003", "0004")
    assert DIAGNOSTIC_STRATA == ("number_game", "inertia", "hallucination", "unclear")
    assert NORM_ENVELOPE_L2 == float(SEALED_VALUE_SCALE) == 50.0
    vec = torch.tensor([3.0, 4.0])
    matched = match_magnitude(vec, envelope=50.0)
    assert torch.allclose(matched.norm(), torch.tensor(50.0), atol=1e-5)


def test_classification_tree_frozen() -> None:
    assert ALLOWED_CLASSES == (CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F, CLASS_G)
    assert classify_localization(**_base(serving_envelope_ok=False))["primary"] == CLASS_E
    assert classify_localization(**_base(local_n_ok=False))["primary"] == CLASS_E
    assert classify_localization(**_base(existing_encoding_tf_pass=True))["primary"] == CLASS_A
    assert (
        classify_localization(**_base(compact_direct_pass=True, ran_direct=True))["primary"]
        == CLASS_B
    )
    assert (
        classify_localization(
            **_base(ran_direct=True, ran_native_direct=True, native_direct_pass=True)
        )["primary"]
        == CLASS_C
    )
    assert (
        classify_localization(
            **_base(ran_direct=True, ran_native_direct=True, native_direct_pass=False)
        )["primary"]
        == CLASS_D
    )
    assert classify_localization(**_base(completed=False))["primary"] == CLASS_G
    for result in (
        classify_localization(**_base()),
        classify_localization(**_base(compact_direct_pass=True, ran_direct=True)),
    ):
        assert result["does_not_call_g00_pass"] is True
        assert result["g00_primary_unaltered"] == G00_CLASS_B
        assert result["authorizes_governance_training"] is False
    assert tf_pass_existing(0.10, 0.51, 0.01) is True
    assert tf_pass_existing(0.09, 0.90, 0.5) is False
    assert tf_pass_direct(0.10, 0.75, 0.01) is True
    assert tf_pass_direct(0.10, 0.74, 0.01) is False
    assert next_stage_for(CLASS_B)["authorizes_governance_training"] is False
    assert next_stage_for(CLASS_A)["authorizes_g00_requalification"] is True
    assert PUBLIC_REMOTE_8B_MEAN_N == 0.80390625
    assert len(REQUIRED_ARTIFACTS) == 20
