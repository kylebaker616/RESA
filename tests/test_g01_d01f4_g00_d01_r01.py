from __future__ import annotations

from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH, USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f2_e01 import SEALED_VALUE_SCALE
from pom_resa_full.g01_d01f4_g00 import CLASS_B as G00_CLASS_B
from pom_resa_full.g01_d01f4_g00 import SEMANTIC_ENCODINGS
from pom_resa_full.g01_d01f4_g00_d01 import CLASS_E as G00_D01_CLASS_E
from pom_resa_full.g01_d01f4_g00_d01 import (
    DIAGNOSTIC_IDS,
    DIAGNOSTIC_STRATA,
    DIRECT_EOPT_LR,
    DIRECT_EOPT_STEPS,
    EXPECTED_G00_CLASSIFICATION_SHA256,
    freeze_direct_eopt_contract,
    freeze_teacher_forced_metric,
    tf_pass_direct,
    tf_pass_existing,
)
from pom_resa_full.g01_d01f4_g00_d01_r01 import (
    ADD_GENERATION_PROMPT,
    ADDRESSABILITY_RANK1_MIN,
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    DO_SAMPLE,
    ENABLE_THINKING,
    EXPECTED_G00_D02_CLASSIFICATION_SHA256,
    G00_D01_EVIDENCE_COMMIT,
    G00_D02_EVIDENCE_COMMIT,
    G00_EVIDENCE_COMMIT,
    MAX_NEW_TOKENS,
    MIN_P,
    QUALIFIED_MEAN_N,
    QUALIFIED_RUNTIME_NAME,
    REGISTERED_REPLICATE_ID,
    REQUIRED_ARTIFACTS,
    TEMPERATURE,
    TOP_K,
    TOP_P,
    WORK_PACKAGE,
    assert_firewalls,
    assert_r01_provenance,
    classify_primary,
    discover_g00_d02_report_commit,
    fixture_id,
    freeze_serving_runtime_pin,
    generation_seed,
    next_stage_for,
    pair_fixture_id,
    snapshot_g00_d02_artifacts,
)
from pom_resa_full.g01_d01f4_g00_d02 import CLASS_A as G00_D02_CLASS_A
from pom_resa_full.g01_d01f4_g00_d02 import (
    EXPECTED_G00_D01_COMPETENCE_SHA256,
    EXPECTED_G00_D01_LOCALIZATION_SHA256,
    parse_serving_output,
)
from pom_resa_full.paths import repo_root
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def _base(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "existing_encoding_tf_pass": False,
        "compact_single_pass": False,
        "compact_multi_pass": False,
        "addressability_fail": False,
        "native_direct_pass": None,
        "ran_direct": False,
        "ran_native_direct": False,
        "hidden_carrier_ok": True,
        "restore_ok": None,
        "completed": True,
    }
    payload.update(overrides)
    return payload


def test_provenance_discovers_g00_d02_report() -> None:
    pin = assert_r01_provenance()
    assert pin["branch"] == ADOPTED_8B_BRANCH
    assert pin["g00_evidence_commit"] == G00_EVIDENCE_COMMIT
    assert pin["g00_d01_evidence_commit"] == G00_D01_EVIDENCE_COMMIT
    assert pin["g00_d02_evidence_commit"] == G00_D02_EVIDENCE_COMMIT
    assert pin["g00_d02_report_commit"] == discover_g00_d02_report_commit()
    assert pin["g00_d02_report_commit"] != G00_D02_EVIDENCE_COMMIT
    assert pin["g00_primary"] == G00_CLASS_B
    assert pin["g00_d01_primary"] == G00_D01_CLASS_E
    assert pin["g00_d02_primary"] == G00_D02_CLASS_A


def test_sealed_priors_unaltered() -> None:
    snap = snapshot_g00_d02_artifacts()
    assert snap["primary"] == G00_D02_CLASS_A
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
    g00_d02 = repo_root() / (
        "artifacts/resa_full/G01_D01F4_G00_D02_Serving_Bridge/scientific_classification.json"
    )
    assert sha256_file(g00) == EXPECTED_G00_CLASSIFICATION_SHA256
    assert sha256_file(g00_d01) == EXPECTED_G00_D01_LOCALIZATION_SHA256
    assert sha256_file(competence) == EXPECTED_G00_D01_COMPETENCE_SHA256
    assert sha256_file(g00_d02) == EXPECTED_G00_D02_CLASSIFICATION_SHA256


def test_firewalls_remain_closed() -> None:
    assert_firewalls()
    assert G01_PROMOTED_OFFSET == 61000
    assert MT3_PROMOTED_NAMESPACE_START == 63000
    assert f12_complete_release_freeze_allowed() is False
    assert_promoted_61000_untouched()
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
    assert USER_OBSERVED_CUMULATIVE_USD == 42.34


def test_qualified_runtime_is_pinned_and_unaltered() -> None:
    pin = freeze_serving_runtime_pin()
    assert pin["name"] == QUALIFIED_RUNTIME_NAME == "qwen_recommended_thinking"
    assert pin["enable_thinking"] is ENABLE_THINKING is True
    assert pin["do_sample"] is DO_SAMPLE is True
    assert pin["temperature"] == TEMPERATURE == 0.6
    assert pin["top_p"] == TOP_P == 0.95
    assert pin["top_k"] == TOP_K == 20
    assert pin["min_p"] == MIN_P == 0.0
    assert pin["max_new_tokens"] == MAX_NEW_TOKENS == 3000
    assert pin["use_cache"] is True
    assert pin["add_generation_prompt"] is ADD_GENERATION_PROMPT is True
    assert pin["eos"] == [151645, 151643]
    assert pin["does_not_alter_runtime"] is True
    assert pin["does_not_requalify_serving"] is True
    assert pin["qualified_validation_mean_n"] == QUALIFIED_MEAN_N
    parsed = parse_serving_output("abc <think>hidden</think> visible answer")
    assert parsed["answer_text"] == "visible answer"


def test_common_random_number_independent_of_condition() -> None:
    fid = fixture_id("number_game", "0001")
    seed_n = generation_seed(fid)
    seed_e = generation_seed(fid)
    seed_fnm = generation_seed(fid)
    assert seed_n == seed_e == seed_fnm
    other = generation_seed(fixture_id("inertia", "0001"))
    assert other != seed_n
    pair_a = generation_seed(pair_fixture_id("number_game", "0001", 0))
    pair_b = generation_seed(pair_fixture_id("number_game", "0001", 1))
    assert pair_a != pair_b
    assert REGISTERED_REPLICATE_ID == "R0"


def test_teacher_forced_and_direct_eopt_match_sealed_d01() -> None:
    metric = freeze_teacher_forced_metric()
    assert metric["prefix_tokens"] == 128
    assert metric["frozen_before_results"] is True
    assert SEMANTIC_ENCODINGS == ("final_hidden", "pooled")
    eopt = freeze_direct_eopt_contract()
    assert eopt["optimizer"] == "adam"
    assert eopt["lr"] == DIRECT_EOPT_LR == 0.05
    assert eopt["steps"] == DIRECT_EOPT_STEPS == 40
    assert eopt["init"] == "zeros"
    assert eopt["norm_envelope_l2"] == float(SEALED_VALUE_SCALE) == 50.0
    assert eopt["promoted_to_mechanism"] is False
    assert DIAGNOSTIC_IDS == ("0001", "0002", "0003", "0004")
    assert DIAGNOSTIC_STRATA == ("number_game", "inertia", "hallucination", "unclear")
    assert eopt["subset"]["n_histories"] == 16
    assert eopt["max_slots"] == 4


def test_classification_tree_frozen() -> None:
    assert ALLOWED_CLASSES == (CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F, CLASS_G)
    assert classify_primary(**_base(existing_encoding_tf_pass=True))["primary"] == CLASS_A
    assert (
        classify_primary(
            **_base(compact_single_pass=True, compact_multi_pass=True, ran_direct=True)
        )["primary"]
        == CLASS_B
    )
    assert (
        classify_primary(
            **_base(
                compact_single_pass=True,
                compact_multi_pass=False,
                addressability_fail=True,
                ran_direct=True,
            )
        )["primary"]
        == CLASS_C
    )
    assert (
        classify_primary(**_base(ran_direct=True, ran_native_direct=True, native_direct_pass=True))[
            "primary"
        ]
        == CLASS_D
    )
    assert (
        classify_primary(
            **_base(ran_direct=True, ran_native_direct=True, native_direct_pass=False)
        )["primary"]
        == CLASS_E
    )
    assert (
        classify_primary(**_base(existing_encoding_tf_pass=True, hidden_carrier_ok=False))[
            "primary"
        ]
        == CLASS_F
    )
    assert classify_primary(**_base(completed=False))["primary"] == CLASS_G
    for result in (
        classify_primary(**_base()),
        classify_primary(
            **_base(compact_single_pass=True, compact_multi_pass=True, ran_direct=True)
        ),
    ):
        assert result["does_not_call_g00_pass"] is True
        assert result["g00_primary_unaltered"] == G00_CLASS_B
        assert result["g00_d01_primary_unaltered"] == G00_D01_CLASS_E
        assert result["g00_d02_primary_unaltered"] == G00_D02_CLASS_A
        assert result["authorizes_governance_training"] is False
    assert tf_pass_existing(0.10, 0.51, 0.01) is True
    assert tf_pass_existing(0.09, 0.90, 0.5) is False
    assert tf_pass_direct(0.10, 0.75, 0.01) is True
    assert tf_pass_direct(0.10, 0.74, 0.01) is False
    assert ADDRESSABILITY_RANK1_MIN == 0.875
    assert next_stage_for(CLASS_B)["authorizes_governance_training"] is False
    assert next_stage_for(CLASS_A)["authorizes_g00_requalification"] is True
    assert next_stage_for(CLASS_B)["authorizes_semantic_writer_external_review"] is True
    assert next_stage_for(CLASS_C)["authorizes_address_interface_review"] is True
    assert len(REQUIRED_ARTIFACTS) == 20
