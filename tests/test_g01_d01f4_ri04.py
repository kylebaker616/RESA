"""CPU unit tests for G01-D01F4-RI04."""

from __future__ import annotations

import torch

from pom_resa_full.backbone.early_continuous_memory import (
    MEMORY_PREFIX_TEXT,
    QUERY_PREFIX_TEXT,
    READER_NAME,
    REGISTERED_TOKEN_COUNTS,
    StaticEValueDecompressor,
    bound_row_l2,
    freeze_norm_ceiling,
    row_l2_norms,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01_d01f4_ri04_holdout import (
    CANDIDATE_ACC_MIN,
    COMPACT_QUAL_SEED_OFFSET,
    DECOMP_BIAS,
    DIRECT_DEV_SEED_OFFSET,
    DIRECT_QUAL_SEED_OFFSET,
    EXPECTED_TOTAL_BYTES,
    MEAN_MARGIN_MIN_NATS,
    PARAPHRASE_TEMPLATES,
    POM_INHERITED_STATE_CEILING_BYTES,
    TF_MEAN_DELTA_MIN,
    TF_POSITIVE_FRAC_MIN,
    TF_PREFIX_TOKENS,
    assert_offset_collision_free,
    freeze_generator_registration,
    ri04_seed,
)
from pom_resa_full.g01_d01f2 import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f4_ri03 import CLASS_B as RI03_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d01 import CLASS_E as RI03_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02 import CLASS_B as RI03_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02_r01 import CLASS_E as RI03_D02_R01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02_r02 import CLASS_C as RI03_D02_R02_PRIMARY
from pom_resa_full.g01_d01f4_ri04 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    CLASS_H,
    CLASS_I,
    DECISION_RECORD_ID,
    INSPECTED_DR_IDS,
    R02_EVIDENCE_COMMIT,
    WORK_PACKAGE,
    classify_primary,
    next_stage_for,
    nonce_gate,
    semantic_gate,
)
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def test_seed_offsets_collision_free() -> None:
    for offset in (DIRECT_DEV_SEED_OFFSET, DIRECT_QUAL_SEED_OFFSET, COMPACT_QUAL_SEED_OFFSET):
        assert_offset_collision_free(offset)


def test_does_not_open_61000() -> None:
    try:
        assert_offset_collision_free(61_000)
    except InvalidConfigError:
        return
    raise AssertionError("61000 must be rejected")


def test_does_not_reuse_r02_range() -> None:
    try:
        assert_offset_collision_free(76_050)
    except InvalidConfigError:
        return
    raise AssertionError("R02 range must be rejected")


def test_dev_qual_namespaces_differ() -> None:
    assert ri04_seed(DIRECT_DEV_SEED_OFFSET, qualification=False) != ri04_seed(
        DIRECT_QUAL_SEED_OFFSET, qualification=True
    )


def test_decision_record_is_017_not_015() -> None:
    assert DECISION_RECORD_ID == "DR-2026-09-03-RESA-FULL-017"
    assert "DR-2026-09-03-RESA-FULL-015" in INSPECTED_DR_IDS
    assert "DR-2026-09-03-RESA-FULL-016" in INSPECTED_DR_IDS


def test_prior_classifications_preserved() -> None:
    nxt = next_stage_for(CLASS_C)
    assert nxt["ri03_classification_unchanged"] == RI03_PRIMARY
    assert nxt["ri03_d01_classification_unchanged"] == RI03_D01_PRIMARY
    assert nxt["ri03_d02_classification_unchanged"] == RI03_D02_PRIMARY
    assert nxt["ri03_d02_r01_classification_unchanged"] == RI03_D02_R01_PRIMARY
    assert nxt["ri03_d02_r02_classification_unchanged"] == RI03_D02_R02_PRIMARY
    assert RI03_PRIMARY == "NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED"
    assert RI03_D01_PRIMARY == "DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED"
    assert RI03_D02_PRIMARY == "REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY"
    assert RI03_D02_R01_PRIMARY == "FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED"
    assert RI03_D02_R02_PRIMARY == "FUNCTIONAL_REAL_KV_ASSOCIATION_DISTRIBUTED_OVER_BUDGET"


def test_r02_evidence_commit() -> None:
    assert R02_EVIDENCE_COMMIT == "a4ed5a0cc53afc1dcc6740753e8625bdb7223065"


def test_allowed_classes_complete() -> None:
    assert set(ALLOWED_CLASSES) == {
        CLASS_A,
        CLASS_B,
        CLASS_C,
        CLASS_D,
        CLASS_E,
        CLASS_F,
        CLASS_G,
        CLASS_H,
        CLASS_I,
    }


def test_classify_embedding_failure() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            embedding_ok=False,
            direct_nonce_ok=False,
            direct_semantic_ok=False,
            compact_nonce_ok=False,
            compact_semantic_ok=False,
            semantic_address_ok=None,
            restore_ok=None,
            census_ok=True,
        )
        == CLASS_B
    )


def test_classify_direct_nonce_failure() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            embedding_ok=True,
            direct_nonce_ok=False,
            direct_semantic_ok=False,
            compact_nonce_ok=False,
            compact_semantic_ok=False,
            semantic_address_ok=None,
            restore_ok=None,
            census_ok=True,
        )
        == CLASS_C
    )


def test_classify_semantic_failure() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            embedding_ok=True,
            direct_nonce_ok=True,
            direct_semantic_ok=False,
            compact_nonce_ok=False,
            compact_semantic_ok=False,
            semantic_address_ok=None,
            restore_ok=None,
            census_ok=True,
        )
        == CLASS_D
    )


def test_classify_compiler_failure() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            embedding_ok=True,
            direct_nonce_ok=True,
            direct_semantic_ok=True,
            compact_nonce_ok=False,
            compact_semantic_ok=False,
            semantic_address_ok=None,
            restore_ok=None,
            census_ok=True,
        )
        == CLASS_E
    )


def test_classify_address_failure() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            embedding_ok=True,
            direct_nonce_ok=True,
            direct_semantic_ok=True,
            compact_nonce_ok=True,
            compact_semantic_ok=True,
            semantic_address_ok=False,
            restore_ok=True,
            census_ok=True,
        )
        == CLASS_G
    )


def test_classify_pass() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            embedding_ok=True,
            direct_nonce_ok=True,
            direct_semantic_ok=True,
            compact_nonce_ok=True,
            compact_semantic_ok=True,
            semantic_address_ok=True,
            restore_ok=True,
            census_ok=True,
        )
        == CLASS_A
    )


def test_classify_hidden_carrier() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=False,
            embedding_ok=True,
            direct_nonce_ok=True,
            direct_semantic_ok=True,
            compact_nonce_ok=True,
            compact_semantic_ok=True,
            semantic_address_ok=True,
            restore_ok=True,
            census_ok=True,
        )
        == CLASS_I
    )


def test_bound_embeddings_cannot_exceed_ceiling() -> None:
    ceiling = 10.0
    raw = torch.ones(4, 8) * 100.0
    bound = bound_row_l2(raw, ceiling)
    norms = row_l2_norms(bound)
    assert float(norms.max().item()) <= ceiling + 1.0e-5


def test_bound_row_l2_gradient_flows() -> None:
    raw = torch.randn(2, 8, requires_grad=True)
    bound = bound_row_l2(raw, 3.0)
    bound.sum().backward()
    assert raw.grad is not None
    assert float(raw.grad.abs().sum().item()) > 0.0


def test_decompressor_has_no_bias_and_reports_count() -> None:
    model = StaticEValueDecompressor(n_tokens=4, use_rmsnorm=True, bias=False)
    assert DECOMP_BIAS is False
    assert model.linear.bias is None
    assert model.parameter_count() == 1024 * 4 * 4096 + 4096


def test_token_counts_are_exactly_four() -> None:
    assert REGISTERED_TOKEN_COUNTS == (1, 4, 8, 16)


def test_scaffold_is_content_independent() -> None:
    assert MEMORY_PREFIX_TEXT == "Relevant memory:\n"
    assert QUERY_PREFIX_TEXT == "\nCurrent query:\n"
    assert "{cue}" not in MEMORY_PREFIX_TEXT
    assert len(PARAPHRASE_TEMPLATES) >= 2
    assert all(t.endswith("-> ") and "{cue}" in t for t in PARAPHRASE_TEMPLATES)


def test_gates_match_prompt() -> None:
    assert CANDIDATE_ACC_MIN == 0.875
    assert MEAN_MARGIN_MIN_NATS == 1.0
    assert TF_MEAN_DELTA_MIN == 0.10
    assert TF_POSITIVE_FRAC_MIN == 0.75
    assert TF_PREFIX_TOKENS == 128
    assert POM_INHERITED_STATE_CEILING_BYTES == 262_144
    assert EXPECTED_TOTAL_BYTES == 131_584


def test_nonce_gate_and_semantic_gate() -> None:
    assert nonce_gate(
        accuracy=0.9,
        mean_margin=1.2,
        erase_removes=True,
        force_no_memory_removes=True,
        random_does_not_reproduce=True,
        donor_specific=True,
        sham_preserves=True,
        unrelated_stable=True,
        paraphrase_ok=True,
    )
    assert not semantic_gate(
        mean_delta_tf=0.05,
        positive_frac=0.8,
        mean_free_delta=0.1,
        erase_removes=True,
        force_no_memory_removes=True,
        sham_does_not_reproduce=True,
    )


def test_norm_ceiling_uses_p99() -> None:
    stats = {"p99": 12.5, "mean": 8.0, "max": 30.0}
    assert freeze_norm_ceiling(stats) == 12.5


def test_reader_name() -> None:
    assert READER_NAME == "EARLY_CONTINUOUS_MEMORY_TOKENS_V1"
    assert WORK_PACKAGE == "G01-D01F4-RI04"


def test_pass_does_not_authorize_governance() -> None:
    nxt = next_stage_for(CLASS_A)
    assert nxt["authorizes_governance_training"] is False
    assert nxt["authorizes_history_to_e_semantic_writer"] is True
    assert nxt["candidate_reader_status"] == "ACTIVE_CANDIDATE_READER"


def test_registration_shape() -> None:
    reg = freeze_generator_registration()
    assert reg["work_package"] == WORK_PACKAGE
    assert reg["does_not_open_61000"] is True
    assert reg["smallest_passing_rule"] is True


def test_stale_rental_anchor_unchanged() -> None:
    assert USER_OBSERVED_CUMULATIVE_USD == 42.34
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
