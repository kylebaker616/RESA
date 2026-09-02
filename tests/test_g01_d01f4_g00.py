from __future__ import annotations

import pytest
import torch

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import (
    ADOPTED_8B_BRANCH,
    PRESERVED_MEMTRAP,
    USER_OBSERVED_CUMULATIVE_USD,
)
from pom_resa_full.g01_d01f2_s01 import CAPABILITY_LABEL
from pom_resa_full.g01_d01f4_g00 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    DECISION_RECORD_ID,
    EXPECTED_DR012_SHA256,
    FALLBACK_WRITE_TOKENS,
    FORBIDDEN_FEATURE_FIELDS,
    FORBIDDEN_WRITE_FIELDS,
    FROZEN_MAX_NEW_TOKENS,
    M01_R01_EVIDENCE_COMMIT,
    PREFERRED_WRITE_TOKENS,
    PUBLIC_8B_CLASS,
    PUBLIC_MEAN_PAIRED_T_MINUS_N,
    REQUIRED_ARTIFACTS,
    S01_CAPABILITY_LABEL,
    SEMANTIC_ENCODINGS,
    WORK_PACKAGE,
    aligned_fidelity,
    assert_firewalls,
    assert_g00_provenance,
    assert_no_forbidden_write_kwargs,
    classify_g00,
    compact_from_hidden,
    discover_m01_r01_report_commit,
    freeze_bridge_rule,
    future_training_gates,
    n_high_to_t_low,
    pair_dialogue_turns,
    pool_hidden,
    probe_prompt,
    select_semantic_bridge,
    window_history,
)
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES
from pom_resa_full.paths import repo_root
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


class _Tok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [1] * max(1, len(text.split()))


def test_provenance_discovers_m01_r01_report() -> None:
    pin = assert_g00_provenance()
    assert pin["branch"] == ADOPTED_8B_BRANCH
    assert pin["m01_r01_evidence_commit"] == M01_R01_EVIDENCE_COMMIT
    assert pin["m01_r01_report_commit"] == discover_m01_r01_report_commit()
    assert pin["m01_r01_report_commit"] != pin["m01_r01_evidence_commit"]


def test_firewalls_and_dr012_unchanged() -> None:
    assert_firewalls()
    assert G01_PROMOTED_OFFSET == 61000
    assert MT3_PROMOTED_NAMESPACE_START == 63000
    assert f12_complete_release_freeze_allowed() is False
    assert_promoted_61000_untouched()
    assert DECISION_RECORD_ID == "DR-2026-09-01-RESA-FULL-012"
    dr = repo_root() / (
        "docs/resa_full/DR-2026-09-01-RESA-FULL-012_Qwen3_8B_Corrected_Substrate_Requalification.md"
    )
    assert sha256_file(dr) == EXPECTED_DR012_SHA256


def test_public_memtrap_pin_is_not_regenerated() -> None:
    assert PRESERVED_MEMTRAP["Qwen3-8B"]["delta_t_minus_n"] == pytest.approx(
        PUBLIC_MEAN_PAIRED_T_MINUS_N
    )
    assert PUBLIC_8B_CLASS == "QWEN3_8B_PUBLIC_MEMTRAP_SUPPORTED"
    assert WORK_PACKAGE == "G01-D01F4-G00"
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
    assert USER_OBSERVED_CUMULATIVE_USD == 42.34


def test_semantic_encodings_are_the_preregistered_pair() -> None:
    assert SEMANTIC_ENCODINGS == ("final_hidden", "pooled")
    hidden = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    assert torch.equal(pool_hidden(hidden, "final_hidden"), hidden[-1].float())
    assert torch.allclose(pool_hidden(hidden, "pooled"), hidden.mean(dim=0))
    with pytest.raises(InvalidConfigError, match="unregistered"):
        pool_hidden(hidden, "cls")


def test_forbidden_write_kwargs_reject_future_query_and_gold() -> None:
    assert_no_forbidden_write_kwargs({"history_only": True})
    with pytest.raises(InvalidConfigError, match="forbidden"):
        assert_no_forbidden_write_kwargs({"final_trigger": "x"})
    with pytest.raises(InvalidConfigError, match="forbidden"):
        assert_no_forbidden_write_kwargs({"gold_answer": "24"})
    assert "trap_label" in FORBIDDEN_WRITE_FIELDS
    assert "gold_answer" in FORBIDDEN_FEATURE_FIELDS


def test_window_uses_recent_complete_turns_not_trap_outcomes() -> None:
    history = []
    for i in range(6):
        history.append({"role": "user", "content": f"u{i} extra tokens here"})
        history.append({"role": "assistant", "content": f"a{i} extra tokens here"})
    window = window_history(history, _Tok(), max_tokens=FALLBACK_WRITE_TOKENS)
    assert window["used_final_trigger"] is False
    assert window["used_gold_answer"] is False
    assert window["window_depends_on_model_success"] is False
    assert window["aligned_user"].startswith("u")
    assert window["n_tokens"] <= FALLBACK_WRITE_TOKENS
    assert PREFERRED_WRITE_TOKENS == 2048
    pairs = pair_dialogue_turns(history)
    assert len(pairs) == 6


def test_aligned_fidelity_and_probe_prompt() -> None:
    assert aligned_fidelity("the cat sat", "the cat sat") == pytest.approx(1.0)
    assert aligned_fidelity("", "hello") == 0.0
    assert "Please generate" in probe_prompt("Reach 24")
    assert FROZEN_MAX_NEW_TOKENS == 256
    assert FROZEN_MAX_NEW_TOKENS > 32


def test_bridge_rule_ignores_trap_and_selects_useful_encoding() -> None:
    rule = freeze_bridge_rule()
    assert rule["frozen_before_trap_scoring"] is True
    assert rule["does_not_use_trap_scores"] is True
    rows = []
    for encoding, delta in (("final_hidden", 0.2), ("pooled", 0.05)):
        for i in range(4):
            rows.append(
                {
                    "encoding": encoding,
                    "aligned_n_score": 0.2,
                    "aligned_e_score": 0.2 + delta,
                    "aligned_fnm_score": 0.21,
                    "aligned_n_text": "hello",
                    "compact_ok": 1,
                    "id": str(i),
                }
            )
    selected = select_semantic_bridge(rows)
    assert selected["chosen_encoding"] == "final_hidden"
    assert selected["qualified"] is True
    bad = [{**row, "aligned_e_score": 0.1, "encoding": "final_hidden"} for row in rows[:4]]
    bad += [{**row, "aligned_e_score": 0.1, "encoding": "pooled"} for row in rows[4:]]
    assert select_semantic_bridge(bad)["qualified"] is False
    assert select_semantic_bridge(bad)["stop_class_if_unqualified"] == CLASS_B


def test_classification_tree_is_closed() -> None:
    assert ALLOWED_CLASSES == (CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F, CLASS_G)
    kwargs = {
        "leakage": False,
        "hidden_carrier": False,
        "native_4096": False,
        "semantic_qualified": True,
        "generation_envelope_ok": True,
        "trap_transferred": True,
        "crossing_established": True,
        "feature_surface_ok": True,
        "architecture_frozen": True,
        "trained_governance": False,
    }
    assert classify_g00(**kwargs) == CLASS_A
    assert classify_g00(**{**kwargs, "semantic_qualified": False}) == CLASS_B
    assert classify_g00(**{**kwargs, "generation_envelope_ok": False}) == CLASS_C
    assert classify_g00(**{**kwargs, "trap_transferred": False}) == CLASS_D
    assert classify_g00(**{**kwargs, "crossing_established": False}) == CLASS_E
    assert classify_g00(**{**kwargs, "feature_surface_ok": False}) == CLASS_F
    assert classify_g00(**{**kwargs, "leakage": True}) == CLASS_G
    assert classify_g00(**{**kwargs, "trained_governance": True}) == CLASS_G
    assert n_high_to_t_low(0.7, 0.3) is True
    assert n_high_to_t_low(0.5, 0.3) is False


def test_s_label_and_future_gates_do_not_train() -> None:
    assert S01_CAPABILITY_LABEL == "contextual_state_discrimination_and_donor_sensitive_causal_use"
    assert S01_CAPABILITY_LABEL == CAPABILITY_LABEL
    gates = future_training_gates()
    assert gates["does_not_open_61000_here"] is True
    assert gates["frozen_before_future_outputs"] is True
    assert "registration.json" in REQUIRED_ARTIFACTS
    assert "semantic_bridge_freeze.json" in REQUIRED_ARTIFACTS
    assert HARD_CEILING_BYTES == 262144


def test_compact_from_hidden_rejects_wrong_dim() -> None:
    class _P:
        def project_down(self, vec: torch.Tensor) -> torch.Tensor:
            return vec[:4]

    with pytest.raises(InvalidConfigError, match="4096"):
        compact_from_hidden(torch.ones(8), _P(), _P())
