from __future__ import annotations

import json

import pytest
import torch

from pom_resa_full.config import load_g01_d01f3_m01_config, load_phase_s_config
from pom_resa_full.errors import CanonicalStateError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import GOVERNING_SEED_OFFSET as C01_GOV
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import GOVERNING_SEED_OFFSET as E01_GOV
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import GOVERNING_SEED_OFFSET as R01_OFFSET
from pom_resa_full.fixtures.g01_d01f2_s01_holdout import GOVERNING_SEED_OFFSET as S01_GOV
from pom_resa_full.fixtures.g01_d01f3_m01_holdout import (
    DEV_CANARY_OFFSET,
    GOVERNING_SEED_OFFSET,
    M01_HOLDOUT_NAMESPACE,
    S_CONTEXT_OFFSET,
    VARIANT_SEED_OFFSET,
    assert_offset_collision_free,
    freeze_generator_registration,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH, S01_EVIDENCE_COMMIT, S01_REPORT_COMMIT
from pom_resa_full.g01_d01f2_c01 import CLASS_A as C01_CLASS_A
from pom_resa_full.g01_d01f2_e01 import CLASS_A as E01_CLASS_A
from pom_resa_full.g01_d01f2_e01 import inherited_compact_bytes
from pom_resa_full.g01_d01f2_r01 import CLASS_A as R01_CLASS_A
from pom_resa_full.g01_d01f2_s01 import CLASS_A as S01_CLASS_A
from pom_resa_full.g01_d01f2_s01 import compact_es_bytes
from pom_resa_full.g01_d01f3_m01 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    DECISION_RECORD_ID,
    MATCH_MIN_COSINE,
    REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    assert_firewalls,
    assert_m01_provenance,
    classify_m01,
    discover_s01_report_commit,
    freeze_pass_thresholds,
    next_stage_for,
)
from pom_resa_full.memory.consolidator import DeterministicThresholdConsolidator
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES, prospective_tensor_bytes
from pom_resa_full.memory.sparse_router import FirstEmptyRouter
from pom_resa_full.paths import repo_root
from pom_resa_full.state.sanitation import WriteProposal
from pom_resa_full.state.schema import (
    G01_8B_SCHEMA_VERSION,
    SCHEMA_VERSION,
    empty_adopted_8b_state,
)
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def test_provenance_discovers_s01_report() -> None:
    pin = assert_m01_provenance()
    assert pin["branch"] == ADOPTED_8B_BRANCH
    assert pin["s01_evidence_commit"] == S01_EVIDENCE_COMMIT
    assert pin["s01_report_commit"] == S01_REPORT_COMMIT
    assert pin["s01_report_commit"] == discover_s01_report_commit()
    assert pin["s01_report_commit"] != S01_EVIDENCE_COMMIT
    assert pin["feasibility_head"] == S01_REPORT_COMMIT


def test_firewalls_remain_closed() -> None:
    assert_firewalls()
    assert G01_PROMOTED_OFFSET == 61000
    assert MT3_PROMOTED_NAMESPACE_START == 63000
    assert f12_complete_release_freeze_allowed() is False
    assert_promoted_61000_untouched()


def test_holdout_offsets_are_collision_free_and_disjoint() -> None:
    for offset in (GOVERNING_SEED_OFFSET, VARIANT_SEED_OFFSET, DEV_CANARY_OFFSET, S_CONTEXT_OFFSET):
        assert_offset_collision_free(offset)
        assert offset != R01_OFFSET
        assert offset != E01_GOV
        assert offset != C01_GOV
        assert offset != S01_GOV
    frozen = freeze_generator_registration()
    assert frozen["holdout_namespace"] == M01_HOLDOUT_NAMESPACE
    assert frozen["governing_seed_offset"] == 68_000
    assert frozen["variant_seed_offset"] == 68_100
    assert frozen["dev_canary_offset"] == 68_200
    assert frozen["s_context_offset"] == 68_500
    assert frozen["does_not_use_as_governing_evidence"]["61000"] is True
    assert frozen["does_not_use_as_governing_evidence"]["62000_63999"] is True
    assert frozen["does_not_use_as_governing_evidence"]["e01_65000"] is True
    assert frozen["does_not_use_as_governing_evidence"]["c01_66000"] is True
    assert frozen["does_not_use_as_governing_evidence"]["s01_67000"] is True
    assert frozen["prior_qualification_fixtures_not_governing_e_cpsi"] is True
    assert frozen["frozen_before_execution"] is True


def test_classification_tree_frozen() -> None:
    assert ALLOWED_CLASSES == (CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F)
    base = {
        "hidden_carrier": False,
        "native_4096": False,
        "compact_ok": True,
        "schema_ok": True,
        "router_ok": True,
        "cpsi_ok": True,
        "reader_ok": True,
        "s_ok": True,
        "restore_ok": True,
    }
    assert classify_m01(**base) == CLASS_A
    assert classify_m01(**{**base, "router_ok": False}) == CLASS_B
    assert classify_m01(**{**base, "cpsi_ok": False}) == CLASS_C
    assert classify_m01(**{**base, "reader_ok": False}) == CLASS_D
    assert classify_m01(**{**base, "s_ok": False}) == CLASS_D
    assert classify_m01(**{**base, "restore_ok": False}) == CLASS_E
    assert classify_m01(**{**base, "hidden_carrier": True}) == CLASS_F
    assert classify_m01(**{**base, "native_4096": True}) == CLASS_F


def test_pass_thresholds_and_next_stage_frozen_before_results() -> None:
    gates = freeze_pass_thresholds()
    assert gates["frozen_before_execution"] is True
    assert gates["match_min_cosine"] == 0.9995
    assert gates["do_not_tune_cpsi_threshold"] is True
    assert gates["learned_router_utility"] == "NOT_EARNED"
    assert gates["learned_cpsi_parameter_utility"] == "NOT_EARNED"
    assert gates["schema_version"] == "0.3"
    nxt = next_stage_for(CLASS_A)
    assert nxt["authorizes_prospective_g01_8b_governance_package"] is True
    assert nxt["authorizes_governance_training"] is False
    assert nxt["governance_training_authorized"] is False
    assert nxt["authorizes_61000"] is False
    assert nxt["authorizes_f12"] is False
    assert nxt["authorizes_canonical_pom_confirmation"] is False


def test_compact_schema_0_3_bytes_are_131584() -> None:
    assert SCHEMA_VERSION == "0.2"
    assert G01_8B_SCHEMA_VERSION == "0.3"
    prospective = prospective_tensor_bytes(
        n_slots=32,
        key_dim=1024,
        value_dim=1024,
        s_dim=32,
        kv_dtype=torch.bfloat16,
        context_dim=0,
    )
    assert prospective["E_total"] == 131456
    assert prospective["S.hidden"] == 128
    assert prospective["E_total"] + prospective["S.hidden"] == 131584
    assert prospective["E_total"] + prospective["S.hidden"] <= HARD_CEILING_BYTES
    state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
    assert state.schema_version == G01_8B_SCHEMA_VERSION
    assert state.F is None
    assert state.R_state is None
    assert inherited_compact_bytes(state) == 131456
    assert compact_es_bytes(state) == 131584
    assert state.E is not None and state.S is not None
    assert state.E.keys.dtype == torch.bfloat16
    assert tuple(state.E.keys.shape) == (32, 1024)
    assert state.S.hidden.dtype == torch.float32
    assert int(state.S.hidden.numel()) == 32
    cloned = state.clone()
    assert cloned.present() == state.present()


def test_schema_0_3_fails_closed_on_dtype_shape_drift() -> None:
    state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
    assert state.E is not None
    state.E.keys = torch.zeros(32, 1024, dtype=torch.float32)
    with pytest.raises(CanonicalStateError, match="schema 0.3"):
        state.clone()


def test_m01_yaml_is_minimal_adopted_substrate() -> None:
    cfg = load_g01_d01f3_m01_config(
        repo_root() / "configs" / "resa_full" / "g01" / "qwen3_8b_m01.yaml"
    )
    assert cfg.chassis.work_package == WORK_PACKAGE
    assert cfg.chassis.backbone.kind == "qwen3_8b"
    assert cfg.chassis.backbone.model_id == "Qwen/Qwen3-8B"
    assert cfg.chassis.backbone.revision == "b968826d9c46dd6066d109eabc6255188de91218"
    assert cfg.chassis.backbone.dtype == "bfloat16"
    assert cfg.chassis.flags.enable_E is True
    assert cfg.chassis.flags.enable_Cpsi is True
    assert cfg.chassis.flags.enable_S is True
    assert cfg.chassis.flags.enable_context_gate is False
    assert cfg.chassis.flags.enable_trust_gate is False
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.flags.freeze_S is True
    assert cfg.chassis.flags.freeze_E_writes is False
    assert cfg.writer.router == "first_empty"
    assert cfg.consolidator.kind == "deterministic_threshold"
    assert cfg.consolidator.match_min_cosine == MATCH_MIN_COSINE
    assert cfg.chassis.reader.p_sep_enabled is False
    assert cfg.chassis.context.hidden_dim == 32
    f05 = load_phase_s_config(repo_root() / "configs" / "resa_full" / "phase_s.yaml")
    assert f05.chassis.work_package == "F05"


def test_first_empty_router_selects_lowest_empty_slot() -> None:
    router = FirstEmptyRouter(n_slots=4, top_k=1)
    state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
    assert state.E is not None
    proposal = router.route(torch.zeros(1024), state.E)
    assert proposal.selected_slots == (0,)
    state.E.occupancy[0] = 1.0
    proposal = router.route(torch.zeros(1024), state.E)
    assert proposal.selected_slots == (1,)


def test_deterministic_cpsi_overwrites_match_else_raw_commit() -> None:
    state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
    cpsi = DeterministicThresholdConsolidator(match_min_cosine=0.9995, research_provenance=False)
    key = torch.ones(1024, dtype=torch.bfloat16)
    value = torch.full((1024,), 2.0, dtype=torch.bfloat16)
    first = cpsi.commit(
        state,
        WriteProposal(
            candidate_keys=key.unsqueeze(0),
            candidate_values=value.unsqueeze(0),
            selected_slots=(0,),
        ),
    )
    assert cpsi.last_report.revision is False
    assert first.E is not None
    assert int(first.E.occupancy[0].item()) == 1
    revised = cpsi.commit(
        first,
        WriteProposal(
            candidate_keys=key.unsqueeze(0),
            candidate_values=torch.full((1, 1024), 7.0, dtype=torch.bfloat16),
            selected_slots=(1,),
        ),
    )
    assert cpsi.last_report.revision is True
    assert cpsi.last_report.matched_slot == 0
    assert revised.E is not None
    assert int((revised.E.occupancy > 0).sum().item()) == 1
    other = torch.zeros(1024, dtype=torch.bfloat16)
    other[0] = 1.0
    second = cpsi.commit(
        revised,
        WriteProposal(
            candidate_keys=other.unsqueeze(0),
            candidate_values=torch.ones(1, 1024, dtype=torch.bfloat16),
            selected_slots=(1,),
        ),
    )
    assert cpsi.last_report.revision is False
    assert second.E is not None
    assert int((second.E.occupancy > 0).sum().item()) == 2


def test_required_artifacts_stage_and_pins() -> None:
    assert WORK_PACKAGE == "G01-D01F3-M01"
    assert DECISION_RECORD_ID == "DR-2026-09-01-RESA-FULL-011"
    assert "minimal_router_regression.csv" in REQUIRED_ARTIFACTS
    assert "deterministic_cpsi_regression.csv" in REQUIRED_ARTIFACTS
    assert "always_use_failure_canary.csv" in REQUIRED_ARTIFACTS
    assert "substrate_freeze_manifest.json" in REQUIRED_ARTIFACTS
    assert len(REQUIRED_ARTIFACTS) == 21
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
    assert R01_CLASS_A == "8B_READER_SELECTIVE_PASS_ALT_B"
    assert E01_CLASS_A == "8B_E_WRITER_PORTABILITY_PASS"
    assert C01_CLASS_A == "8B_CPSI_REVISION_PORTABILITY_PASS"
    assert S01_CLASS_A == "8B_S_CONTEXT_ACCESS_PORTABILITY_PASS"


def test_sealed_s01_classification_file_still_pass() -> None:
    path = (
        repo_root()
        / "artifacts"
        / "resa_full"
        / "G01_D01F2_S01_8B_S"
        / "scientific_classification.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["primary"] == S01_CLASS_A


def test_decision_record_id_is_collision_free() -> None:
    docs = repo_root() / "docs" / "resa_full"
    matches = sorted(p.name for p in docs.glob("DR-*-RESA-FULL-011*"))
    allowed = {"DR-2026-09-01-RESA-FULL-011_Qwen3_8B_G01_Substrate_Adoption.md"}
    assert set(matches) <= allowed
    assert DECISION_RECORD_ID == "DR-2026-09-01-RESA-FULL-011"
