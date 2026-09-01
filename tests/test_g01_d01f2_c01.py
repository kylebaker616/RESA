from __future__ import annotations

import inspect
import json

import torch

from pom_resa_full.chassis import IntegratedChassis
from pom_resa_full.config import load_g01_d01f2_c01_config, load_phase_c_config
from pom_resa_full.eval.cpsi_match_geometry import MATCH_MIN_COSINE, freeze_cpsi_match_thresholds
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import (
    C01_HOLDOUT_NAMESPACE,
    GEOMETRY_DEV_OFFSET,
    GOVERNING_SEED_OFFSET,
    TRAINING_DEV_OFFSET,
    VARIANT_SEED_OFFSET,
    assert_offset_collision_free,
    freeze_generator_registration,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    GEOMETRY_DEV_OFFSET as E01_GEOM,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    GOVERNING_SEED_OFFSET as E01_GOV,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    TRAINING_DEV_OFFSET as E01_TRAIN,
)
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import GOVERNING_SEED_OFFSET as R01_OFFSET
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2_c01 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    E01_EVIDENCE_COMMIT,
    EXPECTED_E01_ROUTER_SHA256,
    HISTORICAL_MATCH_BIAS,
    HISTORICAL_MATCH_SCALE,
    REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    assert_c01_provenance,
    assert_firewalls,
    classify_c01,
    discover_e01_report_commit,
    freeze_pass_thresholds,
    freeze_training_policy,
    inherited_compact_bytes,
    provenance_never_read_audit,
)
from pom_resa_full.g01_d01f2_e01 import CLASS_A as E01_CLASS_A
from pom_resa_full.g01_d01f2_e01 import inherited_compact_bytes as e01_compact
from pom_resa_full.g01_d01f2_r01 import CLASS_A as R01_CLASS_A
from pom_resa_full.memory.consolidator import LearnedBoundaryConsolidator
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES, prospective_tensor_bytes
from pom_resa_full.memory.sparse_router import IndependentScoreTopKRouter
from pom_resa_full.paths import repo_root
from pom_resa_full.state.sanitation import WriteProposal
from pom_resa_full.state.schema import IntegratedMemoryState, empty_episodic
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def test_provenance_discovers_e01_report() -> None:
    pin = assert_c01_provenance()
    assert pin["e01_evidence_commit"] == E01_EVIDENCE_COMMIT
    assert pin["e01_report_commit"] == discover_e01_report_commit()
    assert pin["e01_report_commit"]
    assert pin["e01_report_commit"] != E01_EVIDENCE_COMMIT


def test_firewalls_remain_closed() -> None:
    assert_firewalls()
    assert G01_PROMOTED_OFFSET == 61000
    assert MT3_PROMOTED_NAMESPACE_START == 63000
    assert f12_complete_release_freeze_allowed() is False
    assert_promoted_61000_untouched()


def test_holdout_offsets_are_collision_free_and_disjoint() -> None:
    for offset in (
        GOVERNING_SEED_OFFSET,
        VARIANT_SEED_OFFSET,
        GEOMETRY_DEV_OFFSET,
        TRAINING_DEV_OFFSET,
    ):
        assert_offset_collision_free(offset)
        assert offset != R01_OFFSET
        assert offset != E01_GOV
        assert offset != E01_GEOM
        assert offset != E01_TRAIN
    frozen = freeze_generator_registration()
    assert frozen["holdout_namespace"] == C01_HOLDOUT_NAMESPACE
    assert 66_000 <= frozen["governing_seed_offset"] <= 66_999
    assert 66_200 <= frozen["geometry_dev_offset"]
    assert frozen["does_not_use_as_governing_cpsi_holdout"]["e01_65000"] is True
    assert frozen["does_not_use_as_governing_cpsi_holdout"]["historical_f04_heldout"] is True


def test_classification_tree_frozen() -> None:
    assert ALLOWED_CLASSES == (
        CLASS_A,
        CLASS_B,
        CLASS_C,
        CLASS_D,
        CLASS_E,
        CLASS_F,
        CLASS_G,
    )
    base = {
        "hidden_carrier": False,
        "native_4096": False,
        "compact_ok": True,
        "geometry_blocked": False,
        "restore_ok": True,
        "nonlocal_writes": False,
        "basic_e_ok": True,
        "revision_gate_ok": True,
    }
    assert classify_c01(**base) == CLASS_A
    assert classify_c01(**{**base, "geometry_blocked": True}) == CLASS_B
    assert classify_c01(**{**base, "hidden_carrier": True}) == CLASS_G
    assert classify_c01(**{**base, "restore_ok": False}) == CLASS_F
    assert classify_c01(**{**base, "nonlocal_writes": True}) == CLASS_E
    assert classify_c01(**{**base, "basic_e_ok": False}) == CLASS_D
    assert classify_c01(**{**base, "revision_gate_ok": False}) == CLASS_C


def test_training_and_gates_frozen_before_results() -> None:
    policy = freeze_training_policy()
    assert policy["frozen_before_inspection"] is True
    assert policy["trainable"].startswith("LearnedBoundaryConsolidator")
    assert policy["learned_router_utility_earned"] is False
    assert policy["historical_init"]["match_scale"] == HISTORICAL_MATCH_SCALE
    assert policy["historical_init"]["match_bias"] == HISTORICAL_MATCH_BIAS
    geom = freeze_cpsi_match_thresholds()
    assert geom["match_min_cosine"] == 0.9995
    assert geom["do_not_move_threshold"] is True
    assert geom["p_sep_enabled"] is False
    gates = freeze_pass_thresholds()
    assert gates["revision_min_accuracy"] == 0.75
    assert gates["revision_min_lift_vs_raw"] == 0.25
    assert gates["lesion_min_drop"] == 0.25
    assert gates["match_min_cosine"] == MATCH_MIN_COSINE


def test_compact_e_bytes_remain_131456() -> None:
    prospective = prospective_tensor_bytes(
        n_slots=32,
        key_dim=1024,
        value_dim=1024,
        s_dim=0,
        kv_dtype=torch.bfloat16,
        context_dim=0,
    )
    assert prospective["E_total"] == 131456
    assert prospective["total_logical_bytes"] <= HARD_CEILING_BYTES
    e = empty_episodic(
        n_slots=32,
        key_dim=1024,
        value_dim=1024,
        dtype=torch.float32,
        kv_dtype=torch.bfloat16,
    )
    state = IntegratedMemoryState(E=e, work_package=WORK_PACKAGE)
    assert inherited_compact_bytes(state) == 131456
    assert e01_compact(state) == 131456
    assert e.keys.dtype == torch.bfloat16
    assert e.occupancy.dtype == torch.float32
    assert e.slot_status is not None
    assert e.slot_status.dtype == torch.int32


def test_c01_yaml_is_cpsi_on_compact() -> None:
    cfg = load_g01_d01f2_c01_config(
        repo_root() / "configs" / "resa_full" / "g01" / "qwen3_8b_c01.yaml"
    )
    assert cfg.chassis.work_package == WORK_PACKAGE
    assert cfg.chassis.flags.enable_E is True
    assert cfg.chassis.flags.enable_Cpsi is True
    assert cfg.chassis.flags.enable_S is False
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.episodic.dtype == "bfloat16"
    assert cfg.writer.value_scale == 50.0
    assert cfg.consolidator.match_min_cosine == 0.9995
    assert cfg.consolidator.allow_global_rewrite is False
    assert cfg.consolidator.max_touched == 1
    assert abs(cfg.consolidator.match_scale - HISTORICAL_MATCH_SCALE) < 1e-6
    assert cfg.training.freeze_router is True
    assert cfg.chassis.reader.p_sep_enabled is False
    f04 = load_phase_c_config(repo_root() / "configs" / "resa_full" / "phase_c.yaml")
    assert f04.chassis.work_package == "F04"


def test_required_artifacts_stage_and_pins() -> None:
    assert WORK_PACKAGE == "G01-D01F2-C01"
    assert "match_geometry.json" in REQUIRED_ARTIFACTS
    assert "revision_results.csv" in REQUIRED_ARTIFACTS
    assert "cpsi_lesion.csv" in REQUIRED_ARTIFACTS
    assert len(REQUIRED_ARTIFACTS) == 23
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
    assert EXPECTED_E01_ROUTER_SHA256.startswith("e1972ba3")
    assert R01_CLASS_A == "8B_READER_SELECTIVE_PASS_ALT_B"
    assert E01_CLASS_A == "8B_E_WRITER_PORTABILITY_PASS"


def test_e01_classification_file_still_sealed() -> None:
    path = (
        repo_root()
        / "artifacts"
        / "resa_full"
        / "G01_D01F2_E01_8B_E_Writer"
        / "scientific_classification.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["primary"] == E01_CLASS_A


class _BoomList(list):
    def __iter__(self):  # type: ignore[override]
        raise AssertionError("provenance records were read")

    def __getitem__(self, index):  # type: ignore[override]
        raise AssertionError("provenance records were read")


def test_provenance_is_telemetry_only() -> None:
    audit = provenance_never_read_audit()
    assert audit["mode"] == "research_telemetry_only"
    assert audit["canonical_trajectory_state"] is False
    assert audit["read_by_cpsi_decision"] is False
    assert audit["read_by_router"] is False
    assert audit["read_by_probe"] is False
    assert audit["revise_appends_only"] is True
    assert "provenance" not in inspect.getsource(IntegratedChassis.probe)
    assert "provenance" not in inspect.getsource(IndependentScoreTopKRouter.route)
    e = empty_episodic(n_slots=4, key_dim=8, value_dim=8)
    e.keys[0] = torch.ones(8)
    e.values[0] = torch.full((8,), 3.0)
    e.occupancy[0] = 1.0
    e.strength[0] = 1.0
    state = IntegratedMemoryState(E=e, work_package="G01-D01F2-C01")
    cpsi = LearnedBoundaryConsolidator(
        match_scale=HISTORICAL_MATCH_SCALE,
        match_bias=HISTORICAL_MATCH_BIAS,
        residual_scale=0.0,
        match_min_cosine=0.9995,
    )
    assert cpsi.provenance is not None
    cpsi.provenance.records = _BoomList(cpsi.provenance.records)
    proposal = WriteProposal(
        candidate_keys=torch.ones(8).unsqueeze(0),
        candidate_values=torch.full((8,), 9.0).unsqueeze(0),
        selected_slots=(2,),
    )
    after = cpsi.commit(state, proposal)
    assert after.E is not None
    assert cpsi.last_report.revision is True
    assert cpsi.last_report.touched_slots == (0,)
