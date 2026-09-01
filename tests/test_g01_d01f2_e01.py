from __future__ import annotations

import json

import torch

from pom_resa_full.backbone.projected_reader import DualProjectedMatchedKVWriter
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    KIND_PCA_UNEMBED,
    KIND_SVD_LAST_MLP,
    pca_tied_projection,
    svd_last_mlp_tied_canonical,
)
from pom_resa_full.chassis import build_chassis
from pom_resa_full.config import WriterSpec, load_frozen_reader_config, load_phase_e_config
from pom_resa_full.eval.deployed_key_geometry import freeze_geometry_thresholds
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    E01_HOLDOUT_NAMESPACE,
    GEOMETRY_DEV_OFFSET,
    GOVERNING_SEED_OFFSET,
    TRAINING_DEV_OFFSET,
    VARIANT_SEED_OFFSET,
    assert_offset_collision_free,
    freeze_generator_registration,
)
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import (
    GOVERNING_SEED_OFFSET as R01_OFFSET,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2_e01 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    CLASS_H,
    EXPECTED_ALT_B_W_DOWN,
    EXPECTED_PCA_W_DOWN,
    R01_EVIDENCE_COMMIT,
    REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    assert_e01_provenance,
    assert_firewalls,
    classify_e01,
    discover_r01_report_commit,
    freeze_pass_thresholds,
    freeze_training_policy,
    inherited_compact_bytes,
)
from pom_resa_full.g01_d01f2_r01 import CLASS_A as R01_CLASS_A
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES, prospective_tensor_bytes
from pom_resa_full.memory.sparse_router import IndependentScoreTopKRouter
from pom_resa_full.paths import repo_root
from pom_resa_full.state.schema import IntegratedMemoryState, empty_episodic
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def test_provenance_discovers_r01_report() -> None:
    pin = assert_e01_provenance()
    assert pin["r01_evidence_commit"] == R01_EVIDENCE_COMMIT
    assert pin["r01_report_commit"] == discover_r01_report_commit()
    assert pin["r01_report_commit"]
    assert pin["r01_report_commit"] != R01_EVIDENCE_COMMIT


def test_firewalls_remain_closed() -> None:
    assert_firewalls()
    assert G01_PROMOTED_OFFSET == 61000
    assert MT3_PROMOTED_NAMESPACE_START == 63000
    assert f12_complete_release_freeze_allowed() is False
    assert_promoted_61000_untouched()


def test_holdout_offsets_are_collision_free_and_disjoint_from_r01() -> None:
    for offset in (
        GOVERNING_SEED_OFFSET,
        VARIANT_SEED_OFFSET,
        GEOMETRY_DEV_OFFSET,
        TRAINING_DEV_OFFSET,
    ):
        assert_offset_collision_free(offset)
        assert offset != R01_OFFSET
    frozen = freeze_generator_registration()
    assert frozen["holdout_namespace"] == E01_HOLDOUT_NAMESPACE
    assert frozen["does_not_train_or_select_on_r01_64000"] is True
    assert 65_000 <= frozen["governing_seed_offset"] <= 65_999


def test_classification_tree_frozen() -> None:
    assert ALLOWED_CLASSES == (
        CLASS_A,
        CLASS_B,
        CLASS_C,
        CLASS_D,
        CLASS_E,
        CLASS_F,
        CLASS_G,
        CLASS_H,
    )
    base = {
        "hidden_carrier": False,
        "native_4096": False,
        "geometry_blocked": False,
        "restore_ok": True,
        "nonlocal_writes": False,
        "writer_plain_pass": True,
        "interference_pass": True,
        "canary_ok": True,
        "compact_ok": True,
        "directeopt_ran": False,
        "directeopt_pass": None,
    }
    assert classify_e01(**base) == CLASS_A
    assert classify_e01(**{**base, "geometry_blocked": True}) == CLASS_B
    assert classify_e01(**{**base, "hidden_carrier": True}) == CLASS_H
    assert classify_e01(**{**base, "native_4096": True}) == CLASS_H
    assert classify_e01(**{**base, "restore_ok": False}) == CLASS_G
    assert classify_e01(**{**base, "nonlocal_writes": True}) == CLASS_F
    assert (
        classify_e01(
            **{
                **base,
                "writer_plain_pass": False,
                "directeopt_ran": True,
                "directeopt_pass": True,
            }
        )
        == CLASS_C
    )
    assert (
        classify_e01(
            **{
                **base,
                "writer_plain_pass": False,
                "directeopt_ran": True,
                "directeopt_pass": False,
            }
        )
        == CLASS_D
    )
    assert classify_e01(**{**base, "interference_pass": False}) == CLASS_E


def test_training_and_geometry_thresholds_frozen_before_results() -> None:
    policy = freeze_training_policy()
    assert policy["frozen_before_inspection"] is True
    assert policy["trainable"] == "IndependentScoreTopKRouter.Linear(1024, 32) only"
    geom = freeze_geometry_thresholds()
    assert geom["p_sep_enabled"] is False
    assert geom["raw_anisotropy_is_warning_only"] is True
    gates = freeze_pass_thresholds()
    assert gates["historical_f03_writer_min_accuracy"] == 0.75
    assert gates["learned_router_need_not_beat_first_empty"] is True


def test_compact_e_bytes_do_not_copy_r01_131584() -> None:
    prospective = prospective_tensor_bytes(
        n_slots=32,
        key_dim=CANONICAL_E_DIM,
        value_dim=CANONICAL_E_DIM,
        s_dim=0,
        kv_dtype=torch.bfloat16,
        context_dim=0,
    )
    assert prospective["E_total"] == 131456
    assert prospective["total_logical_bytes"] == 131456
    assert prospective["total_logical_bytes"] <= HARD_CEILING_BYTES
    assert prospective["total_logical_bytes"] != 131584
    e = empty_episodic(
        n_slots=32,
        key_dim=1024,
        value_dim=1024,
        dtype=torch.float32,
        kv_dtype=torch.bfloat16,
    )
    state = IntegratedMemoryState(E=e, work_package=WORK_PACKAGE)
    assert inherited_compact_bytes(state) == 131456
    assert e.keys.dtype == torch.bfloat16
    assert e.values.dtype == torch.bfloat16
    assert e.occupancy.dtype == torch.float32


def test_dual_writer_emits_canonical_e_dim() -> None:
    hidden = 8
    e_dim = 4
    key = pca_tied_projection(torch.randn(16, hidden), e_dim=e_dim, seed=0, sample_rows=8)
    value, _meta = svd_last_mlp_tied_canonical(
        torch.randn(hidden, 12), hidden_dim=hidden, e_dim=e_dim
    )
    writer = DualProjectedMatchedKVWriter(
        value_scale=50.0, key_projection=key, value_projection=value
    )
    assert writer.variant == "matched_cue_unembed_dual_projected"
    encoded_key = key.project_down(torch.randn(hidden))
    encoded_value = value.project_down(torch.randn(hidden))
    assert encoded_key.shape[-1] == e_dim
    assert encoded_value.shape[-1] == e_dim
    assert key.kind == KIND_PCA_UNEMBED
    assert value.kind == KIND_SVD_LAST_MLP


def test_tiny_chassis_router_uses_key_dim() -> None:
    from dataclasses import replace

    frozen = load_frozen_reader_config(repo_root() / "configs" / "resa_full" / "frozen_reader.yaml")
    flags = replace(frozen.chassis.flags, enable_E=True, enable_admission=True)
    reader = replace(
        frozen.chassis.reader, interface="gated_residual", address_mode="cosine_top1_v1"
    )
    chassis = build_chassis(
        replace(frozen.chassis, flags=flags, reader=reader, work_package="F03"),
        writer_spec=WriterSpec(value_scale=50.0, top_k=1),
    )
    assert isinstance(chassis.router, IndependentScoreTopKRouter)
    assert chassis.router.scorer.in_features == frozen.chassis.episodic.key_dim
    assert chassis.router.scorer.out_features == frozen.chassis.episodic.n_slots


def test_e01_yaml_is_e_only_compact() -> None:
    cfg = load_phase_e_config(repo_root() / "configs" / "resa_full" / "g01" / "qwen3_8b_e01.yaml")
    assert cfg.chassis.work_package == WORK_PACKAGE
    assert cfg.chassis.flags.enable_E is True
    assert cfg.chassis.flags.enable_S is False
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.flags.enable_Cpsi is False
    assert cfg.chassis.episodic.dtype == "bfloat16"
    assert cfg.chassis.episodic.key_dim == 1024
    assert cfg.writer.value_scale == 50.0
    assert cfg.chassis.reader.p_sep_enabled is False


def test_required_artifacts_stage_and_pins() -> None:
    assert WORK_PACKAGE == "G01-D01F2-E01"
    assert "writer_training_manifest.json" in REQUIRED_ARTIFACTS
    assert "deployed_key_geometry.json" in REQUIRED_ARTIFACTS
    assert len(REQUIRED_ARTIFACTS) == 23
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
    assert EXPECTED_PCA_W_DOWN.startswith("b0482fc3")
    assert EXPECTED_ALT_B_W_DOWN.startswith("325bc7f4")
    assert R01_CLASS_A == "8B_READER_SELECTIVE_PASS_ALT_B"


def test_r01_classification_file_still_sealed() -> None:
    path = (
        repo_root()
        / "artifacts"
        / "resa_full"
        / "G01_D01F2_R01_8B_Projection_Repair"
        / "scientific_classification.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["primary"] == "8B_READER_SELECTIVE_PASS_ALT_B"
