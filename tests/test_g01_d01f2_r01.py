from __future__ import annotations

import json
from pathlib import Path

import torch

from pom_resa_full.backbone.projected_reader import DualProjectedGatedResidualInterface
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    KIND_PCA_UNEMBED,
    KIND_SVD_LAST_MLP,
    canonicalize_basis_rows,
    load_static_projection_npy,
    pca_tied_projection,
    save_static_projection_npy,
    svd_last_mlp_tied,
    svd_last_mlp_tied_canonical,
)
from pom_resa_full.config import ReaderSpec
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import (
    GOVERNING_SEED_OFFSET,
    REPLICATE_REQUIRED_CORROBORATION,
    REPLICATE_ROLE,
    REPLICATE_SEED_OFFSET,
    SANITY_SEED_OFFSET,
    assert_offset_collision_free,
    freeze_generator_registration,
    historical_f02_dev_tokens,
    r01_seed,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import (
    CLASS_C as D01F2_CLASS_C,
)
from pom_resa_full.g01_d01f2 import (
    REQUIRED_ARTIFACTS as D01F2_REQUIRED,
)
from pom_resa_full.g01_d01f2 import (
    g01_d01f2_dir,
)
from pom_resa_full.g01_d01f2_d01 import (
    D01F2_EVIDENCE_COMMIT,
    D01F2_REPORT_COMMIT,
    snapshot_d01f2_artifacts,
)
from pom_resa_full.g01_d01f2_r01 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    D01F2_D01_EVIDENCE_COMMIT,
    REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    assert_firewalls,
    assert_repair_provenance,
    classify_repair,
    discover_d01f2_d01_report_commit,
    snapshot_d01f2_d01_artifacts,
)
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def test_provenance_and_sealed_history() -> None:
    pin = assert_repair_provenance()
    assert pin["d01f2_evidence_commit"] == D01F2_EVIDENCE_COMMIT
    assert pin["d01f2_report_commit"] == D01F2_REPORT_COMMIT
    assert pin["d01f2_d01_evidence_commit"] == D01F2_D01_EVIDENCE_COMMIT
    assert pin["d01f2_d01_report_commit"] == discover_d01f2_d01_report_commit()
    snap = snapshot_d01f2_artifacts()
    assert snap["primary_result"] == D01F2_CLASS_C
    for name in D01F2_REQUIRED:
        assert name in snap["sha256_by_name"]
    autopsy = snapshot_d01f2_d01_artifacts()
    assert autopsy["primary"] == "PCA_PROJECTION_FUNCTIONALLY_DESTRUCTIVE"


def test_firewalls_remain_closed() -> None:
    assert_firewalls()
    assert G01_PROMOTED_OFFSET == 61000
    assert MT3_PROMOTED_NAMESPACE_START == 63000
    assert f12_complete_release_freeze_allowed() is False
    assert_promoted_61000_untouched()


def test_holdout_offsets_are_collision_free_and_frozen() -> None:
    for offset in (GOVERNING_SEED_OFFSET, REPLICATE_SEED_OFFSET, SANITY_SEED_OFFSET):
        assert_offset_collision_free(offset)
    frozen = freeze_generator_registration()
    assert frozen["replicate_role"] == REPLICATE_ROLE
    assert frozen["replicate_is_required_corroboration"] is REPLICATE_REQUIRED_CORROBORATION
    assert REPLICATE_REQUIRED_CORROBORATION is False
    assert frozen["governing_seed"] == r01_seed(GOVERNING_SEED_OFFSET)
    cues, answers, pairs = historical_f02_dev_tokens()
    assert (8, 24) in pairs
    assert 8 in cues and 24 in answers


def test_classification_tree_frozen() -> None:
    assert ALLOWED_CLASSES == (CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F, CLASS_G)
    base = {
        "hidden_carrier": False,
        "restore_ok": True,
        "compact_ok": True,
        "native_o1": True,
        "alt_b_o1": True,
        "bypass": True,
        "address_rank": True,
        "intact_argmax": True,
        "selective": True,
    }
    assert classify_repair(**base) == CLASS_A
    assert classify_repair(**{**base, "hidden_carrier": True}) == CLASS_G
    assert classify_repair(**{**base, "restore_ok": False}) == CLASS_G
    assert classify_repair(**{**base, "compact_ok": False}) == CLASS_G
    assert classify_repair(**{**base, "native_o1": False}) == CLASS_B
    assert classify_repair(**{**base, "alt_b_o1": False}) == CLASS_C
    assert classify_repair(**{**base, "bypass": False}) == CLASS_D
    assert classify_repair(**{**base, "address_rank": False}) == CLASS_E
    assert classify_repair(**{**base, "intact_argmax": False}) == CLASS_F
    assert classify_repair(**{**base, "selective": False}) == CLASS_F


def test_canonical_svd_is_deterministic_and_reloadable(tmp_path: Path) -> None:
    hidden = 16
    e_dim = 4
    torch.manual_seed(0)
    down = torch.randn(hidden, 24)
    first, meta = svd_last_mlp_tied_canonical(down, hidden_dim=hidden, e_dim=e_dim)
    second, _meta = svd_last_mlp_tied_canonical(down, hidden_dim=hidden, e_dim=e_dim)
    assert torch.equal(first.w_down, second.w_down)
    assert first.kind == KIND_SVD_LAST_MLP
    assert meta["rank"] == e_dim
    assert bool(first.w_down.requires_grad) is False
    census = first.as_census()
    assert census["canonical_state"] is False
    path = tmp_path / "alt_b.npy"
    save_static_projection_npy(first, path)
    loaded = load_static_projection_npy(
        path, hidden_dim=hidden, e_dim=e_dim, kind=KIND_SVD_LAST_MLP
    )
    assert loaded.w_down_sha256() == first.w_down_sha256()
    flipped = canonicalize_basis_rows(-first.w_down.detach())
    assert torch.allclose(flipped.abs(), first.w_down.abs())
    diagnostic = svd_last_mlp_tied(down, hidden_dim=hidden, e_dim=e_dim)
    assert diagnostic.e_dim == e_dim
    pca = pca_tied_projection(torch.randn(32, hidden), e_dim=e_dim, seed=0, sample_rows=16)
    assert pca.kind == KIND_PCA_UNEMBED


def test_dual_reader_keeps_separate_key_and_value_maps() -> None:
    hidden = 8
    e_dim = 4
    key = pca_tied_projection(torch.randn(16, hidden), e_dim=e_dim, seed=0, sample_rows=8)
    value, _meta = svd_last_mlp_tied_canonical(
        torch.randn(hidden, 12), hidden_dim=hidden, e_dim=e_dim
    )
    spec = ReaderSpec(
        interface="gated_residual",
        address_mode="cosine_top1_v1",
        injection_layer=-1,
        gate=1.0,
        gating="fixed_one",
    )
    interface = DualProjectedGatedResidualInterface(spec, key, value)
    assert interface.key_projection is key
    assert interface.value_projection is value
    assert interface.variant == "gated_residual"


def test_required_artifacts_and_stage() -> None:
    assert WORK_PACKAGE == "G01-D01F2-R01"
    assert "static_projection_manifest.json" in REQUIRED_ARTIFACTS
    assert "fresh_holdout_manifest.json" in REQUIRED_ARTIFACTS
    assert "manifest.json" in REQUIRED_ARTIFACTS
    assert len(REQUIRED_ARTIFACTS) == 18
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
    assert CANONICAL_E_DIM == 1024


def test_d01f2_classification_file_still_sealed() -> None:
    path = g01_d01f2_dir() / "scientific_classification.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["primary_result"] == "8B_READER_INTERFACE_NOT_QUALIFIED"
    assert payload["f02_selective_pass"] is False
