from __future__ import annotations

import json

import torch

from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    pca_tied_projection,
    svd_last_mlp_tied,
    svd_unembed_ncenter_tied,
)
from pom_resa_full.eval.qwen3_8b_reader_autopsy import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    PREREGISTERED_PROJECTION_ALTERNATIVES,
    PREREGISTERED_SCALE_GRID,
    SCALE_CONVENTION,
    SEALED_ENCODE_VALUE_SCALE,
    classify_localization,
)
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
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
    REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    assert_autopsy_provenance,
    assert_firewalls,
    snapshot_d01f2_artifacts,
)
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def test_provenance_and_sealed_d01f2() -> None:
    pin = assert_autopsy_provenance()
    assert pin["d01f2_evidence_commit"] == D01F2_EVIDENCE_COMMIT
    assert pin["d01f2_report_commit"] == D01F2_REPORT_COMMIT
    snap = snapshot_d01f2_artifacts()
    assert snap["primary_result"] == D01F2_CLASS_C
    for name in D01F2_REQUIRED:
        assert name in snap["sha256_by_name"]


def test_firewalls_remain_closed() -> None:
    assert_firewalls()
    assert G01_PROMOTED_OFFSET == 61000
    assert MT3_PROMOTED_NAMESPACE_START == 63000
    assert f12_complete_release_freeze_allowed() is False
    assert_promoted_61000_untouched()


def test_preregistered_scale_grid_and_alternatives() -> None:
    assert PREREGISTERED_SCALE_GRID == (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0)
    assert SEALED_ENCODE_VALUE_SCALE == 50.0
    assert "encode_value_absolute" in SCALE_CONVENTION
    assert len(PREREGISTERED_PROJECTION_ALTERNATIVES) == 2
    assert [a["id"] for a in PREREGISTERED_PROJECTION_ALTERNATIVES] == ["ALT-A", "ALT-B"]
    assert all(a["uses_f02_labels"] is False for a in PREREGISTERED_PROJECTION_ALTERNATIVES)


def test_classification_tree_frozen() -> None:
    assert ALLOWED_CLASSES == (CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F)
    base = {
        "native_direction_valid": True,
        "native_o1_pass": True,
        "projection_preserved": True,
        "recon_o1_any_scale": True,
        "bypass_pass": True,
        "address_pass": True,
    }
    assert classify_localization(**{**base, "native_direction_valid": False})["primary"] == CLASS_A
    assert classify_localization(**{**base, "native_o1_pass": False})["primary"] == CLASS_B
    assert classify_localization(**{**base, "projection_preserved": False})["primary"] == CLASS_C
    assert classify_localization(**{**base, "address_pass": False})["primary"] == CLASS_D
    multi = classify_localization(
        **{**base, "projection_preserved": False, "address_pass": False, "bypass_pass": True}
    )
    assert multi["primary"] == CLASS_E
    assert multi["earliest_causal_dependency"] == CLASS_C
    assert classify_localization(**base)["primary"] == CLASS_F
    for result in (
        classify_localization(**base),
        classify_localization(**{**base, "native_direction_valid": False}),
    ):
        assert result["selective_pass_claimed"] is False
        assert result["authorizes_e_training"] is False


def test_alternative_projections_are_static_and_preserve_e_dim() -> None:
    hidden = 16
    e_dim = 4
    unembed = torch.randn(64, hidden)
    alt_a = svd_unembed_ncenter_tied(unembed, e_dim=e_dim)
    assert alt_a.e_dim == e_dim
    assert bool(alt_a.w_down.requires_grad) is False
    census = alt_a.as_census()
    assert census["canonical_state"] is False
    down_proj = torch.randn(hidden, 24)
    alt_b = svd_last_mlp_tied(down_proj, hidden_dim=hidden, e_dim=e_dim)
    vec = torch.randn(hidden)
    recon = alt_b.project_up(alt_b.project_down(vec))
    assert tuple(recon.shape) == (hidden,)
    pca = pca_tied_projection(unembed, e_dim=e_dim, seed=0, sample_rows=32)
    assert pca.e_dim == e_dim
    assert CANONICAL_E_DIM == 1024


def test_required_artifacts_and_stage() -> None:
    assert WORK_PACKAGE == "G01-D01F2-D01"
    assert "scientific_localization.json" in REQUIRED_ARTIFACTS
    assert "manifest.json" in REQUIRED_ARTIFACTS
    assert len(REQUIRED_ARTIFACTS) == 15
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F2"] == "E"


def test_d01f2_classification_file_still_sealed() -> None:
    path = g01_d01f2_dir() / "scientific_classification.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["primary_result"] == "8B_READER_INTERFACE_NOT_QUALIFIED"
    assert payload["f02_selective_pass"] is False
