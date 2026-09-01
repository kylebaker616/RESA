from __future__ import annotations

import pytest
import torch

from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    CANONICAL_N_SLOTS,
    CANONICAL_S_DIM,
    pca_tied_projection,
)
from pom_resa_full.config import load_frozen_reader_config, load_g01_config
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d00 import g01_config_path
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import (
    ADOPTED_8B_BRANCH,
    CLASS_A,
    CLASS_A_UNRESOLVED,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    D01F1_002_EVIDENCE_COMMIT,
    D01F1_002_REPORT_COMMIT,
    FEASIBILITY_BRANCH,
    PREREGISTERED_READER_OPS,
    PRESERVED_MEMTRAP,
    REQUIRED_ARTIFACTS,
    USER_OBSERVED_CUMULATIVE_USD,
    WORK_PACKAGE,
    _projected_compact_bytes,
    assert_feasibility_branch,
    assert_firewalls,
    classify_feasibility,
    config_path,
)
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def test_branch_isolation_and_immutable_g01_reference() -> None:
    pin = assert_feasibility_branch()
    assert pin["branch"] in {FEASIBILITY_BRANCH, ADOPTED_8B_BRANCH}
    assert pin["g01_reference_head"] == D01F1_002_REPORT_COMMIT
    assert pin["evidence_parent"] == D01F1_002_EVIDENCE_COMMIT
    g01 = load_g01_config(g01_config_path())
    assert g01.chassis.backbone.kind == "qwen3"
    assert g01.chassis.backbone.model_id == "Qwen/Qwen3-0.6B"


def test_firewalls_remain_closed() -> None:
    assert_firewalls()
    assert G01_PROMOTED_OFFSET == 61000
    assert MT3_PROMOTED_NAMESPACE_START == 63000
    assert f12_complete_release_freeze_allowed() is False
    assert_promoted_61000_untouched()


def test_preregistered_ops_are_narrow_and_frozen() -> None:
    assert len(PREREGISTERED_READER_OPS) == 3
    assert [op["id"] for op in PREREGISTERED_READER_OPS] == ["OP-A", "OP-B", "OP-C"]
    assert all(op["interface"] == "gated_residual" for op in PREREGISTERED_READER_OPS)
    assert all(op["injection_layer"] == -1 for op in PREREGISTERED_READER_OPS)
    assert all(op["projection"] == "pca_unembed_tied" for op in PREREGISTERED_READER_OPS)


def test_yaml_preserves_canonical_state_and_pins_8b() -> None:
    frozen = load_frozen_reader_config(config_path())
    assert frozen.chassis.work_package == WORK_PACKAGE
    assert frozen.chassis.backbone.kind == "qwen3_8b"
    assert frozen.chassis.backbone.model_id == "Qwen/Qwen3-8B"
    assert frozen.chassis.backbone.revision == "b968826d9c46dd6066d109eabc6255188de91218"
    assert frozen.chassis.backbone.dtype == "bfloat16"
    assert frozen.chassis.backbone.frozen is True
    assert frozen.chassis.episodic.n_slots == CANONICAL_N_SLOTS
    assert frozen.chassis.episodic.key_dim == CANONICAL_E_DIM
    assert frozen.chassis.episodic.value_dim == CANONICAL_E_DIM
    assert frozen.chassis.context.hidden_dim == CANONICAL_S_DIM
    assert frozen.chassis.flags.enable_F is False
    assert frozen.chassis.reader.p_sep_enabled is False
    assert frozen.chassis.flags.enable_trust_gate is False


def test_static_projection_is_not_canonical_and_preserves_e_dim() -> None:
    hidden = 32
    e_dim = 8
    unembed = torch.randn(64, hidden)
    proj = pca_tied_projection(unembed, e_dim=e_dim, seed=0, sample_rows=32)
    vec = torch.randn(hidden)
    down = proj.project_down(vec)
    assert tuple(down.shape) == (e_dim,)
    up = proj.project_up(down)
    assert tuple(up.shape) == (hidden,)
    census = proj.as_census()
    assert census["canonical_state"] is False
    assert census["shared_across_trajectories"] is True
    assert bool(proj.w_down.requires_grad) is False


def test_projected_compact_carrier_under_ceiling() -> None:
    compact = _projected_compact_bytes()
    assert compact["total_logical_bytes"] <= HARD_CEILING_BYTES
    assert compact["total_logical_bytes"] <= 262144
    keys = CANONICAL_N_SLOTS * CANONICAL_E_DIM * 2
    values = CANONICAL_N_SLOTS * CANONICAL_E_DIM * 2
    assert compact["E.keys"] == keys
    assert compact["E.values"] == values


def test_classification_tree_is_frozen() -> None:
    kwargs = {
        "inference_ok": True,
        "sidecar_ok": True,
        "f02_selective": True,
        "e_ok": True,
        "cpsi_ok": True,
        "s_blocking": False,
        "carrier_bytes": 133632,
        "hidden_carrier": False,
        "serving_unresolved": True,
    }
    assert classify_feasibility(**kwargs) == CLASS_A_UNRESOLVED
    assert classify_feasibility(**{**kwargs, "serving_unresolved": False}) == CLASS_A
    assert classify_feasibility(**{**kwargs, "hidden_carrier": True}) == CLASS_G
    assert classify_feasibility(**{**kwargs, "carrier_bytes": 262145}) == CLASS_F
    assert classify_feasibility(**{**kwargs, "s_blocking": True}) == CLASS_F
    assert classify_feasibility(**{**kwargs, "sidecar_ok": False}) == CLASS_B
    assert classify_feasibility(**{**kwargs, "f02_selective": False}) == CLASS_C
    assert classify_feasibility(**{**kwargs, "e_ok": False}) == CLASS_D
    assert classify_feasibility(**{**kwargs, "cpsi_ok": False}) == CLASS_E


def test_preserved_memtrap_and_accounting_constants() -> None:
    assert PRESERVED_MEMTRAP["Qwen3-0.6B"]["delta_t_minus_n"] == pytest.approx(0.00546875)
    assert PRESERVED_MEMTRAP["Qwen3-0.6B"]["supported"] is False
    assert PRESERVED_MEMTRAP["Qwen3-1.7B"]["delta_t_minus_n"] == pytest.approx(-0.02578125)
    assert PRESERVED_MEMTRAP["Qwen3-8B"]["delta_t_minus_n"] == pytest.approx(-0.15859375)
    assert PRESERVED_MEMTRAP["Qwen3-8B"]["supported"] is True
    assert PRESERVED_MEMTRAP["Qwen3-30B-A3B-Instruct-2507"]["supported"] is True
    assert USER_OBSERVED_CUMULATIVE_USD == 42.34
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
    assert "manifest.json" in REQUIRED_ARTIFACTS
    assert len(REQUIRED_ARTIFACTS) == 16


def test_canonical_g01_yaml_not_rewritten_to_8b() -> None:
    g01 = load_g01_config(g01_config_path())
    assert g01.chassis.backbone.kind == "qwen3"
    assert g01.chassis.backbone.kind != "qwen3_8b"
    assert g01.chassis.episodic.key_dim == 1024
