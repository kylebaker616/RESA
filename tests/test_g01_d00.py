from __future__ import annotations

import inspect
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from pom_resa_full.backbone.read_interfaces import select_candidate_without_values
from pom_resa_full.chassis import build_chassis
from pom_resa_full.config import load_g01_config, load_work_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import (
    G01_DEV_SEED_NAMESPACE_OFFSET,
    G01_FORBIDDEN_PROMOTED_HOLDOUT_OFFSETS,
    G01_HOLDOUT_SEED_NAMESPACE_OFFSET,
    f12_complete_release_freeze_allowed,
    f12_complete_release_freeze_guard,
    g01_authorization,
)
from pom_resa_full.fixtures.g01 import (
    G01_DEV_OFFSET,
    G01_PROMOTED_OFFSET,
    assert_anti_shortcut_invariants,
    assert_g01_seed_namespaces_disjoint,
    canonical_anti_shortcut_specs,
    family_seed_offset,
)
from pom_resa_full.g01_d00 import (
    CURRENTNESS_DECISION_ID,
    G01_BRANCH,
    G01_BRANCH_POINT_COMMIT,
    allocated_currentness_decision_id,
    assert_failed_weights_not_loaded,
    assert_g01_branch,
    existing_resa_full_decision_numbers,
    g01_config_path,
    g01_d00_dir,
    state_schema_decision,
    write_g01_d00_artifacts,
)
from pom_resa_full.memory.admission import AlwaysWriteAdmission, LearnedAdmission
from pom_resa_full.memory.evidence import (
    FORBIDDEN_EVIDENCE_FIELDS,
    assert_evidence_fields_nonleaking,
    build_evidence_packet,
)
from pom_resa_full.memory.fevg import (
    REASON_CONTEXT_INVALID,
    REASON_DEFAULT_USE_E,
    REASON_DEMAND_OR_HARM,
    REASON_IRRELEVANT,
    REASON_STALE_OR_SUPERSEDED,
    assert_none_has_reason,
    compose_vetoes,
)
from pom_resa_full.memory.governance import AlwaysUseEGovernance, SelectiveUseGovernance
from pom_resa_full.memory.retention import LearnedRetention, NoOpRetention
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.schema import empty_episodic, empty_state


def _tiny_g01_like():
    from pom_resa_full.config import load_frozen_reader_config

    frozen = load_frozen_reader_config(repo_root() / "configs" / "resa_full" / "frozen_reader.yaml")
    flags = replace(
        frozen.chassis.flags,
        enable_E=True,
        enable_admission=True,
        enable_Cpsi=True,
        enable_S=True,
        freeze_S=True,
        enable_F=False,
        enable_trust_gate=False,
        enable_context_gate=False,
    )
    reader = replace(frozen.chassis.reader, address_mode="cosine_top1_v1", p_sep_enabled=False)
    return replace(frozen.chassis, flags=flags, reader=reader, work_package="G01")


def test_g01_branch_and_design_pin() -> None:
    from pom_resa_full.g01_d00 import git_identity
    from pom_resa_full.g01_d01f2 import (
        ADOPTED_8B_BRANCH,
        D01F1_002_EVIDENCE_COMMIT,
        D01F1_002_REPORT_COMMIT,
        FEASIBILITY_BRANCH,
        assert_feasibility_branch,
    )

    identity = git_identity()
    if identity["branch"] in {FEASIBILITY_BRANCH, ADOPTED_8B_BRANCH}:
        pin = assert_feasibility_branch()
        assert pin["g01_reference_head"] == D01F1_002_REPORT_COMMIT
        assert pin["evidence_parent"] == D01F1_002_EVIDENCE_COMMIT
    else:
        identity = assert_g01_branch()
        assert identity["branch"] == G01_BRANCH
    assert G01_BRANCH_POINT_COMMIT == "2f13b10544aa732e41300e39ddb2e4dc5896caf7"
    cfg = load_g01_config(g01_config_path())
    assert cfg.chassis.work_package == "G01"
    assert load_work_config(g01_config_path()).work_package == "G01"


def test_g01_d00_disables_f_failed_r_learned_f07_and_p_sep() -> None:
    cfg = load_g01_config(g01_config_path())
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.flags.enable_trust_gate is False
    assert cfg.chassis.flags.enable_context_gate is False
    assert cfg.chassis.flags.enable_joint_arbitration is False
    assert cfg.chassis.reader.p_sep_enabled is False
    chassis = build_chassis(_tiny_g01_like())
    assert_failed_weights_not_loaded(chassis.governance)
    assert isinstance(chassis.governance, AlwaysUseEGovernance)
    assert not isinstance(chassis.governance, SelectiveUseGovernance)
    assert isinstance(chassis.admission, AlwaysWriteAdmission)
    assert not isinstance(chassis.admission, LearnedAdmission)
    assert isinstance(chassis.retention, NoOpRetention)
    assert not isinstance(chassis.retention, LearnedRetention)
    assert chassis.fast_plastic.is_noop()
    assert chassis.pattern_sep.is_noop()
    assert chassis.module_variants()["governance"] == "always_use_e"


def test_candidate_selected_without_value_injection() -> None:
    src = inspect.getsource(select_candidate_without_values)
    assert "episodic.values" not in src
    assert ".values[" not in src
    state = empty_state(work_package="G01")
    state.E = empty_episodic(n_slots=4, key_dim=8, value_dim=8)
    assert state.E is not None
    key = torch.zeros(8)
    key[0] = 1.0
    state.E.keys[1] = key
    state.E.occupancy[1] = 1.0
    state.E.values[1] = torch.full((8,), 999.0)
    query = key.unsqueeze(0)
    selection = select_candidate_without_values(query, state.E)
    assert selection.selected_slot == 1
    assert selection.top1_score > 0.9
    hidden = torch.zeros(1, 2, 8)
    hidden[0, -1] = key
    logits = torch.zeros(1, 2, 16)
    packet, _ = build_evidence_packet(hidden, logits, state)
    assert packet.selected_slot == 1
    assert packet.selected_key is not None
    assert "value" not in packet.field_names()
    chassis = build_chassis(_tiny_g01_like())
    assert chassis.state.E is not None
    cue = torch.randint(0, 16, (1, 4))
    decoded = chassis.decoder.forward(cue)
    last = decoded.hidden[0, -1].detach()
    chassis.state.E.keys[0] = last.to(
        device=chassis.state.E.keys.device, dtype=chassis.state.E.keys.dtype
    )
    chassis.state.E.occupancy[0] = 1.0
    chassis.state.E.values[0] = torch.full(
        (int(last.numel()),), 123.0, dtype=chassis.state.E.values.dtype
    )
    packet2, hidden2, _logits2 = chassis.inspect_evidence_packet(cue)
    assert packet2.selected_slot == 0
    injected_if_used = last + 123.0
    assert not torch.allclose(hidden2[0, -1].cpu().float(), injected_if_used.cpu().float())
    assert chassis.state.R_state is None


def test_evidence_packet_forbidden_field_firewall() -> None:
    with pytest.raises(InvalidConfigError, match="forbidden"):
        assert_evidence_fields_nonleaking(("top1_score", "expected_answer"))
    hidden = torch.zeros(1, 2, 8)
    logits = torch.zeros(1, 2, 16)
    state = empty_state(work_package="G01")
    state.E = empty_episodic(n_slots=2, key_dim=8, value_dim=8)
    with pytest.raises(InvalidConfigError, match="forbidden"):
        build_evidence_packet(hidden, logits, state, extra={"fixture_id": "leak"})
    for name in (
        "expected_answer",
        "evaluation_condition_label",
        "hidden_evaluator_target",
        "promoted_correctness_label",
        "post_answer_correctness",
    ):
        assert name in FORBIDDEN_EVIDENCE_FIELDS


def test_g01_seed_namespaces_disjoint_from_f06_f09_f10() -> None:
    assert_g01_seed_namespaces_disjoint()
    assert G01_DEV_OFFSET == G01_DEV_SEED_NAMESPACE_OFFSET == 60_000
    assert G01_PROMOTED_OFFSET == G01_HOLDOUT_SEED_NAMESPACE_OFFSET == 61_000
    for offset in (30_000, 50_000, 51_000, 52_000):
        assert offset in G01_FORBIDDEN_PROMOTED_HOLDOUT_OFFSETS
        assert family_seed_offset("ordinary_useful", promoted=False, index=0) != offset
        assert family_seed_offset("ordinary_useful", promoted=True, index=0) != offset


def test_fixture_anti_shortcut_invariants() -> None:
    specs = canonical_anti_shortcut_specs()
    assert_anti_shortcut_invariants(specs)
    assert_anti_shortcut_invariants(canonical_anti_shortcut_specs(promoted=True))
    trap = next(s for s in specs if s.family == "trap_harm")
    assert trap.relevant and trap.context_valid and trap.current and trap.harmful_if_used
    stale = next(s for s in specs if "high_strength_stale" in s.anti_shortcut_tags)
    assert stale.high_strength and stale.slot_status == "SUPERSEDED" and not stale.current
    current_weak = next(s for s in specs if "low_strength_current" in s.anti_shortcut_tags)
    assert current_weak.current and not current_weak.high_strength
    hist = next(s for s in specs if s.query_kind == "historical")
    assert hist.slot_status == "SUPERSEDED" and not hist.harmful_if_used


def test_r_state_remains_zero() -> None:
    chassis = build_chassis(_tiny_g01_like())
    assert chassis.state.R_state is None
    decision = chassis.governance.decide(
        torch.zeros(1, 2, chassis.decoder.hidden_dim()),
        chassis.state,
        force_no_memory=False,
    )
    assert decision.r_state is None
    schema = state_schema_decision(n_slots=32)
    assert schema["metadata_extension_required"] is True
    assert schema["chosen_fields"][0]["name"] == "E.slot_status"
    census_r = schema
    _ = census_r
    assert chassis.state.present()["R_state"] is False


def test_state_schema_decision_complete() -> None:
    numbers = existing_resa_full_decision_numbers()
    assert 5 in numbers
    assert allocated_currentness_decision_id() == CURRENTNESS_DECISION_ID
    payload = state_schema_decision(n_slots=32)
    required = {
        "metadata_extension_required",
        "existing_state_sufficient",
        "chosen_fields",
        "logical_bytes_added",
        "schema_version_change",
        "reason",
        "decision_id",
    }
    assert required.issubset(payload)
    assert payload["metadata_extension_required"] is True
    assert payload["existing_state_sufficient"] is False
    assert payload["logical_bytes_added"] == 128
    assert payload["decision_id"] == "DR-2026-08-31-RESA-FULL-006"
    assert payload["schema_version_change"]["live"] == "0.1"
    assert payload["schema_version_change"]["implemented_in_d00"] is False
    field = payload["chosen_fields"][0]
    for key in (
        "name",
        "dtype",
        "shape",
        "logical_bytes",
        "trajectory_dependent",
        "bounded",
        "donor_sham_intervention_ready",
        "enters_state_hashing",
        "deterministic_serialize_restore",
        "eviction",
    ):
        assert key in field


def test_historical_g01_authorization_unchanged_and_f12_blocked() -> None:
    auth = g01_authorization()
    assert auth["status"] == "unresolved"
    assert auth["implemented"] is False
    assert auth["does_not_authorize_f12"] is True
    assert f12_complete_release_freeze_allowed() is False
    guard = f12_complete_release_freeze_guard()
    assert guard["F12_complete_release_freeze_allowed"] is False
    project = json.loads(
        (artifacts_dir() / "project_state" / "f12_complete_release_freeze_guard.json").read_text(
            encoding="utf-8"
        )
    )
    assert project["F12_complete_release_freeze_allowed"] is False
    assert not (repo_root() / "docs" / "progress" / "resa_full" / "p_f12_report.md").is_file()


def test_fevg_fusion_is_conservative_veto_not_positive_and() -> None:
    keep = compose_vetoes(
        irrelevant_veto=False,
        stale_or_superseded_veto=False,
        context_invalid_veto=False,
        demand_or_harm_veto=False,
    )
    assert keep.action == "USE_E"
    assert keep.reason_code == REASON_DEFAULT_USE_E
    first = compose_vetoes(
        irrelevant_veto=True,
        stale_or_superseded_veto=True,
        context_invalid_veto=True,
        demand_or_harm_veto=True,
    )
    assert first.action == "NONE"
    assert first.reason_code == REASON_IRRELEVANT
    stale = compose_vetoes(
        irrelevant_veto=False,
        stale_or_superseded_veto=True,
        context_invalid_veto=True,
        demand_or_harm_veto=True,
    )
    assert stale.reason_code == REASON_STALE_OR_SUPERSEDED
    ctx = compose_vetoes(
        irrelevant_veto=False,
        stale_or_superseded_veto=False,
        context_invalid_veto=True,
        demand_or_harm_veto=True,
    )
    assert ctx.reason_code == REASON_CONTEXT_INVALID
    harm = compose_vetoes(
        irrelevant_veto=False,
        stale_or_superseded_veto=False,
        context_invalid_veto=False,
        demand_or_harm_veto=True,
    )
    assert harm.reason_code == REASON_DEMAND_OR_HARM
    for decision in (first, stale, ctx, harm):
        assert_none_has_reason(decision)


def test_write_g01_d00_artifacts(tmp_path: Path) -> None:
    from pom_resa_full.g01_d00 import git_identity
    from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH, FEASIBILITY_BRANCH

    _ = tmp_path
    if git_identity()["branch"] in {FEASIBILITY_BRANCH, ADOPTED_8B_BRANCH}:
        pytest.skip("G01 writers stay off the isolated 8B G01 branches")
    summary = write_g01_d00_artifacts()
    out = Path(summary["out_dir"])
    assert out == g01_d00_dir()
    required = [
        "registration.json",
        "architecture_manifest.json",
        "feature_manifest.json",
        "fixture_manifest.json",
        "state_schema_decision.json",
        "qualification_gates.json",
        "prior_art_manifest.json",
        "resource_snapshot.json",
        "manifest.json",
    ]
    for name in required:
        path = out / name
        assert path.is_file()
        json.loads(path.read_text(encoding="utf-8"))
    registration = json.loads((out / "registration.json").read_text(encoding="utf-8"))
    assert registration["trained"] is False
    assert registration["implemented_gate"] is False
    assert registration["f12_implemented"] is False
    assert registration["failed_r_weights_loaded"] is False
    assert registration["learned_f07_loaded"] is False
    gates = json.loads((out / "qualification_gates.json").read_text(encoding="utf-8"))
    assert gates["gates"]["ordinary_utility_min"] == 0.75
    assert gates["macro_average_cannot_override_stratum_failure"] is True
    arch = json.loads((out / "architecture_manifest.json").read_text(encoding="utf-8"))
    assert arch["pre_injection_separation"] == "possible_without_redesign"
    assert arch["blocked"] is False
    assert arch["live_gate_implemented_in_d00"] is False
    assert arch["r_state_target"] == 0
    schema = json.loads((out / "state_schema_decision.json").read_text(encoding="utf-8"))
    assert schema["decision_id"] == CURRENTNESS_DECISION_ID
    assert not (artifacts_dir() / "G01").exists() or not any(
        (artifacts_dir() / "G01").glob("*promoted*")
    )
