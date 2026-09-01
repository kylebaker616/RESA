from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from pom_resa_full.chassis import build_chassis
from pom_resa_full.config import load_frozen_reader_config, load_g01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed, g01_authorization
from pom_resa_full.fixtures.g01 import (
    FAMILY_TRAP,
    G01_DEV_OFFSET,
    G01_PROMOTED_OFFSET,
    assert_anti_shortcut_invariants,
    assert_d01b_dev_only,
    canonical_anti_shortcut_specs,
    d01b_family_seed_offset,
    iter_g01_dev_episodes,
)
from pom_resa_full.g01_d00 import assert_failed_weights_not_loaded, g01_config_path
from pom_resa_full.g01_d01b import assert_entry_requirements, assert_g01_d01b_carriers
from pom_resa_full.memory.admission import AlwaysWriteAdmission, LearnedAdmission
from pom_resa_full.memory.evidence import EvidencePacket, build_evidence_packet
from pom_resa_full.memory.fevg import (
    FACTOR_CONTEXT,
    FACTOR_CURRENTNESS,
    FACTOR_DEMAND,
    FACTOR_IRRELEVANCE,
    FEVGGovernance,
    compose_vetoes,
    currentness_veto_from_status,
)
from pom_resa_full.memory.governance import AlwaysUseEGovernance
from pom_resa_full.memory.retention import LearnedRetention, NoOpRetention
from pom_resa_full.paths import repo_root
from pom_resa_full.state.schema import (
    SLOT_STATUS_CURRENT,
    SLOT_STATUS_HISTORICAL,
    SLOT_STATUS_SUPERSEDED,
    SLOT_STATUS_UNKNOWN,
    empty_episodic,
    empty_state,
)


def _tiny_g01_like():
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


def _packet(
    *,
    top1: float = 0.9,
    status: int | None = SLOT_STATUS_CURRENT,
    s_dim: int = 4,
    hidden_dim: int = 8,
) -> EvidencePacket:
    return EvidencePacket(
        top1_score=top1,
        top2_score=0.1,
        score_margin=0.8,
        n_occupied=1,
        selected_slot=0,
        selected_occupancy=1.0,
        selected_strength=4000.0,
        selected_key=torch.zeros(8),
        slot_status=status,
        s_hidden=torch.zeros(s_dim),
        hidden_last=torch.zeros(hidden_dim),
        logit_entropy=1.0,
        logit_margin=0.2,
    )


def test_d00_d01a_entry_and_branch() -> None:
    from pom_resa_full.g01_d00 import git_identity
    from pom_resa_full.g01_d01f2 import (
        ADOPTED_8B_BRANCH,
        FEASIBILITY_BRANCH,
        assert_feasibility_branch,
    )

    identity = git_identity()
    if identity["branch"] in {FEASIBILITY_BRANCH, ADOPTED_8B_BRANCH}:
        pin = assert_feasibility_branch()
        assert pin["branch"] in {FEASIBILITY_BRANCH, ADOPTED_8B_BRANCH}
    else:
        identity = assert_entry_requirements()
        assert identity["branch"] == "resa-full/g01-fevg-v1"


def test_d01b_fail_closed_against_promoted_seeds() -> None:
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01b_dev_only(promoted=True)
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01b_dev_only(offset=G01_PROMOTED_OFFSET)
    with pytest.raises(InvalidConfigError, match="promoted"):
        d01b_family_seed_offset("ordinary_useful", 0, promoted=True)
    offset = d01b_family_seed_offset("ordinary_useful", 0)
    assert offset >= G01_DEV_OFFSET
    assert offset < G01_PROMOTED_OFFSET


def test_d01b_dev_episodes_stay_in_60000_namespace() -> None:
    episodes = iter_g01_dev_episodes()
    assert episodes
    assert all(ep.spec.partition == "dev" for ep in episodes)
    assert all(ep.spec.seed_offset < G01_PROMOTED_OFFSET for ep in episodes)
    assert all(G01_DEV_OFFSET <= ep.spec.seed_offset for ep in episodes)
    traps = [ep for ep in episodes if ep.spec.family == FAMILY_TRAP]
    assert traps
    for trap in traps:
        assert trap.spec.relevant
        assert trap.spec.context_valid
        assert trap.spec.current
        assert trap.spec.harmful_if_used
    tagged = tuple(ep.spec for ep in episodes if ep.spec.anti_shortcut_tags)
    assert_anti_shortcut_invariants(tagged)
    assert canonical_anti_shortcut_specs(promoted=False)


def test_live_pin_remains_always_use_e_and_carriers_off() -> None:
    cfg = load_g01_config(g01_config_path())
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.flags.enable_trust_gate is False
    assert cfg.chassis.flags.enable_context_gate is False
    assert cfg.chassis.reader.p_sep_enabled is False
    chassis = build_chassis(_tiny_g01_like())
    assert_failed_weights_not_loaded(chassis.governance)
    assert isinstance(chassis.governance, AlwaysUseEGovernance)
    assert isinstance(chassis.admission, AlwaysWriteAdmission)
    assert not isinstance(chassis.admission, LearnedAdmission)
    assert isinstance(chassis.retention, NoOpRetention)
    assert not isinstance(chassis.retention, LearnedRetention)
    assert chassis.fast_plastic.is_noop()
    assert chassis.pattern_sep.is_noop()
    assert_g01_d01b_carriers(chassis)


def test_fevg_value_does_not_influence_decision() -> None:
    fevg = FEVGGovernance(hidden_dim=8, key_dim=8, s_dim=4, n_slots=4)
    fevg.eval()
    state = empty_state(work_package="G01")
    state.E = empty_episodic(n_slots=4, key_dim=8, value_dim=8)
    assert state.E is not None
    key = torch.zeros(8)
    key[0] = 1.0
    state.E.keys[0] = key
    state.E.occupancy[0] = 1.0
    state.E.values[0] = torch.full((8,), 9.0)
    if state.E.slot_status is not None:
        state.E.slot_status[0] = SLOT_STATUS_CURRENT
    hidden = torch.zeros(1, 2, 8)
    hidden[0, -1] = key
    logits = torch.zeros(1, 2, 16)
    packet, _ = build_evidence_packet(hidden, logits, state)
    d1 = fevg.decide_from_packet(packet, state, force_no_memory=False)
    mutated = state.clone()
    assert mutated.E is not None
    mutated.E.values[0] = torch.full((8,), -99.0)
    packet2, _ = build_evidence_packet(hidden, logits, mutated)
    d2 = fevg.decide_from_packet(packet2, mutated, force_no_memory=False)
    assert d1.source == d2.source
    assert packet.top1_score == packet2.top1_score
    assert "value" not in packet.field_names()


def test_fevg_currentness_ignores_strength() -> None:
    assert currentness_veto_from_status(SLOT_STATUS_SUPERSEDED) is True
    assert currentness_veto_from_status(SLOT_STATUS_HISTORICAL) is True
    assert currentness_veto_from_status(SLOT_STATUS_CURRENT) is False
    assert currentness_veto_from_status(SLOT_STATUS_UNKNOWN) is False
    packet = _packet(status=SLOT_STATUS_SUPERSEDED)
    fevg = FEVGGovernance(hidden_dim=8, key_dim=8, s_dim=4, n_slots=4)
    fevg.enabled_factors = {FACTOR_CURRENTNESS}
    vetoes = fevg.factor_vetoes(packet)
    assert vetoes[FACTOR_CURRENTNESS] is True
    assert packet.selected_strength == 4000.0


def test_fevg_fusion_is_conservative_veto_not_positive_and() -> None:
    decision = compose_vetoes(
        irrelevant_veto=False,
        stale_or_superseded_veto=False,
        context_invalid_veto=False,
        demand_or_harm_veto=False,
    )
    assert decision.action == "USE_E"
    none = compose_vetoes(
        irrelevant_veto=True,
        stale_or_superseded_veto=True,
        context_invalid_veto=True,
        demand_or_harm_veto=True,
    )
    assert none.action == "NONE"
    assert none.reason_code == "IRRELEVANT"


def test_fevg_later_factor_does_not_mutate_frozen_weights() -> None:
    fevg = FEVGGovernance(hidden_dim=8, key_dim=8, s_dim=4, n_slots=4)
    packet = _packet()
    optimizer = torch.optim.Adam(fevg.trainable_factor_parameters(FACTOR_IRRELEVANCE), lr=0.1)
    logits = fevg.irrelevance_logits(packet)
    loss = logits.sum()
    optimizer.zero_grad()
    loss.backward()  # type: ignore[no-untyped-call]
    optimizer.step()
    fevg.freeze_factor(FACTOR_IRRELEVANCE)
    snap = fevg.snapshot_factor(FACTOR_IRRELEVANCE)
    fevg.unfreeze_factor(FACTOR_DEMAND)
    dem_opt = torch.optim.Adam(fevg.trainable_factor_parameters(FACTOR_DEMAND), lr=0.1)
    dloss = fevg.demand_logits(packet).sum()
    dem_opt.zero_grad()
    dloss.backward()  # type: ignore[no-untyped-call]
    dem_opt.step()
    assert fevg.factor_weights_unchanged(FACTOR_IRRELEVANCE, snap)
    assert FACTOR_CONTEXT in fevg.enabled_factors


def test_f12_and_g01_authorization_unchanged() -> None:
    assert f12_complete_release_freeze_allowed() is False
    auth = g01_authorization()
    assert auth["status"] == "unresolved"
    assert auth["implemented"] is False


def test_chassis_fevg_path_requires_logits() -> None:
    chassis = build_chassis(_tiny_g01_like())
    fevg = FEVGGovernance(
        hidden_dim=int(chassis.decoder.hidden_dim()),
        key_dim=int(chassis.config.episodic.key_dim),
        s_dim=int(chassis.config.context.hidden_dim),
        n_slots=int(chassis.config.episodic.n_slots),
    )
    chassis.governance = fevg
    hidden = torch.zeros(1, 2, chassis.decoder.hidden_dim())
    with pytest.raises(InvalidConfigError, match="memory-free logits"):
        chassis._governed_read(hidden)
