from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from pom_resa_full.chassis import build_chassis
from pom_resa_full.config import (
    ConsolidatorSpec,
    WriterSpec,
    load_frozen_reader_config,
    load_phase_c_config,
    load_phase_e_config,
)
from pom_resa_full.errors import CanonicalStateError, InvalidConfigError
from pom_resa_full.interventions.slot_swap import assert_untouched_slots
from pom_resa_full.memory.consolidator import (
    FixedRawCommit,
    LearnedBoundaryConsolidator,
    occupied_key_cosines,
)
from pom_resa_full.memory.provenance import ResearchProvenanceStore
from pom_resa_full.paths import repo_root
from pom_resa_full.state.sanitation import WriteProposal
from pom_resa_full.state.schema import IntegratedMemoryState, empty_episodic
from pom_resa_full.training.curriculum import BindingEvent, cue_ids


def _tiny_cpsi_config():
    frozen = load_frozen_reader_config(repo_root() / "configs" / "resa_full" / "frozen_reader.yaml")
    flags = replace(frozen.chassis.flags, enable_E=True, enable_admission=True, enable_Cpsi=True)
    reader = replace(frozen.chassis.reader, address_mode="cosine_top1_v1")
    episodic = replace(frozen.chassis.episodic, n_slots=8)
    return replace(
        frozen.chassis, flags=flags, reader=reader, episodic=episodic, work_package="F04"
    )


def test_phase_c_yaml_loads_cpsi_on() -> None:
    cfg = load_phase_c_config(repo_root() / "configs" / "resa_full" / "phase_c.yaml")
    assert cfg.chassis.flags.enable_Cpsi is True
    assert cfg.chassis.flags.enable_E is True
    assert cfg.chassis.flags.enable_S is False
    assert cfg.chassis.reader.address_mode == "cosine_top1_v1"
    assert cfg.chassis.reader.p_sep_enabled is False
    assert cfg.consolidator.kind == "learned_boundary"
    assert cfg.consolidator.init == "near_raw_commit"
    assert cfg.consolidator.allow_global_rewrite is False
    assert cfg.consolidator.match_min_cosine == 0.9995
    assert cfg.training.freeze_router is True
    assert cfg.curriculum.include_revision is True


def test_phase_e_still_rejects_cpsi(tmp_path) -> None:
    import yaml

    raw = yaml.safe_load(
        (repo_root() / "configs" / "resa_full" / "phase_e.yaml").read_text(encoding="utf-8")
    )
    raw["flags"]["enable_Cpsi"] = True
    path = tmp_path / "bad_phase_e.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(InvalidConfigError, match="enable_Cpsi must be false"):
        load_phase_e_config(path)


def test_cpsi_novel_write_matches_raw_commit_untouched() -> None:
    e = empty_episodic(n_slots=4, key_dim=8, value_dim=8)
    state = IntegratedMemoryState(E=e, work_package="F04")
    key = torch.ones(8)
    value = torch.full((8,), 2.0)
    proposal = WriteProposal(
        candidate_keys=key.unsqueeze(0),
        candidate_values=value.unsqueeze(0),
        selected_slots=(1,),
    )
    raw = FixedRawCommit().commit(state.clone(), proposal)
    cpsi = LearnedBoundaryConsolidator(match_scale=400.0, match_bias=-398.0)
    learned = cpsi.commit(state.clone(), proposal)
    assert raw.E is not None and learned.E is not None
    assert torch.equal(raw.E.keys, learned.E.keys)
    assert torch.equal(raw.E.values, learned.E.values)
    assert_untouched_slots(e, learned.E, touched={1})
    assert cpsi.last_report.revision is False


def test_cpsi_same_key_overwrites_matched_slot_only() -> None:
    e = empty_episodic(n_slots=4, key_dim=8, value_dim=8)
    e.keys[0] = torch.ones(8)
    e.values[0] = torch.full((8,), 3.0)
    e.occupancy[0] = 1.0
    e.strength[0] = 1.0
    before = e.clone()
    state = IntegratedMemoryState(E=e, work_package="F04")
    new_v = torch.full((8,), 9.0)
    proposal = WriteProposal(
        candidate_keys=torch.ones(8).unsqueeze(0),
        candidate_values=new_v.unsqueeze(0),
        selected_slots=(2,),
    )
    cpsi = LearnedBoundaryConsolidator(match_scale=400.0, match_bias=-398.0)
    after = cpsi.commit(state, proposal)
    assert after.E is not None
    assert cpsi.last_report.revision is True
    assert cpsi.last_report.touched_slots == (0,)
    assert_untouched_slots(before, after.E, touched={0})
    assert torch.equal(after.E.values[0].cpu(), new_v)
    assert float(after.E.occupancy[2].item()) == 0.0
    assert torch.equal(after.E.keys[2].cpu(), torch.zeros(8))


def test_cpsi_does_not_revise_dissimilar_occupied_key() -> None:
    e = empty_episodic(n_slots=4, key_dim=8, value_dim=8)
    e.keys[0] = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0])
    e.values[0] = torch.full((8,), 3.0)
    e.occupancy[0] = 1.0
    e.strength[0] = 1.0
    before = e.clone()
    state = IntegratedMemoryState(E=e, work_package="F04")
    other = torch.tensor([0.0, 1.0, 0, 0, 0, 0, 0, 0])
    proposal = WriteProposal(
        candidate_keys=other.unsqueeze(0),
        candidate_values=torch.full((8,), 9.0).unsqueeze(0),
        selected_slots=(1,),
    )
    cpsi = LearnedBoundaryConsolidator(match_scale=400.0, match_bias=-398.0)
    after = cpsi.commit(state, proposal)
    assert after.E is not None
    assert cpsi.last_report.revision is False
    assert_untouched_slots(before, after.E, touched={1})
    assert torch.equal(after.E.values[0].cpu(), before.values[0].cpu())


def test_cpsi_global_rewrite_fail_closed() -> None:
    e = empty_episodic(n_slots=4, key_dim=4, value_dim=4)
    state = IntegratedMemoryState(E=e, work_package="F04")
    keys = torch.ones(2, 4)
    values = torch.ones(2, 4)
    proposal = WriteProposal(candidate_keys=keys, candidate_values=values, selected_slots=(0, 1))
    cpsi = LearnedBoundaryConsolidator(allow_global_rewrite=False, max_touched=1)
    with pytest.raises(CanonicalStateError, match="global slot rewrite"):
        cpsi.commit(state, proposal)


def test_research_provenance_appends_and_forbids_delete() -> None:
    store = ResearchProvenanceStore()
    store.append({"event": "revision_overwrite", "slot": 0})
    assert store.records[0]["retained"] is True
    with pytest.raises(CanonicalStateError, match="destructive deletion"):
        store.delete(0)
    with pytest.raises(CanonicalStateError, match="clearing provenance"):
        store.clear()


def test_cpsi_provenance_retains_old_slot_hash() -> None:
    e = empty_episodic(n_slots=2, key_dim=4, value_dim=4)
    e.keys[0] = torch.ones(4)
    e.values[0] = torch.full((4,), 2.0)
    e.occupancy[0] = 1.0
    e.strength[0] = 1.0
    state = IntegratedMemoryState(E=e, work_package="F04")
    cpsi = LearnedBoundaryConsolidator()
    proposal = WriteProposal(
        candidate_keys=torch.ones(4).unsqueeze(0),
        candidate_values=torch.full((4,), 5.0).unsqueeze(0),
        selected_slots=(1,),
    )
    cpsi.commit(state, proposal)
    assert cpsi.provenance is not None
    assert len(cpsi.provenance.records) == 1
    assert cpsi.provenance.records[0]["event"] == "revision_overwrite"
    assert cpsi.provenance.records[0]["retained"] is True


def test_same_checkpoint_lesion_swaps_to_raw_commit() -> None:
    cfg = _tiny_cpsi_config()
    chassis = build_chassis(
        cfg, writer_spec=WriterSpec(value_scale=50.0), consolidator_spec=ConsolidatorSpec()
    )
    assert isinstance(chassis.consolidator, LearnedBoundaryConsolidator)
    chassis.lesion_cpsi_to_raw_commit()
    assert isinstance(chassis.consolidator, FixedRawCommit)


def test_tiny_cpsi_revision_changes_probe_answer() -> None:
    cfg = _tiny_cpsi_config()
    chassis = build_chassis(
        cfg, writer_spec=WriterSpec(value_scale=50.0), consolidator_spec=ConsolidatorSpec()
    )
    first = BindingEvent(cue_token=8, answer_token=24)
    second = BindingEvent(cue_token=8, answer_token=40)
    chassis.reset_episodic()
    chassis.write_binding(cue_ids(first), first.answer_token)
    chassis.hard_boundary()
    before = chassis.state.E.clone() if chassis.state.E is not None else None
    out = chassis.write_binding(cue_ids(second), second.answer_token)
    assert chassis.state.E is not None and before is not None
    assert_untouched_slots(before, chassis.state.E, touched=set(out.trace.write.selected_slots))
    pred = int(chassis.probe(cue_ids(second))[0, -1].argmax().item())
    assert pred == second.answer_token
    occupied = int((chassis.state.E.occupancy > 0).sum().item())
    assert occupied == 1


def test_occupied_cosine_masks_empty_slots() -> None:
    e = empty_episodic(n_slots=3, key_dim=4, value_dim=4)
    e.keys[1] = torch.ones(4)
    e.occupancy[1] = 1.0
    cos = occupied_key_cosines(torch.ones(4), e)
    assert float(cos[0].item()) == -1.0
    assert float(cos[2].item()) == -1.0
    assert float(cos[1].item()) > 0.99
