from __future__ import annotations

from dataclasses import replace

import torch

from pom_resa_full.chassis import build_chassis
from pom_resa_full.config import WriterSpec, load_frozen_reader_config, load_phase_e_config
from pom_resa_full.interventions.slot_swap import assert_untouched_slots
from pom_resa_full.memory.admission import AlwaysWriteAdmission
from pom_resa_full.memory.consolidator import FixedRawCommit
from pom_resa_full.memory.sparse_router import IndependentScoreTopKRouter
from pom_resa_full.paths import repo_root
from pom_resa_full.state.sanitation import WriteProposal
from pom_resa_full.state.schema import empty_episodic
from pom_resa_full.training.curriculum import BindingEvent, cue_ids


def _tiny_e_config():
    frozen = load_frozen_reader_config(repo_root() / "configs" / "resa_full" / "frozen_reader.yaml")
    flags = replace(frozen.chassis.flags, enable_E=True, enable_admission=True)
    reader = replace(frozen.chassis.reader, address_mode="cosine_top1_v1")
    episodic = replace(frozen.chassis.episodic, n_slots=8)
    return replace(
        frozen.chassis, flags=flags, reader=reader, episodic=episodic, work_package="F03"
    )


def test_phase_e_yaml_loads_e_only() -> None:
    cfg = load_phase_e_config(repo_root() / "configs" / "resa_full" / "phase_e.yaml")
    assert cfg.chassis.flags.enable_E is True
    assert cfg.chassis.flags.enable_S is False
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.flags.enable_Cpsi is False
    assert cfg.chassis.flags.enable_admission is True
    assert cfg.chassis.flags.enable_retention is False
    assert cfg.writer.kind == "sparse_routed_kv"
    assert cfg.comparator.kind == "gmem_matched"
    assert cfg.direct_eopt.enabled is False
    assert cfg.chassis.reader.address_mode == "cosine_top1_v1"
    assert max(cfg.curriculum.n_bindings) <= cfg.chassis.episodic.n_slots


def test_fixed_raw_commit_untouched_slots_byte_identical() -> None:
    e = empty_episodic(n_slots=4, key_dim=8, value_dim=8)
    from pom_resa_full.state.schema import IntegratedMemoryState

    state = IntegratedMemoryState(E=e, work_package="F03")
    before = e.clone()
    key = torch.ones(8)
    value = torch.full((8,), 2.0)
    proposal = WriteProposal(
        candidate_keys=key.unsqueeze(0),
        candidate_values=value.unsqueeze(0),
        selected_slots=(1,),
    )
    after = FixedRawCommit().commit(state, proposal)
    assert after.E is not None
    assert_untouched_slots(before, after.E, touched={1})
    assert float(after.E.occupancy[1].item()) == 1.0


def test_always_write_passes_proposal() -> None:
    proposal = WriteProposal(selected_slots=(0,))
    assert AlwaysWriteAdmission().admit(proposal).selected_slots == (0,)


def test_sparse_writer_one_shot_after_hard_boundary() -> None:
    cfg = _tiny_e_config()
    chassis = build_chassis(cfg, writer_spec=WriterSpec(value_scale=50.0, top_k=1))
    assert isinstance(chassis.router, IndependentScoreTopKRouter)
    events = (
        BindingEvent(cue_token=8, answer_token=24),
        BindingEvent(cue_token=9, answer_token=25),
    )
    chassis.reset_episodic()
    for event in events:
        before = chassis.state.E.clone() if chassis.state.E is not None else None
        out = chassis.write_binding(cue_ids(event), event.answer_token)
        assert out.sanitation.ok
        assert chassis.state.E is not None
        if before is not None:
            assert_untouched_slots(
                before, chassis.state.E, touched=set(out.trace.write.selected_slots)
            )
        chassis.hard_boundary()
    correct = 0
    for event in events:
        logits = chassis.probe(cue_ids(event))
        pred = int(logits[0, -1].argmax().item())
        correct += int(pred == event.answer_token)
    assert correct == 2
    chassis.decoder.assert_still_frozen()
    assert chassis.decoder.parameter_counts()["trainable"] == 0
    assert chassis.hidden_carrier_scan() == []


def test_empty_slots_remain_zero_after_partial_fill() -> None:
    cfg = _tiny_e_config()
    chassis = build_chassis(cfg, writer_spec=WriterSpec(value_scale=50.0))
    chassis.reset_episodic()
    chassis.write_binding(cue_ids(BindingEvent(cue_token=8, answer_token=24)), 24)
    assert chassis.state.E is not None
    occupied = int((chassis.state.E.occupancy > 0).sum().item())
    assert occupied == 1
    zeros = chassis.state.E.occupancy <= 0
    assert torch.equal(chassis.state.E.keys[zeros], torch.zeros_like(chassis.state.E.keys[zeros]))
