from __future__ import annotations

import torch

from pom_resa_full.interventions.slot_swap import assert_untouched_slots
from pom_resa_full.memory.consolidator import NoOpConsolidator
from pom_resa_full.memory.episodic_bank import NoOpEpisodicBank
from pom_resa_full.state.fixtures import make_episodic, make_state
from pom_resa_full.state.hashing import hash_tensor
from pom_resa_full.state.sanitation import WriteProposal


def test_noop_consolidator_leaves_slots_byte_identical() -> None:
    state = make_state(with_e=True, seed=15)
    assert state.E is not None
    before = state.E.clone()
    after_state = NoOpConsolidator().commit(state, WriteProposal(candidate_keys=torch.ones(1, 4)))
    assert after_state.E is not None
    assert_untouched_slots(before, after_state.E, touched=set())
    for name, tensor in before.tensor_map().items():
        assert hash_tensor(name, tensor) == hash_tensor(name, after_state.E.tensor_map()[name])


def test_noop_bank_write_is_empty_proposal() -> None:
    bank = NoOpEpisodicBank()
    e = make_episodic(seed=1)
    proposal = bank.propose_write(torch.zeros(1, 8), e)
    assert proposal.candidate_keys is None
    checksums = bank.untouched_checksum(e)
    assert len(checksums) == e.keys.shape[0]
