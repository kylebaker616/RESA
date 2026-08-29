from __future__ import annotations

from pathlib import Path

import torch

from pom_resa_full.interventions.component_swap import swap_component
from pom_resa_full.interventions.slot_swap import assert_untouched_slots, swap_slots
from pom_resa_full.interventions.whole_state import (
    apply_wrong_donor,
    neutralize_state,
    sham_restore,
)
from pom_resa_full.state.fixtures import make_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import states_equal
from pom_resa_full.state.serializer import load_state, save_state


def test_neutralize_drops_optional_classes() -> None:
    state = make_state(with_e=True, with_s=True, with_f=True, with_r=True, seed=5)
    out = neutralize_state(state)
    assert out.E is None and out.S is None and out.F is None and out.R_state is None
    assert out.lineage_parent_hash == hash_state(state)
    assert out.metadata["intervention_id"].startswith("neutralize")


def test_wrong_donor_copies_donor_tensors() -> None:
    recipient = make_state(with_e=True, seed=6)
    donor = make_state(with_e=True, seed=7)
    out = apply_wrong_donor(recipient, donor)
    assert recipient.E is not None and donor.E is not None and out.E is not None
    assert torch.equal(out.E.keys, donor.E.keys)
    assert not torch.equal(out.E.keys, recipient.E.keys)
    assert out.metadata["donor_hash"] == hash_state(donor)


def test_sham_preserves_tensors_and_tags_pair() -> None:
    state = make_state(with_e=True, with_s=True, seed=8)
    out = sham_restore(state, sham_pair_id="pair-1")
    assert state.E is not None and out.E is not None
    assert torch.equal(state.E.keys, out.E.keys)
    assert out.metadata["sham_pair_id"] == "pair-1"


def test_component_swap_e_leaves_s_in_place() -> None:
    recipient = make_state(with_e=True, with_s=True, seed=1)
    donor = make_state(with_e=True, with_s=True, seed=2)
    out = swap_component(recipient, donor, "E")
    assert recipient.S is not None and donor.S is not None and out.S is not None
    assert recipient.E is not None and donor.E is not None and out.E is not None
    assert torch.equal(out.E.keys, donor.E.keys)
    assert torch.equal(out.S.hidden, recipient.S.hidden)


def test_slot_swap_preserves_untouched_slots() -> None:
    state = make_state(with_e=True, seed=12)
    assert state.E is not None
    out = swap_slots(state, 0, 1)
    assert out.E is not None
    assert_untouched_slots(state.E, out.E, touched={0, 1})
    assert torch.equal(out.E.keys[0], state.E.keys[1])
    assert torch.equal(out.E.keys[1], state.E.keys[0])


def test_intervene_cli_neutralize(tmp_path: Path) -> None:
    from pom_resa_full.cli import main

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    save_state(make_state(with_e=True, seed=3), src)
    rc = main(["intervene", "--mode", "neutralize", "--recipient", str(src), "--out", str(dst)])
    assert rc == 0
    restored = load_state(dst)
    assert restored.E is None
    assert not states_equal(load_state(src), restored)
