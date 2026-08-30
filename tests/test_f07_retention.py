from __future__ import annotations

import torch

from pom_resa_full.memory.admission import (
    ADMISSION_FEATURE_NAMES,
    FORBIDDEN_ADMISSION_FEATURES,
    WriteIntent,
    admission_features,
    assert_admission_features_nonleaking,
)
from pom_resa_full.memory.retention import (
    FIFORetention,
    WeakestRetention,
    assert_capacity_bound,
    at_capacity,
    evict_slot,
    n_occupied,
    stamp_strength,
)
from pom_resa_full.state.schema import EpisodicState, IntegratedMemoryState


def _toy_e(*, n_slots: int = 8, dim: int = 4) -> EpisodicState:
    return EpisodicState(
        keys=torch.zeros(n_slots, dim),
        values=torch.zeros(n_slots, dim * 2),
        occupancy=torch.zeros(n_slots),
        strength=torch.zeros(n_slots),
    )


def test_admission_features_exclude_hidden_labels() -> None:
    assert_admission_features_nonleaking()
    assert set(ADMISSION_FEATURE_NAMES) & set(FORBIDDEN_ADMISSION_FEATURES) == set()
    state = _toy_e()
    key = torch.ones(4)
    intent = WriteIntent(write_index=0, n_events=8, memory_class="rule", capacity_slots=4)
    feats = admission_features(key=key, state=state, intent=intent)
    assert int(feats.numel()) == len(ADMISSION_FEATURE_NAMES)
    names = list(ADMISSION_FEATURE_NAMES)
    assert float(feats[names.index("class_rule")].item()) == 1.0
    assert float(feats[names.index("class_episodic")].item()) == 0.0


def test_fifo_evicts_oldest_and_respects_capacity() -> None:
    state = IntegratedMemoryState(E=_toy_e(), work_package="F07")
    assert state.E is not None
    for i in range(4):
        state.E.occupancy[i] = 1.0
        state.E.keys[i, 0] = float(i + 1)
        stamp_strength(state.E, i, memory_class="episodic", seq=float(i + 1))
    policy = FIFORetention(capacity_slots=4)
    assert at_capacity(state.E, capacity_slots=4)
    victim = policy.select_victim(state.E, candidate_key=torch.ones(4))
    assert victim == 0
    state = evict_slot(state, victim)
    assert state.E is not None
    assert n_occupied(state.E) == 3
    assert_capacity_bound(state.E, capacity_slots=4)


def test_weakest_protects_rules_over_episodic() -> None:
    state = IntegratedMemoryState(E=_toy_e(), work_package="F07")
    assert state.E is not None
    state.E.occupancy[0] = 1.0
    stamp_strength(state.E, 0, memory_class="rule", seq=1.0)
    state.E.occupancy[1] = 1.0
    stamp_strength(state.E, 1, memory_class="episodic", seq=2.0)
    state.E.occupancy[2] = 1.0
    stamp_strength(state.E, 2, memory_class="provenance", seq=3.0)
    victim = WeakestRetention(capacity_slots=3).select_victim(state.E, candidate_key=torch.ones(4))
    assert victim == 1
