"""Retention/eviction policy. F01 no-op; F07 capacity-pressure eviction."""

from __future__ import annotations

import torch
from torch import nn

from pom_resa_full.errors import CanonicalStateError, InvalidConfigError
from pom_resa_full.interventions.slot_swap import assert_untouched_slots
from pom_resa_full.memory.admission import (
    CLASS_TO_INDEX,
    MEMORY_CLASSES,
    REPEAT_COSINE,
    STRENGTH_SCALE,
    WriteIntent,
    candidate_max_cosine,
    occupied_indices,
)
from pom_resa_full.memory.contracts import VARIANT_NOOP
from pom_resa_full.state.schema import (
    SLOT_STATUS_UNKNOWN,
    EpisodicState,
    IntegratedMemoryState,
    copy_episodic,
)

CLASS_STRENGTH_BASE: dict[str, float] = {
    "episodic": 1000.0,
    "schema": 2000.0,
    "provenance": 3000.0,
    "rule": 4000.0,
}
SEQ_MODULUS = 1000.0
SLOT_FEATURE_NAMES: tuple[str, ...] = (
    "strength_norm",
    "seq_norm",
    "cosine_to_candidate",
    "class_band_norm",
)
SLOT_FEATURE_DIM = len(SLOT_FEATURE_NAMES)


def n_occupied(state: EpisodicState) -> int:
    return len(occupied_indices(state))


def at_capacity(state: EpisodicState, *, capacity_slots: int) -> bool:
    return n_occupied(state) >= int(capacity_slots)


def next_write_seq(state: EpisodicState) -> float:
    occupied = occupied_indices(state)
    if not occupied:
        return 1.0
    seqs = [float(state.strength[i].item()) % SEQ_MODULUS for i in occupied]
    return 1.0 + max(seqs)


def stamp_strength(state: EpisodicState, slot: int, *, memory_class: str, seq: float) -> None:
    if memory_class not in CLASS_STRENGTH_BASE:
        raise InvalidConfigError(f"unknown memory_class {memory_class!r}")
    value = float(CLASS_STRENGTH_BASE[memory_class] + seq)
    with torch.no_grad():
        state.strength[slot] = value


def evict_slot(state: IntegratedMemoryState, slot: int) -> IntegratedMemoryState:
    """Zero one occupied slot. Untouched slots remain byte-identical."""
    if state.E is None:
        raise CanonicalStateError("evict_slot requires E")
    n = int(state.E.keys.shape[0])
    if slot < 0 or slot >= n:
        raise CanonicalStateError(f"evict slot {slot} out of range for n_slots={n}")
    out = state.clone()
    assert out.E is not None
    before = out.E.clone()
    keys = out.E.keys.clone()
    values = out.E.values.clone()
    occ = out.E.occupancy.clone()
    strength = out.E.strength.clone()
    keys[slot] = 0
    values[slot] = 0
    occ[slot] = 0.0
    strength[slot] = 0.0
    status = None
    if before.slot_status is not None:
        status = before.slot_status.clone()
        status[slot] = SLOT_STATUS_UNKNOWN
    out.E = copy_episodic(
        before,
        keys=keys,
        values=values,
        occupancy=occ,
        strength=strength,
        slot_status=status if status is not None else ...,
    )
    assert_untouched_slots(before, out.E, touched={int(slot)})
    return out


def slot_features(state: EpisodicState, slot: int, *, candidate_key: torch.Tensor) -> torch.Tensor:
    strength = float(state.strength[slot].item())
    seq = strength % SEQ_MODULUS
    band = strength - seq
    cosine = candidate_max_cosine(candidate_key, _single_slot_view(state, slot))
    return torch.tensor(
        [
            strength / STRENGTH_SCALE,
            seq / SEQ_MODULUS,
            cosine,
            band / STRENGTH_SCALE,
        ],
        dtype=torch.float32,
    )


def _single_slot_view(state: EpisodicState, slot: int) -> EpisodicState:
    occ = torch.zeros_like(state.occupancy)
    occ[slot] = 1.0
    status = None
    if state.slot_status is not None:
        status = torch.zeros_like(state.slot_status)
        status[slot] = state.slot_status[slot]
    return copy_episodic(
        state,
        occupancy=occ,
        slot_status=status if status is not None else ...,
    )


class RetentionPolicy:
    name = "retention"
    variant = VARIANT_NOOP
    capacity_slots: int = 32
    last_score: float = 0.0
    last_victim: int | None = None

    def is_noop(self) -> bool:
        return self.variant == VARIANT_NOOP

    def retain(self, state: EpisodicState | None) -> EpisodicState | None:
        raise NotImplementedError

    def select_victim(self, state: EpisodicState, *, candidate_key: torch.Tensor) -> int:
        _ = candidate_key
        occupied = occupied_indices(state)
        if not occupied:
            raise InvalidConfigError("select_victim requires occupied slots")
        self.last_victim = int(occupied[0])
        self.last_score = 0.0
        return int(occupied[0])

    def restamp_on_revision(self) -> bool:
        return False

    def bump_on_probe(self, state: EpisodicState, slot: int) -> None:
        _ = state
        _ = slot


class NoOpRetention(RetentionPolicy):
    """Explicit no-op: clone E unchanged. Not a silent FIFO/random eviction."""

    variant = VARIANT_NOOP

    def retain(self, state: EpisodicState | None) -> EpisodicState | None:
        return state.clone() if state is not None else None


class FIFORetention(RetentionPolicy):
    """Evict oldest first-insert. Cpsi revision does not refresh age."""

    variant = "fifo"

    def __init__(self, *, capacity_slots: int) -> None:
        if capacity_slots < 1:
            raise InvalidConfigError("capacity_slots must be >= 1")
        self.capacity_slots = int(capacity_slots)

    def is_noop(self) -> bool:
        return False

    def retain(self, state: EpisodicState | None) -> EpisodicState | None:
        return state.clone() if state is not None else None

    def restamp_on_revision(self) -> bool:
        return False

    def select_victim(self, state: EpisodicState, *, candidate_key: torch.Tensor) -> int:
        _ = candidate_key
        occupied = occupied_indices(state)
        if not occupied:
            raise InvalidConfigError("FIFO victim requires occupied slots")
        seqs = [(float(state.strength[i].item()) % SEQ_MODULUS, i) for i in occupied]
        seqs.sort()
        victim = int(seqs[0][1])
        self.last_victim = victim
        self.last_score = float(seqs[0][0])
        return victim


class RecencyRetention(RetentionPolicy):
    """Evict least-recently written/revised. Refresh age on every write to a slot."""

    variant = "recency"

    def __init__(self, *, capacity_slots: int) -> None:
        if capacity_slots < 1:
            raise InvalidConfigError("capacity_slots must be >= 1")
        self.capacity_slots = int(capacity_slots)

    def is_noop(self) -> bool:
        return False

    def retain(self, state: EpisodicState | None) -> EpisodicState | None:
        return state.clone() if state is not None else None

    def restamp_on_revision(self) -> bool:
        return True

    def bump_on_probe(self, state: EpisodicState, slot: int) -> None:
        if float(state.occupancy[slot].item()) <= 0.0:
            return
        seq = next_write_seq(state)
        current = float(state.strength[slot].item())
        band = current - (current % SEQ_MODULUS)
        with torch.no_grad():
            state.strength[slot] = band + seq

    def select_victim(self, state: EpisodicState, *, candidate_key: torch.Tensor) -> int:
        _ = candidate_key
        occupied = occupied_indices(state)
        if not occupied:
            raise InvalidConfigError("recency victim requires occupied slots")
        seqs = [(float(state.strength[i].item()) % SEQ_MODULUS, i) for i in occupied]
        seqs.sort()
        victim = int(seqs[0][1])
        self.last_victim = victim
        self.last_score = float(seqs[0][0])
        return victim


class WeakestRetention(RetentionPolicy):
    """Evict lowest typed strength. Rules/provenance outrank episodic."""

    variant = "weakest"

    def __init__(self, *, capacity_slots: int) -> None:
        if capacity_slots < 1:
            raise InvalidConfigError("capacity_slots must be >= 1")
        self.capacity_slots = int(capacity_slots)

    def is_noop(self) -> bool:
        return False

    def retain(self, state: EpisodicState | None) -> EpisodicState | None:
        return state.clone() if state is not None else None

    def restamp_on_revision(self) -> bool:
        return True

    def select_victim(self, state: EpisodicState, *, candidate_key: torch.Tensor) -> int:
        _ = candidate_key
        occupied = occupied_indices(state)
        if not occupied:
            raise InvalidConfigError("weakest victim requires occupied slots")
        ranked = [(float(state.strength[i].item()), i) for i in occupied]
        ranked.sort()
        victim = int(ranked[0][1])
        self.last_victim = victim
        self.last_score = float(ranked[0][0])
        return victim


class RandomRetention(RetentionPolicy):
    """Evict a uniform random occupied slot."""

    variant = "random"

    def __init__(self, *, capacity_slots: int, seed: int = 0) -> None:
        if capacity_slots < 1:
            raise InvalidConfigError("capacity_slots must be >= 1")
        self.capacity_slots = int(capacity_slots)
        self.generator = torch.Generator()
        self.generator.manual_seed(int(seed))

    def is_noop(self) -> bool:
        return False

    def retain(self, state: EpisodicState | None) -> EpisodicState | None:
        return state.clone() if state is not None else None

    def restamp_on_revision(self) -> bool:
        return True

    def select_victim(self, state: EpisodicState, *, candidate_key: torch.Tensor) -> int:
        _ = candidate_key
        occupied = occupied_indices(state)
        if not occupied:
            raise InvalidConfigError("random victim requires occupied slots")
        idx = int(torch.randint(0, len(occupied), (1,), generator=self.generator).item())
        victim = int(occupied[idx])
        self.last_victim = victim
        self.last_score = 0.0
        return victim


class LearnedRetention(RetentionPolicy, nn.Module):
    """Per-slot eviction scorer over E tensors + candidate key. No hidden labels."""

    variant = "learned"

    def __init__(self, *, capacity_slots: int, hidden_dim: int = 16) -> None:
        nn.Module.__init__(self)
        RetentionPolicy.__init__(self)
        if capacity_slots < 1:
            raise InvalidConfigError("capacity_slots must be >= 1")
        self.capacity_slots = int(capacity_slots)
        self.net = nn.Sequential(
            nn.Linear(SLOT_FEATURE_DIM, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def is_noop(self) -> bool:
        return False

    def retain(self, state: EpisodicState | None) -> EpisodicState | None:
        return state.clone() if state is not None else None

    def restamp_on_revision(self) -> bool:
        return True

    def victim_logits(self, state: EpisodicState, *, candidate_key: torch.Tensor) -> torch.Tensor:
        occupied = occupied_indices(state)
        if not occupied:
            raise InvalidConfigError("learned victim requires occupied slots")
        rows = [slot_features(state, slot, candidate_key=candidate_key) for slot in occupied]
        device = next(self.parameters()).device
        mat = torch.stack(rows, dim=0).to(device=device)
        logits = self.net(torch.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)).reshape(-1)
        return torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)

    def select_victim(self, state: EpisodicState, *, candidate_key: torch.Tensor) -> int:
        occupied = occupied_indices(state)
        logits = self.victim_logits(state, candidate_key=candidate_key)
        pick = int(logits.detach().argmax().item())
        victim = int(occupied[pick])
        self.last_victim = victim
        self.last_score = float(torch.sigmoid(logits[pick]).item())
        return victim

    def state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}


def build_retention(kind: str, *, capacity_slots: int, seed: int = 0) -> RetentionPolicy:
    mapping: dict[str, RetentionPolicy] = {
        "fifo": FIFORetention(capacity_slots=capacity_slots),
        "recency": RecencyRetention(capacity_slots=capacity_slots),
        "weakest": WeakestRetention(capacity_slots=capacity_slots),
        "random": RandomRetention(capacity_slots=capacity_slots, seed=seed),
        "learned": LearnedRetention(capacity_slots=capacity_slots),
        "noop": NoOpRetention(),
    }
    if kind not in mapping:
        raise InvalidConfigError(f"unknown retention kind {kind!r}")
    return mapping[kind]


def assert_capacity_bound(state: EpisodicState, *, capacity_slots: int) -> None:
    occupied = n_occupied(state)
    if occupied > int(capacity_slots):
        raise CanonicalStateError(
            f"occupancy {occupied} exceeds capacity_slots {capacity_slots}; saturation unbounded"
        )


def occupancy_bytes(state: EpisodicState) -> int:
    """Logical bytes of occupied slots only (keys+values+occ+str per slot)."""
    n_occ = n_occupied(state)
    if n_occ == 0:
        return 0
    per = (
        int(state.keys[0].numel() * state.keys.element_size())
        + int(state.values[0].numel() * state.values.element_size())
        + int(state.occupancy.element_size())
        + int(state.strength.element_size())
    )
    if state.slot_status is not None:
        per += int(state.slot_status.element_size())
    return n_occ * per


def class_from_strength(strength: float) -> str:
    band = float(strength) - (float(strength) % SEQ_MODULUS)
    inverse = {value: name for name, value in CLASS_STRENGTH_BASE.items()}
    return inverse.get(band, "episodic")


_ = (CLASS_TO_INDEX, MEMORY_CLASSES, REPEAT_COSINE, WriteIntent)
