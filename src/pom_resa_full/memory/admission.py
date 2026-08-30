"""Admission policy. F01 no-op skip; F03 always-write; F07 capacity-aware."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.memory.contracts import VARIANT_NOOP
from pom_resa_full.state.sanitation import WriteProposal
from pom_resa_full.state.schema import EpisodicState

MEMORY_CLASSES: tuple[str, ...] = ("episodic", "schema", "provenance", "rule")
CLASS_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(MEMORY_CLASSES)}

ADMISSION_FEATURE_NAMES: tuple[str, ...] = (
    "occupancy_frac",
    "n_occupied_norm",
    "surprise",
    "nearest_strength_norm",
    "mean_strength_norm",
    "write_index_norm",
    "repeat_proxy",
    "capacity_pressure",
    "class_episodic",
    "class_schema",
    "class_provenance",
    "class_rule",
)
ADMISSION_FEATURE_DIM = len(ADMISSION_FEATURE_NAMES)
FORBIDDEN_ADMISSION_FEATURES: tuple[str, ...] = (
    "answer_token",
    "cue_token",
    "later_probe",
    "later_useful",
    "event_kind",
    "variant",
    "fixture_id",
    "target_label",
    "probe_answer",
)
STRENGTH_SCALE = 5000.0
REPEAT_COSINE = 0.99


@dataclass(frozen=True)
class WriteIntent:
    """Non-leaking write-time context. Must not carry future-probe labels."""

    write_index: int
    n_events: int
    memory_class: str
    capacity_slots: int


def occupied_indices(state: EpisodicState) -> tuple[int, ...]:
    return tuple(
        i for i in range(int(state.occupancy.numel())) if float(state.occupancy[i].item()) > 0.0
    )


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    left = a.detach().float().reshape(-1)
    right = b.detach().float().reshape(-1)
    denom = float(left.norm().clamp_min(1e-12).item() * right.norm().clamp_min(1e-12).item())
    return float((left * right).sum().item()) / denom


def candidate_max_cosine(key: torch.Tensor, state: EpisodicState) -> float:
    occupied = occupied_indices(state)
    if not occupied:
        return 0.0
    best = -1.0
    for slot in occupied:
        best = max(best, _cosine(key, state.keys[slot]))
    return best


def admission_features(
    *,
    key: torch.Tensor,
    state: EpisodicState,
    intent: WriteIntent,
) -> torch.Tensor:
    """Write-time features. No cue/answer/future-probe/event-kind/fixture id."""
    if intent.memory_class not in CLASS_TO_INDEX:
        raise InvalidConfigError(f"unknown memory_class {intent.memory_class!r}")
    n_slots = int(state.occupancy.numel())
    occupied = occupied_indices(state)
    n_occ = len(occupied)
    cap = max(1, int(intent.capacity_slots))
    max_cos = candidate_max_cosine(key, state)
    strengths = [float(state.strength[i].item()) for i in occupied]
    nearest = 0.0
    mean_s = 0.0
    if occupied:
        nearest = max(strengths)
        mean_s = sum(strengths) / float(len(strengths))
    class_oh = [0.0] * len(MEMORY_CLASSES)
    class_oh[CLASS_TO_INDEX[intent.memory_class]] = 1.0
    n_events = max(1, int(intent.n_events))
    feats = [
        float(n_occ) / float(cap),
        float(n_occ) / float(max(1, n_slots)),
        max(0.0, 1.0 - max(0.0, max_cos)),
        nearest / STRENGTH_SCALE,
        mean_s / STRENGTH_SCALE,
        float(intent.write_index) / float(n_events),
        1.0 if max_cos >= REPEAT_COSINE else 0.0,
        1.0 if n_occ >= cap else float(n_occ) / float(cap),
        *class_oh,
    ]
    if len(feats) != ADMISSION_FEATURE_DIM:
        raise InvalidConfigError("admission feature dim mismatch")
    return torch.tensor(feats, dtype=torch.float32)


def assert_admission_features_nonleaking(names: tuple[str, ...] = ADMISSION_FEATURE_NAMES) -> None:
    overlap = set(names) & set(FORBIDDEN_ADMISSION_FEATURES)
    if overlap:
        raise InvalidConfigError("admission features include hidden labels: " + ", ".join(overlap))


class AdmissionPolicy:
    name = "admission"
    variant = VARIANT_NOOP
    last_score: float = 0.0

    def is_noop(self) -> bool:
        return self.variant == VARIANT_NOOP

    def should_admit(self, features: torch.Tensor) -> bool:
        _ = features
        return False

    def admit(self, proposal: WriteProposal) -> WriteProposal:
        raise NotImplementedError


class NoOpAdmission(AdmissionPolicy):
    """Explicit no-op: drop the proposal (do not store). Not a silent always-write."""

    variant = VARIANT_NOOP

    def admit(self, proposal: WriteProposal) -> WriteProposal:
        _ = proposal
        self.last_score = 0.0
        return WriteProposal()


class AlwaysWriteAdmission(AdmissionPolicy):
    """F03 no-pressure policy: admit the proposal unchanged."""

    variant = "always_write"

    def is_noop(self) -> bool:
        return False

    def should_admit(self, features: torch.Tensor) -> bool:
        _ = features
        self.last_score = 1.0
        return True

    def admit(self, proposal: WriteProposal) -> WriteProposal:
        self.last_score = 1.0 if proposal.selected_slots else self.last_score
        return proposal


class RandomAdmission(AdmissionPolicy):
    """Matched-budget random/periodic admission. Seeded Bernoulli."""

    variant = "random"

    def __init__(self, *, p_admit: float = 0.5, seed: int = 0) -> None:
        if p_admit < 0.0 or p_admit > 1.0:
            raise InvalidConfigError("random admission p_admit must be in [0, 1]")
        self.p_admit = float(p_admit)
        self.generator = torch.Generator()
        self.generator.manual_seed(int(seed))

    def is_noop(self) -> bool:
        return False

    def should_admit(self, features: torch.Tensor) -> bool:
        _ = features
        draw = float(torch.rand(1, generator=self.generator).item())
        admitted = draw < self.p_admit
        self.last_score = 1.0 if admitted else 0.0
        return admitted

    def admit(self, proposal: WriteProposal) -> WriteProposal:
        if self.last_score < 0.5:
            return WriteProposal()
        return proposal


class LearnedAdmission(AdmissionPolicy, nn.Module):
    """Stateless MLP over non-leaking write-time features. No R_state."""

    variant = "learned"

    def __init__(self, *, hidden_dim: int = 32, l2_eps: float = 1.0e-12) -> None:
        nn.Module.__init__(self)
        AdmissionPolicy.__init__(self)
        if hidden_dim < 1:
            raise InvalidConfigError("learned admission hidden_dim must be >= 1")
        self.l2_eps = float(l2_eps)
        self.net = nn.Sequential(
            nn.Linear(ADMISSION_FEATURE_DIM, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def is_noop(self) -> bool:
        return False

    def logit(self, features: torch.Tensor) -> torch.Tensor:
        assert_admission_features_nonleaking()
        vec = features.detach().float().reshape(-1)
        if int(vec.numel()) != ADMISSION_FEATURE_DIM:
            raise InvalidConfigError("learned admission feature dim mismatch")
        vec = torch.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        device = next(self.parameters()).device
        out = self.net(vec.to(device=device))
        return torch.nan_to_num(out.reshape(()), nan=0.0, posinf=0.0, neginf=0.0)

    def should_admit(self, features: torch.Tensor) -> bool:
        logit = self.logit(features)
        prob = float(torch.sigmoid(logit).item())
        self.last_score = prob
        return bool(prob >= 0.5)

    def admit(self, proposal: WriteProposal) -> WriteProposal:
        if self.last_score < 0.5:
            return WriteProposal()
        return proposal

    def state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
