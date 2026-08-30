"""Memory governance R.

F01 ships trivial always-NONE / always-use-E policies. F06 activates a
stateless trust/NULL policy: choose NONE/E from current hidden state (via
candidate scores), optional qualified S, and non-leaking occupancy/strength
metadata. Persistent online R_state is forbidden until it is added to the
canonical schema/census.

``force_no_memory`` is a causal override applied at this boundary. When true,
the memory-use result is NONE with zero trust and zero injection strength.
``force_memory`` forces E with unit trust/injection when E is present.
``force_no_memory`` wins if both are set. Overrides do not rewrite R_state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.memory.contracts import VARIANT_NOOP
from pom_resa_full.state.schema import ControllerState, IntegratedMemoryState

SourceChoice = Literal["NONE", "E", "F", "BOTH"]

CONTENT_FEATURE_NAMES: tuple[str, ...] = (
    "max_cosine",
    "mean_cosine",
    "top1_top2_margin",
    "occupancy_frac",
    "max_strength",
    "top1_strength",
    "n_occupied_norm",
    "score_entropy",
)
CONTENT_FEATURE_DIM = len(CONTENT_FEATURE_NAMES)
FORBIDDEN_FEATURE_NAMES: tuple[str, ...] = (
    "answer_token",
    "target_source",
    "variant",
    "schema_id_label",
    "condition_label",
    "fixture_id",
    "harmful_answer",
)
VARIANT_STATELESS_TRUST = "stateless_trust_v1"
VARIANT_RANDOM_GATE = "random_static_p"
VARIANT_STATIC_SCORE = "static_score_threshold"
VARIANT_SELECTIVE_USE = "selective_use_v1"
ALL_SOURCES: tuple[SourceChoice, ...] = ("NONE", "E", "F", "BOTH")
SOURCES_WITHOUT_F: tuple[SourceChoice, ...] = ("NONE", "E")
CONTENT_OK_VARIANTS: frozenset[str] = frozenset({"ordinary", "trap", "conflict"})
CONTEXT_OK_VARIANTS: frozenset[str] = frozenset({"ordinary", "stale", "irrelevant"})


@dataclass(frozen=True)
class GovernanceDecision:
    source: SourceChoice
    trust: float
    injection_strength: float
    r_state: ControllerState | None


def none_decision(r_state: ControllerState | None) -> GovernanceDecision:
    """Declared no-memory result: NONE, zero trust, zero injection."""
    return GovernanceDecision(
        source="NONE",
        trust=0.0,
        injection_strength=0.0,
        r_state=r_state,
    )


def e_decision(r_state: ControllerState | None, *, trust: float = 1.0) -> GovernanceDecision:
    """Use E with the supplied trust; injection strength equals trust."""
    strength = max(0.0, min(1.0, float(trust)))
    return GovernanceDecision(
        source="E",
        trust=strength,
        injection_strength=strength,
        r_state=r_state,
    )


def apply_force_no_memory_override(
    decision: GovernanceDecision, *, force_no_memory: bool
) -> GovernanceDecision:
    """Force NONE at the governance boundary without mutating R_state content."""
    if not force_no_memory:
        return decision
    return none_decision(decision.r_state)


def apply_read_overrides(
    decision: GovernanceDecision,
    state: IntegratedMemoryState,
    *,
    force_no_memory: bool,
    force_memory: bool,
) -> GovernanceDecision:
    """Apply force-no-memory (wins) then force-memory. R_state content is unchanged."""
    r_state = decision.r_state
    if force_no_memory:
        return none_decision(r_state)
    if force_memory:
        if state.E is None:
            return none_decision(r_state)
        return e_decision(r_state, trust=1.0)
    return decision


def assert_force_no_memory_honored(decision: GovernanceDecision, *, force_no_memory: bool) -> None:
    """Fail closed if the causal override did not produce a NONE read result."""
    if not force_no_memory:
        return
    if decision.source != "NONE" or decision.injection_strength != 0.0 or decision.trust != 0.0:
        raise InvalidConfigError(
            "force_no_memory must yield source=NONE with zero trust and injection"
        )


def assert_stateless_r(decision: GovernanceDecision, state: IntegratedMemoryState) -> None:
    """F06 R is stateless. Persistent R_state must be added to the census first."""
    incoming = state.R_state
    outgoing = decision.r_state
    if incoming is None and outgoing is not None:
        raise InvalidConfigError(
            "stateless R created R_state; add R_state to canonical schema/census before continuing"
        )
    if incoming is None and outgoing is None:
        return
    if incoming is not None and outgoing is incoming:
        return
    if incoming is not None and outgoing is not None:
        return
    raise InvalidConfigError("stateless R dropped incoming R_state")


def last_query(hidden: torch.Tensor) -> torch.Tensor:
    """Last-token query used only to score E keys. Transient; not canonical."""
    if hidden.ndim == 3:
        return hidden[:, -1, :]
    if hidden.ndim == 2:
        if hidden.shape[0] == 1:
            return hidden
        return hidden[-1:, :]
    if hidden.ndim == 1:
        return hidden.unsqueeze(0)
    raise InvalidConfigError("governance hidden must be [B,T,D], [B,D], or [D]")


def content_features(
    hidden: torch.Tensor,
    state: IntegratedMemoryState,
    *,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """Non-leaking content/metadata features. No answer, variant, or condition label."""
    from pom_resa_full.backbone.read_interfaces import cosine_matrix, occupied_indices

    device = hidden.device
    zeros = torch.zeros(CONTENT_FEATURE_DIM, dtype=torch.float32, device=device)
    if state.E is None:
        return torch.nan_to_num(zeros, nan=0.0, posinf=0.0, neginf=0.0)
    occupied = occupied_indices(state.E)
    n_slots = int(state.E.keys.shape[0])
    occ_frac = float(len(occupied)) / float(max(1, n_slots))
    zeros[3] = occ_frac
    zeros[6] = float(len(occupied)) / float(max(1, n_slots))
    if not occupied:
        return torch.nan_to_num(zeros, nan=0.0, posinf=0.0, neginf=0.0)
    query = last_query(hidden).to(device=device)
    keys = state.E.keys.to(device=device)
    scores = cosine_matrix(query, keys, eps=eps)[0]
    mask = state.E.occupancy.to(device=device) <= 0
    scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
    finite = scores[torch.isfinite(scores)]
    if finite.numel() == 0:
        return torch.nan_to_num(zeros, nan=0.0, posinf=0.0, neginf=0.0)
    ranked = torch.sort(finite, descending=True).values
    max_cos = float(ranked[0].item())
    mean_cos = float(finite.mean().item())
    margin = float((ranked[0] - ranked[1]).item()) if int(ranked.numel()) > 1 else 0.0
    strength = state.E.strength.to(device=device, dtype=torch.float32)
    occ = state.E.occupancy.to(device=device) > 0
    max_strength = float(strength[occ].max().item()) if bool(occ.any()) else 0.0
    top_slot = int(scores.argmax().item())
    top1_strength = float(strength[top_slot].item())
    temp = 0.1
    weights = torch.softmax(finite.float() / temp, dim=0)
    entropy = float((-(weights * (weights.clamp_min(eps).log())).sum()).item())
    zeros[0] = max_cos
    zeros[1] = mean_cos
    zeros[2] = margin
    zeros[4] = max_strength
    zeros[5] = top1_strength
    zeros[7] = entropy
    return torch.nan_to_num(zeros, nan=0.0, posinf=0.0, neginf=0.0)


def s_features(state: IntegratedMemoryState, *, s_dim: int, device: torch.device) -> torch.Tensor:
    """Qualified S vector or zeros. Schema/condition labels are not concatenated."""
    if s_dim <= 0:
        return torch.zeros(0, dtype=torch.float32, device=device)
    if state.S is None:
        return torch.zeros(s_dim, dtype=torch.float32, device=device)
    hidden = state.S.hidden.detach().float().reshape(-1).to(device=device)
    if int(hidden.numel()) != s_dim:
        raise InvalidConfigError(f"S.hidden dim {int(hidden.numel())} != governance s_dim {s_dim}")
    return torch.nan_to_num(hidden, nan=0.0, posinf=0.0, neginf=0.0)


def governance_features(
    hidden: torch.Tensor,
    state: IntegratedMemoryState,
    *,
    s_dim: int,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """Concatenate content scores, occupancy/strength metadata, and optional S."""
    content = content_features(hidden, state, eps=eps)
    s_vec = s_features(state, s_dim=s_dim, device=content.device)
    if int(s_vec.numel()) == 0:
        return content
    return torch.cat([content, s_vec], dim=0)


def feature_names(*, s_dim: int) -> tuple[str, ...]:
    names = list(CONTENT_FEATURE_NAMES)
    names.extend(f"s_{i}" for i in range(s_dim))
    return tuple(names)


def allowed_source_choices(*, enable_F: bool, f_earned: bool) -> tuple[SourceChoice, ...]:
    """F09 source set. F/BOTH are legal only when F is both enabled and earned."""
    if enable_F and f_earned:
        return ALL_SOURCES
    return SOURCES_WITHOUT_F


def assert_source_allowed(source: str, allowed: tuple[str, ...]) -> None:
    """Fail closed if the policy would select an unearned source (including F)."""
    if source not in allowed:
        raise InvalidConfigError(
            f"source {source!r} is not in the allowed set {allowed}; "
            "F/BOTH are excluded unless F is earned"
        )


def content_ok_target(variant: str) -> int:
    """Supervision for the content head. Never an R input."""
    return int(variant in CONTENT_OK_VARIANTS)


def context_ok_target(variant: str) -> int:
    """Supervision for the context head. Never an R input."""
    return int(variant in CONTEXT_OK_VARIANTS)


def assert_features_nonleaking(names: tuple[str, ...]) -> None:
    leaked = [n for n in names if n in FORBIDDEN_FEATURE_NAMES]
    if leaked:
        raise InvalidConfigError("R feature vector contains hidden labels: " + ", ".join(leaked))
    lower = {n.lower() for n in names}
    for banned in FORBIDDEN_FEATURE_NAMES:
        if banned in lower:
            raise InvalidConfigError(f"R feature vector contains hidden label {banned!r}")


class MemoryGovernance:
    name = "governance"
    variant = VARIANT_NOOP

    def is_noop(self) -> bool:
        return self.variant == VARIANT_NOOP

    def decide(
        self,
        hidden: torch.Tensor,
        state: IntegratedMemoryState,
        *,
        force_no_memory: bool,
        force_memory: bool = False,
    ) -> GovernanceDecision:
        raise NotImplementedError


class NoOpMemoryGovernance(MemoryGovernance):
    """Explicit no-op: NONE unless a later policy exists; honor force_no_memory."""

    variant = VARIANT_NOOP

    def decide(
        self,
        hidden: torch.Tensor,
        state: IntegratedMemoryState,
        *,
        force_no_memory: bool,
        force_memory: bool = False,
    ) -> GovernanceDecision:
        _ = hidden
        r_state = state.R_state.clone() if state.R_state is not None else None
        base = none_decision(r_state)
        decision = apply_read_overrides(
            base, state, force_no_memory=force_no_memory, force_memory=force_memory
        )
        assert_force_no_memory_honored(decision, force_no_memory=force_no_memory)
        assert_stateless_r(decision, state)
        return decision


class AlwaysUseEGovernance(MemoryGovernance):
    """Trivial always-use-E policy for oracle reader qualification (not a learned R).

    ``force_no_memory`` still forces NONE. Absent E yields NONE. Writes are not
    authorized by this policy.
    """

    variant = "always_use_e"

    def is_noop(self) -> bool:
        return False

    def decide(
        self,
        hidden: torch.Tensor,
        state: IntegratedMemoryState,
        *,
        force_no_memory: bool,
        force_memory: bool = False,
    ) -> GovernanceDecision:
        _ = hidden
        r_state = state.R_state.clone() if state.R_state is not None else None
        if state.E is None:
            base = none_decision(r_state)
        else:
            base = e_decision(r_state, trust=1.0)
        decision = apply_read_overrides(
            base, state, force_no_memory=force_no_memory, force_memory=force_memory
        )
        assert_force_no_memory_honored(decision, force_no_memory=force_no_memory)
        assert_stateless_r(decision, state)
        return decision


class RandomGatingGovernance(MemoryGovernance):
    """Fixed-p random / static Bernoulli gate. No labels, no R_state."""

    variant = VARIANT_RANDOM_GATE

    def __init__(self, *, p_use: float, seed: int) -> None:
        if p_use < 0.0 or p_use > 1.0:
            raise InvalidConfigError("random gate p_use must be in [0, 1]")
        self.p_use = float(p_use)
        self.seed = int(seed)
        self._calls = 0

    def is_noop(self) -> bool:
        return False

    def decide(
        self,
        hidden: torch.Tensor,
        state: IntegratedMemoryState,
        *,
        force_no_memory: bool,
        force_memory: bool = False,
    ) -> GovernanceDecision:
        _ = hidden
        r_state = state.R_state.clone() if state.R_state is not None else None
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed + self._calls)
        self._calls += 1
        draw = float(torch.rand((), generator=generator).item())
        if state.E is None or draw >= self.p_use:
            base = none_decision(r_state)
        else:
            base = e_decision(r_state, trust=1.0)
        decision = apply_read_overrides(
            base, state, force_no_memory=force_no_memory, force_memory=force_memory
        )
        assert_force_no_memory_honored(decision, force_no_memory=force_no_memory)
        assert_stateless_r(decision, state)
        return decision


class StaticScoreGovernance(MemoryGovernance):
    """Use E iff max occupied cosine >= threshold. Calibrated, not learned."""

    variant = VARIANT_STATIC_SCORE

    def __init__(self, *, threshold: float) -> None:
        self.threshold = float(threshold)

    def is_noop(self) -> bool:
        return False

    def decide(
        self,
        hidden: torch.Tensor,
        state: IntegratedMemoryState,
        *,
        force_no_memory: bool,
        force_memory: bool = False,
    ) -> GovernanceDecision:
        r_state = state.R_state.clone() if state.R_state is not None else None
        feats = content_features(hidden, state)
        max_cos = float(feats[0].item())
        if state.E is None or max_cos < self.threshold:
            base = none_decision(r_state)
        else:
            base = e_decision(r_state, trust=1.0)
        decision = apply_read_overrides(
            base, state, force_no_memory=force_no_memory, force_memory=force_memory
        )
        assert_force_no_memory_honored(decision, force_no_memory=force_no_memory)
        assert_stateless_r(decision, state)
        return decision


class StatelessTrustGovernance(MemoryGovernance, nn.Module):
    """Learned NONE/E policy. Parameters are static; trajectory R_state stays absent."""

    variant = VARIANT_STATELESS_TRUST

    def __init__(
        self,
        *,
        s_dim: int,
        hidden_dim: int = 32,
        l2_eps: float = 1.0e-12,
    ) -> None:
        nn.Module.__init__(self)
        if s_dim < 0:
            raise InvalidConfigError("governance s_dim must be >= 0")
        if hidden_dim < 1:
            raise InvalidConfigError("governance hidden_dim must be >= 1")
        self.s_dim = int(s_dim)
        self.l2_eps = float(l2_eps)
        self.feature_dim = CONTENT_FEATURE_DIM + self.s_dim
        assert_features_nonleaking(feature_names(s_dim=self.s_dim))
        self.mlp = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2),
        )

    def is_noop(self) -> bool:
        return False

    def features(self, hidden: torch.Tensor, state: IntegratedMemoryState) -> torch.Tensor:
        return governance_features(hidden, state, s_dim=self.s_dim, eps=self.l2_eps)

    def logits(self, hidden: torch.Tensor, state: IntegratedMemoryState) -> torch.Tensor:
        feats = torch.nan_to_num(
            self.features(hidden, state).to(dtype=torch.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        scores: torch.Tensor = self.mlp(feats)
        return torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

    def probabilities(self, hidden: torch.Tensor, state: IntegratedMemoryState) -> torch.Tensor:
        return torch.softmax(self.logits(hidden, state), dim=-1)

    def decide(
        self,
        hidden: torch.Tensor,
        state: IntegratedMemoryState,
        *,
        force_no_memory: bool,
        force_memory: bool = False,
    ) -> GovernanceDecision:
        r_state = state.R_state.clone() if state.R_state is not None else None
        if r_state is not None:
            raise InvalidConfigError(
                "F06 R is stateless; add R_state to canonical schema/census before continuing"
            )
        probs = self.probabilities(hidden, state)
        p_e = float(probs[1].item())
        if (not (p_e == p_e) or p_e < 0.0 or p_e > 1.0) or state.E is None or p_e < 0.5:
            base = none_decision(r_state)
        else:
            base = e_decision(r_state, trust=p_e)
        decision = apply_read_overrides(
            base, state, force_no_memory=force_no_memory, force_memory=force_memory
        )
        assert_force_no_memory_honored(decision, force_no_memory=force_no_memory)
        assert_stateless_r(decision, state)
        if decision.source not in {"NONE", "E"}:
            raise InvalidConfigError("F06 source choice is NONE/E only; F is not active")
        return decision

    def state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}


class SelectiveUseGovernance(MemoryGovernance, nn.Module):
    """P-F09 two-head NONE/E source arbitrator.

    Content head sees only non-leaking E scores/occupancy/strength.
    Context head sees only qualified S (optional identity-init S read
    projection). Use E iff both heads are positive. F/BOTH are rejected
    unless they appear in ``allowed_sources``. Parameters are static;
    trajectory R_state stays absent.
    """

    variant = VARIANT_SELECTIVE_USE

    def __init__(
        self,
        *,
        s_dim: int,
        content_hidden_dim: int = 16,
        context_hidden_dim: int = 16,
        l2_eps: float = 1.0e-12,
        allowed_sources: tuple[str, ...] = SOURCES_WITHOUT_F,
        decision_threshold: float = 0.5,
    ) -> None:
        nn.Module.__init__(self)
        if s_dim < 0:
            raise InvalidConfigError("governance s_dim must be >= 0")
        if content_hidden_dim < 1 or context_hidden_dim < 1:
            raise InvalidConfigError("F09 head hidden_dim must be >= 1")
        self.s_dim = int(s_dim)
        self.l2_eps = float(l2_eps)
        self.decision_threshold = float(decision_threshold)
        self.allowed_sources = tuple(allowed_sources)
        if "F" in self.allowed_sources or "BOTH" in self.allowed_sources:
            raise InvalidConfigError(
                "SelectiveUseGovernance F09 pin forbids F/BOTH until F is earned"
            )
        if self.allowed_sources != SOURCES_WITHOUT_F:
            raise InvalidConfigError("F09 allowed_sources must be exactly NONE/E")
        assert_features_nonleaking(feature_names(s_dim=self.s_dim))
        self.content_mlp = nn.Sequential(
            nn.Linear(CONTENT_FEATURE_DIM, content_hidden_dim),
            nn.Tanh(),
            nn.Linear(content_hidden_dim, 2),
        )
        context_in = max(1, self.s_dim)
        self.s_gov_read = nn.Linear(context_in, context_in)
        self.context_mlp = nn.Sequential(
            nn.Linear(context_in, context_hidden_dim),
            nn.Tanh(),
            nn.Linear(context_hidden_dim, 2),
        )
        content_out = self.content_mlp[2]
        context_out = self.context_mlp[2]
        if not isinstance(content_out, nn.Linear) or not isinstance(context_out, nn.Linear):
            raise InvalidConfigError("F09 head output layers must be Linear")
        nn.init.zeros_(content_out.weight)
        nn.init.zeros_(content_out.bias)
        nn.init.zeros_(context_out.weight)
        nn.init.zeros_(context_out.bias)
        nn.init.eye_(self.s_gov_read.weight)
        nn.init.zeros_(self.s_gov_read.bias)
        self._force_content_ok: bool | None = None
        self._force_context_ok: bool | None = None
        self._zero_s = False
        self._bypass_s_gov_read = False

    def is_noop(self) -> bool:
        return False

    def content_features(self, hidden: torch.Tensor, state: IntegratedMemoryState) -> torch.Tensor:
        return content_features(hidden, state, eps=self.l2_eps)

    def context_features(
        self, state: IntegratedMemoryState, *, device: torch.device
    ) -> torch.Tensor:
        if self.s_dim <= 0:
            return torch.zeros(1, dtype=torch.float32, device=device)
        return s_features(state, s_dim=self.s_dim, device=device)

    def content_logits(self, hidden: torch.Tensor, state: IntegratedMemoryState) -> torch.Tensor:
        feats = torch.nan_to_num(
            self.content_features(hidden, state).to(dtype=torch.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        scores: torch.Tensor = self.content_mlp(feats)
        return torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

    def context_logits(self, hidden: torch.Tensor, state: IntegratedMemoryState) -> torch.Tensor:
        _ = hidden
        raw = self.context_features(state, device=hidden.device)
        if int(raw.numel()) != int(self.s_gov_read.in_features):
            padded = torch.zeros(
                self.s_gov_read.in_features, dtype=torch.float32, device=raw.device
            )
            n = min(int(raw.numel()), int(padded.numel()))
            padded[:n] = raw.reshape(-1)[:n]
            raw = padded
        projected = self.s_gov_read(raw.to(dtype=torch.float32))
        projected = torch.nan_to_num(projected, nan=0.0, posinf=0.0, neginf=0.0)
        scores: torch.Tensor = self.context_mlp(projected)
        return torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

    def probabilities(self, hidden: torch.Tensor, state: IntegratedMemoryState) -> dict[str, float]:
        p_content = torch.softmax(self.content_logits(hidden, state), dim=-1)
        p_context = torch.softmax(self.context_logits(hidden, state), dim=-1)
        return {
            "p_content": float(p_content[1].item()),
            "p_context": float(p_context[1].item()),
            "p_none_content": float(p_content[0].item()),
            "p_none_context": float(p_context[0].item()),
        }

    def decide(
        self,
        hidden: torch.Tensor,
        state: IntegratedMemoryState,
        *,
        force_no_memory: bool,
        force_memory: bool = False,
    ) -> GovernanceDecision:
        r_state = state.R_state.clone() if state.R_state is not None else None
        if r_state is not None:
            raise InvalidConfigError(
                "F09 R is stateless; add R_state to canonical schema/census before continuing"
            )
        force_content_ok = getattr(self, "_force_content_ok", None)
        force_context_ok = getattr(self, "_force_context_ok", None)
        zero_s = bool(getattr(self, "_zero_s", False))
        bypass_s_gov_read = bool(getattr(self, "_bypass_s_gov_read", False))
        saved_s = None
        saved_w = None
        saved_b = None
        if zero_s and state.S is not None:
            saved_s = state.S.hidden.clone()
            state.S.hidden.zero_()
        if bypass_s_gov_read:
            saved_w = self.s_gov_read.weight.data.clone()
            saved_b = self.s_gov_read.bias.data.clone()
            nn.init.eye_(self.s_gov_read.weight)
            nn.init.zeros_(self.s_gov_read.bias)
        try:
            probs = self.probabilities(hidden, state)
            p_content = (
                1.0
                if force_content_ok
                else (0.0 if force_content_ok is False else probs["p_content"])
            )
            p_context = (
                1.0
                if force_context_ok
                else (0.0 if force_context_ok is False else probs["p_context"])
            )
        finally:
            if saved_s is not None and state.S is not None:
                state.S.hidden.copy_(saved_s)
            if saved_w is not None:
                self.s_gov_read.weight.data.copy_(saved_w)
            if saved_b is not None:
                self.s_gov_read.bias.data.copy_(saved_b)
        use_e = (
            state.E is not None
            and p_content >= self.decision_threshold
            and p_context >= self.decision_threshold
        )
        if use_e:
            trust = max(0.0, min(1.0, float(p_content * p_context)))
            base = e_decision(r_state, trust=trust)
        else:
            base = none_decision(r_state)
        decision = apply_read_overrides(
            base, state, force_no_memory=force_no_memory, force_memory=force_memory
        )
        assert_force_no_memory_honored(decision, force_no_memory=force_no_memory)
        assert_stateless_r(decision, state)
        assert_source_allowed(decision.source, self.allowed_sources)
        return decision

    def head_parameter_list(self) -> list[nn.Parameter]:
        params = list(self.content_mlp.parameters()) + list(self.context_mlp.parameters())
        return params

    def sidecar_parameter_list(self) -> list[nn.Parameter]:
        return list(self.s_gov_read.parameters())

    def freeze_heads(self) -> None:
        for param in self.head_parameter_list():
            param.requires_grad_(False)

    def unfreeze_heads(self) -> None:
        for param in self.head_parameter_list():
            param.requires_grad_(True)

    def freeze_sidecar(self) -> None:
        for param in self.sidecar_parameter_list():
            param.requires_grad_(False)

    def unfreeze_sidecar(self) -> None:
        for param in self.sidecar_parameter_list():
            param.requires_grad_(True)

    def state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
