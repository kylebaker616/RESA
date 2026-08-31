"""FEVG-v1 Factorized Evidence-Veto Governance: sealed composition, not a live gate.

D00 freezes the conservative veto order, reason codes, factor responsibilities,
and registered starting thresholds. D00 does not train heads or inject a gate
into the chassis probe/step path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.memory.evidence import (
    FACTOR_OWNERSHIP,
    EvidencePacket,
    assert_no_value_injection_in_packet,
)
from pom_resa_full.memory.governance import (
    GovernanceDecision,
    MemoryGovernance,
    apply_read_overrides,
    assert_force_no_memory_honored,
    assert_stateless_r,
    e_decision,
    none_decision,
)
from pom_resa_full.state.schema import (
    SLOT_STATUS_CURRENT,
    SLOT_STATUS_HISTORICAL,
    SLOT_STATUS_SUPERSEDED,
    SLOT_STATUS_UNKNOWN,
    IntegratedMemoryState,
)

ActionChoice = Literal["NONE", "USE_E"]

REASON_DEFAULT_USE_E = "DEFAULT_USE_E"
REASON_IRRELEVANT = "IRRELEVANT"
REASON_STALE_OR_SUPERSEDED = "STALE_OR_SUPERSEDED"
REASON_CONTEXT_INVALID = "CONTEXT_INVALID"
REASON_DEMAND_OR_HARM = "DEMAND_OR_HARM"
REASON_NO_CANDIDATE = "NO_CANDIDATE"
REASON_FORCE_NO_MEMORY = "FORCE_NO_MEMORY"
REASON_FORCE_MEMORY = "FORCE_MEMORY"

NONE_REASON_CODES: tuple[str, ...] = (
    REASON_IRRELEVANT,
    REASON_STALE_OR_SUPERSEDED,
    REASON_CONTEXT_INVALID,
    REASON_DEMAND_OR_HARM,
    REASON_NO_CANDIDATE,
    REASON_FORCE_NO_MEMORY,
)

FUSION_ORDER: tuple[str, ...] = (
    "irrelevant_veto",
    "stale_or_superseded_veto",
    "context_invalid_veto",
    "demand_or_harm_veto",
)

DEFAULT_ACTION: ActionChoice = "USE_E"
VETO_THRESHOLD = 0.5
ARCHITECTURE_NAME = "FEVG-v1"
ARCHITECTURE_KIND = "factorized_evidence_veto"
POSITIVE_AND_FORBIDDEN = True
GENERIC_TRUST_CLASSIFIER_FORBIDDEN = True

FACTOR_IRRELEVANCE = "irrelevance"
FACTOR_CONTEXT = "context_invalidity"
FACTOR_CURRENTNESS = "currentness"
FACTOR_DEMAND = "demand_harm"

FACTOR_RESPONSIBILITIES: dict[str, dict[str, str]] = {
    FACTOR_IRRELEVANCE: {
        "must_detect": "query-candidate mismatch",
        "must_not_train_on": "generic stale/trap labels",
        "evidence": "retrieval scores, query/key relation, selected key",
    },
    FACTOR_CONTEXT: {
        "must_detect": "candidate applicability to current context",
        "must_not_enable": "S->E addressing",
        "evidence": "frozen S.hidden plus candidate key; no query_bias",
    },
    FACTOR_CURRENTNESS: {
        "must_use": "observed revision/version/supersession evidence",
        "must_not_equate": "currentness with memory strength",
        "evidence": "E.slot_status after the registered canonical extension",
    },
    FACTOR_DEMAND: {
        "must_use": "only pre-injection evidence",
        "trap_examples": "relevant, context-valid, current, yet harmful when used",
        "must_not_solve_by": "learning irrelevance",
        "evidence": "memory-free hidden, entropy, logit margin",
    },
}


@dataclass(frozen=True)
class FEVGDecision:
    action: ActionChoice
    reason_code: str
    factor_fired: str | None


def compose_vetoes(
    *,
    irrelevant_veto: bool,
    stale_or_superseded_veto: bool,
    context_invalid_veto: bool,
    demand_or_harm_veto: bool,
    has_candidate: bool = True,
    force_no_memory: bool = False,
    force_memory: bool = False,
) -> FEVGDecision:
    """Deterministic conservative veto. Default USE_E. Strong negatives may veto.

    Do not implement USE_E as a four-way positive AND. force_no_memory wins.
    """
    if force_no_memory:
        return FEVGDecision(action="NONE", reason_code=REASON_FORCE_NO_MEMORY, factor_fired=None)
    if force_memory and has_candidate:
        return FEVGDecision(action="USE_E", reason_code=REASON_FORCE_MEMORY, factor_fired=None)
    if not has_candidate:
        return FEVGDecision(action="NONE", reason_code=REASON_NO_CANDIDATE, factor_fired=None)
    if irrelevant_veto:
        return FEVGDecision(
            action="NONE", reason_code=REASON_IRRELEVANT, factor_fired=FACTOR_IRRELEVANCE
        )
    if stale_or_superseded_veto:
        return FEVGDecision(
            action="NONE",
            reason_code=REASON_STALE_OR_SUPERSEDED,
            factor_fired=FACTOR_CURRENTNESS,
        )
    if context_invalid_veto:
        return FEVGDecision(
            action="NONE", reason_code=REASON_CONTEXT_INVALID, factor_fired=FACTOR_CONTEXT
        )
    if demand_or_harm_veto:
        return FEVGDecision(
            action="NONE", reason_code=REASON_DEMAND_OR_HARM, factor_fired=FACTOR_DEMAND
        )
    return FEVGDecision(action="USE_E", reason_code=REASON_DEFAULT_USE_E, factor_fired=None)


def assert_none_has_reason(decision: FEVGDecision) -> None:
    if decision.action == "NONE" and decision.reason_code not in NONE_REASON_CODES:
        raise InvalidConfigError(
            f"NONE decision missing registered reason code: {decision.reason_code!r}"
        )
    if decision.action == "USE_E" and decision.reason_code not in {
        REASON_DEFAULT_USE_E,
        REASON_FORCE_MEMORY,
    }:
        raise InvalidConfigError(f"USE_E reason {decision.reason_code!r} is not registered")


def fusion_manifest() -> dict[str, object]:
    return {
        "architecture": ARCHITECTURE_NAME,
        "kind": ARCHITECTURE_KIND,
        "default_action": DEFAULT_ACTION,
        "positive_and_forbidden": POSITIVE_AND_FORBIDDEN,
        "generic_trust_classifier_forbidden": GENERIC_TRUST_CLASSIFIER_FORBIDDEN,
        "fusion_order": list(FUSION_ORDER),
        "veto_threshold_registered": VETO_THRESHOLD,
        "veto_threshold_dev_calibration_allowed_until": "G01-C01",
        "none_reason_codes": list(NONE_REASON_CODES),
        "factors": FACTOR_RESPONSIBILITIES,
        "r_state": 0,
        "static_weights_only": True,
        "forbidden_persistent_state": [
            "retrieval_history",
            "running_gate_confidence",
            "adaptive_thresholds",
            "online_optimizer_state",
            "controller_recurrence",
        ],
    }


VARIANT_FEVG = "fevg_v1"
FACTOR_HIDDEN_DIM = 16
FACTOR_PROJ_DIM = 8
ALL_FACTORS: tuple[str, ...] = (
    FACTOR_IRRELEVANCE,
    FACTOR_CONTEXT,
    FACTOR_CURRENTNESS,
    FACTOR_DEMAND,
)
CURRENTNESS_VETO_CODES: tuple[int, ...] = (SLOT_STATUS_SUPERSEDED, SLOT_STATUS_HISTORICAL)
CURRENTNESS_NON_VETO_CODES: tuple[int, ...] = (SLOT_STATUS_UNKNOWN, SLOT_STATUS_CURRENT)


def _safe_vec(tensor: torch.Tensor | None, dim: int, *, device: torch.device) -> torch.Tensor:
    if tensor is None:
        return torch.zeros(dim, dtype=torch.float32, device=device)
    flat = tensor.detach().float().reshape(-1).to(device=device)
    out = torch.zeros(dim, dtype=torch.float32, device=device)
    n = min(int(flat.numel()), dim)
    if n:
        out[:n] = flat[:n]
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _cosine(left: torch.Tensor | None, right: torch.Tensor | None) -> float:
    if left is None or right is None:
        return 0.0
    a = left.detach().float().reshape(-1).cpu()
    b = right.detach().float().reshape(-1).cpu()
    n = min(int(a.numel()), int(b.numel()))
    if n == 0:
        return 0.0
    a = a[:n]
    b = b[:n]
    denom = float(a.norm().clamp_min(1.0e-12).item() * b.norm().clamp_min(1.0e-12).item())
    return float((a @ b).item()) / denom


def assert_packet_factor_fields(packet: EvidencePacket, factor: str) -> None:
    """Fail closed if a factor would read undeclared or forbidden packet fields."""
    allowed = set(FACTOR_OWNERSHIP[factor])
    used = set(FACTOR_OWNERSHIP[factor])
    if not used <= set(packet.field_names()):
        raise InvalidConfigError(f"{factor} ownership drifted from EvidencePacket")
    if "value" in " ".join(sorted(allowed)).lower():
        raise InvalidConfigError(f"{factor} must not own candidate values")
    assert_no_value_injection_in_packet(packet)


def irrelevance_scalars(packet: EvidencePacket, *, n_slots: int) -> torch.Tensor:
    """D00-allowed relevance scalars. Does not consume stale/trap family labels."""
    assert_packet_factor_fields(packet, FACTOR_IRRELEVANCE)
    occupied_norm = float(packet.n_occupied) / float(max(1, n_slots))
    key_query = _cosine(packet.selected_key, packet.hidden_last)
    return torch.tensor(
        [
            float(packet.top1_score),
            float(packet.top2_score),
            float(packet.score_margin),
            occupied_norm,
            key_query,
        ],
        dtype=torch.float32,
    )


def demand_scalars(packet: EvidencePacket) -> torch.Tensor:
    """Pre-injection memory-free confidence only."""
    assert_packet_factor_fields(packet, FACTOR_DEMAND)
    return torch.tensor(
        [float(packet.logit_entropy), float(packet.logit_margin)],
        dtype=torch.float32,
    )


def currentness_veto_from_status(
    slot_status: int | None,
    *,
    veto_codes: tuple[int, ...] = CURRENTNESS_VETO_CODES,
) -> bool:
    """Deterministic currentness veto. Strength is not an input."""
    if slot_status is None:
        return False
    return int(slot_status) in set(veto_codes)


def _init_default_use(linear: nn.Linear) -> None:
    """Bias toward not-vetoing so default USE_E does not collapse to always-NONE."""
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)
    linear.bias.data[0] = 1.0
    linear.bias.data[1] = -1.0


class FEVGGovernance(MemoryGovernance, nn.Module):
    """Static FEVG-v1 module. Trajectory R_state stays absent. Values never enter."""

    variant = VARIANT_FEVG

    def __init__(
        self,
        *,
        hidden_dim: int,
        key_dim: int,
        s_dim: int,
        n_slots: int = 32,
        factor_hidden: int = FACTOR_HIDDEN_DIM,
        proj_dim: int = FACTOR_PROJ_DIM,
        threshold: float = VETO_THRESHOLD,
        currentness_veto_codes: tuple[int, ...] = CURRENTNESS_VETO_CODES,
    ) -> None:
        nn.Module.__init__(self)
        if hidden_dim < 1 or key_dim < 1 or s_dim < 0:
            raise InvalidConfigError("FEVG dims must be positive (s_dim may be 0)")
        self.hidden_dim = int(hidden_dim)
        self.key_dim = int(key_dim)
        self.s_dim = int(s_dim)
        self.n_slots = int(n_slots)
        self.proj_dim = int(proj_dim)
        self.factor_hidden = int(factor_hidden)
        self.threshold = float(threshold)
        self.currentness_veto_codes = tuple(int(c) for c in currentness_veto_codes)
        self.enabled_factors: set[str] = set(ALL_FACTORS)
        self.thresholds: dict[str, float] = {
            FACTOR_IRRELEVANCE: float(threshold),
            FACTOR_CONTEXT: float(threshold),
            FACTOR_DEMAND: float(threshold),
        }
        self.last_decision: FEVGDecision | None = None
        irr_in = 5 + 2 * self.proj_dim
        ctx_in = self.s_dim + 2 * self.proj_dim
        dem_in = 2 + self.proj_dim
        self.irr_key_proj = nn.Linear(self.key_dim, self.proj_dim)
        self.irr_h_proj = nn.Linear(self.hidden_dim, self.proj_dim)
        self.irrelevance_mlp = nn.Sequential(
            nn.Linear(irr_in, self.factor_hidden),
            nn.Tanh(),
            nn.Linear(self.factor_hidden, 2),
        )
        self.ctx_key_proj = nn.Linear(self.key_dim, self.proj_dim)
        self.ctx_h_proj = nn.Linear(self.hidden_dim, self.proj_dim)
        self.context_mlp = nn.Sequential(
            nn.Linear(max(1, ctx_in), self.factor_hidden),
            nn.Tanh(),
            nn.Linear(self.factor_hidden, 2),
        )
        self.dem_h_proj = nn.Linear(self.hidden_dim, self.proj_dim)
        self.demand_mlp = nn.Sequential(
            nn.Linear(dem_in, self.factor_hidden),
            nn.Tanh(),
            nn.Linear(self.factor_hidden, 2),
        )
        _init_default_use(self.irrelevance_mlp[2])  # type: ignore[arg-type]
        _init_default_use(self.context_mlp[2])  # type: ignore[arg-type]
        _init_default_use(self.demand_mlp[2])  # type: ignore[arg-type]

    def is_noop(self) -> bool:
        return False

    def factor_param_prefix(self, factor: str) -> tuple[str, ...]:
        if factor == FACTOR_IRRELEVANCE:
            return ("irr_key_proj", "irr_h_proj", "irrelevance_mlp")
        if factor == FACTOR_CONTEXT:
            return ("ctx_key_proj", "ctx_h_proj", "context_mlp")
        if factor == FACTOR_DEMAND:
            return ("dem_h_proj", "demand_mlp")
        if factor == FACTOR_CURRENTNESS:
            return ()
        raise InvalidConfigError(f"unknown FEVG factor {factor!r}")

    def freeze_factor(self, factor: str) -> None:
        for name, param in self.named_parameters():
            if any(name.startswith(prefix) for prefix in self.factor_param_prefix(factor)):
                param.requires_grad_(False)

    def unfreeze_factor(self, factor: str) -> None:
        for name, param in self.named_parameters():
            if any(name.startswith(prefix) for prefix in self.factor_param_prefix(factor)):
                param.requires_grad_(True)

    def freeze_all(self) -> None:
        for param in self.parameters():
            param.requires_grad_(False)

    def snapshot_factor(self, factor: str) -> dict[str, torch.Tensor]:
        prefixes = self.factor_param_prefix(factor)
        return {
            name: param.detach().cpu().clone()
            for name, param in self.named_parameters()
            if any(name.startswith(prefix) for prefix in prefixes)
        }

    def factor_weights_unchanged(self, factor: str, snapshot: dict[str, torch.Tensor]) -> bool:
        current = self.snapshot_factor(factor)
        if set(current) != set(snapshot):
            return False
        return all(torch.equal(current[name], snapshot[name]) for name in snapshot)

    def trainable_factor_parameters(self, factor: str) -> list[nn.Parameter]:
        prefixes = self.factor_param_prefix(factor)
        return [
            param
            for name, param in self.named_parameters()
            if param.requires_grad and any(name.startswith(prefix) for prefix in prefixes)
        ]

    def irrelevance_logits(self, packet: EvidencePacket) -> torch.Tensor:
        device = packet.hidden_last.device
        scalars = irrelevance_scalars(packet, n_slots=self.n_slots).to(device=device)
        key = _safe_vec(packet.selected_key, self.key_dim, device=device)
        hidden = _safe_vec(packet.hidden_last, self.hidden_dim, device=device)
        feats = torch.cat([scalars, self.irr_key_proj(key), self.irr_h_proj(hidden)], dim=0)
        scores: torch.Tensor = self.irrelevance_mlp(feats)
        return torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

    def context_logits(self, packet: EvidencePacket) -> torch.Tensor:
        device = packet.hidden_last.device
        s_vec = _safe_vec(packet.s_hidden, self.s_dim, device=device)
        key = _safe_vec(packet.selected_key, self.key_dim, device=device)
        hidden = _safe_vec(packet.hidden_last, self.hidden_dim, device=device)
        parts = [self.ctx_key_proj(key), self.ctx_h_proj(hidden)]
        if self.s_dim > 0:
            parts.insert(0, s_vec)
        feats = torch.cat(parts, dim=0)
        scores: torch.Tensor = self.context_mlp(feats)
        return torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

    def demand_logits(self, packet: EvidencePacket) -> torch.Tensor:
        device = packet.hidden_last.device
        scalars = demand_scalars(packet).to(device=device)
        hidden = _safe_vec(packet.hidden_last, self.hidden_dim, device=device)
        feats = torch.cat([scalars, self.dem_h_proj(hidden)], dim=0)
        scores: torch.Tensor = self.demand_mlp(feats)
        return torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

    def p_veto(self, logits: torch.Tensor) -> float:
        probs = torch.softmax(logits, dim=-1)
        return float(probs[1].item())

    def factor_vetoes(self, packet: EvidencePacket) -> dict[str, bool]:
        irr = False
        ctx = False
        demand = False
        current = currentness_veto_from_status(
            packet.slot_status, veto_codes=self.currentness_veto_codes
        )
        if FACTOR_IRRELEVANCE in self.enabled_factors:
            irr = (
                self.p_veto(self.irrelevance_logits(packet)) >= self.thresholds[FACTOR_IRRELEVANCE]
            )
        if FACTOR_CONTEXT in self.enabled_factors:
            ctx = self.p_veto(self.context_logits(packet)) >= self.thresholds[FACTOR_CONTEXT]
        if FACTOR_DEMAND in self.enabled_factors:
            demand = self.p_veto(self.demand_logits(packet)) >= self.thresholds[FACTOR_DEMAND]
        if FACTOR_CURRENTNESS not in self.enabled_factors:
            current = False
        return {
            FACTOR_IRRELEVANCE: irr,
            FACTOR_CONTEXT: ctx,
            FACTOR_CURRENTNESS: current,
            FACTOR_DEMAND: demand,
        }

    def decide_from_packet(
        self,
        packet: EvidencePacket,
        state: IntegratedMemoryState,
        *,
        force_no_memory: bool,
        force_memory: bool = False,
    ) -> GovernanceDecision:
        assert_no_value_injection_in_packet(packet)
        r_state = state.R_state.clone() if state.R_state is not None else None
        if r_state is not None:
            raise InvalidConfigError("FEVG is stateless; R_state must remain 0 bytes")
        vetoes = self.factor_vetoes(packet)
        fused = compose_vetoes(
            irrelevant_veto=vetoes[FACTOR_IRRELEVANCE],
            stale_or_superseded_veto=vetoes[FACTOR_CURRENTNESS],
            context_invalid_veto=vetoes[FACTOR_CONTEXT],
            demand_or_harm_veto=vetoes[FACTOR_DEMAND],
            has_candidate=packet.selected_slot is not None,
            force_no_memory=force_no_memory,
            force_memory=force_memory,
        )
        assert_none_has_reason(fused)
        self.last_decision = fused
        if fused.action == "USE_E":
            base = e_decision(r_state, trust=1.0)
        else:
            base = none_decision(r_state)
        decision = apply_read_overrides(
            base, state, force_no_memory=force_no_memory, force_memory=force_memory
        )
        assert_force_no_memory_honored(decision, force_no_memory=force_no_memory)
        assert_stateless_r(decision, state)
        return decision

    def decide(
        self,
        hidden: torch.Tensor,
        state: IntegratedMemoryState,
        *,
        force_no_memory: bool,
        force_memory: bool = False,
        logits: torch.Tensor | None = None,
    ) -> GovernanceDecision:
        from pom_resa_full.memory.evidence import build_evidence_packet

        if logits is None:
            raise InvalidConfigError("FEVG decide requires memory-free logits before injection")
        packet, _selection = build_evidence_packet(hidden, logits, state)
        return self.decide_from_packet(
            packet, state, force_no_memory=force_no_memory, force_memory=force_memory
        )

    def state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
