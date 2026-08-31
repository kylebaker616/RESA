"""Prospective FEVG-v1.2 design primitives. Not a live governance policy.

G01-D01D0 freezes bounded top-k pre-injection arbitration after the accepted
G01-D01C external-review block. This module does not train a revised candidate,
does not inject E values into the main decoder as committed output, does not
activate F / F12 / S->E / P_sep, and does not replace the D01B FEVG-v1 negative
or the untrained FEVG-v1.1 paper design.
"""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.cache_policy import assert_no_kv_in_outputs, scientific_forward_kwargs
from pom_resa_full.backbone.frozen_decoder import FrozenDecoder
from pom_resa_full.backbone.read_interfaces import (
    DEPLOYED_K_CANDIDATES,
    MAX_DEPLOYED_TOPK,
    RankedCandidate,
    TopKCandidateSet,
    assert_deployed_topk_bounded,
)
from pom_resa_full.chassis import IntegratedChassis
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.memory.fevg_v1_1_design import (
    INTENT_CURRENT,
    INTENT_HISTORICAL,
    INTENT_UNSPECIFIED,
    TemporalIntent,
)
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import SLOT_STATUS_NAMES, IntegratedMemoryState

ARCHITECTURE_NAME = "FEVG-v1.2"
ARCHITECTURE_KIND = "bounded_topk_pre_injection_arbitration"
PRESERVED_NEGATIVE_CANDIDATE = "FEVG-v1"
PRESERVED_PROSPECTIVE_UNTRAINED = "FEVG-v1.1"
DEFAULT_ACTION = "NONE"
R_STATE = 0
LOGICAL_STATE_BYTES_TARGET = 262656
S_CAUSAL_GOVERNANCE_CONTRIBUTION_EARNED = False

Action = Literal["NONE", "SLOT"]
Applicability = Literal[
    "eligible",
    "temporally_ineligible",
    "potentially_eligible",
    "no_automatic_positive_currentness_claim",
    "not_automatically_historical_answer",
    "do_not_fabricate_temporal_certainty",
]
ArbitrationCode = Literal[
    "NONE",
    "SLOT_SELECTED",
    "TEMPORAL_AMBIGUITY",
    "NO_ELIGIBLE_CANDIDATE",
    "SLOT_NOT_IN_TOPK",
]

# Legitimate query-semantic tokens. These are category exemplars, not family labels.
# Train and validation wording IDs are disjoint; the deterministic lexicon covers both.
CURRENT_SEMANTIC_TRAIN: dict[str, int] = {
    "currently": 30_000,
    "now": 30_010,
}
CURRENT_SEMANTIC_VAL: dict[str, int] = {
    "at_present": 30_020,
    "latest": 30_030,
}
HISTORICAL_SEMANTIC_TRAIN: dict[str, int] = {
    "previously": 31_000,
    "used_to": 31_010,
}
HISTORICAL_SEMANTIC_VAL: dict[str, int] = {
    "before_the_update": 31_020,
    "at_that_time": 31_030,
}

CURRENT_SEMANTIC_TOKENS: frozenset[int] = frozenset(
    {*CURRENT_SEMANTIC_TRAIN.values(), *CURRENT_SEMANTIC_VAL.values()}
)
HISTORICAL_SEMANTIC_TOKENS: frozenset[int] = frozenset(
    {*HISTORICAL_SEMANTIC_TRAIN.values(), *HISTORICAL_SEMANTIC_VAL.values()}
)

FORBIDDEN_TEMPORAL_INTENT_INPUTS: frozenset[str] = frozenset(
    {
        "fixture_family",
        "family",
        "fixture_id",
        "evaluator_condition",
        "evaluation_condition_label",
        "expected_answer",
        "gold_slot_status",
        "gold_slot_status_target",
        "gold_currentness_decision",
        "gold_temporal_label",
        "query_kind",
        "target_action",
        "candidate_status_target",
        "benchmark_label",
        "hidden_promoted_metadata",
        "spec",
        "episode",
        "partition",
        "seed_offset",
    }
)

FORBIDDEN_FACTOR_LABEL_INPUTS: frozenset[str] = frozenset(
    {
        "context_valid",
        "context_valid_label",
        "relevant",
        "relevance_label",
        "harmful_if_used",
        "target_action",
        "expected_answer",
        "evaluator_target",
        "family",
        "fixture_family",
        "fixture_id",
        "gold_label",
        "spec",
        "episode",
        "benchmark_label",
    }
)

SHADOW_FEATURE_NAMES: tuple[str, ...] = (
    "entropy_diff",
    "logit_margin_diff",
    "kl_memory_from_nomem",
    "hidden_delta_norm",
    "hidden_cosine_change",
    "pred_disagreement",
)


def assert_no_forbidden_kwargs(
    kwargs: dict[str, Any], forbidden: frozenset[str], *, kind: str
) -> None:
    leaked = sorted(forbidden.intersection(kwargs))
    if leaked:
        raise InvalidConfigError(f"{kind} cannot consume forbidden labels: " + ",".join(leaked))
    extra = sorted(set(kwargs) - set(forbidden))
    if extra:
        raise InvalidConfigError(f"{kind} does not accept extra keyword inputs: " + ",".join(extra))


def slot_status_name(code: int | None) -> str:
    if code is None:
        return "ABSENT"
    return SLOT_STATUS_NAMES.get(int(code), f"UNKNOWN_CODE_{code}")


def temporal_intent_from_query_tokens(
    query_token_ids: list[int] | tuple[int, ...],
) -> TemporalIntent:
    """Deterministic semantic rule. Current query tokens only.

    CURRENT iff at least one registered CURRENT token is present and no
    HISTORICAL token is present. HISTORICAL iff the reverse. Collision or
    absence returns UNSPECIFIED. Fixture/evaluator labels are not parameters.
    """
    tokens = {int(t) for t in query_token_ids}
    has_current = bool(tokens & CURRENT_SEMANTIC_TOKENS)
    has_historical = bool(tokens & HISTORICAL_SEMANTIC_TOKENS)
    if has_current and not has_historical:
        return INTENT_CURRENT
    if has_historical and not has_current:
        return INTENT_HISTORICAL
    return INTENT_UNSPECIFIED


def compute_query_temporal_intent(
    query_token_ids: list[int] | tuple[int, ...], **kwargs: Any
) -> TemporalIntent:
    """Fail-closed inference wrapper. Rejects fixture/evaluator kwargs."""
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_TEMPORAL_INTENT_INPUTS, kind="temporal intent")
    return temporal_intent_from_query_tokens(query_token_ids)


def temporal_applicability(
    slot_status: int | str | None,
    query_temporal_intent: TemporalIntent,
) -> Applicability:
    """Per-candidate temporal applicability. Frozen before later training.

    Gold fixture labels are not inputs. HISTORICAL is not globally NONE.
    """
    if query_temporal_intent not in {INTENT_CURRENT, INTENT_HISTORICAL, INTENT_UNSPECIFIED}:
        raise InvalidConfigError(f"unknown query temporal intent {query_temporal_intent!r}")
    if isinstance(slot_status, str):
        name = slot_status
    else:
        name = slot_status_name(slot_status)
    if query_temporal_intent == INTENT_CURRENT:
        if name == "CURRENT":
            return "eligible"
        if name in {"HISTORICAL", "SUPERSEDED"}:
            return "temporally_ineligible"
        return "no_automatic_positive_currentness_claim"
    if query_temporal_intent == INTENT_HISTORICAL:
        if name in {"HISTORICAL", "SUPERSEDED"}:
            return "potentially_eligible"
        if name == "CURRENT":
            return "not_automatically_historical_answer"
        return "do_not_fabricate_temporal_certainty"
    return "do_not_fabricate_temporal_certainty"


def temporally_positive(applicability: Applicability) -> bool:
    return applicability in {"eligible", "potentially_eligible"}


def unspecified_temporal_ambiguity(
    intent: TemporalIntent,
    candidate_statuses: list[str],
) -> bool:
    """Conservative NONE / TEMPORAL_AMBIGUITY when intent is genuinely UNSPECIFIED
    and incompatible temporal versions remain in the retrieved set.
    """
    if intent != INTENT_UNSPECIFIED:
        return False
    names = set(candidate_statuses)
    has_current = "CURRENT" in names
    has_past = bool(names & {"HISTORICAL", "SUPERSEDED"})
    return has_current and has_past


def assert_slot_in_topk(slot: int, candidate_set: TopKCandidateSet) -> None:
    if int(slot) not in candidate_set.eligible_slots:
        raise InvalidConfigError(
            f"slot {slot} is not in the bounded top-{candidate_set.k} eligible set"
        )


def arbitrate_candidates(
    candidate_set: TopKCandidateSet,
    *,
    intent: TemporalIntent,
    relevant_slots: set[int] | None = None,
    context_valid_slots: set[int] | None = None,
    harm_slots: set[int] | None = None,
) -> dict[str, Any]:
    """Select NONE or SLOT_i from the bounded retrieved set only.

    Conservative default is NONE. Factors that are not yet READY should pass
    None for their slot sets so they do not silently vote.
    """
    assert_deployed_topk_bounded(candidate_set.k)
    statuses = [slot_status_name(c.slot_status_code) for c in candidate_set.candidates]
    if unspecified_temporal_ambiguity(intent, statuses):
        return {
            "action": "NONE",
            "slot": None,
            "reason": "TEMPORAL_AMBIGUITY",
            "eligible_slots": [],
        }
    eligible: list[RankedCandidate] = []
    for cand in candidate_set.candidates:
        appl = temporal_applicability(cand.slot_status_code, intent)
        if not temporally_positive(appl) and appl != "do_not_fabricate_temporal_certainty":
            if intent != INTENT_UNSPECIFIED:
                continue
        if relevant_slots is not None and int(cand.slot_id) not in relevant_slots:
            continue
        if context_valid_slots is not None and int(cand.slot_id) not in context_valid_slots:
            continue
        if harm_slots is not None and int(cand.slot_id) in harm_slots:
            continue
        if intent != INTENT_UNSPECIFIED and not temporally_positive(appl):
            continue
        eligible.append(cand)
    if not eligible:
        return {
            "action": "NONE",
            "slot": None,
            "reason": "NO_ELIGIBLE_CANDIDATE",
            "eligible_slots": [],
        }
    chosen = eligible[0]
    assert_slot_in_topk(chosen.slot_id, candidate_set)
    return {
        "action": "SLOT",
        "slot": int(chosen.slot_id),
        "reason": "SLOT_SELECTED",
        "eligible_slots": [int(c.slot_id) for c in eligible],
    }


def candidate_context_features(
    s_hidden: torch.Tensor | None,
    query: torch.Tensor | None,
    candidate_key: torch.Tensor | None,
    *,
    feature_set: str,
    **kwargs: Any,
) -> list[float]:
    """Candidate-level context features. Target labels are forbidden."""
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_FACTOR_LABEL_INPUTS, kind="candidate context")
    s_vec = _flat(s_hidden)
    q_vec = _flat(query)
    k_vec = _flat(candidate_key)
    if feature_set == "s_only":
        return s_vec.tolist()
    if feature_set == "s_plus_key":
        return [*s_vec.tolist(), *_relation(s_vec, k_vec)]
    if feature_set == "s_plus_query":
        return [*s_vec.tolist(), *_relation(s_vec, q_vec)]
    if feature_set == "s_plus_query_plus_key":
        return [
            *s_vec.tolist(),
            *_relation(s_vec, q_vec),
            *_relation(s_vec, k_vec),
            *_relation(q_vec, k_vec),
        ]
    if feature_set == "relation":
        return [*_relation(s_vec, k_vec), *_relation(q_vec, k_vec), *_relation(s_vec, q_vec)]
    raise InvalidConfigError(f"unknown context feature_set {feature_set!r}")


def candidate_relevance_features(
    *,
    cosine_score: float,
    rank: int,
    score_to_best: float,
    gap_to_next: float,
    query_key_cosine: float,
    query: torch.Tensor | None = None,
    candidate_key: torch.Tensor | None = None,
    **kwargs: Any,
) -> list[float]:
    """Simple candidate-level relevance features. Target labels are forbidden."""
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_FACTOR_LABEL_INPUTS, kind="candidate relevance")
    feats = [
        float(cosine_score),
        float(rank),
        float(score_to_best),
        float(gap_to_next),
        float(query_key_cosine),
    ]
    if query is not None or candidate_key is not None:
        feats.extend(_relation(_flat(query), _flat(candidate_key)))
    return feats


def _flat(tensor: torch.Tensor | None) -> torch.Tensor:
    if tensor is None:
        return torch.zeros(1, dtype=torch.float32)
    return tensor.detach().float().reshape(-1).contiguous().cpu()


def _relation(left: torch.Tensor, right: torch.Tensor) -> list[float]:
    n = min(int(left.numel()), int(right.numel()))
    if n == 0:
        return [0.0, 0.0, 0.0, 0.0]
    a = left[:n]
    b = right[:n]
    denom = float(a.norm().clamp_min(1.0e-12).item() * b.norm().clamp_min(1.0e-12).item())
    cosine = float((a @ b).item()) / denom
    dot = float((a @ b).item())
    prod = float((a * b).mean().item())
    adiff = float((a - b).abs().mean().item())
    return [cosine, dot, prod, adiff]


def _last_row(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim == 3:
        return logits[0, -1].detach().float()
    return logits.detach().float().reshape(-1)


def _entropy(logits: torch.Tensor, *, eps: float = 1.0e-12) -> float:
    last = _last_row(logits)
    probs = torch.softmax(torch.nan_to_num(last, nan=0.0, posinf=0.0, neginf=0.0), dim=-1)
    return float((-(probs * probs.clamp_min(eps).log())).sum().item())


def _margin(logits: torch.Tensor) -> float:
    last = _last_row(logits)
    ranked = torch.sort(last, descending=True).values
    if int(ranked.numel()) < 2:
        return 0.0
    return float((ranked[0] - ranked[1]).item())


def _kl(p_logits: torch.Tensor, q_logits: torch.Tensor, *, eps: float = 1.0e-12) -> float:
    p_last = _last_row(p_logits)
    q_last = _last_row(q_logits)
    log_p = F.log_softmax(p_last, dim=-1)
    log_q = F.log_softmax(q_last, dim=-1)
    p = torch.softmax(p_last, dim=-1).clamp_min(eps)
    return float((p * (log_p - log_q)).sum().item())


def shadow_read_candidate(
    chassis: IntegratedChassis,
    query_ids: torch.Tensor,
    slot: int,
) -> dict[str, Any]:
    """Sandboxed candidate-memory effect. Transient. Zero persistent bytes.

    Runs a NO-MEMORY frozen-decoder branch and a MEMORY shadow branch using
    E.value[slot] as a residual. Neither branch is committed as output. No
    writes. Canonical state hash must be unchanged. use_cache=false remains
    required. Gold labels are not inputs.
    """
    if chassis.state.E is None:
        raise InvalidConfigError("shadow-read requires episodic state")
    decoder: FrozenDecoder = chassis.decoder
    decoder.assert_still_frozen()
    scientific_forward_kwargs(use_cache=False)
    before_hash = hash_state(chassis.state)
    before_values = chassis.state.E.values.detach().clone()
    before_keys = chassis.state.E.keys.detach().clone()
    before_occ = chassis.state.E.occupancy.detach().clone()
    before_strength = chassis.state.E.strength.detach().clone()
    before_status = (
        chassis.state.E.slot_status.detach().clone()
        if chassis.state.E.slot_status is not None
        else None
    )
    workspace_before = chassis.workspace
    no_mem = decoder.forward(query_ids)
    assert_no_kv_in_outputs(no_mem, context="shadow-read no-memory")
    value = (
        chassis.state.E.values[int(slot)]
        .detach()
        .to(device=no_mem.hidden.device, dtype=no_mem.hidden.dtype)
    )
    gate = float(chassis.config.reader.gate)
    patched = no_mem.hidden.clone()
    patched[:, -1, :] = no_mem.hidden[:, -1, :] + gate * value
    mem_logits = decoder.decode_logits(patched)
    no_h = no_mem.hidden[:, -1, :].detach().float().reshape(-1)
    mem_h = patched[:, -1, :].detach().float().reshape(-1)
    denom = float(no_h.norm().clamp_min(1.0e-12).item() * mem_h.norm().clamp_min(1.0e-12).item())
    hidden_cos = float((no_h @ mem_h).item()) / denom
    no_pred = int(no_mem.logits[0, -1].argmax().item())
    mem_pred = int(mem_logits[0, -1].argmax().item())
    features = {
        "entropy_diff": _entropy(mem_logits) - _entropy(no_mem.logits),
        "logit_margin_diff": _margin(mem_logits) - _margin(no_mem.logits),
        "kl_memory_from_nomem": _kl(mem_logits, no_mem.logits),
        "hidden_delta_norm": float((mem_h - no_h).norm().item()),
        "hidden_cosine_change": 1.0 - hidden_cos,
        "pred_disagreement": float(no_pred != mem_pred),
    }
    del patched, mem_logits, value, no_h, mem_h
    after_hash = hash_state(chassis.state)
    if after_hash != before_hash:
        raise InvalidConfigError("shadow-read mutated canonical state hash")
    if not torch.equal(before_values, chassis.state.E.values.detach().cpu()):
        raise InvalidConfigError("shadow-read wrote E.values")
    if not torch.equal(before_keys.cpu(), chassis.state.E.keys.detach().cpu()):
        raise InvalidConfigError("shadow-read wrote E.keys")
    if not torch.equal(before_occ.cpu(), chassis.state.E.occupancy.detach().cpu()):
        raise InvalidConfigError("shadow-read wrote occupancy")
    if not torch.equal(before_strength.cpu(), chassis.state.E.strength.detach().cpu()):
        raise InvalidConfigError("shadow-read wrote strength")
    if before_status is not None:
        assert chassis.state.E.slot_status is not None
        if not torch.equal(before_status.cpu(), chassis.state.E.slot_status.detach().cpu()):
            raise InvalidConfigError("shadow-read wrote slot_status")
    chassis.workspace = workspace_before
    past = None
    if chassis.workspace is not None:
        past = getattr(chassis.workspace, "past_key_values", None)
    if past is not None:
        raise InvalidConfigError("shadow-read left a KV/session carrier")
    decoder.assert_still_frozen()
    return {
        "features": features,
        "persistent_bytes_added": 0,
        "canonical_state_hash_unchanged": True,
        "writes": False,
        "use_cache": False,
        "committed_as_output": False,
        "slot": int(slot),
        "feature_names": list(SHADOW_FEATURE_NAMES),
    }


def architecture_manifest(*, k: int | None, readiness: dict[str, Any]) -> dict[str, Any]:
    if k is not None:
        assert_deployed_topk_bounded(k)
    return {
        "architecture": ARCHITECTURE_NAME,
        "kind": ARCHITECTURE_KIND,
        "k": int(k) if k is not None else None,
        "max_deployed_k": MAX_DEPLOYED_TOPK,
        "deployed_k_candidates_evaluated": list(DEPLOYED_K_CANDIDATES),
        "unbounded_all_slot_search_is_not_the_deployed_candidate": True,
        "preserved_negative": PRESERVED_NEGATIVE_CANDIDATE,
        "preserved_prospective_untrained": PRESERVED_PROSPECTIVE_UNTRAINED,
        "trained_in_this_run": False,
        "c01_frozen": False,
        "default_action": DEFAULT_ACTION,
        "r_state": R_STATE,
        "s_causal_governance_contribution_earned": S_CAUSAL_GOVERNANCE_CONTRIBUTION_EARNED,
        "ordering": [
            "query",
            "legitimate_temporal_intent",
            "key_side_bounded_topk",
            "per_candidate_evidence",
            "candidate_arbitration",
            "optional_registered_shadow_utility",
            "NONE_or_SLOT_i",
            "selected_value_injection",
        ],
        "action_space": ["NONE", "SLOT_0 .. SLOT_(n_slots-1)"],
        "eligibility": "only candidates present in the bounded retrieved set",
        "still_e_governance": True,
        "creates_external_archive": False,
        "creates_new_persistent_memory_class": False,
        "ephemeral": [
            "topk_candidate_lists",
            "temporal_intent",
            "shadow_read_features",
            "shadow_branch_activations",
        ],
        "not_trajectory_state": [
            "retrieval_history",
            "persistent_gate_confidence",
            "online_optimizer_state",
        ],
        "fusion": "conservative factorized arbitration; not a monolithic trust network",
        "readiness": readiness,
        "live_gate_installed": False,
    }


def assert_state_complete(state: IntegratedMemoryState, *, total_logical: int) -> None:
    if int(total_logical) != LOGICAL_STATE_BYTES_TARGET:
        raise InvalidConfigError(
            f"unavoidable new trajectory-dependent state would change "
            f"{LOGICAL_STATE_BYTES_TARGET} to {total_logical}; STOP"
        )
    if state.R_state is not None:
        raise InvalidConfigError("FEVG-v1.2 forbids R_state")
