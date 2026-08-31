"""FEVG-v1 Factorized Evidence-Veto Governance: sealed composition, not a live gate.

D00 freezes the conservative veto order, reason codes, factor responsibilities,
and registered starting thresholds. D00 does not train heads or inject a gate
into the chassis probe/step path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pom_resa_full.errors import InvalidConfigError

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
