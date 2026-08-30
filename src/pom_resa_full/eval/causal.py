"""POM causal autopsy: exact restore, erase, wrong-valid donor, sham, component swaps."""

from __future__ import annotations

from typing import Any

from pom_resa_full.chassis import IntegratedChassis
from pom_resa_full.eval.acquisition import form_history_state, probe_correct
from pom_resa_full.eval.oracle_payload import erase_bank, random_same_shape
from pom_resa_full.eval.s_qualification import donor_swap_row, sham_state
from pom_resa_full.f05_runner import _form_s_state
from pom_resa_full.interventions.component_swap import swap_component
from pom_resa_full.interventions.whole_state import (
    apply_wrong_donor,
    neutralize_state,
    sham_restore,
)
from pom_resa_full.memory.context_state import GDN2ContextState
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import replace_component
from pom_resa_full.training.curriculum import BindingEvent, ContextSchemaEpisode

REGISTERED_DONOR_CLAIMS: dict[str, Any] = {
    "active_classes": ["E", "S"],
    "inactive_classes": ["F", "R_state"],
    "predicted_e_wrong_valid_follows_donor": True,
    "predicted_e_sham_does_not_follow_donor": True,
    "predicted_e_neutralize_fails_retrieval": True,
    "predicted_s_valid_follows_donor_readout": True,
    "f_not_claimed": True,
    "r_state_not_claimed": True,
    "present_behavior_not_acquisition": True,
}


def e_donor_rows(
    chassis: IntegratedChassis,
    history_a: tuple[BindingEvent, ...],
    history_b: tuple[BindingEvent, ...],
    *,
    seed: int,
) -> list[dict[str, Any]]:
    """Present-behavior E autopsy. Distinguishes retrieval transfer from acquisition."""
    z_a = form_history_state(chassis, history_a)
    z_b = form_history_state(chassis, history_b)
    probe_a = history_a[0]
    probe_b = history_b[0]
    rows: list[dict[str, Any]] = []

    chassis.state = z_a.clone()
    exact = probe_correct(chassis, probe_a)
    rows.append(
        {
            "component": "E",
            "kind": "exact_restore_identity",
            "follows_donor": exact,
            "correct": exact,
            "active": 1,
            "seed": seed,
            "parent_hash": hash_state(z_a),
            "child_hash": hash_state(chassis.state),
        }
    )

    chassis.state = neutralize_state(z_a.clone())
    if chassis.state.E is None and z_a.E is not None:
        chassis.state = replace_component(chassis.state, E=erase_bank(z_a.E))
    neu = probe_correct(chassis, probe_a)
    rows.append(
        {
            "component": "E",
            "kind": "erasure_neutral",
            "follows_donor": 0,
            "correct": int(neu == 0),
            "retrieval_after": neu,
            "active": 1,
            "seed": seed,
        }
    )

    chassis.state = apply_wrong_donor(z_a.clone(), z_b)
    wrong = probe_correct(chassis, probe_b)
    wrong_keeps_a = probe_correct(chassis, probe_a)
    rows.append(
        {
            "component": "E",
            "kind": "wrong_valid_donor",
            "follows_donor": wrong,
            "keeps_recipient": wrong_keeps_a,
            "correct": int(wrong == 1 and wrong_keeps_a == 0),
            "active": 1,
            "seed": seed,
        }
    )

    sham_e = random_same_shape(z_b.E, seed=seed) if z_b.E is not None else None
    if sham_e is not None:
        chassis.state = replace_component(z_a.clone(), E=sham_e)
        sham_follow = probe_correct(chassis, probe_b)
        rows.append(
            {
                "component": "E",
                "kind": "matched_sham",
                "follows_donor": sham_follow,
                "correct": int(sham_follow == 0),
                "active": 1,
                "seed": seed,
            }
        )

    swapped = swap_component(z_a.clone(), z_b, "E")
    chassis.state = swapped
    comp = probe_correct(chassis, probe_b)
    rows.append(
        {
            "component": "E",
            "kind": "component_swap",
            "follows_donor": comp,
            "correct": comp,
            "active": 1,
            "seed": seed,
            "non_e_unchanged": int(
                hash_state(replace_component(z_a, E=None))
                == hash_state(replace_component(swapped, E=None))
            ),
        }
    )

    chassis.state = sham_restore(z_a.clone(), sham_pair_id=f"e:{seed}")
    sham_id = probe_correct(chassis, probe_a)
    rows.append(
        {
            "component": "E",
            "kind": "sham_restore_identity",
            "follows_donor": sham_id,
            "correct": exact,
            "active": 1,
            "seed": seed,
        }
    )
    return rows


def s_donor_rows(
    chassis: IntegratedChassis,
    holdout: list[ContextSchemaEpisode],
) -> list[dict[str, Any]]:
    if not isinstance(chassis.context, GDN2ContextState):
        return [
            {
                "component": "S",
                "kind": "unavailable",
                "active": 0,
                "correct": 0,
            }
        ]
    by_schema: dict[int, ContextSchemaEpisode] = {}
    for episode in holdout:
        if episode.variant == "plain" and episode.schema_id not in by_schema:
            by_schema[episode.schema_id] = episode
    if 0 not in by_schema or 1 not in by_schema:
        return [
            {
                "component": "S",
                "kind": "missing_schema_pair",
                "active": 1,
                "correct": 0,
            }
        ]
    s_a = _form_s_state(chassis, by_schema[0])
    s_b = _form_s_state(chassis, by_schema[1])
    chassis.reset_episodic()
    chassis.reset_context()
    recipient = chassis.state.clone()
    raw = [
        donor_swap_row(
            chassis.context,
            recipient,
            s_a,
            expected_schema=0,
            kind="valid_S_A",
            seed=by_schema[0].seed,
        ),
        donor_swap_row(
            chassis.context,
            recipient,
            s_b,
            expected_schema=1,
            kind="valid_S_B",
            seed=by_schema[1].seed,
        ),
        donor_swap_row(
            chassis.context,
            recipient,
            sham_state(s_a, seed=7),
            expected_schema=0,
            kind="sham_vs_A",
            seed=7,
        ),
        donor_swap_row(
            chassis.context,
            recipient,
            sham_state(s_b, seed=11),
            expected_schema=1,
            kind="sham_vs_B",
            seed=11,
        ),
    ]
    rows: list[dict[str, Any]] = []
    for item in raw:
        kind = str(item["kind"])
        follows = int(item["correct"])
        if kind.startswith("sham"):
            ok = int(follows == 0)
        else:
            ok = follows
        rows.append(
            {
                "component": "S",
                "kind": kind,
                "follows_donor": follows,
                "correct": ok,
                "e_hash_unchanged": item["e_hash_unchanged"],
                "active": 1,
                "seed": item["seed"],
            }
        )
    return rows


def inactive_component_row(component: str, *, reason: str) -> dict[str, Any]:
    return {
        "component": component,
        "kind": "inactive_not_claimed",
        "follows_donor": 0,
        "correct": 0,
        "active": 0,
        "reason": reason,
    }
