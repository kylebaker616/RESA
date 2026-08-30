"""Acquisition-v1: history × common-event design with mediation controls (F11)."""

from __future__ import annotations

from typing import Any

from pom_resa_full.chassis import IntegratedChassis
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.interventions.runtime import RuntimeOverrides, apply_runtime_kind
from pom_resa_full.interventions.slot_swap import substitute_slot
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import IntegratedMemoryState, replace_component
from pom_resa_full.training.curriculum import AcquisitionCase, BindingEvent, cue_ids

# Sealed before holdout inspection. No novel numeric success threshold is invented
# after seeing successor-state outcomes. Inherited ordinary/F03 floors are reused
# only for present-behavior C retrieval, not for the H×C interaction claim.
REGISTERED_ACQUISITION_CLAIMS: dict[str, Any] = {
    "exploratory": True,
    "family": "schema_completion",
    "c_is_byte_identical_across_histories": True,
    "c0_is_matched_nuisance_without_target": True,
    "predicted_c_probe_delta_both_histories": "positive_if_explicit_write_persists",
    "predicted_hx_c_interaction": "null_under_explicit_answer_writes",
    "h_alone_insufficient_for_c_probe": True,
    "c_alone_sufficient_for_c_probe": True,
    "schema_probe_requires_composition": True,
    "write_freeze_removes_new_c_effect": True,
    "pre_c_restore_removes_new_c_effect": True,
    "slot_mediation_removes_new_c_effect": True,
    "hx_c_claim_requires_c_alone_insufficient": True,
    "ordinary_memory_reported_separately": True,
}


def assert_no_future_probe(cases: list[AcquisitionCase]) -> None:
    for case in cases:
        events = [
            *case.history_a,
            *case.history_b,
            case.common_c,
            case.control_c0,
            case.c_probe,
            case.h_probe_a,
            case.h_probe_b,
            case.schema_probe_expected_a,
            case.schema_probe_expected_b,
        ]
        if any(event.later_probe for event in events):
            raise InvalidConfigError("future-probe leakage: later_probe=true in Acquisition-v1")


def predict_token(chassis: IntegratedChassis, event: BindingEvent) -> int:
    logits = chassis.probe(cue_ids(event))
    return int(logits[0, -1].argmax().item())


def probe_correct(chassis: IntegratedChassis, event: BindingEvent) -> int:
    return int(predict_token(chassis, event) == event.answer_token)


def write_events(chassis: IntegratedChassis, events: tuple[BindingEvent, ...]) -> None:
    for event in events:
        chassis.write_binding(cue_ids(event), event.answer_token)
        chassis.hard_boundary()


def form_history_state(
    chassis: IntegratedChassis, events: tuple[BindingEvent, ...]
) -> IntegratedMemoryState:
    chassis.reset_episodic()
    chassis.reset_context()
    write_events(chassis, events)
    return chassis.state.clone()


def _changed_e_slots(before: IntegratedMemoryState, after: IntegratedMemoryState) -> list[int]:
    if before.E is None or after.E is None:
        return []
    changed: list[int] = []
    n = int(before.E.keys.shape[0])
    for idx in range(n):
        same = (
            bool(before.E.keys[idx].eq(after.E.keys[idx]).all().item())
            and bool(before.E.values[idx].eq(after.E.values[idx]).all().item())
            and bool(before.E.occupancy[idx].eq(after.E.occupancy[idx]).all().item())
        )
        if not same:
            changed.append(idx)
    return changed


def restore_changed_slots(
    post: IntegratedMemoryState, pre: IntegratedMemoryState, slots: list[int]
) -> IntegratedMemoryState:
    out = post.clone()
    for slot in slots:
        out = substitute_slot(out, pre, slot, intervention_id=f"slot-mediate:{slot}")
    return out


def apply_common_event(
    chassis: IntegratedChassis,
    event: BindingEvent,
    *,
    freeze_e: bool = False,
    restore_pre: bool = False,
) -> dict[str, Any]:
    pre = chassis.state.clone()
    pre_hash = hash_state(pre)
    if freeze_e:
        overrides = RuntimeOverrides()
        apply_runtime_kind(overrides, "freeze-E")
        chassis.runtime.freeze_E_writes = True
        chassis.runtime.intervention_id = overrides.intervention_id
        _ = chassis.probe(cue_ids(event))
        chassis.hard_boundary()
        chassis.runtime.freeze_E_writes = None
        chassis.runtime.intervention_id = None
    else:
        chassis.write_binding(cue_ids(event), event.answer_token)
        chassis.hard_boundary()
    post = chassis.state.clone()
    post_hash = hash_state(post)
    changed = _changed_e_slots(pre, post)
    if restore_pre:
        chassis.state = pre.clone()
        chassis.hard_boundary()
    e_changed = pre_hash != post_hash
    return {
        "pre_hash": pre_hash,
        "post_hash": post_hash,
        "e_state_changed": bool(e_changed),
        "changed_slots": changed,
        "pre": pre,
        "post": post,
    }


def _cell(
    chassis: IntegratedChassis,
    history: tuple[BindingEvent, ...],
    event: BindingEvent,
    case: AcquisitionCase,
    *,
    freeze_e: bool = False,
    restore_pre: bool = False,
    mediate_slots: bool = False,
) -> dict[str, Any]:
    form_history_state(chassis, history)
    h_hash = hash_state(chassis.state)
    write_info = apply_common_event(chassis, event, freeze_e=freeze_e, restore_pre=restore_pre)
    if mediate_slots and not freeze_e and not restore_pre:
        slots = write_info["changed_slots"]
        if slots:
            chassis.state = restore_changed_slots(write_info["post"], write_info["pre"], slots)
            chassis.hard_boundary()
    c_ok = probe_correct(chassis, case.c_probe)
    h_a_ok = probe_correct(chassis, case.h_probe_a)
    h_b_ok = probe_correct(chassis, case.h_probe_b)
    schema_a_ok = probe_correct(chassis, case.schema_probe_expected_a)
    schema_b_ok = probe_correct(chassis, case.schema_probe_expected_b)
    return {
        "c_correct": c_ok,
        "h_a_correct": h_a_ok,
        "h_b_correct": h_b_ok,
        "schema_a_correct": schema_a_ok,
        "schema_b_correct": schema_b_ok,
        "history_hash": h_hash,
        "post_hash": hash_state(chassis.state),
        "e_state_changed": write_info["e_state_changed"],
        "changed_slots": write_info["changed_slots"],
        "freeze_e": int(freeze_e),
        "restore_pre": int(restore_pre),
        "mediate_slots": int(mediate_slots),
    }


def run_acquisition(
    chassis: IntegratedChassis,
    cases: list[AcquisitionCase],
) -> dict[str, Any]:
    """Crossed {Z_A, Z_B} × {C, C0} plus write-freeze, pre-C restore, and slot mediation."""
    if not cases:
        raise InvalidConfigError("Acquisition-v1 requires holdout cases")
    assert_no_future_probe(cases)
    rows: list[dict[str, Any]] = []
    mediation: list[dict[str, Any]] = []
    for case in cases:
        za_c = _cell(chassis, case.history_a, case.common_c, case)
        za_c0 = _cell(chassis, case.history_a, case.control_c0, case)
        zb_c = _cell(chassis, case.history_b, case.common_c, case)
        zb_c0 = _cell(chassis, case.history_b, case.control_c0, case)
        delta_a = za_c["c_correct"] - za_c0["c_correct"]
        delta_b = zb_c["c_correct"] - zb_c0["c_correct"]
        interaction = delta_a - delta_b
        schema_interaction = (za_c["schema_a_correct"] - zb_c["schema_a_correct"]) - (
            za_c0["schema_a_correct"] - zb_c0["schema_a_correct"]
        )
        form_history_state(chassis, ())
        c_only = apply_common_event(chassis, case.common_c)
        c_only_ok = probe_correct(chassis, case.c_probe)
        form_history_state(chassis, case.history_a)
        h_only_ok = probe_correct(chassis, case.c_probe)
        freeze = _cell(chassis, case.history_a, case.common_c, case, freeze_e=True)
        restore = _cell(chassis, case.history_a, case.common_c, case, restore_pre=True)
        mediate = _cell(chassis, case.history_a, case.common_c, case, mediate_slots=True)
        donor_before_c = form_history_state(chassis, case.history_b)
        chassis.state = replace_component(
            form_history_state(chassis, case.history_a),
            E=donor_before_c.E.clone() if donor_before_c.E is not None else None,
        )
        chassis.hard_boundary()
        apply_common_event(chassis, case.common_c)
        donor_c_ok = probe_correct(chassis, case.c_probe)
        row = {
            "seed": case.seed,
            "family": case.family,
            "partition": case.partition,
            "delta_a": delta_a,
            "delta_b": delta_b,
            "interaction": interaction,
            "schema_interaction": schema_interaction,
            "za_c_c": za_c["c_correct"],
            "za_c0_c": za_c0["c_correct"],
            "zb_c_c": zb_c["c_correct"],
            "zb_c0_c": zb_c0["c_correct"],
            "h_only_c_probe": h_only_ok,
            "c_only_c_probe": c_only_ok,
            "c_alone_sufficient": int(c_only_ok),
            "h_alone_insufficient": int(not h_only_ok),
            "za_c_e_changed": int(za_c["e_state_changed"]),
            "c_only_e_changed": int(c_only["e_state_changed"]),
            "present_behavior_h_a": za_c["h_a_correct"],
            "present_behavior_h_b": zb_c["h_b_correct"],
            "schema_a_after_c": za_c["schema_a_correct"],
            "schema_b_after_c": zb_c["schema_b_correct"],
            "donor_e_before_c_c_probe": donor_c_ok,
        }
        rows.append(row)
        mediation.append(
            {
                "seed": case.seed,
                "live_c_correct": za_c["c_correct"],
                "freeze_c_correct": freeze["c_correct"],
                "restore_c_correct": restore["c_correct"],
                "mediate_c_correct": mediate["c_correct"],
                "freeze_removes_c": int(za_c["c_correct"] == 1 and freeze["c_correct"] == 0),
                "restore_removes_c": int(za_c["c_correct"] == 1 and restore["c_correct"] == 0),
                "mediate_removes_c": int(za_c["c_correct"] == 1 and mediate["c_correct"] == 0),
                "live_changed_slots": ",".join(str(s) for s in za_c["changed_slots"]),
                "freeze_e_changed": freeze["e_state_changed"],
                "restore_e_hash_reverted": int(restore["post_hash"] != za_c["post_hash"]),
            }
        )
    n = float(len(rows) or 1)
    mean_interaction = sum(float(r["interaction"]) for r in rows) / n
    mean_delta_a = sum(float(r["delta_a"]) for r in rows) / n
    mean_delta_b = sum(float(r["delta_b"]) for r in rows) / n
    mean_schema = sum(float(r["schema_interaction"]) for r in rows) / n
    c_alone = sum(int(r["c_alone_sufficient"]) for r in rows) / n
    freeze_rate = sum(int(r["freeze_removes_c"]) for r in mediation) / n
    restore_rate = sum(int(r["restore_removes_c"]) for r in mediation) / n
    mediate_rate = sum(int(r["mediate_removes_c"]) for r in mediation) / n
    hx_c_claim = (
        abs(mean_interaction) >= 0.25
        and c_alone < 0.5
        and freeze_rate >= 0.75
        and restore_rate >= 0.75
    )
    return {
        "claims": REGISTERED_ACQUISITION_CLAIMS,
        "n": len(rows),
        "mean_delta_a": mean_delta_a,
        "mean_delta_b": mean_delta_b,
        "mean_interaction": mean_interaction,
        "mean_schema_interaction": mean_schema,
        "c_alone_sufficient_rate": c_alone,
        "h_only_c_probe_rate": sum(int(r["h_only_c_probe"]) for r in rows) / n,
        "ordinary_c_effect": mean_delta_a > 0.5 and mean_delta_b > 0.5,
        "write_freeze_removes_c_rate": freeze_rate,
        "pre_c_restore_removes_c_rate": restore_rate,
        "slot_mediation_removes_c_rate": mediate_rate,
        "hx_c_claim_earned": hx_c_claim,
        "history_conditioned_acquisition": "PASS" if hx_c_claim else "FAIL",
        "rows": rows,
        "mediation": mediation,
    }
