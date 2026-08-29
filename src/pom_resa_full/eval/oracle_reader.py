"""Oracle reader O1/O2 qualification and classification (RESA v0.1.6 §6.3)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.frozen_decoder import FrozenDecoder
from pom_resa_full.backbone.read_interfaces import complexity_rank
from pom_resa_full.chassis import IntegratedChassis, build_chassis
from pom_resa_full.config import ChassisConfig, FrozenReaderConfig, ThresholdSpec
from pom_resa_full.eval.oracle_payload import (
    OracleBinding,
    build_oracle_episodic,
    donor_answer_shifted,
    erase_bank,
    oracle_state_from_e,
    permute_values,
    random_same_shape,
)
from pom_resa_full.interventions.runtime import make_intervention_id
from pom_resa_full.interventions.slot_swap import substitute_slot
from pom_resa_full.interventions.whole_state import sham_restore
from pom_resa_full.state.schema import EpisodicState, IntegratedMemoryState

INJECTION_FAILURE = "INJECTION_FAILURE"
NONSELECTIVE_USE = "NONSELECTIVE_USE"
SELECTIVE_PASS = "SELECTIVE_PASS"


@dataclass
class ProbeResult:
    predicted_id: int
    target_id: int
    logprob_target: float
    logprob_pred: float
    margin: float
    correct: bool
    logits: torch.Tensor


def last_token_logprobs(logits: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(logits[0, -1].float(), dim=-1)


def probe_binding(
    chassis: IntegratedChassis, binding: OracleBinding, *, target_id: int | None = None
) -> ProbeResult:
    target = binding.answer_token if target_id is None else target_id
    logits = chassis.probe(binding.cue_ids())
    logp = last_token_logprobs(logits)
    pred = int(logp.argmax().item())
    lp_target = float(logp[target].item())
    lp_pred = float(logp[pred].item())
    # Margin vs best other vocab token.
    others = logp.clone()
    others[target] = torch.finfo(others.dtype).min
    best_other = float(others.max().item())
    return ProbeResult(
        predicted_id=pred,
        target_id=target,
        logprob_target=lp_target,
        logprob_pred=lp_pred,
        margin=lp_target - best_other,
        correct=pred == target,
        logits=logits.detach().cpu(),
    )


def _reader_config(base: ChassisConfig, interface: str) -> ChassisConfig:
    reader = replace(base.reader, interface=interface)
    return replace(base, reader=reader, work_package="F02")


def make_reader_chassis(
    config: ChassisConfig,
    decoder: FrozenDecoder,
    state: IntegratedMemoryState,
    interface: str,
) -> IntegratedChassis:
    return build_chassis(_reader_config(config, interface), state=state, decoder=decoder)


def evaluate_o1(
    config: ChassisConfig,
    decoder: FrozenDecoder,
    intact: EpisodicState,
    binding: OracleBinding,
    thresholds: ThresholdSpec,
    interface: str,
) -> dict[str, Any]:
    mem_chassis = make_reader_chassis(config, decoder, oracle_state_from_e(intact), interface)
    with_mem = probe_binding(mem_chassis, binding)
    no_mem = make_reader_chassis(config, decoder, oracle_state_from_e(intact), interface)
    no_mem.apply_intervention("force-no-memory", scope="o1")
    without = probe_binding(no_mem, binding)
    lift = with_mem.logprob_target - without.logprob_target
    passed = True
    if thresholds.o1_require_argmax and not with_mem.correct:
        passed = False
    if lift < thresholds.o1_min_logprob_lift:
        passed = False
    return {
        "interface": interface,
        "passed": passed,
        "with_memory_correct": with_mem.correct,
        "with_memory_predicted": with_mem.predicted_id,
        "without_memory_predicted": without.predicted_id,
        "logprob_lift": lift,
        "with_memory_logprob": with_mem.logprob_target,
        "without_memory_logprob": without.logprob_target,
        "force_no_memory_id": no_mem.runtime.intervention_id,
    }


def _accuracy(results: list[ProbeResult]) -> float:
    if not results:
        return 0.0
    return sum(1.0 for r in results if r.correct) / float(len(results))


def evaluate_condition(
    chassis: IntegratedChassis, bindings: list[OracleBinding]
) -> list[ProbeResult]:
    return [probe_binding(chassis, b) for b in bindings]


def classify_interface(
    *,
    o1: dict[str, Any],
    intact_results: list[ProbeResult],
    permuted_results: list[ProbeResult],
    erased_results: list[ProbeResult],
    random_results: list[ProbeResult],
    wrong_donor_results: list[ProbeResult],
    swap_ok: bool,
    thresholds: ThresholdSpec,
) -> str:
    if not o1["passed"]:
        return INJECTION_FAILURE
    intact_acc = _accuracy(intact_results)
    min_margin = min((r.margin for r in intact_results), default=0.0)
    control_acc = max(
        _accuracy(permuted_results),
        _accuracy(erased_results),
        _accuracy(random_results),
        _accuracy(wrong_donor_results),
    )
    selective = (
        intact_acc >= thresholds.o2_min_diagonal_accuracy
        and min_margin >= thresholds.o2_min_logprob_margin
        and swap_ok
        and control_acc <= thresholds.control_max_accuracy
    )
    if selective:
        return SELECTIVE_PASS
    return NONSELECTIVE_USE


def evaluate_slot_swaps(
    config: ChassisConfig,
    decoder: FrozenDecoder,
    intact_e: EpisodicState,
    donor_e: EpisodicState,
    bindings: list[OracleBinding],
    interface: str,
    thresholds: ThresholdSpec,
) -> tuple[bool, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    intact_state = oracle_state_from_e(intact_e)
    donor_state = oracle_state_from_e(donor_e)
    intact_chassis = make_reader_chassis(config, decoder, intact_state, interface)
    intact_probes = {b.slot: probe_binding(intact_chassis, b) for b in bindings}
    all_ok = True
    for target in bindings:
        iid = make_intervention_id(
            "slot-substitute", {"slot": str(target.slot), "interface": interface}
        )
        swapped = substitute_slot(intact_state, donor_state, target.slot, intervention_id=iid)
        chassis = make_reader_chassis(config, decoder, swapped, interface)
        for probe in bindings:
            result = probe_binding(chassis, probe)
            expected = (
                donor_answer_for(bindings, target.slot)
                if probe.slot == target.slot
                else probe.answer_token
            )
            intact_lp = intact_probes[probe.slot].logprob_target
            delta = result.logprob_target - intact_lp
            is_target = probe.slot == target.slot
            if is_target:
                ok = True
                if thresholds.slot_swap_target_must_change:
                    ok = result.predicted_id == expected
                if result.predicted_id == probe.answer_token:
                    ok = False
            else:
                ok = True
                if thresholds.slot_swap_unrelated_argmax_must_hold:
                    ok = result.predicted_id == probe.answer_token
                if abs(delta) > thresholds.slot_swap_unrelated_max_logprob_abs_delta:
                    ok = False
            all_ok = all_ok and ok
            rows.append(
                {
                    "interface": interface,
                    "kind": "donor",
                    "target_slot": target.slot,
                    "probe_slot": probe.slot,
                    "predicted_id": result.predicted_id,
                    "expected_id": expected,
                    "intact_id": probe.answer_token,
                    "correct": int(result.predicted_id == expected),
                    "logprob_target": result.logprob_target,
                    "logprob_delta_from_intact": delta,
                    "collateral": int(not is_target),
                    "ok": int(ok),
                    "intervention_id": iid,
                }
            )
        sham_id = make_intervention_id(
            "sham", {"slot": str(target.slot), "interface": interface, "pair": "slot-swap"}
        )
        sham_state = sham_restore(
            intact_state, sham_pair_id=f"slot-swap:{target.slot}", intervention_id=sham_id
        )
        sham_chassis = make_reader_chassis(config, decoder, sham_state, interface)
        sham_result = probe_binding(sham_chassis, target)
        sham_ok = sham_result.predicted_id == target.answer_token
        all_ok = all_ok and sham_ok
        rows.append(
            {
                "interface": interface,
                "kind": "sham",
                "target_slot": target.slot,
                "probe_slot": target.slot,
                "predicted_id": sham_result.predicted_id,
                "expected_id": target.answer_token,
                "intact_id": target.answer_token,
                "correct": int(sham_ok),
                "logprob_target": sham_result.logprob_target,
                "logprob_delta_from_intact": (
                    sham_result.logprob_target - intact_probes[target.slot].logprob_target
                ),
                "collateral": 0,
                "ok": int(sham_ok),
                "intervention_id": sham_id,
            }
        )
    return all_ok, rows


def donor_answer_for(bindings: list[OracleBinding], slot: int) -> int:
    n = len(bindings)
    by_slot = {b.slot: b for b in bindings}
    return by_slot[(slot + 1) % n].answer_token


def qualify_interface(
    frozen: FrozenReaderConfig,
    decoder: FrozenDecoder,
    bindings: list[OracleBinding],
    interface: str,
) -> dict[str, Any]:
    chassis_cfg = frozen.chassis
    spec = frozen.oracle
    intact = build_oracle_episodic(
        decoder,
        bindings,
        n_slots=chassis_cfg.episodic.n_slots,
        value_scale=spec.value_scale,
        key_dim=chassis_cfg.episodic.key_dim,
        value_dim=chassis_cfg.episodic.value_dim,
    )
    donor = donor_answer_shifted(
        decoder,
        bindings,
        n_slots=chassis_cfg.episodic.n_slots,
        value_scale=spec.value_scale,
        key_dim=chassis_cfg.episodic.key_dim,
        value_dim=chassis_cfg.episodic.value_dim,
    )
    permuted = permute_values(intact)
    erased = erase_bank(intact)
    rnd = random_same_shape(intact, seed=spec.seed + 17)

    o1 = evaluate_o1(chassis_cfg, decoder, intact, bindings[0], frozen.thresholds, interface)
    intact_ch = make_reader_chassis(chassis_cfg, decoder, oracle_state_from_e(intact), interface)
    intact_results = evaluate_condition(intact_ch, bindings)
    perm_ch = make_reader_chassis(chassis_cfg, decoder, oracle_state_from_e(permuted), interface)
    perm_results = evaluate_condition(perm_ch, bindings)
    erase_ch = make_reader_chassis(chassis_cfg, decoder, oracle_state_from_e(erased), interface)
    erase_results = evaluate_condition(erase_ch, bindings)
    rand_ch = make_reader_chassis(chassis_cfg, decoder, oracle_state_from_e(rnd), interface)
    rand_results = evaluate_condition(rand_ch, bindings)
    wrong_ch = make_reader_chassis(chassis_cfg, decoder, oracle_state_from_e(donor), interface)
    wrong_results = evaluate_condition(wrong_ch, bindings)
    swap_ok, swap_rows = evaluate_slot_swaps(
        chassis_cfg, decoder, intact, donor, bindings, interface, frozen.thresholds
    )
    classification = classify_interface(
        o1=o1,
        intact_results=intact_results,
        permuted_results=perm_results,
        erased_results=erase_results,
        random_results=rand_results,
        wrong_donor_results=wrong_results,
        swap_ok=swap_ok,
        thresholds=frozen.thresholds,
    )
    selectivity_rows: list[dict[str, Any]] = []
    condition_map = {
        "o2_intact": intact_results,
        "o2_permuted": perm_results,
        "o2_erased": erase_results,
        "o2_random": rand_results,
        "o2_wrong_donor": wrong_results,
    }
    for condition, results in condition_map.items():
        for binding, result in zip(bindings, results, strict=True):
            selectivity_rows.append(
                {
                    "interface": interface,
                    "condition": condition,
                    "cue_id": binding.id,
                    "cue_slot": binding.slot,
                    "answer_id": binding.answer_token,
                    "predicted_id": result.predicted_id,
                    "correct": int(result.correct),
                    "logprob_target": result.logprob_target,
                    "logprob_pred": result.logprob_pred,
                    "margin": result.margin,
                }
            )
    selectivity_rows.append(
        {
            "interface": interface,
            "condition": "o1_memory",
            "cue_id": bindings[0].id,
            "cue_slot": bindings[0].slot,
            "answer_id": bindings[0].answer_token,
            "predicted_id": o1["with_memory_predicted"],
            "correct": int(o1["with_memory_correct"]),
            "logprob_target": o1["with_memory_logprob"],
            "logprob_pred": o1["with_memory_logprob"],
            "margin": o1["logprob_lift"],
        }
    )
    selectivity_rows.append(
        {
            "interface": interface,
            "condition": "o1_no_memory",
            "cue_id": bindings[0].id,
            "cue_slot": bindings[0].slot,
            "answer_id": bindings[0].answer_token,
            "predicted_id": o1["without_memory_predicted"],
            "correct": int(o1["without_memory_predicted"] == bindings[0].answer_token),
            "logprob_target": o1["without_memory_logprob"],
            "logprob_pred": o1["without_memory_logprob"],
            "margin": 0.0,
        }
    )
    return {
        "interface": interface,
        "classification": classification,
        "o1": o1,
        "intact_accuracy": _accuracy(intact_results),
        "permuted_accuracy": _accuracy(perm_results),
        "erased_accuracy": _accuracy(erase_results),
        "random_accuracy": _accuracy(rand_results),
        "wrong_donor_accuracy": _accuracy(wrong_results),
        "swap_ok": swap_ok,
        "selectivity_rows": selectivity_rows,
        "swap_rows": swap_rows,
        "complexity": complexity_rank(interface),
        "trainable_parameter_count": 0,
        "injection_layer": chassis_cfg.reader.injection_layer,
        "gating": chassis_cfg.reader.gating,
    }


def select_frozen_interface(results: list[dict[str, Any]]) -> str | None:
    passing = [r for r in results if r["classification"] == SELECTIVE_PASS]
    if not passing:
        return None
    passing.sort(key=lambda r: r["complexity"])
    return str(passing[0]["interface"])


class OracleReader:
    name = "oracle_reader"
    variant = "o1_o2"

    def qualify(self, frozen: FrozenReaderConfig, decoder: FrozenDecoder) -> dict[str, Any]:
        from pom_resa_full.eval.oracle_payload import load_oracle_bindings

        bindings = load_oracle_bindings(frozen.oracle)
        reports = [
            qualify_interface(frozen, decoder, bindings, name)
            for name in frozen.chassis.reader.candidates
        ]
        selected = select_frozen_interface(reports)
        return {"reports": reports, "selected_interface": selected, "bindings": bindings}
