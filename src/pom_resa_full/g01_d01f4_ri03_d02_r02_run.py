"""Executable body of G01-D01F4-RI03-D02-R02."""

from __future__ import annotations

import time
from typing import Any

import torch

from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_LAYERS, build_qwen3_8b, pin_payload
from pom_resa_full.config import load_g01_d01f3_m01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.firewall import FixturePartition
from pom_resa_full.fixtures.g01_d01f4_ri03_d02_r02_holdout import (
    ANSWER_PREFIX_PROBES,
    CALIBRATION_FIXTURE_NAME,
    CALIBRATION_SEED_OFFSET,
    CUE_PREFIX_PROBES,
    DEVELOPMENT_CAUSAL_LAYER_COUNT,
    DEVELOPMENT_LAYER_PROBE_POSITIONS,
    DONOR_SPECIFICITY_MIN,
    FORMAT_ID,
    FORMAT_SPEC,
    LAYER_GROUP_NAMES,
    LOCALIZATION_DEV_FIXTURE_NAME,
    LOCALIZATION_DEV_SEED_OFFSET,
    MAX_ANSWER_TOKEN_LEN,
    MIN_ELIGIBLE_SURFACES,
    MIN_QUAL_EVALUATIONS,
    N_BINDINGS,
    N_CALIBRATION_BANKS,
    N_LOCALIZATION_DEV_BANKS,
    N_REDUCTION_QUAL_BANKS,
    N_TASK4_QUAL_BANKS,
    POM_INHERITED_STATE_CEILING_BYTES,
    POSITION_SELECTION_ALGORITHM,
    PREFERRED_ANSWER_TOKEN_LEN,
    REDUCTION_QUAL_FIXTURE_NAME,
    REDUCTION_QUAL_SEED_OFFSET,
    REDUCTION_RUNGS,
    RI03_D02_R02_DEV_NAMESPACE,
    RI03_D02_R02_QUAL_NAMESPACE,
    TASK4_QUAL_FIXTURE_NAME,
    TASK4_QUAL_SEED_OFFSET,
    WRONG_PERM_SEED_OFFSET,
    banks_payload,
    build_banks,
    eligible_surfaces,
    fixture_path,
    freeze_generator_registration,
    load_banks,
    r02_blocked_token_ids,
    ri03_d02_r02_seed,
    two_token_surfaces,
    write_fixture,
)
from pom_resa_full.g01_d01f2 import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f2_e01 import _peak_alloc_bytes, _qwen3_8b_tokenizer, _write_csv
from pom_resa_full.g01_d01f2_r01 import snapshot_dir_artifacts, verify_sealed
from pom_resa_full.g01_d01f3_m01 import config_path
from pom_resa_full.g01_d01f4_g00_d02 import enable_ordinary_serving_cache
from pom_resa_full.g01_d01f4_ri03 import CLASS_B as RI03_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d01 import CLASS_E as RI03_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02 import CLASS_B as RI03_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02 import (
    capture_prefill_cache,
    empty_cache_like,
    kv_byte_size,
    mask_cache_layers,
    mask_cache_positions,
)
from pom_resa_full.g01_d01f4_ri03_d02_r01 import CLASS_E as RI03_D02_R01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02_r02 import (
    ALLOWED_CLASSES,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    INTERPRETATION_CORRECTIONS,
    RI03_D02_R01_REQUIRED_ARTIFACTS,
    RI03_D02_REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    AssociationProbe,
    assert_firewalls,
    assert_ri03_d02_r02_provenance,
    build_probe,
    classify_primary,
    donor_specificity_pass,
    firewall_rows,
    frozen_layer_groups,
    full_context_probe_qualified,
    keep_for_rung,
    mean_value,
    median_value,
    merge_ab,
    merge_abc,
    next_stage_for,
    out_dir,
    prefix_logits,
    rank_positions_for_bank,
    ri03_d02_dir,
    ri03_d02_r01_dir,
    rung_functionally_qualified,
    score_candidates_from_logits,
    score_condition,
    transplant_functionally_ok,
)
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES
from pom_resa_full.telemetry.artifact_manifest import file_record, write_json, write_manifest
from pom_resa_full.telemetry.resource_ledger import (
    CHARGED_STATUS_PENDING,
    HARD_STOP_USD,
    ResourceLedger,
    load_provider_quote,
    scientific_spend_entry,
)


def recovery_retain(lift: float, full_lift: float) -> float:
    if abs(full_lift) <= 1e-9:
        return 1.0 if lift > 0.0 else 0.0
    return float(lift / full_lift)


def _emit_banks(
    *,
    offset: int,
    name: str,
    role: str,
    namespace: str,
    qualification: bool,
    n_banks: int,
    prefix: str,
    cue_pool: list[Any],
    answer_pool: list[Any],
    answer_token_len: int,
) -> list[dict[str, Any]]:
    seed = ri03_d02_r02_seed(offset, qualification=qualification)
    wrong_seed = ri03_d02_r02_seed(WRONG_PERM_SEED_OFFSET, qualification=False)
    banks = build_banks(
        prefix=prefix,
        n_banks=n_banks,
        seed_hex=seed,
        wrong_seed_hex=wrong_seed,
        cue_pool=cue_pool,
        answer_pool=answer_pool,
    )
    path = fixture_path(name)
    write_fixture(
        banks_payload(
            banks,
            partition=FixturePartition.DEV,
            namespace=namespace,
            seed_offset=offset,
            seed=seed,
            role=role,
            answer_token_len=answer_token_len,
        ),
        path,
        role="dev",
    )
    return load_banks(path, role="dev")


def _probes_for_banks(tokenizer: Any, banks: list[dict[str, Any]]) -> list[list[AssociationProbe]]:
    grouped: list[list[AssociationProbe]] = []
    for bank in banks:
        probes = [build_probe(tokenizer, bank, slot) for slot in range(N_BINDINGS)]
        grouped.append(probes)
    return grouped


def _score_abc(
    module: Any,
    tokenizer: Any,
    probe: AssociationProbe,
    *,
    device: torch.device,
    intact_cache: Any | None = None,
    keep_positions: list[int] | None = None,
    keep_layers: set[int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    row_a = score_condition(module, tokenizer, probe, device=device, condition="A")
    row_b = score_condition(module, tokenizer, probe, device=device, condition="B")
    row_c = score_condition(
        module,
        tokenizer,
        probe,
        device=device,
        condition="C",
        source_cache=intact_cache,
        keep_positions=keep_positions,
        keep_layers=keep_layers,
    )
    return merge_abc(row_a, row_b, row_c), row_a, row_b, row_c


def _donor_bundle(
    module: Any,
    tokenizer: Any,
    probe: AssociationProbe,
    unrelated: AssociationProbe,
    *,
    device: torch.device,
    intact_cache: Any | None = None,
    wrong_cache: Any | None = None,
    unrelated_cache: Any | None = None,
    keep_positions: list[int] | None = None,
    keep_layers: set[int] | None = None,
    row_a: dict[str, Any] | None = None,
    row_b: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any], bool]:
    if row_a is None:
        row_a = score_condition(module, tokenizer, probe, device=device, condition="A")
    if row_b is None:
        row_b = score_condition(module, tokenizer, probe, device=device, condition="B")
    row_c = score_condition(
        module,
        tokenizer,
        probe,
        device=device,
        condition="C",
        source_cache=intact_cache,
        keep_positions=keep_positions,
        keep_layers=keep_layers,
    )
    merged = merge_abc(row_a, row_b, row_c)
    erase = score_condition(
        module,
        tokenizer,
        probe,
        device=device,
        condition="C",
        source_cache=intact_cache,
        erase=True,
        keep_positions=keep_positions,
        keep_layers=keep_layers,
    )
    wrong = score_condition(
        module,
        tokenizer,
        probe,
        device=device,
        condition="C",
        source_cache=wrong_cache,
        donor_memory_ids=probe.donor_memory_ids,
        keep_positions=keep_positions,
        keep_layers=keep_layers,
    )
    sham = score_condition(
        module,
        tokenizer,
        probe,
        device=device,
        condition="C",
        source_cache=intact_cache,
        donor_memory_ids=probe.donor_memory_ids,
        sham_same_binding=True,
        keep_positions=keep_positions,
        keep_layers=keep_layers,
    )
    unrelated_row = score_condition(
        module,
        tokenizer,
        probe,
        device=device,
        condition="C",
        source_cache=unrelated_cache,
        donor_memory_ids=unrelated.memory_ids,
        keep_positions=keep_positions,
        keep_layers=keep_layers,
    )
    controls = {
        "erase": erase,
        "wrong_valid_donor": wrong,
        "sham": sham,
        "unrelated_donor": unrelated_row,
    }
    return merged, controls, row_b, donor_specificity_pass(merged, controls, row_b)


def run_g01_d01f4_ri03_d02_r02(*, persist_ledger: bool = True) -> dict[str, Any]:  # noqa: C901
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    identity = assert_ri03_d02_r02_provenance()
    assert_firewalls()
    d02_snap = snapshot_dir_artifacts(
        ri03_d02_dir(),
        RI03_D02_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=RI03_D02_PRIMARY,
    )
    r01_snap = snapshot_dir_artifacts(
        ri03_d02_r01_dir(),
        RI03_D02_R01_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=RI03_D02_R01_PRIMARY,
    )

    o = out_dir()
    o.mkdir(parents=True, exist_ok=True)
    (o / ".gitignore").write_text(
        "snapshot/\nworker/\ncache/\n*.safetensors\n*.pt\nrun.log\n",
        encoding="utf-8",
    )
    log_path = o / "run.log"
    log_path.write_text("", encoding="utf-8")

    def log(message: str) -> None:
        line = f"[{WORK_PACKAGE}] {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    write_json(o / "interpretation_corrections.json", INTERPRETATION_CORRECTIONS)
    write_json(
        o / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
            "does_not_use_compact_e": True,
            "does_not_train_reader": True,
            "does_not_train_semantic_writer": True,
            "does_not_train_governance": True,
            "does_not_score_memorytrap": True,
            "does_not_open_61000": True,
            "does_not_implement_f12": True,
            "real_kv_are_experimenter_only_oracle_state": True,
            "fixture_registration": freeze_generator_registration(),
            "interpretation_corrections": INTERPRETATION_CORRECTIONS,
            "backbone": pin_payload(),
            "tokenization_policy": "plain_text_add_special_tokens_false",
            "position_selection_algorithm": POSITION_SELECTION_ALGORITHM,
            "format_spec": FORMAT_SPEC,
            "r01_preserved_exactly": RI03_D02_R01_PRIMARY,
            **identity,
        },
    )

    log("building frozen Qwen3-8B")
    cfg = load_g01_d01f3_m01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    module = decoder.module
    enable_ordinary_serving_cache(module)
    tokenizer = _qwen3_8b_tokenizer()
    device = torch.device(decoder.device)

    blocked = r02_blocked_token_ids(tokenizer=tokenizer)
    log("TASK 1: contextual tokenization firewall / eligible surfaces")
    cue_pool = eligible_surfaces(
        tokenizer, blocked=blocked, prefixes=CUE_PREFIX_PROBES, token_len=1
    )
    answer_pool_1 = eligible_surfaces(
        tokenizer, blocked=blocked, prefixes=ANSWER_PREFIX_PROBES, token_len=1
    )
    answer_token_len = PREFERRED_ANSWER_TOKEN_LEN
    answer_pool = answer_pool_1
    if len(answer_pool_1) < MIN_ELIGIBLE_SURFACES:
        log(
            f"  one-token answer pool size={len(answer_pool_1)} < {MIN_ELIGIBLE_SURFACES}; "
            "permitting fixed two-token completions"
        )
        answer_token_len = MAX_ANSWER_TOKEN_LEN
        seed_hex = ri03_d02_r02_seed(CALIBRATION_SEED_OFFSET, qualification=False)
        answer_pool = two_token_surfaces(
            tokenizer,
            one_token=answer_pool_1,
            prefixes=ANSWER_PREFIX_PROBES,
            limit=MIN_ELIGIBLE_SURFACES,
            rng_seed_hex=seed_hex,
        )
    log(f"  cue pool={len(cue_pool)} answer pool={len(answer_pool)} token_len={answer_token_len}")
    if len(cue_pool) < MIN_ELIGIBLE_SURFACES or len(answer_pool) < N_BINDINGS * 10:
        return _finalize(
            o=o,
            primary=CLASS_F,
            persist_ledger=persist_ledger,
            t0=t0,
            d02_snap=d02_snap,
            r01_snap=r01_snap,
            extra={
                "task_qualified": False,
                "transplant_ok": False,
                "protocol_ok": False,
                "stop_reason": CLASS_F,
            },
        )

    log("TASK 1/2: development calibration bank for format/tokenization only")
    cal_banks = _emit_banks(
        offset=CALIBRATION_SEED_OFFSET,
        name=CALIBRATION_FIXTURE_NAME,
        role="format_tokenization_calibration",
        namespace=RI03_D02_R02_DEV_NAMESPACE,
        qualification=False,
        n_banks=N_CALIBRATION_BANKS,
        prefix="cal",
        cue_pool=cue_pool,
        answer_pool=answer_pool,
        answer_token_len=answer_token_len,
    )
    cal_grouped = _probes_for_banks(tokenizer, cal_banks)
    firewall_cal: list[dict[str, Any]] = []
    protocol_ok = True
    for probes in cal_grouped:
        for probe in probes:
            firewall_cal.extend(firewall_rows(probe))
            if not probe.prefix_stable or not all(c.prefix_stable for c in probe.candidates):
                protocol_ok = False
                log(f"  prefix-unstable {probe.eval_id}")
    _write_csv(o / "task1_tokenization_firewall.csv", firewall_cal)
    write_json(
        o / "selected_format.json",
        {
            **FORMAT_SPEC,
            "frozen_before_qualification_banks_opened": True,
            "selection_rule": (
                "single prospectively registered lookup-table format; calibration used "
                "only to verify format/tokenization; no outcome-based template selection"
            ),
            "answer_token_len": answer_token_len,
            "calibration_prefix_stable": protocol_ok,
            "n_calibration_evaluations": sum(len(g) for g in cal_grouped),
        },
    )
    log(f"TASK 2: froze format {FORMAT_ID}")
    if not protocol_ok:
        return _finalize(
            o=o,
            primary=CLASS_F,
            persist_ledger=persist_ledger,
            t0=t0,
            d02_snap=d02_snap,
            r01_snap=r01_snap,
            extra={
                "task_qualified": False,
                "transplant_ok": False,
                "protocol_ok": False,
                "stop_reason": CLASS_F,
            },
        )

    log("TASK 4: opening disjoint qualification banks")
    used_surfaces: set[str] = set()
    for bank in cal_banks:
        for item in bank["items"]:
            used_surfaces.add(str(item["cue_surface"]))
            used_surfaces.add(str(item["answer_surface"]))
    cue_pool_q = [c for c in cue_pool if c.surface not in used_surfaces]
    answer_pool_q = [a for a in answer_pool if a.surface not in used_surfaces]
    t4_banks = _emit_banks(
        offset=TASK4_QUAL_SEED_OFFSET,
        name=TASK4_QUAL_FIXTURE_NAME,
        role="task4_qualification",
        namespace=RI03_D02_R02_QUAL_NAMESPACE,
        qualification=True,
        n_banks=N_TASK4_QUAL_BANKS,
        prefix="t4q",
        cue_pool=cue_pool_q,
        answer_pool=answer_pool_q,
        answer_token_len=answer_token_len,
    )
    t4_grouped = _probes_for_banks(tokenizer, t4_banks)
    t4_probes = [p for group in t4_grouped for p in group]
    if len(t4_probes) < MIN_QUAL_EVALUATIONS:
        raise InvalidConfigError(
            f"qualification evaluations {len(t4_probes)} < required {MIN_QUAL_EVALUATIONS}"
        )
    firewall_t4: list[dict[str, Any]] = []
    for probe in t4_probes:
        firewall_t4.extend(firewall_rows(probe))
        if not probe.prefix_stable or not all(c.prefix_stable for c in probe.candidates):
            _write_csv(o / "task4_tokenization_firewall.csv", firewall_t4)
            return _finalize(
                o=o,
                primary=CLASS_F,
                persist_ledger=persist_ledger,
                t0=t0,
                d02_snap=d02_snap,
                r01_snap=r01_snap,
                extra={"protocol_ok": False, "stop_reason": "qualification_prefix_unstable"},
            )
    _write_csv(o / "task4_tokenization_firewall.csv", firewall_t4)

    t4_rows: list[dict[str, Any]] = []
    free_rows: list[dict[str, Any]] = []
    cached_ab: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for probes in t4_grouped:
        for probe in probes:
            row_a = score_condition(module, tokenizer, probe, device=device, condition="A")
            row_b = score_condition(module, tokenizer, probe, device=device, condition="B")
            cached_ab[probe.eval_id] = (row_a, row_b)
            merged = merge_ab(row_a, row_b)
            merged["phase"] = "task4_qualification"
            t4_rows.append(merged)
            free_rows.append(
                {
                    "eval_id": probe.eval_id,
                    "condition": "A_full_context",
                    "greedy_text": row_a["greedy_text"],
                    "winner_index": row_a["winner_index"],
                    "candidate_correct": row_a["candidate_correct"],
                    "global_vocab_target_rank": row_a["global_vocab_target_rank"],
                    "descriptive_only": True,
                }
            )
            free_rows.append(
                {
                    "eval_id": probe.eval_id,
                    "condition": "B_no_memory",
                    "greedy_text": row_b["greedy_text"],
                    "winner_index": row_b["winner_index"],
                    "candidate_correct": row_b["candidate_correct"],
                    "global_vocab_target_rank": row_b["global_vocab_target_rank"],
                    "descriptive_only": True,
                }
            )
            log(
                f"  QUAL {probe.eval_id}: accA={row_a['candidate_correct']} "
                f"accB={row_b['candidate_correct']} marginA={row_a['association_margin']:.3f} "
                f"lift={merged['lift_logprob_a_minus_b']:.3f}"
            )
    _write_csv(o / "task4_qualification.csv", t4_rows)
    _write_csv(o / "task4_free_generation.csv", free_rows)

    task_qualified = full_context_probe_qualified(t4_rows)
    write_json(
        o / "task4_gate.json",
        {
            "format_id": FORMAT_ID,
            "n_evaluations": len(t4_rows),
            "candidate_accuracy_a": mean_value(t4_rows, "control_a_candidate_correct"),
            "candidate_accuracy_b": mean_value(t4_rows, "control_b_candidate_correct"),
            "mean_association_margin_a": mean_value(t4_rows, "control_a_margin"),
            "median_association_margin_a": median_value(t4_rows, "control_a_margin"),
            "mean_logprob_lift_a_minus_b": mean_value(t4_rows, "lift_logprob_a_minus_b"),
            "task_qualified": task_qualified,
            "open_ended_generation_is_descriptive_only": True,
        },
    )
    if not task_qualified:
        log("TASK 4 gate failed; STOP")
        return _finalize(
            o=o,
            primary=CLASS_E,
            persist_ledger=persist_ledger,
            t0=t0,
            d02_snap=d02_snap,
            r01_snap=r01_snap,
            extra={
                "task_qualified": False,
                "transplant_ok": False,
                "protocol_ok": True,
                "stop_reason": CLASS_E,
            },
        )

    log("TASK 5: functional real-KV transplant")
    task5_rows: list[dict[str, Any]] = []
    task5_control_rows: list[dict[str, Any]] = []
    donor_passes = 0
    for group_i, probes in enumerate(t4_grouped):
        unrelated = t4_grouped[(group_i + 1) % len(t4_grouped)][0]
        intact_cache = capture_prefill_cache(module, probes[0].memory_ids, device=device)
        wrong_cache = capture_prefill_cache(module, probes[0].donor_memory_ids, device=device)
        unrelated_cache = capture_prefill_cache(module, unrelated.memory_ids, device=device)
        for probe in probes:
            row_a, row_b = cached_ab[probe.eval_id]
            intact, controls, _row_b, ok = _donor_bundle(
                module,
                tokenizer,
                probe,
                unrelated,
                device=device,
                intact_cache=intact_cache,
                wrong_cache=wrong_cache,
                unrelated_cache=unrelated_cache,
                row_a=row_a,
                row_b=row_b,
            )
            intact["control"] = "intact"
            intact["phase"] = "task5_transplant"
            task5_rows.append(intact)
            if ok:
                donor_passes += 1
            for name, row in controls.items():
                row["control"] = name
                row["eval_id"] = probe.eval_id
                task5_control_rows.append(row)
            log(
                f"  {probe.eval_id}: rec_m={intact['recovery_margin']:.3f} "
                f"rec_lp={intact['recovery_logprob']:.3f} "
                f"accC={intact['transplant_candidate_correct']} "
                f"agreeA={intact['agree_c_with_a']} donor={ok}"
            )
    _write_csv(o / "task5_transplant.csv", task5_rows)
    _write_csv(o / "task5_donor_controls.csv", task5_control_rows)
    donor_rate = float(donor_passes) / float(max(1, len(task5_rows)))
    transplant_ok = transplant_functionally_ok(task5_rows) and donor_rate >= DONOR_SPECIFICITY_MIN
    write_json(
        o / "task5_gate.json",
        {
            "candidate_accuracy_c": mean_value(task5_rows, "transplant_candidate_correct"),
            "mean_margin_recovery": mean_value(task5_rows, "recovery_margin"),
            "mean_logprob_recovery": mean_value(task5_rows, "recovery_logprob"),
            "agree_c_with_a": mean_value(task5_rows, "agree_c_with_a"),
            "donor_pass_rate": donor_rate,
            "transplant_ok": transplant_ok,
        },
    )
    if not transplant_ok:
        log("TASK 5 failed despite qualified A; STOP")
        return _finalize(
            o=o,
            primary=CLASS_D,
            persist_ledger=persist_ledger,
            t0=t0,
            d02_snap=d02_snap,
            r01_snap=r01_snap,
            extra={
                "task_qualified": True,
                "transplant_ok": False,
                "protocol_ok": True,
                "stop_reason": CLASS_D,
            },
        )

    return _run_reduction_and_beyond(
        module=module,
        tokenizer=tokenizer,
        device=device,
        o=o,
        log=log,
        persist_ledger=persist_ledger,
        t0=t0,
        d02_snap=d02_snap,
        r01_snap=r01_snap,
        cue_pool=cue_pool,
        answer_pool=answer_pool,
        answer_token_len=answer_token_len,
        used_surfaces=used_surfaces,
        t4_banks=t4_banks,
        t4_rows=t4_rows,
    )


def _run_reduction_and_beyond(  # noqa: C901
    *,
    module: Any,
    tokenizer: Any,
    device: torch.device,
    o: Any,
    log: Any,
    persist_ledger: bool,
    t0: float,
    d02_snap: dict[str, Any],
    r01_snap: dict[str, Any],
    cue_pool: list[Any],
    answer_pool: list[Any],
    answer_token_len: int,
    used_surfaces: set[str],
    t4_banks: list[dict[str, Any]],
    t4_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    log("TASK 6: development localization")
    for bank in t4_banks:
        for item in bank["items"]:
            used_surfaces.add(str(item["cue_surface"]))
            used_surfaces.add(str(item["answer_surface"]))
    cue_pool_l = [c for c in cue_pool if c.surface not in used_surfaces]
    answer_pool_l = [a for a in answer_pool if a.surface not in used_surfaces]
    loc_banks = _emit_banks(
        offset=LOCALIZATION_DEV_SEED_OFFSET,
        name=LOCALIZATION_DEV_FIXTURE_NAME,
        role="localization_development",
        namespace=RI03_D02_R02_DEV_NAMESPACE,
        qualification=False,
        n_banks=N_LOCALIZATION_DEV_BANKS,
        prefix="loc",
        cue_pool=cue_pool_l,
        answer_pool=answer_pool_l,
        answer_token_len=answer_token_len,
    )
    loc_grouped = _probes_for_banks(tokenizer, loc_banks)
    if not all(p.prefix_stable for group in loc_grouped for p in group):
        raise InvalidConfigError("localization fixtures must be prefix-stable")

    loc_rows: list[dict[str, Any]] = []
    ranked_by_loc: dict[str, list[int]] = {}
    for probes in loc_grouped:
        loc = rank_positions_for_bank(module, tokenizer, probes, device=device)
        loc_rows.extend(loc["rows"])
        ranked_by_loc[probes[0].bank_id] = loc["ranked_positions"]
        log(f"  loc {probes[0].bank_id}: top={loc['ranked_positions'][:8]}")
    _write_csv(o / "task6_localization.csv", loc_rows)

    log("TASK 6: freeze development causal layer group")
    layer_scores = {layer: 0.0 for layer in range(QWEN3_8B_LAYERS)}
    for probes in loc_grouped:
        ranked = ranked_by_loc[probes[0].bank_id]
        keep = keep_for_rung(ranked, DEVELOPMENT_LAYER_PROBE_POSITIONS, len(probes[0].memory_ids))
        cache = capture_prefill_cache(module, probes[0].memory_ids, device=device)
        pos_cache = mask_cache_positions(cache, keep)
        ref = empty_cache_like(cache)
        for layer in range(QWEN3_8B_LAYERS):
            layer_cache = mask_cache_layers(pos_cache, keep_layers={layer}, reference=ref)
            for probe in probes:
                logits = prefix_logits(module, probe.suffix_ids, device=device, cache=layer_cache)
                scores, _ = score_candidates_from_logits(
                    module,
                    logits,
                    probe.candidates,
                    device=device,
                    prefix_ids=probe.suffix_ids,
                    cache=layer_cache,
                )
                layer_scores[layer] += float(scores[probe.correct_index])
    causal_ranked = sorted(layer_scores, key=lambda layer: (-layer_scores[layer], layer))
    causal_layers = causal_ranked[:DEVELOPMENT_CAUSAL_LAYER_COUNT]
    write_json(
        o / "position_selection_algorithm.json",
        {
            **POSITION_SELECTION_ALGORITHM,
            "frozen_before_reduction_holdout": True,
            "dev_causal_layers": causal_layers,
            "dev_causal_layer_selection": (
                "mean single-layer restoration correct-answer logprob on localization-dev "
                f"with top-{DEVELOPMENT_LAYER_PROBE_POSITIONS} restoration-ranked positions"
            ),
        },
    )
    log(f"  froze dev_causal_layers={causal_layers}")

    log("TASK 7: reduction qualification banks")
    for bank in loc_banks:
        for item in bank["items"]:
            used_surfaces.add(str(item["cue_surface"]))
            used_surfaces.add(str(item["answer_surface"]))
    cue_pool_r = [c for c in cue_pool if c.surface not in used_surfaces]
    answer_pool_r = [a for a in answer_pool if a.surface not in used_surfaces]
    red_banks = _emit_banks(
        offset=REDUCTION_QUAL_SEED_OFFSET,
        name=REDUCTION_QUAL_FIXTURE_NAME,
        role="reduction_qualification",
        namespace=RI03_D02_R02_QUAL_NAMESPACE,
        qualification=True,
        n_banks=N_REDUCTION_QUAL_BANKS,
        prefix="red",
        cue_pool=cue_pool_r,
        answer_pool=answer_pool_r,
        answer_token_len=answer_token_len,
    )
    red_grouped = _probes_for_banks(tokenizer, red_banks)
    if not all(p.prefix_stable for group in red_grouped for p in group):
        raise InvalidConfigError("reduction fixtures must be prefix-stable")

    ranked_by_red: dict[str, list[int]] = {}
    for probes in red_grouped:
        loc = rank_positions_for_bank(module, tokenizer, probes, device=device)
        ranked_by_red[probes[0].bank_id] = loc["ranked_positions"]

    red_ab: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for probes in red_grouped:
        for probe in probes:
            red_ab[probe.eval_id] = (
                score_condition(module, tokenizer, probe, device=device, condition="A"),
                score_condition(module, tokenizer, probe, device=device, condition="B"),
            )

    full_margin_lift: dict[str, float] = {}
    full_logprob_lift: dict[str, float] = {}
    task7_rows: list[dict[str, Any]] = []
    task7_donor_rows: list[dict[str, Any]] = []
    qualified_position_rungs: list[str] = []
    for rung in REDUCTION_RUNGS:
        rung_rows: list[dict[str, Any]] = []
        donor_ok = 0
        n_eval = 0
        for group_i, probes in enumerate(red_grouped):
            unrelated = red_grouped[(group_i + 1) % len(red_grouped)][0]
            keep = keep_for_rung(ranked_by_red[probes[0].bank_id], rung, len(probes[0].memory_ids))
            intact_cache = capture_prefill_cache(module, probes[0].memory_ids, device=device)
            wrong_cache = capture_prefill_cache(module, probes[0].donor_memory_ids, device=device)
            unrelated_cache = capture_prefill_cache(module, unrelated.memory_ids, device=device)
            sizes = kv_byte_size(intact_cache, positions=keep, layers=set(range(QWEN3_8B_LAYERS)))
            for probe in probes:
                row_a, row_b = red_ab[probe.eval_id]
                intact, controls, _row_b, ok = _donor_bundle(
                    module,
                    tokenizer,
                    probe,
                    unrelated,
                    device=device,
                    intact_cache=intact_cache,
                    wrong_cache=wrong_cache,
                    unrelated_cache=unrelated_cache,
                    keep_positions=keep,
                    row_a=row_a,
                    row_b=row_b,
                )
                if str(rung) == "full":
                    full_margin_lift[probe.eval_id] = float(intact["lift_margin_a_minus_b"])
                    full_logprob_lift[probe.eval_id] = float(intact["lift_logprob_a_minus_b"])
                intact["rung"] = str(rung)
                intact["n_positions"] = len(keep)
                intact["positions"] = keep
                intact["layer_group"] = "all_layers"
                intact.update(sizes)
                intact["retained_margin_fraction"] = recovery_retain(
                    float(intact["transplant_margin"]) - float(intact["control_b_margin"]),
                    full_margin_lift[probe.eval_id],
                )
                intact["retained_logprob_fraction"] = recovery_retain(
                    float(intact["transplant_correct_logprob"])
                    - float(intact["control_b_correct_logprob"]),
                    full_logprob_lift[probe.eval_id],
                )
                rung_rows.append(intact)
                task7_rows.append(intact)
                n_eval += 1
                if ok:
                    donor_ok += 1
                for name, row in controls.items():
                    row["rung"] = str(rung)
                    row["control"] = name
                    row["eval_id"] = probe.eval_id
                    task7_donor_rows.append(row)
        donor_rate_rung = float(donor_ok) / float(max(1, n_eval))
        qualified = rung_functionally_qualified(
            rung_rows,
            full_margin_lift_by_id=full_margin_lift,
            full_logprob_lift_by_id=full_logprob_lift,
            donor_pass_rate=donor_rate_rung,
        )
        if qualified:
            qualified_position_rungs.append(str(rung))
        log(
            f"  rung {rung}: acc="
            f"{mean_value(rung_rows, 'transplant_candidate_correct'):.3f} "
            f"donor={donor_rate_rung:.3f} qualified={qualified}"
        )
    _write_csv(o / "task7_reduction_rungs.csv", task7_rows)
    _write_csv(o / "task7_donor_controls.csv", task7_donor_rows)

    smallest: str | None = None
    for rung in ("1", "2", "4", "8", "16", "full"):
        if rung in qualified_position_rungs:
            smallest = rung
            break

    task8_rows: list[dict[str, Any]] = []
    qualified_layer_rows: list[dict[str, Any]] = []
    groups = frozen_layer_groups(causal_layers=causal_layers)
    group_names = list(LAYER_GROUP_NAMES) + (
        ["dev_causal_layers"] if "dev_causal_layers" in groups else []
    )
    if smallest is not None:
        log(f"TASK 8: layer reduction on smallest qualifying rung {smallest}")
        for group_name in group_names:
            keep_layers = groups[group_name]
            group_rows: list[dict[str, Any]] = []
            donor_ok = 0
            n_eval = 0
            for group_i, probes in enumerate(red_grouped):
                unrelated = red_grouped[(group_i + 1) % len(red_grouped)][0]
                keep = keep_for_rung(
                    ranked_by_red[probes[0].bank_id],
                    int(smallest) if smallest != "full" else "full",
                    len(probes[0].memory_ids),
                )
                intact_cache = capture_prefill_cache(module, probes[0].memory_ids, device=device)
                wrong_cache = capture_prefill_cache(
                    module, probes[0].donor_memory_ids, device=device
                )
                unrelated_cache = capture_prefill_cache(module, unrelated.memory_ids, device=device)
                sizes = kv_byte_size(intact_cache, positions=keep, layers=keep_layers)
                for probe in probes:
                    row_a, row_b = red_ab[probe.eval_id]
                    intact, controls, _row_b, ok = _donor_bundle(
                        module,
                        tokenizer,
                        probe,
                        unrelated,
                        device=device,
                        intact_cache=intact_cache,
                        wrong_cache=wrong_cache,
                        unrelated_cache=unrelated_cache,
                        keep_positions=keep,
                        keep_layers=keep_layers,
                        row_a=row_a,
                        row_b=row_b,
                    )
                    intact["rung"] = smallest
                    intact["layer_group"] = group_name
                    intact["n_positions"] = len(keep)
                    intact["n_layers"] = len(keep_layers)
                    intact.update(sizes)
                    intact["retained_margin_fraction"] = recovery_retain(
                        float(intact["transplant_margin"]) - float(intact["control_b_margin"]),
                        full_margin_lift[probe.eval_id],
                    )
                    intact["retained_logprob_fraction"] = recovery_retain(
                        float(intact["transplant_correct_logprob"])
                        - float(intact["control_b_correct_logprob"]),
                        full_logprob_lift[probe.eval_id],
                    )
                    group_rows.append(intact)
                    task8_rows.append(intact)
                    n_eval += 1
                    if ok:
                        donor_ok += 1
            donor_rate_g = float(donor_ok) / float(max(1, n_eval))
            qualified = rung_functionally_qualified(
                group_rows,
                full_margin_lift_by_id=full_margin_lift,
                full_logprob_lift_by_id=full_logprob_lift,
                donor_pass_rate=donor_rate_g,
            )
            if qualified:
                qualified_layer_rows.extend(group_rows)
            log(f"  {group_name}: qualified={qualified} donor={donor_rate_g:.3f}")
    else:
        log("TASK 8 skipped: no functionally qualified position rung")
        task8_rows = [{"ran": False, "reason": "no_functionally_qualified_position_rung"}]
    _write_csv(o / "task8_layer_reduction.csv", task8_rows)

    log("TASK 9: byte accounting")
    qualified_for_size: list[dict[str, Any]] = []
    for row in task7_rows:
        if (
            str(row.get("rung")) in qualified_position_rungs
            and str(row.get("layer_group")) == "all_layers"
        ):
            qualified_for_size.append(row)
    qualified_for_size.extend(qualified_layer_rows)
    task9_rows: list[dict[str, Any]] = []
    for row in qualified_for_size:
        total = int(row["total_bytes"])
        task9_rows.append(
            {
                "eval_id": row["eval_id"],
                "rung": row.get("rung"),
                "layer_group": row.get("layer_group", "all_layers"),
                "n_positions": row.get("n_positions"),
                "n_layers": row.get("n_layers", QWEN3_8B_LAYERS),
                "k_bytes": row.get("k_bytes"),
                "v_bytes": row.get("v_bytes"),
                "total_bytes": total,
                "pom_ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
                "within_pom_ceiling": int(total <= POM_INHERITED_STATE_CEILING_BYTES),
                "classification": (
                    "within POM ceiling"
                    if total <= POM_INHERITED_STATE_CEILING_BYTES
                    else "over POM ceiling"
                ),
                "oracle_state_not_canonical_resa": True,
            }
        )
    if not task9_rows:
        task9_rows = [
            {
                "ran": False,
                "reason": "no_functionally_qualified_rung",
                "note": "do not treat an unqualified 1-position state as in-budget evidence",
            }
        ]
    _write_csv(o / "task9_byte_accounting.csv", task9_rows)

    summary_qualified: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for row in task9_rows:
        if row.get("total_bytes") is None:
            continue
        key = (str(row.get("rung")), str(row.get("layer_group")))
        if key in seen:
            continue
        seen.add(key)
        summary_qualified.append(
            {
                "rung": row.get("rung"),
                "layer_group": row.get("layer_group"),
                "n_positions": row.get("n_positions"),
                "n_layers": row.get("n_layers"),
                "k_bytes": row.get("k_bytes"),
                "v_bytes": row.get("v_bytes"),
                "total_bytes": int(row["total_bytes"]),
            }
        )

    primary = classify_primary(
        protocol_ok=True,
        task_qualified=True,
        transplant_ok=True,
        qualified_rungs=summary_qualified,
    )
    log(f"PRIMARY CLASSIFICATION: {primary}")
    return _finalize(
        o=o,
        primary=primary,
        persist_ledger=persist_ledger,
        t0=t0,
        d02_snap=d02_snap,
        r01_snap=r01_snap,
        extra={
            "task_qualified": True,
            "transplant_ok": True,
            "protocol_ok": True,
            "format_id": FORMAT_ID,
            "answer_token_len": answer_token_len,
            "n_task4_evaluations": len(t4_rows),
            "qualified_position_rungs": qualified_position_rungs,
            "smallest_qualified_position_rung": smallest,
            "qualified_rungs": summary_qualified,
        },
    )


def _finalize(
    *,
    o: Any,
    primary: str,
    persist_ledger: bool,
    t0: float,
    d02_snap: dict[str, Any],
    r01_snap: dict[str, Any],
    extra: dict[str, Any],
) -> dict[str, Any]:
    write_json(
        o / "scientific_classification.json",
        {
            "primary": primary,
            "allowed_classes": list(ALLOWED_CLASSES),
            "work_package": WORK_PACKAGE,
            "backbone": pin_payload(),
            "ri03_primary_preserved": RI03_PRIMARY,
            "ri03_d01_primary_preserved": RI03_D01_PRIMARY,
            "ri03_d02_primary_preserved": RI03_D02_PRIMARY,
            "ri03_d02_r01_primary_preserved": RI03_D02_R01_PRIMARY,
            "completed": True,
            **extra,
        },
    )
    write_json(o / "next_stage_readiness.json", next_stage_for(primary))
    write_json(
        o / "summary.json",
        {
            "work_package": WORK_PACKAGE,
            "primary": primary,
            **extra,
        },
    )
    hours = (time.perf_counter() - t0) / 3600.0
    write_json(
        o / "resource_snapshot.json",
        {
            "accelerator_hours": hours,
            "peak_vram_bytes": _peak_alloc_bytes(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "hard_ceiling": HARD_CEILING_BYTES,
            "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
            "hard_stop_usd": HARD_STOP_USD,
            "remaining_authorization_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
            "charged_status": CHARGED_STATUS_PENDING,
            "note": (
                "USD not estimated from this run; stale user-observed rental anchor recorded as-is"
            ),
        },
    )
    verify_sealed(d02_snap, RI03_D02_REQUIRED_ARTIFACTS, ri03_d02_dir())
    verify_sealed(r01_snap, RI03_D02_R01_REQUIRED_ARTIFACTS, ri03_d02_r01_dir())
    names = [
        "registration.json",
        "interpretation_corrections.json",
        "selected_format.json",
        "task1_tokenization_firewall.csv",
        "task4_tokenization_firewall.csv",
        "task4_qualification.csv",
        "task4_free_generation.csv",
        "task4_gate.json",
        "task5_transplant.csv",
        "task5_donor_controls.csv",
        "task5_gate.json",
        "task6_localization.csv",
        "position_selection_algorithm.json",
        "task7_reduction_rungs.csv",
        "task7_donor_controls.csv",
        "task8_layer_reduction.csv",
        "task9_byte_accounting.csv",
        "scientific_classification.json",
        "next_stage_readiness.json",
        "summary.json",
        "resource_snapshot.json",
    ]
    artifacts = [file_record(o / name) for name in names if (o / name).exists()]
    write_manifest(o / "manifest.json", artifacts)
    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                load_provider_quote(),
                work_package=WORK_PACKAGE,
                description=(
                    "G01-D01F4-RI03-D02-R02 functional real-prefill K/V association; "
                    "USD not estimated"
                ),
                accelerator_hours=hours,
                peak_vram_bytes=_peak_alloc_bytes(),
                gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    return {"primary": primary, "out_dir": str(o), **extra}
