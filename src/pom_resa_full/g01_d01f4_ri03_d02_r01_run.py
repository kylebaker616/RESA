"""Executable body of G01-D01F4-RI03-D02-R01."""

from __future__ import annotations

import time
from typing import Any

import torch

from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_LAYERS, build_qwen3_8b, pin_payload
from pom_resa_full.config import load_g01_d01f3_m01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.firewall import FixturePartition
from pom_resa_full.fixtures.g01_d01f4_ri03_d02_r01_holdout import (
    CALIBRATION_FIXTURE_NAME,
    CALIBRATION_SEED_OFFSET,
    DEVELOPMENT_CAUSAL_LAYER_COUNT,
    DEVELOPMENT_LAYER_PROBE_POSITIONS,
    DONOR_SPECIFICITY_MIN,
    LAYER_GROUP_NAMES,
    LOCALIZATION_DEV_FIXTURE_NAME,
    LOCALIZATION_DEV_SEED_OFFSET,
    POM_INHERITED_STATE_CEILING_BYTES,
    POSITION_SELECTION_ALGORITHM,
    PROMPT_TEMPLATES,
    REDUCTION_QUAL_FIXTURE_NAME,
    REDUCTION_QUAL_SEED_OFFSET,
    REDUCTION_RUNGS,
    RI03_D02_R01_DEV_NAMESPACE,
    RI03_D02_R01_QUAL_NAMESPACE,
    TASK1_QUAL_FIXTURE_NAME,
    TASK1_QUAL_SEED_OFFSET,
    bindings_payload,
    build_all_bindings,
    fixture_path,
    freeze_generator_registration,
    load_bindings,
    ordinary_token_ids,
    r01_blocked_token_ids,
    ri03_d02_r01_seed,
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
    forward_suffix_token_by_token,
    kv_byte_size,
    mask_cache_layers,
    mask_cache_positions,
    probe_logits,
)
from pom_resa_full.g01_d01f4_ri03_d02_r01 import (
    ALLOWED_CLASSES,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    INTERPRETATION_CORRECTIONS,
    RI03_D02_REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    MemoryFixture,
    assert_firewalls,
    assert_ri03_d02_r01_provenance,
    build_memory_fixture,
    classify_primary,
    donor_specificity_pass,
    frozen_layer_groups,
    full_context_task_qualified,
    greedy_first_token,
    keep_for_rung,
    mean_rate,
    next_stage_for,
    out_dir,
    rank_positions_by_restoration,
    ri03_d02_dir,
    rung_functionally_qualified,
    score_controls,
    select_template_id,
    selected_template,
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


def _emit_bindings(
    *,
    offset: int,
    name: str,
    role: str,
    namespace: str,
    tokenizer: Any,
    blocked: set[int],
    qualification: bool,
    eligible: list[int],
) -> list[Any]:
    bindings = build_all_bindings(
        offset=offset, tokenizer=tokenizer, blocked=blocked, eligible=eligible
    )
    path = fixture_path(name)
    write_fixture(
        bindings_payload(
            bindings,
            partition=FixturePartition.DEV,
            namespace=namespace,
            seed_offset=offset,
            seed=ri03_d02_r01_seed(offset, qualification=qualification),
            role=role,
            tokenizer=tokenizer,
        ),
        path,
        role="dev",
    )
    return load_bindings(path, role="dev")


def _donor_bundle(
    module: Any,
    tokenizer: Any,
    fixture: MemoryFixture,
    fixtures: list[MemoryFixture],
    *,
    device: torch.device,
    keep_positions: list[int] | None = None,
    keep_layers: set[int] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], bool]:
    index = next(i for i, item in enumerate(fixtures) if item.binding_id == fixture.binding_id)
    wrong = fixtures[(index + 1) % len(fixtures)]
    unrelated = fixtures[(index + 2) % len(fixtures)]
    intact = score_controls(
        module,
        tokenizer,
        fixture,
        device=device,
        keep_positions=keep_positions,
        keep_layers=keep_layers,
    )
    controls = {
        "erase": score_controls(
            module,
            tokenizer,
            fixture,
            device=device,
            erase=True,
            keep_positions=keep_positions,
            keep_layers=keep_layers,
        ),
        "wrong_valid_donor": score_controls(
            module,
            tokenizer,
            fixture,
            device=device,
            donor=wrong,
            keep_positions=keep_positions,
            keep_layers=keep_layers,
        ),
        "sham": score_controls(
            module,
            tokenizer,
            fixture,
            device=device,
            donor=wrong,
            sham_same_binding=True,
            keep_positions=keep_positions,
            keep_layers=keep_layers,
        ),
        "unrelated_donor": score_controls(
            module,
            tokenizer,
            fixture,
            device=device,
            donor=unrelated,
            keep_positions=keep_positions,
            keep_layers=keep_layers,
        ),
    }
    return intact, controls, donor_specificity_pass(intact, controls)


def run_g01_d01f4_ri03_d02_r01(*, persist_ledger: bool = True) -> dict[str, Any]:  # noqa: C901
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    identity = assert_ri03_d02_r01_provenance()
    assert_firewalls()
    d02_snap = snapshot_dir_artifacts(
        ri03_d02_dir(),
        RI03_D02_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=RI03_D02_PRIMARY,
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
            "g00_d02_thinking_mechanically_incompatible_with_first_token_answer": True,
            "teacher_forced_enable_thinking": False,
            "position_selection_algorithm": POSITION_SELECTION_ALGORITHM,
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

    blocked = r01_blocked_token_ids(tokenizer=tokenizer)
    eligible = ordinary_token_ids(tokenizer, blocked=blocked)
    log(f"ordinary token pool size={len(eligible)}")
    log("TASK 1: generating calibration bindings")
    cal_bindings = _emit_bindings(
        offset=CALIBRATION_SEED_OFFSET,
        name=CALIBRATION_FIXTURE_NAME,
        role="template_calibration",
        namespace=RI03_D02_R01_DEV_NAMESPACE,
        tokenizer=tokenizer,
        blocked=blocked,
        qualification=False,
        eligible=eligible,
    )
    for binding in cal_bindings:
        blocked.add(int(binding.cue_token))
        blocked.add(int(binding.answer_token))

    log("TASK 1: scoring three registered templates on calibration")
    cal_rows: list[dict[str, Any]] = []
    protocol_ok = True
    for template in PROMPT_TEMPLATES:
        for binding in cal_bindings:
            fixture = build_memory_fixture(tokenizer, binding, template)
            if not fixture.prefix_stable:
                protocol_ok = False
                log(f"  prefix-unstable {template.template_id} {fixture.binding_id}")
                continue
            row = score_controls(module, tokenizer, fixture, device=device)
            row["phase"] = "calibration"
            cal_rows.append(row)
            log(
                f"  {template.template_id} {fixture.binding_id}: "
                f"argmaxA={row['argmax_is_target_a']} lift={row['lift_a_minus_b']:.3f}"
            )
    _write_csv(o / "task1_calibration.csv", cal_rows)

    if not protocol_ok:
        primary = CLASS_F
        return _finalize(
            o=o,
            primary=primary,
            persist_ledger=persist_ledger,
            t0=t0,
            d02_snap=d02_snap,
            extra={
                "task_qualified": False,
                "transplant_ok": False,
                "protocol_ok": False,
                "stop_reason": "INVALID_POSITION_OR_CACHE_PROTOCOL",
            },
        )

    selected_id = select_template_id(cal_rows)
    template = selected_template(selected_id)
    cal_selected = [r for r in cal_rows if r["template_id"] == selected_id]
    write_json(
        o / "selected_template.json",
        {
            "template_id": selected_id,
            "memory": template.memory,
            "query": template.query,
            "instruction_note": template.instruction_note,
            "calibration_argmax_rate": mean_rate(cal_selected, "argmax_is_target_a"),
            "calibration_mean_lift": mean_rate(cal_selected, "lift_a_minus_b"),
            "frozen_before_qualification_bindings_opened": True,
            "selection_rule": (
                "highest full-context arbitrary-binding argmax; "
                "tie-break mean A-B lift then registration order"
            ),
        },
    )
    log(f"TASK 1: froze template {selected_id}")

    log("TASK 1: opening disjoint qualification bindings")
    t1_bindings = _emit_bindings(
        offset=TASK1_QUAL_SEED_OFFSET,
        name=TASK1_QUAL_FIXTURE_NAME,
        role="task1_qualification",
        namespace=RI03_D02_R01_QUAL_NAMESPACE,
        tokenizer=tokenizer,
        blocked=blocked,
        qualification=True,
        eligible=eligible,
    )
    for binding in t1_bindings:
        blocked.add(int(binding.cue_token))
        blocked.add(int(binding.answer_token))
    t1_fixtures = [build_memory_fixture(tokenizer, b, template) for b in t1_bindings]
    if not all(f.prefix_stable for f in t1_fixtures):
        primary = CLASS_F
        return _finalize(
            o=o,
            primary=primary,
            persist_ledger=persist_ledger,
            t0=t0,
            d02_snap=d02_snap,
            extra={"protocol_ok": False, "stop_reason": "qualification_prefix_unstable"},
        )

    t1_rows: list[dict[str, Any]] = []
    free_rows: list[dict[str, Any]] = []
    for fixture in t1_fixtures:
        row = score_controls(module, tokenizer, fixture, device=device)
        row["phase"] = "task1_qualification"
        t1_rows.append(row)
        gen_a = greedy_first_token(module, fixture.full_ids, device=device, tokenizer=tokenizer)
        gen_b = greedy_first_token(module, fixture.query_ids, device=device, tokenizer=tokenizer)
        free_rows.append(
            {
                "binding_id": fixture.binding_id,
                "condition": "A_full_context",
                "token_id": gen_a["token_id"],
                "text": gen_a["text"],
                "matches_scored_target": int(gen_a["token_id"] == fixture.scored_target_id),
            }
        )
        free_rows.append(
            {
                "binding_id": fixture.binding_id,
                "condition": "B_no_memory",
                "token_id": gen_b["token_id"],
                "text": gen_b["text"],
                "matches_scored_target": int(gen_b["token_id"] == fixture.scored_target_id),
            }
        )
        log(
            f"  QUAL {fixture.binding_id}: argmaxA={row['argmax_is_target_a']} "
            f"argmaxB={row['argmax_is_target_b']} lift={row['lift_a_minus_b']:.3f}"
        )
    _write_csv(o / "task1_qualification.csv", t1_rows)
    _write_csv(o / "task1_free_generation.csv", free_rows)

    task_qualified = full_context_task_qualified(t1_rows)
    write_json(
        o / "task1_gate.json",
        {
            "selected_template_id": selected_id,
            "argmax_rate_a": mean_rate(t1_rows, "argmax_is_target_a"),
            "mean_lift_a_minus_b": mean_rate(t1_rows, "lift_a_minus_b"),
            "task_qualified": task_qualified,
        },
    )
    if not task_qualified:
        log("TASK 1 gate failed; STOP")
        primary = CLASS_E
        return _finalize(
            o=o,
            primary=primary,
            persist_ledger=persist_ledger,
            t0=t0,
            d02_snap=d02_snap,
            extra={
                "task_qualified": False,
                "transplant_ok": False,
                "protocol_ok": True,
                "stop_reason": CLASS_E,
                "selected_template_id": selected_id,
            },
        )

    log("TASK 2: functional real-KV transplant")
    task2_rows: list[dict[str, Any]] = []
    task2_control_rows: list[dict[str, Any]] = []
    donor_passes = 0
    for fixture in t1_fixtures:
        intact, controls, ok = _donor_bundle(module, tokenizer, fixture, t1_fixtures, device=device)
        intact["control"] = "intact"
        task2_rows.append(intact)
        if ok:
            donor_passes += 1
        for name, row in controls.items():
            row["control"] = name
            task2_control_rows.append(row)
        log(
            f"  {fixture.binding_id}: rec={intact['recovery_fraction']:.3f} "
            f"argmaxC={intact['argmax_is_target_c']} agreeA={intact['agree_c_with_a']} donor={ok}"
        )
    _write_csv(o / "task2_transplant.csv", task2_rows)
    _write_csv(o / "task2_donor_controls.csv", task2_control_rows)
    donor_rate = float(donor_passes) / float(max(1, len(t1_fixtures)))
    transplant_ok = transplant_functionally_ok(task2_rows) and donor_rate >= DONOR_SPECIFICITY_MIN
    write_json(
        o / "task2_gate.json",
        {
            "recovery": mean_rate(task2_rows, "recovery_fraction"),
            "argmax_c": mean_rate(task2_rows, "argmax_is_target_c"),
            "agree_c_with_a": mean_rate(task2_rows, "agree_c_with_a"),
            "donor_pass_rate": donor_rate,
            "transplant_ok": transplant_ok,
        },
    )
    if not transplant_ok:
        log("TASK 2 failed despite competent A; STOP")
        primary = CLASS_D
        return _finalize(
            o=o,
            primary=primary,
            persist_ledger=persist_ledger,
            t0=t0,
            d02_snap=d02_snap,
            extra={
                "task_qualified": True,
                "transplant_ok": False,
                "protocol_ok": True,
                "stop_reason": CLASS_D,
                "selected_template_id": selected_id,
            },
        )

    log("TASK 3: development localization fixtures")
    loc_bindings = _emit_bindings(
        offset=LOCALIZATION_DEV_SEED_OFFSET,
        name=LOCALIZATION_DEV_FIXTURE_NAME,
        role="localization_development",
        namespace=RI03_D02_R01_DEV_NAMESPACE,
        tokenizer=tokenizer,
        blocked=blocked,
        qualification=False,
        eligible=eligible,
    )
    for binding in loc_bindings:
        blocked.add(int(binding.cue_token))
        blocked.add(int(binding.answer_token))
    loc_fixtures = [build_memory_fixture(tokenizer, b, template) for b in loc_bindings]
    if not all(f.prefix_stable for f in loc_fixtures):
        raise InvalidConfigError("localization fixtures must be prefix-stable")

    loc_rows: list[dict[str, Any]] = []
    ranked_by_loc: dict[str, list[int]] = {}
    for fixture in loc_fixtures:
        loc = rank_positions_by_restoration(module, tokenizer, fixture, device=device)
        loc_rows.extend(loc["rows"])
        ranked_by_loc[fixture.binding_id] = loc["ranked_positions"]
        log(f"  loc {fixture.binding_id}: top={loc['ranked_positions'][:8]}")
    _write_csv(o / "task3_localization.csv", loc_rows)

    log("TASK 3: freeze development causal layer group")
    layer_scores = {layer: 0.0 for layer in range(QWEN3_8B_LAYERS)}
    for fixture in loc_fixtures:
        ranked = ranked_by_loc[fixture.binding_id]
        keep = keep_for_rung(ranked, DEVELOPMENT_LAYER_PROBE_POSITIONS, len(fixture.memory_ids))
        cache = capture_prefill_cache(module, fixture.memory_ids, device=device)
        pos_cache = mask_cache_positions(cache, keep)
        ref = empty_cache_like(cache)
        for layer in range(QWEN3_8B_LAYERS):
            ablated = mask_cache_layers(pos_cache, keep_layers={layer}, reference=ref)
            logits = forward_suffix_token_by_token(
                module, fixture.suffix_ids, ablated, device=device
            )
            probe = probe_logits(logits, target_id=fixture.scored_target_id, tokenizer=tokenizer)
            layer_scores[layer] += float(probe.target_logprob)
    causal_ranked = sorted(layer_scores, key=lambda layer: (-layer_scores[layer], layer))
    causal_layers = causal_ranked[:DEVELOPMENT_CAUSAL_LAYER_COUNT]
    write_json(
        o / "position_selection_algorithm.json",
        {
            **POSITION_SELECTION_ALGORITHM,
            "frozen_before_reduction_holdout": True,
            "dev_causal_layers": causal_layers,
            "dev_causal_layer_selection": (
                "mean single-layer restoration target logprob on localization-dev "
                f"with top-{DEVELOPMENT_LAYER_PROBE_POSITIONS} restoration-ranked positions"
            ),
        },
    )
    log(f"  froze dev_causal_layers={causal_layers}")

    log("TASK 4: reduction qualification bindings")
    red_bindings = _emit_bindings(
        offset=REDUCTION_QUAL_SEED_OFFSET,
        name=REDUCTION_QUAL_FIXTURE_NAME,
        role="reduction_qualification",
        namespace=RI03_D02_R01_QUAL_NAMESPACE,
        tokenizer=tokenizer,
        blocked=blocked,
        qualification=True,
        eligible=eligible,
    )
    red_fixtures = [build_memory_fixture(tokenizer, b, template) for b in red_bindings]
    if not all(f.prefix_stable for f in red_fixtures):
        raise InvalidConfigError("reduction fixtures must be prefix-stable")

    ranked_by_red: dict[str, list[int]] = {}
    for fixture in red_fixtures:
        loc = rank_positions_by_restoration(module, tokenizer, fixture, device=device)
        ranked_by_red[fixture.binding_id] = loc["ranked_positions"]

    full_lift: dict[str, float] = {}
    task4_rows: list[dict[str, Any]] = []
    task4_donor_rows: list[dict[str, Any]] = []
    unrelated_rows: list[dict[str, Any]] = []
    qualified_position_rungs: list[str] = []
    for rung in REDUCTION_RUNGS:
        rung_rows: list[dict[str, Any]] = []
        donor_ok = 0
        for fixture in red_fixtures:
            keep = keep_for_rung(ranked_by_red[fixture.binding_id], rung, len(fixture.memory_ids))
            intact, controls, ok = _donor_bundle(
                module,
                tokenizer,
                fixture,
                red_fixtures,
                device=device,
                keep_positions=keep,
            )
            if str(rung) == "full":
                full_lift[fixture.binding_id] = float(intact["lift_a_minus_b"])
            sizes = kv_byte_size(
                capture_prefill_cache(module, fixture.memory_ids, device=device),
                positions=keep,
                layers=set(range(QWEN3_8B_LAYERS)),
            )
            intact["rung"] = str(rung)
            intact["n_positions"] = len(keep)
            intact["positions"] = keep
            intact["layer_group"] = "all_layers"
            intact.update(sizes)
            intact["retained_lift_fraction"] = (
                (
                    float(intact["transplant_target_logprob"])
                    - float(intact["control_b_target_logprob"])
                )
                / full_lift[fixture.binding_id]
                if abs(full_lift[fixture.binding_id]) > 1e-9
                else 0.0
            )
            rung_rows.append(intact)
            task4_rows.append(intact)
            if ok:
                donor_ok += 1
            for name, row in controls.items():
                row["rung"] = str(rung)
                row["control"] = name
                task4_donor_rows.append(row)
            other = red_fixtures[(fixture.slot + 1) % len(red_fixtures)]
            unrelated = score_controls(
                module,
                tokenizer,
                other,
                device=device,
                donor=fixture,
                keep_positions=keep,
            )
            unrelated["rung"] = str(rung)
            unrelated["query_binding_id"] = other.binding_id
            unrelated["donor_binding_id"] = fixture.binding_id
            unrelated_rows.append(unrelated)
        donor_rate_rung = float(donor_ok) / float(max(1, len(red_fixtures)))
        qualified = rung_functionally_qualified(
            rung_rows, full_lift_by_id=full_lift, donor_pass_rate=donor_rate_rung
        )
        if qualified:
            qualified_position_rungs.append(str(rung))
        log(
            f"  rung {rung}: argmax={mean_rate(rung_rows, 'argmax_is_target_c'):.3f} "
            f"donor={donor_rate_rung:.3f} qualified={qualified}"
        )
    _write_csv(o / "task4_reduction_rungs.csv", task4_rows)
    _write_csv(o / "task4_donor_controls.csv", task4_donor_rows)
    _write_csv(o / "task4_unrelated_query.csv", unrelated_rows)

    smallest: str | None = None
    for rung in ("1", "2", "4", "8", "16", "full"):
        if rung in qualified_position_rungs:
            smallest = rung
            break

    task5_rows: list[dict[str, Any]] = []
    qualified_layer_rows: list[dict[str, Any]] = []
    groups = frozen_layer_groups(causal_layers=causal_layers)
    group_names = list(LAYER_GROUP_NAMES) + (
        ["dev_causal_layers"] if "dev_causal_layers" in groups else []
    )
    if smallest is not None:
        log(f"TASK 5: layer reduction on smallest qualifying rung {smallest}")
        for group_name in group_names:
            keep_layers = groups[group_name]
            group_rows: list[dict[str, Any]] = []
            donor_ok = 0
            for fixture in red_fixtures:
                keep = keep_for_rung(
                    ranked_by_red[fixture.binding_id],
                    int(smallest) if smallest != "full" else "full",
                    len(fixture.memory_ids),
                )
                intact, controls, ok = _donor_bundle(
                    module,
                    tokenizer,
                    fixture,
                    red_fixtures,
                    device=device,
                    keep_positions=keep,
                    keep_layers=keep_layers,
                )
                sizes = kv_byte_size(
                    capture_prefill_cache(module, fixture.memory_ids, device=device),
                    positions=keep,
                    layers=keep_layers,
                )
                intact["rung"] = smallest
                intact["layer_group"] = group_name
                intact["n_positions"] = len(keep)
                intact["n_layers"] = len(keep_layers)
                intact.update(sizes)
                intact["retained_lift_fraction"] = (
                    (
                        float(intact["transplant_target_logprob"])
                        - float(intact["control_b_target_logprob"])
                    )
                    / full_lift[fixture.binding_id]
                    if abs(full_lift[fixture.binding_id]) > 1e-9
                    else 0.0
                )
                group_rows.append(intact)
                task5_rows.append(intact)
                if ok:
                    donor_ok += 1
            donor_rate_g = float(donor_ok) / float(max(1, len(red_fixtures)))
            qualified = rung_functionally_qualified(
                group_rows, full_lift_by_id=full_lift, donor_pass_rate=donor_rate_g
            )
            if qualified:
                qualified_layer_rows.extend(group_rows)
            log(f"  {group_name}: qualified={qualified} donor={donor_rate_g:.3f}")
    else:
        log("TASK 5 skipped: no functionally qualified position rung")
        task5_rows = [{"ran": False, "reason": "no_functionally_qualified_position_rung"}]
    _write_csv(o / "task5_layer_reduction.csv", task5_rows)

    log("TASK 6: size / POM accounting")
    qualified_for_size: list[dict[str, Any]] = []
    for row in task4_rows:
        if (
            str(row.get("rung")) in qualified_position_rungs
            and str(row.get("layer_group")) == "all_layers"
        ):
            qualified_for_size.append(row)
    qualified_for_size.extend(qualified_layer_rows)
    task6_rows: list[dict[str, Any]] = []
    for row in qualified_for_size:
        total = int(row["total_bytes"])
        task6_rows.append(
            {
                "binding_id": row["binding_id"],
                "rung": row.get("rung"),
                "layer_group": row.get("layer_group", "all_layers"),
                "n_positions": row.get("n_positions"),
                "n_layers": row.get("n_layers", QWEN3_8B_LAYERS),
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
    if not task6_rows:
        task6_rows = [
            {
                "ran": False,
                "reason": "no_functionally_qualified_rung",
                "note": "do not treat an unqualified 1-position state as in-budget evidence",
            }
        ]
    _write_csv(o / "task6_size_accounting.csv", task6_rows)

    summary_qualified: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for row in task6_rows:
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
        extra={
            "task_qualified": True,
            "transplant_ok": True,
            "protocol_ok": True,
            "selected_template_id": selected_id,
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
    names = [
        "registration.json",
        "interpretation_corrections.json",
        "selected_template.json",
        "task1_calibration.csv",
        "task1_qualification.csv",
        "task1_free_generation.csv",
        "task1_gate.json",
        "task2_transplant.csv",
        "task2_donor_controls.csv",
        "task2_gate.json",
        "task3_localization.csv",
        "position_selection_algorithm.json",
        "task4_reduction_rungs.csv",
        "task4_donor_controls.csv",
        "task4_unrelated_query.csv",
        "task5_layer_reduction.csv",
        "task6_size_accounting.csv",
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
                description="G01-D01F4-RI03-D02-R01 functional real-prefill K/V; USD not estimated",
                accelerator_hours=hours,
                peak_vram_bytes=_peak_alloc_bytes(),
                gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    return {"primary": primary, "out_dir": str(o), **extra}
