"""Executable body of G01-D01F4-RI03-D02: Real-Prefill K/V Transplant."""

from __future__ import annotations

import time
from typing import Any

import torch

from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_LAYERS, build_qwen3_8b, pin_payload
from pom_resa_full.config import load_g01_d01f3_m01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.firewall import FixturePartition
from pom_resa_full.fixtures.g01_d01f4_ri03_d02_holdout import (
    ARGMAX_MAJORITY_MIN,
    DEV_CANARY_SEED_OFFSET,
    LAYER_ABLATION_GROUPS,
    POM_INHERITED_STATE_CEILING_BYTES,
    QUAL_NONCE_SEED_OFFSET,
    REDUCTION_RUNGS,
    RI03_D02_DEV_NAMESPACE,
    RI03_D02_QUAL_NAMESPACE,
    bindings_payload,
    build_all_bindings,
    dev_canary_fixture_path,
    freeze_generator_registration,
    load_bindings,
    qual_fixture_path,
    ri03_d02_seed,
    write_fixture,
)
from pom_resa_full.g01_d01f2 import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f2_e01 import _peak_alloc_bytes, _qwen3_8b_tokenizer, _write_csv
from pom_resa_full.g01_d01f3_m01 import config_path
from pom_resa_full.g01_d01f4_ri03 import CLASS_B as RI03_PRIMARY
from pom_resa_full.g01_d01f4_ri03 import REQUIRED_ARTIFACTS as RI03_REQUIRED_ARTIFACTS
from pom_resa_full.g01_d01f4_ri03 import out_dir as ri03_out_dir
from pom_resa_full.g01_d01f4_ri03_d01 import CLASS_E as RI03_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d01 import out_dir as ri03_d01_dir

RI03_D01_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "registration.json",
    "scientific_classification.json",
    "summary.json",
    "task1_attention_diagnostics.csv",
    "task2_direct_v_opt.csv",
    "task3_direct_kv_opt.csv",
)
from pom_resa_full.g01_d01f4_ri03_d02 import (
    ALLOWED_CLASSES,
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    POSITION_POLICY_PRIMARY,
    POSITION_POLICY_SECONDARY,
    RECOVERY_FRAC_MIN,
    WORK_PACKAGE,
    assert_firewalls,
    assert_ri03_d02_provenance,
    audit_d01_norm_conformance,
    build_prefill_fixture,
    capture_prefill_cache,
    classify_primary,
    forward_suffix_token_by_token,
    layer_groups,
    localize_positions,
    next_stage_for,
    out_dir,
    permute_cache_positions,
    probe_logits,
    run_layer_ablation_row,
    run_primary_transplant_row,
    run_reduction_rung,
    run_thinking_comparison,
)
from pom_resa_full.g01_d01f2_r01 import snapshot_dir_artifacts, verify_sealed
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES
from pom_resa_full.telemetry.artifact_manifest import file_record, write_json, write_manifest
from pom_resa_full.telemetry.resource_ledger import (
    CHARGED_STATUS_PENDING,
    ResourceLedger,
    load_provider_quote,
    scientific_spend_entry,
)


def run_g01_d01f4_ri03_d02(*, persist_ledger: bool = True) -> dict[str, Any]:  # noqa: C901
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    identity = assert_ri03_d02_provenance()
    assert_firewalls()

    ri03_snap = snapshot_dir_artifacts(
        ri03_out_dir(),
        RI03_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=RI03_PRIMARY,
    )
    ri03_d01_snap = snapshot_dir_artifacts(
        ri03_d01_dir(),
        RI03_D01_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=RI03_D01_PRIMARY,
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
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    generator_registration = freeze_generator_registration()
    d01_norm_audit = audit_d01_norm_conformance(ri03_d01_dir())
    write_json(o / "d01_norm_correction_audit.json", d01_norm_audit)

    write_json(
        o / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
            "decision_record_id": DECISION_RECORD_ID,
            "decision_record_relpath": DECISION_RECORD_RELPATH,
            "ri03_primary_preserved": RI03_PRIMARY,
            "ri03_d01_primary_preserved": RI03_D01_PRIMARY,
            "does_not_use_compact_e": True,
            "does_not_train_e_to_kv_bridge": True,
            "does_not_train_semantic_writer": True,
            "does_not_train_governance": True,
            "does_not_score_memorytrap": True,
            "does_not_open_61000": True,
            "does_not_implement_f12": True,
            "real_kv_are_experimenter_only_oracle_state": True,
            "fixture_registration": generator_registration,
            "d01_norm_correction": {
                "attention_mass_correction": d01_norm_audit["attention_mass_correction"],
                "mechanically_nonconforming_rows": d01_norm_audit["mechanically_nonconforming_rows"],
            },
            "backbone": pin_payload(),
            **identity,
        },
    )

    log("building frozen Qwen3-8B")
    cfg = load_g01_d01f3_m01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    module = decoder.module
    module.config.use_cache = True
    tokenizer = _qwen3_8b_tokenizer()
    device = torch.device(decoder.device)

    log("generating development fixtures")
    canary_bindings = build_all_bindings(qualification=False, tokenizer=tokenizer)
    qual_bindings_pre = build_all_bindings(qualification=True, tokenizer=tokenizer)
    dev_path = dev_canary_fixture_path()
    qual_path = qual_fixture_path()
    write_fixture(
        bindings_payload(
            canary_bindings,
            partition=FixturePartition.DEV,
            namespace=RI03_D02_DEV_NAMESPACE,
            seed_offset=DEV_CANARY_SEED_OFFSET,
            seed=ri03_d02_seed(DEV_CANARY_SEED_OFFSET, qualification=False),
            role="real_prefill_kv_transplant_canary",
        ),
        dev_path,
        role="dev",
    )
    write_fixture(
        bindings_payload(
            qual_bindings_pre,
            partition=FixturePartition.DEV,
            namespace=RI03_D02_QUAL_NAMESPACE,
            seed_offset=QUAL_NONCE_SEED_OFFSET,
            seed=ri03_d02_seed(QUAL_NONCE_SEED_OFFSET, qualification=True),
            role="real_prefill_kv_qualification",
        ),
        qual_path,
        role="dev",
    )
    canary_bindings = load_bindings(dev_path, role="dev")
    fixtures = [build_prefill_fixture(tokenizer, b) for b in canary_bindings]
    if not all(f.prefix_stable for f in fixtures):
        raise InvalidConfigError("development fixtures must be prefix-stable under registered policy")

    # TASK 2 — primary transplant ABC
    log("TASK 2: primary real-KV transplant controls")
    task2_rows: list[dict[str, Any]] = []
    for fixture in fixtures:
        row = run_primary_transplant_row(
            module,
            tokenizer,
            fixture,
            device=device,
            position_policy=POSITION_POLICY_PRIMARY,
        )
        task2_rows.append(row)
        log(
            f"  {fixture.binding_id}: rank A={row['target_rank_a']} B={row['target_rank_b']} "
            f"C={row['target_rank_c']} recovery={row['recovery_fraction']:.3f}"
        )
    _write_csv(o / "task2_primary_transplant.csv", task2_rows)

    n_match = sum(int(r["transplant_matches_a"]) for r in task2_rows)
    mean_recovery = sum(float(r["recovery_fraction"]) for r in task2_rows) / len(task2_rows)
    n_argmax_full = sum(int(r["argmax_is_target_c"]) for r in task2_rows)
    recovery_ok = mean_recovery >= RECOVERY_FRAC_MIN and n_match == len(task2_rows)

    # TASK 3 — position / seam control
    log("TASK 3: position/seam controls")
    task3_rows: list[dict[str, Any]] = []
    for fixture in fixtures[:4]:
        for policy in (POSITION_POLICY_PRIMARY, POSITION_POLICY_SECONDARY):
            row = run_primary_transplant_row(
                module,
                tokenizer,
                fixture,
                device=device,
                position_policy=policy,
            )
            task3_rows.append(row)
    _write_csv(o / "task3_position_policy.csv", task3_rows)
    chat_rows = [r for r in task3_rows if r["position_policy"] == POSITION_POLICY_SECONDARY]
    position_sensitive = any(int(r["transplant_matches_a"]) == 0 for r in chat_rows)

    # TASK 4 — causal controls
    log("TASK 4: causal controls")
    task4_rows: list[dict[str, Any]] = []
    for i, fixture in enumerate(fixtures):
        donor = fixtures[(i + 1) % len(fixtures)]
        controls = [
            ("intact", {}),
            ("erase", {"erase": True}),
            ("wrong_binding_donor", {"donor_fixture": donor}),
            ("sham_same_binding", {"donor_fixture": donor, "sham_same_binding": True}),
            ("unrelated_memory", {"unrelated_donor": fixtures[(i + 2) % len(fixtures)]}),
        ]
        permuted_cache = None
        for label, kwargs in controls:
            row = run_primary_transplant_row(
                module,
                tokenizer,
                fixture,
                device=device,
                position_policy=POSITION_POLICY_PRIMARY,
                **kwargs,
            )
            row["control"] = label
            task4_rows.append(row)
        perm_cache, mapping = permute_cache_positions(
            capture_prefill_cache(module, fixture.memory_ids, device=device),
            seed=74000 + i,
        )
        logits = forward_suffix_token_by_token(
            module, fixture.suffix_ids, perm_cache, device=device
        )
        probe = probe_logits(logits, target_id=fixture.answer_token, tokenizer=tokenizer)
        task4_rows.append(
            {
                "binding_id": fixture.binding_id,
                "control": "physical_cache_permutation",
                "position_policy": POSITION_POLICY_PRIMARY,
                "target_rank_c": probe.target_rank,
                "target_logprob": probe.target_logprob,
                "argmax_is_target_c": probe.argmax_is_target,
                "permutation_mapping": mapping,
            }
        )
    _write_csv(o / "task4_causal_controls.csv", task4_rows)

    intact = [r for r in task4_rows if r.get("control") == "intact"]
    erase = [r for r in task4_rows if r.get("control") == "erase"]
    wrong = [r for r in task4_rows if r.get("control") == "wrong_binding_donor"]
    causal_checks = 0
    causal_passes = 0
    for a, e, w in zip(intact, erase, wrong, strict=True):
        causal_checks += 1
        ok = True
        if float(a["transplant_target_logprob"]) <= float(e["transplant_target_logprob"]) + 1e-6:
            ok = False
        if float(w["transplant_target_logprob"]) >= float(a["transplant_target_logprob"]) - 1e-6:
            ok = False
        if int(w["target_rank_c"]) <= int(a["target_rank_c"]):
            ok = False
        if ok:
            causal_passes += 1
    causal_ok = causal_passes >= max(1, int(causal_checks * ARGMAX_MAJORITY_MIN))

    transplant_passed = recovery_ok and n_match == len(task2_rows)

    # TASK 5 — localization (only if transplant passed)
    task5_rows: list[dict[str, Any]] = []
    task5_cumulative: list[dict[str, Any]] = []
    top_causal_by_binding: dict[str, list[int]] = {}
    if transplant_passed:
        log("TASK 5: note-position localization")
        for fixture in fixtures:
            loc = localize_positions(module, tokenizer, fixture, device=device)
            task5_rows.extend(loc["single_position_rows"])
            task5_cumulative.extend(loc["cumulative_rows"])
            top_causal_by_binding[fixture.binding_id] = loc["top_causal_positions"]
        _write_csv(o / "task5_localization_single.csv", task5_rows)
        _write_csv(o / "task5_localization_cumulative.csv", task5_cumulative)
    else:
        _write_csv(o / "task5_localization_single.csv", [{"ran": False, "reason": "transplant_not_passed"}])

    # TASK 6 — reduced real-note K/V
    log("TASK 6: reduced real-note K/V")
    task6_rows: list[dict[str, Any]] = []
    if transplant_passed:
        for fixture in fixtures:
            tops = top_causal_by_binding.get(fixture.binding_id, list(range(len(fixture.memory_ids))))
            for rung in REDUCTION_RUNGS:
                task6_rows.append(
                    run_reduction_rung(
                        module,
                        tokenizer,
                        fixture,
                        device=device,
                        rung=rung,
                        top_causal_positions=tops,
                    )
                )
    else:
        task6_rows = [{"ran": False, "reason": "transplant_not_passed"}]
    _write_csv(o / "task6_reduction_rungs.csv", task6_rows)

    reduced_argmax = 0
    reduced_total = 0
    if transplant_passed:
        top4_rows = [r for r in task6_rows if str(r.get("rung")) == "4"]
        reduced_total = len(top4_rows)
        reduced_argmax = sum(int(r.get("argmax_is_target", 0)) for r in top4_rows)

    # TASK 7 — layer reduction
    log("TASK 7: layer reduction")
    task7_rows: list[dict[str, Any]] = []
    if transplant_passed and reduced_argmax > 0:
        groups = layer_groups(QWEN3_8B_LAYERS, high_causal_layers=list(range(24, QWEN3_8B_LAYERS)))
        for fixture in fixtures:
            tops = top_causal_by_binding.get(fixture.binding_id, list(range(len(fixture.memory_ids))))
            keep_positions = tops[:4]
            for group_name in LAYER_ABLATION_GROUPS:
                task7_rows.append(
                    run_layer_ablation_row(
                        module,
                        tokenizer,
                        fixture,
                        device=device,
                        keep_positions=keep_positions,
                        group_name=group_name,
                        keep_layers=groups[group_name],
                    )
                )
    else:
        task7_rows = [{"ran": False, "reason": "reduced_position_state_not_established"}]
    _write_csv(o / "task7_layer_ablation.csv", task7_rows)

    # TASK 8 — thinking vs direct
    log("TASK 8: thinking vs direct runtime (descriptive)")
    task8_rows: list[dict[str, Any]] = []
    if transplant_passed:
        for fixture in fixtures[:4]:
            task8_rows.extend(
                run_thinking_comparison(module, tokenizer, fixture, device=device)
            )
    else:
        task8_rows = [{"ran": False, "reason": "transplant_not_passed"}]
    _write_csv(o / "task8_thinking_runtime.csv", task8_rows)

    # TASK 9 — state size accounting
    log("TASK 9: state size accounting")
    task9_rows: list[dict[str, Any]] = []
    for row in task6_rows:
        if row.get("total_bytes") is None:
            continue
        task9_rows.append(
            {
                **row,
                "pom_inherited_state_ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
                "exceeds_pom_ceiling": int(row["total_bytes"] > POM_INHERITED_STATE_CEILING_BYTES),
                "oracle_state_not_canonical_resa": True,
            }
        )
    _write_csv(o / "task9_state_size_accounting.csv", task9_rows)

    interface_ok = n_match == len(task2_rows)
    reduced_argmax_rate = float(reduced_argmax) / float(max(1, reduced_total))
    full_argmax_rate = float(n_argmax_full) / float(max(1, len(task2_rows)))

    primary = classify_primary(
        interface_ok=interface_ok,
        causal_ok=causal_ok,
        recovery_ok=recovery_ok,
        position_sensitive=position_sensitive,
        reduced_argmax_rate=reduced_argmax_rate,
        full_argmax_rate=full_argmax_rate,
        transplant_passed=transplant_passed,
    )
    log(f"PRIMARY CLASSIFICATION: {primary}")

    write_json(
        o / "scientific_classification.json",
        {
            "primary": primary,
            "allowed_classes": list(ALLOWED_CLASSES),
            "work_package": WORK_PACKAGE,
            "backbone": pin_payload(),
            "ri03_primary_preserved": RI03_PRIMARY,
            "ri03_d01_primary_preserved": RI03_D01_PRIMARY,
            "transplant_passed": transplant_passed,
            "interface_ok": interface_ok,
            "causal_passes": causal_passes,
            "causal_checks": causal_checks,
            "causal_ok": causal_ok,
            "recovery_ok": recovery_ok,
            "position_sensitive": position_sensitive,
            "mean_recovery_fraction": mean_recovery,
            "n_transplant_matches_a": n_match,
            "full_argmax_rate": full_argmax_rate,
            "reduced_top4_argmax_rate": reduced_argmax_rate,
            "completed": True,
        },
    )
    write_json(o / "next_stage_readiness.json", next_stage_for(primary))
    write_json(
        o / "summary.json",
        {
            "work_package": WORK_PACKAGE,
            "primary": primary,
            "transplant_passed": transplant_passed,
            "mean_recovery_fraction": mean_recovery,
            "full_argmax_rate": full_argmax_rate,
            "reduced_top4_argmax_rate": reduced_argmax_rate,
        },
    )
    write_json(
        o / "resource_snapshot.json",
        {
            "accelerator_hours": (time.perf_counter() - t0) / 3600.0,
            "peak_vram_bytes": _peak_alloc_bytes(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "hard_ceiling": HARD_CEILING_BYTES,
            "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
            "charged_status": CHARGED_STATUS_PENDING,
        },
    )

    verify_sealed(ri03_snap, RI03_REQUIRED_ARTIFACTS, ri03_out_dir())
    verify_sealed(ri03_d01_snap, RI03_D01_REQUIRED_ARTIFACTS, ri03_d01_dir())

    artifacts = [
        file_record(o / name)
        for name in [
            "registration.json",
            "d01_norm_correction_audit.json",
            "task2_primary_transplant.csv",
            "task3_position_policy.csv",
            "task4_causal_controls.csv",
            "task5_localization_single.csv",
            "task5_localization_cumulative.csv",
            "task6_reduction_rungs.csv",
            "task7_layer_ablation.csv",
            "task8_thinking_runtime.csv",
            "task9_state_size_accounting.csv",
            "scientific_classification.json",
            "next_stage_readiness.json",
            "summary.json",
            "resource_snapshot.json",
        ]
        if (o / name).exists()
    ]
    write_manifest(o / "manifest.json", artifacts)

    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                load_provider_quote(),
                work_package=WORK_PACKAGE,
                description="G01-D01F4-RI03-D02 real-prefill K/V transplant; USD not estimated",
                accelerator_hours=(time.perf_counter() - t0) / 3600.0,
                peak_vram_bytes=_peak_alloc_bytes(),
                gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )

    return {
        "primary": primary,
        "transplant_passed": transplant_passed,
        "out_dir": str(o),
    }
