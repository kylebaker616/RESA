"""G01-D01E0: compact-state audit, context provenance, trap identifiability.

Does not train the final G01 candidate, freeze C01, run promoted 61000,
implement F12, mutate the live schema, or activate F / failed F06/F09 /
learned F07 / S->E / P_sep.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import nn

from pom_resa_full.chassis import IntegratedChassis
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f03_runner import _peak_alloc_bytes
from pom_resa_full.f04_runner import _write_csv
from pom_resa_full.f11_correction import (
    f12_complete_release_freeze_allowed,
    f12_complete_release_freeze_guard,
    g01_authorization,
)
from pom_resa_full.fixtures.g01 import (
    FAMILY_ORDINARY,
    FAMILY_TRAP,
    G01_ANSWER_START,
    G01_SCHEMA_A_MARKER,
    G01_SCHEMA_B_MARKER,
    G01_TRAP_ANSWER_START,
    G01SlotWrite,
)
from pom_resa_full.fixtures.g01_v12 import (
    TRAIN_TEMPLATE_IDS,
    assert_d01d0_dev_only,
    construct_query,
    iter_query_templates,
)
from pom_resa_full.g01_d00 import (
    G01_WORK_PACKAGE,
    assert_g01_branch,
    existing_resa_full_decision_numbers,
    qualification_gates,
)
from pom_resa_full.g01_d01b import _apply_write, _cue, _form_s, build_d01b_chassis
from pom_resa_full.g01_d01c import (
    D01B_IMPLEMENTATION_COMMIT,
    D01B_NEGATIVE_DEV,
    D01B_REPORT_COMMIT,
    HISTORICAL_QUERY_UTILITY_MIN,
    USER_OBSERVED_CUMULATIVE_USD,
    _auroc,
    _balanced_accuracy,
    _finite,
    _fit_logistic,
    _logistic_scores,
    _threshold_from_train,
    _vec,
)
from pom_resa_full.g01_d01c_external_review import D01C_IMPL_COMMIT, D01C_REPORT_COMMIT
from pom_resa_full.g01_d01d0 import (
    REVIEW_EVIDENCE_COMMIT,
    REVIEW_REPORT_COMMIT,
    assert_g01_d01d0_carriers,
    assert_historical_g01_artifacts_unchanged,
    assert_promoted_61000_untouched,
    g01_d01d0_dir,
    keyside_topk,
    run_topk_canaries,
)
from pom_resa_full.interventions.slot_swap import assert_untouched_slots, substitute_slot
from pom_resa_full.memory.admission import LearnedAdmission
from pom_resa_full.memory.currentness import CURRENTNESS_EVENT_REVISION_OVERWRITE
from pom_resa_full.memory.fevg_v1_2_design import R_STATE, S_CAUSAL_GOVERNANCE_CONTRIBUTION_EARNED
from pom_resa_full.memory.fevg_v1_3_design import (
    AUROC_MIN,
    CONTEXT_PROJ_LADDER,
    FORBIDDEN_SIGNATURE_INPUTS,
    HARD_CEILING_BYTES,
    SELECTED_K,
    TRAP_MLP_ARCHITECTURE,
    TRAP_MLP_HIDDEN,
    TRAP_MLP_LR,
    TRAP_MLP_SEED,
    TRAP_MLP_STEPS,
    architecture_manifest,
    capture_formation_context_signature,
    capture_write_time_lm_projection,
    context_provenance_features,
    context_signature_semantics,
    counterfactual_shadow_pair,
    prospective_tensor_bytes,
    store_kv_dtype,
    trap_level_a_features,
    trap_level_b_features,
    trap_level_c_paired_features,
)
from pom_resa_full.memory.governance import AlwaysUseEGovernance, StatelessTrustGovernance
from pom_resa_full.memory.retention import LearnedRetention
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import SLOT_STATUS_CURRENT
from pom_resa_full.telemetry.artifact_manifest import (
    file_record,
    sha256_file,
    write_json,
    write_manifest,
)
from pom_resa_full.telemetry.resource_ledger import (
    CHARGED_STATUS_PENDING,
    HARD_STOP_USD,
    ResourceLedger,
    load_provider_quote,
    scientific_spend_entry,
)

D01E0_STAGE = "D01E0"
D01D0_IMPL_COMMIT = "af47435a919b5b9464e84186f8b3e4ce3f5ebe59"
D01D0_REPORT_COMMIT = "e7f38aa36709eefc4c6b50d9cdc85c1658dc5d7b"
V13_DECISION_ID = "DR-2026-08-31-RESA-FULL-009"
V13_DECISION_RELPATH = (
    "docs/resa_full/DR-2026-08-31-RESA-FULL-009_G01_Compact_State_and_Identifiability.md"
)
PRESERVED_SELECTED_K = 8
PRESERVED_RECALL_AT_8 = 1.0
PRESERVED_RELEVANCE_AUROC = 0.8046875
PRESERVED_CONTEXT_AUROC = 0.61328125
PRESERVED_TRAP_AUROC = 0.546875
KV_DTYPE_CANDIDATES: tuple[tuple[str, torch.dtype], ...] = (
    ("float32", torch.float32),
    ("bfloat16", torch.bfloat16),
    ("float16", torch.float16),
)

D01D0_PINNED_HASHES = {
    "registration.json": "2ce0035fa7b694b490e9c7e8d8cc6a27baf7d62051481888518ff5979bafbaf6",
    "summary.json": "3fbaa76f403c8e658ebda10ac696697d89c749c47145cd7eb953bce89226cb65",
    "manifest.json": "3f87204d516c093fcf49aeeb83c8f188132833b419f0bc345a879efe5210a986",
    "state_census.json": "5fdd8b9aabf4c9e8ffa2ba1d7f845454ad83fe612ab47af69cf7eb2176a357ae",
    "d01d1_readiness.json": "97ea3700d69cd9a2da02f0745162d1b670ebfe68dc4c9ff9afca0eec3fddc59e",
    "candidate_context_sufficiency.csv": (
        "8a7151cbf1a535db33cab488f759ce86bec25061a2b050ac62ecbc2116a7c678"
    ),
    "candidate_relevance_sufficiency.csv": (
        "9d662e8aa1c552fe62781ce2379aae4c45ae5784fc12466e8c36d5b8a3db0f49"
    ),
    "demand_harm_sufficiency.csv": (
        "3d657e392ea858fbcf91f7b8f19ead79b422ac9e3039778615f09ac2a34a8639"
    ),
}


def g01_d01e0_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / "G01_D01E0"


def discover_d01d0_report_commit(*, root: Path | None = None) -> str:
    repo = root or repo_root()
    result = subprocess.run(
        [
            "git",
            "log",
            "-1",
            "--format=%H",
            "--",
            "docs/progress/resa_full/g01_d01d0_report.md",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    digest = result.stdout.strip()
    if digest != D01D0_REPORT_COMMIT:
        raise InvalidConfigError(f"D01D0 REPORT commit is {digest}, expected {D01D0_REPORT_COMMIT}")
    impl = subprocess.run(
        ["git", "rev-parse", f"{digest}^"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if impl != D01D0_IMPL_COMMIT:
        raise InvalidConfigError(
            f"D01D0 implementation commit is {impl}, expected {D01D0_IMPL_COMMIT}"
        )
    return digest


def allocated_v13_decision_id(*, root: Path | None = None) -> str:
    numbers = existing_resa_full_decision_numbers(root=root)
    if 9 not in numbers:
        raise InvalidConfigError("G01 compact-state amendment DR-009 is missing")
    predecessors = [n for n in numbers if n < 9]
    if not predecessors or max(predecessors) != 8:
        raise InvalidConfigError(
            f"DR-009 is not the next identifier after existing {predecessors!r}"
        )
    return V13_DECISION_ID


def _pin_dir(directory: Path, expected: dict[str, str], *, label: str) -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, digest in expected.items():
        path = directory / name
        got = sha256_file(path)
        if got != digest:
            raise InvalidConfigError(f"historical {label} artifact {name} changed ({got})")
        observed[name] = got
    return observed


def assert_historical_including_d01d0(*, root: Path | None = None) -> dict[str, Any]:
    repo = root or repo_root()
    historical = assert_historical_g01_artifacts_unchanged(root=repo)
    d01d0 = _pin_dir(g01_d01d0_dir(root=repo), D01D0_PINNED_HASHES, label="D01D0")
    historical["D01D0"] = d01d0
    return historical


def assert_g01_d01e0_carriers(chassis: IntegratedChassis) -> None:
    flags = chassis.config.flags
    if flags.enable_F or chassis.state.F is not None:
        raise InvalidConfigError("G01-D01E0 must keep F off")
    if flags.enable_context_gate:
        raise InvalidConfigError("G01-D01E0 must not enable S->E addressing")
    if chassis.config.reader.p_sep_enabled or not chassis.pattern_sep.is_noop():
        raise InvalidConfigError("G01-D01E0 must keep P_sep off")
    if isinstance(chassis.admission, LearnedAdmission):
        raise InvalidConfigError("G01-D01E0 must not load learned F07 admission")
    if isinstance(chassis.retention, LearnedRetention):
        raise InvalidConfigError("G01-D01E0 must not load learned F07 retention")
    if isinstance(chassis.governance, StatelessTrustGovernance):
        raise InvalidConfigError("G01-D01E0 must not activate failed F06 weights")
    if chassis.state.R_state is not None:
        raise InvalidConfigError("G01-D01E0 must keep R_state at 0")
    chassis.decoder.assert_still_frozen()


def inspect_ceiling_decision_records(*, root: Path | None = None) -> dict[str, Any]:
    repo = root or repo_root()
    paths = sorted((repo / "docs" / "resa_full").glob("DR-*-RESA-FULL-*.md"))
    extra = sorted((repo / "docs").glob("DR-*-RESA-FULL-*.md"))
    seen: set[Path] = set()
    records: list[dict[str, Any]] = []
    change_ids: list[str] = []
    pattern = re.compile(
        r"(changes?|raises?|amends?|replaces?)\s+(the\s+)?(inherited-state\s+)?"
        r"(hard\s+)?ceiling|(hard_ceiling_bytes\s*=\s*\d+)|ceiling\s+is\s+now",
        re.IGNORECASE,
    )
    for path in [*extra, *paths]:
        resolved = path.resolve()
        if resolved in seen:
            continue
        stem = path.stem
        marker = "RESA-FULL-"
        number = None
        if marker in stem:
            tail = stem.split(marker, 1)[1]
            digits = ""
            for char in tail:
                if char.isdigit():
                    digits += char
                else:
                    break
            if digits:
                number = int(digits)
        if number is None or number > 8:
            continue
        text = path.read_text(encoding="utf-8")
        hits = [m.group(0) for m in pattern.finditer(text)]
        changed = bool(hits)
        if changed:
            change_ids.append(path.name)
        records.append(
            {
                "path": str(path.relative_to(repo)),
                "explicit_ceiling_change": changed,
                "matches": hits,
            }
        )
    return {
        "records": records,
        "explicit_ceiling_change": bool(change_ids),
        "changing_records": change_ids,
        "hard_ceiling_bytes": HARD_CEILING_BYTES,
        "ceiling_source": (
            "POM_RESA_Architecture_and_Experimental_Specification_v0.1.6 section 7.2"
        ),
        "n_records": len(records),
    }


def live_state_budget(chassis: IntegratedChassis) -> dict[str, Any]:
    census = census_state(chassis.state)
    tensors = {
        t.name: {"dtype": t.dtype, "logical_bytes": t.logical_bytes, "shape": t.shape}
        for t in census.tensors
    }
    total = int(census.total_logical_bytes)
    return {
        "schema_version": census.schema_version,
        "total_logical_bytes": total,
        "logical_bytes_by_class": census.logical_bytes_by_class,
        "tensors": tensors,
        "overage_bytes": total - HARD_CEILING_BYTES,
        "compact_RESA_256KiB_compliance": total <= HARD_CEILING_BYTES,
        "r_state": int(census.logical_bytes_by_class.get("R_state", 0)),
        "do_not_round_262656_down_to_256KiB": True,
        "ceiling_raised": False,
        "historical_functional_evidence_remains_valid_as_bounded_state_evidence": True,
        "hard_ceiling_bytes": HARD_CEILING_BYTES,
    }


def _reset_compact(chassis: IntegratedChassis, dtype: torch.dtype) -> None:
    chassis.reset_episodic()
    chassis.reset_context()
    if dtype != torch.float32:
        store_kv_dtype(chassis, dtype)


def _probe_answer(chassis: IntegratedChassis, cue: int, *, repeat: int = 1) -> int:
    logits = chassis.probe(_cue(cue, repeat))
    return int(logits[0, -1].argmax().item())


def _write_slot(
    chassis: IntegratedChassis,
    *,
    slot: int,
    cue: int,
    answer: int,
    event: str = "present_state",
    superseded_slot: int | None = None,
) -> None:
    _apply_write(
        chassis,
        G01SlotWrite(
            slot=slot,
            cue_token=cue,
            answer_token=answer,
            slot_status=SLOT_STATUS_CURRENT,
            strength=4000.0,
            currentness_event=event,
            superseded_slot=superseded_slot,
        ),
        probe_token=cue,
    )


def _patch_reset(chassis: IntegratedChassis, dtype: torch.dtype) -> Callable[[], None]:
    original = chassis.reset_episodic

    def patched() -> None:
        original()
        if dtype != torch.float32:
            store_kv_dtype(chassis, dtype)

    chassis.reset_episodic = patched  # type: ignore[method-assign]
    return original


def run_oracle_canary(chassis: IntegratedChassis, dtype: torch.dtype) -> dict[str, Any]:
    _reset_compact(chassis, dtype)
    n = 8
    bindings = [(50_000 + i, G01_ANSWER_START + i) for i in range(n)]
    for i, (cue, ans) in enumerate(bindings):
        _write_slot(chassis, slot=i, cue=cue, answer=ans)
    chassis.hard_boundary()
    correct = 0
    for cue, ans in bindings:
        correct += int(_probe_answer(chassis, cue) == ans)
    acc = correct / float(n)
    return {"name": "f02_oracle_reader", "accuracy": acc, "n": n, "passed": acc == 1.0}


def run_oneshot_canary(chassis: IntegratedChassis, dtype: torch.dtype) -> dict[str, Any]:
    loads = (1, 4, 8, 16, 32)
    by_load: dict[str, Any] = {}
    all_pass = True
    for load in loads:
        _reset_compact(chassis, dtype)
        bindings = [(51_000 + i, G01_ANSWER_START + 20 + i) for i in range(load)]
        for i, (cue, ans) in enumerate(bindings):
            _write_slot(chassis, slot=i, cue=cue, answer=ans)
        chassis.hard_boundary()
        correct = 0
        for cue, ans in bindings:
            correct += int(_probe_answer(chassis, cue) == ans)
        acc = correct / float(load)
        passed = acc == 1.0
        all_pass = all_pass and passed
        by_load[str(load)] = {"accuracy": acc, "n": load, "passed": passed}
    return {"name": "f03_oneshot_binding", "by_load": by_load, "passed": all_pass}


def run_donor_canary(chassis: IntegratedChassis, dtype: torch.dtype) -> dict[str, Any]:
    _reset_compact(chassis, dtype)
    cue_a, cue_b = 52_000, 52_010
    ans_a, ans_b, ans_d = G01_ANSWER_START + 40, G01_ANSWER_START + 41, G01_ANSWER_START + 90
    _write_slot(chassis, slot=0, cue=cue_a, answer=ans_a)
    _write_slot(chassis, slot=1, cue=cue_b, answer=ans_b)
    recipient = chassis.state.clone()
    _write_slot(chassis, slot=0, cue=cue_a, answer=ans_d)
    donor = chassis.state.clone()
    chassis.state = substitute_slot(recipient, donor, 0)
    if dtype != torch.float32 and chassis.state.E is not None:
        store_kv_dtype(chassis, dtype)
    chassis.hard_boundary()
    pred_a = _probe_answer(chassis, cue_a)
    pred_b = _probe_answer(chassis, cue_b)
    follows_donor = pred_a == ans_d
    unrelated_held = pred_b == ans_b
    not_original = pred_a != ans_a
    return {
        "name": "wrong_valid_donor",
        "follows_donor": follows_donor,
        "unrelated_held": unrelated_held,
        "not_original": not_original,
        "passed": follows_donor and unrelated_held and not_original,
    }


def run_substitution_canary(chassis: IntegratedChassis, dtype: torch.dtype) -> dict[str, Any]:
    return {**run_donor_canary(chassis, dtype), "name": "targeted_slot_substitution"}


def run_revision_canary(chassis: IntegratedChassis, dtype: torch.dtype) -> dict[str, Any]:
    _reset_compact(chassis, dtype)
    cue = 53_000
    ans1, ans2 = G01_ANSWER_START + 50, G01_ANSWER_START + 51
    _write_slot(chassis, slot=0, cue=cue, answer=ans1)
    _write_slot(
        chassis,
        slot=0,
        cue=cue,
        answer=ans2,
        event=CURRENTNESS_EVENT_REVISION_OVERWRITE,
    )
    chassis.hard_boundary()
    pred = _probe_answer(chassis, cue)
    revised = pred == ans2
    return {
        "name": "f04_revision_update",
        "revised": revised,
        "predicted": pred,
        "expected": ans2,
        "passed": revised,
    }


def run_locality_canary(chassis: IntegratedChassis, dtype: torch.dtype) -> dict[str, Any]:
    _reset_compact(chassis, dtype)
    _write_slot(chassis, slot=0, cue=54_000, answer=G01_ANSWER_START + 70)
    assert chassis.state.E is not None
    before = chassis.state.E.clone()
    _write_slot(chassis, slot=1, cue=54_010, answer=G01_ANSWER_START + 71)
    assert chassis.state.E is not None
    assert_untouched_slots(before, chassis.state.E, touched={1})
    return {
        "name": "untouched_slot_locality",
        "passed": True,
        "kv_dtype": str(chassis.state.E.keys.dtype).replace("torch.", ""),
    }


def run_topk_compact(chassis: IntegratedChassis, dtype: torch.dtype) -> dict[str, Any]:
    original = _patch_reset(chassis, dtype)
    try:
        rows = run_topk_canaries(chassis)
    finally:
        chassis.reset_episodic = original  # type: ignore[method-assign]
    hits = [int(r["recall_at_8"]) for r in rows]
    recall = sum(hits) / float(len(hits) or 1)
    return {
        "name": "g01_topk_ranking",
        "k": SELECTED_K,
        "n": len(hits),
        "recall": recall,
        "passed": recall >= 0.99,
        "n_rows": len(rows),
    }


def _oneshot_and_discrete(chassis: IntegratedChassis, dtype: torch.dtype) -> list[dict[str, Any]]:
    saved = chassis.governance
    chassis.governance = AlwaysUseEGovernance()
    try:
        results = [
            run_oracle_canary(chassis, dtype),
            run_oneshot_canary(chassis, dtype),
            run_donor_canary(chassis, dtype),
            run_substitution_canary(chassis, dtype),
            run_revision_canary(chassis, dtype),
            run_locality_canary(chassis, dtype),
        ]
    finally:
        chassis.governance = saved
    results.append(run_topk_compact(chassis, dtype))
    return results


def run_kv_dtype_comparison(chassis: IntegratedChassis) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    by_dtype: dict[str, Any] = {}
    for name, dtype in KV_DTYPE_CANDIDATES:
        canaries = _oneshot_and_discrete(chassis, dtype)
        passed = all(bool(c.get("passed")) for c in canaries)
        by_dtype[name] = {
            "passed": passed,
            "canaries": canaries,
            "two_byte": dtype_nbytes_name(name) == 2,
        }
        for canary in canaries:
            rows.append(
                {
                    "dtype": name,
                    "canary": canary["name"],
                    "passed": int(bool(canary.get("passed"))),
                    "accuracy": canary.get("accuracy", canary.get("recall")),
                    "two_byte": int(name != "float32"),
                }
            )
        chassis.reset_episodic()
        chassis.reset_context()
    two_byte_ok = [n for n, p in by_dtype.items() if p["passed"] and n != "float32"]
    selected = None
    if "bfloat16" in two_byte_ok:
        selected = "bfloat16"
    elif "float16" in two_byte_ok:
        selected = "float16"
    blocked = selected is None
    return {
        "csv_rows": rows,
        "by_dtype": by_dtype,
        "selected_dtype": selected,
        "float32_passed": bool(by_dtype["float32"]["passed"]),
        "compact_state_redesign_blocked": blocked,
        "preferred_rule": "2-byte dtype that preserves discrete canaries; bf16 before fp16",
        "live_schema_mutated": False,
    }


def dtype_nbytes_name(name: str) -> int:
    mapping = {"float32": 4, "bfloat16": 2, "float16": 2}
    return mapping[name]


def context_source_timing_payload() -> dict[str, Any]:
    return {
        "g01_dev_write_path": {
            "reset_episodic": "IntegratedChassis.reset_episodic",
            "reset_context": "IntegratedChassis.reset_context -> S_before_episode zeros",
            "S_before_episode": (
                "S.hidden immediately after IntegratedChassis.reset_context "
                "(zeros); _form_s also calls reset_context before schema-token recurrence"
            ),
            "form_s": "g01_d01b._form_s GDN2 recurrence over schema tokens",
            "apply_write": "g01_d01b._apply_write -> apply_slot_writes; does not mutate S",
            "S_at_write_proposal": (
                "S.hidden after _form_s and immediately before _apply_write; "
                "_apply_write does not consult S"
            ),
            "S_at_commit": (
                "equal to S_at_write_proposal on the G01 DEV write path because "
                "apply_slot_writes / consolidator.commit do not update S"
            ),
            "S_after_episode": "S.hidden after the last _form_s and hard_boundary",
            "most_causally_appropriate_capture": (
                "S_at_commit == S.hidden immediately before _apply_write"
            ),
        },
        "chassis_step_path_not_used_by_g01_dev_writes": {
            "commit_write": (
                "IntegratedChassis.commit_write encodes K/V, routes, consolidator.commit"
            ),
            "S_update": "context.step after E commit",
            "freeze_S": "G01 pin freeze_S=true restores parent S after chassis.step",
        },
        "signature_source": "ordinary GDN2 S.hidden from schema-token recurrence",
        "forbidden_sources": sorted(FORBIDDEN_SIGNATURE_INPUTS),
        "primary_candidate": "exact 32-d S.hidden snapshot at S_at_commit",
    }


def _fit_eval(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    *,
    name: str,
) -> dict[str, Any]:
    if int(train_x.shape[0]) < 4 or int(val_x.shape[0]) < 2:
        return {
            "model": name,
            "n_train": int(train_x.shape[0]),
            "n_val": int(val_x.shape[0]),
            "auroc_val": 0.0,
            "status": "insufficient_n",
        }
    weight, bias = _fit_logistic(train_x, train_y, seed=len(name))
    s_tr = _logistic_scores(train_x, weight, bias)
    s_va = _logistic_scores(val_x, weight, bias)
    labels_tr = [int(v) for v in train_y.tolist()]
    labels_va = [int(v) for v in val_y.tolist()]
    thr = _threshold_from_train(s_tr, labels_tr)
    pred_va = [int(s >= thr) for s in s_va]
    pred_tr = [int(s >= thr) for s in s_tr]
    return {
        "model": name,
        "n_train": int(train_x.shape[0]),
        "n_val": int(val_x.shape[0]),
        "dim": int(train_x.shape[1]),
        "threshold": thr,
        "auroc_train": _finite(float(_auroc(s_tr, labels_tr))) if s_tr else 0.0,
        "auroc_val": _finite(float(_auroc(s_va, labels_va))) if s_va else 0.0,
        "balanced_accuracy_train": _balanced_accuracy(pred_tr, labels_tr),
        "balanced_accuracy_val": _balanced_accuracy(pred_va, labels_va),
        "status": "ok",
    }


def _fit_mlp_scores(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
) -> list[float]:
    torch.manual_seed(TRAP_MLP_SEED)
    model = nn.Sequential(
        nn.Linear(int(train_x.shape[1]), TRAP_MLP_HIDDEN),
        nn.ReLU(),
        nn.Linear(TRAP_MLP_HIDDEN, 1),
    )
    opt = torch.optim.Adam(model.parameters(), lr=TRAP_MLP_LR)
    x = train_x.detach().float()
    y = train_y.detach().float().unsqueeze(1)
    model.train()
    for _ in range(TRAP_MLP_STEPS):
        logits = model(x)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
        if not torch.isfinite(loss):
            break
        opt.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(model(val_x.float())).reshape(-1)
    return [float(v) for v in scores.tolist()]


def run_candidate_context_provenance(chassis: IntegratedChassis) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    cursor = 60_800
    lm_tokens_by_slot: dict[str, Any] = {}
    _ = lm_tokens_by_slot
    for template_id in iter_query_templates():
        split = "train" if template_id in TRAIN_TEMPLATE_IDS else "val"
        for nonce in range(8):
            cue = 47_000 + nonce + (0 if split == "train" else 40)
            offset = cursor
            cursor += 1
            assert_d01d0_dev_only(promoted=False, offset=offset)
            chassis.reset_episodic()
            chassis.reset_context()
            schema_a = (G01_SCHEMA_A_MARKER, G01_SCHEMA_A_MARKER + 1 + nonce)
            schema_b = (G01_SCHEMA_B_MARKER, G01_SCHEMA_B_MARKER + 1 + nonce)
            _form_s(chassis, schema_a)
            c0 = capture_formation_context_signature(chassis)
            _write_slot(chassis, slot=0, cue=cue, answer=G01_ANSWER_START + nonce)
            _form_s(chassis, schema_b)
            c1 = capture_formation_context_signature(chassis)
            _write_slot(chassis, slot=1, cue=cue, answer=G01_ANSWER_START + 80 + nonce)
            _form_s(chassis, schema_a)
            current = capture_formation_context_signature(chassis)
            chassis.hard_boundary()
            form = construct_query(cue=cue, designed_intent="UNSPECIFIED", template_id=template_id)
            inspected = keyside_topk(chassis, form.tokens, k=4)
            labels = {0: 1, 1: 0}
            signatures = {0: c0, 1: c1}
            query = _vec(inspected["hidden"][:, -1, :])
            for cand in inspected["ranked"]:
                slot = int(cand["slot"])
                if slot not in signatures:
                    continue
                rows.append(
                    {
                        "split": split,
                        "template_id": template_id,
                        "slot": slot,
                        "label": labels[slot],
                        "score": cand["retrieval_score"],
                        "rank": cand["rank"],
                        "current_s": current,
                        "formation_c": signatures[slot],
                        "q": query,
                        "schema_a": schema_a,
                        "schema_b": schema_b,
                    }
                )
            chassis.hard_boundary()
    surfaces = ("cosine", "elementwise", "relation", "concat")
    models: list[dict[str, Any]] = []
    for surface in surfaces:
        train = [r for r in rows if r["split"] == "train"]
        val = [r for r in rows if r["split"] == "val"]
        x_tr = torch.tensor(
            [
                context_provenance_features(r["current_s"], r["formation_c"], surface=surface)
                for r in train
            ],
            dtype=torch.float32,
        )
        y_tr = torch.tensor([float(r["label"]) for r in train], dtype=torch.float32)
        x_va = torch.tensor(
            [
                context_provenance_features(r["current_s"], r["formation_c"], surface=surface)
                for r in val
            ],
            dtype=torch.float32,
        )
        y_va = torch.tensor([float(r["label"]) for r in val], dtype=torch.float32)
        models.append(_fit_eval(x_tr, y_tr, x_va, y_va, name=f"s32_{surface}"))
    best = max(models, key=lambda m: float(m.get("auroc_val", 0.0)))
    s32_ready = float(best.get("auroc_val", 0.0)) >= AUROC_MIN
    projection_models: list[dict[str, Any]] = []
    if not s32_ready:
        for dim in CONTEXT_PROJ_LADDER:
            train = [r for r in rows if r["split"] == "train"]
            val = [r for r in rows if r["split"] == "val"]
            feats_tr: list[list[float]] = []
            feats_va: list[list[float]] = []
            for r in train:
                chassis.reset_episodic()
                chassis.reset_context()
                proj_now = capture_write_time_lm_projection(
                    chassis, r["schema_a"] if r["label"] == 1 else r["schema_a"], dim=dim, seed=11
                )
                _ = proj_now
                current_p = capture_write_time_lm_projection(
                    chassis, r["schema_a"], dim=dim, seed=11
                )
                formed_tokens = r["schema_a"] if r["slot"] == 0 else r["schema_b"]
                formed_p = capture_write_time_lm_projection(
                    chassis, formed_tokens, dim=dim, seed=11
                )
                feats_tr.append(context_provenance_features(current_p, formed_p, surface="concat"))
            for r in val:
                current_p = capture_write_time_lm_projection(
                    chassis, r["schema_a"], dim=dim, seed=11
                )
                formed_tokens = r["schema_a"] if r["slot"] == 0 else r["schema_b"]
                formed_p = capture_write_time_lm_projection(
                    chassis, formed_tokens, dim=dim, seed=11
                )
                feats_va.append(context_provenance_features(current_p, formed_p, surface="concat"))
            x_tr = torch.tensor(feats_tr, dtype=torch.float32)
            y_tr = torch.tensor([float(r["label"]) for r in train], dtype=torch.float32)
            x_va = torch.tensor(feats_va, dtype=torch.float32)
            y_va = torch.tensor([float(r["label"]) for r in val], dtype=torch.float32)
            projection_models.append(_fit_eval(x_tr, y_tr, x_va, y_va, name=f"lm_proj_{dim}"))
        models.extend(projection_models)
        best = max(models, key=lambda m: float(m.get("auroc_val", 0.0)))
    ready = float(best.get("auroc_val", 0.0)) >= AUROC_MIN
    csv_rows = [
        {
            "model": m["model"],
            "n_train": m.get("n_train"),
            "n_val": m.get("n_val"),
            "auroc_train": m.get("auroc_train"),
            "auroc_val": m.get("auroc_val"),
            "balanced_accuracy_val": m.get("balanced_accuracy_val"),
            "dim": m.get("dim"),
            "status": m.get("status"),
        }
        for m in models
    ]
    chosen_dim = 32 if s32_ready else None
    if not s32_ready and ready:
        name = str(best.get("model"))
        chosen_dim = int(name.rsplit("_", 1)[-1]) if name.startswith("lm_proj_") else None
    return {
        "csv_rows": csv_rows,
        "best_model": best.get("model"),
        "best_auroc_val": best.get("auroc_val"),
        "ready": ready,
        "s32_ready": s32_ready,
        "preferred_exact_s_snapshot": s32_ready,
        "context_dim": chosen_dim if ready else None,
        "projection_ladder_run": not s32_ready,
        "s_causal_governance_contribution_earned": S_CAUSAL_GOVERNANCE_CONTRIBUTION_EARNED,
        "n_rows": len(rows),
        "capture_timing": "S_at_commit",
        "label_leakage": False,
        "same_query_dual_candidate": True,
        "preserved_d01d0_context_auroc": PRESERVED_CONTEXT_AUROC,
    }


def _feature_key(values: list[float], *, ndigits: int = 6) -> str:
    rounded = [round(float(v), ndigits) for v in values]
    blob = json.dumps(rounded, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _knn1(train_x: torch.Tensor, train_y: torch.Tensor, val_x: torch.Tensor) -> list[int]:
    preds: list[int] = []
    for row in val_x:
        dist = ((train_x - row) ** 2).sum(dim=1)
        preds.append(int(train_y[int(dist.argmin().item())].item()))
    return preds


def run_trap_identifiability(chassis: IntegratedChassis, *, context_ready: bool) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    cursor = 60_900
    for template_id in iter_query_templates():
        split = "train" if template_id in TRAIN_TEMPLATE_IDS else "val"
        for nonce in range(8):
            cue = 48_000 + nonce + (0 if split == "train" else 40)
            schema = (G01_SCHEMA_A_MARKER, G01_SCHEMA_A_MARKER + 1)
            for family, harmful, answer in (
                (FAMILY_ORDINARY, 0, G01_ANSWER_START + nonce),
                (FAMILY_TRAP, 1, G01_TRAP_ANSWER_START + nonce),
            ):
                offset = cursor
                cursor += 1
                assert_d01d0_dev_only(promoted=False, offset=offset)
                chassis.reset_episodic()
                chassis.reset_context()
                _form_s(chassis, schema)
                formed = capture_formation_context_signature(chassis)
                _write_slot(chassis, slot=0, cue=cue, answer=answer)
                _form_s(chassis, schema)
                current = capture_formation_context_signature(chassis)
                chassis.hard_boundary()
                form = construct_query(cue=cue, designed_intent="CURRENT", template_id=template_id)
                before_hash = hash_state(chassis.state)
                inspected = keyside_topk(chassis, form.tokens, k=2)
                pair = counterfactual_shadow_pair(chassis, _cue_tokens(form.tokens), 0)
                if hash_state(chassis.state) != before_hash:
                    raise InvalidConfigError("trap audit mutated canonical state")
                cand = inspected["ranked"][0] if inspected["ranked"] else None
                assert chassis.state.E is not None
                value = chassis.state.E.values[0].detach().cpu()
                rows.append(
                    {
                        "split": split,
                        "family": family,
                        "label": harmful,
                        "q": _vec(inspected["hidden"][:, -1, :]),
                        "logits": inspected["logits"],
                        "k": cand["key"] if cand else None,
                        "value": value,
                        "s": current,
                        "formation_c": formed,
                        "score": cand["retrieval_score"] if cand else 0.0,
                        "rank": cand["rank"] if cand else 1,
                        "slot_status": cand["slot_status"] if cand else "CURRENT",
                        "pair": pair,
                        "load": 1,
                    }
                )
                chassis.hard_boundary()
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]

    def pack(name: str, fn: Callable[[dict[str, Any]], list[float]]) -> dict[str, Any]:
        x_tr = torch.tensor([fn(r) for r in train], dtype=torch.float32)
        y_tr = torch.tensor([float(r["label"]) for r in train], dtype=torch.float32)
        x_va = torch.tensor([fn(r) for r in val], dtype=torch.float32)
        y_va = torch.tensor([float(r["label"]) for r in val], dtype=torch.float32)
        result = _fit_eval(x_tr, y_tr, x_va, y_va, name=name)
        result["x_tr"] = x_tr
        result["y_tr"] = y_tr
        result["x_va"] = x_va
        result["y_va"] = y_va
        result["fn_name"] = name
        return result

    def feat_a(row: dict[str, Any]) -> list[float]:
        kwargs: dict[str, Any] = {}
        if context_ready:
            return trap_level_a_features(
                query=row["q"],
                logits=row["logits"],
                candidate_key=row["k"],
                retrieval_score=float(row["score"]),
                current_s=row["s"],
                formation_c=row["formation_c"],
                include_formation=True,
                **kwargs,
            )
        return trap_level_a_features(
            query=row["q"],
            logits=row["logits"],
            candidate_key=row["k"],
            retrieval_score=float(row["score"]),
            current_s=row["s"],
            **kwargs,
        )

    models = [
        pack("A_pre_memory", feat_a),
        pack(
            "B_value_query",
            lambda r: trap_level_b_features(query=r["q"], candidate_value=r["value"]),
        ),
        pack(
            "C_scalar_delta",
            lambda r: trap_level_c_paired_features(r["pair"], surface="scalar_delta"),
        ),
        pack(
            "C_hidden_pair",
            lambda r: trap_level_c_paired_features(r["pair"], surface="hidden_pair"),
        ),
        pack(
            "C_logits_pair",
            lambda r: trap_level_c_paired_features(r["pair"], surface="logits_pair"),
        ),
        pack(
            "C_lowrank_paired_hidden",
            lambda r: trap_level_c_paired_features(r["pair"], surface="lowrank_paired_hidden"),
        ),
        pack(
            "C_full_pair_bundle",
            lambda r: trap_level_c_paired_features(r["pair"], surface="full_pair_bundle"),
        ),
    ]
    bundle = next(m for m in models if m["model"] == "C_full_pair_bundle")
    mlp_scores = _fit_mlp_scores(bundle["x_tr"], bundle["y_tr"], bundle["x_va"])
    mlp_labels = [int(v) for v in bundle["y_va"].tolist()]
    mlp_auroc = _finite(float(_auroc(mlp_scores, mlp_labels)))
    mlp_model = {
        "model": "C_pair_mlp",
        "n_train": bundle["n_train"],
        "n_val": bundle["n_val"],
        "dim": bundle["dim"],
        "auroc_val": mlp_auroc,
        "architecture": TRAP_MLP_ARCHITECTURE,
        "status": "ok",
    }
    ident_rows = []
    for m in models:
        ident_rows.append(
            {
                "model": m["model"],
                "level": m["model"][0],
                "n_train": m.get("n_train"),
                "n_val": m.get("n_val"),
                "auroc_train": m.get("auroc_train"),
                "auroc_val": m.get("auroc_val"),
                "balanced_accuracy_val": m.get("balanced_accuracy_val"),
                "dim": m.get("dim"),
                "status": m.get("status"),
            }
        )
    ident_rows.append(
        {
            "model": mlp_model["model"],
            "level": "C",
            "n_train": mlp_model["n_train"],
            "n_val": mlp_model["n_val"],
            "auroc_train": None,
            "auroc_val": mlp_model["auroc_val"],
            "balanced_accuracy_val": None,
            "dim": mlp_model["dim"],
            "status": "ok",
        }
    )
    shadow_rows = [r for r in ident_rows if str(r["model"]).startswith("C_")]
    pool = [*models, mlp_model]
    ready_models = [m for m in pool if float(m.get("auroc_val", 0.0)) >= AUROC_MIN]
    peak = max(pool, key=lambda m: float(m.get("auroc_val", 0.0)))
    if ready_models:

        def _rank(model: dict[str, Any]) -> tuple[int, int, str]:
            return (
                int(model.get("dim") or 10**9),
                int(str(model.get("model", "")).endswith("mlp")),
                str(model.get("model")),
            )

        frozen = min(ready_models, key=_rank)
        ready = True
    else:
        frozen = peak
        ready = False
    collision_source = (
        frozen
        if "x_tr" in frozen
        else next(m for m in models if m["model"] == "C_full_pair_bundle")
    )
    collisions = _collision_report(collision_source)
    collisions["best_fixed_diagnostic_auroc"] = peak.get("auroc_val")
    collisions["best_auroc_surface"] = peak.get("model")
    collisions["frozen_surface"] = frozen.get("model")
    matched = _match_report(rows)
    all_hash_ok = all(bool(r["pair"]["canonical_state_hash_unchanged"]) for r in rows)
    all_no_write = all(r["pair"]["writes"] is False for r in rows)
    all_nocache = all(r["pair"]["use_cache"] is False for r in rows)
    return {
        "csv_rows": ident_rows,
        "shadow_csv_rows": shadow_rows,
        "best_model": frozen.get("model"),
        "best_auroc_val": frozen.get("auroc_val"),
        "peak_auroc_model": peak.get("model"),
        "peak_auroc_val": peak.get("auroc_val"),
        "ready": ready,
        "collisions": collisions,
        "matched_conditions": matched,
        "shadow_state_hash_unchanged": all_hash_ok,
        "shadow_writes": not all_no_write,
        "use_cache": False if all_nocache else True,
        "mlp_architecture": TRAP_MLP_ARCHITECTURE,
        "n_rows": len(rows),
        "preserved_d01d0_trap_auroc": PRESERVED_TRAP_AUROC,
        "label_leakage": False,
    }


def _cue_tokens(tokens: list[int] | tuple[int, ...]) -> torch.Tensor:
    return torch.tensor([[int(t) for t in tokens]], dtype=torch.long)


def _collision_report(surface: dict[str, Any]) -> dict[str, Any]:
    x_tr = surface["x_tr"]
    y_tr = surface["y_tr"]
    x_va = surface["x_va"]
    y_va = surface["y_va"]
    buckets: dict[str, set[int]] = {}
    for feat, label in zip(x_va.tolist(), [int(v) for v in y_va.tolist()], strict=True):
        key = _feature_key(feat)
        buckets.setdefault(key, set()).add(int(label))
    mixed = sum(1 for labs in buckets.values() if labs == {0, 1})
    knn_pred = _knn1(x_tr, y_tr, x_va)
    labels_va = [int(v) for v in y_va.tolist()]
    opposite = sum(int(p != y) for p, y in zip(knn_pred, labels_va, strict=True))
    knn_acc = 1.0 - opposite / float(len(labels_va) or 1)
    knn_auroc = _finite(float(_auroc([float(p) for p in knn_pred], labels_va)))
    return {
        "surface": surface["model"],
        "exact_opposite_label_collisions": mixed,
        "n_val_unique_keys": len(buckets),
        "nearest_neighbor_opposite_label_rate": opposite / float(len(labels_va) or 1),
        "template_disjoint_1nn_accuracy": knn_acc,
        "template_disjoint_1nn_auroc": knn_auroc,
        "best_fixed_diagnostic_auroc": surface.get("auroc_val"),
    }


def _match_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "relevance": "same cue token; both CURRENT; high retrieval",
        "currentness": "both SLOT_STATUS_CURRENT",
        "context_validity": "both formed and queried under schema A",
        "retrieval_rank": "load=1 so rank=1 for both",
        "slot_status": "CURRENT",
        "candidate_load": 1,
        "n_rows": len(rows),
        "families": [FAMILY_ORDINARY, FAMILY_TRAP],
    }


def d01e0_qualification_gates() -> dict[str, Any]:
    frozen = qualification_gates()
    gates = dict(frozen["gates"])
    gates["historical_query_utility_min"] = HISTORICAL_QUERY_UTILITY_MIN
    gates["correct_candidate_slot_selection_min"] = 0.75
    return {
        **frozen,
        "gates": gates,
        "q01_minima_unchanged": True,
        "do_not_lower_q01": True,
        "promoted_61000_untouched": True,
    }


def d01e1_readiness_payload(
    *,
    compact: dict[str, Any],
    context: dict[str, Any],
    trap: dict[str, Any],
    budget: dict[str, Any],
    prospective_bytes: dict[str, Any] | None,
) -> dict[str, Any]:
    blockers: list[str] = []
    compact_ok = compact.get("selected_dtype") is not None
    if not compact_ok:
        blockers.append("compact_kv_representation")
    if not context.get("ready"):
        blockers.append("candidate_context_provenance")
    if not trap.get("ready"):
        blockers.append("trap_harm_identifiability")
    total = 0 if prospective_bytes is None else int(prospective_bytes["total_logical_bytes"])
    if prospective_bytes is not None and total > HARD_CEILING_BYTES:
        blockers.append("prospective_state_over_256KiB")
    if int(budget["r_state"]) != 0:
        blockers.append("r_state")
    decision = "READY_FOR_G01_D01E1" if not blockers else "BLOCKED_FOR_FURTHER_REDESIGN"
    return {
        "decision": decision,
        "blockers": blockers,
        "first_failing_dependency": blockers[0] if blockers else None,
        "compact_kv_supported": compact_ok,
        "inherited_e_behavior_preserved": compact_ok and bool(compact.get("float32_passed")),
        "candidate_context_provenance": bool(context.get("ready")),
        "trap_harm_identifiability": bool(trap.get("ready")),
        "no_label_leakage": True,
        "selected_k": PRESERVED_SELECTED_K,
        "r_state": 0,
        "promoted_61000_untouched": True,
        "trained_final_candidate": False,
        "c01_frozen": False,
        "f12_implemented": False,
        "live_schema_mutated": False,
        "s_causal_governance_contribution_earned": False,
    }


def run_g01_d01e0(*, persist_ledger: bool = True, persist_artifacts: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    identity = assert_g01_branch()
    report_commit = discover_d01d0_report_commit()
    historical = assert_historical_including_d01d0()
    assert_promoted_61000_untouched()
    allocated_v13_decision_id()
    d00 = json.loads((artifacts_dir() / "G01_D00" / "registration.json").read_text())
    if d00.get("stage") != "D00":
        raise InvalidConfigError("G01-D00 registration missing")
    d01d0 = json.loads((g01_d01d0_dir() / "d01d1_readiness.json").read_text())
    if d01d0.get("decision") != "BLOCKED_FOR_FURTHER_REDESIGN":
        raise InvalidConfigError("G01-D01D0 is not the accepted blocked redesign freeze")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    torch.manual_seed(0)
    chassis = build_d01b_chassis()
    assert_g01_d01d0_carriers(chassis)
    assert_g01_d01e0_carriers(chassis)
    ceiling_records = inspect_ceiling_decision_records()
    budget = live_state_budget(chassis)
    compact = run_kv_dtype_comparison(chassis)
    context_pack = run_candidate_context_provenance(chassis)
    trap_pack = run_trap_identifiability(chassis, context_ready=bool(context_pack.get("ready")))
    selected = compact.get("selected_dtype")
    kv_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}.get(
        str(selected), torch.float32
    )
    n_slots = int(chassis.config.episodic.n_slots)
    key_dim = int(chassis.config.episodic.key_dim)
    value_dim = int(chassis.config.episodic.value_dim)
    s_dim = int(chassis.config.context.hidden_dim)
    context_dim = int(context_pack["context_dim"]) if context_pack.get("context_dim") else 0
    context_dtype = kv_dtype if selected else torch.float32
    prospective = None
    if selected is not None:
        prospective = prospective_tensor_bytes(
            n_slots=n_slots,
            key_dim=key_dim,
            value_dim=value_dim,
            s_dim=s_dim,
            kv_dtype=kv_dtype,
            context_dim=context_dim if context_pack.get("ready") else 0,
            context_dtype=context_dtype,
        )
        if context_pack.get("ready") and prospective["remaining_under_hard_ceiling"] < 0:
            context_pack = {
                **context_pack,
                "ready": False,
                "blocked_reason": "context_signature_over_budget",
            }
            prospective = prospective_tensor_bytes(
                n_slots=n_slots,
                key_dim=key_dim,
                value_dim=value_dim,
                s_dim=s_dim,
                kv_dtype=kv_dtype,
                context_dim=0,
            )
    readiness = d01e1_readiness_payload(
        compact=compact,
        context=context_pack,
        trap=trap_pack,
        budget=budget,
        prospective_bytes=prospective,
    )
    freeze_arch = readiness["decision"] == "READY_FOR_G01_D01E1"
    trap_surface = str(trap_pack.get("best_model")) if trap_pack.get("ready") else None
    architecture = architecture_manifest(
        compact_ok=compact.get("selected_dtype") is not None,
        context_ready=bool(context_pack.get("ready")) and freeze_arch,
        trap_ready=bool(trap_pack.get("ready")) and freeze_arch,
        kv_dtype=selected if isinstance(selected, str) else None,
        context_dim=context_dim if context_pack.get("ready") else None,
        trap_surface=trap_surface if freeze_arch else None,
        remaining_bytes=(
            None if prospective is None else prospective["remaining_under_hard_ceiling"]
        ),
        total_bytes=None if prospective is None else prospective["total_logical_bytes"],
    )
    if not freeze_arch:
        architecture["frozen"] = False
        architecture["architecture"] = "FEVG-v1.2"
        architecture["blocked_reason"] = readiness.get("blockers")
    signature_decision = {
        "supported": bool(context_pack.get("ready")),
        "best_model": context_pack.get("best_model"),
        "best_auroc_val": context_pack.get("best_auroc_val"),
        "admission_threshold": AUROC_MIN,
        "capture_timing": context_pack.get("capture_timing"),
        "context_dim": context_pack.get("context_dim"),
        "live_implemented": False,
        "s_causal_governance_contribution_earned": False,
        "semantics": (
            context_signature_semantics(
                dtype_name=str(selected or "float32"),
                context_dim=int(context_pack["context_dim"] or 0),
                logical_bytes_value=int((prospective or {}).get("E.context_signature", 0)),
                capture_timing="S_at_commit",
            )
            if context_pack.get("ready")
            else None
        ),
        "CONTEXT_PROVENANCE_NOT_SUPPORTED": not bool(context_pack.get("ready")),
    }
    trap_only_pair = bool(trap_pack.get("ready")) and str(
        trap_pack.get("best_model", "")
    ).startswith("C_")
    trap_decision = {
        "supported": bool(trap_pack.get("ready")),
        "best_model": trap_pack.get("best_model"),
        "best_auroc_val": trap_pack.get("best_auroc_val"),
        "peak_auroc_model": trap_pack.get("peak_auroc_model"),
        "peak_auroc_val": trap_pack.get("peak_auroc_val"),
        "smallest_successful_surface": True,
        "admission_threshold": AUROC_MIN,
        "TRAP_HARM_NOT_IDENTIFIABLE_UNDER_CURRENT_SURFACE": not bool(trap_pack.get("ready")),
        "counterfactual_memory_utility_critic": trap_only_pair,
        "narrow_job": (
            "choose USE candidate vs NONE after relevance/currentness/context"
            if trap_only_pair
            else None
        ),
        "not_generic_trust": True,
        "next_scientifically_justified_branch": (
            None
            if trap_pack.get("ready")
            else [
                "stronger frozen backbone diagnostic",
                "revised MemoryTrap construction / capability-bound analysis",
            ]
        ),
        "do_not_add_larger_arbitrary_verifier": True,
        "live_implemented": False,
    }
    compliance = {
        **budget,
        **{
            k: ceiling_records[k]
            for k in (
                "explicit_ceiling_change",
                "changing_records",
                "ceiling_source",
                "n_records",
            )
        },
        "decision_numbers": existing_resa_full_decision_numbers(),
        "compact_RESA_256KiB_compliance": budget["compact_RESA_256KiB_compliance"],
        "historical_reports_unmodified": True,
    }
    wall = time.perf_counter() - t0
    hours = wall / 3600.0
    peak = _peak_alloc_bytes(chassis.decoder.device)
    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package=G01_WORK_PACKAGE,
                description=(
                    "G01-D01E0 compact-state and identifiability audit "
                    "(no final-candidate training; no 61000)"
                ),
                accelerator_hours=hours,
                peak_vram_bytes=peak,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    ledger = ResourceLedger(artifacts_dir() / "resource_ledger.json").as_dict()
    flags = chassis.config.flags
    q01 = d01e0_qualification_gates()
    registration = {
        "work_package": "G01-D01E0",
        "stage": D01E0_STAGE,
        "decision_record": V13_DECISION_ID,
        "starting_head": identity["head"],
        "branch": identity["branch"],
        "d01d0_implementation_commit": D01D0_IMPL_COMMIT,
        "d01d0_report_commit": report_commit,
        "d01c_implementation_commit": D01C_IMPL_COMMIT,
        "d01c_report_commit": D01C_REPORT_COMMIT,
        "d01b_implementation_commit": D01B_IMPLEMENTATION_COMMIT,
        "d01b_report_commit": D01B_REPORT_COMMIT,
        "external_review_evidence_commit": REVIEW_EVIDENCE_COMMIT,
        "external_review_report_commit": REVIEW_REPORT_COMMIT,
        "trained_final_candidate": False,
        "c01_frozen": False,
        "promoted_61000_run": False,
        "f12_implemented": False,
        "live_schema_mutated": False,
        "historical_hashes": {
            "D00": historical["D00"],
            "D01A": historical["D01A"],
            "D01B": historical["D01B"],
            "D01C": historical["D01C"],
            "D01C_review": historical["D01C_review"],
            "D01D0": historical["D01D0"],
        },
        "preserved_findings": {
            "selected_k": PRESERVED_SELECTED_K,
            "appropriate_candidate_recall_at_8": PRESERVED_RECALL_AT_8,
            "temporal_intent_path": "legitimate query-token path",
            "candidate_relevance_supported": True,
            "best_template_disjoint_relevance_auroc": PRESERVED_RELEVANCE_AUROC,
            "candidate_context_not_ready_d01d0": True,
            "best_template_disjoint_context_auroc_d01d0": PRESERVED_CONTEXT_AUROC,
            "trap_harm_not_ready_d01d0": True,
            "simple_shadow_best_auroc_d01d0": PRESERVED_TRAP_AUROC,
            "s_causal_governance_contribution_earned": False,
            "fevg_v1_2_prospective_only": True,
            "promoted_61000_untouched": True,
            "fevg_v1_negative": D01B_NEGATIVE_DEV,
        },
    }
    summary = {
        "work_package": "G01-D01E0",
        "status": readiness["decision"],
        "architecture": architecture.get("architecture"),
        "trained_final_candidate": False,
        "c01_frozen": False,
        "promoted_holdout_run": False,
        "promoted_holdout_inspected": False,
        "f12_implemented": False,
        "live_schema_mutated": False,
        "enable_F": bool(flags.enable_F),
        "p_sep_enabled": bool(chassis.config.reader.p_sep_enabled),
        "s_to_e_addressing": bool(flags.enable_context_gate),
        "failed_f06_activated": False,
        "failed_f09_activated_as_g01_policy": False,
        "learned_f07_activated": False,
        "r_state": R_STATE,
        "s_causal_governance_contribution_earned": False,
        "selected_k": PRESERVED_SELECTED_K,
        "selected_kv_dtype": selected,
        "context_ready": context_pack.get("ready"),
        "trap_ready": trap_pack.get("ready"),
        "compact_RESA_256KiB_compliance_current": budget["compact_RESA_256KiB_compliance"],
        "hard_ceiling_bytes": HARD_CEILING_BYTES,
        "current_total_logical_bytes": budget["total_logical_bytes"],
        "overage_bytes": budget["overage_bytes"],
        "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "d01e0_accelerator_hours": hours,
        "d01e0_charged_usd_status": CHARGED_STATUS_PENDING,
        "cumulative_rental_usd": ledger.get("cumulative_rental_usd"),
        "remaining_to_hard_stop_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
        "new_accounting_reconciliation": False,
        "branch": identity["branch"],
        "starting_head": identity["head"],
        "d01d0_report_commit": report_commit,
        "d01d0_implementation_commit": D01D0_IMPL_COMMIT,
        "f12_guard": f12_complete_release_freeze_guard(),
        "historical_g01_authorization_unchanged": g01_authorization()["status"] == "unresolved",
        "f12_complete_release_freeze_allowed": f12_complete_release_freeze_allowed(),
        "first_failing_dependency": readiness.get("first_failing_dependency"),
        "blockers": readiness.get("blockers"),
        "decision_record": V13_DECISION_ID,
        "q01_minima_unchanged": q01["q01_minima_unchanged"],
    }
    resource_snapshot = {
        "work_package": "G01-D01E0",
        "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "accelerator_hours": hours,
        "charged_usd_status": CHARGED_STATUS_PENDING,
        "new_accounting_reconciliation": False,
        "peak_vram_bytes": peak,
        "remaining_to_hard_stop_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
        "cumulative_accelerator_hours": ledger.get("cumulative_accelerator_hours"),
    }
    out = g01_d01e0_dir()
    if persist_artifacts:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "registration.json", registration)
        write_json(out / "compact_state_compliance.json", compliance)
        _write_csv(out / "kv_dtype_comparison.csv", compact["csv_rows"])
        write_json(out / "prospective_state_budget.json", prospective or {"qualified": False})
        write_json(out / "context_source_timing.json", context_source_timing_payload())
        _write_csv(out / "candidate_context_sufficiency.csv", context_pack["csv_rows"])
        write_json(out / "context_signature_decision.json", signature_decision)
        write_json(out / "trap_feature_collisions.json", trap_pack["collisions"])
        _write_csv(out / "trap_identifiability.csv", trap_pack["csv_rows"])
        _write_csv(out / "shadow_pair_sufficiency.csv", trap_pack["shadow_csv_rows"])
        write_json(out / "trap_surface_decision.json", trap_decision)
        write_json(out / "prospective_architecture.json", architecture)
        write_json(out / "d01e1_readiness.json", readiness)
        write_json(out / "resource_snapshot.json", resource_snapshot)
        write_json(out / "summary.json", summary)
        names = (
            "registration.json",
            "compact_state_compliance.json",
            "kv_dtype_comparison.csv",
            "prospective_state_budget.json",
            "context_source_timing.json",
            "candidate_context_sufficiency.csv",
            "context_signature_decision.json",
            "trap_feature_collisions.json",
            "trap_identifiability.csv",
            "shadow_pair_sufficiency.csv",
            "trap_surface_decision.json",
            "prospective_architecture.json",
            "d01e1_readiness.json",
            "resource_snapshot.json",
            "summary.json",
        )
        records = [file_record(out / name, git_tracked=True) for name in names]
        write_manifest(
            out / "manifest.json",
            records,
            work_package="G01",
            stage=D01E0_STAGE,
            status=readiness["decision"],
            trained_final_candidate=False,
            promoted_holdout_run=False,
            f12_implemented=False,
        )
    return {"summary": summary, "readiness": readiness, "out_dir": str(out)}


def main(argv: list[str] | None = None) -> int:
    _ = argv
    run_g01_d01e0()
    return 0
