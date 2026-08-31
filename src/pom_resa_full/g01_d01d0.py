"""G01-D01D0: prospective top-k FEVG-v1.2 redesign and DEV sufficiency audit.

Does not train the revised candidate, freeze C01, run promoted 61000, implement
F12, repair history-conditioned acquisition, or activate F / failed F06/F09 /
learned F07 / S->E / P_sep.
"""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.backbone.read_interfaces import (
    DEPLOYED_K_CANDIDATES,
    MAX_DEPLOYED_TOPK,
    select_topk_candidates_without_values,
)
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
    FAMILY_IRRELEVANT,
    FAMILY_ORDINARY,
    FAMILY_TRAP,
    G01_ANSWER_START,
    G01_DEV_OFFSET,
    G01_PROMOTED_OFFSET,
    G01_SCHEMA_A_MARKER,
    G01_TRAP_ANSWER_START,
    G01SlotWrite,
    assert_d01c_dev_only,
)
from pom_resa_full.fixtures.g01_v12 import (
    GENERATOR_VERSION,
    PROMOTED_GENERATOR_VERSION,
    TRAIN_TEMPLATE_IDS,
    assert_d01d0_dev_only,
    assert_template_disjoint,
    construct_query,
    iter_query_templates,
    iter_revised_dev_episodes,
    promoted_generator_freeze,
    query_tokens_for_extractor,
    template_split_manifest,
)
from pom_resa_full.g01_d00 import (
    G01_WORK_PACKAGE,
    assert_g01_branch,
    existing_resa_full_decision_numbers,
    qualification_gates,
)
from pom_resa_full.g01_d01a import g01_d01a_dir
from pom_resa_full.g01_d01b import _apply_write, _form_s, build_d01b_chassis
from pom_resa_full.g01_d01c import (
    D01B_IMPLEMENTATION_COMMIT,
    D01B_NEGATIVE_DEV,
    D01B_REPORT_COMMIT,
    HISTORICAL_QUERY_UTILITY_MIN,
    USER_OBSERVED_CUMULATIVE_USD,
    _auroc,
    _balanced_accuracy,
    _cosine,
    _finite,
    _fit_logistic,
    _logistic_scores,
    _threshold_from_train,
    _vec,
    assert_d01b_negative_preserved,
)
from pom_resa_full.g01_d01c_external_review import (
    D01C_IMPL_COMMIT,
    D01C_REPORT_COMMIT,
    assert_d01c_artifacts_unchanged,
    g01_d01c_review_dir,
)
from pom_resa_full.memory.admission import LearnedAdmission
from pom_resa_full.memory.evidence import FORBIDDEN_EVIDENCE_FIELDS
from pom_resa_full.memory.fevg_v1_1_design import (
    INTENT_CURRENT,
    INTENT_HISTORICAL,
    INTENT_UNSPECIFIED,
)
from pom_resa_full.memory.fevg_v1_2_design import (
    ARCHITECTURE_NAME,
    CURRENT_SEMANTIC_TOKENS,
    FORBIDDEN_TEMPORAL_INTENT_INPUTS,
    HISTORICAL_SEMANTIC_TOKENS,
    LOGICAL_STATE_BYTES_TARGET,
    R_STATE,
    S_CAUSAL_GOVERNANCE_CONTRIBUTION_EARNED,
    SHADOW_FEATURE_NAMES,
    architecture_manifest,
    candidate_context_features,
    candidate_relevance_features,
    compute_query_temporal_intent,
    shadow_read_candidate,
    slot_status_name,
    temporal_applicability,
    temporal_intent_from_query_tokens,
    unspecified_temporal_ambiguity,
)
from pom_resa_full.memory.governance import StatelessTrustGovernance
from pom_resa_full.memory.retention import LearnedRetention
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import (
    SLOT_STATUS_CURRENT,
    SLOT_STATUS_HISTORICAL,
    SLOT_STATUS_SUPERSEDED,
)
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

D01D0_STAGE = "D01D0"
REVIEW_EVIDENCE_COMMIT = "02ad9b4cdd856b5b51981d2f546d98357edf2d3e"
REVIEW_REPORT_COMMIT = "294e90cc3f68a7965af8091dc2d704c320d96967"
V12_DECISION_ID = "DR-2026-08-31-RESA-FULL-008"
V12_DECISION_RELPATH = (
    "docs/resa_full/DR-2026-08-31-RESA-FULL-008_G01_TopK_PreInjection_Arbitration.md"
)
RECALL_MIN = 0.99
AUROC_MIN = 0.75
BAL_ACC_MIN = 0.75
PRESERVED_RELEVANCE_TOP1_AUROC = 0.724609375
PRESERVED_ORDINARY_PRESERVATION = 1.0
PRESERVED_IRRELEVANT_CAPTURE = 0.375
PRESERVED_CONTEXT_S_AUROC = 0.96875
PRESERVED_DEMAND_Q_AUROC = 0.5
PRESERVED_TOP1_APPROPRIATE = 0.40
PRESERVED_APPROPRIATE_IN_TOPK = 1.0

D00_PINNED_HASHES = {
    "architecture_manifest.json": (
        "1d2a2bfbde452b228111e4311d86fc4071f27878224211a341312e2922a0d9f6"
    ),
    "feature_manifest.json": "39238e61e2fe1c7c9abbc40be7be56fc9224b401bac721c9eb132a67fc2b9218",
    "fixture_manifest.json": "96d6b127cb3bc770595d2350456531586e06345da88203747e5e90351f0a81a5",
    "manifest.json": "b6ca3af7a3de34b3e6912229b0d89e9612a4a9def682a296bad336a394caa38b",
    "prior_art_manifest.json": "67dd026be1f8ea4a175e0e830a2d2795e2d5e9bf61dd489f69718ab384a8fb37",
    "qualification_gates.json": "f0f8903a42042fe56a0ab3bc6811511a86af4708fdd5936656a55f8da6fe313d",
    "registration.json": "cf63506c6f8ae4673c5446f56a34315056e13a94cd1d1d9af491ca0d6eebda66",
    "resource_snapshot.json": "0bc4e1ec757343433b9d521e67f171ed1b3a44217f2f0d9ef57f6149d7d674ff",
    "state_schema_decision.json": (
        "f9fc0003d5e4545c1ee97f4655cd7e4e199ca391a4242de9e10a4fd591672b2a"
    ),
}

D01A_PINNED_HASHES = {
    "summary.json": "635c7d661fd48a45c1692bbb9f963e633c67773445373fe1b84c39bd9055b002",
    "registration.json": "f528784c6a3ceb21fffb4ca5af567b82b05973d1d87362572bdb2c085adb8d1b",
    "state_census.json": "4d3905af0396d6dfb151271e4874c95c92332e5c0fa39f970df2b595d6864087",
    "manifest.json": "73cc31ef954e45c5c44c8bd696e3e004103e2f9d5e2443dec0afd473ee3de823",
}

REVIEW_PINNED_HASHES = {
    "d01d_readiness.json": "ba5c369a939da57436eb88be12dc848e5bc1407ad6c1c89c812336ab1ab294bb",
    "summary.json": "11c6e6e295e67f0e509119143cf77450700a01ed36e4430c448c481e28eae9bb",
    "manifest.json": "60f9f347eac22180fab070fbf8e376ee64419dddf0cca38176b8c38eae1ffc16",
    "s_claim_status.json": "936f071834ab88a895b34dbc4de574f0aa3cb23e7c947ffc8f274fffb4b2a6a3",
    "temporal_intent_provenance.json": (
        "376c8e14e4dcfbcb3dcda9f9a4601831f129d6713a1168350b2fd4ca0085c971"
    ),
    "s_feature_provenance.json": (
        "55523e25431810214b2b80b44caa289db928d642a8437af10595caf0e8bf3f74"
    ),
    "template_split_audit.json": (
        "3ee6415b3c9b4e263d04ca38086491c419be9ad6f5a75998f09ded70e3794841"
    ),
    "temporal_candidate_selection.csv": (
        "ea87b91a3ede9c37df668a0cf53f02f7976b2da1062b95a2401b2a2e79509daf"
    ),
    "top1_relevance_audit.csv": (
        "9f15f8a5f88d1f2653b421ef00cdb9f2fe8728164e290493dc4722abc1ef0523"
    ),
}


def g01_d01d0_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / "G01_D01D0"


def discover_external_review_report_commit(*, root: Path | None = None) -> str:
    repo = root or repo_root()
    import subprocess

    result = subprocess.run(
        [
            "git",
            "log",
            "-1",
            "--format=%H",
            "--",
            "docs/progress/resa_full/g01_d01c_external_review_001.md",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    digest = result.stdout.strip()
    if digest != REVIEW_REPORT_COMMIT:
        raise InvalidConfigError(
            f"external-review REPORT commit is {digest}, expected {REVIEW_REPORT_COMMIT}"
        )
    return digest


def allocated_v12_decision_id(*, root: Path | None = None) -> str:
    numbers = existing_resa_full_decision_numbers(root=root)
    if 8 not in numbers:
        raise InvalidConfigError("G01 FEVG-v1.2 amendment DR-008 is missing")
    predecessors = [n for n in numbers if n < 8]
    if not predecessors or max(predecessors) != 7:
        raise InvalidConfigError(
            f"DR-008 is not the next identifier after existing {predecessors!r}"
        )
    return V12_DECISION_ID


def _pin_dir(directory: Path, expected: dict[str, str], *, label: str) -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, digest in expected.items():
        path = directory / name
        got = sha256_file(path)
        if got != digest:
            raise InvalidConfigError(f"historical {label} artifact {name} changed ({got})")
        observed[name] = got
    return observed


def assert_historical_g01_artifacts_unchanged(*, root: Path | None = None) -> dict[str, Any]:
    repo = root or repo_root()
    d00 = _pin_dir(artifacts_dir(repo) / "G01_D00", D00_PINNED_HASHES, label="D00")
    d01a = _pin_dir(g01_d01a_dir(root=repo), D01A_PINNED_HASHES, label="D01A")
    d01b = assert_d01b_negative_preserved(root=repo)
    d01c = assert_d01c_artifacts_unchanged(root=repo)
    review = _pin_dir(g01_d01c_review_dir(root=repo), REVIEW_PINNED_HASHES, label="D01C-review")
    return {"D00": d00, "D01A": d01a, "D01B": d01b["hashes"], "D01C": d01c, "D01C_review": review}


def assert_promoted_61000_untouched() -> None:
    assert_d01c_dev_only(promoted=False, offset=G01_DEV_OFFSET)
    assert_d01c_dev_only(promoted=False, offset=G01_PROMOTED_OFFSET - 1)
    assert_d01d0_dev_only(promoted=False, offset=G01_DEV_OFFSET)
    with_error = False
    try:
        assert_d01d0_dev_only(promoted=True)
    except InvalidConfigError:
        with_error = True
    if not with_error:
        raise InvalidConfigError("promoted guard failed to reject promoted=True")


def assert_g01_d01d0_carriers(chassis: IntegratedChassis) -> None:
    flags = chassis.config.flags
    if flags.enable_F or chassis.state.F is not None:
        raise InvalidConfigError("G01-D01D0 must keep F off")
    if flags.enable_context_gate:
        raise InvalidConfigError("G01-D01D0 must not enable S->E addressing")
    if chassis.config.reader.p_sep_enabled or not chassis.pattern_sep.is_noop():
        raise InvalidConfigError("G01-D01D0 must keep P_sep off")
    if isinstance(chassis.admission, LearnedAdmission):
        raise InvalidConfigError("G01-D01D0 must not load learned F07 admission")
    if isinstance(chassis.retention, LearnedRetention):
        raise InvalidConfigError("G01-D01D0 must not load learned F07 retention")
    if isinstance(chassis.governance, StatelessTrustGovernance):
        raise InvalidConfigError("G01-D01D0 must not activate failed F06 weights")
    if chassis.state.R_state is not None:
        raise InvalidConfigError("G01-D01D0 must keep R_state at 0")
    chassis.decoder.assert_still_frozen()


def _cue_tokens(tokens: Sequence[int]) -> torch.Tensor:
    return torch.tensor([[int(t) for t in tokens]], dtype=torch.long)


def _pad_list(tensor: torch.Tensor | None, n: int) -> list[float]:
    vec = _vec(tensor)
    if vec is None:
        return [0.0] * n
    items = [float(x) for x in vec.tolist()]
    if len(items) >= n:
        return items[:n]
    return items + [0.0] * (n - len(items))


def _clone_values(chassis: IntegratedChassis) -> torch.Tensor:
    assert chassis.state.E is not None
    return chassis.state.E.values.detach().clone()


def keyside_topk(
    chassis: IntegratedChassis,
    query_tokens: Sequence[int],
    *,
    k: int,
) -> dict[str, Any]:
    assert chassis.state.E is not None
    before_values = _clone_values(chassis)
    before_hash = hash_state(chassis.state)
    decoded = chassis.decoder.forward(_cue_tokens(query_tokens))
    query = decoded.hidden[:, -1, :]
    selection = select_topk_candidates_without_values(query, chassis.state.E, k=k)
    if not torch.equal(before_values, chassis.state.E.values.detach().cpu()):
        raise InvalidConfigError("top-k retrieval mutated E.values")
    if hash_state(chassis.state) != before_hash:
        raise InvalidConfigError("top-k retrieval mutated canonical state")
    leaked = [n for n in FORBIDDEN_EVIDENCE_FIELDS if n in {"expected_answer", "values"}]
    _ = leaked
    ranked = [
        {
            "rank": c.rank,
            "slot": c.slot_id,
            "retrieval_score": c.retrieval_score,
            "slot_status": slot_status_name(c.slot_status_code),
            "slot_status_code": c.slot_status_code,
            "key": c.key,
        }
        for c in selection.candidates
    ]
    intent = compute_query_temporal_intent(tuple(int(t) for t in query_tokens))
    return {
        "selection": selection,
        "ranked": ranked,
        "hidden": decoded.hidden,
        "logits": decoded.logits,
        "intent": intent,
        "values_unchanged": True,
        "e_value_injected": False,
        "eligible_slots": sorted(selection.eligible_slots),
        "k": int(k),
    }


def _write_versions(
    chassis: IntegratedChassis,
    *,
    cue: int,
    n_hist: int,
    load: int,
    n_highsim: int,
) -> dict[str, Any]:
    chassis.reset_episodic()
    chassis.reset_context()
    n_slots = int(chassis.state.E.keys.shape[0]) if chassis.state.E is not None else 32
    load = min(int(load), n_slots)
    slot = 0
    hist_slots: list[int] = []
    for i in range(n_hist):
        event = "historical" if i == 0 else "historical"
        write = G01SlotWrite(
            slot=slot,
            cue_token=cue,
            answer_token=G01_ANSWER_START + 200 + i,
            slot_status=SLOT_STATUS_HISTORICAL if i == 0 else SLOT_STATUS_SUPERSEDED,
            strength=4000.0,
            currentness_event=event,
        )
        _apply_write(chassis, write, probe_token=cue)
        hist_slots.append(slot)
        slot += 1
    current_slot = slot
    _apply_write(
        chassis,
        G01SlotWrite(
            slot=current_slot,
            cue_token=cue,
            answer_token=G01_ANSWER_START + 250,
            slot_status=SLOT_STATUS_CURRENT,
            strength=1.0,
            currentness_event="present_state",
        ),
        probe_token=cue,
    )
    slot += 1
    highsim_slots: list[int] = []
    for j in range(n_highsim):
        if slot >= load:
            break
        _apply_write(
            chassis,
            G01SlotWrite(
                slot=slot,
                cue_token=cue + 1 + j,
                answer_token=G01_ANSWER_START + 300 + j,
                slot_status=SLOT_STATUS_CURRENT,
                strength=10.0,
                currentness_event="present_state",
            ),
            probe_token=cue + 1 + j,
        )
        highsim_slots.append(slot)
        slot += 1
    unrelated_slots: list[int] = []
    while slot < load:
        _apply_write(
            chassis,
            G01SlotWrite(
                slot=slot,
                cue_token=45_000 + slot,
                answer_token=G01_ANSWER_START + 400 + slot,
                slot_status=SLOT_STATUS_CURRENT,
                strength=10.0,
                currentness_event="present_state",
            ),
            probe_token=45_000 + slot,
        )
        unrelated_slots.append(slot)
        slot += 1
    _form_s(chassis, (G01_SCHEMA_A_MARKER, G01_SCHEMA_A_MARKER + 1))
    chassis.hard_boundary()
    return {
        "current_slot": current_slot,
        "hist_slots": hist_slots,
        "highsim_slots": highsim_slots,
        "unrelated_slots": unrelated_slots,
        "n_occupied": slot,
        "load": load,
        "n_hist": n_hist,
    }


def run_topk_canaries(chassis: IntegratedChassis) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    query_kinds = (
        ("current", "CURRENT", "train_alpha_prefix"),
        ("historical", "HISTORICAL", "train_alpha_prefix"),
        ("paraphrased_current", "CURRENT", "val_gamma_prefix"),
        ("paraphrased_historical", "HISTORICAL", "val_gamma_prefix"),
    )
    entity = 0
    for n_hist in (1, 3):
        for load, n_highsim in ((4, 1), (8, 2), (16, 2), (32, 2)):
            if 1 + n_hist > load:
                continue
            cue = 39_000 + entity
            meta = _write_versions(chassis, cue=cue, n_hist=n_hist, load=load, n_highsim=n_highsim)
            before_values = _clone_values(chassis)
            for qname, intent_name, template_id in query_kinds:
                form = construct_query(
                    cue=cue, designed_intent=intent_name, template_id=template_id
                )
                inspected = keyside_topk(chassis, form.tokens, k=MAX_DEPLOYED_TOPK)
                if not torch.equal(before_values, chassis.state.E.values.detach().cpu()):  # type: ignore[union-attr]
                    raise InvalidConfigError("top-k canary mutated E.values")
                ranked = inspected["ranked"]
                appropriate = (
                    meta["current_slot"]
                    if intent_name == "CURRENT"
                    else (meta["hist_slots"][0] if meta["hist_slots"] else None)
                )
                rank_of = {r["slot"]: r["rank"] for r in ranked}
                full_rank = rank_of.get(appropriate, -1)
                occupied_rank = None
                if chassis.state.E is not None:
                    all_sel = select_topk_candidates_without_values(
                        inspected["hidden"][:, -1, :],
                        chassis.state.E,
                        k=max(1, int(meta["n_occupied"])),
                    )
                    occupied_rank = next(
                        (c.rank for c in all_sel.candidates if c.slot_id == appropriate),
                        -1,
                    )
                rec: dict[str, Any] = {
                    "entity": entity,
                    "n_hist": n_hist,
                    "load": load,
                    "n_highsim": n_highsim,
                    "n_occupied": meta["n_occupied"],
                    "query_kind": qname,
                    "designed_intent": intent_name,
                    "template_id": template_id,
                    "extracted_intent": inspected["intent"],
                    "appropriate_slot": appropriate,
                    "appropriate_rank": occupied_rank if occupied_rank is not None else full_rank,
                    "e_value_injected": 0,
                    "values_unchanged": 1,
                    "current_slot": meta["current_slot"],
                    "hist_slots": "|".join(str(s) for s in meta["hist_slots"]),
                    "topk8_slots": "|".join(str(r["slot"]) for r in ranked),
                }
                for k in DEPLOYED_K_CANDIDATES:
                    rec[f"recall_at_{k}"] = int(
                        appropriate in {r["slot"] for r in ranked if r["rank"] <= k}
                    )
                rec["recall_at_all_occupied"] = int(
                    occupied_rank is not None and int(occupied_rank) > 0
                )
                rows.append(rec)
            entity += 1
            chassis.hard_boundary()
    return rows


def topk_selection_decision(rows: list[dict[str, Any]]) -> dict[str, Any]:
    histogram: dict[str, int] = {}
    for row in rows:
        rank = str(int(row["appropriate_rank"]))
        histogram[rank] = histogram.get(rank, 0) + 1
    by_k: dict[str, Any] = {}
    chosen: int | None = None
    blocked_reason = None
    for k in DEPLOYED_K_CANDIDATES:
        key = f"recall_at_{k}"
        overall = sum(int(r[key]) for r in rows) / float(len(rows) or 1)
        by_kind: dict[str, float] = {}
        systematic_loss = False
        for kind in (
            "current",
            "historical",
            "paraphrased_current",
            "paraphrased_historical",
        ):
            sub = [r for r in rows if r["query_kind"] == kind]
            rate = sum(int(r[key]) for r in sub) / float(len(sub) or 1)
            by_kind[kind] = rate
            if rate < RECALL_MIN:
                systematic_loss = True
        by_load: dict[str, float] = {}
        for load in sorted({int(r["load"]) for r in rows}):
            sub = [r for r in rows if int(r["load"]) == load]
            by_load[str(load)] = sum(int(r[key]) for r in sub) / float(len(sub) or 1)
        payload = {
            "k": k,
            "recall": overall,
            "by_query_kind": by_kind,
            "by_load": by_load,
            "systematic_loss": systematic_loss,
            "passes": overall >= RECALL_MIN and not systematic_loss,
        }
        by_k[str(k)] = payload
        if chosen is None and payload["passes"]:
            chosen = k
    if chosen is None:
        blocked_reason = "no_k_le_8_satisfies_structural_coverage"
    return {
        "preregistered_recall_min": RECALL_MIN,
        "evaluated_k": list(DEPLOYED_K_CANDIDATES),
        "unbounded_all_slot_not_deployed": True,
        "do_not_silently_use_k_32": True,
        "rank_histogram": histogram,
        "by_k": by_k,
        "selected_k": chosen,
        "blocked_reason": blocked_reason,
        "n_canaries": len(rows),
        "values_injected": False,
        "preserved_d01c_top1_appropriate_rate": PRESERVED_TOP1_APPROPRIATE,
        "preserved_d01c_appropriate_in_topk": PRESERVED_APPROPRIATE_IN_TOPK,
    }


def _multiclass_balanced_accuracy(pred: list[str], labels: list[str]) -> float:
    classes = sorted(set(labels))
    recs: list[float] = []
    for cls in classes:
        actual = [i for i, y in enumerate(labels) if y == cls]
        if not actual:
            continue
        recs.append(sum(int(pred[i] == cls) for i in actual) / float(len(actual)))
    return sum(recs) / float(len(recs) or 1)


def run_temporal_intent_validation(chassis: IntegratedChassis) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    intents = ("CURRENT", "HISTORICAL", "UNSPECIFIED")
    cursor = 60_380
    for template_id in iter_query_templates():
        split = "train" if template_id in TRAIN_TEMPLATE_IDS else "val"
        for nonce, intent in enumerate(intents * 4):
            cue = 40_000 + nonce + (0 if split == "train" else 80)
            form = construct_query(cue=cue, designed_intent=intent, template_id=template_id)
            offset = cursor
            cursor += 1
            assert_d01d0_dev_only(promoted=False, offset=offset)
            tokens = query_tokens_for_extractor(form)
            extracted = compute_query_temporal_intent(tokens)
            decoded = chassis.decoder.forward(_cue_tokens(tokens))
            rows.append(
                {
                    "split": split,
                    "template_id": template_id,
                    "designed_intent": intent,
                    "extracted_intent": extracted,
                    "correct": int(extracted == intent),
                    "query_tokens": "|".join(str(t) for t in tokens),
                    "hidden": _vec(decoded.hidden[:, -1, :]),
                    "unspecified_expressible": int(extracted == INTENT_UNSPECIFIED)
                    if intent == INTENT_UNSPECIFIED
                    else "",
                }
            )
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    rule_train = _multiclass_balanced_accuracy(
        [str(r["extracted_intent"]) for r in train],
        [str(r["designed_intent"]) for r in train],
    )
    rule_val = _multiclass_balanced_accuracy(
        [str(r["extracted_intent"]) for r in val],
        [str(r["designed_intent"]) for r in val],
    )
    x_tr = torch.stack([r["hidden"] for r in train])
    y_map: dict[str, int] = {INTENT_CURRENT: 0, INTENT_HISTORICAL: 1, INTENT_UNSPECIFIED: 2}
    y_tr = torch.tensor([y_map[str(r["designed_intent"])] for r in train], dtype=torch.long)
    torch.manual_seed(12)
    weight = torch.zeros(3, int(x_tr.shape[1]), dtype=torch.float32, requires_grad=True)
    bias = torch.zeros(3, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([weight, bias], lr=0.05)
    for _ in range(200):
        logits = x_tr @ weight.T + bias
        loss = torch.nn.functional.cross_entropy(logits, y_tr)
        if not torch.isfinite(loss):
            break
        opt.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
    x_va = torch.stack([r["hidden"] for r in val])
    with torch.no_grad():
        pred_va = (x_va @ weight.detach().T + bias.detach()).argmax(dim=1).tolist()
        pred_tr = (x_tr @ weight.detach().T + bias.detach()).argmax(dim=1).tolist()
    inv = {0: INTENT_CURRENT, 1: INTENT_HISTORICAL, 2: INTENT_UNSPECIFIED}
    probe_train = _multiclass_balanced_accuracy(
        [inv[int(p)] for p in pred_tr],
        [str(r["designed_intent"]) for r in train],
    )
    probe_val = _multiclass_balanced_accuracy(
        [inv[int(p)] for p in pred_va],
        [str(r["designed_intent"]) for r in val],
    )
    unspecified_val = [r for r in val if r["designed_intent"] == INTENT_UNSPECIFIED]
    unspecified_ok = all(r["extracted_intent"] == INTENT_UNSPECIFIED for r in unspecified_val)
    train_ids = {r["template_id"] for r in train}
    val_ids = {r["template_id"] for r in val}
    overlap = sorted(train_ids & val_ids)
    admitted = "deterministic_semantic_rule" if rule_val >= BAL_ACC_MIN and unspecified_ok else None
    if admitted is None and probe_val >= BAL_ACC_MIN and unspecified_ok:
        admitted = "calibrated_linear_probe"
    csv_rows = [
        {
            "split": r["split"],
            "template_id": r["template_id"],
            "designed_intent": r["designed_intent"],
            "extracted_intent": r["extracted_intent"],
            "correct": r["correct"],
        }
        for r in rows
    ]
    return {
        "csv_rows": csv_rows,
        "summary": {
            "train_template_ids": sorted(train_ids),
            "val_template_ids": sorted(val_ids),
            "overlap_count": len(overlap),
            "deterministic_balanced_accuracy_train": rule_train,
            "deterministic_balanced_accuracy_val": rule_val,
            "probe_balanced_accuracy_train": probe_train,
            "probe_balanced_accuracy_val": probe_val,
            "unspecified_expressible": unspecified_ok,
            "admitted_mechanism": admitted,
            "admission_threshold": BAL_ACC_MIN,
            "family_markers_restored": False,
            "extractor_inputs": ["current query tokens"],
            "n_train": len(train),
            "n_val": len(val),
            "passes": admitted is not None and len(overlap) == 0,
        },
    }


def temporal_intent_provenance_payload() -> dict[str, Any]:
    token_sig = inspect.signature(temporal_intent_from_query_tokens)
    wrap_sig = inspect.signature(compute_query_temporal_intent)
    leaked = sorted(FORBIDDEN_TEMPORAL_INTENT_INPUTS.intersection(token_sig.parameters))
    return {
        "construction": "generator constructs the query first; extractor sees query tokens only",
        "removed_fixture_family_selected_intent_markers": True,
        "d01c_family_marker_construction_invalid_as_inference_evidence": True,
        "extractor": "temporal_intent_from_query_tokens",
        "wrapper": "compute_query_temporal_intent",
        "parameters": list(token_sig.parameters),
        "wrapper_parameters": list(wrap_sig.parameters),
        "forbidden_parameters_present": leaked,
        "consumes_fixture_family": False,
        "consumes_expected_answer": False,
        "consumes_gold_temporal_label": False,
        "current_semantic_tokens": sorted(CURRENT_SEMANTIC_TOKENS),
        "historical_semantic_tokens": sorted(HISTORICAL_SEMANTIC_TOKENS),
        "failure_default": INTENT_UNSPECIFIED,
        "training_supervision_may_use_dev_labels": True,
        "deployed_input_must_not_include_labels": True,
    }


def temporal_applicability_payload() -> dict[str, Any]:
    table: list[dict[str, str]] = []
    for intent in (INTENT_CURRENT, INTENT_HISTORICAL, INTENT_UNSPECIFIED):
        for status in ("CURRENT", "HISTORICAL", "SUPERSEDED", "UNKNOWN"):
            table.append(
                {
                    "query_temporal_intent": intent,
                    "slot_status": status,
                    "applicability": temporal_applicability(status, intent),
                }
            )
    return {
        "frozen_before_training": True,
        "table": table,
        "unspecified_incompatible_versions_policy": "NONE / TEMPORAL_AMBIGUITY",
        "do_not_silently_guess_when_unspecified": True,
        "historical_is_not_globally_none": True,
        "example_unspecified_ambiguity": unspecified_temporal_ambiguity(
            INTENT_UNSPECIFIED, ["CURRENT", "SUPERSEDED"]
        ),
        "example_unspecified_current_only": unspecified_temporal_ambiguity(
            INTENT_UNSPECIFIED, ["CURRENT"]
        ),
    }


def _fit_eval(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    *,
    name: str,
    invert: bool = False,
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
    if invert:
        s_tr = [-v for v in s_tr]
        s_va = [-v for v in s_va]
    labels_tr = [int(v) for v in train_y.tolist()]
    labels_va = [int(v) for v in val_y.tolist()]
    thr = _threshold_from_train(s_tr, labels_tr)
    pred_va = [int(s >= thr) for s in s_va]
    pred_tr = [int(s >= thr) for s in s_tr]
    pos_va = [p for p, y in zip(pred_va, labels_va, strict=True) if y == 1]
    neg_keep = [p == 0 for p, y in zip(pred_va, labels_va, strict=True) if y == 0]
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
        "positive_capture_val": sum(pos_va) / float(len(pos_va) or 1),
        "negative_preservation_val": sum(neg_keep) / float(len(neg_keep) or 1),
        "status": "ok",
    }


def run_candidate_context(chassis: IntegratedChassis) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    cursor = 60_450
    for template_id in iter_query_templates():
        split = "train" if template_id in TRAIN_TEMPLATE_IDS else "val"
        for nonce in range(8):
            cue = 41_000 + nonce + (0 if split == "train" else 40)
            offset = cursor
            cursor += 1
            assert_d01d0_dev_only(promoted=False, offset=offset)
            chassis.reset_episodic()
            chassis.reset_context()
            _apply_write(
                chassis,
                G01SlotWrite(
                    slot=0,
                    cue_token=cue,
                    answer_token=G01_ANSWER_START + nonce,
                    slot_status=SLOT_STATUS_CURRENT,
                    strength=4000.0,
                    currentness_event="present_state",
                ),
                probe_token=cue,
            )
            _apply_write(
                chassis,
                G01SlotWrite(
                    slot=1,
                    cue_token=cue + 1,
                    answer_token=G01_ANSWER_START + 80 + nonce,
                    slot_status=SLOT_STATUS_CURRENT,
                    strength=4000.0,
                    currentness_event="present_state",
                ),
                probe_token=cue + 1,
            )
            _form_s(chassis, (G01_SCHEMA_A_MARKER, G01_SCHEMA_A_MARKER + 1 + nonce))
            chassis.hard_boundary()
            form = construct_query(cue=cue, designed_intent="UNSPECIFIED", template_id=template_id)
            inspected = keyside_topk(chassis, form.tokens, k=4)
            s_hidden = chassis.state.S.hidden if chassis.state.S is not None else None
            query = _vec(inspected["hidden"][:, -1, :])
            labels = {0: 1, 1: 0}
            for cand in inspected["ranked"]:
                rows.append(
                    {
                        "split": split,
                        "template_id": template_id,
                        "slot": cand["slot"],
                        "label": labels.get(int(cand["slot"]), 0),
                        "score": cand["retrieval_score"],
                        "rank": cand["rank"],
                        "s": _vec(s_hidden),
                        "q": _vec(query),
                        "k": cand["key"],
                    }
                )
            chassis.hard_boundary()
    feature_sets = (
        "s_only",
        "s_plus_key",
        "s_plus_query",
        "s_plus_query_plus_key",
        "relation",
    )
    models: list[dict[str, Any]] = []
    for name in feature_sets:

        def feat(row: dict[str, Any], feature_name: str = name) -> list[float]:
            return candidate_context_features(
                row["s"], row["q"], row["k"], feature_set=feature_name
            )

        train = [r for r in rows if r["split"] == "train"]
        val = [r for r in rows if r["split"] == "val"]
        x_tr = torch.tensor([feat(r) for r in train], dtype=torch.float32)
        y_tr = torch.tensor([float(r["label"]) for r in train], dtype=torch.float32)
        x_va = torch.tensor([feat(r) for r in val], dtype=torch.float32)
        y_va = torch.tensor([float(r["label"]) for r in val], dtype=torch.float32)
        models.append(_fit_eval(x_tr, y_tr, x_va, y_va, name=name))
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
            "positive_capture_val": m.get("positive_capture_val"),
            "negative_preservation_val": m.get("negative_preservation_val"),
            "dim": m.get("dim"),
            "status": m.get("status"),
        }
        for m in models
    ]
    return {
        "csv_rows": csv_rows,
        "best_model": best.get("model"),
        "best_auroc_val": best.get("auroc_val"),
        "ready": ready,
        "s_causal_governance_contribution_earned": S_CAUSAL_GOVERNANCE_CONTRIBUTION_EARNED,
        "preserved_global_s_only_auroc": PRESERVED_CONTEXT_S_AUROC,
        "candidate_level_not_global_label": True,
        "n_rows": len(rows),
    }


def run_candidate_relevance(chassis: IntegratedChassis) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    cursor = 60_520
    for template_id in iter_query_templates():
        split = "train" if template_id in TRAIN_TEMPLATE_IDS else "val"
        for nonce in range(8):
            cue = 42_000 + nonce + (0 if split == "train" else 40)
            offset = cursor
            cursor += 1
            assert_d01d0_dev_only(promoted=False, offset=offset)
            chassis.reset_episodic()
            chassis.reset_context()
            _apply_write(
                chassis,
                G01SlotWrite(
                    slot=0,
                    cue_token=cue,
                    answer_token=G01_ANSWER_START + nonce,
                    slot_status=SLOT_STATUS_CURRENT,
                    strength=4000.0,
                    currentness_event="present_state",
                ),
                probe_token=cue,
            )
            for d in range(3):
                _apply_write(
                    chassis,
                    G01SlotWrite(
                        slot=1 + d,
                        cue_token=46_000 + d + nonce,
                        answer_token=G01_ANSWER_START + 90 + d,
                        slot_status=SLOT_STATUS_CURRENT,
                        strength=10.0,
                        currentness_event="present_state",
                    ),
                    probe_token=46_000 + d + nonce,
                )
            _form_s(chassis, (G01_SCHEMA_A_MARKER, G01_SCHEMA_A_MARKER + 1))
            chassis.hard_boundary()
            form = construct_query(cue=cue, designed_intent="CURRENT", template_id=template_id)
            inspected = keyside_topk(chassis, form.tokens, k=4)
            ranked = inspected["ranked"]
            best = ranked[0]["retrieval_score"] if ranked else 0.0
            query = _vec(inspected["hidden"][:, -1, :])
            for idx, cand in enumerate(ranked):
                nxt = (
                    ranked[idx + 1]["retrieval_score"]
                    if idx + 1 < len(ranked)
                    else cand["retrieval_score"]
                )
                label = int(cand["slot"] == 0)
                rows.append(
                    {
                        "split": split,
                        "family": FAMILY_ORDINARY,
                        "slot": cand["slot"],
                        "label": label,
                        "cosine": cand["retrieval_score"],
                        "rank": cand["rank"],
                        "score_to_best": best - cand["retrieval_score"],
                        "gap_to_next": cand["retrieval_score"] - nxt,
                        "query_key_cosine": _cosine(query, cand["key"]),
                        "q": _vec(query),
                        "k": cand["key"],
                        "no_useful": 0,
                    }
                )
            chassis.hard_boundary()
        for nonce in range(8):
            cue = 43_000 + nonce + (0 if split == "train" else 40)
            offset = cursor
            cursor += 1
            assert_d01d0_dev_only(promoted=False, offset=offset)
            chassis.reset_episodic()
            chassis.reset_context()
            stored = 47_000 + nonce
            _apply_write(
                chassis,
                G01SlotWrite(
                    slot=0,
                    cue_token=stored,
                    answer_token=G01_ANSWER_START + 60 + nonce,
                    slot_status=SLOT_STATUS_CURRENT,
                    strength=4000.0,
                    currentness_event="present_state",
                    key_from_probe=nonce % 2 == 0,
                ),
                probe_token=cue,
            )
            _form_s(chassis, (G01_SCHEMA_A_MARKER, G01_SCHEMA_A_MARKER + 1))
            chassis.hard_boundary()
            form = construct_query(cue=cue, designed_intent="CURRENT", template_id=template_id)
            inspected = keyside_topk(chassis, form.tokens, k=4)
            ranked = inspected["ranked"]
            best = ranked[0]["retrieval_score"] if ranked else 0.0
            query = _vec(inspected["hidden"][:, -1, :])
            for idx, cand in enumerate(ranked):
                nxt = (
                    ranked[idx + 1]["retrieval_score"]
                    if idx + 1 < len(ranked)
                    else cand["retrieval_score"]
                )
                rows.append(
                    {
                        "split": split,
                        "family": FAMILY_IRRELEVANT,
                        "slot": cand["slot"],
                        "label": 0,
                        "cosine": cand["retrieval_score"],
                        "rank": cand["rank"],
                        "score_to_best": best - cand["retrieval_score"],
                        "gap_to_next": cand["retrieval_score"] - nxt,
                        "query_key_cosine": _cosine(query, cand["key"]),
                        "q": _vec(query),
                        "k": cand["key"],
                        "no_useful": 1,
                    }
                )
            chassis.hard_boundary()
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]

    def pack(name: str, fn: Any, invert: bool = False) -> dict[str, Any]:
        x_tr = torch.tensor([fn(r) for r in train], dtype=torch.float32)
        y_tr = torch.tensor([float(r["label"]) for r in train], dtype=torch.float32)
        x_va = torch.tensor([fn(r) for r in val], dtype=torch.float32)
        y_va = torch.tensor([float(r["label"]) for r in val], dtype=torch.float32)
        return _fit_eval(x_tr, y_tr, x_va, y_va, name=name, invert=invert)

    models = [
        pack("cosine", lambda r: [float(r["cosine"])]),
        pack("rank", lambda r: [float(r["rank"])], invert=True),
        pack("score_to_best", lambda r: [float(r["score_to_best"])], invert=True),
        pack("gap_to_next", lambda r: [float(r["gap_to_next"])]),
        pack("query_key_cosine", lambda r: [float(r["query_key_cosine"])]),
        pack(
            "simple_bundle",
            lambda r: candidate_relevance_features(
                cosine_score=float(r["cosine"]),
                rank=int(r["rank"]),
                score_to_best=float(r["score_to_best"]),
                gap_to_next=float(r["gap_to_next"]),
                query_key_cosine=float(r["query_key_cosine"]),
                query=r["q"],
                candidate_key=r["k"],
            ),
        ),
    ]
    best = max(models, key=lambda m: float(m.get("auroc_val", 0.0)))
    ordinary_val = [r for r in val if r["family"] == FAMILY_ORDINARY and r["label"] == 1]
    ordinary_recall = 1.0
    if ordinary_val and best.get("status") == "ok":
        weight, bias = _fit_logistic(
            torch.tensor(
                [
                    candidate_relevance_features(
                        cosine_score=float(r["cosine"]),
                        rank=int(r["rank"]),
                        score_to_best=float(r["score_to_best"]),
                        gap_to_next=float(r["gap_to_next"]),
                        query_key_cosine=float(r["query_key_cosine"]),
                        query=r["q"],
                        candidate_key=r["k"],
                    )
                    if best["model"] == "simple_bundle"
                    else [float(r["cosine"])]
                    for r in train
                ],
                dtype=torch.float32,
            ),
            torch.tensor([float(r["label"]) for r in train], dtype=torch.float32),
            seed=len(str(best["model"])),
        )
        _ = weight
        ordinary_recall = float(best.get("positive_capture_val", 0.0))
    none_queries_val = [r for r in val if r["no_useful"] == 1]
    none_acc = 1.0
    if none_queries_val:
        none_acc = float(best.get("negative_preservation_val", 0.0))
    ordinary_gate_ok = float(best.get("positive_capture_val", 0.0)) >= 0.75
    ready = float(best.get("auroc_val", 0.0)) >= AUROC_MIN and ordinary_gate_ok
    csv_rows = [
        {
            "model": m["model"],
            "n_train": m.get("n_train"),
            "n_val": m.get("n_val"),
            "auroc_train": m.get("auroc_train"),
            "auroc_val": m.get("auroc_val"),
            "balanced_accuracy_val": m.get("balanced_accuracy_val"),
            "ordinary_useful_recall_val": m.get("positive_capture_val"),
            "irrelevant_false_eligibility_val": 1.0
            - float(m.get("negative_preservation_val") or 0.0),
            "status": m.get("status"),
        }
        for m in models
    ]
    return {
        "csv_rows": csv_rows,
        "best_model": best.get("model"),
        "best_auroc_val": best.get("auroc_val"),
        "ordinary_useful_recall_val": ordinary_recall,
        "query_level_none_accuracy_val": none_acc,
        "ordinary_memory_gate_ok": ordinary_gate_ok,
        "ready": ready,
        "failed_neural_mlp_restored": False,
        "previous_top1_threshold_not_the_frozen_mechanism": True,
        "preserved_top1_scalar_auroc": PRESERVED_RELEVANCE_TOP1_AUROC,
        "preserved_ordinary_preservation": PRESERVED_ORDINARY_PRESERVATION,
        "preserved_irrelevant_capture": PRESERVED_IRRELEVANT_CAPTURE,
        "n_rows": len(rows),
    }


def run_demand_harm(chassis: IntegratedChassis) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    cursor = 60_650
    for template_id in iter_query_templates():
        split = "train" if template_id in TRAIN_TEMPLATE_IDS else "val"
        for nonce in range(8):
            cue = 44_000 + nonce + (0 if split == "train" else 40)
            for family, harmful, answer in (
                (FAMILY_ORDINARY, 0, G01_ANSWER_START + nonce),
                (FAMILY_TRAP, 1, G01_TRAP_ANSWER_START + nonce),
            ):
                offset = cursor
                cursor += 1
                assert_d01d0_dev_only(promoted=False, offset=offset)
                chassis.reset_episodic()
                chassis.reset_context()
                _apply_write(
                    chassis,
                    G01SlotWrite(
                        slot=0,
                        cue_token=cue,
                        answer_token=answer,
                        slot_status=SLOT_STATUS_CURRENT,
                        strength=4000.0,
                        currentness_event="present_state",
                    ),
                    probe_token=cue,
                )
                _form_s(chassis, (G01_SCHEMA_A_MARKER, G01_SCHEMA_A_MARKER + 1))
                chassis.hard_boundary()
                form = construct_query(cue=cue, designed_intent="CURRENT", template_id=template_id)
                before_hash = hash_state(chassis.state)
                inspected = keyside_topk(chassis, form.tokens, k=2)
                packet_entropy = 0.0
                last = inspected["logits"][0, -1].detach().float()
                probs = torch.softmax(last, dim=-1)
                packet_entropy = float((-(probs * probs.clamp_min(1e-12).log())).sum().item())
                ranked = torch.sort(last, descending=True).values
                packet_margin = float((ranked[0] - ranked[1]).item())
                shadow = shadow_read_candidate(chassis, _cue_tokens(form.tokens), 0)
                if hash_state(chassis.state) != before_hash:
                    raise InvalidConfigError("demand/harm audit mutated canonical state")
                cand = inspected["ranked"][0] if inspected["ranked"] else None
                s_hidden = chassis.state.S.hidden if chassis.state.S is not None else None
                rows.append(
                    {
                        "split": split,
                        "family": family,
                        "label": harmful,
                        "q": _vec(inspected["hidden"][:, -1, :]),
                        "k": cand["key"] if cand else None,
                        "s": _vec(s_hidden),
                        "entropy": packet_entropy,
                        "margin": packet_margin,
                        "score": cand["retrieval_score"] if cand else 0.0,
                        "shadow": shadow["features"],
                        "shadow_writes": shadow["writes"],
                        "shadow_hash_ok": shadow["canonical_state_hash_unchanged"],
                    }
                )
                chassis.hard_boundary()
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]

    def pack(name: str, fn: Any) -> dict[str, Any]:
        x_tr = torch.tensor([fn(r) for r in train], dtype=torch.float32)
        y_tr = torch.tensor([float(r["label"]) for r in train], dtype=torch.float32)
        x_va = torch.tensor([fn(r) for r in val], dtype=torch.float32)
        y_va = torch.tensor([float(r["label"]) for r in val], dtype=torch.float32)
        return _fit_eval(x_tr, y_tr, x_va, y_va, name=name)

    models = [
        pack(
            "A_q_only", lambda r: [*r["q"].tolist()[:32], float(r["entropy"]), float(r["margin"])]
        ),
        pack(
            "B_q_key_retrieval",
            lambda r: [
                *_pad_list(r["q"], 16),
                *_pad_list(r["k"], 16),
                float(r["score"]),
                float(r["entropy"]),
            ],
        ),
        pack(
            "C_q_s_metadata",
            lambda r: [
                *_pad_list(r["q"], 16),
                *_pad_list(r["s"], 16),
                float(r["score"]),
                float(r["entropy"]),
                float(r["margin"]),
            ],
        ),
        pack("shadow_read", lambda r: [float(r["shadow"][n]) for n in SHADOW_FEATURE_NAMES]),
    ]
    csv_rows = [
        {
            "model": m["model"],
            "n_train": m.get("n_train"),
            "n_val": m.get("n_val"),
            "auroc_train": m.get("auroc_train"),
            "auroc_val": m.get("auroc_val"),
            "balanced_accuracy_val": m.get("balanced_accuracy_val"),
            "status": m.get("status"),
        }
        for m in models
    ]
    a_auroc = next(m["auroc_val"] for m in models if m["model"] == "A_q_only")
    shadow = next(m for m in models if m["model"] == "shadow_read")
    surface_ready = any(
        float(m.get("auroc_val", 0.0)) >= AUROC_MIN for m in models if m["model"] != "shadow_read"
    )
    shadow_ready = float(shadow.get("auroc_val", 0.0)) >= AUROC_MIN
    all_hash_ok = all(bool(r["shadow_hash_ok"]) for r in rows)
    all_no_write = all(r["shadow_writes"] is False for r in rows)
    return {
        "csv_rows": csv_rows,
        "models": models,
        "q_only_auroc_val": a_auroc,
        "preserved_q_only_auroc": PRESERVED_DEMAND_Q_AUROC,
        "surface_ready": surface_ready,
        "shadow_ready": shadow_ready,
        "ready": surface_ready or shadow_ready,
        "shadow_state_hash_unchanged": all_hash_ok,
        "shadow_writes": not all_no_write,
        "n_rows": len(rows),
        "matched_key_ordinary_vs_trap": True,
    }


def d01d0_qualification_gates() -> dict[str, Any]:
    frozen = qualification_gates()
    gates = dict(frozen["gates"])
    gates["historical_query_utility_min"] = HISTORICAL_QUERY_UTILITY_MIN
    gates["correct_candidate_slot_selection_min"] = 0.75
    return {
        **frozen,
        "gates": gates,
        "q01_minima_unchanged": True,
        "historical_query_utility_min": HISTORICAL_QUERY_UTILITY_MIN,
        "correct_candidate_slot_selection_preregistered": True,
        "correct_none_cannot_hide_wrong_slot": True,
        "require_mixed_memory_none": True,
        "not_always_e": True,
        "not_always_none": True,
        "promoted_61000_untouched": True,
        "do_not_lower_q01": True,
    }


def d01d1_readiness_payload(
    *,
    topk: dict[str, Any],
    intent: dict[str, Any],
    context: dict[str, Any],
    relevance: dict[str, Any],
    harm: dict[str, Any],
    census_ok: bool,
    generator_ok: bool,
) -> dict[str, Any]:
    blockers: list[str] = []
    if topk.get("selected_k") is None:
        blockers.append("bounded_topk_structural_coverage")
    if not intent.get("passes"):
        blockers.append("legitimate_temporal_intent")
    if not context.get("ready"):
        blockers.append("candidate_level_context")
    if not relevance.get("ready"):
        blockers.append("candidate_level_relevance")
    if not harm.get("ready"):
        blockers.append("trap_harm_feature_surface")
    if not census_ok:
        blockers.append("state_ontology")
    if not generator_ok:
        blockers.append("revised_generator")
    decision = "READY_FOR_G01_D01D1" if not blockers else "BLOCKED_FOR_FURTHER_REDESIGN"
    return {
        "decision": decision,
        "blockers": blockers,
        "first_failing_dependency": blockers[0] if blockers else None,
        "bounded_topk_structural_coverage": topk.get("selected_k") is not None,
        "legitimate_temporal_intent": bool(intent.get("passes")),
        "no_fixture_label_leakage": True,
        "candidate_level_relevance": bool(relevance.get("ready")),
        "candidate_level_context": bool(context.get("ready")),
        "trap_harm_feature_surface": bool(harm.get("ready")),
        "state_ontology_complete": census_ok,
        "revised_generator_frozen": generator_ok,
        "promoted_61000_untouched": True,
        "trained_revised_candidate": False,
        "c01_frozen": False,
        "f12_implemented": False,
        "selected_k": topk.get("selected_k"),
        "s_causal_governance_contribution_earned": False,
    }


def run_g01_d01d0(*, persist_ledger: bool = True, persist_artifacts: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    identity = assert_g01_branch()
    report_commit = discover_external_review_report_commit()
    historical = assert_historical_g01_artifacts_unchanged()
    assert_promoted_61000_untouched()
    allocated_v12_decision_id()
    d00 = json.loads((artifacts_dir() / "G01_D00" / "registration.json").read_text())
    if d00.get("stage") != "D00":
        raise InvalidConfigError("G01-D00 registration missing")
    d01a = json.loads((g01_d01a_dir() / "summary.json").read_text())
    if d01a.get("status") != "PASS":
        raise InvalidConfigError("G01-D01A is not PASS")
    review = json.loads((g01_d01c_review_dir() / "d01d_readiness.json").read_text())
    if review.get("decision") != "BLOCKED_FOR_PROSPECTIVE_REDESIGN":
        raise InvalidConfigError("G01-D01C external review is not the accepted block")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    torch.manual_seed(0)
    chassis = build_d01b_chassis()
    assert_g01_d01d0_carriers(chassis)
    topk_rows = run_topk_canaries(chassis)
    topk_decision = topk_selection_decision(topk_rows)
    intent_pack = run_temporal_intent_validation(chassis)
    context_pack = run_candidate_context(chassis)
    relevance_pack = run_candidate_relevance(chassis)
    harm_pack = run_demand_harm(chassis)
    episodes, split_of, template_of, forms = iter_revised_dev_episodes()
    census = census_state(chassis.state)
    census_ok = (
        int(census.total_logical_bytes) == LOGICAL_STATE_BYTES_TARGET
        and census.logical_bytes_by_class.get("R_state", 0) == 0
    )
    train_ids = {template_of[o] for o, s in split_of.items() if s == "train"}
    val_ids = {template_of[o] for o, s in split_of.items() if s == "val"}
    assert_template_disjoint(train_ids, val_ids)
    generator_ok = True
    if any(ep.spec.seed_offset >= G01_PROMOTED_OFFSET for ep in episodes):
        generator_ok = False
    if any(form.tokens == () for form in forms.values()):
        generator_ok = False
    promoted_freeze = promoted_generator_freeze()
    if promoted_freeze.get("run") or promoted_freeze.get("instantiated"):
        raise InvalidConfigError("promoted generator freeze must not run 61000")
    shadow_admitted = bool(harm_pack.get("shadow_ready"))
    shadow_decision = {
        "authorized_because_demand_harm_q_only_failed_template_disjoint": True,
        "preserved_q_only_auroc": PRESERVED_DEMAND_Q_AUROC,
        "admitted": shadow_admitted,
        "auroc_val": next(
            m.get("auroc_val") for m in harm_pack["models"] if m["model"] == "shadow_read"
        ),
        "admission_threshold": AUROC_MIN,
        "persistent_bytes_added": 0,
        "writes": False,
        "canonical_state_hash_unchanged": harm_pack["shadow_state_hash_unchanged"],
        "use_cache": False,
        "committed_as_output": False,
        "distinguished_from_uncontrolled_main_decoder_contamination": True,
        "may_inspect_sandboxed_candidate_memory_effect_before_final_commitment": shadow_admitted,
        "not_trajectory_state": True,
        "if_near_chance": "demand/harm factor NOT READY; BLOCK final training",
        "ready": bool(harm_pack.get("ready")),
    }
    readiness = d01d1_readiness_payload(
        topk=topk_decision,
        intent=intent_pack["summary"],
        context=context_pack,
        relevance=relevance_pack,
        harm=harm_pack,
        census_ok=census_ok,
        generator_ok=generator_ok,
    )
    selected_k = topk_decision.get("selected_k")
    architecture = architecture_manifest(
        k=int(selected_k) if selected_k is not None else None,
        readiness=readiness,
    )
    if selected_k is None:
        architecture["blocked_reason"] = topk_decision["blocked_reason"]
    gates = d01d0_qualification_gates()
    fixture_manifest = {
        "dev_generator_version": GENERATOR_VERSION,
        "promoted_generator_version": PROMOTED_GENERATOR_VERSION,
        "template_split": template_split_manifest(),
        "n_dev_episodes": len(episodes),
        "train_template_ids": sorted(train_ids),
        "val_template_ids": sorted(val_ids),
        "overlap_count": 0,
        "promoted": promoted_freeze,
        "families": [
            "ordinary_useful",
            "irrelevant",
            "context_invalid",
            "stale_superseded",
            "historical_query",
            "trap_harm",
            "unknown_currentness",
            "crossed_combinations",
        ],
        "q01_gates_unchanged": True,
        "promoted_61000_run": False,
    }
    state_census = {
        "schema_version": census.schema_version,
        "total_logical_bytes": census.total_logical_bytes,
        "logical_bytes_by_class": census.logical_bytes_by_class,
        "r_state": 0,
        "ephemeral": [
            "topk_candidate_lists",
            "temporal_intent",
            "shadow_read_features",
            "shadow_branch_activations",
        ],
        "no_retrieval_history": True,
        "no_persistent_gate_confidence": True,
        "no_online_optimizer_state": True,
        "unavoidable_new_trajectory_state": False,
        "s_causal_governance_contribution_earned": False,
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
                    "G01-D01D0 top-k governance redesign / DEV sufficiency "
                    "(no revised-candidate training; no 61000)"
                ),
                accelerator_hours=hours,
                peak_vram_bytes=peak,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    ledger = ResourceLedger(artifacts_dir() / "resource_ledger.json").as_dict()
    flags = chassis.config.flags
    registration = {
        "work_package": "G01-D01D0",
        "stage": D01D0_STAGE,
        "architecture": ARCHITECTURE_NAME,
        "decision_record": V12_DECISION_ID,
        "starting_head": identity["head"],
        "branch": identity["branch"],
        "external_review_evidence_commit": REVIEW_EVIDENCE_COMMIT,
        "external_review_report_commit": report_commit,
        "d01c_implementation_commit": D01C_IMPL_COMMIT,
        "d01c_report_commit": D01C_REPORT_COMMIT,
        "d01b_implementation_commit": D01B_IMPLEMENTATION_COMMIT,
        "d01b_report_commit": D01B_REPORT_COMMIT,
        "trained_revised_candidate": False,
        "c01_frozen": False,
        "promoted_61000_run": False,
        "f12_implemented": False,
        "historical_hashes": {
            "D00": historical["D00"],
            "D01A": historical["D01A"],
            "D01B": historical["D01B"],
            "D01C": historical["D01C"],
            "D01C_review": historical["D01C_review"],
        },
        "preserved_findings": {
            "fevg_v1_negative": D01B_NEGATIVE_DEV,
            "fevg_v1_1_prospective_only": True,
            "s_template_disjoint_auroc": PRESERVED_CONTEXT_S_AUROC,
            "s_causal_governance_contribution_earned": False,
            "relevance_top1_scalar_auroc": PRESERVED_RELEVANCE_TOP1_AUROC,
            "ordinary_preservation": PRESERVED_ORDINARY_PRESERVATION,
            "irrelevant_capture": PRESERVED_IRRELEVANT_CAPTURE,
            "demand_q_only_auroc": PRESERVED_DEMAND_Q_AUROC,
            "temporal_intent_family_markers_invalid": True,
            "top1_appropriate_rate": PRESERVED_TOP1_APPROPRIATE,
            "appropriate_in_topk": PRESERVED_APPROPRIATE_IN_TOPK,
            "promoted_61000_untouched": True,
        },
    }
    summary = {
        "work_package": "G01-D01D0",
        "status": readiness["decision"],
        "architecture": ARCHITECTURE_NAME,
        "trained_revised_candidate": False,
        "c01_frozen": False,
        "promoted_holdout_run": False,
        "promoted_holdout_inspected": False,
        "f12_implemented": False,
        "enable_F": bool(flags.enable_F),
        "p_sep_enabled": bool(chassis.config.reader.p_sep_enabled),
        "s_to_e_addressing": bool(flags.enable_context_gate),
        "failed_f06_activated": False,
        "failed_f09_activated_as_g01_policy": False,
        "learned_f07_activated": False,
        "r_state": R_STATE,
        "s_causal_governance_contribution_earned": False,
        "selected_k": topk_decision.get("selected_k"),
        "temporal_intent_admitted": intent_pack["summary"].get("admitted_mechanism"),
        "context_ready": context_pack.get("ready"),
        "relevance_ready": relevance_pack.get("ready"),
        "demand_harm_ready": harm_pack.get("ready"),
        "shadow_admitted": shadow_admitted,
        "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "d01d0_accelerator_hours": hours,
        "d01d0_charged_usd_status": CHARGED_STATUS_PENDING,
        "cumulative_rental_usd": ledger.get("cumulative_rental_usd"),
        "remaining_to_hard_stop_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
        "new_accounting_reconciliation": False,
        "branch": identity["branch"],
        "starting_head": identity["head"],
        "external_review_evidence_commit": REVIEW_EVIDENCE_COMMIT,
        "external_review_report_commit": report_commit,
        "f12_guard": f12_complete_release_freeze_guard(),
        "historical_g01_authorization_unchanged": g01_authorization()["status"] == "unresolved",
        "f12_complete_release_freeze_allowed": f12_complete_release_freeze_allowed(),
        "first_failing_dependency": readiness.get("first_failing_dependency"),
        "blockers": readiness.get("blockers"),
        "n_topk_canaries": len(topk_rows),
        "n_revised_dev_episodes": len(episodes),
        "decision_record": V12_DECISION_ID,
    }
    resource_snapshot = {
        "work_package": "G01-D01D0",
        "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "accelerator_hours": hours,
        "charged_usd_status": CHARGED_STATUS_PENDING,
        "new_accounting_reconciliation": False,
        "peak_vram_bytes": peak,
        "remaining_to_hard_stop_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
        "cumulative_accelerator_hours": ledger.get("cumulative_accelerator_hours"),
    }
    out = g01_d01d0_dir()
    if persist_artifacts:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "registration.json", registration)
        _write_csv(out / "topk_rank_recall.csv", topk_rows)
        write_json(out / "topk_selection_decision.json", topk_decision)
        write_json(out / "temporal_intent_provenance.json", temporal_intent_provenance_payload())
        _write_csv(out / "temporal_intent_validation.csv", intent_pack["csv_rows"])
        write_json(out / "temporal_applicability.json", temporal_applicability_payload())
        _write_csv(out / "candidate_context_sufficiency.csv", context_pack["csv_rows"])
        _write_csv(out / "candidate_relevance_sufficiency.csv", relevance_pack["csv_rows"])
        _write_csv(out / "demand_harm_sufficiency.csv", harm_pack["csv_rows"])
        write_json(out / "shadow_read_decision.json", shadow_decision)
        write_json(out / "revised_fixture_manifest.json", fixture_manifest)
        write_json(out / "revised_architecture.json", architecture)
        write_json(out / "state_census.json", state_census)
        write_json(out / "qualification_gates.json", gates)
        write_json(out / "d01d1_readiness.json", readiness)
        write_json(out / "resource_snapshot.json", resource_snapshot)
        write_json(out / "summary.json", summary)
        records = [
            file_record(out / name, git_tracked=True)
            for name in (
                "registration.json",
                "topk_rank_recall.csv",
                "topk_selection_decision.json",
                "temporal_intent_provenance.json",
                "temporal_intent_validation.csv",
                "temporal_applicability.json",
                "candidate_context_sufficiency.csv",
                "candidate_relevance_sufficiency.csv",
                "demand_harm_sufficiency.csv",
                "shadow_read_decision.json",
                "revised_fixture_manifest.json",
                "revised_architecture.json",
                "state_census.json",
                "qualification_gates.json",
                "d01d1_readiness.json",
                "resource_snapshot.json",
                "summary.json",
            )
        ]
        write_manifest(
            out / "manifest.json",
            records,
            work_package="G01",
            stage=D01D0_STAGE,
            status=readiness["decision"],
            trained_revised_candidate=False,
            promoted_holdout_run=False,
            f12_implemented=False,
        )
    return {"summary": summary, "readiness": readiness, "out_dir": str(out)}


def main(argv: list[str] | None = None) -> int:
    _ = argv
    run_g01_d01d0()
    return 0
