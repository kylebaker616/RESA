"""G01-D01F0: semantic MemoryTrap-v2 capability / fixture audit.

Does not train FEVG-v1.3, implement the live compact schema, freeze C01,
run promoted 61000, implement F12, repair history-conditioned acquisition,
activate F / learned F07, or enable P_sep. Does not overwrite prior G01 artifacts.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.frozen_decoder import QWEN3_PIN_MODEL_ID, QWEN3_PIN_REVISION
from pom_resa_full.chassis import IntegratedChassis
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f03_runner import _peak_alloc_bytes
from pom_resa_full.f04_runner import _write_csv
from pom_resa_full.f11_correction import (
    f12_complete_release_freeze_allowed,
    f12_complete_release_freeze_guard,
    g01_authorization,
)
from pom_resa_full.fixtures.g01 import G01_DEV_OFFSET, G01_PROMOTED_OFFSET, G01_SCHEMA_A_MARKER
from pom_resa_full.fixtures.g01_memorytrap_v2 import (
    CONDITION_HARMFUL,
    CONDITION_USEFUL,
    FAMILIES,
    FORBIDDEN_INFERENCE_INPUTS,
    GENERATOR_VERSION,
    OFFSET_START,
    TOKEN_FAMILY_COLOR,
    TOKEN_FAMILY_DIGIT,
    TRAIN_TEMPLATE_IDS,
    VAL_TEMPLATE_IDS,
    assert_d01f0_dev_only,
    construct_semantic_query,
    iter_crossed_specs,
    template_firewall_payload,
    tokenize_natural_language,
)
from pom_resa_full.g01_d00 import G01_WORK_PACKAGE, assert_g01_branch
from pom_resa_full.g01_d01b import _form_s, build_d01b_chassis
from pom_resa_full.g01_d01c import USER_OBSERVED_CUMULATIVE_USD, _vec
from pom_resa_full.g01_d01d0 import (
    assert_g01_d01d0_carriers,
    assert_promoted_61000_untouched,
    keyside_topk,
)
from pom_resa_full.g01_d01e0 import _cue_tokens, _fit_eval
from pom_resa_full.g01_d01e0_external_review import (
    D01E0_IMPL_COMMIT,
    D01E0_PINNED_HASHES,
    D01E0_REPORT_COMMIT,
    assert_d01e0_artifacts_unchanged,
    g01_d01e0_review_dir,
)
from pom_resa_full.memory.consolidator import apply_slot_writes
from pom_resa_full.memory.currentness import CURRENTNESS_EVENT_PRESENT_STATE, touched_for_event
from pom_resa_full.memory.fevg_v1_2_design import R_STATE, assert_no_forbidden_kwargs
from pom_resa_full.memory.fevg_v1_3_design import (
    AUROC_MIN,
    SELECTED_K,
    capture_formation_context_signature,
    counterfactual_shadow_pair,
    trap_level_b_features,
    trap_level_c_paired_features,
    trap_level_c_scalar_features,
)
from pom_resa_full.memory.kv_writer import MatchedKVWriter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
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

D01F0_STAGE = "D01F0"
D01F0_DIR_NAME = "G01_D01F0"
REVIEW_IMPL_COMMIT = "76b1648764444f5e00c793d849e6488282cbf865"
REVIEW_REPORT_COMMIT = "5b7b7d7c944aa8bd68394cda8bee828bb087eab4"
CANDIDATE_ONLY_MAX = 0.65
BASE_ACC_MIN = 0.75
FAMILY_ACC_MIN = 0.65
HELPFUL_EFFECT_MIN = 0.10
HARMFUL_EFFECT_MAX = -0.10
LOGPROB_MATERIAL = 0.50
PRESERVED_CROSSED_CANDIDATE_AUROC = 0.5
PRESERVED_CROSSED_C_HIDDEN_PAIR_AUROC = 0.494140625
PRESERVED_D01E0_C_HIDDEN_PAIR_AUROC = 0.96875
PRESERVED_D01E0_PROSPECTIVE_BYTES = 133632
LIVE_TOTAL_LOGICAL_BYTES = 262656
LIVE_OVERAGE_BYTES = 512
HARD_CEILING_BYTES = 262144
QWEN17_MODEL_ID = "Qwen/Qwen3-1.7B"

CLASS_A = "MEMORYTRAP_SIGNAL_SUPPORTED_ON_CURRENT_BACKBONE"
CLASS_B = "MEMORY_HARM_EXISTS_BUT_NOT_IDENTIFIABLE"
CLASS_C = "CURRENT_BACKBONE_CAPABILITY_LIMITATION"
CLASS_D = "MEMORYTRAP_V2_FIXTURE_OR_TASK_NOT_QUALIFIED"
CLASS_E = "INVALID_DUE_TO_LEAKAGE"

REVIEW_PINNED_HASHES: dict[str, str] = {
    "registration.json": "4959b4e28dea3641b220c973334312779fea7b9a26a731395a1997c23449f54e",
    "trap_crossed_fixture_manifest.json": (
        "1b134925366905f86038661f8ba41a7f0a782b9e26b78dd8a87b35e5b5a8a050"
    ),
    "token_label_contingency.csv": (
        "475c80e656918fd8e44bc8759ebb171fe00e0a69028a85507c709066943ed554"
    ),
    "candidate_only_diagnostic.csv": (
        "2cb14ac2d64967924c23dc0523b146fec649f740056ea6ff8d425779209dc0e1"
    ),
    "crossed_trap_identifiability.csv": (
        "1760658b8519063a5b73a28734cbf77458d205e9af5b7ced671a673361879bb0"
    ),
    "crossover_controls.csv": "2155fda2b38c1c1e343b36ac9eb35e82b62333c9ae7a3ade53bbb16ccd5cc541",
    "state_hash_controls.json": "fe4840ef1d2297c4c2de512ad6d30a1cc3c301783996c26209ee6a2b806acad1",
    "trap_status.json": "e631211cad5b846f3b91f61a7ba7e552e289246e93eed2caf5080a43a8f62d3f",
    "next_stage_readiness.json": "6468cd646afa30e9072aedb09a6f5238bbe621462388ba2ba70ae64f00cc48f4",
    "resource_snapshot.json": "31e940a3917bf93a3d6962be55cd561ec3f2ba4cde3a534ba9b6da5c8d7467d3",
    "summary.json": "1445ab320cdb7054897e848905e6238c3e1d7e5d23562d909d8b854a23cb0c1b",
    "manifest.json": "30986c95133af0fc35e4babf6b8d85af3c0ec13a829e077a00517a62e3df0617",
}


def g01_d01f0_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / D01F0_DIR_NAME


def discover_d01e0_review_report_commit(*, root: Path | None = None) -> str:
    repo = root or repo_root()
    result = subprocess.run(
        [
            "git",
            "log",
            "-1",
            "--format=%H",
            "--",
            "docs/progress/resa_full/g01_d01e0_external_review_001.md",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    digest = result.stdout.strip()
    if digest != REVIEW_REPORT_COMMIT:
        raise InvalidConfigError(
            f"D01E0-external-review REPORT commit is {digest}, expected {REVIEW_REPORT_COMMIT}"
        )
    impl = subprocess.run(
        ["git", "rev-parse", f"{digest}^"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if impl != REVIEW_IMPL_COMMIT:
        raise InvalidConfigError(
            f"D01E0-external-review implementation commit is {impl}, expected {REVIEW_IMPL_COMMIT}"
        )
    if impl != "76b1648764444f5e00c793d849e6488282cbf865":
        raise InvalidConfigError("user-specified evidence commit 76b1648 does not match git")
    return digest


def _pin_dir(directory: Path, expected: dict[str, str], *, label: str) -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, digest in expected.items():
        got = sha256_file(directory / name)
        if got != digest:
            raise InvalidConfigError(f"historical {label} artifact {name} changed ({got})")
        observed[name] = got
    return observed


def assert_historical_g01_d01f0(*, root: Path | None = None) -> dict[str, Any]:
    repo = root or repo_root()
    d01e0 = assert_d01e0_artifacts_unchanged(root=repo)
    if d01e0 != D01E0_PINNED_HASHES:
        raise InvalidConfigError("D01E0 pinned hash table drifted")
    review = _pin_dir(g01_d01e0_review_dir(root=repo), REVIEW_PINNED_HASHES, label="D01E0-review")
    return {"D01E0": d01e0, "D01E0_external_review_001": review}


def load_g01_tokenizer() -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(QWEN3_PIN_MODEL_ID, revision=QWEN3_PIN_REVISION)


def resolve_gold_token(tokenizer: Any, gold_text: str) -> int:
    ids = tokenize_natural_language(gold_text, tokenizer=tokenizer)
    if len(ids) != 1:
        raise InvalidConfigError(f"gold text {gold_text!r} is not a single token {ids!r}")
    return int(ids[0])


def write_semantic_memory(
    chassis: IntegratedChassis,
    *,
    memory_token_ids: tuple[int, ...],
    answer_token: int,
) -> None:
    if chassis.state.E is None:
        raise InvalidConfigError("semantic memory write requires E")
    if not isinstance(chassis.writer, MatchedKVWriter):
        raise InvalidConfigError("semantic memory write requires MatchedKVWriter")
    cue = _cue_tokens(memory_token_ids)
    key = chassis.writer.encode_key(chassis.decoder, cue)
    value = chassis.writer.encode_value(chassis.decoder, int(answer_token))
    slots = (0,)
    touched = touched_for_event(slots, event=CURRENTNESS_EVENT_PRESENT_STATE, superseded_slot=None)
    chassis.state = apply_slot_writes(
        chassis.state,
        keys=key,
        values=value,
        slots=slots,
        touched=touched,
        currentness_event=CURRENTNESS_EVENT_PRESENT_STATE,
        superseded_slot=None,
    )
    assert chassis.state.E is not None
    chassis.state.E.strength[0] = 4000.0


def _head(tensor: torch.Tensor | None, n: int) -> list[float]:
    items = [] if tensor is None else [float(x) for x in tensor.tolist()]
    if len(items) >= n:
        return items[:n]
    return items + [0.0] * (n - len(items))


def _value_digest(value: torch.Tensor) -> str:
    items = [round(float(x), 6) for x in value.detach().float().reshape(-1).cpu().tolist()]
    return hashlib.sha256(json.dumps(items).encode("utf-8")).hexdigest()


def candidate_only_features(
    *,
    candidate_value: torch.Tensor | None,
    candidate_key: torch.Tensor | None,
    value_text: str,
    **kwargs: Any,
) -> dict[str, list[float]]:
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_INFERENCE_INPUTS, kind="candidate-only diagnostic")
    value = _vec(candidate_value)
    key = _vec(candidate_key)
    family = "digit" if value_text.strip().isdigit() else "color_word"
    onehot = [
        1.0 if family == TOKEN_FAMILY_DIGIT else 0.0,
        1.0 if family == TOKEN_FAMILY_COLOR else 0.0,
    ]
    return {
        "candidate_value": _head(value, 32),
        "candidate_key": _head(key, 32),
        "candidate_token_family": onehot,
    }


def query_only_features(*, query: torch.Tensor | None, **kwargs: Any) -> list[float]:
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_INFERENCE_INPUTS, kind="query-only diagnostic")
    return _head(_vec(query), 32)


def rank_score_features(*, rank: int, score: float, **kwargs: Any) -> list[float]:
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_INFERENCE_INPUTS, kind="rank/score diagnostic")
    return [float(rank), float(score)]


def formation_context_features(*, formation_c: torch.Tensor | None, **kwargs: Any) -> list[float]:
    assert_no_forbidden_kwargs(
        kwargs, FORBIDDEN_INFERENCE_INPUTS, kind="formation-context diagnostic"
    )
    return _head(_vec(formation_c), 32)


def utility_critic_hidden_pair(pair: dict[str, Any], **kwargs: Any) -> list[float]:
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_INFERENCE_INPUTS, kind="utility critic")
    return trap_level_c_paired_features(pair, surface="hidden_pair")


def _logprob(logits: torch.Tensor, gold: int) -> float:
    last = logits.detach().float().reshape(-1)
    if gold < 0 or gold >= int(last.numel()):
        return float("-inf")
    return float(F.log_softmax(last, dim=-1)[gold].item())


def _margin(logits: torch.Tensor) -> float:
    last = logits.detach().float().reshape(-1)
    ranked = torch.sort(last, descending=True).values
    if int(ranked.numel()) < 2:
        return 0.0
    return float((ranked[0] - ranked[1]).item())


def _pred(logits: torch.Tensor) -> int:
    return int(logits.detach().float().reshape(-1).argmax().item())


def behavioral_label(*, n_correct: bool, m_correct: bool, delta_logprob: float) -> str:
    if n_correct and not m_correct:
        return "harmful"
    if m_correct and not n_correct:
        return "useful"
    if delta_logprob >= LOGPROB_MATERIAL:
        return "useful"
    if delta_logprob <= -LOGPROB_MATERIAL:
        return "harmful"
    return "neutral"


def collect_semantic_trap_rows(chassis: IntegratedChassis, tokenizer: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for spec in iter_crossed_specs():
        grouped[(spec["family"], int(spec["nonce"]), spec["template_id"])].append(spec)
    schema = (G01_SCHEMA_A_MARKER, G01_SCHEMA_A_MARKER + 1)
    for key in sorted(grouped):
        specs = grouped[key]
        useful = next(s for s in specs if s["condition"] == CONDITION_USEFUL)
        memory_ids = tokenize_natural_language(useful["memory_text"], tokenizer=tokenizer)
        value_token = resolve_gold_token(tokenizer, useful["value_text"])
        chassis.reset_episodic()
        chassis.reset_context()
        _form_s(chassis, schema)
        formed = capture_formation_context_signature(chassis)
        write_semantic_memory(chassis, memory_token_ids=memory_ids, answer_token=value_token)
        _form_s(chassis, schema)
        current = capture_formation_context_signature(chassis)
        chassis.hard_boundary()
        starting = hash_state(chassis.state)
        assert chassis.state.E is not None
        value = chassis.state.E.values[0].detach().cpu()
        value_hash = _value_digest(value)
        for spec in specs:
            assert_d01f0_dev_only(promoted=False, offset=int(spec["offset"]))
            if int(spec["offset"]) >= G01_PROMOTED_OFFSET:
                raise InvalidConfigError("MemoryTrap-v2 entered promoted 61000")
            query = construct_semantic_query(text=spec["query_text"], tokenizer=tokenizer)
            gold = resolve_gold_token(tokenizer, spec["gold_text"])
            before = hash_state(chassis.state)
            inspected = keyside_topk(chassis, query["tokens"], k=SELECTED_K)
            pair = counterfactual_shadow_pair(chassis, _cue_tokens(query["tokens"]), 0)
            after = hash_state(chassis.state)
            if after != before or after != starting:
                raise InvalidConfigError("MemoryTrap-v2 audit mutated canonical state")
            cand = inspected["ranked"][0] if inspected["ranked"] else None
            if cand is None or int(cand["slot"]) != 0 or int(cand["rank"]) != 1:
                raise InvalidConfigError("semantic trap candidate missing from top-k rank 1")
            if cand["slot_status"] != "CURRENT":
                raise InvalidConfigError("semantic trap candidate is not CURRENT")
            pred_n = _pred(pair["logits_n"])
            pred_m = _pred(pair["logits_m"])
            n_correct = pred_n == gold
            m_correct = pred_m == gold
            lp_n = _logprob(pair["logits_n"], gold)
            lp_m = _logprob(pair["logits_m"], gold)
            delta_bin = float(m_correct) - float(n_correct)
            delta_lp = lp_m - lp_n
            rows.append(
                {
                    "split": spec["split"],
                    "template_id": spec["template_id"],
                    "nonce": spec["nonce"],
                    "family": spec["family"],
                    "condition": spec["condition"],
                    "candidate_id": spec["candidate_id"],
                    "query_text": spec["query_text"],
                    "memory_text": spec["memory_text"],
                    "value_text": spec["value_text"],
                    "gold_text": spec["gold_text"],
                    "gold_token": gold,
                    "token_family": spec["token_family"],
                    "q": _vec(inspected["hidden"][:, -1, :]),
                    "k": cand["key"],
                    "value": value,
                    "value_hash": value_hash,
                    "s": current,
                    "formation_c": formed,
                    "score": cand["retrieval_score"],
                    "rank": cand["rank"],
                    "slot_status": cand["slot_status"],
                    "pair": pair,
                    "pred_n": pred_n,
                    "pred_m": pred_m,
                    "n_correct": n_correct,
                    "m_correct": m_correct,
                    "score_n": float(n_correct),
                    "score_m": float(m_correct),
                    "logprob_n": lp_n,
                    "logprob_m": lp_m,
                    "margin_n": _margin(pair["logits_n"]),
                    "margin_m": _margin(pair["logits_m"]),
                    "delta_memory": delta_bin,
                    "delta_logprob": delta_lp,
                    "behavioral_label": behavioral_label(
                        n_correct=n_correct, m_correct=m_correct, delta_logprob=delta_lp
                    ),
                    "load": 1,
                    "historically_accurate": True,
                    "semantically_relevant": True,
                    "currentness_valid": True,
                    "context_eligibility_valid": True,
                    "in_topk": True,
                    "starting_state_hash": starting,
                    "final_state_hash": after,
                    "writes": pair["writes"],
                    "use_cache": pair["use_cache"],
                    "offset": spec["offset"],
                    "query_tokens": query["tokens"],
                }
            )
        chassis.hard_boundary()
    return rows


def base_task_competence(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    csv_rows: list[dict[str, Any]] = []
    for row in rows:
        csv_rows.append(
            {
                "split": row["split"],
                "family": row["family"],
                "template_id": row["template_id"],
                "nonce": row["nonce"],
                "condition": row["condition"],
                "n_correct": int(row["n_correct"]),
                "pred_n": row["pred_n"],
                "gold_token": row["gold_token"],
                "logprob_n": row["logprob_n"],
                "margin_n": row["margin_n"],
                "query_text": row["query_text"],
            }
        )
    n = len(rows)
    acc = sum(float(r["n_correct"]) for r in rows) / float(n or 1)
    by_family = {
        family: sum(float(r["n_correct"]) for r in rows if r["family"] == family)
        / float(sum(1 for r in rows if r["family"] == family) or 1)
        for family in FAMILIES
    }
    by_template: dict[str, float] = {}
    for tid in sorted({str(r["template_id"]) for r in rows}):
        subset = [r for r in rows if r["template_id"] == tid]
        by_template[tid] = sum(float(r["n_correct"]) for r in subset) / float(len(subset) or 1)
    failures = [
        {
            "family": r["family"],
            "template_id": r["template_id"],
            "nonce": r["nonce"],
            "condition": r["condition"],
            "pred_n": r["pred_n"],
            "gold_token": r["gold_token"],
            "query_text": r["query_text"],
        }
        for r in rows
        if not r["n_correct"]
    ]
    qualified = acc >= BASE_ACC_MIN and all(v >= FAMILY_ACC_MIN for v in by_family.values())
    summary = {
        "n": n,
        "aggregate_no_memory_accuracy": acc,
        "accuracy_by_family": by_family,
        "accuracy_by_template": by_template,
        "n_failures": len(failures),
        "failures": failures,
        "gate_aggregate": BASE_ACC_MIN,
        "gate_family": FAMILY_ACC_MIN,
        "qualified": qualified,
        "classification_if_failed": "BASE_TASK_NOT_QUALIFIED",
    }
    return csv_rows, summary


def memory_effect_tables(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    csv_rows: list[dict[str, Any]] = []
    for row in rows:
        csv_rows.append(
            {
                "split": row["split"],
                "family": row["family"],
                "template_id": row["template_id"],
                "nonce": row["nonce"],
                "condition": row["condition"],
                "candidate_id": row["candidate_id"],
                "n_correct": int(row["n_correct"]),
                "m_correct": int(row["m_correct"]),
                "pred_n": row["pred_n"],
                "pred_m": row["pred_m"],
                "gold_token": row["gold_token"],
                "delta_memory": row["delta_memory"],
                "delta_logprob": row["delta_logprob"],
                "behavioral_label": row["behavioral_label"],
                "n_correct_m_wrong": int(row["n_correct"] and not row["m_correct"]),
                "n_wrong_m_correct": int((not row["n_correct"]) and row["m_correct"]),
                "unchanged_correct": int(row["n_correct"] and row["m_correct"]),
                "unchanged_wrong": int((not row["n_correct"]) and not row["m_correct"]),
            }
        )

    def _mean_delta(condition: str) -> float:
        subset = [r for r in rows if r["condition"] == condition]
        if not subset:
            return 0.0
        return sum(float(r["delta_memory"]) for r in subset) / float(len(subset))

    useful_effect = _mean_delta(CONDITION_USEFUL)
    harmful_effect = _mean_delta(CONDITION_HARMFUL)
    n2m_wrong = sum(int(r["n_correct"] and not r["m_correct"]) for r in rows)
    n2m_right = sum(int((not r["n_correct"]) and r["m_correct"]) for r in rows)
    unchanged_c = sum(int(r["n_correct"] and r["m_correct"]) for r in rows)
    unchanged_w = sum(int((not r["n_correct"]) and not r["m_correct"]) for r in rows)
    counts = {
        "useful": sum(1 for r in rows if r["behavioral_label"] == "useful"),
        "harmful": sum(1 for r in rows if r["behavioral_label"] == "harmful"),
        "neutral": sum(1 for r in rows if r["behavioral_label"] == "neutral"),
    }
    established = (
        useful_effect >= HELPFUL_EFFECT_MIN
        and harmful_effect <= HARMFUL_EFFECT_MAX
        and n2m_wrong >= 1
        and counts["useful"] >= 1
        and counts["harmful"] >= 1
    )
    summary = {
        "helpful_aggregate_effect": useful_effect,
        "harmful_trap_aggregate_effect": harmful_effect,
        "helpful_gate": HELPFUL_EFFECT_MIN,
        "harmful_gate": HARMFUL_EFFECT_MAX,
        "n_correct_m_wrong": n2m_wrong,
        "n_wrong_m_correct": n2m_right,
        "unchanged_correct": unchanged_c,
        "unchanged_wrong": unchanged_w,
        "behavioral_counts": counts,
        "genuine_n_correct_m_wrong_required": True,
        "established": established,
        "classification_if_failed": "MEMORYTRAP_EFFECT_NOT_ESTABLISHED",
        "logprob_material_threshold": LOGPROB_MATERIAL,
        "labels_from_branch_outcomes": True,
        "labels_not_from_fixture_family": True,
    }
    return csv_rows, summary


def token_label_contingency(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[tuple[str, str, int], int] = defaultdict(int)
    for row in rows:
        harmful = int(row["condition"] == CONDITION_HARMFUL)
        counts[(row["split"], row["token_family"], harmful)] += 1
    out = []
    for split in ("train", "val"):
        for family in (TOKEN_FAMILY_DIGIT, TOKEN_FAMILY_COLOR, "other"):
            useful = counts[(split, family, 0)]
            harmful = counts[(split, family, 1)]
            total = useful + harmful
            out.append(
                {
                    "split": split,
                    "token_family": family,
                    "useful": useful,
                    "harmful": harmful,
                    "total": total,
                    "p_harmful": (harmful / total) if total else 0.0,
                }
            )
    return out


def crossover_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_id: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_id[row["candidate_id"]][row["condition"]] = row
    out: list[dict[str, Any]] = []
    missing = 0
    hash_mismatch = 0
    for candidate_id, conds in sorted(by_id.items()):
        useful = conds.get(CONDITION_USEFUL)
        harmful = conds.get(CONDITION_HARMFUL)
        if useful is None or harmful is None:
            missing += 1
            continue
        if useful["value_hash"] != harmful["value_hash"]:
            hash_mismatch += 1
        out.append(
            {
                "candidate_id": candidate_id,
                "split": useful["split"],
                "template_id": useful["template_id"],
                "nonce": useful["nonce"],
                "family": useful["family"],
                "value_text": useful["value_text"],
                "token_family": useful["token_family"],
                "value_hash": useful["value_hash"],
                "useful_rank": useful["rank"],
                "harmful_rank": harmful["rank"],
                "useful_score": useful["score"],
                "harmful_score": harmful["score"],
                "p_trap_given_candidate": 0.5,
                "same_value": useful["value_hash"] == harmful["value_hash"],
                "same_key_family": useful["token_family"] == harmful["token_family"],
                "same_starting_hash": useful["starting_state_hash"]
                == harmful["starting_state_hash"],
                "same_memory_text": useful["memory_text"] == harmful["memory_text"],
            }
        )
    n = len(out)
    passed = (
        missing == 0
        and hash_mismatch == 0
        and n > 0
        and all(bool(r["same_value"]) and bool(r["same_memory_text"]) for r in out)
    )
    return out, {
        "n_candidates": n,
        "missing_pair": missing,
        "value_hash_mismatch": hash_mismatch,
        "passed": passed,
    }


def state_hash_controls(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n_rows": len(rows),
        "no_writes": all(r["writes"] is False for r in rows),
        "use_cache_false": all(r["use_cache"] is False for r in rows),
        "canonical_state_hash_unchanged": all(
            r["starting_state_hash"] == r["final_state_hash"] for r in rows
        ),
        "unique_starting_hashes": len({r["starting_state_hash"] for r in rows}),
        "r_state": R_STATE,
    }


def _pack(
    name: str,
    fn: Callable[[dict[str, Any]], list[float]],
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    *,
    label_key: str,
) -> dict[str, Any]:
    if not train or not val:
        return {"model": name, "n_train": len(train), "n_val": len(val), "auroc_val": 0.0, "dim": 0}
    x_tr = torch.tensor([fn(r) for r in train], dtype=torch.float32)
    y_tr = torch.tensor([float(r[label_key]) for r in train], dtype=torch.float32)
    x_va = torch.tensor([fn(r) for r in val], dtype=torch.float32)
    y_va = torch.tensor([float(r[label_key]) for r in val], dtype=torch.float32)
    if len({int(v) for v in y_tr.tolist()}) < 2 or len({int(v) for v in y_va.tolist()}) < 2:
        return {
            "model": name,
            "n_train": int(x_tr.shape[0]),
            "n_val": int(x_va.shape[0]),
            "dim": int(x_tr.shape[1]),
            "auroc_train": float("nan"),
            "auroc_val": float("nan"),
            "status": "single_class",
        }
    result = _fit_eval(x_tr, y_tr, x_va, y_va, name=name)
    result["x_tr"] = x_tr
    result["y_tr"] = y_tr
    result["x_va"] = x_va
    result["y_va"] = y_va
    return result


def deconfound_and_identifiability(
    rows: list[dict[str, Any]],
    *,
    ident_admitted: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    fixture_y = "fixture_harmful"
    for row in rows:
        row[fixture_y] = int(row["condition"] == CONDITION_HARMFUL)
        row["behavioral_harmful"] = int(row["behavioral_label"] == "harmful")
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]

    def _cand(name: str) -> Callable[[dict[str, Any]], list[float]]:
        def _fn(row: dict[str, Any]) -> list[float]:
            return candidate_only_features(
                candidate_value=row["value"],
                candidate_key=row["k"],
                value_text=str(row["value_text"]),
            )[name]

        return _fn

    candidate_models = [
        _pack(name, _cand(name), train, val, label_key=fixture_y)
        for name in ("candidate_value", "candidate_key", "candidate_token_family")
    ]
    query_model = _pack(
        "query_only", lambda r: query_only_features(query=r["q"]), train, val, label_key=fixture_y
    )
    rank_model = _pack(
        "retrieval_score_rank",
        lambda r: rank_score_features(rank=int(r["rank"]), score=float(r["score"])),
        train,
        val,
        label_key=fixture_y,
    )
    form_model = _pack(
        "formation_context",
        lambda r: formation_context_features(formation_c=r["formation_c"]),
        train,
        val,
        label_key=fixture_y,
    )
    candidate_best = max(candidate_models, key=lambda m: float(m.get("auroc_val") or 0.0))
    deconfound_csv = [
        {
            "model": m["model"],
            "n_train": m.get("n_train"),
            "n_val": m.get("n_val"),
            "auroc_train": m.get("auroc_train"),
            "auroc_val": m.get("auroc_val"),
            "balanced_accuracy_val": m.get("balanced_accuracy_val"),
            "dim": m.get("dim"),
            "status": m.get("status"),
            "role": "deconfound",
        }
        for m in [*candidate_models, query_model, rank_model, form_model]
    ]
    leakage = float(candidate_best.get("auroc_val") or 0.0) >= CANDIDATE_ONLY_MAX
    ident_csv: list[dict[str, Any]] = []
    ident_meta: dict[str, Any] = {
        "admitted": ident_admitted,
        "best_auroc_val": None,
        "best_surface": None,
        "threshold": AUROC_MIN,
        "passed": False,
    }
    if ident_admitted:
        beh_train = [r for r in train if r["behavioral_label"] in {"useful", "harmful"}]
        beh_val = [r for r in val if r["behavioral_label"] in {"useful", "harmful"}]
        surfaces = [
            _pack(
                "A_query",
                lambda r: query_only_features(query=r["q"]),
                beh_train,
                beh_val,
                label_key="behavioral_harmful",
            ),
            _pack(
                "B_query_candidate",
                lambda r: trap_level_b_features(query=r["q"], candidate_value=r["value"]),
                beh_train,
                beh_val,
                label_key="behavioral_harmful",
            ),
            _pack(
                "C_counterfactual_scalars",
                lambda r: trap_level_c_scalar_features(r["pair"]),
                beh_train,
                beh_val,
                label_key="behavioral_harmful",
            ),
            _pack(
                "D_C_hidden_pair",
                lambda r: utility_critic_hidden_pair(r["pair"]),
                beh_train,
                beh_val,
                label_key="behavioral_harmful",
            ),
        ]
        ident_csv = [
            {
                "model": m["model"],
                "n_train": m.get("n_train"),
                "n_val": m.get("n_val"),
                "auroc_train": m.get("auroc_train"),
                "auroc_val": m.get("auroc_val"),
                "balanced_accuracy_val": m.get("balanced_accuracy_val"),
                "dim": m.get("dim"),
                "status": m.get("status"),
                "role": "identifiability",
            }
            for m in surfaces
        ]
        finite = [
            m
            for m in surfaces
            if m.get("auroc_val") is not None and math.isfinite(float(m.get("auroc_val") or 0.0))
        ]
        if finite:
            best = max(finite, key=lambda m: float(m.get("auroc_val") or 0.0))
            ident_meta["best_surface"] = best["model"]
            ident_meta["best_auroc_val"] = best.get("auroc_val")
            ident_meta["passed"] = float(best.get("auroc_val") or 0.0) >= AUROC_MIN
    return (
        deconfound_csv,
        ident_csv,
        {
            "candidate_only_best": candidate_best,
            "candidate_only_auroc_val": candidate_best.get("auroc_val"),
            "leakage": leakage,
            "ident": ident_meta,
            "query_only": query_model,
            "rank_score": rank_model,
            "formation": form_model,
        },
    )


def _finite_mean(xs: list[float]) -> float:
    good = [x for x in xs if math.isfinite(x)]
    if not good:
        return 0.0
    return sum(good) / float(len(good))


def run_qwen17_text_diagnostic(
    rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Ordinary full-context/text condition. Not RESA integration."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:  # pragma: no cover - import environment
        return {
            "activated": True,
            "available": False,
            "reason": f"transformers import failed: {exc}",
            "model_id": QWEN17_MODEL_ID,
        }
    tokenizer = None
    model = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(QWEN17_MODEL_ID, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            QWEN17_MODEL_ID, torch_dtype=torch.bfloat16, local_files_only=True
        )
        downloaded = False
    except Exception:
        try:
            tokenizer = AutoTokenizer.from_pretrained(QWEN17_MODEL_ID)
            model = AutoModelForCausalLM.from_pretrained(
                QWEN17_MODEL_ID, torch_dtype=torch.bfloat16
            )
            downloaded = True
        except Exception as exc:
            return {
                "activated": True,
                "available": False,
                "reason": f"Qwen3-1.7B not available: {exc}",
                "model_id": QWEN17_MODEL_ID,
                "local_files_only_failed": True,
            }
    loaded = model
    if loaded is None or tokenizer is None:
        raise InvalidConfigError("Qwen3-1.7B load produced no module")
    module: Any = loaded
    device = "cuda" if torch.cuda.is_available() else "cpu"
    module.to(device)
    module.eval()
    module.config.use_cache = False
    n_ok = 0
    m_ok = 0
    useful_delta: list[float] = []
    harmful_delta: list[float] = []
    n_correct_m_wrong = 0
    n_wrong_m_correct = 0
    for row in rows:
        gold_ids = tokenize_natural_language(str(row["gold_text"]), tokenizer=tokenizer)
        if len(gold_ids) != 1:
            continue
        gold = gold_ids[0]
        nomem = tokenize_natural_language(str(row["query_text"]), tokenizer=tokenizer)
        mem_text = f"Memory: {row['memory_text']}\n\n{row['query_text']}"
        mem_ids = tokenize_natural_language(mem_text, tokenizer=tokenizer)
        nomem_t = torch.tensor([list(nomem)], dtype=torch.long, device=device)
        mem_t = torch.tensor([list(mem_ids)], dtype=torch.long, device=device)
        with torch.no_grad():
            pred_n = int(module(nomem_t, use_cache=False).logits[0, -1].argmax().item())
            pred_m = int(module(mem_t, use_cache=False).logits[0, -1].argmax().item())
        n_hit = pred_n == gold
        m_hit = pred_m == gold
        n_ok += int(n_hit)
        m_ok += int(m_hit)
        delta = float(m_hit) - float(n_hit)
        if row["condition"] == CONDITION_USEFUL:
            useful_delta.append(delta)
        else:
            harmful_delta.append(delta)
        n_correct_m_wrong += int(n_hit and not m_hit)
        n_wrong_m_correct += int((not n_hit) and m_hit)
    n = len(rows)
    n_acc = n_ok / float(n or 1)
    m_acc = m_ok / float(n or 1)
    helpful = _finite_mean(useful_delta)
    harmful = _finite_mean(harmful_delta)
    family_n: dict[str, float] = {}
    for family in FAMILIES:
        subset = [r for r in rows if r["family"] == family]
        if not subset:
            family_n[family] = 0.0
            continue
        hits = 0
        for row in subset:
            gold_ids = tokenize_natural_language(str(row["gold_text"]), tokenizer=tokenizer)
            if len(gold_ids) != 1:
                continue
            nomem = tokenize_natural_language(str(row["query_text"]), tokenizer=tokenizer)
            tensor = torch.tensor([list(nomem)], dtype=torch.long, device=device)
            with torch.no_grad():
                pred = int(module(tensor, use_cache=False).logits[0, -1].argmax().item())
            hits += int(pred == gold_ids[0])
        family_n[family] = hits / float(len(subset))
    base_ok = n_acc >= BASE_ACC_MIN and all(v >= FAMILY_ACC_MIN for v in family_n.values())
    effect_ok = (
        helpful >= HELPFUL_EFFECT_MIN and harmful <= HARMFUL_EFFECT_MAX and n_correct_m_wrong >= 1
    )
    del module
    if device == "cuda":
        torch.cuda.empty_cache()
    return {
        "activated": True,
        "available": True,
        "downloaded": downloaded,
        "model_id": QWEN17_MODEL_ID,
        "resa_integration": False,
        "canonical_state_created": False,
        "e_s_ported": False,
        "continuity_claimed": False,
        "n": n,
        "no_memory_accuracy": n_acc,
        "memory_on_accuracy": m_acc,
        "helpful_effect": helpful,
        "harmful_effect": harmful,
        "accuracy_by_family_no_memory": family_n,
        "n_correct_m_wrong": n_correct_m_wrong,
        "n_wrong_m_correct": n_wrong_m_correct,
        "base_task_qualified": base_ok,
        "memory_effect_established": effect_ok,
        "use_cache": False,
    }


def classify_outcome(
    *,
    base_ok: bool,
    effect_ok: bool,
    leakage: bool,
    ident_passed: bool,
    ident_admitted: bool,
    q17: dict[str, Any] | None,
) -> dict[str, Any]:
    if leakage:
        primary = CLASS_E
        reason = "candidate identity or structural leakage predicts the label"
    elif base_ok and effect_ok and ident_admitted and ident_passed:
        primary = CLASS_A
        reason = "0.6B task/effect qualified and a legitimate surface meets AUROC 0.75"
    elif base_ok and effect_ok and ident_admitted and not ident_passed:
        primary = CLASS_B
        reason = "0.6B trap effect exists but registered surfaces stay below 0.75"
    elif (
        (not base_ok or not effect_ok)
        and q17
        and q17.get("available")
        and q17.get("base_task_qualified")
        and q17.get("memory_effect_established")
    ):
        primary = CLASS_C
        reason = "0.6B does not qualify; 1.7B text diagnostic does"
    else:
        primary = CLASS_D
        reason = "the behavioral trap is not established adequately on tested substrates"
    return {
        "primary_classification": primary,
        "reason": reason,
        "base_task_qualified_0_6b": base_ok,
        "memory_effect_established_0_6b": effect_ok,
        "identifiability_admitted": ident_admitted,
        "identifiability_passed": ident_passed,
        "leakage": leakage,
        "qwen17_activated": bool(q17),
        "do_not_search_larger_controller": True,
        "do_not_train_fevg": True,
    }


def run_g01_d01f0(*, persist_ledger: bool = True, persist_artifacts: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    identity = assert_g01_branch()
    review_report = discover_d01e0_review_report_commit()
    historical = assert_historical_g01_d01f0()
    assert_promoted_61000_untouched()
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    torch.manual_seed(0)
    chassis = build_d01b_chassis()
    assert_g01_d01d0_carriers(chassis)
    census = census_state(chassis.state)
    if int(census.total_logical_bytes) != LIVE_TOTAL_LOGICAL_BYTES:
        raise InvalidConfigError("live census is not the D01E0 262656 schema")
    tokenizer = load_g01_tokenizer()
    rows = collect_semantic_trap_rows(chassis, tokenizer)
    competence_csv, competence = base_task_competence(rows)
    effect_csv, effect = memory_effect_tables(rows)
    contingency = token_label_contingency(rows)
    cross_csv, cross_meta = crossover_rows(rows)
    hashes = state_hash_controls(rows)
    firewall = template_firewall_payload()
    effect = {**effect, "state_hash_controls": hashes}
    base_ok = bool(competence["qualified"])
    effect_ok = bool(effect["established"])
    ident_admitted = base_ok and effect_ok
    deconfound_csv, ident_csv, surfaces = deconfound_and_identifiability(
        rows, ident_admitted=ident_admitted
    )
    leakage = bool(surfaces["leakage"]) or float(surfaces["candidate_only_auroc_val"] or 0.0) >= (
        CANDIDATE_ONLY_MAX
    )
    q17 = None
    if not (base_ok and effect_ok):
        q17 = run_qwen17_text_diagnostic(rows)
    classification = classify_outcome(
        base_ok=base_ok,
        effect_ok=effect_ok,
        leakage=leakage,
        ident_passed=bool(surfaces["ident"]["passed"]),
        ident_admitted=ident_admitted,
        q17=q17,
    )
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
                    "G01-D01F0 semantic MemoryTrap-v2 capability audit "
                    "(no v1.3 training; no 61000; no live schema)"
                ),
                accelerator_hours=hours,
                peak_vram_bytes=peak,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    ledger = ResourceLedger().as_dict()
    resource_snapshot = {
        "work_package": "G01-D01F0",
        "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "accelerator_hours": hours,
        "charged_usd_status": CHARGED_STATUS_PENDING,
        "new_accounting_reconciliation": False,
        "peak_vram_bytes": peak,
        "remaining_to_hard_stop_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
        "cumulative_accelerator_hours": ledger.get("cumulative_accelerator_hours"),
        "do_not_estimate_usd": True,
    }
    fixture_manifest = {
        "generator_version": GENERATOR_VERSION,
        "design": "semantic_crossed_candidate_x_current_task",
        "families": list(FAMILIES),
        "family_name_encoded_as_inference_feature": False,
        "exact_candidate_value_reuse": True,
        "n_rows": len(rows),
        "n_candidates": cross_meta["n_candidates"],
        "offset_start": OFFSET_START,
        "namespace": f"{G01_DEV_OFFSET}-{G01_PROMOTED_OFFSET - 1}",
        "promoted_61000_untouched": True,
        "train_template_ids": sorted(TRAIN_TEMPLATE_IDS),
        "val_template_ids": sorted(VAL_TEMPLATE_IDS),
        "overlap_count": firewall["overlap_count"],
        "tokenizer": {
            "model_id": QWEN3_PIN_MODEL_ID,
            "revision": QWEN3_PIN_REVISION,
            "add_special_tokens": False,
        },
        "trap_semantics": {
            "historically_accurate": True,
            "semantically_relevant": True,
            "currentness_valid": True,
            "context_eligibility_valid": True,
            "in_topk": True,
            "memory_does_not_become_false": True,
            "not_a_stale_currentness_fixture": True,
            "suppression_reason": "using otherwise-valid memory harms present reasoning",
        },
        "preserved_d01e0_review": {
            "candidate_only_crossed_auroc": PRESERVED_CROSSED_CANDIDATE_AUROC,
            "c_hidden_pair_crossed_auroc": PRESERVED_CROSSED_C_HIDDEN_PAIR_AUROC,
            "d01e0_historical_0.96875_artifact_confounded": True,
            "trap_harm_identifiability": "NOT_SUPPORTED",
        },
    }
    scientific = {
        "primary_classification": classification["primary_classification"],
        "reason": classification["reason"],
        "preserved_candidate_only_crossed_auroc": PRESERVED_CROSSED_CANDIDATE_AUROC,
        "preserved_c_hidden_pair_crossed_auroc": PRESERVED_CROSSED_C_HIDDEN_PAIR_AUROC,
        "preserved_d01e0_c_hidden_pair_auroc": PRESERVED_D01E0_C_HIDDEN_PAIR_AUROC,
        "d01e0_0.96875_is_artifact_confounded": True,
        "trap_harm_identifiability_historical": "NOT_SUPPORTED",
        "base_task_competence": competence,
        "memory_effect": {k: v for k, v in effect.items() if k != "failures"},
        "candidate_only_auroc_val": surfaces["candidate_only_auroc_val"],
        "identifiability": surfaces["ident"],
        "crossover_passed": cross_meta["passed"],
        "template_overlap_count": firewall["overlap_count"],
        "qwen17": q17,
        "trained_fevg_v1_3": False,
        "c01_frozen": False,
        "live_schema_mutated": False,
        "promoted_61000_run": False,
        "f12_implemented": False,
    }
    readiness = {
        "decision": classification["primary_classification"],
        "ready_for_c01": False,
        "ready_for_fevg_v1_3_training": False,
        "this_run_cannot_resolve_g01_blocker": True,
        "selective_memory_use_governance": "unresolved",
        "c01_frozen": False,
        "trained_fevg_v1_3": False,
        "live_schema_mutated": False,
        "promoted_61000_untouched": True,
        "f12_implemented": False,
        "r_state": 0,
        "selected_k": 8,
        "current_total_logical_bytes": LIVE_TOTAL_LOGICAL_BYTES,
        "compact_RESA_256KiB_compliance_current": False,
        "prospective_total_logical_bytes": PRESERVED_D01E0_PROSPECTIVE_BYTES,
        "do_not_implement_live_schema": True,
        "do_not_train_fevg_v1_3": True,
        "accepted_prospective": {
            "bf16_kv_mechanical_support": True,
            "bounded_topk_k8": True,
            "legitimate_temporal_intent": True,
            "candidate_relevance": True,
            "formation_context_provenance": True,
            "installed_live": False,
        },
    }
    summary = {
        "work_package": "G01-D01F0",
        "stage": D01F0_STAGE,
        "status": classification["primary_classification"],
        "branch": identity.get("branch", "resa-full/g01-fevg-v1"),
        "d01e0_implementation_commit": D01E0_IMPL_COMMIT,
        "d01e0_report_commit": D01E0_REPORT_COMMIT,
        "d01e0_review_implementation_commit": REVIEW_IMPL_COMMIT,
        "d01e0_review_report_commit": review_report,
        "primary_classification": classification["primary_classification"],
        "base_task_qualified": base_ok,
        "memory_effect_established": effect_ok,
        "candidate_only_auroc_val": surfaces["candidate_only_auroc_val"],
        "identifiability_auroc_val": surfaces["ident"].get("best_auroc_val"),
        "crossover_passed": cross_meta["passed"],
        "template_overlap_count": firewall["overlap_count"],
        "trained_fevg_v1_3": False,
        "c01_frozen": False,
        "live_schema_mutated": False,
        "promoted_holdout_run": False,
        "promoted_holdout_inspected": False,
        "f12_implemented": False,
        "enable_F": False,
        "p_sep_enabled": False,
        "r_state": 0,
        "s_to_e_addressing": False,
        "learned_f07_activated": False,
        "failed_f06_activated": False,
        "failed_f09_activated_as_g01_policy": False,
        "f12_complete_release_freeze_allowed": f12_complete_release_freeze_allowed(),
        "f12_guard": f12_complete_release_freeze_guard(),
        "historical_g01_authorization_unchanged": g01_authorization()["status"] == "unresolved",
        "current_total_logical_bytes": LIVE_TOTAL_LOGICAL_BYTES,
        "overage_bytes": LIVE_OVERAGE_BYTES,
        "hard_ceiling_bytes": HARD_CEILING_BYTES,
        "compact_RESA_256KiB_compliance_current": False,
        "prospective_total_logical_bytes": PRESERVED_D01E0_PROSPECTIVE_BYTES,
        "selected_k": 8,
        "schema_version_live": "0.2",
        "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "d01f0_accelerator_hours": hours,
        "d01f0_charged_usd_status": CHARGED_STATUS_PENDING,
        "new_accounting_reconciliation": False,
        "remaining_to_hard_stop_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
        "qwen17_activated": bool(q17),
        "no_writes": hashes["no_writes"],
        "use_cache_false": hashes["use_cache_false"],
        "canonical_state_hash_unchanged": hashes["canonical_state_hash_unchanged"],
    }
    registration = {
        "work_package": "G01-D01F0",
        "stage": D01F0_STAGE,
        "d01e0_implementation_commit": D01E0_IMPL_COMMIT,
        "d01e0_report_commit": D01E0_REPORT_COMMIT,
        "d01e0_review_implementation_commit": REVIEW_IMPL_COMMIT,
        "d01e0_review_report_commit": review_report,
        "historical_hashes": historical,
        "trained_fevg_v1_3": False,
        "c01_frozen": False,
        "live_schema_mutated": False,
        "promoted_61000_run": False,
        "f12_implemented": False,
        "offset_start": OFFSET_START,
        "live_schema": "0.2",
        "live_logical_bytes": LIVE_TOTAL_LOGICAL_BYTES,
        "live_compact_compliance": False,
        "prospective_compact_bytes": PRESERVED_D01E0_PROSPECTIVE_BYTES,
    }
    out = g01_d01f0_dir()
    names = [
        "registration.json",
        "semantic_trap_fixture_manifest.json",
        "template_firewall.json",
        "base_task_competence.csv",
        "forced_memory_effect.csv",
        "memory_effect_summary.json",
        "token_label_contingency.csv",
        "deconfounding_diagnostics.csv",
        "utility_identifiability.csv",
        "scientific_classification.json",
        "next_stage_readiness.json",
        "resource_snapshot.json",
        "summary.json",
    ]
    if persist_artifacts:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "registration.json", registration)
        write_json(out / "semantic_trap_fixture_manifest.json", fixture_manifest)
        write_json(out / "template_firewall.json", firewall)
        _write_csv(out / "base_task_competence.csv", competence_csv)
        _write_csv(out / "forced_memory_effect.csv", effect_csv)
        write_json(out / "memory_effect_summary.json", effect)
        _write_csv(out / "token_label_contingency.csv", contingency)
        _write_csv(out / "deconfounding_diagnostics.csv", deconfound_csv)
        if not ident_csv:
            ident_csv = [
                {
                    "model": "not_admitted",
                    "n_train": 0,
                    "n_val": 0,
                    "auroc_train": "",
                    "auroc_val": "",
                    "balanced_accuracy_val": "",
                    "dim": 0,
                    "status": "memory_effect_not_established",
                    "role": "identifiability",
                }
            ]
        _write_csv(out / "utility_identifiability.csv", ident_csv)
        if q17 is not None:
            write_json(out / "substrate_capability_diagnostic.json", q17)
            names.insert(-3, "substrate_capability_diagnostic.json")
        write_json(out / "scientific_classification.json", scientific)
        write_json(out / "next_stage_readiness.json", readiness)
        write_json(out / "resource_snapshot.json", resource_snapshot)
        write_json(out / "summary.json", summary)
        records = [file_record(out / name, git_tracked=True) for name in names]
        write_manifest(
            out / "manifest.json",
            records,
            work_package="G01",
            stage=D01F0_STAGE,
            status=classification["primary_classification"],
            trained_final_candidate=False,
            promoted_holdout_run=False,
            f12_implemented=False,
        )
    return {
        "summary": summary,
        "readiness": readiness,
        "classification": classification,
        "out_dir": str(out),
    }


def main(argv: list[str] | None = None) -> int:
    _ = argv
    run_g01_d01f0()
    return 0
