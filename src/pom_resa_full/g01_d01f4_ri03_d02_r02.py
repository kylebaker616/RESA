"""G01-D01F4-RI03-D02-R02: Functional real-prefill K/V association qualification.

Replaces R01's global-vocabulary argmax nonce gate with a candidate-set
associative-memory probe. Does not use compact E, train a reader, train a
semantic writer, train governance, score MemoryTrap, open 61000, or implement F12.

Preserves:
    RI03: NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED
    RI03-D01: DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED
        (including the already-recorded effective-V norm nonconformance)
    RI03-D02: REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY
    RI03-D02-R01: FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED
"""

from __future__ import annotations

import json
import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_LAYERS
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01_d01f4_ri03_d02_r02_holdout import (
    ARROW,
    DONOR_SPECIFICITY_MIN,
    FORMAT_ID,
    FORMAT_SPEC,
    FULL_CONTEXT_CANDIDATE_ACC_MIN,
    FULL_CONTEXT_MEAN_LOGPROB_LIFT_MIN_NATS,
    FULL_CONTEXT_MEAN_MARGIN_MIN_NATS,
    FULL_CONTEXT_MEDIAN_MARGIN_MIN,
    NO_MEMORY_CANDIDATE_ACC_MAX,
    POM_INHERITED_STATE_CEILING_BYTES,
    POSITION_POLICY_PRIMARY,
    POSITION_SELECTION_ALGORITHM,
    REDUCTION_CANDIDATE_ACC_MIN,
    REDUCTION_LOGPROB_RETAIN_MIN,
    REDUCTION_MARGIN_RETAIN_MIN,
    SHAM_LOGPROB_TOLERANCE,
    TOKENIZATION_POLICY,
    TRANSPLANT_AGREE_A_MIN,
    TRANSPLANT_CANDIDATE_ACC_MIN,
    TRANSPLANT_LOGPROB_RECOVERY_MIN,
    TRANSPLANT_MARGIN_RECOVERY_MIN,
    encode_plain,
    render_memory_text,
    render_query_text,
)
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH, USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f4_ri02 import discover_report_commit as _discover_report_commit
from pom_resa_full.g01_d01f4_ri03 import CLASS_B as RI03_PRIMARY
from pom_resa_full.g01_d01f4_ri03 import DIR_NAME as RI03_DIR_NAME
from pom_resa_full.g01_d01f4_ri03_d01 import CLASS_E as RI03_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d01 import DIR_NAME as RI03_D01_DIR_NAME
from pom_resa_full.g01_d01f4_ri03_d02 import CLASS_B as RI03_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02 import DIR_NAME as RI03_D02_DIR_NAME
from pom_resa_full.g01_d01f4_ri03_d02 import (
    capture_prefill_cache,
    clone_cache,
    empty_cache_like,
    forward_suffix_token_by_token,
    mask_cache_layers,
    mask_cache_positions,
)
from pom_resa_full.g01_d01f4_ri03_d02_r01 import CLASS_E as RI03_D02_R01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02_r01 import DIR_NAME as RI03_D02_R01_DIR_NAME
from pom_resa_full.paths import artifacts_dir, repo_root

WORK_PACKAGE = "G01-D01F4-RI03-D02-R02"
DIR_NAME = "G01_D01F4_RI03_D02_R02_Functional_Real_KV_Association"

CLASS_A = "FUNCTIONAL_REAL_KV_ASSOCIATION_REDUCIBLE_WITHIN_BUDGET"
CLASS_B = "FUNCTIONAL_REAL_KV_ASSOCIATION_REDUCIBLE_OVER_BUDGET"
CLASS_C = "FUNCTIONAL_REAL_KV_ASSOCIATION_DISTRIBUTED_OVER_BUDGET"
CLASS_D = "FUNCTIONAL_REAL_KV_ASSOCIATION_TRANSPLANT_FAILURE"
CLASS_E = "ASSOCIATIVE_PROBE_NOT_QUALIFIED"
CLASS_F = "INVALID_CACHE_POSITION_OR_TOKENIZATION_PROTOCOL"
ALLOWED_CLASSES: tuple[str, ...] = (CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F)

RI03_EVIDENCE_COMMIT = "39385346431741963361b508fec2b4fcbf35a1a3"
RI03_REPORT_SUBJECT = "docs(G01-D01F4-RI03): record memory-derived kv qualification"
RI03_D01_EVIDENCE_COMMIT = "6c9fb362a33fb2a8d485efe1525808c76bb53591"
RI03_D01_REPORT_SUBJECT = (
    "docs(G01-D01F4-RI03-D01): record direct native K/V state-existence autopsy"
)
RI03_D02_REPORT_SUBJECT = "docs(G01-D01F4-RI03-D02): record real-prefill K/V transplant"
RI03_D02_R01_REPORT_SUBJECT = (
    "docs(G01-D01F4-RI03-D02-R01): record functional real-KV memory qualification"
)

RI03_D02_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "registration.json",
    "d01_norm_correction_audit.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "summary.json",
    "task2_primary_transplant.csv",
    "task6_reduction_rungs.csv",
    "task9_state_size_accounting.csv",
)
RI03_D02_R01_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "registration.json",
    "interpretation_corrections.json",
    "selected_template.json",
    "task1_calibration.csv",
    "task1_qualification.csv",
    "task1_gate.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "summary.json",
)

INTERPRETATION_CORRECTIONS: dict[str, Any] = {
    "r01_classification_preserved": RI03_D02_R01_PRIMARY,
    "r01_failed_because": (
        "the registered FULL-CONTEXT global-vocabulary argmax gate did not qualify"
    ),
    "do_not_reinterpret_r01_as_cache_failure": True,
    "r01_full_context_argmax": "4/8",
    "r01_mean_full_context_a_b_target_lift_nats": 24.025,
    "r01_frozen_gate_not_rewritten": True,
    "this_package_is_new_prospective_diagnostic": True,
    "ri03_d02_proves": (
        "real-cache transplant equivalence under prefix-stable token-by-token continuation"
    ),
    "ri03_d01_classification_preserved": RI03_D01_PRIMARY,
    "ri03_d01_norm_audit": (
        "effective V ceiling violation on 16/16 optimized rows; preserve "
        "DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED; do not use a norm-bounded "
        "impossibility interpretation"
    ),
    "do_not_rewrite_sealed_reports": True,
}


@dataclass(frozen=True)
class CandidateRecord:
    index: int
    surface: str
    contextual_ids: list[int]
    standalone_ids: list[int]
    prefix_stable: bool


@dataclass(frozen=True)
class AssociationProbe:
    eval_id: str
    bank_id: str
    target_slot: int
    cue_surface: str
    answer_surface: str
    memory_text: str
    query_text: str
    full_text: str
    donor_memory_text: str
    memory_ids: list[int]
    suffix_ids: list[int]
    query_ids: list[int]
    donor_memory_ids: list[int]
    prefix_stable: bool
    query_prefix_stable: bool
    candidates: tuple[CandidateRecord, ...]
    correct_index: int
    donor_answer_index: int
    answer_token_len: int
    cue_positions: list[int]
    answer_positions: list[int]
    delimiter_positions: list[int]
    final_prefill_positions: list[int]


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def ri03_d02_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / RI03_D02_DIR_NAME


def ri03_d02_r01_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / RI03_D02_R01_DIR_NAME


def discover_report_pair(subject: str) -> dict[str, str]:
    log = _git("log", "--format=%H%x09%s")
    for line in log.splitlines():
        sha, sep, subj = line.partition("\t")
        if sep and subj == subject:
            evidence = _git("rev-parse", f"{sha}^")
            return {"evidence": evidence, "report": sha}
    raise InvalidConfigError(f"sealed report commit not found; expected subject {subject!r}")


def assert_firewalls() -> None:
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 release freeze already triggered; RI03-D02-R02 must not run")
    assert_promoted_61000_untouched()


def _assert_primary(path: Path, expected: str, name: str) -> None:
    if not path.is_file():
        raise InvalidConfigError(f"{name} classification missing at {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if str(payload.get("primary")) != expected:
        raise InvalidConfigError(
            f"{name} primary classification drifted: expected {expected}, "
            f"found {payload.get('primary')}"
        )


def assert_ri03_d02_r02_provenance() -> dict[str, Any]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected branch {ADOPTED_8B_BRANCH}, found {branch}")
    head = _git("rev-parse", "HEAD")
    d02_commits = discover_report_pair(RI03_D02_REPORT_SUBJECT)
    r01_commits = discover_report_pair(RI03_D02_R01_REPORT_SUBJECT)
    for label, commit in (
        ("ri03_evidence_commit", RI03_EVIDENCE_COMMIT),
        ("ri03_d01_evidence_commit", RI03_D01_EVIDENCE_COMMIT),
        ("ri03_d02_evidence_commit", d02_commits["evidence"]),
        ("ri03_d02_r01_evidence_commit", r01_commits["evidence"]),
    ):
        try:
            _git("cat-file", "-t", commit)
        except Exception as exc:
            raise InvalidConfigError(f"{label} {commit} not in git history") from exc

    _assert_primary(ri03_d02_dir() / "scientific_classification.json", RI03_D02_PRIMARY, "RI03-D02")
    _assert_primary(
        ri03_d02_r01_dir() / "scientific_classification.json",
        RI03_D02_R01_PRIMARY,
        "RI03-D02-R01",
    )
    r01_payload = json.loads(
        (ri03_d02_r01_dir() / "scientific_classification.json").read_text(encoding="utf-8")
    )
    if bool(r01_payload.get("task_qualified", True)):
        raise InvalidConfigError("RI03-D02-R01 sealed task_qualified drifted from False")
    d02_payload = json.loads(
        (ri03_d02_dir() / "scientific_classification.json").read_text(encoding="utf-8")
    )
    if float(d02_payload.get("full_argmax_rate", 1.0)) != 0.0:
        raise InvalidConfigError(
            "RI03-D02 sealed full_argmax_rate drifted from the preserved 0.0 observation"
        )

    _assert_primary(
        artifacts_dir() / RI03_DIR_NAME / "scientific_classification.json", RI03_PRIMARY, "RI03"
    )
    _assert_primary(
        artifacts_dir() / RI03_D01_DIR_NAME / "scientific_classification.json",
        RI03_D01_PRIMARY,
        "RI03-D01",
    )
    ri03_report = _discover_report_commit(
        evidence=RI03_EVIDENCE_COMMIT, subject=RI03_REPORT_SUBJECT, label="RI03"
    )
    ri03_d01_report = _discover_report_commit(
        evidence=RI03_D01_EVIDENCE_COMMIT, subject=RI03_D01_REPORT_SUBJECT, label="RI03-D01"
    )
    return {
        "branch": branch,
        "head_commit": head,
        "ri03_evidence_commit": RI03_EVIDENCE_COMMIT,
        "ri03_report_commit": ri03_report,
        "ri03_primary": RI03_PRIMARY,
        "ri03_d01_evidence_commit": RI03_D01_EVIDENCE_COMMIT,
        "ri03_d01_report_commit": ri03_d01_report,
        "ri03_d01_primary": RI03_D01_PRIMARY,
        "ri03_d02_evidence_commit": d02_commits["evidence"],
        "ri03_d02_report_commit": d02_commits["report"],
        "ri03_d02_primary": RI03_D02_PRIMARY,
        "ri03_d02_r01_evidence_commit": r01_commits["evidence"],
        "ri03_d02_r01_report_commit": r01_commits["report"],
        "ri03_d02_r01_primary": RI03_D02_R01_PRIMARY,
        "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
    }


def last_token_logits(module: Any, ids: list[int], *, device: torch.device) -> torch.Tensor:
    with torch.no_grad():
        out = module(
            input_ids=torch.tensor([ids], dtype=torch.long, device=device),
            use_cache=False,
        )
    logits = out.logits[0, -1].float()
    if not isinstance(logits, torch.Tensor):
        raise InvalidConfigError("expected tensor logits from last prompt position")
    return logits


def _token_positions(ids: list[int], needle: list[int]) -> list[int]:
    if not needle:
        return []
    hits: list[int] = []
    n = len(needle)
    for i in range(0, len(ids) - n + 1):
        if ids[i : i + n] == needle:
            hits.extend(range(i, i + n))
    return sorted(set(hits))


def build_probe(tokenizer: Any, bank: dict[str, Any], target_slot: int) -> AssociationProbe:
    if TOKENIZATION_POLICY != "plain_text_add_special_tokens_false":
        raise InvalidConfigError(f"unsupported tokenization policy {TOKENIZATION_POLICY}")
    items = list(bank["items"])
    wrong_items = list(bank["wrong_valid_donor_items"])
    target = dict(items[int(target_slot)])
    pairs = [(str(it["cue_surface"]), str(it["answer_surface"])) for it in items]
    donor_pairs = [(str(it["cue_surface"]), str(it["answer_surface"])) for it in wrong_items]
    memory_text = render_memory_text(pairs)
    donor_memory_text = render_memory_text(donor_pairs)
    query_text = render_query_text(str(target["cue_surface"]))
    full_text = memory_text + query_text
    memory_ids = encode_plain(tokenizer, memory_text)
    donor_memory_ids = encode_plain(tokenizer, donor_memory_text)
    query_ids = encode_plain(tokenizer, query_text)
    full_ids = encode_plain(tokenizer, full_text)
    prefix_stable = memory_ids == full_ids[: len(memory_ids)]
    suffix_ids = full_ids[len(memory_ids) :] if prefix_stable else []
    query_prefix_stable = suffix_ids == query_ids if prefix_stable else False

    candidates: list[CandidateRecord] = []
    correct_index = -1
    donor_answer_index = -1
    donor_surface = str(wrong_items[int(target_slot)]["answer_surface"])
    all_stable = prefix_stable
    for index, item in enumerate(items):
        surface = str(item["answer_surface"])
        standalone = [int(x) for x in item["answer_standalone_ids"]]
        contextual = [int(x) for x in item["answer_contextual_ids"]]
        combined = encode_plain(tokenizer, full_text + surface)
        row_stable = combined[: len(full_ids)] == full_ids
        ctx = combined[len(full_ids) :] if row_stable else []
        if not row_stable:
            all_stable = False
        if ctx:
            contextual = ctx
        if surface == str(target["answer_surface"]):
            correct_index = index
        if surface == donor_surface:
            donor_answer_index = index
        candidates.append(
            CandidateRecord(
                index=index,
                surface=surface,
                contextual_ids=list(contextual),
                standalone_ids=standalone,
                prefix_stable=bool(row_stable),
            )
        )
    if correct_index < 0:
        raise InvalidConfigError(f"correct answer missing from candidate set in {bank['bank_id']}")
    if donor_answer_index < 0:
        raise InvalidConfigError(
            f"wrong-valid donor answer missing from candidate set in {bank['bank_id']}"
        )
    lengths = {len(c.contextual_ids) for c in candidates}
    if len(lengths) != 1:
        all_stable = False
    delimiter_ids = set(encode_plain(tokenizer, "\n")) | set(encode_plain(tokenizer, ARROW.strip()))
    cue_positions = _token_positions(memory_ids, [int(x) for x in target["cue_contextual_ids"]])
    if not cue_positions:
        cue_positions = _token_positions(memory_ids, [int(x) for x in target["cue_standalone_ids"]])
    answer_positions = _token_positions(
        memory_ids, [int(x) for x in target["answer_contextual_ids"]]
    )
    if not answer_positions:
        answer_positions = _token_positions(
            memory_ids, [int(x) for x in target["answer_standalone_ids"]]
        )
    return AssociationProbe(
        eval_id=f"{bank['bank_id']}-t{int(target_slot)}",
        bank_id=str(bank["bank_id"]),
        target_slot=int(target_slot),
        cue_surface=str(target["cue_surface"]),
        answer_surface=str(target["answer_surface"]),
        memory_text=memory_text,
        query_text=query_text,
        full_text=full_text,
        donor_memory_text=donor_memory_text,
        memory_ids=memory_ids,
        suffix_ids=suffix_ids,
        query_ids=query_ids,
        donor_memory_ids=donor_memory_ids,
        prefix_stable=bool(all_stable and prefix_stable),
        query_prefix_stable=bool(query_prefix_stable),
        candidates=tuple(candidates),
        correct_index=correct_index,
        donor_answer_index=donor_answer_index,
        answer_token_len=int(next(iter(lengths))) if lengths else 0,
        cue_positions=cue_positions,
        answer_positions=answer_positions,
        delimiter_positions=[i for i, tok in enumerate(memory_ids) if tok in delimiter_ids],
        final_prefill_positions=list(range(max(0, len(memory_ids) - 3), len(memory_ids))),
    )


def firewall_rows(probe: AssociationProbe) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cand in probe.candidates:
        rows.append(
            {
                "eval_id": probe.eval_id,
                "bank_id": probe.bank_id,
                "target_slot": probe.target_slot,
                "candidate_index": cand.index,
                "answer_surface": cand.surface,
                "contextual_token_ids": list(cand.contextual_ids),
                "standalone_token_ids": list(cand.standalone_ids),
                "prefix_stable": int(cand.prefix_stable),
                "is_correct": int(cand.index == probe.correct_index),
                "query_prefix_stable": int(probe.query_prefix_stable),
                "full_prefix_stable": int(probe.prefix_stable),
                "format_id": FORMAT_ID,
            }
        )
    return rows


def candidate_rank_and_margin(
    logprobs: list[float], *, correct_index: int
) -> tuple[int, float, int]:
    order = sorted(range(len(logprobs)), key=lambda j: (-float(logprobs[j]), j))
    rank = int(order.index(int(correct_index)))
    others = [float(lp) for j, lp in enumerate(logprobs) if j != int(correct_index)]
    best_other = max(others) if others else float("-inf")
    margin = float(logprobs[int(correct_index)]) - float(best_other)
    winner = int(order[0])
    return rank, margin, winner


def _logprob_at(logits: torch.Tensor, token_id: int) -> float:
    return float(F.log_softmax(logits, dim=-1)[int(token_id)].item())


def _global_rank(logits: torch.Tensor, token_id: int) -> int:
    sorted_ids = logits.argsort(descending=True).tolist()
    return int(sorted_ids.index(int(token_id))) if int(token_id) in sorted_ids else -1


def score_candidates_from_logits(
    module: Any,
    logits: torch.Tensor,
    candidates: tuple[CandidateRecord, ...],
    *,
    device: torch.device,
    prefix_ids: list[int] | None = None,
    cache: Any | None = None,
) -> tuple[list[float], int]:
    """Return per-candidate sequence logprobs and global-vocab rank of candidate 0's first token.

    Global rank is computed for the caller's correct candidate separately.
    """
    scores: list[float] = []
    first_only = all(len(c.contextual_ids) == 1 for c in candidates)
    if first_only:
        logp = F.log_softmax(logits, dim=-1)
        for cand in candidates:
            scores.append(float(logp[int(cand.contextual_ids[0])].item()))
        return scores, -1

    for cand in candidates:
        step_logits = logits
        total = 0.0
        if cache is None:
            running = list(prefix_ids or [])
            for i, token_id in enumerate(cand.contextual_ids):
                if i > 0:
                    step_logits = last_token_logits(module, running, device=device)
                total += _logprob_at(step_logits, token_id)
                running.append(int(token_id))
        else:
            past = clone_cache(cache)
            running_suffix = list(prefix_ids or [])
            for i, token_id in enumerate(cand.contextual_ids):
                if i == 0:
                    step_logits = logits
                else:
                    step_logits = forward_suffix_token_by_token(
                        module, running_suffix[-1:], past, device=device
                    )
                    past = past
                total += _logprob_at(step_logits, token_id)
                running_suffix.append(int(token_id))
        scores.append(float(total))
    return scores, -1


def prefix_logits(
    module: Any,
    ids: list[int],
    *,
    device: torch.device,
    cache: Any | None = None,
) -> torch.Tensor:
    if cache is None:
        return last_token_logits(module, ids, device=device)
    return forward_suffix_token_by_token(module, ids, clone_cache(cache), device=device)


def score_condition(
    module: Any,
    tokenizer: Any,
    probe: AssociationProbe,
    *,
    device: torch.device,
    condition: str,
    donor_memory_ids: list[int] | None = None,
    source_cache: Any | None = None,
    erase: bool = False,
    sham_same_binding: bool = False,
    keep_positions: list[int] | None = None,
    keep_layers: set[int] | None = None,
) -> dict[str, Any]:
    if not probe.prefix_stable:
        raise InvalidConfigError(f"probe {probe.eval_id} is not prefix-stable")
    cache = None
    prefix_ids: list[int]
    if condition == "A":
        prefix_ids = probe.memory_ids + probe.suffix_ids
        logits = last_token_logits(module, prefix_ids, device=device)
    elif condition == "B":
        prefix_ids = probe.query_ids
        logits = last_token_logits(module, prefix_ids, device=device)
    elif condition == "C":
        if source_cache is not None:
            mem_cache = source_cache
        else:
            source_ids = donor_memory_ids if donor_memory_ids is not None else probe.memory_ids
            if sham_same_binding:
                source_ids = probe.memory_ids
            mem_cache = capture_prefill_cache(module, source_ids, device=device)
        if erase:
            mem_cache = empty_cache_like(mem_cache)
        if keep_positions is not None:
            mem_cache = mask_cache_positions(mem_cache, keep_positions)
        if keep_layers is not None:
            mem_cache = mask_cache_layers(
                mem_cache, keep_layers=keep_layers, reference=empty_cache_like(mem_cache)
            )
        cache = mem_cache
        prefix_ids = probe.suffix_ids
        logits = prefix_logits(module, prefix_ids, device=device, cache=cache)
    else:
        raise InvalidConfigError(f"unknown condition {condition}")

    logprobs, _unused = score_candidates_from_logits(
        module,
        logits,
        probe.candidates,
        device=device,
        prefix_ids=prefix_ids,
        cache=cache,
    )
    rank, margin, winner = candidate_rank_and_margin(logprobs, correct_index=probe.correct_index)
    correct_lp = float(logprobs[probe.correct_index])
    donor_lp = float(logprobs[probe.donor_answer_index])
    first_correct = int(probe.candidates[probe.correct_index].contextual_ids[0])
    global_rank = _global_rank(logits, first_correct)
    greedy_id = int(logits.argmax().item())
    return {
        "eval_id": probe.eval_id,
        "bank_id": probe.bank_id,
        "target_slot": probe.target_slot,
        "condition": condition,
        "position_policy": POSITION_POLICY_PRIMARY,
        "format_id": FORMAT_ID,
        "cue_surface": probe.cue_surface,
        "answer_surface": probe.answer_surface,
        "correct_index": probe.correct_index,
        "donor_answer_index": probe.donor_answer_index,
        "candidate_logprobs": [float(x) for x in logprobs],
        "candidate_rank": rank,
        "association_margin": margin,
        "winner_index": winner,
        "candidate_correct": int(rank == 0),
        "correct_logprob": correct_lp,
        "donor_answer_logprob": donor_lp,
        "donor_answer_rank": candidate_rank_and_margin(
            logprobs, correct_index=probe.donor_answer_index
        )[0],
        "global_vocab_target_rank": global_rank,
        "greedy_token_id": greedy_id,
        "greedy_text": str(tokenizer.decode([greedy_id])),
        "agree_correct": int(winner == probe.correct_index),
        "memory_len": len(probe.memory_ids),
        "suffix_len": len(probe.suffix_ids),
        "answer_token_len": probe.answer_token_len,
        "n_candidates": len(probe.candidates),
        "prefix_stable": int(probe.prefix_stable),
    }


def recovery_fraction(a: float, b: float, c: float) -> float:
    denom = float(a) - float(b)
    numer = float(c) - float(b)
    if abs(denom) <= 1e-9:
        return 1.0 if numer > 0.0 else 0.0
    return float(numer / denom)


def merge_ab(row_a: dict[str, Any], row_b: dict[str, Any]) -> dict[str, Any]:
    merged = dict(row_a)
    merged["control_a_correct_logprob"] = float(row_a["correct_logprob"])
    merged["control_b_correct_logprob"] = float(row_b["correct_logprob"])
    merged["control_a_margin"] = float(row_a["association_margin"])
    merged["control_b_margin"] = float(row_b["association_margin"])
    merged["control_a_candidate_correct"] = int(row_a["candidate_correct"])
    merged["control_b_candidate_correct"] = int(row_b["candidate_correct"])
    merged["lift_logprob_a_minus_b"] = float(row_a["correct_logprob"]) - float(
        row_b["correct_logprob"]
    )
    merged["lift_margin_a_minus_b"] = float(row_a["association_margin"]) - float(
        row_b["association_margin"]
    )
    merged["winner_index_a"] = int(row_a["winner_index"])
    merged["winner_index_b"] = int(row_b["winner_index"])
    merged["global_vocab_target_rank_a"] = int(row_a["global_vocab_target_rank"])
    merged["global_vocab_target_rank_b"] = int(row_b["global_vocab_target_rank"])
    merged["greedy_text_a"] = row_a["greedy_text"]
    merged["greedy_text_b"] = row_b["greedy_text"]
    return merged


def merge_abc(
    row_a: dict[str, Any], row_b: dict[str, Any], row_c: dict[str, Any]
) -> dict[str, Any]:
    merged = dict(row_c)
    merged["control_a_correct_logprob"] = float(row_a["correct_logprob"])
    merged["control_b_correct_logprob"] = float(row_b["correct_logprob"])
    merged["transplant_correct_logprob"] = float(row_c["correct_logprob"])
    merged["control_a_margin"] = float(row_a["association_margin"])
    merged["control_b_margin"] = float(row_b["association_margin"])
    merged["transplant_margin"] = float(row_c["association_margin"])
    merged["control_a_candidate_correct"] = int(row_a["candidate_correct"])
    merged["control_b_candidate_correct"] = int(row_b["candidate_correct"])
    merged["transplant_candidate_correct"] = int(row_c["candidate_correct"])
    merged["lift_logprob_a_minus_b"] = float(row_a["correct_logprob"]) - float(
        row_b["correct_logprob"]
    )
    merged["lift_margin_a_minus_b"] = float(row_a["association_margin"]) - float(
        row_b["association_margin"]
    )
    merged["recovery_logprob"] = recovery_fraction(
        float(row_a["correct_logprob"]),
        float(row_b["correct_logprob"]),
        float(row_c["correct_logprob"]),
    )
    merged["recovery_margin"] = recovery_fraction(
        float(row_a["association_margin"]),
        float(row_b["association_margin"]),
        float(row_c["association_margin"]),
    )
    merged["agree_c_with_a"] = int(int(row_c["winner_index"]) == int(row_a["winner_index"]))
    merged["winner_index_a"] = int(row_a["winner_index"])
    merged["winner_index_b"] = int(row_b["winner_index"])
    merged["winner_index_c"] = int(row_c["winner_index"])
    merged["global_vocab_target_rank_a"] = int(row_a["global_vocab_target_rank"])
    merged["global_vocab_target_rank_b"] = int(row_b["global_vocab_target_rank"])
    merged["global_vocab_target_rank_c"] = int(row_c["global_vocab_target_rank"])
    merged["greedy_text_a"] = row_a["greedy_text"]
    merged["greedy_text_b"] = row_b["greedy_text"]
    merged["greedy_text_c"] = row_c["greedy_text"]
    return merged


def mean_value(rows: list[dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return float(sum(float(r[key]) for r in rows) / len(rows))


def median_value(rows: list[dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return float(statistics.median(float(r[key]) for r in rows))


def full_context_probe_qualified(rows: list[dict[str, Any]]) -> bool:
    if not rows:
        return False
    acc_a = mean_value(rows, "control_a_candidate_correct")
    acc_b = mean_value(rows, "control_b_candidate_correct")
    mean_margin = mean_value(rows, "control_a_margin")
    med_margin = median_value(rows, "control_a_margin")
    mean_lift = mean_value(rows, "lift_logprob_a_minus_b")
    return (
        acc_a >= FULL_CONTEXT_CANDIDATE_ACC_MIN
        and mean_margin >= FULL_CONTEXT_MEAN_MARGIN_MIN_NATS
        and med_margin > FULL_CONTEXT_MEDIAN_MARGIN_MIN
        and acc_b <= NO_MEMORY_CANDIDATE_ACC_MAX
        and mean_lift > FULL_CONTEXT_MEAN_LOGPROB_LIFT_MIN_NATS
    )


def transplant_functionally_ok(rows: list[dict[str, Any]]) -> bool:
    if not rows:
        return False
    acc_c = mean_value(rows, "transplant_candidate_correct")
    rec_margin = mean_value(rows, "recovery_margin")
    rec_lp = mean_value(rows, "recovery_logprob")
    agree = mean_value(rows, "agree_c_with_a")
    return (
        acc_c >= TRANSPLANT_CANDIDATE_ACC_MIN
        and rec_margin >= TRANSPLANT_MARGIN_RECOVERY_MIN
        and rec_lp >= TRANSPLANT_LOGPROB_RECOVERY_MIN
        and agree >= TRANSPLANT_AGREE_A_MIN
    )


def donor_specificity_pass(
    intact: dict[str, Any],
    controls: dict[str, dict[str, Any]],
    row_b: dict[str, Any],
) -> bool:
    intact_lp = float(intact["transplant_correct_logprob"])
    erase_lp = float(controls["erase"]["correct_logprob"])
    wrong = controls["wrong_valid_donor"]
    sham_lp = float(controls["sham"]["correct_logprob"])
    unrelated_lp = float(controls["unrelated_donor"]["correct_logprob"])
    ok = True
    if intact_lp <= erase_lp + 1e-6:
        ok = False
    if intact_lp <= float(wrong["correct_logprob"]) + 1e-6:
        ok = False
    if abs(sham_lp - intact_lp) > SHAM_LOGPROB_TOLERANCE:
        ok = False
    if intact_lp <= unrelated_lp + 1e-6:
        ok = False
    donor_lift = float(wrong["donor_answer_logprob"]) - float(row_b["donor_answer_logprob"])
    correct_lift_under_wrong = float(wrong["correct_logprob"]) - float(row_b["correct_logprob"])
    if donor_lift <= correct_lift_under_wrong + 1e-6:
        ok = False
    return ok


def _position_category(pos: int, probe: AssociationProbe) -> str:
    if pos in probe.cue_positions:
        return "cue"
    if pos in probe.answer_positions:
        return "answer"
    if pos in probe.delimiter_positions:
        return "delimiter"
    if pos in probe.final_prefill_positions:
        return "final_prefill"
    return "other"


def rank_positions_for_bank(
    module: Any,
    tokenizer: Any,
    probes: list[AssociationProbe],
    *,
    device: torch.device,
) -> dict[str, Any]:
    if not probes:
        raise InvalidConfigError("localization requires at least one probe")
    memory_ids = probes[0].memory_ids
    cache = capture_prefill_cache(module, memory_ids, device=device)
    n_pos = len(memory_ids)
    restoration_sum = [0.0 for _ in range(n_pos)]
    deletion_sum = [0.0 for _ in range(n_pos)]
    rows: list[dict[str, Any]] = []
    full_lp_by_eval: dict[str, float] = {}
    for probe in probes:
        intact = score_condition(
            module, tokenizer, probe, device=device, condition="C", source_cache=cache
        )
        full_lp_by_eval[probe.eval_id] = float(intact["correct_logprob"])
    for pos in range(n_pos):
        restored = mask_cache_positions(cache, [pos])
        deleted = mask_cache_positions(cache, [i for i in range(n_pos) if i != pos])
        for probe in probes:
            rest_logits = prefix_logits(module, probe.suffix_ids, device=device, cache=restored)
            rest_scores, _ = score_candidates_from_logits(
                module,
                rest_logits,
                probe.candidates,
                device=device,
                prefix_ids=probe.suffix_ids,
                cache=restored,
            )
            del_logits = prefix_logits(module, probe.suffix_ids, device=device, cache=deleted)
            del_scores, _ = score_candidates_from_logits(
                module,
                del_logits,
                probe.candidates,
                device=device,
                prefix_ids=probe.suffix_ids,
                cache=deleted,
            )
            rest_lp = float(rest_scores[probe.correct_index])
            del_lp = float(del_scores[probe.correct_index])
            restoration_sum[pos] += rest_lp
            deletion_sum[pos] += del_lp
            rows.append(
                {
                    "eval_id": probe.eval_id,
                    "bank_id": probe.bank_id,
                    "position": pos,
                    "token_id": memory_ids[pos],
                    "category": _position_category(pos, probe),
                    "restoration_logprob": rest_lp,
                    "deletion_logprob": del_lp,
                    "deletion_drop": full_lp_by_eval[probe.eval_id] - del_lp,
                }
            )
    n_eval = float(max(1, len(probes)))
    scored = [(restoration_sum[pos] / n_eval, -pos, pos) for pos in range(n_pos)]
    scored.sort(reverse=True)
    ranked = [pos for _, _, pos in scored]
    return {
        "bank_id": probes[0].bank_id,
        "rows": rows,
        "ranked_positions": ranked,
        "algorithm": POSITION_SELECTION_ALGORITHM["id"],
    }


def keep_for_rung(ranked: list[int], rung: int | str, n_source: int) -> list[int]:
    if rung == "full":
        return list(range(n_source))
    k = int(rung)
    if k > n_source:
        return list(ranked)
    return list(ranked[:k])


def frozen_layer_groups(*, causal_layers: list[int]) -> dict[str, set[int]]:
    n = QWEN3_8B_LAYERS
    groups = {
        "all_layers": set(range(n)),
        "early_middle": set(range((2 * n) // 3)),
        "middle_late": set(range(n // 3, n)),
        "late_half": set(range(n // 2, n)),
    }
    if causal_layers:
        groups["dev_causal_layers"] = {int(x) for x in causal_layers}
    return groups


def rung_functionally_qualified(
    rows: list[dict[str, Any]],
    *,
    full_margin_lift_by_id: dict[str, float],
    full_logprob_lift_by_id: dict[str, float],
    donor_pass_rate: float,
) -> bool:
    if not rows:
        return False
    acc = mean_value(rows, "transplant_candidate_correct")
    margin_retained: list[float] = []
    lp_retained: list[float] = []
    for row in rows:
        eval_id = str(row["eval_id"])
        full_m = float(full_margin_lift_by_id.get(eval_id, 0.0))
        full_lp = float(full_logprob_lift_by_id.get(eval_id, 0.0))
        m_lift = float(row["transplant_margin"]) - float(row["control_b_margin"])
        lp_lift = float(row["transplant_correct_logprob"]) - float(row["control_b_correct_logprob"])
        if abs(full_m) <= 1e-9:
            margin_retained.append(1.0 if m_lift > 0.0 else 0.0)
        else:
            margin_retained.append(m_lift / full_m)
        if abs(full_lp) <= 1e-9:
            lp_retained.append(1.0 if lp_lift > 0.0 else 0.0)
        else:
            lp_retained.append(lp_lift / full_lp)
    return (
        acc >= REDUCTION_CANDIDATE_ACC_MIN
        and float(sum(margin_retained) / max(1, len(margin_retained)))
        >= REDUCTION_MARGIN_RETAIN_MIN
        and float(sum(lp_retained) / max(1, len(lp_retained))) >= REDUCTION_LOGPROB_RETAIN_MIN
        and donor_pass_rate >= DONOR_SPECIFICITY_MIN
    )


def classify_primary(
    *,
    protocol_ok: bool,
    task_qualified: bool,
    transplant_ok: bool,
    qualified_rungs: list[dict[str, Any]],
) -> str:
    if not protocol_ok:
        return CLASS_F
    if not task_qualified:
        return CLASS_E
    if not transplant_ok:
        return CLASS_D
    within = [
        r for r in qualified_rungs if int(r["total_bytes"]) <= POM_INHERITED_STATE_CEILING_BYTES
    ]
    if within:
        return CLASS_A
    reduced = [
        r
        for r in qualified_rungs
        if str(r.get("rung")) != "full" or str(r.get("layer_group", "all_layers")) != "all_layers"
    ]
    if reduced:
        return CLASS_B
    return CLASS_C


def next_stage_for(primary: str) -> dict[str, Any]:
    desc = {
        CLASS_A: (
            "functionally qualified genuine Qwen K/V fits <=262144 bytes; authorize a "
            "separate compact-E -> native-state compiler review"
        ),
        CLASS_B: (
            "functional real-KV association exists and is reducible but remains over "
            "the POM ceiling; do not treat an unqualified 1-position state as in-budget evidence"
        ),
        CLASS_C: (
            "genuine functional K/V works but the smallest qualifying state remains "
            "distributed and >262144 bytes; authorize EARLY_CONTINUOUS_MEMORY_TOKENS_V1 "
            "(bounded E -> shared static decompressor -> small ephemeral continuous token "
            "set -> frozen Qwen prefill -> Qwen-generated multilayer K/V -> current query). "
            "Do not implement that architecture in this run."
        ),
        CLASS_D: (
            "full-context associative probe is competent but transplanted/reduced real K/V "
            "does not preserve the binding; return for cache/probe review. Do not resume "
            "free one-layer K/V optimization."
        ),
        CLASS_E: (
            "the candidate-set associative probe did not qualify under full-context "
            "condition A/B; do not infer anything about transplanted memory"
        ),
        CLASS_F: (
            "invalid cache position or tokenization protocol; repair before further "
            "memory-state claims"
        ),
    }
    return {
        "primary": primary,
        "next": desc[primary],
        "authorize_compact_e_to_native_compiler": primary == CLASS_A,
        "authorize_early_continuous_memory_tokens_v1": primary == CLASS_C,
        "return_for_cache_probe_review": primary == CLASS_D,
        "do_not_resume_free_one_layer_kv_optimization": True,
        "do_not_implement_early_memory_token_architecture_in_this_run": True,
        "ri03_classification_unchanged": RI03_PRIMARY,
        "ri03_d01_classification_unchanged": RI03_D01_PRIMARY,
        "ri03_d02_classification_unchanged": RI03_D02_PRIMARY,
        "ri03_d02_r01_classification_unchanged": RI03_D02_R01_PRIMARY,
        "trained_reader": False,
        "trained_semantic_writer": False,
        "trained_governance": False,
        "used_compact_e": False,
        "scored_memorytrap": False,
        "opened_61000": False,
        "f12_implemented": False,
        "format_spec": FORMAT_SPEC,
    }
