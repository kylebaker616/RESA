"""G01-D01F4-RI03-D02-R01: Functional real-prefill K/V memory qualification.

Separates RI03-D02 cache-computation equivalence from functional associative
memory. Does not use compact E, train a reader, train a semantic writer, train
governance, score MemoryTrap, open 61000, or implement F12.

Preserves:
    RI03: NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED
    RI03-D01: DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED
    RI03-D02: REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_LAYERS
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.oracle_payload import OracleBinding
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01_d01f4_ri03_d02_r01_holdout import (
    ADD_GENERATION_PROMPT,
    DONOR_SPECIFICITY_MIN,
    ENABLE_THINKING,
    FULL_CONTEXT_ARGMAX_MIN,
    FULL_CONTEXT_LIFT_MIN_NATS,
    POM_INHERITED_STATE_CEILING_BYTES,
    POSITION_POLICY_PRIMARY,
    POSITION_SELECTION_ALGORITHM,
    PROMPT_TEMPLATES,
    REDUCTION_ARGMAX_MIN,
    REDUCTION_LIFT_RETAIN_MIN,
    TRANSPLANT_A_MATCH_MAX_ABS_LOGIT_DIFF,
    TRANSPLANT_AGREE_A_MIN,
    TRANSPLANT_ARGMAX_MIN,
    TRANSPLANT_RECOVERY_MIN,
    PromptTemplate,
    template_by_id,
)
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH, USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f4_g00_d02 import render_chat_prompt
from pom_resa_full.g01_d01f4_ri02 import discover_report_commit as _discover_report_commit
from pom_resa_full.g01_d01f4_ri03 import CLASS_B as RI03_PRIMARY
from pom_resa_full.g01_d01f4_ri03 import DIR_NAME as RI03_DIR_NAME
from pom_resa_full.g01_d01f4_ri03_d01 import CLASS_E as RI03_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d01 import DIR_NAME as RI03_D01_DIR_NAME
from pom_resa_full.g01_d01f4_ri03_d02 import (
    CLASS_B as RI03_D02_PRIMARY,
)
from pom_resa_full.g01_d01f4_ri03_d02 import (
    DIR_NAME as RI03_D02_DIR_NAME,
)
from pom_resa_full.g01_d01f4_ri03_d02 import (
    ProbeResult,
    capture_prefill_cache,
    empty_cache_like,
    forward_suffix_token_by_token,
    mask_cache_layers,
    mask_cache_positions,
    probe_logits,
)
from pom_resa_full.paths import artifacts_dir, repo_root

WORK_PACKAGE = "G01-D01F4-RI03-D02-R01"
DIR_NAME = "G01_D01F4_RI03_D02_R01_Functional_Real_KV_Memory"

CLASS_A = "FUNCTIONAL_REAL_KV_TRANSPLANT_REDUCIBLE_WITHIN_BUDGET"
CLASS_B = "FUNCTIONAL_REAL_KV_TRANSPLANT_REDUCIBLE_OVER_BUDGET"
CLASS_C = "FUNCTIONAL_REAL_KV_TRANSPLANT_DISTRIBUTED_OVER_BUDGET"
CLASS_D = "FUNCTIONAL_REAL_KV_TRANSPLANT_FAILURE"
CLASS_E = "FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED"
CLASS_F = "INVALID_POSITION_OR_CACHE_PROTOCOL"
ALLOWED_CLASSES: tuple[str, ...] = (CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F)

RI03_EVIDENCE_COMMIT = "39385346431741963361b508fec2b4fcbf35a1a3"
RI03_REPORT_SUBJECT = "docs(G01-D01F4-RI03): record memory-derived kv qualification"
RI03_D01_EVIDENCE_COMMIT = "6c9fb362a33fb2a8d485efe1525808c76bb53591"
RI03_D01_REPORT_SUBJECT = (
    "docs(G01-D01F4-RI03-D01): record direct native K/V state-existence autopsy"
)
RI03_D02_REPORT_SUBJECT = "docs(G01-D01F4-RI03-D02): record real-prefill K/V transplant"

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

INTERPRETATION_CORRECTIONS: dict[str, Any] = {
    "ri03_d02_proves": (
        "real-cache transplant equivalence under prefix-stable token-by-token continuation"
    ),
    "ri03_d02_does_not_prove": "functional associative-memory preservation by argmax",
    "original_control_a_argmax_accuracy": "0/8",
    "d0_four_position_status": (
        "existence observation on one development fixture; must not be generalized as "
        "'four positions are sufficient' or '589824 bytes is the minimum functional state'"
    ),
    "ri03_d01_norm_audit": (
        "effective V ceiling violation on 16/16 optimized rows; preserve "
        "DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED; do not use a norm-bounded "
        "impossibility interpretation"
    ),
    "do_not_rewrite_sealed_reports": True,
}


@dataclass(frozen=True)
class MemoryFixture:
    binding_id: str
    slot: int
    cue_token: int
    answer_token: int
    cue_surface: str
    answer_surface: str
    template_id: str
    memory_text: str
    query_text: str
    rendered_full: str
    rendered_query: str
    full_ids: list[int]
    memory_ids: list[int]
    suffix_ids: list[int]
    query_ids: list[int]
    prefix_stable: bool
    scored_target_id: int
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


def discover_ri03_d02_commits() -> dict[str, str]:
    log = _git("log", "--format=%H%x09%s")
    for line in log.splitlines():
        sha, sep, subj = line.partition("\t")
        if sep and subj == RI03_D02_REPORT_SUBJECT:
            evidence = _git("rev-parse", f"{sha}^")
            return {"evidence": evidence, "report": sha}
    raise InvalidConfigError(
        f"sealed RI03-D02 report commit not found; expected subject {RI03_D02_REPORT_SUBJECT!r}"
    )


def assert_firewalls() -> None:
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 release freeze already triggered; RI03-D02-R01 must not run")
    assert_promoted_61000_untouched()


def assert_ri03_d02_r01_provenance() -> dict[str, Any]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected branch {ADOPTED_8B_BRANCH}, found {branch}")
    head = _git("rev-parse", "HEAD")
    d02_commits = discover_ri03_d02_commits()
    for label, commit in (
        ("ri03_evidence_commit", RI03_EVIDENCE_COMMIT),
        ("ri03_d01_evidence_commit", RI03_D01_EVIDENCE_COMMIT),
        ("ri03_d02_evidence_commit", d02_commits["evidence"]),
    ):
        try:
            _git("cat-file", "-t", commit)
        except Exception as exc:
            raise InvalidConfigError(f"{label} {commit} not in git history") from exc

    d02_class_path = ri03_d02_dir() / "scientific_classification.json"
    if not d02_class_path.is_file():
        raise InvalidConfigError(f"RI03-D02 classification missing at {d02_class_path}")
    d02_payload = json.loads(d02_class_path.read_text(encoding="utf-8"))
    if str(d02_payload.get("primary")) != RI03_D02_PRIMARY:
        raise InvalidConfigError(
            "RI03-D02 primary classification drifted: "
            f"expected {RI03_D02_PRIMARY}, found {d02_payload.get('primary')}"
        )
    argmax_rate = float(d02_payload.get("full_argmax_rate", 1.0))
    if argmax_rate != 0.0:
        raise InvalidConfigError(
            "RI03-D02 sealed full_argmax_rate drifted from the preserved 0.0 observation"
        )

    for path, expected, name in (
        (artifacts_dir() / RI03_DIR_NAME / "scientific_classification.json", RI03_PRIMARY, "RI03"),
        (
            artifacts_dir() / RI03_D01_DIR_NAME / "scientific_classification.json",
            RI03_D01_PRIMARY,
            "RI03-D01",
        ),
    ):
        if not path.is_file():
            raise InvalidConfigError(f"{name} classification missing at {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if str(payload.get("primary")) != expected:
            raise InvalidConfigError(
                f"{name} primary classification drifted: expected {expected}, "
                f"found {payload.get('primary')}"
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
        "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
    }


def encode_plain(tokenizer: Any, text: str) -> list[int]:
    return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]


def _split_ids_at_char(tokenizer: Any, text: str, split_char: int) -> tuple[list[int], list[int]]:
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        return_attention_mask=False,
    )
    raw_ids = encoded["input_ids"]
    raw_offsets = encoded.get("offset_mapping")
    if raw_ids and isinstance(raw_ids[0], (list, tuple)):
        ids = [int(x) for x in raw_ids[0]]
        offsets = raw_offsets[0] if raw_offsets is not None else None
    else:
        ids = [int(x) for x in raw_ids]
        offsets = raw_offsets
    if offsets is None:
        prefix_ids = encode_plain(tokenizer, text[:split_char])
        if ids[: len(prefix_ids)] != prefix_ids:
            raise InvalidConfigError("prefix split failed without offset mapping")
        return prefix_ids, ids[len(prefix_ids) :]
    split_at = len(ids)
    for index, pair in enumerate(offsets):
        start = int(pair[0])
        if start >= int(split_char):
            split_at = index
            break
    return ids[:split_at], ids[split_at:]


def render_memory_query(
    tokenizer: Any, template: PromptTemplate, *, cue: str, answer: str
) -> tuple[str, str, str, str]:
    memory_text = template.memory_text(cue=cue, answer=answer)
    query_text = template.query_text(cue=cue)
    rendered_full = render_chat_prompt(
        tokenizer, memory_text + query_text, enable_thinking=ENABLE_THINKING
    )
    rendered_query = render_chat_prompt(tokenizer, query_text, enable_thinking=ENABLE_THINKING)
    if not ADD_GENERATION_PROMPT:
        raise InvalidConfigError("RI03-D02-R01 requires add_generation_prompt")
    return memory_text, query_text, rendered_full, rendered_query


def continuation_target_id(tokenizer: Any, prompt_ids: list[int], answer_token: int) -> int:
    surface = str(tokenizer.decode([int(answer_token)], skip_special_tokens=False))
    prompt_text = tokenizer.decode(prompt_ids, skip_special_tokens=False)
    combined = encode_plain(tokenizer, prompt_text + surface)
    if combined[: len(prompt_ids)] == prompt_ids and len(combined) > len(prompt_ids):
        return int(combined[len(prompt_ids)])
    return int(answer_token)


def build_memory_fixture(
    tokenizer: Any, binding: OracleBinding, template: PromptTemplate
) -> MemoryFixture:
    cue = str(tokenizer.decode([int(binding.cue_token)], skip_special_tokens=False))
    answer = str(tokenizer.decode([int(binding.answer_token)], skip_special_tokens=False))
    memory_text, query_text, rendered_full, rendered_query = render_memory_query(
        tokenizer, template, cue=cue, answer=answer
    )
    query_at = rendered_full.find(query_text)
    if query_at < 0:
        raise InvalidConfigError(f"query text not found in rendered prompt for {binding.id}")
    memory_ids, suffix_ids = _split_ids_at_char(tokenizer, rendered_full, query_at)
    full_ids = memory_ids + suffix_ids
    encoded_full = encode_plain(tokenizer, rendered_full)
    prefix_stable = full_ids == encoded_full and memory_ids == encoded_full[: len(memory_ids)]
    query_ids = encode_plain(tokenizer, rendered_query)
    scored = continuation_target_id(tokenizer, full_ids, int(binding.answer_token))
    delimiter_ids = set(encode_plain(tokenizer, "\n")) | set(encode_plain(tokenizer, "->"))
    return MemoryFixture(
        binding_id=str(binding.id),
        slot=int(binding.slot),
        cue_token=int(binding.cue_token),
        answer_token=int(binding.answer_token),
        cue_surface=cue,
        answer_surface=answer,
        template_id=template.template_id,
        memory_text=memory_text,
        query_text=query_text,
        rendered_full=rendered_full,
        rendered_query=rendered_query,
        full_ids=full_ids,
        memory_ids=memory_ids,
        suffix_ids=suffix_ids,
        query_ids=query_ids,
        prefix_stable=prefix_stable,
        scored_target_id=scored,
        cue_positions=[i for i, tok in enumerate(memory_ids) if tok == binding.cue_token],
        answer_positions=[i for i, tok in enumerate(memory_ids) if tok == binding.answer_token],
        delimiter_positions=[i for i, tok in enumerate(memory_ids) if tok in delimiter_ids],
        final_prefill_positions=list(range(max(0, len(memory_ids) - 3), len(memory_ids))),
    )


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


def recovery_fraction(a: ProbeResult, b: ProbeResult, c: ProbeResult) -> float:
    denom = a.target_logprob - b.target_logprob
    numer = c.target_logprob - b.target_logprob
    if abs(denom) <= 1e-9:
        return 1.0 if numer > 0.0 else 0.0
    return float(numer / denom)


def score_controls(
    module: Any,
    tokenizer: Any,
    fixture: MemoryFixture,
    *,
    device: torch.device,
    donor: MemoryFixture | None = None,
    erase: bool = False,
    sham_same_binding: bool = False,
    keep_positions: list[int] | None = None,
    keep_layers: set[int] | None = None,
) -> dict[str, Any]:
    if not fixture.prefix_stable:
        raise InvalidConfigError(f"fixture {fixture.binding_id} is not prefix-stable")
    target = int(fixture.scored_target_id)
    logits_a = last_token_logits(module, fixture.full_ids, device=device)
    logits_b = last_token_logits(module, fixture.query_ids, device=device)
    source = donor or fixture
    mem_cache = capture_prefill_cache(module, source.memory_ids, device=device)
    if erase:
        mem_cache = empty_cache_like(mem_cache)
    if sham_same_binding:
        mem_cache = capture_prefill_cache(module, fixture.memory_ids, device=device)
    if keep_positions is not None:
        mem_cache = mask_cache_positions(mem_cache, keep_positions)
    if keep_layers is not None:
        mem_cache = mask_cache_layers(
            mem_cache, keep_layers=keep_layers, reference=empty_cache_like(mem_cache)
        )
    logits_c = forward_suffix_token_by_token(module, fixture.suffix_ids, mem_cache, device=device)
    probe_a = probe_logits(logits_a, target_id=target, tokenizer=tokenizer)
    probe_b = probe_logits(logits_b, target_id=target, tokenizer=tokenizer)
    diff = float((logits_a - logits_c).abs().max().item())
    probe_c = probe_logits(logits_c, target_id=target, tokenizer=tokenizer, diff_vs_a=diff)
    agree_a = int(probe_c.argmax_id == probe_a.argmax_id)
    return {
        "binding_id": fixture.binding_id,
        "slot": fixture.slot,
        "template_id": fixture.template_id,
        "position_policy": POSITION_POLICY_PRIMARY,
        "scored_target_id": target,
        "answer_token": fixture.answer_token,
        "control_a_target_logprob": probe_a.target_logprob,
        "control_b_target_logprob": probe_b.target_logprob,
        "transplant_target_logprob": probe_c.target_logprob,
        "lift_a_minus_b": probe_a.target_logprob - probe_b.target_logprob,
        "recovery_fraction": recovery_fraction(probe_a, probe_b, probe_c),
        "target_rank_a": probe_a.target_rank,
        "target_rank_b": probe_b.target_rank,
        "target_rank_c": probe_c.target_rank,
        "argmax_is_target_a": probe_a.argmax_is_target,
        "argmax_is_target_b": probe_b.argmax_is_target,
        "argmax_is_target_c": probe_c.argmax_is_target,
        "argmax_id_a": probe_a.argmax_id,
        "argmax_id_c": probe_c.argmax_id,
        "generated_answer_a": probe_a.generated_answer,
        "generated_answer_c": probe_c.generated_answer,
        "agree_c_with_a": agree_a,
        "max_abs_logit_diff_c_vs_a": diff,
        "transplant_matches_a": int(diff <= TRANSPLANT_A_MATCH_MAX_ABS_LOGIT_DIFF),
        "memory_len": len(fixture.memory_ids),
        "suffix_len": len(fixture.suffix_ids),
        "prefix_stable": int(fixture.prefix_stable),
    }


def mean_rate(rows: list[dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return float(sum(float(r[key]) for r in rows) / len(rows))


def full_context_task_qualified(rows: list[dict[str, Any]]) -> bool:
    if not rows:
        return False
    argmax_rate = mean_rate(rows, "argmax_is_target_a")
    mean_lift = mean_rate(rows, "lift_a_minus_b")
    return argmax_rate >= FULL_CONTEXT_ARGMAX_MIN and mean_lift >= FULL_CONTEXT_LIFT_MIN_NATS


def transplant_functionally_ok(rows: list[dict[str, Any]]) -> bool:
    if not rows:
        return False
    recovery = mean_rate(rows, "recovery_fraction")
    argmax_c = mean_rate(rows, "argmax_is_target_c")
    agree = mean_rate(rows, "agree_c_with_a")
    return (
        recovery >= TRANSPLANT_RECOVERY_MIN
        and argmax_c >= TRANSPLANT_ARGMAX_MIN
        and agree >= TRANSPLANT_AGREE_A_MIN
    )


def donor_specificity_pass(intact: dict[str, Any], controls: dict[str, dict[str, Any]]) -> bool:
    intact_lp = float(intact["transplant_target_logprob"])
    erase_lp = float(controls["erase"]["transplant_target_logprob"])
    wrong_lp = float(controls["wrong_valid_donor"]["transplant_target_logprob"])
    sham_lp = float(controls["sham"]["transplant_target_logprob"])
    unrelated_lp = float(controls["unrelated_donor"]["transplant_target_logprob"])
    ok = True
    if intact_lp <= erase_lp + 1e-6:
        ok = False
    if intact_lp <= wrong_lp + 1e-6:
        ok = False
    if abs(sham_lp - intact_lp) > 0.5:
        ok = False
    if intact_lp <= unrelated_lp + 1e-6:
        ok = False
    if (
        int(controls["wrong_valid_donor"]["argmax_is_target_c"]) == 1
        and int(intact["argmax_is_target_c"]) == 1
    ):
        if (
            float(controls["wrong_valid_donor"]["recovery_fraction"])
            >= float(intact["recovery_fraction"]) - 1e-6
        ):
            ok = False
    return ok


def rank_positions_by_restoration(
    module: Any,
    tokenizer: Any,
    fixture: MemoryFixture,
    *,
    device: torch.device,
) -> dict[str, Any]:
    cache = capture_prefill_cache(module, fixture.memory_ids, device=device)
    full = score_controls(module, tokenizer, fixture, device=device)
    full_lp = float(full["transplant_target_logprob"])
    rows: list[dict[str, Any]] = []
    scored: list[tuple[float, int, int]] = []
    for pos in range(len(fixture.memory_ids)):
        restored = mask_cache_positions(cache, [pos])
        logits = forward_suffix_token_by_token(module, fixture.suffix_ids, restored, device=device)
        probe = probe_logits(logits, target_id=fixture.scored_target_id, tokenizer=tokenizer)
        keep_all_but = [i for i in range(len(fixture.memory_ids)) if i != pos]
        deleted = mask_cache_positions(cache, keep_all_but)
        del_logits = forward_suffix_token_by_token(
            module, fixture.suffix_ids, deleted, device=device
        )
        del_probe = probe_logits(
            del_logits, target_id=fixture.scored_target_id, tokenizer=tokenizer
        )
        category = _position_category(pos, fixture)
        rows.append(
            {
                "binding_id": fixture.binding_id,
                "position": pos,
                "token_id": fixture.memory_ids[pos],
                "token_text": tokenizer.decode([fixture.memory_ids[pos]]),
                "category": category,
                "restoration_logprob": probe.target_logprob,
                "restoration_rank": probe.target_rank,
                "restoration_argmax": probe.argmax_is_target,
                "deletion_logprob": del_probe.target_logprob,
                "deletion_drop": full_lp - del_probe.target_logprob,
            }
        )
        scored.append((float(probe.target_logprob), -pos, pos))
    scored.sort(reverse=True)
    ranked = [pos for _, _, pos in scored]
    return {
        "binding_id": fixture.binding_id,
        "rows": rows,
        "ranked_positions": ranked,
        "algorithm": POSITION_SELECTION_ALGORITHM["id"],
    }


def _position_category(pos: int, fixture: MemoryFixture) -> str:
    if pos in fixture.cue_positions:
        return "cue"
    if pos in fixture.answer_positions:
        return "answer"
    if pos in fixture.delimiter_positions:
        return "delimiter"
    if pos in fixture.final_prefill_positions:
        return "final_prefill"
    return "other"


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
    full_lift_by_id: dict[str, float],
    donor_pass_rate: float,
) -> bool:
    if not rows:
        return False
    argmax_rate = mean_rate(rows, "argmax_is_target_c")
    retained: list[float] = []
    for row in rows:
        full_lift = float(full_lift_by_id.get(str(row["binding_id"]), 0.0))
        lift = float(row["transplant_target_logprob"]) - float(row["control_b_target_logprob"])
        if abs(full_lift) <= 1e-9:
            retained.append(1.0 if lift > 0.0 else 0.0)
        else:
            retained.append(lift / full_lift)
    retain_rate = float(sum(retained) / max(1, len(retained)))
    return (
        argmax_rate >= REDUCTION_ARGMAX_MIN
        and retain_rate >= REDUCTION_LIFT_RETAIN_MIN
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
            "functionally qualified real-Qwen K/V fits <=262144 bytes; authorize a subsequent "
            "compiler experiment: compact E -> qualifying native state"
        ),
        CLASS_B: (
            "functional real state exists and is reducible but remains over the POM ceiling; "
            "do not treat an unqualified 1-position state as in-budget evidence"
        ),
        CLASS_C: (
            "functional real cache exists but remains over budget and distributed; authorize "
            "EARLY_CONTINUOUS_MEMORY_TOKENS_V1 (bounded E -> shared static decompressor -> "
            "small ephemeral continuous token set -> frozen Qwen prefill -> Qwen-generated "
            "multilayer K/V -> current query). Do not implement that architecture in this run."
        ),
        CLASS_D: (
            "full-context association is competent but transplanted/reduced real K/V does not "
            "preserve the memory function"
        ),
        CLASS_E: (
            "no registered template reached the full-context nonce-task gate; do not infer "
            "anything about cache memory from an unqualified task"
        ),
        CLASS_F: "invalid position or cache protocol; repair before further memory-state claims",
    }
    authorize_compiler = primary == CLASS_A
    authorize_early_tokens = primary in {CLASS_B, CLASS_C}
    stop_free_kv = primary in {CLASS_C, CLASS_D, CLASS_E, CLASS_F}
    return {
        "primary": primary,
        "next": desc[primary],
        "authorize_compact_e_to_native_compiler": authorize_compiler,
        "authorize_early_continuous_memory_tokens_v1": authorize_early_tokens,
        "do_not_continue_free_kv_optimization": stop_free_kv and primary != CLASS_B,
        "do_not_implement_early_memory_token_architecture_in_this_run": True,
        "ri03_classification_unchanged": RI03_PRIMARY,
        "ri03_d01_classification_unchanged": RI03_D01_PRIMARY,
        "ri03_d02_classification_unchanged": RI03_D02_PRIMARY,
        "trained_reader": False,
        "trained_semantic_writer": False,
        "trained_governance": False,
        "used_compact_e": False,
        "scored_memorytrap": False,
        "opened_61000": False,
        "f12_implemented": False,
    }


def select_template_id(calibration_rows: list[dict[str, Any]]) -> str:
    best_id = PROMPT_TEMPLATES[0].template_id
    best: tuple[float, float, int] = (-1.0, -1e9, 99)
    for index, template in enumerate(PROMPT_TEMPLATES):
        rows = [r for r in calibration_rows if r["template_id"] == template.template_id]
        if not rows:
            continue
        argmax_rate = mean_rate(rows, "argmax_is_target_a")
        mean_lift = mean_rate(rows, "lift_a_minus_b")
        key = (argmax_rate, mean_lift, -index)
        if key > best:
            best = key
            best_id = template.template_id
    return best_id


def selected_template(template_id: str) -> PromptTemplate:
    return template_by_id(template_id)


def greedy_first_token(
    module: Any, ids: list[int], *, device: torch.device, tokenizer: Any
) -> dict[str, Any]:
    logits = last_token_logits(module, ids, device=device)
    token_id = int(logits.argmax().item())
    return {
        "token_id": token_id,
        "text": str(tokenizer.decode([token_id])),
    }
