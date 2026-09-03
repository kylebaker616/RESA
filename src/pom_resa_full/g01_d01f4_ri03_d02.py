"""G01-D01F4-RI03-D02: Real-Prefill K/V Transplant Positive Control.

Determines whether RI03 attention/cache integration can consume K/V that Qwen3-8B
itself generated during ordinary prefill.

Does not use compact E, train E->K/V bridge, semantic writer, governance,
score MemoryTrap, open 61000, or implement F12.

Preserves:
    RI03: NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED
    RI03-D01: DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED
"""

from __future__ import annotations

import csv
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_KV_HEADS, QWEN3_8B_LAYERS
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.oracle_payload import OracleBinding
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01_d01f4_ri03_d02_holdout import (
    ARGMAX_MAJORITY_MIN,
    LAYER_ABLATION_GROUPS,
    MEMORY_DELIMITER,
    MEMORY_TEMPLATE,
    POSITION_POLICY_PRIMARY,
    POSITION_POLICY_SECONDARY,
    QUERY_TEMPLATE,
    RECOVERY_FRAC_MIN,
    REDUCTION_RUNGS,
    TOKENIZATION_POLICY,
    TRANSPLANT_A_MATCH_MAX_ABS_LOGIT_DIFF,
)
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH
from pom_resa_full.g01_d01f4_ri02 import discover_report_commit as _discover_report_commit
from pom_resa_full.g01_d01f4_ri03 import CLASS_B as RI03_PRIMARY
from pom_resa_full.g01_d01f4_ri03 import DIR_NAME as RI03_DIR_NAME
from pom_resa_full.g01_d01f4_ri03_d01 import (
    CLASS_E as RI03_D01_PRIMARY,
    DIR_NAME as RI03_D01_DIR_NAME,
)
from pom_resa_full.paths import artifacts_dir, repo_root

WORK_PACKAGE = "G01-D01F4-RI03-D02"
DIR_NAME = "G01_D01F4_RI03_D02_Real_Prefill_KV_Transplant"

CLASS_A = "REAL_PREFILL_KV_TRANSPLANT_PASS_REDUCIBLE"
CLASS_B = "REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY"
CLASS_C = "REAL_PREFILL_KV_TRANSPLANT_POSITION_SENSITIVE"
CLASS_D = "REAL_PREFILL_KV_TRANSPLANT_INTERFACE_FAILURE"
CLASS_E = "REAL_PREFILL_KV_CAUSAL_EFFECT_NOT_DEMONSTRATED"
CLASS_F = "INVALID_CACHE_OR_POSITION_IMPLEMENTATION"

ALLOWED_CLASSES: tuple[str, ...] = (CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F)

RI03_D01_EVIDENCE_COMMIT = "6c9fb362a33fb2a8d485efe1525808c76bb53591"
RI03_D01_REPORT_SUBJECT = (
    "docs(G01-D01F4-RI03-D01): record direct native K/V state-existence autopsy"
)
RI03_EVIDENCE_COMMIT = "39385346431741963361b508fec2b4fcbf35a1a3"
RI03_REPORT_SUBJECT = "docs(G01-D01F4-RI03): record memory-derived kv qualification"

D01_V_NORM_CEILING = 5.155
D01_K_NORM_CEILING = 67.988

DECISION_RECORD_ID = "DR-2026-09-03-RESA-FULL-016"
DECISION_RECORD_RELPATH = (
    "docs/resa_full/DR-2026-09-03-RESA-FULL-016_Real_Prefill_KV_Transplant.md"
)


@dataclass(frozen=True)
class PrefillFixture:
    binding_id: str
    slot: int
    cue_token: int
    answer_token: int
    memory_text: str
    query_text: str
    combined_text: str
    memory_ids: list[int]
    query_ids: list[int]
    combined_ids: list[int]
    suffix_ids: list[int]
    prefix_stable: bool
    cue_positions: list[int]
    answer_positions: list[int]
    delimiter_positions: list[int]
    final_prefill_positions: list[int]


@dataclass
class ProbeResult:
    target_logprob: float
    target_rank: int
    argmax_id: int
    argmax_is_target: int
    generated_answer: str
    max_abs_logit_diff_vs_a: float | None = None


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def ri03_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / RI03_DIR_NAME


def ri03_d01_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / RI03_D01_DIR_NAME


def assert_ri03_d02_provenance() -> dict[str, str]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected branch {ADOPTED_8B_BRANCH}, found {branch}")

    head = _git("rev-parse", "HEAD")
    for label, commit in (
        ("ri03_evidence_commit", RI03_EVIDENCE_COMMIT),
        ("ri03_d01_evidence_commit", RI03_D01_EVIDENCE_COMMIT),
    ):
        try:
            _git("cat-file", "-t", commit)
        except Exception as exc:
            raise InvalidConfigError(f"{label} {commit} not in git history") from exc

    for path, expected, name in (
        (ri03_dir() / "scientific_classification.json", RI03_PRIMARY, "RI03"),
        (ri03_d01_dir() / "scientific_classification.json", RI03_D01_PRIMARY, "RI03-D01"),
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
    }


def assert_firewalls() -> None:
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 release freeze already triggered; RI03-D02 must not run")


def encode_plain(tokenizer: Any, text: str) -> list[int]:
    if TOKENIZATION_POLICY != "plain_text_add_special_tokens_false":
        raise InvalidConfigError(f"unsupported tokenization policy {TOKENIZATION_POLICY}")
    return list(tokenizer.encode(text, add_special_tokens=False))


def build_prefill_fixture(tokenizer: Any, binding: OracleBinding) -> PrefillFixture:
    cue_str = str(tokenizer.decode([int(binding.cue_token)]))
    ans_str = str(tokenizer.decode([int(binding.answer_token)]))
    memory_text = MEMORY_TEMPLATE.format(cue=cue_str, answer=ans_str)
    query_text = QUERY_TEMPLATE.format(cue=cue_str)
    combined_text = memory_text + query_text
    memory_ids = encode_plain(tokenizer, memory_text)
    query_ids = encode_plain(tokenizer, query_text)
    combined_ids = encode_plain(tokenizer, combined_text)
    prefix_stable = memory_ids == combined_ids[: len(memory_ids)]
    suffix_ids = combined_ids[len(memory_ids) :] if prefix_stable else []
    return PrefillFixture(
        binding_id=str(binding.id),
        slot=int(binding.slot),
        cue_token=int(binding.cue_token),
        answer_token=int(binding.answer_token),
        memory_text=memory_text,
        query_text=query_text,
        combined_text=combined_text,
        memory_ids=memory_ids,
        query_ids=query_ids,
        combined_ids=combined_ids,
        suffix_ids=suffix_ids,
        prefix_stable=prefix_stable,
        cue_positions=[i for i, t in enumerate(memory_ids) if t == binding.cue_token],
        answer_positions=[i for i, t in enumerate(memory_ids) if t == binding.answer_token],
        delimiter_positions=[
            i
            for i, t in enumerate(memory_ids)
            if t in set(encode_plain(tokenizer, MEMORY_DELIMITER))
        ],
        final_prefill_positions=list(range(max(0, len(memory_ids) - 3), len(memory_ids))),
    )


def capture_prefill_cache(module: Any, ids: list[int], *, device: torch.device) -> DynamicCache:
    with torch.no_grad():
        out = module(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=True)
    past = out.past_key_values
    if past is None:
        raise InvalidConfigError("prefill returned no past_key_values")
    return cast(DynamicCache, past)


def clone_cache(cache: DynamicCache) -> DynamicCache:
    out = DynamicCache()
    for layer_idx, layer in enumerate(cache.layers):
        out.update(layer.keys.clone(), layer.values.clone(), layer_idx)
    return out


def mask_cache_positions(cache: DynamicCache, keep_positions: list[int]) -> DynamicCache:
    out = DynamicCache()
    for layer_idx, layer in enumerate(cache.layers):
        k = layer.keys.clone()
        v = layer.values.clone()
        seq_len = int(k.shape[-2])
        mask = torch.zeros(seq_len, dtype=k.dtype, device=k.device)
        for pos in keep_positions:
            if 0 <= int(pos) < seq_len:
                mask[int(pos)] = 1
        view = mask.view(1, 1, -1, 1)
        out.update(k * view, v * view, layer_idx)
    return out


def empty_cache_like(cache: DynamicCache) -> DynamicCache:
    out = DynamicCache()
    for layer_idx, layer in enumerate(cache.layers):
        out.update(torch.zeros_like(layer.keys), torch.zeros_like(layer.values), layer_idx)
    return out


def permute_cache_positions(cache: DynamicCache, *, seed: int) -> tuple[DynamicCache, dict[int, int]]:
    seq_len = int(cache.layers[0].keys.shape[-2])
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    order = torch.randperm(seq_len, generator=generator).tolist()
    mapping = {src: int(dst) for dst, src in enumerate(order)}
    out = DynamicCache()
    for layer_idx, layer in enumerate(cache.layers):
        k = torch.zeros_like(layer.keys)
        v = torch.zeros_like(layer.values)
        for src, dst in mapping.items():
            k[:, :, dst, :] = layer.keys[:, :, src, :]
            v[:, :, dst, :] = layer.values[:, :, src, :]
        out.update(k, v, layer_idx)
    return out, mapping


def mask_cache_layers(
    cache: DynamicCache, *, keep_layers: set[int], reference: DynamicCache
) -> DynamicCache:
    out = DynamicCache()
    for layer_idx, layer in enumerate(cache.layers):
        if layer_idx in keep_layers:
            out.update(layer.keys.clone(), layer.values.clone(), layer_idx)
        else:
            ref = reference.layers[layer_idx]
            out.update(torch.zeros_like(ref.keys), torch.zeros_like(ref.values), layer_idx)
    return out


def forward_suffix_token_by_token(
    module: Any,
    suffix_ids: list[int],
    cache: DynamicCache,
    *,
    device: torch.device,
) -> torch.Tensor:
    logits: torch.Tensor | None = None
    past = cache
    with torch.no_grad():
        for token_id in suffix_ids:
            step = torch.tensor([[int(token_id)]], dtype=torch.long, device=device)
            out = module(input_ids=step, past_key_values=past, use_cache=True)
            past = cast(DynamicCache, out.past_key_values)
            logits = out.logits[0, 0].float()
    if logits is None:
        raise InvalidConfigError("suffix forward produced no logits")
    return logits


def probe_logits(
    logits: torch.Tensor,
    *,
    target_id: int,
    tokenizer: Any,
    diff_vs_a: float | None = None,
) -> ProbeResult:
    logp = F.log_softmax(logits, dim=-1)
    sorted_ids = logits.argsort(descending=True).tolist()
    rank = int(sorted_ids.index(int(target_id))) if int(target_id) in sorted_ids else -1
    argmax_id = int(logits.argmax().item())
    return ProbeResult(
        target_logprob=float(logp[int(target_id)].item()),
        target_rank=rank,
        argmax_id=argmax_id,
        argmax_is_target=int(argmax_id == int(target_id)),
        generated_answer=str(tokenizer.decode([argmax_id])),
        max_abs_logit_diff_vs_a=diff_vs_a,
    )


def kv_byte_size(cache: DynamicCache, *, positions: list[int] | None, layers: set[int] | None) -> dict[str, int]:
    k_bytes = 0
    v_bytes = 0
    n_layers = len(cache.layers)
    layer_set = layers if layers is not None else set(range(n_layers))
    for layer_idx, layer in enumerate(cache.layers):
        if layer_idx not in layer_set:
            continue
        k = layer.keys
        v = layer.values
        if positions is None:
            k_bytes += int(k.numel() * k.element_size())
            v_bytes += int(v.numel() * v.element_size())
        else:
            if not positions:
                continue
            idx = torch.tensor(positions, dtype=torch.long, device=k.device)
            k_sel = k.index_select(2, idx)
            v_sel = v.index_select(2, idx)
            k_bytes += int(k_sel.numel() * k_sel.element_size())
            v_bytes += int(v_sel.numel() * v_sel.element_size())
    return {
        "k_bytes": k_bytes,
        "v_bytes": v_bytes,
        "total_bytes": k_bytes + v_bytes,
        "layers": len(layer_set),
        "positions": len(positions) if positions is not None else int(cache.layers[0].keys.shape[-2]),
    }


def audit_d01_norm_conformance(d01_dir: Path) -> dict[str, Any]:
    """Record RI03-D01 DirectKVOpt norm correction without rewriting historical artifacts."""
    rows: list[dict[str, Any]] = []
    for name in ("task2_direct_v_opt.csv", "task3_direct_kv_opt.csv"):
        path = d01_dir / name
        if not path.is_file():
            continue
        with path.open(encoding="utf-8", newline="") as handle:
            for raw in csv.DictReader(handle):
                arm = "direct_v_opt" if "task2" in name else "direct_kv_opt"
                raw_norm = float(raw.get("v_norm", raw.get("k_norm", 0.0)) or 0.0)
                eff_v = float(raw.get("v_norm", 0.0) or 0.0)
                eff_k = float(raw.get("k_norm", eff_v) or 0.0) if arm == "direct_kv_opt" else None
                v_ceil = float(raw.get("v_norm_ceiling", D01_V_NORM_CEILING))
                k_ceil = float(raw.get("k_norm_ceiling", D01_K_NORM_CEILING))
                v_nonconforming = eff_v > v_ceil + 1e-6
                k_nonconforming = bool(eff_k is not None and eff_k > k_ceil + 1e-6)
                rows.append(
                    {
                        "source_csv": name,
                        "binding_id": raw.get("binding_id"),
                        "arm": arm,
                        "raw_parameter_norm": raw_norm,
                        "effective_injected_v_norm": eff_v,
                        "effective_injected_k_norm": eff_k,
                        "registered_v_norm_ceiling": v_ceil,
                        "registered_k_norm_ceiling": k_ceil,
                        "v_nonconforming": int(v_nonconforming),
                        "k_nonconforming": int(k_nonconforming),
                        "mechanically_nonconforming": int(v_nonconforming or k_nonconforming),
                    }
                )
    n_nonconforming = sum(int(r["mechanically_nonconforming"]) for r in rows)
    return {
        "attention_mass_correction": (
            "Attention mass 0.500 with one memory slot is an equal split between one "
            "memory column and one ordinary token, not the maximum possible memory attention."
        ),
        "norm_implementation_note": (
            "DirectKVOpt _clamp_to_envelope divides by max(1, norm/ceiling); optimized "
            "parameters may exceed the registered ceiling in raw_parameter_norm while still "
            "being clamped at injection."
        ),
        "d01_norm_bounded_interpretation_valid": n_nonconforming == 0,
        "mechanically_nonconforming_rows": n_nonconforming,
        "use_norm_bounded_interpretation_for_arms": {
            "direct_v_opt": not any(
                r["arm"] == "direct_v_opt" and r["mechanically_nonconforming"] for r in rows
            ),
            "direct_kv_opt": not any(
                r["arm"] == "direct_kv_opt" and r["mechanically_nonconforming"] for r in rows
            ),
        },
        "rows": rows,
    }


def _recovery_fraction(a: ProbeResult, b: ProbeResult, c: ProbeResult) -> float:
    denom = a.target_logprob - b.target_logprob
    numer = c.target_logprob - b.target_logprob
    if denom <= 1e-9:
        return 1.0 if numer > 0.0 else 0.0
    return float(numer / denom)


def run_primary_transplant_row(
    module: Any,
    tokenizer: Any,
    fixture: PrefillFixture,
    *,
    device: torch.device,
    position_policy: str,
    donor_fixture: PrefillFixture | None = None,
    erase: bool = False,
    sham_same_binding: bool = False,
    unrelated_donor: PrefillFixture | None = None,
) -> dict[str, Any]:
    if not fixture.prefix_stable:
        raise InvalidConfigError(f"fixture {fixture.binding_id} is not prefix-stable")

    with torch.no_grad():
        logits_a = module(
            input_ids=torch.tensor([fixture.combined_ids], dtype=torch.long, device=device),
            use_cache=False,
        ).logits[0, -1].float()
        logits_b = module(
            input_ids=torch.tensor([fixture.query_ids], dtype=torch.long, device=device),
            use_cache=False,
        ).logits[0, -1].float()

        source = donor_fixture or fixture
        if unrelated_donor is not None:
            source = unrelated_donor
        mem_cache = capture_prefill_cache(module, source.memory_ids, device=device)
        if erase:
            mem_cache = empty_cache_like(mem_cache)
        if sham_same_binding and donor_fixture is not None:
            mem_cache = capture_prefill_cache(module, fixture.memory_ids, device=device)

        if position_policy == POSITION_POLICY_PRIMARY:
            logits_c = forward_suffix_token_by_token(
                module, fixture.suffix_ids, mem_cache, device=device
            )
        elif position_policy == POSITION_POLICY_SECONDARY:
            from pom_resa_full.g01_d01f4_g00_d02 import render_chat_prompt
            from pom_resa_full.g01_d01f4_g00_d01_r01 import encode_text

            mem_render = render_chat_prompt(
                tokenizer, fixture.memory_text, enable_thinking=False
            )
            mem_ids = list(encode_text(tokenizer, mem_render))
            chat_cache = capture_prefill_cache(module, mem_ids, device=device)
            logits_c = forward_suffix_token_by_token(
                module,
                list(
                    encode_text(
                        tokenizer,
                        render_chat_prompt(tokenizer, fixture.query_text, enable_thinking=False),
                    )
                ),
                chat_cache,
                device=device,
            )
        else:
            raise InvalidConfigError(f"unknown position policy {position_policy}")

    probe_a = probe_logits(logits_a, target_id=fixture.answer_token, tokenizer=tokenizer)
    probe_b = probe_logits(logits_b, target_id=fixture.answer_token, tokenizer=tokenizer)
    diff = float((logits_a - logits_c).abs().max().item())
    probe_c = probe_logits(
        logits_c,
        target_id=fixture.answer_token,
        tokenizer=tokenizer,
        diff_vs_a=diff,
    )
    return {
        "binding_id": fixture.binding_id,
        "slot": fixture.slot,
        "position_policy": position_policy,
        "control_a_target_logprob": probe_a.target_logprob,
        "control_b_target_logprob": probe_b.target_logprob,
        "transplant_target_logprob": probe_c.target_logprob,
        "recovery_fraction": _recovery_fraction(probe_a, probe_b, probe_c),
        "target_rank_a": probe_a.target_rank,
        "target_rank_b": probe_b.target_rank,
        "target_rank_c": probe_c.target_rank,
        "argmax_is_target_a": probe_a.argmax_is_target,
        "argmax_is_target_b": probe_b.argmax_is_target,
        "argmax_is_target_c": probe_c.argmax_is_target,
        "generated_answer_c": probe_c.generated_answer,
        "max_abs_logit_diff_c_vs_a": diff,
        "transplant_matches_a": int(diff <= TRANSPLANT_A_MATCH_MAX_ABS_LOGIT_DIFF),
        "memory_len": len(fixture.memory_ids),
        "query_len": len(fixture.query_ids),
    }


def localize_positions(
    module: Any,
    tokenizer: Any,
    fixture: PrefillFixture,
    *,
    device: torch.device,
) -> dict[str, Any]:
    cache = capture_prefill_cache(module, fixture.memory_ids, device=device)
    baseline = run_primary_transplant_row(
        module, tokenizer, fixture, device=device, position_policy=POSITION_POLICY_PRIMARY
    )
    base_rank = int(baseline["target_rank_c"])
    candidate_sets = {
        "cue_positions": fixture.cue_positions,
        "answer_positions": fixture.answer_positions,
        "delimiter_positions": fixture.delimiter_positions,
        "final_prefill_positions": fixture.final_prefill_positions,
    }
    rows: list[dict[str, Any]] = []
    single_scores: list[tuple[int, int]] = []
    for pos in range(len(fixture.memory_ids)):
        masked = mask_cache_positions(cache, [pos])
        logits = forward_suffix_token_by_token(
            module, fixture.suffix_ids, masked, device=device
        )
        probe = probe_logits(logits, target_id=fixture.answer_token, tokenizer=tokenizer)
        single_scores.append((probe.target_rank, pos))
        rows.append(
            {
                "binding_id": fixture.binding_id,
                "position": pos,
                "token_id": fixture.memory_ids[pos],
                "token_text": tokenizer.decode([fixture.memory_ids[pos]]),
                "target_rank": probe.target_rank,
                "target_logprob": probe.target_logprob,
                "argmax_is_target": probe.argmax_is_target,
                "category": _position_category(pos, fixture),
            }
        )
    single_scores.sort()
    top_positions = [pos for _, pos in single_scores[:8]]
    cumulative: list[dict[str, Any]] = []
    retained: list[int] = []
    for rank_idx, pos in enumerate(top_positions, start=1):
        retained.append(pos)
        masked = mask_cache_positions(cache, retained)
        logits = forward_suffix_token_by_token(
            module, fixture.suffix_ids, masked, device=device
        )
        probe = probe_logits(logits, target_id=fixture.answer_token, tokenizer=tokenizer)
        cumulative.append(
            {
                "binding_id": fixture.binding_id,
                "n_positions": rank_idx,
                "positions": list(retained),
                "target_rank": probe.target_rank,
                "target_logprob": probe.target_logprob,
                "argmax_is_target": probe.argmax_is_target,
            }
        )
    set_rows: list[dict[str, Any]] = []
    for label, positions in candidate_sets.items():
        if not positions:
            continue
        masked = mask_cache_positions(cache, positions)
        logits = forward_suffix_token_by_token(
            module, fixture.suffix_ids, masked, device=device
        )
        probe = probe_logits(logits, target_id=fixture.answer_token, tokenizer=tokenizer)
        set_rows.append(
            {
                "binding_id": fixture.binding_id,
                "set_name": label,
                "positions": positions,
                "target_rank": probe.target_rank,
                "target_logprob": probe.target_logprob,
                "argmax_is_target": probe.argmax_is_target,
            }
        )
    return {
        "baseline_rank": base_rank,
        "single_position_rows": rows,
        "candidate_set_rows": set_rows,
        "cumulative_rows": cumulative,
        "top_causal_positions": top_positions,
    }


def _position_category(pos: int, fixture: PrefillFixture) -> str:
    if pos in fixture.cue_positions:
        return "cue"
    if pos in fixture.answer_positions:
        return "answer"
    if pos in fixture.delimiter_positions:
        return "delimiter"
    if pos in fixture.final_prefill_positions:
        return "final_prefill"
    return "other"


def run_reduction_rung(
    module: Any,
    tokenizer: Any,
    fixture: PrefillFixture,
    *,
    device: torch.device,
    rung: int | str,
    top_causal_positions: list[int],
) -> dict[str, Any]:
    cache = capture_prefill_cache(module, fixture.memory_ids, device=device)
    if rung == "full":
        keep = list(range(len(fixture.memory_ids)))
    elif rung == "top_causal":
        keep = list(top_causal_positions)
    else:
        keep = list(top_causal_positions[: int(rung)])
    masked = mask_cache_positions(cache, keep)
    logits = forward_suffix_token_by_token(module, fixture.suffix_ids, masked, device=device)
    probe = probe_logits(logits, target_id=fixture.answer_token, tokenizer=tokenizer)
    sizes = kv_byte_size(masked, positions=keep, layers=set(range(QWEN3_8B_LAYERS)))
    return {
        "binding_id": fixture.binding_id,
        "rung": str(rung),
        "positions": keep,
        "n_positions": len(keep),
        **sizes,
        "target_logprob": probe.target_logprob,
        "target_rank": probe.target_rank,
        "argmax_is_target": probe.argmax_is_target,
        "generated_answer": probe.generated_answer,
    }


def layer_groups(n_layers: int, *, high_causal_layers: list[int]) -> dict[str, set[int]]:
    late_start = n_layers // 2
    mid_start = n_layers // 3
    return {
        "all_layers": set(range(n_layers)),
        "late_half": set(range(late_start, n_layers)),
        "middle_late": set(range(mid_start, n_layers)),
        "top_causal_layers": set(high_causal_layers),
    }


def run_layer_ablation_row(
    module: Any,
    tokenizer: Any,
    fixture: PrefillFixture,
    *,
    device: torch.device,
    keep_positions: list[int],
    group_name: str,
    keep_layers: set[int],
) -> dict[str, Any]:
    full_cache = capture_prefill_cache(module, fixture.memory_ids, device=device)
    ref = empty_cache_like(full_cache)
    pos_cache = mask_cache_positions(full_cache, keep_positions)
    ablated = mask_cache_layers(pos_cache, keep_layers=keep_layers, reference=ref)
    logits = forward_suffix_token_by_token(module, fixture.suffix_ids, ablated, device=device)
    probe = probe_logits(logits, target_id=fixture.answer_token, tokenizer=tokenizer)
    sizes = kv_byte_size(ablated, positions=keep_positions, layers=keep_layers)
    return {
        "binding_id": fixture.binding_id,
        "layer_group": group_name,
        "layers": sorted(keep_layers),
        "n_layers": len(keep_layers),
        "positions": keep_positions,
        "n_positions": len(keep_positions),
        **sizes,
        "target_logprob": probe.target_logprob,
        "target_rank": probe.target_rank,
        "argmax_is_target": probe.argmax_is_target,
    }


def run_thinking_comparison(
    module: Any,
    tokenizer: Any,
    fixture: PrefillFixture,
    *,
    device: torch.device,
) -> list[dict[str, Any]]:
    from pom_resa_full.g01_d01f4_g00_d02 import render_chat_prompt
    from pom_resa_full.g01_d01f4_g00_d01_r01 import encode_text

    rows: list[dict[str, Any]] = []
    for runtime_name, thinking in (("direct_non_thinking", False), ("qualified_thinking", True)):
        mem_render = render_chat_prompt(tokenizer, fixture.memory_text, enable_thinking=thinking)
        query_render = render_chat_prompt(tokenizer, fixture.query_text, enable_thinking=thinking)
        mem_ids = list(encode_text(tokenizer, mem_render))
        query_ids = list(encode_text(tokenizer, query_render))
        combined_ids = list(encode_text(tokenizer, render_chat_prompt(
            tokenizer, fixture.combined_text, enable_thinking=thinking
        )))
        if mem_ids != combined_ids[: len(mem_ids)]:
            rows.append(
                {
                    "binding_id": fixture.binding_id,
                    "runtime": runtime_name,
                    "prefix_stable": 0,
                    "note": "chat_template_not_prefix_stable",
                }
            )
            continue
        cache = capture_prefill_cache(module, mem_ids, device=device)
        logits = forward_suffix_token_by_token(
            module, combined_ids[len(mem_ids) :], cache, device=device
        )
        probe = probe_logits(logits, target_id=fixture.answer_token, tokenizer=tokenizer)
        rows.append(
            {
                "binding_id": fixture.binding_id,
                "runtime": runtime_name,
                "enable_thinking": int(thinking),
                "prefix_stable": 1,
                "target_logprob": probe.target_logprob,
                "target_rank": probe.target_rank,
                "argmax_is_target": probe.argmax_is_target,
                "generated_answer": probe.generated_answer,
            }
        )
    return rows


def classify_primary(
    *,
    interface_ok: bool,
    causal_ok: bool,
    recovery_ok: bool,
    position_sensitive: bool,
    reduced_argmax_rate: float,
    full_argmax_rate: float,
    transplant_passed: bool,
) -> str:
    if not interface_ok:
        return CLASS_F
    if not causal_ok:
        return CLASS_E
    if not transplant_passed and position_sensitive:
        return CLASS_C
    if not transplant_passed:
        return CLASS_D
    if reduced_argmax_rate >= ARGMAX_MAJORITY_MIN:
        return CLASS_A
    if recovery_ok or full_argmax_rate > 0.0 or reduced_argmax_rate > 0.0:
        return CLASS_B
    return CLASS_D


def next_stage_for(primary: str) -> dict[str, Any]:
    desc: dict[str, str] = {
        CLASS_A: (
            "frozen Qwen consumes externally transplanted real K/V; reduced native note-state "
            "exists; next: determine whether bounded E can generate that representation"
        ),
        CLASS_B: (
            "frozen Qwen consumes transplanted native memory but useful representation is "
            "distributed; next: test early continuous memory tokens / learned decompressor"
        ),
        CLASS_C: (
            "reusable memory exists but position/seam handling is a first-class architectural "
            "requirement"
        ),
        CLASS_D: (
            "do not interpret RI03 or DirectKVOpt as evidence against frozen memory until cache "
            "integration is repaired"
        ),
        CLASS_E: (
            "even real Qwen-generated transplanted K/V does not preserve association under the "
            "registered protocol; perform architecture/protocol review"
        ),
        CLASS_F: (
            "invalid cache or position implementation; repair integration before further synthetic "
            "memory work"
        ),
    }
    return {
        "primary": primary,
        "next": desc.get(primary, "unknown"),
        "ri03_classification_unchanged": RI03_PRIMARY,
        "ri03_d01_classification_unchanged": RI03_D01_PRIMARY,
        "trained_semantic_writer": False,
        "trained_governance": False,
        "scored_memorytrap": False,
        "opened_61000": False,
        "f12_implemented": False,
    }
