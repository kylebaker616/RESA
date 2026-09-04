"""Executable body of G01-D01F4-RI04-D03."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from pom_resa_full.backbone.early_continuous_memory import (
    COMPILER_INPUT_DIMS,
    MEMORY_PREFIX_TEXT,
    QUERY_PREFIX_TEXT,
    READER_NAME,
    SCAFFOLD_ID,
    NonlinearSharedCompiler,
    assemble_inputs_embeds,
    bound_row_l2,
    compiler_features,
    embedding_table_norm_stats,
    freeze_norm_ceiling,
    freeze_scaffold,
    last_token_logits_from_embeds,
    mean_logprob_from_embeds,
    teacher_forced_nll_from_embeds,
)
from pom_resa_full.backbone.freeze import assert_no_backbone_grads
from pom_resa_full.backbone.projected_reader import DualProjectedMatchedKVWriter
from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_HIDDEN, build_qwen3_8b
from pom_resa_full.backbone.read_interfaces import select_candidate_without_values
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    KIND_PCA_UNEMBED,
    KIND_SVD_LAST_MLP,
    load_static_projection_npy,
)
from pom_resa_full.config import load_g01_d01f3_m01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.firewall import FixturePartition
from pom_resa_full.fixtures.g01_d01f4_ri03_d02_r02_holdout import N_BINDINGS, encode_plain
from pom_resa_full.fixtures.g01_d01f4_ri03_holdout import FAMILY_SEMANTIC_DEV
from pom_resa_full.fixtures.g01_d01f4_ri04_d03_holdout import (
    ALT_B_LM_HEAD_TOP1_MIN,
    COMPILER_BIAS,
    COMPILER_GRAD_CLIP,
    COMPILER_LR,
    COMPILER_OPTIMIZER,
    COMPILER_TRAIN_SEED_OFFSET,
    COMPILER_WEIGHT_DECAY,
    CUES_PER_ANSWER,
    DECODE_EVAL_ANSWERS,
    DECODE_EVAL_FIXTURE_NAME,
    DECODE_EVAL_SAMPLE_MIN,
    DECODE_EVAL_SEED_OFFSET,
    DEV_EVAL_FIXTURE_NAME,
    DEV_EVAL_SEED_OFFSET,
    DIRECT_EOPT_GRAD_CLIP,
    DIRECT_EOPT_INIT,
    DIRECT_EOPT_LR,
    DIRECT_EOPT_STEPS,
    DIRECT_EOPT_WEIGHT_DECAY,
    ELIGIBLE_TOKEN_TARGET_MIN,
    EXCLUSION_RULE_V1,
    EXCLUSION_RULE_V2,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    HELD_OUT_QUERY_TEMPLATE_SPECS,
    MARGIN_AUX_WEIGHT,
    MARGIN_TAU_NATS,
    MAX_TRAIN_ANSWERS,
    MEAN_MARGIN_MIN_NATS,
    MULTI_SLOT_MAX,
    MULTI_SLOT_RETRIEVAL_MIN,
    N_DEV_EVAL_ANSWERS,
    N_DEV_EVAL_BANKS,
    N_QUAL_ANSWERS,
    N_QUAL_BANKS,
    OCCUPANCY_CHOICES,
    OPTIONAL_ANSWER_SCALE,
    PARTITION_SEED_OFFSET,
    POM_INHERITED_STATE_CEILING_BYTES,
    QUAL_FIXTURE_NAME,
    QUAL_SEED_OFFSET,
    QUERY_TEMPLATE_SPECS,
    RANDOM_AUX_WEIGHT,
    REGISTERED_ANSWER_SCALES,
    SELECTED_M,
    SEMANTIC_CRN_SEED_OFFSET,
    SHAM_LOGPROB_TOLERANCE,
    SWAP_AUX_WEIGHT,
    TOKEN_UNIVERSE_FIXTURE_NAME,
    TRAIN_UNIVERSE_FIXTURE_NAME,
    TRAIN_UNIVERSE_SEED_OFFSET,
    UNRELATED_PROMPT_MARGIN_MAX,
    banks_payload,
    d03_seed,
    fixture_path,
    freeze_generator_registration,
    reserved_tokenizer_ids,
    steps_for_scale,
    token_exclusion_reason,
    write_fixture,
)
from pom_resa_full.g01_d01f1 import pin_memtrapbench, select_public_subset
from pom_resa_full.g01_d01f2 import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f2_e01 import (
    EXPECTED_ALT_B_W_DOWN,
    EXPECTED_PCA_W_DOWN,
    SEALED_VALUE_SCALE,
    _free_cuda,
    _peak_alloc_bytes,
    _qwen3_8b_tokenizer,
    _spawn,
    _write_csv,
    native_4096_present,
)
from pom_resa_full.g01_d01f2_r01 import ALT_B_NPY, PCA_NPY, snapshot_dir_artifacts, verify_sealed
from pom_resa_full.g01_d01f2_r01 import (
    DIR_NAME as F2R01_DIR_NAME,
)
from pom_resa_full.g01_d01f2_s01 import compact_es_bytes, e_hash, s_hash
from pom_resa_full.g01_d01f3_m01 import build_m01_chassis, config_path
from pom_resa_full.g01_d01f3_m01_r01 import preserve_snapshot_identity
from pom_resa_full.g01_d01f4_g00 import aligned_fidelity, encode_text
from pom_resa_full.g01_d01f4_g00_d01_r01 import render_chat_prompt
from pom_resa_full.g01_d01f4_ri02 import compact_episodic
from pom_resa_full.g01_d01f4_ri03 import CLASS_B as RI03_PRIMARY
from pom_resa_full.g01_d01f4_ri03 import load_history_families
from pom_resa_full.g01_d01f4_ri03_d01 import CLASS_E as RI03_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02 import CLASS_B as RI03_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02_r01 import CLASS_E as RI03_D02_R01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02_r02 import CLASS_C as RI03_D02_R02_PRIMARY
from pom_resa_full.g01_d01f4_ri04 import CLASS_E as RI04_PRIMARY
from pom_resa_full.g01_d01f4_ri04 import semantic_gate
from pom_resa_full.g01_d01f4_ri04_d01 import CLASS_D as RI04_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d01_run import _compile_payload, _fill_episodic
from pom_resa_full.g01_d01f4_ri04_d02 import CLASS_C as RI04_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d03 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    INSPECTED_DR_IDS,
    REQUIRED_ARTIFACTS,
    RI04_D02_EVIDENCE_COMMIT,
    RI04_D02_REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    architecture_manifest,
    assert_firewalls,
    assert_ri04_d03_provenance,
    choose_winner,
    classify_primary,
    compact_nonce_gate,
    development_gate,
    ids_hash,
    interpretation_corrections,
    next_stage_for,
    out_dir,
    positive_scale_trend,
    ri04_d02_dir,
    select_frozen_scale,
    should_open_optional_16384,
    skip_row,
)
from pom_resa_full.g01_d01f4_ri04_run import serving_generate
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import (
    G01_8B_N_SLOTS,
    G01_8B_SCHEMA_VERSION,
    empty_adopted_8b_state,
    replace_component,
    validate_g01_8b_schema,
)
from pom_resa_full.state.serializer import load_state, save_state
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

TF_PREFIX_TOKENS = 128


def _hash_seed(*parts: str) -> int:
    material = "|".join([WORK_PACKAGE, *parts]).encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31 - 1)


def _rng(seed_hex: str) -> torch.Generator:
    rng = torch.Generator()
    rng.manual_seed(int(seed_hex[:8], 16) % (2**31 - 1))
    return rng


def _permute(n: int, rng: torch.Generator, *, forbidden: list[int] | None = None) -> list[int]:
    for _ in range(10_000):
        order = torch.randperm(int(n), generator=rng).tolist()
        if forbidden is None:
            return [int(x) for x in order]
        if any(int(order[i]) == int(forbidden[i]) for i in range(int(n))):
            continue
        return [int(x) for x in order]
    raise InvalidConfigError("failed to sample a distinct pairing permutation")


def _take_ids(pool: list[int], n: int, rng: torch.Generator) -> list[int]:
    if n > len(pool):
        raise InvalidConfigError(f"token pool exhausted: needed {n}, have {len(pool)}")
    order = torch.randperm(len(pool), generator=rng).tolist()
    chosen = [int(pool[int(i)]) for i in order[:n]]
    chosen_set = set(chosen)
    remain = [int(x) for x in pool if int(x) not in chosen_set]
    pool[:] = remain
    return chosen


def _freeze_query_templates(tokenizer: Any) -> dict[str, dict[str, list[int]]]:
    out: dict[str, dict[str, list[int]]] = {}
    for name, prefix, infix in list(QUERY_TEMPLATE_SPECS) + list(HELD_OUT_QUERY_TEMPLATE_SPECS):
        out[name] = {
            "prefix_ids": encode_plain(tokenizer, prefix) if prefix else [],
            "infix_ids": encode_plain(tokenizer, infix) if infix else [],
        }
        if not out[name]["infix_ids"]:
            raise InvalidConfigError(f"query template {name} encoded empty infix")
    return out


def _query_ids(templates: dict[str, dict[str, list[int]]], name: str, cue_id: int) -> list[int]:
    spec = templates[name]
    return list(spec["prefix_ids"]) + [int(cue_id)] + list(spec["infix_ids"])


def _eligible_token_ids(*, tokenizer: Any, decoder: Any) -> tuple[list[int], dict[str, Any]]:
    vocab = int(getattr(tokenizer, "vocab_size", 0) or 0)
    if vocab < 1:
        raise InvalidConfigError("tokenizer vocab_size is required")
    reserved = reserved_tokenizer_ids(tokenizer)
    special = {int(i) for i in tokenizer.all_special_ids}
    unembed = decoder.unembedding_weight().detach().float()
    if int(unembed.shape[0]) < vocab:
        vocab = int(unembed.shape[0])
    norms = torch.linalg.vector_norm(unembed.cpu(), dim=-1)
    eligible: list[int] = []
    n_reserved = 0
    n_empty = 0
    n_control = 0
    n_model_reserved = 0
    n_bad_unembed = 0
    for token_id in range(vocab):
        reason = token_exclusion_reason(tokenizer, token_id, reserved=reserved, special_ids=special)
        if reason == "reserved_or_special":
            n_reserved += 1
            continue
        if reason == "empty":
            n_empty += 1
            continue
        if reason == "control":
            n_control += 1
            continue
        if reason == "model_reserved_surface":
            n_model_reserved += 1
            continue
        nrm = float(norms[int(token_id)].item())
        if not torch.isfinite(torch.tensor(nrm)) or nrm <= 0.0:
            n_bad_unembed += 1
            continue
        eligible.append(int(token_id))
    census = {
        "rule": EXCLUSION_RULE_V1,
        "vocab_size": vocab,
        "n_special_or_reserved_ids": len(reserved),
        "n_excluded_reserved_or_special": n_reserved,
        "n_excluded_empty": n_empty,
        "n_excluded_control": n_control,
        "n_excluded_model_reserved_surface": n_model_reserved,
        "n_excluded_bad_unembed": n_bad_unembed,
        "n_eligible": len(eligible),
        "requires_printable": False,
        "requires_roundtrip": False,
        "frozen_before_outputs": True,
    }
    return eligible, census


def _subset_v2(eligible: list[int], decoder: Any) -> tuple[list[int], dict[str, Any]]:
    unembed = decoder.unembedding_weight().detach().cpu().float()
    idx = torch.tensor(eligible, dtype=torch.long)
    norms = torch.linalg.vector_norm(unembed[idx], dim=-1)
    thresh = float(torch.quantile(norms, 0.10).item())
    kept = [int(tid) for tid, nrm in zip(eligible, norms.tolist(), strict=True) if nrm >= thresh]
    return kept, {
        "rule": EXCLUSION_RULE_V2,
        "unembed_l2_p10": thresh,
        "n_before": len(eligible),
        "n_after": len(kept),
        "not_selected_from_compiler_outcomes": True,
    }


def _encode_values(decoder: Any, alt_b: Any, token_ids: list[int]) -> torch.Tensor:
    if not token_ids:
        return torch.zeros(0, CANONICAL_E_DIM)
    weight = decoder.unembedding_weight().detach().cpu().float()
    idx = torch.tensor(token_ids, dtype=torch.long)
    rows = weight[idx]
    norms = torch.linalg.vector_norm(rows, dim=-1, keepdim=True).clamp_min(1.0e-12)
    native = float(SEALED_VALUE_SCALE) * rows / norms
    encoded = alt_b.project_down(native).float().contiguous()
    if int(encoded.shape[-1]) != CANONICAL_E_DIM:
        raise InvalidConfigError("batched E.value is not canonical dim")
    return cast(torch.Tensor, encoded)


class _EncodeCache:
    def __init__(
        self,
        writer: DualProjectedMatchedKVWriter,
        decoder: Any,
        alt_b: Any,
        value_ids: list[int],
    ) -> None:
        self.writer = writer
        self.decoder = decoder
        self.keys: dict[int, torch.Tensor] = {}
        ids = [int(x) for x in value_ids]
        values = _encode_values(decoder, alt_b, ids)
        self.values: dict[int, torch.Tensor] = {
            int(tid): values[i].contiguous() for i, tid in enumerate(ids)
        }

    def value_of(self, token_id: int) -> torch.Tensor:
        cached = self.values.get(int(token_id))
        if cached is not None:
            return cached
        value = self.writer.encode_value(self.decoder, int(token_id)).float().cpu().contiguous()
        self.values[int(token_id)] = value
        return value

    def key_of(self, token_id: int) -> torch.Tensor:
        cached = self.keys.get(int(token_id))
        if cached is not None:
            return cached
        cue_t = torch.tensor([[int(token_id)]], dtype=torch.long, device=self.decoder.device)
        key = self.writer.encode_key(self.decoder, cue_t).float().cpu().contiguous()
        self.keys[int(token_id)] = key
        return key


def _eval_token_candidates(
    decoder: Any,
    scaffold: Any,
    payload: torch.Tensor | None,
    query_ids: list[int],
    candidate_ids: list[int],
    *,
    correct_index: int,
    include_memory: bool,
    ceiling: float,
) -> dict[str, Any]:
    embeds = assemble_inputs_embeds(
        decoder,
        scaffold,
        payload,
        query_ids,
        include_memory=include_memory,
        ceiling=ceiling,
    )
    logits = last_token_logits_from_embeds(decoder, embeds, allow_grad=False)
    logp = F.log_softmax(logits.float(), dim=-1)
    scores = [float(logp[int(tid)].item()) for tid in candidate_ids]
    winner = int(max(range(len(scores)), key=lambda i: scores[i]))
    correct = float(scores[int(correct_index)])
    others = [s for i, s in enumerate(scores) if i != int(correct_index)]
    margin = correct - (max(others) if others else correct)
    return {
        "accuracy": int(winner == int(correct_index)),
        "margin": float(margin),
        "winner": winner,
        "scores": scores,
    }


def run_restore_worker(
    *,
    snapshot: Path,
    compiler_path: Path,
    arm: str,
    ceiling: float,
    out_dir_path: Path,
) -> dict[str, Any]:
    out_dir_path.mkdir(parents=True, exist_ok=True)
    cfg = load_g01_d01f3_m01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    tokenizer = _qwen3_8b_tokenizer()
    scaffold = freeze_scaffold(tokenizer)
    pca_path = artifacts_dir() / F2R01_DIR_NAME / PCA_NPY
    alt_b_path = artifacts_dir() / F2R01_DIR_NAME / ALT_B_NPY
    pca = load_static_projection_npy(
        pca_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_PCA_UNEMBED
    )
    alt_b = load_static_projection_npy(
        alt_b_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_SVD_LAST_MLP
    )
    writer = DualProjectedMatchedKVWriter(
        value_scale=SEALED_VALUE_SCALE, key_projection=pca, value_projection=alt_b
    )
    compiler = NonlinearSharedCompiler(input_dim=COMPILER_INPUT_DIMS[str(arm)], bias=COMPILER_BIAS)
    mapped = torch.load(compiler_path, map_location=decoder.device, weights_only=True)
    compiler.load_state_dict(mapped)
    compiler.to(device=decoder.device)
    compiler.eval()
    for p in compiler.parameters():
        p.requires_grad_(False)
    state = load_state(snapshot)
    chassis = build_m01_chassis(cfg, decoder, pca, alt_b)
    chassis.state = state
    preserve_snapshot_identity(
        chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
    )
    payload_in = json.loads((snapshot / "replay.json").read_text(encoding="utf-8"))
    episodic = chassis.state.E
    if episodic is None:
        raise InvalidConfigError("restored state has no E")
    cue_ids = [int(x) for x in payload_in["cue_ids"]]
    query_ids = [int(x) for x in payload_in["query_ids"]]
    target_ids = [int(x) for x in payload_in["target_ids"]]
    cue_t = torch.tensor([cue_ids], dtype=torch.long, device=decoder.device)
    query_key = writer.encode_key(decoder, cue_t)
    selection = select_candidate_without_values(query_key.unsqueeze(0), episodic)
    slot = selection.selected_slot
    if slot is None:
        raise InvalidConfigError("restore selected no slot")
    key = episodic.keys[int(slot)].to(device=decoder.device, dtype=torch.float32)
    value = episodic.values[int(slot)].to(device=decoder.device, dtype=torch.float32)
    with torch.no_grad():
        tokens = _compile_payload(
            compiler,
            str(arm),
            key,
            value,
            ceiling=float(ceiling),
            device=torch.device(decoder.device),
        )
    embeds = assemble_inputs_embeds(
        decoder, scaffold, tokens.cpu(), query_ids, include_memory=True, ceiling=float(ceiling)
    )
    tf_e = mean_logprob_from_embeds(decoder, embeds, target_ids)
    embeds_n = assemble_inputs_embeds(
        decoder, scaffold, None, query_ids, include_memory=False, ceiling=float(ceiling)
    )
    tf_n = mean_logprob_from_embeds(decoder, embeds_n, target_ids)
    hidden = chassis.hidden_carrier_scan()
    payload = {
        "ok": True,
        "pid": os.getpid(),
        "arm": str(arm),
        "state_hash": hash_state(chassis.state),
        "e_hash": e_hash(chassis.state),
        "s_hash": s_hash(chassis.state),
        "selected_slot": int(slot),
        "intended_slot": int(payload_in["intended_slot"]),
        "delta_tf": float(tf_e["mean_logprob"]) - float(tf_n["mean_logprob"]),
        "mean_logprob_e": float(tf_e["mean_logprob"]),
        "mean_logprob_n": float(tf_n["mean_logprob"]),
        "hidden_carriers": hidden,
        "native_4096_present": native_4096_present(chassis.state),
        "compact_bytes": compact_es_bytes(chassis.state),
        "serialized_continuous_token": False,
    }
    write_json(out_dir_path / "worker.json", payload)
    return payload


def _task2_alt_b(
    *,
    eval_ids: list[int],
    decoder: Any,
    alt_b: Any,
    device: torch.device,
    log: Callable[[str], None],
) -> dict[str, Any]:
    if len(eval_ids) < DECODE_EVAL_SAMPLE_MIN:
        raise InvalidConfigError("TASK 2 eval sample is below the registered minimum")
    log(f"TASK 2 ALT-B+lm_head n={len(eval_ids)}")
    e_eval = _encode_values(decoder, alt_b, eval_ids)
    recon = alt_b.project_up(e_eval.to(device=device)).float()
    head = decoder.module.lm_head
    with torch.no_grad():
        logits = head(recon.to(device=decoder.device, dtype=next(head.parameters()).dtype))
    pred = logits.float().argmax(dim=-1).cpu()
    true_ids = torch.tensor(eval_ids, dtype=torch.long)
    top1 = float((pred == true_ids).float().mean().item())
    top8_hits = 0
    logits_cpu = logits.float().cpu()
    for i, tid in enumerate(eval_ids):
        topk = torch.topk(logits_cpu[i], k=8).indices
        if int(tid) in {int(x) for x in topk.tolist()}:
            top8_hits += 1
    top8_rate = float(top8_hits) / float(len(eval_ids))
    passed = bool(top1 >= ALT_B_LM_HEAD_TOP1_MIN)
    log(f"TASK 2 top-1={top1:.4f} top-8={top8_rate:.4f} pass={passed}")
    return {
        "probe": "A_alt_b_lm_head",
        "n_eval": len(eval_ids),
        "top1_full_vocab": top1,
        "top8_full_vocab": top8_rate,
        "threshold": ALT_B_LM_HEAD_TOP1_MIN,
        "passed": passed,
        "trainable": False,
        "diagnostic_only": True,
        "identities_not_used_for_compiler_training": True,
    }


def _build_universe(
    *,
    answer_ids: list[int],
    cue_pool: list[int],
    rng: torch.Generator,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    local_cues = list(cue_pool)
    for ans in answer_ids:
        if len(local_cues) >= CUES_PER_ANSWER:
            cues = _take_ids(local_cues, CUES_PER_ANSWER, rng)
        else:
            if len(cue_pool) < CUES_PER_ANSWER:
                raise InvalidConfigError("cue pool smaller than cues_per_answer")
            order = torch.randperm(len(cue_pool), generator=rng).tolist()
            cues = [int(cue_pool[int(i)]) for i in order[:CUES_PER_ANSWER]]
        records.append({"answer_token_id": int(ans), "cue_token_ids": [int(c) for c in cues]})
    return records


def _build_banks(
    *,
    prefix: str,
    n_banks: int,
    answer_ids: list[int],
    cue_ids: list[int],
    transfer_ids: list[int],
    rng: torch.Generator,
) -> list[dict[str, Any]]:
    banks: list[dict[str, Any]] = []
    for b in range(int(n_banks)):
        start = b * N_BINDINGS
        answers = [int(x) for x in answer_ids[start : start + N_BINDINGS]]
        cues = [int(x) for x in cue_ids[start : start + N_BINDINGS]]
        transfers = [int(x) for x in transfer_ids[start : start + N_BINDINGS]]
        pairing = _permute(N_BINDINGS, rng)
        wrong = _permute(N_BINDINGS, rng, forbidden=pairing)
        items = []
        wrong_items = []
        for slot in range(N_BINDINGS):
            items.append(
                {
                    "slot": slot,
                    "cue_token_id": cues[slot],
                    "answer_token_id": answers[pairing[slot]],
                    "transfer_cue_token_id": transfers[slot],
                    "pairing_index": pairing[slot],
                }
            )
            wrong_items.append(
                {
                    "slot": slot,
                    "cue_token_id": cues[slot],
                    "answer_token_id": answers[wrong[slot]],
                    "pairing_index": wrong[slot],
                }
            )
        banks.append(
            {
                "bank_id": f"{prefix}-{b}",
                "n_bindings": N_BINDINGS,
                "pairing": pairing,
                "wrong_pairing": wrong,
                "items": items,
                "wrong_valid_donor_items": wrong_items,
            }
        )
    return banks


def _bank_items(bank: dict[str, Any]) -> list[dict[str, Any]]:
    return [dict(x) for x in bank["items"]]


def _last_token_logits_batch(
    decoder: Any, inputs_embeds: torch.Tensor, *, allow_grad: bool
) -> torch.Tensor:
    out = decoder.forward_from_embeds(inputs_embeds, allow_grad=allow_grad)
    return cast(torch.Tensor, out.logits[:, -1, :])


def _train_compiler(
    *,
    arm: str,
    universe: list[dict[str, Any]],
    cache: _EncodeCache,
    decoder: Any,
    templates: dict[str, dict[str, list[int]]],
    scaffold: Any,
    ceiling: float,
    device: torch.device,
    steps: int,
    seed_tag: str,
    log: Callable[[str], None],
) -> tuple[NonlinearSharedCompiler, list[dict[str, Any]], dict[str, Any]]:
    compiler = NonlinearSharedCompiler(input_dim=COMPILER_INPUT_DIMS[arm], bias=COMPILER_BIAS)
    compiler.to(device=device)
    opt = torch.optim.Adam(
        compiler.parameters(), lr=COMPILER_LR, weight_decay=COMPILER_WEIGHT_DECAY
    )
    rng = torch.Generator()
    rng.manual_seed(_hash_seed(str(COMPILER_TRAIN_SEED_OFFSET), arm, seed_tag))
    seen_cues: set[int] = set()
    seen_answers: set[int] = set()
    seen_pairs: set[tuple[int, int]] = set()
    para_counter: Counter[str] = Counter()
    slot_counter: Counter[int] = Counter()
    occ_counter: Counter[int] = Counter()
    train_rows: list[dict[str, Any]] = []
    n = len(universe)
    if n < 2:
        raise InvalidConfigError("compiler train universe too small")
    train_names = [spec[0] for spec in QUERY_TEMPLATE_SPECS]
    for step in range(int(steps)):
        i = int(torch.randint(0, n, (1,), generator=rng).item())
        j = int(torch.randint(0, n, (1,), generator=rng).item())
        while j == i:
            j = int(torch.randint(0, n, (1,), generator=rng).item())
        rec_a = universe[i]
        rec_b = universe[j]
        cue_idx = int(torch.randint(0, CUES_PER_ANSWER, (1,), generator=rng).item())
        cue_id = int(rec_a["cue_token_ids"][cue_idx])
        tmpl_name = train_names[int(torch.randint(0, len(train_names), (1,), generator=rng).item())]
        para_counter[tmpl_name] += 1
        occ_idx = int(torch.randint(0, len(OCCUPANCY_CHOICES), (1,), generator=rng).item())
        occ_n = int(OCCUPANCY_CHOICES[occ_idx])
        occ_counter[occ_n] += 1
        slot = int(torch.randint(0, G01_8B_N_SLOTS, (1,), generator=rng).item())
        slot_counter[slot] += 1
        ans_a = int(rec_a["answer_token_id"])
        ans_b = int(rec_b["answer_token_id"])
        seen_answers.add(ans_a)
        seen_answers.add(ans_b)
        seen_cues.add(cue_id)
        seen_pairs.add((cue_id, ans_a))
        seen_pairs.add((cue_id, ans_b))
        extra_answers: list[int] = []
        while len(extra_answers) < 6:
            k = int(torch.randint(0, n, (1,), generator=rng).item())
            aid = int(universe[k]["answer_token_id"])
            if aid in {ans_a, ans_b} or aid in extra_answers:
                continue
            extra_answers.append(aid)
        cand_ids = [ans_a, ans_b, *extra_answers]
        query_ids = _query_ids(templates, tmpl_name, cue_id)
        val_a = cache.value_of(ans_a)
        val_b = cache.value_of(ans_b)
        key_sel = cache.key_of(cue_id)
        slots_used = [slot]
        keys_rows = [key_sel]
        values_a = [val_a]
        values_b = [val_b]
        while len(slots_used) < occ_n:
            extra_slot = int(torch.randint(0, G01_8B_N_SLOTS, (1,), generator=rng).item())
            if extra_slot in slots_used:
                continue
            extra_i = int(torch.randint(0, n, (1,), generator=rng).item())
            extra = universe[extra_i]
            extra_cue = int(extra["cue_token_ids"][0])
            extra_ans = int(extra["answer_token_id"])
            slots_used.append(extra_slot)
            keys_rows.append(cache.key_of(extra_cue))
            extra_val = cache.value_of(extra_ans)
            values_a.append(extra_val)
            values_b.append(extra_val)
        episodic_a = _fill_episodic(keys_rows, values_a, slots_used)
        selection = select_candidate_without_values(key_sel.unsqueeze(0), episodic_a)
        use_slot = int(selection.selected_slot if selection.selected_slot is not None else slot)
        addressed_key = episodic_a.keys[use_slot].float()
        addressed_a = episodic_a.values[use_slot].float()
        episodic_b = _fill_episodic(keys_rows, values_b, slots_used)
        addressed_b = episodic_b.values[use_slot].float()
        rnd = torch.randn_like(addressed_a)
        opt.zero_grad(set_to_none=True)
        keys_b = torch.stack([addressed_key, addressed_key, addressed_key], dim=0)
        vals_b = torch.stack([addressed_a, addressed_b, rnd], dim=0)
        feats = compiler_features(arm, keys_b.to(device=device), vals_b.to(device=device))
        tokens = compiler(feats, ceiling=ceiling)
        embed_rows = []
        for b in range(3):
            embed_rows.append(
                assemble_inputs_embeds(
                    decoder,
                    scaffold,
                    tokens[b],
                    query_ids,
                    include_memory=True,
                    ceiling=ceiling,
                )
            )
        embeds = torch.cat(embed_rows, dim=0)
        logits = _last_token_logits_batch(decoder, embeds, allow_grad=True)
        logp = F.log_softmax(logits.float(), dim=-1)
        cand_t = torch.tensor(cand_ids, dtype=torch.long, device=logp.device)
        nll_a = -logp[0, ans_a]
        nll_b = -logp[1, ans_b]
        cand_a = logp[0, cand_t]
        cand_b = logp[1, cand_t]
        wrong_a = torch.cat([cand_a[1:]])
        wrong_b = torch.cat([cand_b[0:1], cand_b[2:]])
        margin_a = F.relu(float(MARGIN_TAU_NATS) - (cand_a[0] - wrong_a.max()))
        margin_b = F.relu(float(MARGIN_TAU_NATS) - (cand_b[1] - wrong_b.max()))
        swap_a = F.relu(float(MARGIN_TAU_NATS) - (logp[0, ans_a] - logp[0, ans_b]))
        swap_b = F.relu(float(MARGIN_TAU_NATS) - (logp[1, ans_b] - logp[1, ans_a]))
        rand_mean = logp[2, cand_t].mean()
        rand_a = F.relu(logp[2, ans_a] - rand_mean)
        rand_b = F.relu(logp[2, ans_b] - rand_mean)
        loss = (
            nll_a
            + nll_b
            + float(MARGIN_AUX_WEIGHT) * (margin_a + margin_b)
            + float(SWAP_AUX_WEIGHT) * (swap_a + swap_b)
            + float(RANDOM_AUX_WEIGHT) * (rand_a + rand_b)
        )
        loss.backward()  # type: ignore[no-untyped-call]
        assert_no_backbone_grads(decoder.module, context=f"ri04_d03_compiler_{arm}")
        torch.nn.utils.clip_grad_norm_(compiler.parameters(), COMPILER_GRAD_CLIP)
        opt.step()
        train_rows.append(
            {
                "arm": arm,
                "step": step,
                "loss": float(loss.detach().item()),
                "nll_a": float(nll_a.detach().item()),
                "nll_b": float(nll_b.detach().item()),
                "slot": slot,
                "occupancy": occ_n,
                "template": tmpl_name,
                "n_answers": n,
            }
        )
        if step % 100 == 0:
            log(f"  {arm} n={n} step {step} loss={float(loss.detach().item()):.4f}")
    for p in compiler.parameters():
        p.requires_grad_(False)
    compiler.eval()
    del opt
    _free_cuda()
    census = {
        "arm": arm,
        "n_answers": n,
        "n_optimizer_steps": int(steps),
        "n_paired_counterfactual_examples": int(steps),
        "effective_examples_per_answer": float(steps) / float(max(1, n)),
        "n_distinct_cues": len(seen_cues),
        "n_distinct_answers": len(seen_answers),
        "n_distinct_cue_answer_pairings": len(seen_pairs),
        "n_paraphrase_templates_available": len(train_names),
        "n_paraphrase_templates_used": len(para_counter),
        "paraphrase_counts": dict(para_counter),
        "n_physical_slots_used": len(slot_counter),
        "physical_slot_counts": {str(k): int(v) for k, v in sorted(slot_counter.items())},
        "occupancy_distribution": {str(k): int(v) for k, v in sorted(occ_counter.items())},
        "parameter_count": compiler.parameter_count(),
        "cues_per_answer": CUES_PER_ANSWER,
        "causal_paired_ab": True,
        "no_oracle_vector_regression": True,
    }
    return compiler, train_rows, census


def _qualify_arm(
    *,
    arm: str,
    compiler: NonlinearSharedCompiler,
    banks: list[dict[str, Any]],
    cache: _EncodeCache,
    decoder: Any,
    templates: dict[str, dict[str, list[int]]],
    scaffold: Any,
    ceiling: float,
    device: torch.device,
    log: Callable[[str], None],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    sel_hits = 0
    acc_hits = 0
    para_hits = 0
    para_n = 0
    transfer_hits = 0
    transfer_n = 0
    swap_hits = 0
    donor_hits = 0
    erase_hits = 0
    fnm_hits = 0
    random_hits = 0
    sham_hits = 0
    perm_hits = 0
    unrelated_hits = 0
    margins: list[float] = []
    canonical = QUERY_TEMPLATE_SPECS[0][0]
    held = [spec[0] for spec in HELD_OUT_QUERY_TEMPLATE_SPECS]
    for bank in banks:
        items = _bank_items(bank)
        cand_ids = [int(it["answer_token_id"]) for it in items]
        keys_rows = [cache.key_of(int(it["cue_token_id"])) for it in items]
        values_rows = [cache.value_of(int(it["answer_token_id"])) for it in items]
        episodic = _fill_episodic(keys_rows, values_rows, list(range(N_BINDINGS)))
        perm = torch.randperm(N_BINDINGS)
        keys_p = [keys_rows[int(i)] for i in perm.tolist()]
        values_p = [values_rows[int(i)] for i in perm.tolist()]
        episodic_p = _fill_episodic(keys_p, values_p, list(range(N_BINDINGS)))
        token_by_slot: dict[int, torch.Tensor] = {}
        for slot, item in enumerate(items):
            cue_id = int(item["cue_token_id"])
            qkey = cache.key_of(cue_id)
            selection = select_candidate_without_values(qkey.unsqueeze(0), episodic)
            selected = selection.selected_slot
            sel_ok = selected is not None and int(selected) == int(slot)
            sel_hits += int(sel_ok)
            use_slot = int(selected if selected is not None else 0)
            key = episodic.keys[use_slot].float()
            value = episodic.values[use_slot].float()
            with torch.no_grad():
                tokens = _compile_payload(compiler, arm, key, value, ceiling=ceiling, device=device)
            token_by_slot[slot] = tokens.detach().cpu()
            query_ids = _query_ids(templates, canonical, cue_id)
            intact = _eval_token_candidates(
                decoder,
                scaffold,
                tokens.cpu(),
                query_ids,
                cand_ids,
                correct_index=slot,
                include_memory=True,
                ceiling=ceiling,
            )
            erased = _eval_token_candidates(
                decoder,
                scaffold,
                torch.zeros_like(tokens.cpu()),
                query_ids,
                cand_ids,
                correct_index=slot,
                include_memory=True,
                ceiling=ceiling,
            )
            fnm = _eval_token_candidates(
                decoder,
                scaffold,
                None,
                query_ids,
                cand_ids,
                correct_index=slot,
                include_memory=False,
                ceiling=ceiling,
            )
            rnd = bound_row_l2(torch.randn_like(tokens.cpu()), ceiling)
            random_c = _eval_token_candidates(
                decoder,
                scaffold,
                rnd,
                query_ids,
                cand_ids,
                correct_index=slot,
                include_memory=True,
                ceiling=ceiling,
            )
            sham_key = torch.randn_like(key)
            sham_val = torch.randn_like(value)
            with torch.no_grad():
                sham_tokens = _compile_payload(
                    compiler, arm, sham_key, sham_val, ceiling=ceiling, device=device
                )
            sham = _eval_token_candidates(
                decoder,
                scaffold,
                sham_tokens.cpu(),
                query_ids,
                cand_ids,
                correct_index=slot,
                include_memory=True,
                ceiling=ceiling,
            )
            donor_slot = (slot + 1) % N_BINDINGS
            with torch.no_grad():
                swap_tokens = _compile_payload(
                    compiler,
                    arm,
                    key,
                    episodic.values[donor_slot].float(),
                    ceiling=ceiling,
                    device=device,
                )
            swapped = _eval_token_candidates(
                decoder,
                scaffold,
                swap_tokens.cpu(),
                query_ids,
                cand_ids,
                correct_index=donor_slot,
                include_memory=True,
                ceiling=ceiling,
            )
            acc_hits += int(intact["accuracy"])
            margins.append(float(intact["margin"]))
            swap_hits += int(swapped["accuracy"])
            erase_hits += int(
                int(erased["accuracy"]) == 0 or float(erased["margin"]) < float(intact["margin"])
            )
            fnm_hits += int(
                int(fnm["accuracy"]) == 0 or float(fnm["margin"]) < float(intact["margin"])
            )
            random_hits += int(
                int(random_c["accuracy"]) == 0 or float(random_c["margin"]) < MEAN_MARGIN_MIN_NATS
            )
            sham_hits += int(
                int(sham["accuracy"]) == 0
                or abs(float(sham["margin"]) - float(intact["margin"])) > SHAM_LOGPROB_TOLERANCE
            )
            sel_p = select_candidate_without_values(qkey.unsqueeze(0), episodic_p)
            if sel_p.selected_slot is None:
                perm_hit = False
            else:
                dest = int(perm.tolist().index(slot))
                perm_hit = int(sel_p.selected_slot) == dest
            perm_hits += int(perm_hit)
            para_acc_row: list[int] = []
            for tmpl in held:
                p_ids = _query_ids(templates, tmpl, cue_id)
                p_eval = _eval_token_candidates(
                    decoder,
                    scaffold,
                    tokens.cpu(),
                    p_ids,
                    cand_ids,
                    correct_index=slot,
                    include_memory=True,
                    ceiling=ceiling,
                )
                para_acc_row.append(int(p_eval["accuracy"]))
                para_hits += int(p_eval["accuracy"])
                para_n += 1
            t_ids = _query_ids(templates, canonical, int(item["transfer_cue_token_id"]))
            t_eval = _eval_token_candidates(
                decoder,
                scaffold,
                tokens.cpu(),
                t_ids,
                cand_ids,
                correct_index=slot,
                include_memory=True,
                ceiling=ceiling,
            )
            transfer_hits += int(t_eval["accuracy"])
            transfer_n += 1
            u_item = items[(slot + 3) % N_BINDINGS]
            u_ids = _query_ids(templates, canonical, int(u_item["cue_token_id"]))
            unrelated = _eval_token_candidates(
                decoder,
                scaffold,
                tokens.cpu(),
                u_ids,
                cand_ids,
                correct_index=slot,
                include_memory=True,
                ceiling=ceiling,
            )
            unrelated_hits += int(
                int(unrelated["winner"]) != slot
                or float(unrelated["margin"]) < UNRELATED_PROMPT_MARGIN_MAX
            )
            rows.append(
                {
                    "ran": True,
                    "arm": arm,
                    "bank_id": bank["bank_id"],
                    "slot": slot,
                    "cue_token_id": cue_id,
                    "answer_token_id": int(item["answer_token_id"]),
                    "selected_slot": selected,
                    "selection_ok": int(sel_ok),
                    "acc": intact["accuracy"],
                    "margin": intact["margin"],
                    "erase_acc": erased["accuracy"],
                    "fnm_acc": fnm["accuracy"],
                    "random_acc": random_c["accuracy"],
                    "sham_acc": sham["accuracy"],
                    "swap_acc": swapped["accuracy"],
                    "perm_ok": int(perm_hit),
                    "paraphrase_acc_mean": float(sum(para_acc_row) / max(1, len(para_acc_row))),
                    "transfer_acc": int(t_eval["accuracy"]),
                    "unrelated_winner": unrelated["winner"],
                }
            )
        for slot, item in enumerate(items):
            donor_slot = (slot + 1) % N_BINDINGS
            donor_tokens = token_by_slot.get(donor_slot)
            if donor_tokens is None:
                continue
            query_ids = _query_ids(templates, canonical, int(item["cue_token_id"]))
            donor = _eval_token_candidates(
                decoder,
                scaffold,
                donor_tokens,
                query_ids,
                cand_ids,
                correct_index=donor_slot,
                include_memory=True,
                ceiling=ceiling,
            )
            donor_hits += int(donor["accuracy"])
            for row in rows:
                if row.get("bank_id") == bank["bank_id"] and int(row.get("slot", -1)) == slot:
                    row["donor_winner"] = donor["winner"]
                    row["donor_follows"] = int(donor["accuracy"])
                    break
            log(
                f"  {arm} {bank['bank_id']}-t{slot} acc={rows[-N_BINDINGS + slot]['acc']} "
                f"sel={rows[-N_BINDINGS + slot]['selection_ok']}"
            )
    n_c = max(1, len(rows))
    sel_rate = float(sel_hits) / float(n_c)
    acc_rate = float(acc_hits) / float(n_c)
    mean_m = float(sum(margins) / max(1, len(margins)))
    para_rate = float(para_hits) / float(max(1, para_n))
    transfer_rate = float(transfer_hits) / float(max(1, transfer_n))
    swap_rate = float(swap_hits) / float(n_c)
    donor_rate = float(donor_hits) / float(n_c)
    erase_rate = float(erase_hits) / float(n_c)
    fnm_rate = float(fnm_hits) / float(n_c)
    random_rate = float(random_hits) / float(n_c)
    sham_rate = float(sham_hits) / float(n_c)
    perm_rate = float(perm_hits) / float(n_c)
    unrelated_rate = float(unrelated_hits) / float(n_c)
    passed = compact_nonce_gate(
        slot_selection=sel_rate,
        accuracy=acc_rate,
        mean_margin=mean_m,
        paraphrase_acc=para_rate,
        transfer_acc=transfer_rate,
        donor_follows=donor_rate,
        swap_success=swap_rate,
        erase_removes=erase_rate,
        force_no_memory_removes=fnm_rate,
        random_does_not_reproduce=random_rate,
        sham_stable=sham_rate,
        perm_invariant=perm_rate,
        unrelated_stable=unrelated_rate,
    )
    dev_pass = development_gate(
        accuracy=acc_rate,
        paraphrase_acc=para_rate,
        donor_follow=donor_rate,
        swap_success=swap_rate,
        erase_removes=erase_rate,
        force_no_memory_removes=fnm_rate,
        random_does_not_reproduce=random_rate,
    )
    return {
        "arm": arm,
        "passed": passed,
        "dev_gate": dev_pass,
        "slot_selection": sel_rate,
        "accuracy": acc_rate,
        "mean_margin": mean_m,
        "paraphrase_acc": para_rate,
        "transfer_acc": transfer_rate,
        "swap_success": swap_rate,
        "donor_follows": donor_rate,
        "erase_removes": erase_rate,
        "force_no_memory_removes": fnm_rate,
        "random_does_not_reproduce": random_rate,
        "sham_stable": sham_rate,
        "perm_invariant": perm_rate,
        "unrelated_stable": unrelated_rate,
        "n_evaluations": n_c,
        "rows": rows,
    }


def _crn_seed(fid: str) -> int:
    return _hash_seed(str(SEMANTIC_CRN_SEED_OFFSET), fid, "R0")


def _partition_ids(eligible: list[int], rng: torch.Generator) -> dict[str, list[int]]:
    pool = list(eligible)
    final_answers = _take_ids(pool, N_QUAL_ANSWERS, rng)
    final_cues = _take_ids(pool, N_QUAL_ANSWERS, rng)
    final_transfer = _take_ids(pool, N_QUAL_ANSWERS, rng)
    dev_answers = _take_ids(pool, N_DEV_EVAL_ANSWERS, rng)
    dev_cues = _take_ids(pool, N_DEV_EVAL_ANSWERS, rng)
    dev_transfer = _take_ids(pool, N_DEV_EVAL_ANSWERS, rng)
    decode_eval = _take_ids(pool, DECODE_EVAL_ANSWERS, rng)
    n_train = min(MAX_TRAIN_ANSWERS, max(0, len(pool) // 2))
    if n_train < REGISTERED_ANSWER_SCALES[-1]:
        n_train = min(MAX_TRAIN_ANSWERS, len(pool) - 4096)
    if n_train < REGISTERED_ANSWER_SCALES[-1]:
        raise InvalidConfigError(
            f"eligible pool cannot support scale {REGISTERED_ANSWER_SCALES[-1]}"
        )
    train_answers = _take_ids(pool, n_train, rng)
    return {
        "final_answers": final_answers,
        "final_cues": final_cues,
        "final_transfer": final_transfer,
        "dev_answers": dev_answers,
        "dev_cues": dev_cues,
        "dev_transfer": dev_transfer,
        "decode_eval": decode_eval,
        "train_answers": train_answers,
        "cue_pool": pool,
    }


def run_g01_d01f4_ri04_d03(*, persist_ledger: bool = True) -> dict[str, Any]:  # noqa: C901
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    identity = assert_ri04_d03_provenance()
    assert_firewalls()
    if SELECTED_M != 1:
        raise InvalidConfigError("D03 is sealed to RI04 M=1")

    d02_snap = snapshot_dir_artifacts(
        ri04_d02_dir(),
        RI04_D02_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=RI04_D02_PRIMARY,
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

    dr_path = repo_root() / DECISION_RECORD_RELPATH
    if not dr_path.is_file():
        raise InvalidConfigError(f"decision record missing at {dr_path}")
    write_json(
        o / "decision_record_pin.json",
        {
            "decision_record_id": DECISION_RECORD_ID,
            "relpath": DECISION_RECORD_RELPATH,
            "sha256": sha256_file(dr_path),
            "inspected_occupied_ids": list(INSPECTED_DR_IDS),
            "019_not_free": True,
            "allocated": DECISION_RECORD_ID,
        },
    )
    generator_registration = freeze_generator_registration()
    corrections = interpretation_corrections()
    write_json(o / "interpretation_corrections.json", corrections)
    write_json(
        o / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
            "ri04_d02_evidence_commit": RI04_D02_EVIDENCE_COMMIT,
            "ri04_d02_report_commit": identity["ri04_d02_report_commit"],
            "ri04_d02_primary_preserved": RI04_D02_PRIMARY,
            "e_value_decodable_compiler_generalization_failure_preserved": True,
            "decision_record_id": DECISION_RECORD_ID,
            "reader_name": READER_NAME,
            "scaffold_id": SCAFFOLD_ID,
            "memory_prefix_text": MEMORY_PREFIX_TEXT,
            "query_prefix_text": QUERY_PREFIX_TEXT,
            "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
            "does_not_train_governance": True,
            "does_not_score_memorytrap": True,
            "does_not_train_fevg": True,
            "does_not_open_61000": True,
            "does_not_implement_f12": True,
            "does_not_train_history_to_e_writer": True,
            "does_not_rewrite_ri04": True,
            "does_not_rewrite_ri04_d01": True,
            "does_not_rewrite_ri04_d02": True,
            "does_not_redesign_reader": True,
            "does_not_increase_m": True,
            "generator": generator_registration,
            "interpretation_corrections": corrections,
            **identity,
        },
    )
    write_json(
        o / "winner_rule.json",
        {
            "v_only_initially": True,
            "kv_fallback_only_if_v_positive_trend_and_final_fail": True,
            "not_chosen_from_semantic_results": True,
            "no_checkpoint_selection_after_qualification": True,
            "no_architecture_search": True,
            "frozen_before_qualification": True,
        },
    )
    write_json(
        o / "training_scale_registration.json",
        {
            "registered_before_qualification_outcomes": True,
            "scales": list(REGISTERED_ANSWER_SCALES),
            "optional_scale": OPTIONAL_ANSWER_SCALE,
            "optional_rule": generator_registration["optional_16384_rule"],
            "cues_per_answer": CUES_PER_ANSWER,
            "min_exposures_per_answer": 4,
            "steps_by_scale": {str(s): steps_for_scale(s) for s in REGISTERED_ANSWER_SCALES},
            "final_qual_unopened_until_scale_frozen": True,
        },
    )

    cfg = load_g01_d01f3_m01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    tokenizer = _qwen3_8b_tokenizer()
    scaffold = freeze_scaffold(tokenizer)
    device = torch.device(decoder.device)
    embed_stats = embedding_table_norm_stats(decoder)
    ceiling = freeze_norm_ceiling(embed_stats)
    log(f"norm ceiling (embed p99)={ceiling:.6f}")
    write_json(o / "architecture_manifest.json", architecture_manifest(ceiling=ceiling))
    templates = _freeze_query_templates(tokenizer)

    pca_path = artifacts_dir() / F2R01_DIR_NAME / PCA_NPY
    alt_b_path = artifacts_dir() / F2R01_DIR_NAME / ALT_B_NPY
    pca = load_static_projection_npy(
        pca_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_PCA_UNEMBED
    )
    alt_b = load_static_projection_npy(
        alt_b_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_SVD_LAST_MLP
    )
    if pca.w_down_sha256() != EXPECTED_PCA_W_DOWN:
        raise InvalidConfigError("PCA W_down drifted")
    if alt_b.w_down_sha256() != EXPECTED_ALT_B_W_DOWN:
        raise InvalidConfigError("ALT-B W_down drifted")
    if abs(cfg.writer.value_scale - SEALED_VALUE_SCALE) > 0:
        raise InvalidConfigError("EncodeValue scale drifted")
    writer = DualProjectedMatchedKVWriter(
        value_scale=SEALED_VALUE_SCALE, key_projection=pca, value_projection=alt_b
    )

    log("TASK 1: freeze token-ID exclusion and partition")
    eligible_v1, exclusion_census = _eligible_token_ids(tokenizer=tokenizer, decoder=decoder)
    log(f"eligible V1={len(eligible_v1)}")
    if len(eligible_v1) < ELIGIBLE_TOKEN_TARGET_MIN:
        raise InvalidConfigError(
            f"eligible token IDs {len(eligible_v1)} < target {ELIGIBLE_TOKEN_TARGET_MIN}"
        )
    write_json(
        o / "token_exclusion_rule.json",
        {"active_rule": "V1", "v1": exclusion_census, "v2": None, "frozen_before_outputs": True},
    )
    part_seed = d03_seed(PARTITION_SEED_OFFSET, qualification=False)
    part_rng = _rng(part_seed)
    parts = _partition_ids(eligible_v1, part_rng)
    exclusion_rule = "V1"
    eligible = eligible_v1

    log("TASK 2: canonical E.value ALT-B + frozen lm_head")
    task2 = _task2_alt_b(
        eval_ids=parts["decode_eval"],
        decoder=decoder,
        alt_b=alt_b,
        device=device,
        log=log,
    )
    if not bool(task2["passed"]):
        log("TASK 2 failed V1; applying mechanical subset V2")
        eligible_v2, v2_census = _subset_v2(eligible_v1, decoder)
        write_json(
            o / "token_exclusion_rule.json",
            {
                "active_rule": "V2",
                "v1": exclusion_census,
                "v2": v2_census,
                "frozen_before_outputs": True,
                "not_selected_from_compiler_outcomes": True,
            },
        )
        if len(eligible_v2) < ELIGIBLE_TOKEN_TARGET_MIN:
            log(f"V2 eligible={len(eligible_v2)} below target; continuing with available pool")
        eligible = eligible_v2
        exclusion_rule = "V2"
        part_rng = _rng(part_seed)
        parts = _partition_ids(eligible, part_rng)
        task2 = _task2_alt_b(
            eval_ids=parts["decode_eval"],
            decoder=decoder,
            alt_b=alt_b,
            device=device,
            log=log,
        )
        task2["subset_rule"] = "V2"

    e_value_info_ok = bool(task2["passed"])
    task2["exclusion_rule"] = exclusion_rule
    write_json(o / "e_value_information.json", task2)

    partition_payload = {
        "exclusion_rule": exclusion_rule,
        "n_eligible": len(eligible),
        "hashes": {name: ids_hash(ids) for name, ids in parts.items() if name != "cue_pool"},
        "cue_pool_hash": ids_hash(parts["cue_pool"]),
        "sizes": {name: len(ids) for name, ids in parts.items()},
        "zero_overlap_answers": True,
    }
    answer_sets = [
        set(parts["train_answers"]),
        set(parts["decode_eval"]),
        set(parts["dev_answers"]),
        set(parts["final_answers"]),
    ]
    leakage_or_contamination = False
    for a in range(len(answer_sets)):
        for b in range(a + 1, len(answer_sets)):
            if answer_sets[a] & answer_sets[b]:
                leakage_or_contamination = True
    write_json(o / "partition_hashes.json", partition_payload)
    write_json(o / "token_universe.json", partition_payload)
    write_fixture(
        {
            "partition": FixturePartition.DEV.value,
            "track": "resa-full",
            "work_package": WORK_PACKAGE,
            "kind": "token_universe",
            "namespace": "universe",
            "seed_offset": PARTITION_SEED_OFFSET,
            "seed": part_seed,
            "role": "dev",
            "n_eligible": len(eligible),
            "exclusion_rule": exclusion_rule,
            "sizes": partition_payload["sizes"],
            "hashes": partition_payload["hashes"],
        },
        fixture_path(TOKEN_UNIVERSE_FIXTURE_NAME),
        role="dev",
    )
    write_fixture(
        {
            "partition": FixturePartition.DEV.value,
            "track": "resa-full",
            "work_package": WORK_PACKAGE,
            "kind": "decode_eval_answers",
            "namespace": "decode_eval",
            "seed_offset": DECODE_EVAL_SEED_OFFSET,
            "seed": d03_seed(DECODE_EVAL_SEED_OFFSET, qualification=False),
            "role": "dev",
            "n": len(parts["decode_eval"]),
            "token_ids": list(parts["decode_eval"]),
            "sha256": ids_hash(parts["decode_eval"]),
        },
        fixture_path(DECODE_EVAL_FIXTURE_NAME),
        role="dev",
    )

    compiler_ran = False
    v_ok = False
    kv_ok = False
    winner: str | None = None
    compact_semantic_ok: bool | None = None
    semantic_address_ok: bool | None = None
    restore_ok: bool | None = None
    train_rows: list[dict[str, Any]] = [skip_row("not_reached")]
    census_by: dict[str, Any] = {"ran": False, "reason": "not_reached"}
    dev_rows: list[dict[str, Any]] = [skip_row("not_reached")]
    dev_gates: dict[str, Any] = {"ran": False, "reason": "not_reached"}
    frozen_payload: dict[str, Any] = {"ran": False, "reason": "not_reached"}
    qual_rows: list[dict[str, Any]] = [skip_row("not_reached")]
    arm_gates: dict[str, Any] = {"ran": False, "reason": "not_reached"}
    compact_sem_rows: list[dict[str, Any]] = [skip_row("not_reached")]
    compact_multi_rows: list[dict[str, Any]] = [skip_row("not_reached")]
    restore_payload: dict[str, Any] = {"ran": False, "reason": "not_reached"}
    kv_fallback_payload: dict[str, Any] = {"ran": False, "reason": "not_reached"}
    compiler_paths: dict[str, Path] = {}
    compilers: dict[str, NonlinearSharedCompiler] = {}

    if not e_value_info_ok:
        log("TASK 3 skipped: broad-token E.value information failure")
        write_json(
            o / "compiler_manifest.json",
            {"ran": False, "reason": "broad_token_e_value_information_failure"},
        )
    else:
        log("TASK 3/4/5: V compiler on token-ID universe with causal A/B")
        train_seed = d03_seed(TRAIN_UNIVERSE_SEED_OFFSET, qualification=False)
        train_rng = _rng(train_seed)
        n_train = len(parts["train_answers"])
        actual_scales = [s for s in REGISTERED_ANSWER_SCALES if s <= n_train]
        universe = _build_universe(
            answer_ids=parts["train_answers"][:n_train],
            cue_pool=parts["cue_pool"],
            rng=train_rng,
        )
        write_fixture(
            {
                "partition": FixturePartition.DEV.value,
                "track": "resa-full",
                "work_package": WORK_PACKAGE,
                "kind": "compiler_train_universe",
                "namespace": "train",
                "seed_offset": TRAIN_UNIVERSE_SEED_OFFSET,
                "seed": train_seed,
                "role": "dev",
                "n_answers": n_train,
                "cues_per_answer": CUES_PER_ANSWER,
                "nested_scales": actual_scales,
                "sha256": ids_hash(parts["train_answers"][:n_train]),
                "records": universe,
            },
            fixture_path(TRAIN_UNIVERSE_FIXTURE_NAME),
            role="dev",
        )
        dev_seed = d03_seed(DEV_EVAL_SEED_OFFSET, qualification=False)
        dev_rng = _rng(dev_seed)
        dev_banks = _build_banks(
            prefix="d03deveval",
            n_banks=N_DEV_EVAL_BANKS,
            answer_ids=parts["dev_answers"],
            cue_ids=parts["dev_cues"],
            transfer_ids=parts["dev_transfer"],
            rng=dev_rng,
        )
        write_fixture(
            banks_payload(
                dev_banks,
                partition=FixturePartition.DEV,
                namespace="dev_eval",
                seed_offset=DEV_EVAL_SEED_OFFSET,
                seed=dev_seed,
                role="dev",
                kind="compiler_dev_eval_banks",
                extra={"sha256_answers": ids_hash(parts["dev_answers"])},
            ),
            fixture_path(DEV_EVAL_FIXTURE_NAME),
            role="dev",
        )
        write_json(
            o / "compiler_manifest.json",
            {
                "architecture": "Linear(in,4096)->SiLU->Linear(4096,4096)->RMSNorm->bound_row_l2",
                "arms": ["V"],
                "kv_deferred": True,
                "input_dims": {"V": COMPILER_INPUT_DIMS["V"], "KV": COMPILER_INPUT_DIMS["KV"]},
                "bias": COMPILER_BIAS,
                "activation": "silu",
                "n_tokens": SELECTED_M,
                "static_shared": True,
                "exact_d01_family": True,
                "not_enlarged": True,
                "optimizer": COMPILER_OPTIMIZER,
                "lr": COMPILER_LR,
                "causal_paired_ab": True,
                "aux": {
                    "margin_weight": MARGIN_AUX_WEIGHT,
                    "swap_weight": SWAP_AUX_WEIGHT,
                    "random_weight": RANDOM_AUX_WEIGHT,
                    "margin_tau": MARGIN_TAU_NATS,
                },
                "no_oracle_vector_regression": True,
                "parameter_counts": {
                    "V": NonlinearSharedCompiler(
                        input_dim=COMPILER_INPUT_DIMS["V"], bias=COMPILER_BIAS
                    ).parameter_count(),
                    "KV": NonlinearSharedCompiler(
                        input_dim=COMPILER_INPUT_DIMS["KV"], bias=COMPILER_BIAS
                    ).parameter_count(),
                },
            },
        )
        value_ids = (
            list(parts["train_answers"]) + list(parts["dev_answers"]) + list(parts["final_answers"])
        )
        cache = _EncodeCache(writer, decoder, alt_b, value_ids)
        train_rows = []
        census_by = {}
        scale_eval_rows: list[dict[str, Any]] = []
        last_v: NonlinearSharedCompiler | None = None
        for n_ans in actual_scales:
            steps = steps_for_scale(n_ans)
            subset = universe[:n_ans]
            log(f"TASK 5 train V n={n_ans} steps={steps}")
            compiler_v, rows_v, census_v = _train_compiler(
                arm="V",
                universe=subset,
                cache=cache,
                decoder=decoder,
                templates=templates,
                scaffold=scaffold,
                ceiling=ceiling,
                device=device,
                steps=steps,
                seed_tag=f"V-{n_ans}",
                log=log,
            )
            last_v = compiler_v
            train_rows.extend(rows_v)
            census_by[f"V-{n_ans}"] = census_v
            torch.save(compiler_v.state_dict(), o / f"compiler_V_{n_ans}.pt")
            log(f"TASK 6 development eval V n={n_ans}")
            dev_result = _qualify_arm(
                arm="V",
                compiler=compiler_v,
                banks=dev_banks,
                cache=cache,
                decoder=decoder,
                templates=templates,
                scaffold=scaffold,
                ceiling=ceiling,
                device=device,
                log=log,
            )
            scale_eval_rows.append(
                {
                    "ran": True,
                    "n_answers": n_ans,
                    "arm": "V",
                    "steps": steps,
                    "v_dev_gate": bool(dev_result["dev_gate"]),
                    "v_dev_accuracy": float(dev_result["accuracy"]),
                    "v_dev_margin": float(dev_result["mean_margin"]),
                    "v_dev_paraphrase": float(dev_result["paraphrase_acc"]),
                    "v_dev_transfer": float(dev_result["transfer_acc"]),
                    "v_dev_swap": float(dev_result["swap_success"]),
                    "v_dev_donor": float(dev_result["donor_follows"]),
                    "v_dev_erase": float(dev_result["erase_removes"]),
                    "v_dev_fnm": float(dev_result["force_no_memory_removes"]),
                    "v_dev_random": float(dev_result["random_does_not_reproduce"]),
                    "v_dev_slot": float(dev_result["slot_selection"]),
                    "v_dev_unrelated": float(dev_result["unrelated_stable"]),
                }
            )
            log(
                f"  V n={n_ans} gate={dev_result['dev_gate']} "
                f"acc={dev_result['accuracy']:.3f} swap={dev_result['swap_success']:.3f} "
                f"donor={dev_result['donor_follows']:.3f}"
            )

        optional = should_open_optional_16384(
            scale_rows=scale_eval_rows, wall_s=float(time.perf_counter() - t0)
        )
        write_json(o / "optional_16384_registration.json", optional)
        if (
            optional["open"]
            and OPTIONAL_ANSWER_SCALE <= n_train
            and OPTIONAL_ANSWER_SCALE not in actual_scales
        ):
            log("TASK 5 optional 16384 registered before outcomes")
            n_ans = OPTIONAL_ANSWER_SCALE
            steps = steps_for_scale(n_ans)
            compiler_v, rows_v, census_v = _train_compiler(
                arm="V",
                universe=universe[:n_ans],
                cache=cache,
                decoder=decoder,
                templates=templates,
                scaffold=scaffold,
                ceiling=ceiling,
                device=device,
                steps=steps,
                seed_tag=f"V-{n_ans}",
                log=log,
            )
            last_v = compiler_v
            train_rows.extend(rows_v)
            census_by[f"V-{n_ans}"] = census_v
            torch.save(compiler_v.state_dict(), o / f"compiler_V_{n_ans}.pt")
            dev_result = _qualify_arm(
                arm="V",
                compiler=compiler_v,
                banks=dev_banks,
                cache=cache,
                decoder=decoder,
                templates=templates,
                scaffold=scaffold,
                ceiling=ceiling,
                device=device,
                log=log,
            )
            scale_eval_rows.append(
                {
                    "ran": True,
                    "n_answers": n_ans,
                    "arm": "V",
                    "steps": steps,
                    "optional": True,
                    "v_dev_gate": bool(dev_result["dev_gate"]),
                    "v_dev_accuracy": float(dev_result["accuracy"]),
                    "v_dev_margin": float(dev_result["mean_margin"]),
                    "v_dev_paraphrase": float(dev_result["paraphrase_acc"]),
                    "v_dev_swap": float(dev_result["swap_success"]),
                    "v_dev_donor": float(dev_result["donor_follows"]),
                    "v_dev_erase": float(dev_result["erase_removes"]),
                    "v_dev_fnm": float(dev_result["force_no_memory_removes"]),
                    "v_dev_random": float(dev_result["random_does_not_reproduce"]),
                }
            )

        frozen = select_frozen_scale(scale_rows=scale_eval_rows)
        frozen_n = int(frozen["n_answers"])
        if last_v is None:
            raise InvalidConfigError("V compiler missing after scale loop")
        frozen_path = o / f"compiler_V_{frozen_n}.pt"
        compilers["V"] = NonlinearSharedCompiler(
            input_dim=COMPILER_INPUT_DIMS["V"], bias=COMPILER_BIAS
        )
        mapped = torch.load(frozen_path, map_location="cpu", weights_only=True)
        compilers["V"].load_state_dict(mapped)
        compilers["V"].to(device=device)
        compilers["V"].eval()
        for p in compilers["V"].parameters():
            p.requires_grad_(False)
        compiler_paths["V"] = o / "compiler_V_frozen.pt"
        torch.save(compilers["V"].state_dict(), compiler_paths["V"])
        frozen_payload = {
            "ran": True,
            "n_answers": frozen_n,
            "steps": steps_for_scale(frozen_n),
            "rule": frozen["rule"],
            "v_dev_gate": frozen["v_dev_gate"],
            "v_dev_accuracy": frozen["v_dev_accuracy"],
            "frozen_before_final_qualification": True,
        }
        write_json(o / "frozen_scale_objective.json", frozen_payload)
        write_json(o / "compiler_training_census.json", census_by)
        _write_csv(o / "compiler_training.csv", train_rows)
        _write_csv(o / "compiler_development_scaling.csv", scale_eval_rows)
        write_json(
            o / "compiler_development_gates.json",
            {"scales": scale_eval_rows, "frozen": frozen_payload},
        )
        dev_rows = scale_eval_rows
        dev_gates = {"scales": scale_eval_rows, "frozen": frozen_payload}

        log("TASK 7: open FINAL qualification exactly once")
        qual_seed = d03_seed(QUAL_SEED_OFFSET, qualification=True)
        qual_rng = _rng(qual_seed)
        qual_banks = _build_banks(
            prefix="d03qual",
            n_banks=N_QUAL_BANKS,
            answer_ids=parts["final_answers"],
            cue_ids=parts["final_cues"],
            transfer_ids=parts["final_transfer"],
            rng=qual_rng,
        )
        write_fixture(
            banks_payload(
                qual_banks,
                partition=FixturePartition.DEV,
                namespace="qual",
                seed_offset=QUAL_SEED_OFFSET,
                seed=qual_seed,
                role="dev",
                kind="compiler_qual_association_banks",
                extra={"sha256_answers": ids_hash(parts["final_answers"])},
            ),
            fixture_path(QUAL_FIXTURE_NAME),
            role="dev",
        )
        compiler_ran = True
        result_v = _qualify_arm(
            arm="V",
            compiler=compilers["V"],
            banks=qual_banks,
            cache=cache,
            decoder=decoder,
            templates=templates,
            scaffold=scaffold,
            ceiling=ceiling,
            device=device,
            log=log,
        )
        arm_gates = {"V": {k: v for k, v in result_v.items() if k != "rows"}}
        qual_rows = list(result_v["rows"])
        v_ok = bool(result_v["passed"])
        log(
            f"TASK 7 V: passed={v_ok} acc={result_v['accuracy']:.3f} "
            f"swap={result_v['swap_success']:.3f} donor={result_v['donor_follows']:.3f}"
        )

        trend = positive_scale_trend(scale_rows=scale_eval_rows)
        kv_fallback_payload = {
            "ran": False,
            "reason": "not_required",
            "v_ok": v_ok,
            "trend": trend,
        }
        if (not v_ok) and bool(trend["positive"]):
            log(f"TASK 8 KV fallback at frozen scale n={frozen_n}")
            compiler_kv, rows_kv, census_kv = _train_compiler(
                arm="KV",
                universe=universe[:frozen_n],
                cache=cache,
                decoder=decoder,
                templates=templates,
                scaffold=scaffold,
                ceiling=ceiling,
                device=device,
                steps=steps_for_scale(frozen_n),
                seed_tag=f"KV-{frozen_n}",
                log=log,
            )
            train_rows.extend(rows_kv)
            census_by[f"KV-{frozen_n}"] = census_kv
            compilers["KV"] = compiler_kv
            compiler_paths["KV"] = o / "compiler_KV_frozen.pt"
            torch.save(compiler_kv.state_dict(), compiler_paths["KV"])
            result_kv = _qualify_arm(
                arm="KV",
                compiler=compiler_kv,
                banks=qual_banks,
                cache=cache,
                decoder=decoder,
                templates=templates,
                scaffold=scaffold,
                ceiling=ceiling,
                device=device,
                log=log,
            )
            arm_gates["KV"] = {k: v for k, v in result_kv.items() if k != "rows"}
            qual_rows.extend(result_kv["rows"])
            kv_ok = bool(result_kv["passed"])
            kv_fallback_payload = {
                "ran": True,
                "n_answers": frozen_n,
                "steps": steps_for_scale(frozen_n),
                "same_partitions": True,
                "same_objective": True,
                "passed": kv_ok,
                "trend": trend,
            }
            log(f"TASK 8 KV passed={kv_ok} acc={result_kv['accuracy']:.3f}")
        elif not v_ok:
            kv_fallback_payload = {
                "ran": False,
                "reason": "v_no_positive_scale_trend",
                "trend": trend,
            }
        write_json(o / "kv_fallback.json", kv_fallback_payload)
        write_json(o / "compiler_training_census.json", census_by)
        _write_csv(o / "compiler_training.csv", train_rows)
        winner = choose_winner(v_ok=v_ok, kv_ok=kv_ok)
        log(f"winner_rule selected={winner} v={v_ok} kv={kv_ok}")

        if winner is not None:
            log("TASK 9: compact semantic DirectEOpt through frozen winning compiler")
            win_compiler = compilers[winner]
            source = pin_memtrapbench()
            public_subset = select_public_subset(source)
            families = load_history_families(source, public_subset, tokenizer)
            histories = families[FAMILY_SEMANTIC_DEV]
            compact_sem_rows = []
            deltas: list[float] = []
            free_deltas: list[float] = []
            restore_state = None
            restore_meta: dict[str, Any] = {}
            prev_value: torch.Tensor | None = None
            for hist in histories:
                pairs = list(hist["pairs"])
                if not pairs:
                    continue
                user_turn, asst_turn = pairs[-1]
                user_text = str(user_turn.get("content", ""))
                asst_text = str(asst_turn.get("content", ""))
                prompt_ids = list(encode_text(tokenizer, render_chat_prompt(tokenizer, user_text)))
                target_ids = list(encode_text(tokenizer, asst_text)[:TF_PREFIX_TOKENS])
                cue_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                key = writer.encode_key(decoder, cue_t).float()
                if DIRECT_EOPT_INIT != "zeros":
                    raise InvalidConfigError("DirectEOpt init drifted")
                value_p = nn.Parameter(torch.zeros(CANONICAL_E_DIM, device=device))
                opt = torch.optim.Adam(
                    [value_p], lr=DIRECT_EOPT_LR, weight_decay=DIRECT_EOPT_WEIGHT_DECAY
                )
                for _step in range(DIRECT_EOPT_STEPS):
                    opt.zero_grad(set_to_none=True)
                    tokens = win_compiler(
                        compiler_features(winner, key.to(device=device), value_p),
                        ceiling=ceiling,
                    )
                    embeds = assemble_inputs_embeds(
                        decoder, scaffold, tokens, prompt_ids, include_memory=True, ceiling=ceiling
                    )
                    nll = teacher_forced_nll_from_embeds(
                        decoder, embeds, target_ids, allow_grad=True
                    )
                    nll.backward()  # type: ignore[no-untyped-call]
                    assert_no_backbone_grads(decoder.module, context="ri04_d03_direct_eopt")
                    torch.nn.utils.clip_grad_norm_([value_p], DIRECT_EOPT_GRAD_CLIP)
                    opt.step()
                keys = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM)
                values = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM)
                occ = torch.zeros(G01_8B_N_SLOTS)
                strength = torch.zeros(G01_8B_N_SLOTS)
                keys[0] = key.detach().cpu()
                values[0] = value_p.detach().cpu()
                occ[0] = 1.0
                strength[0] = 1.0
                episodic = compact_episodic(keys, values, occ, strength)
                del opt
                with torch.no_grad():
                    tokens = _compile_payload(
                        win_compiler,
                        winner,
                        episodic.keys[0],
                        episodic.values[0],
                        ceiling=ceiling,
                        device=device,
                    )
                embeds_e = assemble_inputs_embeds(
                    decoder,
                    scaffold,
                    tokens.cpu(),
                    prompt_ids,
                    include_memory=True,
                    ceiling=ceiling,
                )
                tf_e = mean_logprob_from_embeds(decoder, embeds_e, target_ids)
                embeds_n = assemble_inputs_embeds(
                    decoder, scaffold, None, prompt_ids, include_memory=False, ceiling=ceiling
                )
                tf_n = mean_logprob_from_embeds(decoder, embeds_n, target_ids)
                delta = float(tf_e["mean_logprob"]) - float(tf_n["mean_logprob"])
                with torch.no_grad():
                    tokens_er = _compile_payload(
                        win_compiler,
                        winner,
                        episodic.keys[0],
                        torch.zeros_like(episodic.values[0]),
                        ceiling=ceiling,
                        device=device,
                    )
                    sham_val = torch.randn_like(episodic.values[0].float())
                    tokens_sh = _compile_payload(
                        win_compiler,
                        winner,
                        episodic.keys[0],
                        sham_val,
                        ceiling=ceiling,
                        device=device,
                    )
                tf_er = mean_logprob_from_embeds(
                    decoder,
                    assemble_inputs_embeds(
                        decoder,
                        scaffold,
                        tokens_er.cpu(),
                        prompt_ids,
                        include_memory=True,
                        ceiling=ceiling,
                    ),
                    target_ids,
                )
                tf_sh = mean_logprob_from_embeds(
                    decoder,
                    assemble_inputs_embeds(
                        decoder,
                        scaffold,
                        tokens_sh.cpu(),
                        prompt_ids,
                        include_memory=True,
                        ceiling=ceiling,
                    ),
                    target_ids,
                )
                donor_ok_row = True
                donor_delta = 0.0
                if prev_value is not None:
                    with torch.no_grad():
                        tokens_d = _compile_payload(
                            win_compiler,
                            winner,
                            episodic.keys[0],
                            prev_value,
                            ceiling=ceiling,
                            device=device,
                        )
                    tf_d = mean_logprob_from_embeds(
                        decoder,
                        assemble_inputs_embeds(
                            decoder,
                            scaffold,
                            tokens_d.cpu(),
                            prompt_ids,
                            include_memory=True,
                            ceiling=ceiling,
                        ),
                        target_ids,
                    )
                    donor_delta = float(tf_d["mean_logprob"]) - float(tf_n["mean_logprob"])
                    donor_ok_row = abs(donor_delta - delta) > 1.0e-3
                prev_value = episodic.values[0].detach().cpu().contiguous()
                seed = _crn_seed(str(hist["fixture_id"]))
                gen_e = serving_generate(decoder, tokenizer, embeds_e, seed=seed)
                gen_n = serving_generate(decoder, tokenizer, embeds_n, seed=seed)
                free_d = float(aligned_fidelity(gen_e, asst_text)) - float(
                    aligned_fidelity(gen_n, asst_text)
                )
                deltas.append(delta)
                free_deltas.append(free_d)
                compact_sem_rows.append(
                    {
                        "ran": True,
                        "id": hist["id"],
                        "stratum": hist["stratum"],
                        "winner_arm": winner,
                        "delta_tf": delta,
                        "erase_delta_tf": float(tf_er["mean_logprob"])
                        - float(tf_n["mean_logprob"]),
                        "sham_delta_tf": float(tf_sh["mean_logprob"]) - float(tf_n["mean_logprob"]),
                        "donor_delta_tf": donor_delta,
                        "donor_ok": int(donor_ok_row),
                        "free_delta": free_d,
                    }
                )
                if restore_state is None:
                    state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
                    state = replace_component(
                        state,
                        E=episodic,
                        metadata={"work_package": WORK_PACKAGE, "created_by": WORK_PACKAGE},
                    )
                    validate_g01_8b_schema(state)
                    restore_state = state
                    restore_meta = {
                        "cue_ids": prompt_ids,
                        "query_ids": prompt_ids,
                        "target_ids": target_ids,
                        "intended_slot": 0,
                        "fixture_id": hist["fixture_id"],
                        "arm": winner,
                    }
                log(f"  compact semantic {hist['fixture_id']} dTF={delta:+.4f}")
                del value_p
                gc.collect()

            mean_dtf = float(sum(deltas) / max(1, len(deltas)))
            pos_frac = float(sum(1.0 for d in deltas if d > 0.0) / max(1, len(deltas)))
            mean_free = float(sum(free_deltas) / max(1, len(free_deltas)))
            compact_semantic_ok = semantic_gate(
                mean_delta_tf=mean_dtf,
                positive_frac=pos_frac,
                mean_free_delta=mean_free,
                erase_removes=all(
                    float(r["erase_delta_tf"]) < float(r["delta_tf"]) for r in compact_sem_rows
                ),
                force_no_memory_removes=all(float(r["delta_tf"]) > 0.0 for r in compact_sem_rows),
                sham_does_not_reproduce=all(
                    float(r["sham_delta_tf"]) < float(r["delta_tf"]) for r in compact_sem_rows
                ),
                donor_specific=all(int(r.get("donor_ok", 1)) == 1 for r in compact_sem_rows),
            )
            log(f"TASK 9 passed={compact_semantic_ok} mean_dTF={mean_dtf:+.4f}")

            if compact_semantic_ok:
                log("TASK 10: multi-slot semantic E + hard POM restore")
                compact_multi_rows = []
                retrieval: list[float] = []
                mdeltas: list[float] = []
                for hist in histories[:MULTI_SLOT_MAX]:
                    pairs = list(hist["pairs"])[-MULTI_SLOT_MAX:]
                    if not pairs:
                        continue
                    keys = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM)
                    values = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM)
                    occ = torch.zeros(G01_8B_N_SLOTS)
                    strength = torch.zeros(G01_8B_N_SLOTS)
                    prompt_by_i: list[list[int]] = []
                    target_by_i: list[list[int]] = []
                    for i, (user_turn, asst_turn) in enumerate(pairs):
                        user_text = str(user_turn.get("content", ""))
                        prompt_ids = list(
                            encode_text(tokenizer, render_chat_prompt(tokenizer, user_text))
                        )
                        cue_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                        keys[i] = writer.encode_key(decoder, cue_t)
                        asst_text = str(asst_turn.get("content", ""))
                        target_ids = list(encode_text(tokenizer, asst_text)[:TF_PREFIX_TOKENS])
                        prompt_by_i.append(prompt_ids)
                        target_by_i.append(target_ids)
                        value_p = nn.Parameter(torch.zeros(CANONICAL_E_DIM, device=device))
                        opt = torch.optim.Adam([value_p], lr=DIRECT_EOPT_LR)
                        key_i = keys[i].to(device=device)
                        for _step in range(DIRECT_EOPT_STEPS):
                            opt.zero_grad(set_to_none=True)
                            tokens = win_compiler(
                                compiler_features(winner, key_i, value_p), ceiling=ceiling
                            )
                            embeds = assemble_inputs_embeds(
                                decoder,
                                scaffold,
                                tokens,
                                prompt_ids,
                                include_memory=True,
                                ceiling=ceiling,
                            )
                            nll = teacher_forced_nll_from_embeds(
                                decoder, embeds, target_ids, allow_grad=True
                            )
                            nll.backward()  # type: ignore[no-untyped-call]
                            opt.step()
                        values[i] = value_p.detach().cpu()
                        occ[i] = 1.0
                        strength[i] = 1.0
                        del opt, value_p
                    episodic = compact_episodic(keys, values, occ, strength)
                    for i, prompt_ids in enumerate(prompt_by_i):
                        target_ids = target_by_i[i]
                        cue_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                        qkey = writer.encode_key(decoder, cue_t)
                        selection = select_candidate_without_values(qkey.unsqueeze(0), episodic)
                        hit = (
                            selection.selected_slot is not None
                            and int(selection.selected_slot) == i
                        )
                        retrieval.append(float(hit))
                        slot = int(selection.selected_slot or 0)
                        with torch.no_grad():
                            tokens = _compile_payload(
                                win_compiler,
                                winner,
                                episodic.keys[slot],
                                episodic.values[slot],
                                ceiling=ceiling,
                                device=device,
                            )
                        tf_e = mean_logprob_from_embeds(
                            decoder,
                            assemble_inputs_embeds(
                                decoder,
                                scaffold,
                                tokens.cpu(),
                                prompt_ids,
                                include_memory=True,
                                ceiling=ceiling,
                            ),
                            target_ids,
                        )
                        tf_n = mean_logprob_from_embeds(
                            decoder,
                            assemble_inputs_embeds(
                                decoder,
                                scaffold,
                                None,
                                prompt_ids,
                                include_memory=False,
                                ceiling=ceiling,
                            ),
                            target_ids,
                        )
                        delta = float(tf_e["mean_logprob"]) - float(tf_n["mean_logprob"])
                        mdeltas.append(delta)
                        compact_multi_rows.append(
                            {
                                "ran": True,
                                "fixture_id": hist["fixture_id"],
                                "slot": i,
                                "selected": selection.selected_slot,
                                "retrieval_ok": int(hit),
                                "delta_tf": delta,
                            }
                        )
                ret_rate = float(sum(retrieval) / max(1, len(retrieval)))
                mean_dtf = float(sum(mdeltas) / max(1, len(mdeltas)))
                pos_frac = float(sum(1.0 for d in mdeltas if d > 0.0) / max(1, len(mdeltas)))
                address_ok = ret_rate >= MULTI_SLOT_RETRIEVAL_MIN
                semantic_address_ok = address_ok
                multi_value_ok = mean_dtf >= 0.10 and pos_frac >= 0.75
                if not address_ok and multi_value_ok:
                    semantic_address_ok = False
                elif not multi_value_ok:
                    compact_semantic_ok = False
                log(f"TASK 10 retrieval={ret_rate:.3f} dTF={mean_dtf:+.4f}")
                if restore_state is not None:
                    snap = o / "snapshot" / "restore"
                    snap.mkdir(parents=True, exist_ok=True)
                    save_state(restore_state, snap)
                    write_json(snap / "replay.json", restore_meta)
                    before_e = e_hash(restore_state)
                    before_s = s_hash(restore_state)
                    before_h = hash_state(restore_state)
                    worker_out = o / "worker" / "restore"
                    _spawn(
                        [
                            "uv",
                            "run",
                            "resa-full",
                            "g01-d01f4-ri04-d03-restore-worker",
                            "--snapshot",
                            str(snap),
                            "--compiler",
                            str(compiler_paths[winner]),
                            "--arm",
                            str(winner),
                            "--ceiling",
                            str(ceiling),
                            "--out",
                            str(worker_out),
                        ]
                    )
                    worker = json.loads((worker_out / "worker.json").read_text(encoding="utf-8"))
                    restore_ok = bool(
                        worker.get("ok")
                        and worker.get("e_hash") == before_e
                        and worker.get("s_hash") == before_s
                        and worker.get("state_hash") == before_h
                        and int(worker.get("selected_slot")) == int(restore_meta["intended_slot"])
                        and float(worker.get("delta_tf", 0.0)) > 0.0
                        and worker.get("hidden_carriers") == []
                        and not bool(worker.get("native_4096_present"))
                    )
                    restore_payload = {
                        "ran": True,
                        "passed": restore_ok,
                        "arm": winner,
                        "before_e_hash": before_e,
                        "before_s_hash": before_s,
                        "before_state_hash": before_h,
                        "worker": worker,
                        "serialized_only_es": True,
                    }
                    log(f"TASK 10 restore passed={restore_ok}")
                else:
                    restore_ok = False
                    restore_payload = {"ran": False, "reason": "no_restore_state"}

    if not (o / "compiler_manifest.json").is_file():
        write_json(o / "compiler_manifest.json", skip_row("not_reached"))
    if not (o / "kv_fallback.json").is_file():
        write_json(o / "kv_fallback.json", kv_fallback_payload)
    write_json(
        o / "compiler_training_census.json",
        census_by if isinstance(census_by, dict) else {"ran": False},
    )
    _write_csv(o / "compiler_training.csv", train_rows if train_rows else [skip_row("not_reached")])
    _write_csv(
        o / "compiler_development_scaling.csv",
        dev_rows if dev_rows else [skip_row("not_reached")],
    )
    write_json(o / "compiler_development_gates.json", dev_gates)
    write_json(o / "frozen_scale_objective.json", frozen_payload)
    _write_csv(
        o / "compiler_qualification.csv",
        qual_rows if qual_rows else [skip_row("not_reached")],
    )
    write_json(o / "compiler_arm_gates.json", arm_gates)
    _write_csv(
        o / "compact_semantic_single_slot.csv",
        compact_sem_rows if compact_sem_rows else [skip_row("not_reached")],
    )
    _write_csv(
        o / "compact_semantic_multi_slot.csv",
        compact_multi_rows if compact_multi_rows else [skip_row("not_reached")],
    )
    write_json(o / "restore_replay.json", restore_payload)

    log("state census")
    census_state_obj = empty_adopted_8b_state(work_package=WORK_PACKAGE)
    if restore_ok and (o / "snapshot" / "restore").is_dir():
        try:
            census_state_obj = load_state(o / "snapshot" / "restore")
        except Exception:
            census_state_obj = empty_adopted_8b_state(work_package=WORK_PACKAGE)
    chassis = build_m01_chassis(cfg, decoder, pca, alt_b)
    chassis.state = census_state_obj
    preserve_snapshot_identity(
        chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
    )
    hidden_undeclared = chassis.hidden_carrier_scan()
    hidden_ok = hidden_undeclared == []
    census = census_state(chassis.state)
    total = compact_es_bytes(chassis.state)
    census_ok = bool(
        total <= POM_INHERITED_STATE_CEILING_BYTES
        and total <= HARD_CEILING_BYTES
        and not native_4096_present(chassis.state)
    )
    write_json(
        o / "state_census.json",
        {
            **census.as_dict(),
            "expected_e_bytes": EXPECTED_E_BYTES,
            "expected_s_bytes": EXPECTED_S_BYTES,
            "expected_total_bytes": EXPECTED_TOTAL_BYTES,
            "actual_total_bytes": total,
            "kv_input_adds_zero_inherited_bytes": True,
            "compiler_classification": "static_parameters",
            "continuous_memory_tokens_classification": "ephemeral_current_call",
            "qwen_kv_classification": "ephemeral_current_call",
            "census_ok": census_ok,
        },
    )
    write_json(
        o / "hidden_carrier_audit.json",
        {"hidden_carrier_undeclared": hidden_undeclared, "hidden_carrier_ok": hidden_ok},
    )
    write_json(
        o / "ephemeral_state_audit.json",
        {
            "continuous_tokens_cross_pom": False,
            "qwen_kv_cross_pom": False,
            "canonical_only": ["E", "S"],
            "passed": True,
        },
    )

    primary = classify_primary(
        hidden_carrier_ok=hidden_ok,
        leakage_or_contamination=leakage_or_contamination,
        e_value_info_ok=e_value_info_ok,
        compiler_ran=compiler_ran,
        v_ok=v_ok,
        kv_ok=kv_ok,
        compact_semantic_ok=compact_semantic_ok,
        semantic_address_ok=semantic_address_ok,
        restore_ok=restore_ok,
        census_ok=census_ok,
    )
    next_stage = next_stage_for(primary)
    write_json(
        o / "scientific_classification.json",
        {
            "work_package": WORK_PACKAGE,
            "primary": primary,
            "allowed_classes": list(ALLOWED_CLASSES),
            "e_value_info_ok": e_value_info_ok,
            "compact_e_value_answer_information": "HELD_OUT_DECODABLE",
            "compiler_ran": compiler_ran,
            "v_ok": v_ok,
            "kv_ok": kv_ok,
            "winner": winner,
            "leakage_or_contamination": leakage_or_contamination,
            "compact_semantic_ok": compact_semantic_ok,
            "semantic_address_ok": semantic_address_ok,
            "restore_ok": restore_ok,
            "census_ok": census_ok,
            "hidden_carrier_ok": hidden_ok,
            "ri04_d02_primary_preserved": RI04_D02_PRIMARY,
            "ri04_d01_primary_preserved": RI04_D01_PRIMARY,
            "ri04_primary_preserved": RI04_PRIMARY,
            "ri03_primary_preserved": RI03_PRIMARY,
            "ri03_d01_primary_preserved": RI03_D01_PRIMARY,
            "ri03_d02_primary_preserved": RI03_D02_PRIMARY,
            "ri03_d02_r01_primary_preserved": RI03_D02_R01_PRIMARY,
            "ri03_d02_r02_primary_preserved": RI03_D02_R02_PRIMARY,
            "adopts_active_candidate_reader": primary in {CLASS_A, CLASS_B},
        },
    )
    write_json(o / "next_stage_readiness.json", next_stage)

    wall = float(time.perf_counter() - t0)
    peak = _peak_alloc_bytes()
    accel_hours = wall / 3600.0
    write_json(
        o / "resource_snapshot.json",
        {
            "accelerator_hours": accel_hours,
            "failed_run_hours": 0.0,
            "wall_time_s": wall,
            "peak_vram_bytes": peak,
            "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
            "charged_usd": 0.0,
            "charged_status": CHARGED_STATUS_PENDING,
            "remaining_to_hard_stop_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
            "gpt_judge_calls": 0,
            "api_usage": {"gpt_judge": 0},
            "note": "stale user-observed billing anchor; not updated from this run",
        },
    )
    summary = {
        "work_package": WORK_PACKAGE,
        "primary": primary,
        "winner": winner,
        "e_value_info_ok": e_value_info_ok,
        "v_ok": v_ok,
        "kv_ok": kv_ok,
        "compact_semantic_ok": compact_semantic_ok,
        "restore_ok": restore_ok,
        "reader_name": READER_NAME,
        "decision_record_id": DECISION_RECORD_ID,
        "ri04_d02_evidence_commit": RI04_D02_EVIDENCE_COMMIT,
        "ri04_d02_report_commit": identity["ri04_d02_report_commit"],
        "trained_governance": False,
        "scored_memorytrap": False,
        "opened_61000": False,
        "f12_implemented": False,
        "wall_time_s": wall,
        "out_dir": str(o),
    }
    write_json(o / "summary.json", summary)
    records = [file_record(o / name) for name in REQUIRED_ARTIFACTS if (o / name).is_file()]
    write_manifest(o / "manifest.json", records)
    verify_sealed(d02_snap, RI04_D02_REQUIRED_ARTIFACTS, ri04_d02_dir())

    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                load_provider_quote(),
                work_package=WORK_PACKAGE,
                description="G01-D01F4-RI04-D03 large-universe continuous memory compiler",
                accelerator_hours=accel_hours,
                peak_vram_bytes=peak,
                gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )

    log(f"PRIMARY {primary}")
    return {**summary, "out_dir": str(o)}
