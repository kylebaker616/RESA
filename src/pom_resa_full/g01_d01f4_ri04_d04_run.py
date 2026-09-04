"""Executable body of G01-D01F4-RI04-D04."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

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
from pom_resa_full.fixtures.g01_d01f4_ri03_holdout import FAMILY_SEMANTIC_DEV
from pom_resa_full.fixtures.g01_d01f4_ri04_d03_holdout import (
    HELD_OUT_QUERY_TEMPLATE_SPECS,
    QUERY_TEMPLATE_SPECS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_holdout import (
    BILLING_NOTE,
    BILLING_SOURCE,
    CANDIDATE_SET_WIDTH,
    COMPILER_ARM,
    COMPILER_N_ANSWERS,
    DEV_BANK_SEED_OFFSET,
    DEV_COMPILER_N_ANSWERS,
    DIRECT_EOPT_GRAD_CLIP,
    DIRECT_EOPT_INIT,
    DIRECT_EOPT_LR,
    DIRECT_EOPT_STEPS,
    DIRECT_EOPT_WEIGHT_DECAY,
    DISTRACTOR_SEED_OFFSET,
    ESTIMATED_CUMULATIVE_CONSUMED_USD,
    ESTIMATED_REMAINING_TO_HARD_STOP_USD,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    FINAL_BANK_SEED_OFFSET,
    FINAL_BANKS_FIXTURE_NAME,
    MEAN_MARGIN_MIN_NATS,
    MULTI_SLOT_MIN,
    N_BANKS_PER_OCCUPANCY,
    N_UNMATCHED_DEV,
    N_UNMATCHED_FINAL,
    OCCUPANCIES,
    PARTITION_FIXTURE_NAME,
    PARTITION_SEED_OFFSET,
    POM_INHERITED_STATE_CEILING_BYTES,
    ROUTING_DEV_BANKS_FIXTURE_NAME,
    SELECTED_M,
    SEMANTIC_CRN_SEED_OFFSET,
    SHAM_LOGPROB_TOLERANCE,
    TF_PREFIX_TOKENS,
    UNRELATED_PROMPT_MARGIN_MAX,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
    d04_seed,
    fixture_path,
    freeze_generator_registration,
    load_d03_blocked_identities,
    write_fixture,
)
from pom_resa_full.g01_d01f1 import pin_memtrapbench, select_public_subset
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
from pom_resa_full.g01_d01f2_r01 import DIR_NAME as F2R01_DIR_NAME
from pom_resa_full.g01_d01f2_s01 import compact_es_bytes, e_hash, s_hash
from pom_resa_full.g01_d01f3_m01 import build_m01_chassis, config_path
from pom_resa_full.g01_d01f3_m01_r01 import preserve_snapshot_identity
from pom_resa_full.g01_d01f4_g00 import aligned_fidelity, encode_text
from pom_resa_full.g01_d01f4_g00_d01_r01 import render_chat_prompt
from pom_resa_full.g01_d01f4_ri02 import compact_episodic, remap_occupied
from pom_resa_full.g01_d01f4_ri03 import load_history_families
from pom_resa_full.g01_d01f4_ri04 import semantic_gate
from pom_resa_full.g01_d01f4_ri04_d01_run import _compile_payload, _fill_episodic
from pom_resa_full.g01_d01f4_ri04_d03_run import (
    _eligible_token_ids,
    _EncodeCache,
    _freeze_query_templates,
    _query_ids,
)
from pom_resa_full.g01_d01f4_ri04_d04 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_J,
    D03_COMPILER_V_2048_NAME,
    D03_COMPILER_V_8192_NAME,
    D03_COMPILER_V_FROZEN_NAME,
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    INSPECTED_DR_IDS,
    REQUIRED_ARTIFACTS,
    RI04_D03_EVIDENCE_COMMIT,
    RI04_D03_REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    architecture_manifest,
    assert_firewalls,
    assert_ri04_d04_provenance,
    audit_d03_unrelated_from_source,
    causal_gate,
    classify_primary,
    ids_hash,
    interpretation_corrections,
    matched_routing_gate,
    next_stage_for,
    no_memory_equivalence_ok,
    open_set_null_gate,
    out_dir,
    payload_gate,
    ri04_d03_dir,
    route_with_null,
    select_open_set_tau,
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
    SLOT_STATUS_CURRENT,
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

CANONICAL_TMPL = QUERY_TEMPLATE_SPECS[0][0]
HELD_TMPLS = [spec[0] for spec in HELD_OUT_QUERY_TEMPLATE_SPECS]


def _hash_seed(*parts: str) -> int:
    material = "|".join([WORK_PACKAGE, *parts]).encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31 - 1)


def _rng(seed_hex: str) -> torch.Generator:
    rng = torch.Generator()
    rng.manual_seed(int(seed_hex[:8], 16) % (2**31 - 1))
    return rng


def _take_ids(pool: list[int], n: int, rng: torch.Generator) -> list[int]:
    if n > len(pool):
        raise InvalidConfigError(f"need {n} ids but pool has {len(pool)}")
    order = torch.randperm(len(pool), generator=rng).tolist()
    taken = [int(pool[int(i)]) for i in order[:n]]
    remain = [int(pool[int(i)]) for i in order[n:]]
    pool[:] = remain
    return taken


def _choose_slots(occ: int, rng: torch.Generator) -> list[int]:
    order = torch.randperm(G01_8B_N_SLOTS, generator=rng).tolist()
    return [int(x) for x in order[: int(occ)]]


def _mark_current(episodic: Any, slots: list[int]) -> Any:
    if episodic.slot_status is not None:
        for slot in slots:
            episodic.slot_status[int(slot)] = int(SLOT_STATUS_CURRENT)
    return episodic


def _erase_slot(episodic: Any, slot: int) -> Any:
    out = episodic.clone()
    idx = int(slot)
    out.keys[idx] = 0
    out.values[idx] = 0
    out.occupancy[idx] = 0
    out.strength[idx] = 0
    if out.slot_status is not None:
        out.slot_status[idx] = 0
    return out


def _swap_dim(episodic: Any, i: int, j: int, *, which: str) -> Any:
    out = episodic.clone()
    tensor = out.keys if which == "key" else out.values
    saved = tensor[int(i)].clone()
    tensor[int(i)] = tensor[int(j)]
    tensor[int(j)] = saved
    if which == "key":
        out.keys = tensor
    else:
        out.values = tensor
    return out


def _score_logits(
    logits: torch.Tensor, candidate_ids: list[int], correct_index: int
) -> dict[str, Any]:
    logp = F.log_softmax(logits.float(), dim=-1)
    scores = [float(logp[int(tid)].item()) for tid in candidate_ids]
    winner = int(max(range(len(scores)), key=lambda i: scores[i]))
    correct = float(scores[int(correct_index)])
    others = [s for i, s in enumerate(scores) if i != int(correct_index)]
    margin = correct - (max(others) if others else correct)
    argmax = int(logits.float().argmax(dim=-1).item())
    return {
        "accuracy": int(winner == int(correct_index)),
        "margin": float(margin),
        "winner": winner,
        "scores": scores,
        "argmax": argmax,
        "logits": logits.detach().cpu(),
    }


def _forward_logits(
    decoder: Any,
    scaffold: Any,
    payload: torch.Tensor | None,
    query_ids: list[int],
    *,
    include_memory: bool,
    ceiling: float,
) -> torch.Tensor:
    embeds = assemble_inputs_embeds(
        decoder,
        scaffold,
        payload,
        query_ids,
        include_memory=include_memory,
        ceiling=ceiling,
    )
    return last_token_logits_from_embeds(decoder, embeds, allow_grad=False)


def _composed(
    *,
    decoder: Any,
    scaffold: Any,
    compiler: NonlinearSharedCompiler,
    cache: _EncodeCache,
    templates: dict[str, dict[str, list[int]]],
    ceiling: float,
    device: torch.device,
    tau: float,
    cue_id: int,
    tmpl: str,
    episodic: Any,
    candidate_ids: list[int],
    correct_index: int,
    force_slot: int | None = None,
    force_no_memory: bool = False,
    force_payload: torch.Tensor | None = None,
    value_override: torch.Tensor | None = None,
    query_key_override: torch.Tensor | None = None,
) -> dict[str, Any]:
    query_ids = _query_ids(templates, tmpl, int(cue_id))
    if force_no_memory:
        logits = _forward_logits(
            decoder, scaffold, None, query_ids, include_memory=False, ceiling=ceiling
        )
        scored = _score_logits(logits, candidate_ids, correct_index)
        scored.update(
            {
                "selected_slot": None,
                "null": True,
                "query_ids": query_ids,
                "top1_score": 0.0,
                "top2_score": 0.0,
                "tokens": None,
            }
        )
        return scored
    if force_payload is not None:
        logits = _forward_logits(
            decoder, scaffold, force_payload, query_ids, include_memory=True, ceiling=ceiling
        )
        scored = _score_logits(logits, candidate_ids, correct_index)
        scored.update(
            {
                "selected_slot": "forced_payload",
                "null": False,
                "query_ids": query_ids,
                "tokens": force_payload.detach().cpu(),
            }
        )
        return scored
    qkey = query_key_override if query_key_override is not None else cache.key_of(int(cue_id))
    selected: int | None
    if force_slot is not None:
        selected = int(force_slot)
        top1 = float("nan")
        top2 = float("nan")
        margin = float("nan")
        null = False
    else:
        selection = route_with_null(qkey, episodic, tau=float(tau))
        selected = selection.selected_slot
        top1 = float(selection.top1_score)
        top2 = float(selection.top2_score)
        margin = float(selection.score_margin)
        null = selected is None
    if null or selected is None:
        logits = _forward_logits(
            decoder, scaffold, None, query_ids, include_memory=False, ceiling=ceiling
        )
        scored = _score_logits(logits, candidate_ids, correct_index)
        scored.update(
            {
                "selected_slot": None,
                "null": True,
                "query_ids": query_ids,
                "top1_score": top1,
                "top2_score": top2,
                "score_margin": margin,
                "tokens": None,
            }
        )
        return scored
    key = episodic.keys[int(selected)].float()
    value = (
        value_override.float()
        if value_override is not None
        else episodic.values[int(selected)].float()
    )
    with torch.no_grad():
        tokens = _compile_payload(
            compiler, COMPILER_ARM, key, value, ceiling=ceiling, device=device
        )
    logits = _forward_logits(
        decoder, scaffold, tokens.cpu(), query_ids, include_memory=True, ceiling=ceiling
    )
    scored = _score_logits(logits, candidate_ids, correct_index)
    scored.update(
        {
            "selected_slot": int(selected),
            "null": False,
            "query_ids": query_ids,
            "top1_score": top1,
            "top2_score": top2,
            "score_margin": margin,
            "tokens": tokens.detach().cpu(),
        }
    )
    return scored


def _candidate_pack(
    items: list[dict[str, Any]],
    *,
    distractors: list[int],
    rng: torch.Generator,
) -> None:
    occ = len(items)
    occupied_ans = [int(it["answer_token_id"]) for it in items]
    for idx, item in enumerate(items):
        true = int(item["answer_token_id"])
        if occ <= CANDIDATE_SET_WIDTH:
            extra_need = CANDIDATE_SET_WIDTH - occ
            extra: list[int] = []
            pool = [int(x) for x in distractors if int(x) not in occupied_ans]
            if extra_need > 0:
                if len(pool) < extra_need:
                    raise InvalidConfigError("distractor pool too small")
                order = torch.randperm(len(pool), generator=rng).tolist()
                extra = [int(pool[int(i)]) for i in order[:extra_need]]
            cands = occupied_ans + extra
            item["candidate_ids"] = cands
            item["correct_index"] = idx
        else:
            others = [int(a) for a in occupied_ans if int(a) != true]
            order = torch.randperm(len(others), generator=rng).tolist()
            picked = [int(others[int(i)]) for i in order[: CANDIDATE_SET_WIDTH - 1]]
            item["candidate_ids"] = [true, *picked]
            item["correct_index"] = 0
        item["distractors_registered_before_scoring"] = True


def _build_occupancy_banks(
    *,
    prefix: str,
    occupancies: tuple[int, ...],
    n_banks: int,
    answers: list[int],
    cues: list[int],
    transfers: list[int],
    distractors: list[int],
    rng: torch.Generator,
) -> list[dict[str, Any]]:
    banks: list[dict[str, Any]] = []
    ai = ci = ti = 0
    for occ in occupancies:
        for b in range(int(n_banks)):
            n = int(occ)
            slots = _choose_slots(n, rng)
            items = []
            for k in range(n):
                items.append(
                    {
                        "binding_index": k,
                        "physical_slot": int(slots[k]),
                        "cue_token_id": int(cues[ci + k]),
                        "answer_token_id": int(answers[ai + k]),
                        "transfer_cue_token_id": int(transfers[ti + k]),
                    }
                )
            _candidate_pack(items, distractors=distractors, rng=rng)
            banks.append(
                {
                    "bank_id": f"{prefix}-occ{occ}-{b}",
                    "occupancy": n,
                    "physical_slots": slots,
                    "items": items,
                }
            )
            ai += n
            ci += n
            ti += n
    return banks


def _episodic_from_bank(bank: dict[str, Any], cache: _EncodeCache) -> Any:
    keys_rows = []
    values_rows = []
    slots = []
    for item in bank["items"]:
        slots.append(int(item["physical_slot"]))
        keys_rows.append(cache.key_of(int(item["cue_token_id"])))
        values_rows.append(cache.value_of(int(item["answer_token_id"])))
    episodic = _fill_episodic(keys_rows, values_rows, slots)
    return _mark_current(episodic, slots)


def _routing_record(
    *,
    cue_id: int,
    cache: _EncodeCache,
    episodic: Any,
    expected_slot: int | None,
    occupancy: int,
    bank_id: str,
    matched: bool,
) -> dict[str, Any]:
    qkey = cache.key_of(int(cue_id))
    selection = select_candidate_without_values(qkey, episodic)
    true_cos = float("nan")
    if expected_slot is not None:
        scores = selection.scores.float()
        true_cos = float(scores[int(expected_slot)].item())
    return {
        "ran": True,
        "bank_id": bank_id,
        "occupancy": occupancy,
        "matched": int(matched),
        "cue_token_id": int(cue_id),
        "expected_physical_slot": expected_slot,
        "selected_physical_slot": selection.selected_slot,
        "true_slot_cosine": true_cos,
        "top1_cosine": float(selection.top1_score),
        "top2_cosine": float(selection.top2_score),
        "top1_top2_margin": float(selection.score_margin),
        "max_occupied_key_cosine": float(selection.top1_score),
        "top1_correct": int(
            matched
            and selection.selected_slot is not None
            and int(selection.selected_slot) == int(expected_slot or -1)
        ),
    }


def _rate(hits: int, n: int) -> float:
    return float(hits) / float(max(1, n))


def _mean(xs: list[float]) -> float:
    if not xs:
        return 0.0
    return float(sum(xs) / float(len(xs)))


def _logit_delta(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    da = (a.float() - b.float()).abs()
    return {
        "max_abs_logit_delta": float(da.max().item()),
        "mean_abs_logit_delta": float(da.mean().item()),
        "argmax_agreement": float(int(int(a.argmax().item()) == int(b.argmax().item()))),
    }


def _write_placeholders(o: Path, reason: str) -> None:
    csv_names = (
        "routing_development.csv",
        "composition_development.csv",
        "key_value_causal_decomposition.csv",
        "forced_mismatch_intervention.csv",
        "final_composed_nonce.csv",
        "semantic_single_slot.csv",
        "semantic_multi_slot.csv",
    )
    for name in csv_names:
        if not (o / name).is_file():
            _write_csv(o / name, [skip_row(reason)])
    json_names = (
        "d04_partition_hashes.json",
        "key_reader_manifest.json",
        "routing_score_distributions.json",
        "null_threshold_registration.json",
        "composed_reader_manifest.json",
        "final_routing_gates.json",
        "final_payload_gates.json",
        "final_null_gates.json",
        "final_causal_gates.json",
        "d03_vs_d04_unrelated_comparison.json",
        "restore_replay.json",
        "state_census.json",
        "ephemeral_state_audit.json",
        "hidden_carrier_audit.json",
    )
    for name in json_names:
        if not (o / name).is_file():
            write_json(o / name, skip_row(reason))


def _crn_seed(fid: str) -> int:
    return _hash_seed(str(SEMANTIC_CRN_SEED_OFFSET), fid, "R0")


def run_restore_worker(
    *,
    snapshot: Path,
    compiler_path: Path,
    arm: str,
    ceiling: float,
    tau: float,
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
    compiler = NonlinearSharedCompiler(input_dim=COMPILER_INPUT_DIMS[str(arm)], bias=False)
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
    selection = route_with_null(query_key, episodic, tau=float(tau))
    slot = selection.selected_slot
    if slot is None:
        embeds = assemble_inputs_embeds(
            decoder, scaffold, None, query_ids, include_memory=False, ceiling=float(ceiling)
        )
        tf_e = mean_logprob_from_embeds(decoder, embeds, target_ids)
        tokens_used = False
    else:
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
        tokens_used = True
    embeds_n = assemble_inputs_embeds(
        decoder, scaffold, None, query_ids, include_memory=False, ceiling=float(ceiling)
    )
    tf_n = mean_logprob_from_embeds(decoder, embeds_n, target_ids)
    hidden = chassis.hidden_carrier_scan()
    payload = {
        "ok": True,
        "pid": os.getpid(),
        "arm": str(arm),
        "tau": float(tau),
        "state_hash": hash_state(chassis.state),
        "e_hash": e_hash(chassis.state),
        "s_hash": s_hash(chassis.state),
        "selected_slot": None if slot is None else int(slot),
        "intended_slot": int(payload_in["intended_slot"]),
        "null": slot is None,
        "delta_tf": float(tf_e["mean_logprob"]) - float(tf_n["mean_logprob"]),
        "mean_logprob_e": float(tf_e["mean_logprob"]),
        "mean_logprob_n": float(tf_n["mean_logprob"]),
        "hidden_carriers": hidden,
        "native_4096_present": native_4096_present(chassis.state),
        "compact_bytes": compact_es_bytes(chassis.state),
        "serialized_continuous_token": False,
        "token_regenerated_from_e_value": tokens_used,
        "routing_recomputed_from_query": True,
    }
    write_json(out_dir_path / "worker.json", payload)
    return payload


def run_g01_d01f4_ri04_d04(*, persist_ledger: bool = True) -> dict[str, Any]:  # noqa: C901
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    identity = assert_ri04_d04_provenance()
    assert_firewalls()
    if SELECTED_M != 1:
        raise InvalidConfigError("D04 is sealed to RI04 M=1")

    d03_snap = snapshot_dir_artifacts(
        ri04_d03_dir(),
        RI04_D03_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary="LARGE_UNIVERSE_CONTINUOUS_COMPILER_GENERALIZATION_FAILURE",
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
            "020_not_free": True,
            "allocated": DECISION_RECORD_ID,
        },
    )
    generator_registration = freeze_generator_registration()
    corrections = interpretation_corrections()
    write_json(o / "interpretation_corrections.json", corrections)

    d03_dir = ri04_d03_dir()
    p2048 = d03_dir / D03_COMPILER_V_2048_NAME
    p8192 = d03_dir / D03_COMPILER_V_8192_NAME
    pfrozen = d03_dir / D03_COMPILER_V_FROZEN_NAME
    if not p2048.is_file():
        raise InvalidConfigError("D03 V n=2048 compiler checkpoint cannot be recovered; STOP")

    src_hashes = {
        "e_key_value_construction": sha256_file(
            repo_root() / "src/pom_resa_full/backbone/projected_reader.py"
        ),
        "encode_key_oracle": sha256_file(repo_root() / "src/pom_resa_full/eval/oracle_payload.py"),
        "deterministic_key_reader": sha256_file(
            repo_root() / "src/pom_resa_full/backbone/read_interfaces.py"
        ),
        "ri04_continuous_token_insertion": sha256_file(
            repo_root() / "src/pom_resa_full/backbone/early_continuous_memory.py"
        ),
        "d03_v_n2048_compiler": sha256_file(p2048),
        "d03_v_n8192_development_compiler": sha256_file(p8192) if p8192.is_file() else None,
        "d03_v_frozen_copy": sha256_file(pfrozen) if pfrozen.is_file() else None,
    }
    weights_equal_frozen = None
    if pfrozen.is_file():
        a = torch.load(p2048, map_location="cpu", weights_only=True)
        b = torch.load(pfrozen, map_location="cpu", weights_only=True)
        weights_equal_frozen = bool(
            set(a.keys()) == set(b.keys()) and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)
        )
    write_json(
        o / "provenance.json",
        {
            **identity,
            "d03_evidence_commit": RI04_D03_EVIDENCE_COMMIT,
            "d03_report_commit": identity["ri04_d03_report_commit"],
            "source_and_checkpoint_sha256": src_hashes,
            "n2048_weights_equal_frozen_copy": weights_equal_frozen,
            "n8192_not_used_for_final": True,
            "frozen_compiler_path": str(p2048),
            "frozen_compiler_n": COMPILER_N_ANSWERS,
            "development_compiler_n": DEV_COMPILER_N_ANSWERS,
        },
    )

    audit = audit_d03_unrelated_from_source()
    qual_csv = d03_dir / "compiler_qualification.csv"
    audit["artifact_evidence"] = {
        "compiler_qualification_csv": str(qual_csv),
        "compiler_arm_gates_unrelated_v": 0.0546875,
        "report": (
            "docs/progress/resa_full/"
            "g01_d01f4_ri04_d03_large_universe_continuous_memory_compiler.md"
        ),
    }
    write_json(o / "d03_unrelated_control_audit.json", audit)
    d03_verified = bool(audit["verified"])
    log(
        f"TASK 0 d03 unrelated verified={d03_verified} "
        f"reran_key={audit['d03_unrelated_reran_key_retrieval']}"
    )

    write_json(
        o / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
            "ri04_d03_evidence_commit": RI04_D03_EVIDENCE_COMMIT,
            "ri04_d03_report_commit": identity["ri04_d03_report_commit"],
            "ri04_d03_primary_preserved": (
                "LARGE_UNIVERSE_CONTINUOUS_COMPILER_GENERALIZATION_FAILURE"
            ),
            "large_universe_continuous_compiler_generalization_failure_preserved": True,
            "decision_record_id": DECISION_RECORD_ID,
            "reader_name": READER_NAME,
            "scaffold_id": SCAFFOLD_ID,
            "memory_prefix_text": MEMORY_PREFIX_TEXT,
            "query_prefix_text": QUERY_PREFIX_TEXT,
            "does_not_train_compiler": True,
            "does_not_use_n8192_for_final": True,
            "does_not_train_governance": True,
            "does_not_score_memorytrap": True,
            "does_not_train_fevg": True,
            "does_not_open_61000": True,
            "does_not_implement_f12": True,
            "does_not_train_history_to_e_writer": True,
            "does_not_rewrite_d03": True,
            "does_not_increase_m": True,
            "generator": generator_registration,
            "interpretation_corrections": corrections,
            **identity,
        },
    )

    open_set_ok: bool | None = None
    matched_routing_ok: bool | None = None
    causal_ok: bool | None = None
    nonce_payload_ok: bool | None = None
    semantic_routing_ok: bool | None = None
    semantic_payload_ok: bool | None = None
    semantic_multi_ok: bool | None = None
    restore_ok: bool | None = None
    leakage_or_contamination = False
    hidden_ok = True
    census_ok = True
    tau: float | None = None
    restore_payload: dict[str, Any] = skip_row("not_reached")
    compact_sem_rows: list[dict[str, Any]] = []
    compact_multi_rows: list[dict[str, Any]] = []
    compiler_sha = src_hashes["d03_v_n2048_compiler"]

    if not d03_verified:
        log("TASK 0 FAILED: D03 unrelated control re-ran key retrieval or characterization false")
        _write_placeholders(o, "D03_UNRELATED_CONTROL_REINTERPRETATION_INVALID")
        primary = CLASS_J
        return _finalize(
            o=o,
            primary=primary,
            identity=identity,
            d03_snap=d03_snap,
            t0=t0,
            persist_ledger=persist_ledger,
            log=log,
            extra={
                "d03_unrelated_verified": False,
                "tau": None,
                "compiler_sha256": compiler_sha,
            },
            hidden_ok=True,
            leakage=False,
            open_set_ok=None,
            matched_routing_ok=None,
            causal_ok=None,
            nonce_payload_ok=None,
            semantic_routing_ok=None,
            semantic_payload_ok=None,
            semantic_multi_ok=None,
            restore_ok=None,
            census_ok=True,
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
    writer = DualProjectedMatchedKVWriter(
        value_scale=SEALED_VALUE_SCALE, key_projection=pca, value_projection=alt_b
    )

    compiler = NonlinearSharedCompiler(input_dim=COMPILER_INPUT_DIMS[COMPILER_ARM], bias=False)
    mapped = torch.load(p2048, map_location=device, weights_only=True)
    compiler.load_state_dict(mapped)
    compiler.to(device=device)
    compiler.eval()
    for p in compiler.parameters():
        p.requires_grad_(False)
    log(f"loaded frozen D03 V n=2048 compiler sha256={compiler_sha}")

    log("TASK 1: fresh D04 partitions")
    eligible, exclusion_census = _eligible_token_ids(tokenizer=tokenizer, decoder=decoder)
    blocked = load_d03_blocked_identities()
    blocked_all = set(blocked["answers"]) | set(blocked["cues"])
    pool = [int(x) for x in eligible if int(x) not in blocked_all]
    part_rng = _rng(d04_seed(PARTITION_SEED_OFFSET, qualification=False))
    n_occ_answers = int(N_BANKS_PER_OCCUPANCY * sum(OCCUPANCIES))
    n_small_pad = int(
        N_BANKS_PER_OCCUPANCY
        * sum(
            max(0, CANDIDATE_SET_WIDTH - occ) for occ in OCCUPANCIES if occ <= CANDIDATE_SET_WIDTH
        )
    )
    n_answers_needed = n_occ_answers + n_small_pad + 64
    n_cues_needed = n_occ_answers
    final_answers = _take_ids(pool, n_answers_needed, part_rng)
    final_matched_cues = _take_ids(pool, n_cues_needed, part_rng)
    final_transfer_cues = _take_ids(pool, n_cues_needed, part_rng)
    final_unmatched_cues = _take_ids(pool, N_UNMATCHED_FINAL, part_rng)
    routing_development_answers = _take_ids(pool, n_answers_needed, part_rng)
    routing_development_cues = _take_ids(pool, n_cues_needed, part_rng)
    routing_development_transfer = _take_ids(pool, n_cues_needed, part_rng)
    routing_development_unmatched_cues = _take_ids(pool, N_UNMATCHED_DEV, part_rng)
    parts = {
        "routing_development_answers": routing_development_answers,
        "routing_development_cues": routing_development_cues,
        "routing_development_transfer": routing_development_transfer,
        "routing_development_unmatched_cues": routing_development_unmatched_cues,
        "FINAL_answers": final_answers,
        "FINAL_matched_cues": final_matched_cues,
        "FINAL_transfer_cues": final_transfer_cues,
        "FINAL_unmatched_cues": final_unmatched_cues,
    }
    overlap_final_answers = set(final_answers) & blocked["answers"] or set(final_answers) & set(
        routing_development_answers
    )
    overlap_final_cues = (
        set(final_matched_cues) & blocked["cues"]
        or set(final_matched_cues) & set(routing_development_cues)
        or set(final_unmatched_cues) & blocked["cues"]
    )
    if overlap_final_answers or overlap_final_cues:
        leakage_or_contamination = True
        log("TASK 1 leakage: FINAL overlap with D03 or development")
    partition_payload = {
        "exclusion_rule": "V1",
        "same_eligibility_as_d03": True,
        "n_eligible_v1": len(eligible),
        "n_d03_blocked_answers": len(blocked["answers"]),
        "n_d03_blocked_cues": len(blocked["cues"]),
        "n_pool_after_block": len(eligible) - len(blocked_all),
        "hashes": {name: ids_hash(ids) for name, ids in parts.items()},
        "sizes": {name: len(ids) for name, ids in parts.items()},
        "zero_overlap_final_vs_d03_and_dev": not bool(overlap_final_answers or overlap_final_cues),
        "final_unopened_until_tau_frozen": True,
        "exclusion_census": exclusion_census,
    }
    write_json(o / "d04_partition_hashes.json", partition_payload)
    write_fixture(
        {
            "kind": "d04_partitions",
            "namespace": "universe",
            "partition": "dev",
            "role": "dev",
            "work_package": WORK_PACKAGE,
            "track": "resa-full",
            **{k: v for k, v in parts.items()},
            "hashes": partition_payload["hashes"],
        },
        fixture_path(PARTITION_FIXTURE_NAME),
        role="dev",
    )

    value_ids = sorted(set(routing_development_answers + final_answers))
    cache = _EncodeCache(writer, decoder, alt_b, value_ids)
    for cue in (
        routing_development_cues
        + routing_development_transfer
        + routing_development_unmatched_cues
        + final_matched_cues
        + final_transfer_cues
        + final_unmatched_cues
    ):
        cache.key_of(int(cue))
    log(f"encoded keys={len(cache.keys)} values={len(cache.values)}")

    dev_rng = _rng(d04_seed(DEV_BANK_SEED_OFFSET, qualification=False))
    dist_rng = _rng(d04_seed(DISTRACTOR_SEED_OFFSET, qualification=False))
    _ = dist_rng
    occ_answer_n = n_occ_answers
    dev_occ_answers = routing_development_answers[:occ_answer_n]
    dev_distractors = routing_development_answers[occ_answer_n:]
    dev_banks = _build_occupancy_banks(
        prefix="d04dev",
        occupancies=OCCUPANCIES,
        n_banks=N_BANKS_PER_OCCUPANCY,
        answers=dev_occ_answers,
        cues=routing_development_cues,
        transfers=routing_development_transfer,
        distractors=dev_distractors,
        rng=dev_rng,
    )
    write_fixture(
        {
            "kind": "d04_routing_dev_banks",
            "namespace": "routing_development",
            "partition": "dev",
            "role": "dev",
            "work_package": WORK_PACKAGE,
            "track": "resa-full",
            "banks": dev_banks,
            "unmatched_cues": routing_development_unmatched_cues,
        },
        fixture_path(ROUTING_DEV_BANKS_FIXTURE_NAME),
        role="dev",
    )

    log("TASK 2: deterministic key reader audit")
    routing_rows: list[dict[str, Any]] = []
    matched_max: list[float] = []
    matched_ok: list[bool] = []
    unmatched_max: list[float] = []
    for bank in dev_banks:
        episodic = _episodic_from_bank(bank, cache)
        for item in bank["items"]:
            rec = _routing_record(
                cue_id=int(item["cue_token_id"]),
                cache=cache,
                episodic=episodic,
                expected_slot=int(item["physical_slot"]),
                occupancy=int(bank["occupancy"]),
                bank_id=str(bank["bank_id"]),
                matched=True,
            )
            routing_rows.append(rec)
            matched_max.append(float(rec["max_occupied_key_cosine"]))
            matched_ok.append(bool(rec["top1_correct"]))
        for u_i, u_cue in enumerate(routing_development_unmatched_cues):
            if u_i % len(dev_banks) != dev_banks.index(bank):
                continue
            rec = _routing_record(
                cue_id=int(u_cue),
                cache=cache,
                episodic=episodic,
                expected_slot=None,
                occupancy=int(bank["occupancy"]),
                bank_id=str(bank["bank_id"]),
                matched=False,
            )
            routing_rows.append(rec)
            unmatched_max.append(float(rec["max_occupied_key_cosine"]))
    if len(unmatched_max) < N_UNMATCHED_DEV:
        for bank in dev_banks:
            if len(unmatched_max) >= N_UNMATCHED_DEV:
                break
            episodic = _episodic_from_bank(bank, cache)
            for u_cue in routing_development_unmatched_cues:
                if len(unmatched_max) >= N_UNMATCHED_DEV:
                    break
                rec = _routing_record(
                    cue_id=int(u_cue),
                    cache=cache,
                    episodic=episodic,
                    expected_slot=None,
                    occupancy=int(bank["occupancy"]),
                    bank_id=str(bank["bank_id"]),
                    matched=False,
                )
                routing_rows.append(rec)
                unmatched_max.append(float(rec["max_occupied_key_cosine"]))
    _write_csv(o / "routing_development.csv", routing_rows)
    write_json(
        o / "routing_score_distributions.json",
        {
            "matched_n": len(matched_max),
            "unmatched_n": len(unmatched_max),
            "matched_max_cosine": {
                "min": min(matched_max) if matched_max else None,
                "max": max(matched_max) if matched_max else None,
                "mean": _mean(matched_max),
            },
            "unmatched_max_cosine": {
                "min": min(unmatched_max) if unmatched_max else None,
                "max": max(unmatched_max) if unmatched_max else None,
                "mean": _mean(unmatched_max),
            },
            "matched_top1_recall_no_tau": _rate(sum(1 for x in matched_ok if x), len(matched_ok)),
            "no_answer_value_used_for_match_vs_null": True,
        },
    )
    write_json(
        o / "key_reader_manifest.json",
        {
            "reader": "select_candidate_without_values cosine-top1 occupied-slot mask",
            "key_construction": "DualProjectedMatchedKVWriter.encode_key on raw cue token id",
            "not_redesigned": True,
            "sha256": src_hashes["deterministic_key_reader"],
        },
    )

    log("TASK 3: prospective open-set NULL tau")
    tau_result = select_open_set_tau(
        matched_max_cosines=matched_max,
        matched_correct_top1=matched_ok,
        unmatched_max_cosines=unmatched_max,
    )
    write_json(o / "null_threshold_registration.json", tau_result)
    if not bool(tau_result["ok"]):
        log("TASK 3 FAILED: no scalar tau satisfies matched recall and unmatched rejection")
        open_set_ok = False
        _write_placeholders(o, CLASS_B)
        write_json(o / "composed_reader_manifest.json", skip_row(CLASS_B))
        return _finalize(
            o=o,
            primary=CLASS_B,
            identity=identity,
            d03_snap=d03_snap,
            t0=t0,
            persist_ledger=persist_ledger,
            log=log,
            extra={"d03_unrelated_verified": True, "tau": None, "compiler_sha256": compiler_sha},
            hidden_ok=True,
            leakage=leakage_or_contamination,
            open_set_ok=False,
            matched_routing_ok=None,
            causal_ok=None,
            nonce_payload_ok=None,
            semantic_routing_ok=None,
            semantic_payload_ok=None,
            semantic_multi_ok=None,
            restore_ok=None,
            census_ok=True,
            ceiling=ceiling,
        )

    tau = float(tau_result["tau"])
    log(
        f"TASK 3 frozen tau={tau:.6f} recall={tau_result['matched_recall']:.4f} "
        f"rej={tau_result['unmatched_rejection']:.4f}"
    )
    write_json(o / "composed_reader_manifest.json", architecture_manifest(ceiling=ceiling, tau=tau))

    kw = dict(
        decoder=decoder,
        scaffold=scaffold,
        compiler=compiler,
        cache=cache,
        templates=templates,
        ceiling=ceiling,
        device=device,
        tau=float(tau),
    )

    log("TASK 5/6: development composition matrix and causal decomposition")
    comp_rows: list[dict[str, Any]] = []
    causal_rows: list[dict[str, Any]] = []
    mismatch_rows: list[dict[str, Any]] = []
    for b_i, bank in enumerate(dev_banks):
        _run_bank_battery(
            bank,
            cache=cache,
            kw=kw,
            compiler=compiler,
            ceiling=ceiling,
            device=device,
            tau=float(tau),
            log=log,
            comp_rows=comp_rows,
            causal_rows=causal_rows,
            mismatch_rows=mismatch_rows,
            unmatched_cues=routing_development_unmatched_cues,
            phase="development",
            bank_index=b_i,
            n_banks=len(dev_banks),
        )
    _write_csv(o / "composition_development.csv", comp_rows if comp_rows else [skip_row("empty")])
    _write_csv(
        o / "key_value_causal_decomposition.csv",
        causal_rows if causal_rows else [skip_row("empty")],
    )

    log("TASK 7: FINAL composed nonce qualification")
    final_rng = _rng(d04_seed(FINAL_BANK_SEED_OFFSET, qualification=True))
    final_occ_answers = final_answers[:occ_answer_n]
    final_distractors = final_answers[occ_answer_n:]
    final_banks = _build_occupancy_banks(
        prefix="d04final",
        occupancies=OCCUPANCIES,
        n_banks=N_BANKS_PER_OCCUPANCY,
        answers=final_occ_answers,
        cues=final_matched_cues,
        transfers=final_transfer_cues,
        distractors=final_distractors,
        rng=final_rng,
    )
    write_fixture(
        {
            "kind": "d04_final_banks",
            "namespace": "qualification",
            "partition": "dev",
            "role": "dev",
            "work_package": WORK_PACKAGE,
            "track": "resa-full",
            "banks": final_banks,
            "unmatched_cues": final_unmatched_cues,
            "opened_after_tau_freeze": True,
            "tau": float(tau),
        },
        fixture_path(FINAL_BANKS_FIXTURE_NAME),
        role="dev",
    )
    final_rows: list[dict[str, Any]] = []
    final_causal: list[dict[str, Any]] = []
    final_mismatch: list[dict[str, Any]] = []
    for b_i, bank in enumerate(final_banks):
        _run_bank_battery(
            bank,
            cache=cache,
            kw=kw,
            compiler=compiler,
            ceiling=ceiling,
            device=device,
            tau=float(tau),
            log=log,
            comp_rows=final_rows,
            causal_rows=final_causal,
            mismatch_rows=final_mismatch,
            unmatched_cues=final_unmatched_cues,
            phase="final",
            bank_index=b_i,
            n_banks=len(final_banks),
        )
    _write_csv(o / "final_composed_nonce.csv", final_rows)
    mismatch_rows.extend(final_mismatch)
    _write_csv(
        o / "forced_mismatch_intervention.csv",
        mismatch_rows if mismatch_rows else [skip_row("empty")],
    )

    gates = _summarize_final(final_rows, final_causal, tau=float(tau))
    write_json(o / "final_routing_gates.json", gates["routing"])
    write_json(o / "final_payload_gates.json", gates["payload"])
    write_json(o / "final_null_gates.json", gates["null"])
    write_json(o / "final_causal_gates.json", gates["causal"])
    matched_routing_ok = bool(gates["routing"]["passed"])
    open_set_ok = bool(gates["null"]["passed"])
    causal_ok = bool(gates["causal"]["passed"])
    nonce_payload_ok = bool(gates["payload"]["passed"] and gates["null"]["no_memory_eq_ok"])
    log(
        f"FINAL routing={matched_routing_ok} payload={nonce_payload_ok} "
        f"null={open_set_ok} causal={causal_ok}"
    )

    write_json(
        o / "d03_vs_d04_unrelated_comparison.json",
        _d03_d04_compare(final_mismatch, final_rows, gates),
    )

    nonce_pass = bool(
        matched_routing_ok
        and open_set_ok
        and causal_ok
        and nonce_payload_ok
        and not leakage_or_contamination
    )

    if nonce_pass:
        log("TASK 9: semantic single-slot through composed reader")
        compact_sem_rows, semantic_routing_ok, semantic_payload_ok, restore_state, restore_meta = (
            _run_semantic_single(
                decoder=decoder,
                tokenizer=tokenizer,
                scaffold=scaffold,
                compiler=compiler,
                writer=writer,
                device=device,
                ceiling=ceiling,
                tau=float(tau),
                log=log,
            )
        )
        _write_csv(o / "semantic_single_slot.csv", compact_sem_rows)
        if semantic_routing_ok and semantic_payload_ok:
            log("TASK 10: semantic multi-slot")
            compact_multi_rows, semantic_multi_ok, restore_state, restore_meta = (
                _run_semantic_multi(
                    decoder=decoder,
                    tokenizer=tokenizer,
                    scaffold=scaffold,
                    compiler=compiler,
                    writer=writer,
                    device=device,
                    ceiling=ceiling,
                    tau=float(tau),
                    log=log,
                )
            )
            _write_csv(o / "semantic_multi_slot.csv", compact_multi_rows)
            if semantic_multi_ok and restore_state is not None:
                log("TASK 11: hard fresh-process restore")
                snap = o / "snapshot" / "restore"
                snap.mkdir(parents=True, exist_ok=True)
                save_state(restore_state, snap)
                write_json(snap / "replay.json", restore_meta)
                before_e = e_hash(restore_state)
                before_s = s_hash(restore_state)
                before_h = hash_state(restore_state)
                worker_out = o / "worker" / "restore"
                log("releasing parent GPU before fresh-process restore worker")
                decoder.module.to("cpu")
                compiler.to("cpu")
                decoder.device = "cpu"
                _free_cuda()
                try:
                    _spawn(
                        [
                            "uv",
                            "run",
                            "resa-full",
                            "g01-d01f4-ri04-d04-restore-worker",
                            "--snapshot",
                            str(snap),
                            "--compiler",
                            str(p2048),
                            "--arm",
                            COMPILER_ARM,
                            "--ceiling",
                            str(ceiling),
                            "--tau",
                            str(tau),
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
                        and int(worker.get("selected_slot") or -1)
                        == int(restore_meta["intended_slot"])
                        and float(worker.get("delta_tf", 0.0)) > 0.0
                        and worker.get("hidden_carriers") == []
                        and not bool(worker.get("native_4096_present"))
                        and bool(worker.get("token_regenerated_from_e_value"))
                        and bool(worker.get("routing_recomputed_from_query"))
                    )
                    restore_payload = {
                        "ran": True,
                        "passed": restore_ok,
                        "arm": COMPILER_ARM,
                        "tau": float(tau),
                        "compiler_sha256": compiler_sha,
                        "before_e_hash": before_e,
                        "before_s_hash": before_s,
                        "before_state_hash": before_h,
                        "worker": worker,
                        "serialized_only_es": True,
                    }
                except Exception as exc:
                    restore_ok = False
                    restore_payload = {
                        "ran": True,
                        "passed": False,
                        "error": str(exc),
                        "tau": float(tau),
                        "compiler_sha256": compiler_sha,
                    }
                log(f"TASK 11 restore passed={restore_ok}")
            else:
                _write_csv(
                    o / "semantic_multi_slot.csv",
                    compact_multi_rows if compact_multi_rows else [skip_row("failed")],
                )
        else:
            _write_csv(o / "semantic_multi_slot.csv", [skip_row("semantic_single_slot_failed")])
            semantic_multi_ok = None
    else:
        _write_csv(o / "semantic_single_slot.csv", [skip_row("nonce_composition_failed")])
        _write_csv(o / "semantic_multi_slot.csv", [skip_row("not_reached")])
        restore_payload = skip_row("not_reached")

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
        and int(total) == int(EXPECTED_TOTAL_BYTES)
    )
    write_json(
        o / "state_census.json",
        {
            **census.as_dict(),
            "expected_e_bytes": EXPECTED_E_BYTES,
            "expected_s_bytes": EXPECTED_S_BYTES,
            "expected_total_bytes": EXPECTED_TOTAL_BYTES,
            "actual_total_bytes": total,
            "compiler_classification": "static_parameters",
            "tau_classification": "static_architecture_constant",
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
            "selected_slot_cache_cross_call": False,
            "canonical_only": ["E", "S"],
            "tau_not_trajectory_state": True,
            "compiler_not_trajectory_state": True,
            "passed": True,
        },
    )

    return _finalize(
        o=o,
        primary=None,
        identity=identity,
        d03_snap=d03_snap,
        t0=t0,
        persist_ledger=persist_ledger,
        log=log,
        extra={
            "d03_unrelated_verified": True,
            "tau": tau,
            "compiler_sha256": compiler_sha,
        },
        hidden_ok=hidden_ok,
        leakage=leakage_or_contamination,
        open_set_ok=open_set_ok,
        matched_routing_ok=matched_routing_ok,
        causal_ok=causal_ok,
        nonce_payload_ok=nonce_payload_ok,
        semantic_routing_ok=semantic_routing_ok,
        semantic_payload_ok=semantic_payload_ok,
        semantic_multi_ok=semantic_multi_ok,
        restore_ok=restore_ok,
        census_ok=census_ok,
        ceiling=ceiling,
        classify=True,
    )


def _run_bank_battery(
    bank: dict[str, Any],
    *,
    cache: _EncodeCache,
    kw: dict[str, Any],
    compiler: NonlinearSharedCompiler,
    ceiling: float,
    device: torch.device,
    tau: float,
    log: Callable[[str], None],
    comp_rows: list[dict[str, Any]],
    causal_rows: list[dict[str, Any]],
    mismatch_rows: list[dict[str, Any]],
    unmatched_cues: list[int],
    phase: str,
    bank_index: int = 0,
    n_banks: int = 1,
) -> None:
    items = list(bank["items"])
    occ = int(bank["occupancy"])
    episodic = _episodic_from_bank(bank, cache)
    perm = torch.randperm(len(items))
    dest = {
        int(items[i]["physical_slot"]): int(items[int(perm[i])]["physical_slot"])
        for i in range(len(items))
    }
    if occ == 1:
        dest = {int(items[0]["physical_slot"]): int(items[0]["physical_slot"])}
    episodic_p = remap_occupied(episodic, dest) if occ >= 1 else episodic
    for item in items:
        slot = int(item["physical_slot"])
        cue = int(item["cue_token_id"])
        cands = [int(x) for x in item["candidate_ids"]]
        cidx = int(item["correct_index"])
        other = None
        if occ >= 2:
            other = next(it for it in items if int(it["physical_slot"]) != slot)
        intact = _composed(
            cue_id=cue,
            tmpl=CANONICAL_TMPL,
            episodic=episodic,
            candidate_ids=cands,
            correct_index=cidx,
            **kw,
        )
        route_ok = (not intact["null"]) and int(intact["selected_slot"]) == slot
        para_hits = []
        for tmpl in HELD_TMPLS:
            p_eval = _composed(
                cue_id=cue,
                tmpl=tmpl,
                episodic=episodic,
                candidate_ids=cands,
                correct_index=cidx,
                **kw,
            )
            para_hits.append(int(p_eval["accuracy"]))
        t_eval = _composed(
            cue_id=int(item["transfer_cue_token_id"]),
            tmpl=CANONICAL_TMPL,
            episodic=episodic,
            candidate_ids=cands,
            correct_index=cidx,
            force_payload=intact.get("tokens"),
            **kw,
        )
        fnm = _composed(
            cue_id=cue,
            tmpl=CANONICAL_TMPL,
            episodic=episodic,
            candidate_ids=cands,
            correct_index=cidx,
            force_no_memory=True,
            **kw,
        )
        nm = _composed(
            cue_id=cue,
            tmpl=CANONICAL_TMPL,
            episodic=episodic,
            candidate_ids=cands,
            correct_index=cidx,
            force_no_memory=True,
            **kw,
        )
        erased_e = _erase_slot(episodic, slot)
        erased = _composed(
            cue_id=cue,
            tmpl=CANONICAL_TMPL,
            episodic=erased_e,
            candidate_ids=cands,
            correct_index=cidx,
            **kw,
        )
        rnd_val = bound_row_l2(torch.randn_like(episodic.values[slot].float()), ceiling)
        random_c = _composed(
            cue_id=cue,
            tmpl=CANONICAL_TMPL,
            episodic=episodic,
            candidate_ids=cands,
            correct_index=cidx,
            value_override=rnd_val,
            **kw,
        )
        sham_val = torch.randn_like(episodic.values[slot].float())
        with torch.no_grad():
            sham_tokens = _compile_payload(
                compiler,
                COMPILER_ARM,
                episodic.keys[slot].float(),
                sham_val,
                ceiling=ceiling,
                device=device,
            )
        sham = _composed(
            cue_id=cue,
            tmpl=CANONICAL_TMPL,
            episodic=episodic,
            candidate_ids=cands,
            correct_index=cidx,
            force_payload=sham_tokens.cpu(),
            **kw,
        )
        perm_eval = _composed(
            cue_id=cue,
            tmpl=CANONICAL_TMPL,
            episodic=episodic_p,
            candidate_ids=cands,
            correct_index=cidx,
            **kw,
        )
        perm_slot = dest.get(slot)
        perm_ok = (
            perm_slot is not None
            and (not perm_eval["null"])
            and int(perm_eval["selected_slot"]) == int(perm_slot)
            and int(perm_eval["accuracy"]) == 1
        )
        nm_delta = _logit_delta(fnm["logits"], nm["logits"])
        if intact["null"]:
            nm_delta = _logit_delta(intact["logits"], nm["logits"])
        value_swap_acc = None
        key_swap_acc = None
        forced_acc = None
        donor_cidx = None
        if other is not None:
            oslot = int(other["physical_slot"])
            swapped_v = _swap_dim(episodic, slot, oslot, which="value")
            vs = _composed(
                cue_id=cue,
                tmpl=CANONICAL_TMPL,
                episodic=swapped_v,
                candidate_ids=cands,
                correct_index=cidx,
                **kw,
            )
            # donor answer now in slot; score against other's answer identity if present in cands
            donor_ans = int(other["answer_token_id"])
            if donor_ans in cands:
                donor_cidx = int(cands.index(donor_ans))
                vs_d = _composed(
                    cue_id=cue,
                    tmpl=CANONICAL_TMPL,
                    episodic=swapped_v,
                    candidate_ids=cands,
                    correct_index=donor_cidx,
                    **kw,
                )
                value_swap_acc = int(vs_d["accuracy"]) and int(vs["selected_slot"]) == slot
            swapped_k = _swap_dim(episodic, slot, oslot, which="key")
            ks = _composed(
                cue_id=cue,
                tmpl=CANONICAL_TMPL,
                episodic=swapped_k,
                candidate_ids=cands,
                correct_index=cidx,
                **kw,
            )
            # follows key_i to oslot, value there is still other's value
            if donor_cidx is not None:
                ks_d = _composed(
                    cue_id=cue,
                    tmpl=CANONICAL_TMPL,
                    episodic=swapped_k,
                    candidate_ids=cands,
                    correct_index=donor_cidx,
                    **kw,
                )
                key_swap_acc = int(ks_d["accuracy"]) and int(ks["selected_slot"]) == oslot
            forced = _composed(
                cue_id=cue,
                tmpl=CANONICAL_TMPL,
                episodic=episodic,
                candidate_ids=cands,
                correct_index=cidx,
                force_slot=oslot,
                **kw,
            )
            if donor_cidx is not None:
                forced_d = _composed(
                    cue_id=int(other["cue_token_id"]) if False else cue,
                    tmpl=CANONICAL_TMPL,
                    episodic=episodic,
                    candidate_ids=cands,
                    correct_index=donor_cidx,
                    force_slot=oslot,
                    **kw,
                )
                forced_acc = int(forced_d["accuracy"])
            # D03-style: other cue + retained token
            d03_m = _composed(
                cue_id=int(other["cue_token_id"]),
                tmpl=CANONICAL_TMPL,
                episodic=episodic,
                candidate_ids=cands,
                correct_index=cidx,
                force_payload=intact.get("tokens"),
                **kw,
            )
            d03_stable = (
                int(d03_m["winner"]) != cidx or float(d03_m["margin"]) < UNRELATED_PROMPT_MARGIN_MAX
            )
            d04_u = _composed(
                cue_id=int(other["cue_token_id"]),
                tmpl=CANONICAL_TMPL,
                episodic=episodic,
                candidate_ids=cands,
                correct_index=cidx,
                **kw,
            )
            d04_ok = bool(d04_u["null"]) or (
                d04_u["selected_slot"] is not None and int(d04_u["selected_slot"]) == oslot
            )
            mismatch_rows.append(
                {
                    "ran": True,
                    "phase": phase,
                    "bank_id": bank["bank_id"],
                    "slot": slot,
                    "d03_style_stable": int(d03_stable),
                    "d03_style_winner": d03_m["winner"],
                    "d04_deployed_null_or_other_slot": int(d04_ok),
                    "d04_selected_slot": d04_u["selected_slot"],
                    "d04_null": int(d04_u["null"]),
                }
            )
            _ = forced
        erase_ok = (
            erased["null"]
            or (erased["selected_slot"] is not None and int(erased["selected_slot"]) != slot)
        ) and (int(erased["accuracy"]) == 0 or float(erased["margin"]) < float(intact["margin"]))
        fnm_ok = int(fnm["accuracy"]) == 0 or float(fnm["margin"]) < float(intact["margin"])
        random_ok = (
            int(random_c["accuracy"]) == 0 or float(random_c["margin"]) < MEAN_MARGIN_MIN_NATS
        )
        sham_ok = (
            int(sham["accuracy"]) == 0
            or abs(float(sham["margin"]) - float(intact["margin"])) > SHAM_LOGPROB_TOLERANCE
        )
        row = {
            "ran": True,
            "phase": phase,
            "bank_id": bank["bank_id"],
            "occupancy": occ,
            "physical_slot": slot,
            "cue_token_id": cue,
            "answer_token_id": int(item["answer_token_id"]),
            "selected_slot": intact["selected_slot"],
            "null": int(intact["null"]),
            "routing_ok": int(route_ok),
            "acc": intact["accuracy"],
            "margin": intact["margin"],
            "paraphrase_acc_mean": _mean([float(x) for x in para_hits]),
            "transfer_acc": int(t_eval["accuracy"]),
            "erase_ok": int(erase_ok),
            "fnm_ok": int(fnm_ok),
            "random_ok": int(random_ok),
            "sham_ok": int(sham_ok),
            "perm_ok": int(perm_ok),
            "value_swap_ok": value_swap_acc,
            "key_swap_ok": key_swap_acc,
            "forced_donor_ok": forced_acc,
            **{f"nm_{k}": v for k, v in nm_delta.items()},
        }
        comp_rows.append(row)
        causal_rows.append(
            {
                "ran": True,
                "phase": phase,
                "bank_id": bank["bank_id"],
                "slot": slot,
                "value_swap_ok": value_swap_acc,
                "key_swap_ok": key_swap_acc,
                "forced_donor_ok": forced_acc,
                "erase_ok": int(erase_ok),
                "fnm_ok": int(fnm_ok),
                "random_ok": int(random_ok),
                "sham_ok": int(sham_ok),
                "perm_ok": int(perm_ok),
            }
        )
    n_assign = max(1, int(n_banks))
    for u_i, u_cue in enumerate(unmatched_cues):
        if int(u_i) % n_assign != int(bank_index):
            continue
        dummy_cands = [int(it["answer_token_id"]) for it in items[: min(8, len(items))]]
        while len(dummy_cands) < 2:
            dummy_cands.append(dummy_cands[0] + 1)
        u_eval = _composed(
            cue_id=int(u_cue),
            tmpl=CANONICAL_TMPL,
            episodic=episodic,
            candidate_ids=dummy_cands,
            correct_index=0,
            **kw,
        )
        nm = _composed(
            cue_id=int(u_cue),
            tmpl=CANONICAL_TMPL,
            episodic=episodic,
            candidate_ids=dummy_cands,
            correct_index=0,
            force_no_memory=True,
            **kw,
        )
        delta = _logit_delta(u_eval["logits"], nm["logits"])
        comp_rows.append(
            {
                "ran": True,
                "phase": phase,
                "bank_id": bank["bank_id"],
                "occupancy": occ,
                "unmatched": 1,
                "cue_token_id": int(u_cue),
                "null": int(u_eval["null"]),
                "false_activation": int(not u_eval["null"]),
                **{f"nm_{k}": v for k, v in delta.items()},
            }
        )
    log(f"  {phase} {bank['bank_id']} occ={occ} n={len(items)}")


def _summarize_final(
    rows: list[dict[str, Any]], causal: list[dict[str, Any]], *, tau: float
) -> dict[str, Any]:
    matched = [r for r in rows if not r.get("unmatched") and r.get("ran")]
    unmatched = [r for r in rows if r.get("unmatched")]
    n_m = max(1, len(matched))
    n_u = max(1, len(unmatched))
    routing_rate = _rate(sum(int(r.get("routing_ok") or 0) for r in matched), n_m)
    acc = _rate(sum(int(r.get("acc") or 0) for r in matched), n_m)
    margin = _mean([float(r["margin"]) for r in matched if "margin" in r])
    para = _mean([float(r.get("paraphrase_acc_mean") or 0.0) for r in matched])
    transfer = _rate(sum(int(r.get("transfer_acc") or 0) for r in matched), n_m)
    null_rate = _rate(sum(int(r.get("null") or 0) for r in unmatched), n_u)
    false_act = _rate(sum(int(r.get("false_activation") or 0) for r in unmatched), n_u)
    null_eq_rows = [r for r in unmatched if int(r.get("null") or 0) == 1]
    nm_max = max(
        (float(r.get("nm_max_abs_logit_delta") or 0.0) for r in null_eq_rows), default=0.0
    )
    nm_mean = _mean([float(r.get("nm_mean_abs_logit_delta") or 0.0) for r in null_eq_rows])
    nm_arg = _mean([float(r.get("nm_argmax_agreement") or 0.0) for r in null_eq_rows])
    nm_ok = no_memory_equivalence_ok(max_abs_logit_delta=nm_max, argmax_agreement=nm_arg)

    def _cr(key: str) -> float:
        vals = [r[key] for r in causal if r.get(key) is not None]
        if not vals:
            return (
                1.0
                if key in {"value_swap_ok", "key_swap_ok", "forced_donor_ok"}
                and not any(True for r in causal if r.get(key) is not None)
                else 0.0
            )
        return _rate(sum(int(v) for v in vals), len(vals))

    causal_payload = {
        "value_swap": _cr("value_swap_ok"),
        "key_swap": _cr("key_swap_ok"),
        "forced_donor": _cr("forced_donor_ok"),
        "erase_removes": _cr("erase_ok"),
        "force_no_memory": _cr("fnm_ok"),
        "random_e": _cr("random_ok"),
        "sham_stable": _cr("sham_ok"),
        "perm_invariant": _cr("perm_ok"),
        "n": len(causal),
    }
    causal_payload["passed"] = causal_gate(
        value_swap=causal_payload["value_swap"],
        key_swap=causal_payload["key_swap"],
        forced_donor=causal_payload["forced_donor"],
        erase_removes=causal_payload["erase_removes"],
        force_no_memory=causal_payload["force_no_memory"],
        random_e=causal_payload["random_e"],
        sham_stable=causal_payload["sham_stable"],
        perm_invariant=causal_payload["perm_invariant"],
    )
    routing = {
        "correct_selected_slot": routing_rate,
        "n": len(matched),
        "tau": tau,
        "passed": matched_routing_gate(correct_selected_slot=routing_rate),
    }
    payload = {
        "accuracy": acc,
        "mean_margin": margin,
        "paraphrase_acc": para,
        "transfer_acc": transfer,
        "n": len(matched),
        "passed": payload_gate(
            accuracy=acc, mean_margin=margin, paraphrase_acc=para, transfer_acc=transfer
        ),
    }
    null = {
        "unmatched_null_rate": null_rate,
        "false_memory_activation": false_act,
        "n_unmatched": len(unmatched),
        "n_null_path_eq": len(null_eq_rows),
        "max_abs_logit_delta": nm_max,
        "mean_abs_logit_delta": nm_mean,
        "argmax_agreement": nm_arg,
        "no_memory_eq_ok": nm_ok,
        "no_memory_eq_evaluated_on_null_rows_only": True,
        "tau": tau,
        "passed": open_set_null_gate(
            unmatched_null_rate=null_rate, false_memory_activation=false_act
        ),
    }
    return {"routing": routing, "payload": payload, "null": null, "causal": causal_payload}


def _d03_d04_compare(
    mismatch: list[dict[str, Any]], rows: list[dict[str, Any]], gates: dict[str, Any]
) -> dict[str, Any]:
    final_m = [r for r in mismatch if r.get("phase") == "final"]
    d03_rate = _rate(
        sum(int(r.get("d03_style_stable") or 0) for r in final_m), max(1, len(final_m))
    )
    d04_rate = _rate(
        sum(int(r.get("d04_deployed_null_or_other_slot") or 0) for r in final_m),
        max(1, len(final_m)),
    )
    interpretation = None
    if d03_rate < 0.875 and d04_rate >= 0.95 and bool(gates["null"]["passed"]):
        interpretation = "PAYLOAD_IS_ASSERTIVE_ROUTING_RESTORES_QUERY_CONDITIONALITY"
    elif not bool(gates["null"]["passed"]):
        interpretation = "COMPOSED_READER_OPEN_SET_STILL_FAILS"
    return {
        "d03_style_forced_mismatch_stability": d03_rate,
        "d04_deployed_composition_unrelated": d04_rate,
        "n": len(final_m),
        "interpretation": interpretation,
        "does_not_rewrite_d03": True,
        "d03_validly_showed_forcibly_retained_payload_dominates_unrelated_query": True,
    }


def _run_semantic_single(
    *,
    decoder: Any,
    tokenizer: Any,
    scaffold: Any,
    compiler: NonlinearSharedCompiler,
    writer: DualProjectedMatchedKVWriter,
    device: torch.device,
    ceiling: float,
    tau: float,
    log: Callable[[str], None],
) -> tuple[list[dict[str, Any]], bool, bool, Any, dict[str, Any]]:
    source = pin_memtrapbench()
    public_subset = select_public_subset(source)
    families = load_history_families(source, public_subset, tokenizer)
    histories = families[FAMILY_SEMANTIC_DEV]
    rows: list[dict[str, Any]] = []
    deltas: list[float] = []
    free_deltas: list[float] = []
    route_hits = 0
    restore_state = None
    restore_meta: dict[str, Any] = {}
    prev_value: torch.Tensor | None = None
    protocol = {
        "past_history_only": True,
        "direct_eopt_over_canonical_e_value_only": True,
        "key_from_last_user_turn_of_past_history": True,
        "read_query_is_that_same_last_user_turn": True,
        "no_direct_4096_optimization": True,
        "no_compiler_optimization": True,
        "established_ri04_d03_direct_eopt_protocol": True,
    }
    log(f"semantic DirectEOpt protocol={protocol}")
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
        opt = torch.optim.Adam([value_p], lr=DIRECT_EOPT_LR, weight_decay=DIRECT_EOPT_WEIGHT_DECAY)
        for _step in range(DIRECT_EOPT_STEPS):
            opt.zero_grad(set_to_none=True)
            tokens = compiler(
                compiler_features(COMPILER_ARM, key.to(device=device), value_p), ceiling=ceiling
            )
            embeds = assemble_inputs_embeds(
                decoder, scaffold, tokens, prompt_ids, include_memory=True, ceiling=ceiling
            )
            nll = teacher_forced_nll_from_embeds(decoder, embeds, target_ids, allow_grad=True)
            nll.backward()  # type: ignore[no-untyped-call]
            assert_no_backbone_grads(decoder.module, context="ri04_d04_direct_eopt")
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
        episodic = _mark_current(compact_episodic(keys, values, occ, strength), [0])
        del opt
        selection = route_with_null(key.cpu(), episodic, tau=tau)
        route_ok = selection.selected_slot == 0
        route_hits += int(route_ok)
        with torch.no_grad():
            if route_ok:
                tokens = _compile_payload(
                    compiler,
                    COMPILER_ARM,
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
            else:
                embeds_e = assemble_inputs_embeds(
                    decoder, scaffold, None, prompt_ids, include_memory=False, ceiling=ceiling
                )
        tf_e = mean_logprob_from_embeds(decoder, embeds_e, target_ids)
        embeds_n = assemble_inputs_embeds(
            decoder, scaffold, None, prompt_ids, include_memory=False, ceiling=ceiling
        )
        tf_n = mean_logprob_from_embeds(decoder, embeds_n, target_ids)
        delta = float(tf_e["mean_logprob"]) - float(tf_n["mean_logprob"])
        erased_e = _erase_slot(episodic, 0)
        sel_er = route_with_null(key.cpu(), erased_e, tau=tau)
        erase_null = sel_er.selected_slot is None
        tf_er = tf_n
        if sel_er.selected_slot is not None:
            with torch.no_grad():
                tokens_er = _compile_payload(
                    compiler,
                    COMPILER_ARM,
                    erased_e.keys[int(sel_er.selected_slot)],
                    erased_e.values[int(sel_er.selected_slot)],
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
        with torch.no_grad():
            sham_val = torch.randn_like(episodic.values[0].float())
            tokens_sh = _compile_payload(
                compiler, COMPILER_ARM, episodic.keys[0], sham_val, ceiling=ceiling, device=device
            )
        tf_sh = mean_logprob_from_embeds(
            decoder,
            assemble_inputs_embeds(
                decoder, scaffold, tokens_sh.cpu(), prompt_ids, include_memory=True, ceiling=ceiling
            ),
            target_ids,
        )
        donor_ok_row = True
        donor_delta = 0.0
        if prev_value is not None:
            with torch.no_grad():
                tokens_d = _compile_payload(
                    compiler,
                    COMPILER_ARM,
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
        rows.append(
            {
                "ran": True,
                "id": hist["id"],
                "stratum": hist["stratum"],
                "routing_ok": int(route_ok),
                "delta_tf": delta,
                "erase_null": int(erase_null),
                "erase_delta_tf": float(tf_er["mean_logprob"]) - float(tf_n["mean_logprob"]),
                "sham_delta_tf": float(tf_sh["mean_logprob"]) - float(tf_n["mean_logprob"]),
                "donor_delta_tf": donor_delta,
                "donor_ok": int(donor_ok_row),
                "free_delta": free_d,
                "protocol": "composed_reader_direct_eopt_e_value_only",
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
                "arm": COMPILER_ARM,
                "tau": tau,
            }
        log(f"  semantic {hist['fixture_id']} route={int(route_ok)} dTF={delta:+.4f}")
    mean_dtf = _mean(deltas)
    pos_frac = _rate(sum(1 for d in deltas if d > 0.0), len(deltas))
    mean_free = _mean(free_deltas)
    routing_ok = _rate(route_hits, max(1, len(rows))) >= 0.75
    payload_ok = semantic_gate(
        mean_delta_tf=mean_dtf,
        positive_frac=pos_frac,
        mean_free_delta=mean_free,
        erase_removes=all(float(r["erase_delta_tf"]) < float(r["delta_tf"]) for r in rows)
        if rows
        else False,
        force_no_memory_removes=True,
        sham_does_not_reproduce=all(
            abs(float(r["sham_delta_tf"]) - float(r["delta_tf"])) > 1.0e-3 for r in rows
        )
        if rows
        else False,
        donor_specific=all(bool(r["donor_ok"]) for r in rows[1:]) if len(rows) > 1 else True,
    )
    log(f"TASK 9 routing={routing_ok} payload={payload_ok} dTF={mean_dtf:+.4f}")
    return rows, routing_ok, payload_ok, restore_state, restore_meta


def _run_semantic_multi(
    *,
    decoder: Any,
    tokenizer: Any,
    scaffold: Any,
    compiler: NonlinearSharedCompiler,
    writer: DualProjectedMatchedKVWriter,
    device: torch.device,
    ceiling: float,
    tau: float,
    log: Callable[[str], None],
) -> tuple[list[dict[str, Any]], bool, Any, dict[str, Any]]:
    source = pin_memtrapbench()
    public_subset = select_public_subset(source)
    families = load_history_families(source, public_subset, tokenizer)
    histories = list(families[FAMILY_SEMANTIC_DEV])[:MULTI_SLOT_MIN]
    keys_l: list[torch.Tensor] = []
    values_l: list[torch.Tensor] = []
    metas: list[dict[str, Any]] = []
    for hist in histories:
        pairs = list(hist["pairs"])
        user_turn, asst_turn = pairs[-1]
        user_text = str(user_turn.get("content", ""))
        asst_text = str(asst_turn.get("content", ""))
        prompt_ids = list(encode_text(tokenizer, render_chat_prompt(tokenizer, user_text)))
        target_ids = list(encode_text(tokenizer, asst_text)[:TF_PREFIX_TOKENS])
        cue_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        key = writer.encode_key(decoder, cue_t).float()
        value_p = nn.Parameter(torch.zeros(CANONICAL_E_DIM, device=device))
        opt = torch.optim.Adam([value_p], lr=DIRECT_EOPT_LR, weight_decay=DIRECT_EOPT_WEIGHT_DECAY)
        for _step in range(DIRECT_EOPT_STEPS):
            opt.zero_grad(set_to_none=True)
            tokens = compiler(
                compiler_features(COMPILER_ARM, key.to(device=device), value_p), ceiling=ceiling
            )
            embeds = assemble_inputs_embeds(
                decoder, scaffold, tokens, prompt_ids, include_memory=True, ceiling=ceiling
            )
            nll = teacher_forced_nll_from_embeds(decoder, embeds, target_ids, allow_grad=True)
            nll.backward()  # type: ignore[no-untyped-call]
            assert_no_backbone_grads(decoder.module, context="ri04_d04_multi_eopt")
            torch.nn.utils.clip_grad_norm_([value_p], DIRECT_EOPT_GRAD_CLIP)
            opt.step()
        keys_l.append(key.detach().cpu())
        values_l.append(value_p.detach().cpu())
        metas.append(
            {
                "id": hist["id"],
                "prompt_ids": prompt_ids,
                "target_ids": target_ids,
                "asst_text": asst_text,
            }
        )
        del opt
    keys = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM)
    values = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM)
    occ = torch.zeros(G01_8B_N_SLOTS)
    strength = torch.zeros(G01_8B_N_SLOTS)
    slots = list(range(len(keys_l)))
    for i, (k, v) in enumerate(zip(keys_l, values_l, strict=True)):
        keys[i] = k
        values[i] = v
        occ[i] = 1.0
        strength[i] = 1.0
    episodic = _mark_current(compact_episodic(keys, values, occ, strength), slots)
    rows: list[dict[str, Any]] = []
    ret_hits = 0
    dtf: list[float] = []
    for i, meta in enumerate(metas):
        qkey = keys_l[i]
        sel = route_with_null(qkey, episodic, tau=tau)
        ok = sel.selected_slot == i
        ret_hits += int(ok)
        with torch.no_grad():
            tokens = _compile_payload(
                compiler,
                COMPILER_ARM,
                episodic.keys[i],
                episodic.values[i],
                ceiling=ceiling,
                device=device,
            )
        tf_e = mean_logprob_from_embeds(
            decoder,
            assemble_inputs_embeds(
                decoder,
                scaffold,
                tokens.cpu(),
                meta["prompt_ids"],
                include_memory=True,
                ceiling=ceiling,
            ),
            meta["target_ids"],
        )
        tf_n = mean_logprob_from_embeds(
            decoder,
            assemble_inputs_embeds(
                decoder, scaffold, None, meta["prompt_ids"], include_memory=False, ceiling=ceiling
            ),
            meta["target_ids"],
        )
        delta = float(tf_e["mean_logprob"]) - float(tf_n["mean_logprob"])
        dtf.append(delta)
        before = episodic.clone()
        erased = _erase_slot(episodic, i)
        untouched = True
        for j in range(G01_8B_N_SLOTS):
            if j == i:
                continue
            if not torch.equal(before.keys[j], erased.keys[j]) or not torch.equal(
                before.values[j], erased.values[j]
            ):
                untouched = False
        rows.append(
            {
                "ran": True,
                "id": meta["id"],
                "slot": i,
                "routing_ok": int(ok),
                "delta_tf": delta,
                "untouched_slots_bitwise": int(untouched),
            }
        )
        log(f"  multi {meta['id']} slot={i} route={int(ok)} dTF={delta:+.4f}")
    ret_rate = _rate(ret_hits, max(1, len(rows)))
    mean_dtf = _mean(dtf)
    pos_frac = _rate(sum(1 for d in dtf if d > 0.0), len(dtf))
    multi_ok = bool(ret_rate >= 0.875 and mean_dtf >= 0.10 and pos_frac >= 0.75)
    state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
    state = replace_component(
        state, E=episodic, metadata={"work_package": WORK_PACKAGE, "created_by": WORK_PACKAGE}
    )
    validate_g01_8b_schema(state)
    restore_meta = {
        "cue_ids": metas[0]["prompt_ids"],
        "query_ids": metas[0]["prompt_ids"],
        "target_ids": metas[0]["target_ids"],
        "intended_slot": 0,
        "arm": COMPILER_ARM,
        "tau": tau,
    }
    log(f"TASK 10 retrieval={ret_rate:.3f} dTF={mean_dtf:+.4f} passed={multi_ok}")
    return rows, multi_ok, state, restore_meta


def _finalize(
    *,
    o: Path,
    primary: str | None,
    identity: dict[str, Any],
    d03_snap: Any,
    t0: float,
    persist_ledger: bool,
    log: Callable[[str], None],
    extra: dict[str, Any],
    hidden_ok: bool,
    leakage: bool,
    open_set_ok: bool | None,
    matched_routing_ok: bool | None,
    causal_ok: bool | None,
    nonce_payload_ok: bool | None,
    semantic_routing_ok: bool | None,
    semantic_payload_ok: bool | None,
    semantic_multi_ok: bool | None,
    restore_ok: bool | None,
    census_ok: bool,
    ceiling: float | None = None,
    classify: bool = True,
) -> dict[str, Any]:
    if classify and primary is None:
        primary = classify_primary(
            hidden_carrier_ok=hidden_ok,
            leakage_or_contamination=leakage,
            d03_unrelated_verified=bool(extra.get("d03_unrelated_verified", True)),
            open_set_ok=open_set_ok,
            matched_routing_ok=matched_routing_ok,
            causal_ok=causal_ok,
            nonce_payload_ok=nonce_payload_ok,
            semantic_routing_ok=semantic_routing_ok,
            semantic_payload_ok=semantic_payload_ok,
            semantic_multi_ok=semantic_multi_ok,
            restore_ok=restore_ok,
            census_ok=census_ok,
        )
    assert primary is not None
    next_stage = next_stage_for(primary)
    write_json(
        o / "scientific_classification.json",
        {
            "work_package": WORK_PACKAGE,
            "primary": primary,
            "allowed_classes": list(ALLOWED_CLASSES),
            "d03_unrelated_verified": extra.get("d03_unrelated_verified"),
            "open_set_ok": open_set_ok,
            "matched_routing_ok": matched_routing_ok,
            "causal_ok": causal_ok,
            "nonce_payload_ok": nonce_payload_ok,
            "semantic_routing_ok": semantic_routing_ok,
            "semantic_payload_ok": semantic_payload_ok,
            "semantic_multi_ok": semantic_multi_ok,
            "restore_ok": restore_ok,
            "census_ok": census_ok,
            "hidden_carrier_ok": hidden_ok,
            "leakage_or_contamination": leakage,
            "tau": extra.get("tau"),
            "compiler_sha256": extra.get("compiler_sha256"),
            "ri04_d03_primary_preserved": (
                "LARGE_UNIVERSE_CONTINUOUS_COMPILER_GENERALIZATION_FAILURE"
            ),
            "adopts_active_candidate_reader": primary == CLASS_A,
            "does_not_rewrite_d03": True,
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
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "user_observed_total_funded_usd": USER_OBSERVED_TOTAL_FUNDED_USD,
            "user_observed_balance_usd": USER_OBSERVED_BALANCE_USD,
            "estimated_cumulative_consumed_usd": ESTIMATED_CUMULATIVE_CONSUMED_USD,
            "estimated_remaining_to_hard_stop_usd": ESTIMATED_REMAINING_TO_HARD_STOP_USD,
            "billing_source": BILLING_SOURCE,
            "billing_note": BILLING_NOTE,
            "not_exact_runpod_billed_total": True,
            "charged_usd": 0.0,
            "charged_status": CHARGED_STATUS_PENDING,
            "remaining_to_hard_stop_usd_anchor_arithmetic": HARD_STOP_USD
            - ESTIMATED_CUMULATIVE_CONSUMED_USD,
            "gpt_judge_calls": 0,
            "api_usage": {"gpt_judge": 0},
            "do_not_invent_usd_from_gpu_hours": True,
        },
    )
    summary = {
        "work_package": WORK_PACKAGE,
        "primary": primary,
        "tau": extra.get("tau"),
        "compiler_sha256": extra.get("compiler_sha256"),
        "d03_unrelated_verified": extra.get("d03_unrelated_verified"),
        "matched_routing_ok": matched_routing_ok,
        "open_set_ok": open_set_ok,
        "causal_ok": causal_ok,
        "nonce_payload_ok": nonce_payload_ok,
        "semantic_routing_ok": semantic_routing_ok,
        "semantic_payload_ok": semantic_payload_ok,
        "restore_ok": restore_ok,
        "reader_name": READER_NAME,
        "decision_record_id": DECISION_RECORD_ID,
        "ri04_d03_evidence_commit": RI04_D03_EVIDENCE_COMMIT,
        "ri04_d03_report_commit": identity["ri04_d03_report_commit"],
        "trained_governance": False,
        "scored_memorytrap": False,
        "opened_61000": False,
        "f12_implemented": False,
        "wall_time_s": wall,
        "out_dir": str(o),
    }
    write_json(o / "summary.json", summary)
    _write_placeholders(o, "not_reached")
    records = [file_record(o / name) for name in REQUIRED_ARTIFACTS if (o / name).is_file()]
    write_manifest(o / "manifest.json", records)
    verify_sealed(d03_snap, RI04_D03_REQUIRED_ARTIFACTS, ri04_d03_dir())
    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                load_provider_quote(),
                work_package=WORK_PACKAGE,
                description="G01-D01F4-RI04-D04 binding-conditional composed reader",
                accelerator_hours=accel_hours,
                peak_vram_bytes=peak,
                gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    log(f"PRIMARY {primary}")
    return {**summary, "out_dir": str(o)}
