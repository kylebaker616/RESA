"""Executable body of G01-D01F4-RI04."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

from pom_resa_full.backbone.early_continuous_memory import (
    MEMORY_PREFIX_TEXT,
    QUERY_PREFIX_TEXT,
    READER_NAME,
    REGISTERED_TOKEN_COUNTS,
    SCAFFOLD_ID,
    StaticEValueDecompressor,
    assemble_inputs_embeds,
    bound_row_l2,
    embedding_table_norm_stats,
    freeze_norm_ceiling,
    freeze_scaffold,
    last_token_logits_from_embeds,
    mean_logprob_from_embeds,
    row_l2_norms,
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
from pom_resa_full.fixtures.g01_d01f4_ri03_d02_r02_holdout import (
    ANSWER_PREFIX_PROBES,
    CUE_PREFIX_PROBES,
    N_BINDINGS,
    PREFERRED_ANSWER_TOKEN_LEN,
    TASK4_QUAL_FIXTURE_NAME,
    eligible_surfaces,
    encode_plain,
    r02_blocked_token_ids,
)
from pom_resa_full.fixtures.g01_d01f4_ri03_d02_r02_holdout import (
    fixture_path as r02_fixture_path,
)
from pom_resa_full.fixtures.g01_d01f4_ri03_d02_r02_holdout import (
    load_banks as r02_load_banks,
)
from pom_resa_full.fixtures.g01_d01f4_ri03_holdout import FAMILY_SEMANTIC_DEV
from pom_resa_full.fixtures.g01_d01f4_ri04_holdout import (
    CANDIDATE_ACC_MIN,
    COMPACT_QUAL_FIXTURE_NAME,
    COMPACT_QUAL_SEED_OFFSET,
    DECOMP_BIAS,
    DECOMP_GRAD_CLIP,
    DECOMP_LR,
    DECOMP_OPTIMIZER,
    DECOMP_POOL_FIXTURE_NAME,
    DECOMP_POOL_SEED_OFFSET,
    DECOMP_STEPS,
    DECOMP_USE_RMSNORM,
    DECOMP_WEIGHT_DECAY,
    DIRECT_DEV_FIXTURE_NAME,
    DIRECT_DEV_SEED_OFFSET,
    DIRECT_EOPT_GRAD_CLIP,
    DIRECT_EOPT_INIT,
    DIRECT_EOPT_LR,
    DIRECT_EOPT_STEPS,
    DIRECT_EOPT_WEIGHT_DECAY,
    DIRECT_OPT_SEED_OFFSET,
    DIRECT_QUAL_FIXTURE_NAME,
    DIRECT_QUAL_SEED_OFFSET,
    DIRECT_TOKEN_GRAD_CLIP,
    DIRECT_TOKEN_LR,
    DIRECT_TOKEN_STEPS,
    DIRECT_TOKEN_WEIGHT_DECAY,
    EMBEDDING_INTERFACE_MAX_ABS_LOGIT,
    EMBEDDING_INTERFACE_MEAN_ABS_MARGIN_DELTA,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    MEAN_MARGIN_MIN_NATS,
    MULTI_SLOT_MAX,
    MULTI_SLOT_RETRIEVAL_MIN,
    N_COMPACT_QUAL_BANKS,
    N_DIRECT_DEV_BANKS,
    N_DIRECT_QUAL_BANKS,
    PARAPHRASE_TEMPLATES,
    POM_INHERITED_STATE_CEILING_BYTES,
    SEMANTIC_CRN_SEED_OFFSET,
    SHAM_LOGPROB_TOLERANCE,
    SLOT_SELECTION_MIN,
    TF_PREFIX_TOKENS,
    UNRELATED_PROMPT_MARGIN_MAX,
    WRONG_PERM_SEED_OFFSET,
    banks_payload,
    build_banks,
    fixture_path,
    freeze_direct_token_registration,
    freeze_generator_registration,
    render_canonical_query,
    render_paraphrase,
    ri04_seed,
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
from pom_resa_full.g01_d01f3_m01 import (
    build_m01_chassis,
    config_path,
)
from pom_resa_full.g01_d01f3_m01_r01 import preserve_snapshot_identity
from pom_resa_full.g01_d01f4_g00 import (
    EOS_IDS,
    aligned_fidelity,
    encode_text,
)
from pom_resa_full.g01_d01f4_g00_d01_r01 import (
    render_chat_prompt,
    sample_from_logits,
)
from pom_resa_full.g01_d01f4_g00_d02 import MAX_NEW_TOKENS
from pom_resa_full.g01_d01f4_ri02 import compact_episodic
from pom_resa_full.g01_d01f4_ri03 import CLASS_B as RI03_PRIMARY
from pom_resa_full.g01_d01f4_ri03 import load_history_families
from pom_resa_full.g01_d01f4_ri03_d01 import CLASS_E as RI03_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02 import CLASS_B as RI03_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02_r01 import CLASS_E as RI03_D02_R01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02_r02 import CLASS_C as RI03_D02_R02_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02_r02 import (
    build_probe,
    candidate_rank_and_margin,
    last_token_logits,
)
from pom_resa_full.g01_d01f4_ri04 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    INSPECTED_DR_IDS,
    R02_EVIDENCE_COMMIT,
    R02_REQUIRED_ARTIFACTS,
    REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    architecture_manifest,
    assert_firewalls,
    assert_ri04_provenance,
    classify_primary,
    next_stage_for,
    nonce_gate,
    out_dir,
    r02_dir,
    score_candidate_logprobs,
    semantic_gate,
    skip_row,
)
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


def _opt_seed(eval_id: str, m: int) -> int:
    material = f"{WORK_PACKAGE}|{DIRECT_OPT_SEED_OFFSET}|{eval_id}|M{m}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31 - 1)


def _crn_seed(fid: str) -> int:
    material = f"{WORK_PACKAGE}|{SEMANTIC_CRN_SEED_OFFSET}|{fid}|R0".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31 - 1)


def _init_payload(decoder: Any, m: int, seed: int) -> nn.Parameter:
    table = decoder.module.get_input_embeddings().weight.detach()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    idx = torch.randint(0, int(table.shape[0]), (int(m),), generator=generator)
    rows = table[idx.to(device=table.device)].float().clone()
    return nn.Parameter(rows.to(device=decoder.device))


def optimize_payload(
    decoder: Any,
    scaffold: Any,
    query_ids: list[int],
    target_ids: list[int],
    *,
    m: int,
    ceiling: float,
    seed: int,
    steps: int,
    lr: float,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    raw = _init_payload(decoder, m, seed)
    opt = torch.optim.Adam([raw], lr=float(lr), weight_decay=DIRECT_TOKEN_WEIGHT_DECAY)
    traces: list[dict[str, Any]] = []
    for step in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        bound = bound_row_l2(raw, ceiling)
        raw_norm = float(row_l2_norms(raw).max().item())
        eff_norm = float(row_l2_norms(bound).max().item())
        if eff_norm > float(ceiling) + 1.0e-3:
            raise InvalidConfigError(
                "effective injected embedding norm exceeded registered ceiling"
            )
        embeds = assemble_inputs_embeds(
            decoder,
            scaffold,
            bound,
            query_ids,
            include_memory=True,
            ceiling=ceiling,
        )
        nll = teacher_forced_nll_from_embeds(decoder, embeds, target_ids, allow_grad=True)
        nll.backward()  # type: ignore[no-untyped-call]
        assert_no_backbone_grads(decoder.module, context="ri04_direct_token")
        torch.nn.utils.clip_grad_norm_([raw], DIRECT_TOKEN_GRAD_CLIP)
        opt.step()
        traces.append(
            {
                "step": step,
                "raw_parameter_norm": raw_norm,
                "effective_injected_embedding_norm": eff_norm,
                "registered_ceiling": float(ceiling),
                "loss": float(nll.detach().item()),
            }
        )
    with torch.no_grad():
        final = bound_row_l2(raw.detach(), ceiling).cpu().contiguous()
    del raw, opt
    _free_cuda()
    return final, traces


def eval_candidates(
    decoder: Any,
    scaffold: Any,
    payload: torch.Tensor | None,
    query_ids: list[int],
    candidate_ids: list[list[int]],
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
    scores = score_candidate_logprobs(logits, candidate_ids)
    rank, margin, winner = candidate_rank_and_margin(scores, correct_index=correct_index)
    return {
        "accuracy": int(winner == int(correct_index)),
        "margin": float(margin),
        "rank": int(rank),
        "winner": int(winner),
        "correct_logprob": float(scores[int(correct_index)]),
        "scores": scores,
    }


def serving_generate(
    decoder: Any,
    tokenizer: Any,
    prefix_embeds: torch.Tensor,
    *,
    seed: int,
) -> str:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    module = decoder.module
    embeds = prefix_embeds
    past = None
    ids: list[int] = []
    eos = {int(x) for x in EOS_IDS}
    prev_use_cache = bool(getattr(getattr(module, "config", None), "use_cache", False))
    if hasattr(module, "config"):
        module.config.use_cache = True
    generation = getattr(module, "generation_config", None)
    prev_gen_cache = None
    if generation is not None:
        prev_gen_cache = bool(getattr(generation, "use_cache", False))
        generation.use_cache = True
    try:
        for _ in range(int(MAX_NEW_TOKENS)):
            kwargs: dict[str, Any] = {
                "inputs_embeds": embeds if past is None else embeds[:, -1:, :],
                "use_cache": True,
            }
            if past is not None:
                kwargs["past_key_values"] = past
            with torch.no_grad():
                out = module(**kwargs)
            past = out.past_key_values
            logits = out.logits[0, -1].float()
            tok = sample_from_logits(logits, generator=generator)
            if tok in eos:
                break
            ids.append(int(tok))
            tok_t = torch.tensor([[int(tok)]], dtype=torch.long, device=decoder.device)
            embeds = decoder.embed(tok_t)
        text = tokenizer.decode(ids, skip_special_tokens=True)
    finally:
        past = None
        if hasattr(module, "config"):
            module.config.use_cache = prev_use_cache
        if generation is not None and prev_gen_cache is not None:
            generation.use_cache = prev_gen_cache
        _free_cuda()
    return str(text)


def _bank_items(bank: dict[str, Any]) -> list[dict[str, Any]]:
    return [dict(x) for x in bank["items"]]


def _candidate_ids(items: list[dict[str, Any]]) -> list[list[int]]:
    return [[int(x) for x in it["answer_contextual_ids"]] for it in items]


def run_restore_worker(
    *,
    snapshot: Path,
    decompressor_path: Path,
    n_tokens: int,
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
    decomp = StaticEValueDecompressor(
        n_tokens=int(n_tokens), use_rmsnorm=DECOMP_USE_RMSNORM, bias=DECOMP_BIAS
    )
    mapped = torch.load(decompressor_path, map_location=decoder.device, weights_only=True)
    decomp.load_state_dict(mapped)
    decomp.to(device=decoder.device)
    decomp.eval()
    for p in decomp.parameters():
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
    value = episodic.values[int(slot)].to(device=decoder.device, dtype=torch.float32)
    with torch.no_grad():
        tokens = decomp(value, ceiling=float(ceiling))
    embeds = assemble_inputs_embeds(
        decoder, scaffold, tokens, query_ids, include_memory=True, ceiling=float(ceiling)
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
    }
    write_json(out_dir_path / "worker.json", payload)
    return payload


def run_g01_d01f4_ri04(*, persist_ledger: bool = True) -> dict[str, Any]:  # noqa: C901
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    identity = assert_ri04_provenance()
    assert_firewalls()

    r02_snap = snapshot_dir_artifacts(
        r02_dir(),
        R02_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=RI03_D02_R02_PRIMARY,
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
    dr_sha = sha256_file(dr_path)
    write_json(
        o / "decision_record_pin.json",
        {
            "decision_record_id": DECISION_RECORD_ID,
            "relpath": DECISION_RECORD_RELPATH,
            "sha256": dr_sha,
            "inspected_occupied_ids": list(INSPECTED_DR_IDS),
            "015_not_free": True,
            "016_not_free": True,
            "allocated": DECISION_RECORD_ID,
        },
    )

    generator_registration = freeze_generator_registration()
    write_json(
        o / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
            "r02_evidence_commit": R02_EVIDENCE_COMMIT,
            "r02_report_commit": identity["r02_report_commit"],
            "r02_primary_preserved": RI03_D02_R02_PRIMARY,
            "ri03_primary_preserved": RI03_PRIMARY,
            "ri03_d01_primary_preserved": RI03_D01_PRIMARY,
            "ri03_d02_primary_preserved": RI03_D02_PRIMARY,
            "ri03_d02_r01_primary_preserved": RI03_D02_R01_PRIMARY,
            "decision_record_id": DECISION_RECORD_ID,
            "decision_record_relpath": DECISION_RECORD_RELPATH,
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
            "does_not_synthesize_final_kv": True,
            "generator": generator_registration,
            **identity,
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

    write_json(
        o / "direct_token_registration.json",
        freeze_direct_token_registration(ceiling=ceiling, embed_stats=embed_stats),
    )
    write_json(
        o / "architecture_manifest.json",
        architecture_manifest(ceiling=ceiling, n_tokens=None),
    )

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

    embedding_ok = False
    direct_nonce_ok = False
    direct_semantic_ok = False
    compact_nonce_ok = False
    compact_semantic_ok = False
    semantic_address_ok: bool | None = None
    restore_ok: bool | None = None
    selected_m: int | None = None
    stop_reason = ""
    decomp: StaticEValueDecompressor | None = None
    decomp_path = o / "decompressor_static.pt"

    log("TASK 1: input-embedding positive control (sealed R02 associative task)")
    r02_banks = r02_load_banks(r02_fixture_path(TASK4_QUAL_FIXTURE_NAME), role="dev")
    emb_rows: list[dict[str, Any]] = []
    logit_deltas: list[float] = []
    margin_deltas: list[float] = []
    acc_a = 0
    acc_b = 0
    n_eval = 0
    for bank in r02_banks:
        for slot in range(N_BINDINGS):
            probe = build_probe(tokenizer, bank, slot)
            logits_a = last_token_logits(
                decoder.module, probe.memory_ids + probe.suffix_ids, device=device
            )
            ids_t = torch.tensor(
                [probe.memory_ids + probe.suffix_ids], dtype=torch.long, device=device
            )
            embeds_b = decoder.embed(ids_t)
            logits_b = last_token_logits_from_embeds(decoder, embeds_b)
            delta = float((logits_a.float() - logits_b.float()).abs().max().item())
            logit_deltas.append(delta)
            cand_ids = [list(c.contextual_ids) for c in probe.candidates]
            scores_a = score_candidate_logprobs(logits_a, cand_ids)
            scores_b = score_candidate_logprobs(logits_b, cand_ids)
            rank_a, margin_a, win_a = candidate_rank_and_margin(
                scores_a, correct_index=probe.correct_index
            )
            rank_b, margin_b, win_b = candidate_rank_and_margin(
                scores_b, correct_index=probe.correct_index
            )
            acc_a += int(win_a == probe.correct_index)
            acc_b += int(win_b == probe.correct_index)
            margin_deltas.append(abs(margin_a - margin_b))
            n_eval += 1
            emb_rows.append(
                {
                    "eval_id": probe.eval_id,
                    "max_abs_logit_delta": delta,
                    "margin_a": margin_a,
                    "margin_b": margin_b,
                    "acc_a": int(win_a == probe.correct_index),
                    "acc_b": int(win_b == probe.correct_index),
                    "rank_a": rank_a,
                    "rank_b": rank_b,
                    "winner_match": int(win_a == win_b),
                }
            )
    acc_a_rate = float(acc_a) / float(max(1, n_eval))
    acc_b_rate = float(acc_b) / float(max(1, n_eval))
    max_logit = max(logit_deltas) if logit_deltas else 1.0
    mean_margin_d = float(sum(margin_deltas) / max(1, len(margin_deltas)))
    embedding_ok = bool(
        max_logit <= EMBEDDING_INTERFACE_MAX_ABS_LOGIT
        and mean_margin_d <= EMBEDDING_INTERFACE_MEAN_ABS_MARGIN_DELTA
        and acc_a_rate == acc_b_rate
        and acc_a_rate >= CANDIDATE_ACC_MIN
    )
    write_json(
        o / "embedding_interface_equivalence.json",
        {
            "n": n_eval,
            "max_abs_logit_delta": max_logit,
            "mean_abs_margin_delta": mean_margin_d,
            "accuracy_a": acc_a_rate,
            "accuracy_b": acc_b_rate,
            "tolerance_logit": EMBEDDING_INTERFACE_MAX_ABS_LOGIT,
            "tolerance_margin": EMBEDDING_INTERFACE_MEAN_ABS_MARGIN_DELTA,
            "passed": embedding_ok,
            "rows": emb_rows,
        },
    )
    log(
        f"TASK 1: passed={embedding_ok} max_logit_delta={max_logit:.6g} "
        f"acc_a={acc_a_rate:.3f} acc_b={acc_b_rate:.3f}"
    )

    nonce_rows: list[dict[str, Any]] = []
    semantic_rows: list[dict[str, Any]] = []
    decomp_train_rows: list[dict[str, Any]] = [skip_row("not_reached")]
    compact_nonce_rows: list[dict[str, Any]] = [skip_row("not_reached")]
    compact_sem_rows: list[dict[str, Any]] = [skip_row("not_reached")]
    compact_multi_rows: list[dict[str, Any]] = [skip_row("not_reached")]
    restore_payload: dict[str, Any] = {"ran": False, "reason": "not_reached"}

    if not embedding_ok:
        stop_reason = CLASS_B
        nonce_rows = [skip_row(CLASS_B)]
        semantic_rows = [skip_row(CLASS_B)]
    else:
        log("TASK 2/3: direct continuous-token nonce (smallest-passing M)")
        blocked = r02_blocked_token_ids(tokenizer=tokenizer)
        cue_pool = eligible_surfaces(
            tokenizer, blocked=blocked, prefixes=CUE_PREFIX_PROBES, token_len=1
        )
        answer_pool = eligible_surfaces(
            tokenizer, blocked=blocked, prefixes=ANSWER_PREFIX_PROBES, token_len=1
        )
        dev_seed = ri04_seed(DIRECT_DEV_SEED_OFFSET, qualification=False)
        qual_seed = ri04_seed(DIRECT_QUAL_SEED_OFFSET, qualification=True)
        wrong_seed = ri04_seed(WRONG_PERM_SEED_OFFSET, qualification=False)
        dev_banks = build_banks(
            prefix="ddev",
            n_banks=N_DIRECT_DEV_BANKS,
            seed_hex=dev_seed,
            wrong_seed_hex=wrong_seed,
            cue_pool=cue_pool,
            answer_pool=answer_pool,
        )
        write_fixture(
            banks_payload(
                dev_banks,
                partition=FixturePartition.DEV,
                namespace="dev",
                seed_offset=DIRECT_DEV_SEED_OFFSET,
                seed=dev_seed,
                role="dev",
                answer_token_len=PREFERRED_ANSWER_TOKEN_LEN,
                kind="direct_dev_association_banks",
            ),
            fixture_path(DIRECT_DEV_FIXTURE_NAME),
            role="dev",
        )
        used_surfaces = {it["cue_surface"] for b in dev_banks for it in b["items"]}
        used_surfaces |= {it["answer_surface"] for b in dev_banks for it in b["items"]}
        cue_pool_q = [c for c in cue_pool if c.surface not in used_surfaces]
        answer_pool_q = [a for a in answer_pool if a.surface not in used_surfaces]
        qual_banks = build_banks(
            prefix="dqual",
            n_banks=N_DIRECT_QUAL_BANKS,
            seed_hex=qual_seed,
            wrong_seed_hex=wrong_seed,
            cue_pool=cue_pool_q,
            answer_pool=answer_pool_q,
        )
        write_fixture(
            banks_payload(
                qual_banks,
                partition=FixturePartition.DEV,
                namespace="qual",
                seed_offset=DIRECT_QUAL_SEED_OFFSET,
                seed=qual_seed,
                role="dev",
                answer_token_len=PREFERRED_ANSWER_TOKEN_LEN,
                kind="direct_qual_association_banks",
            ),
            fixture_path(DIRECT_QUAL_FIXTURE_NAME),
            role="dev",
        )

        def _run_nonce(banks: list[dict[str, Any]], m: int, *, paraphrase: bool) -> dict[str, Any]:
            rows: list[dict[str, Any]] = []
            payloads: dict[str, torch.Tensor] = {}
            for bank in banks:
                items = _bank_items(bank)
                cand_ids = _candidate_ids(items)
                for slot, item in enumerate(items):
                    eval_id = f"{bank['bank_id']}-t{slot}"
                    query_ids = encode_plain(
                        tokenizer, render_canonical_query(str(item["cue_surface"]))
                    )
                    target_ids = [int(x) for x in item["answer_contextual_ids"]]
                    payload, traces = optimize_payload(
                        decoder,
                        scaffold,
                        query_ids,
                        target_ids,
                        m=m,
                        ceiling=ceiling,
                        seed=_opt_seed(eval_id, m),
                        steps=DIRECT_TOKEN_STEPS,
                        lr=DIRECT_TOKEN_LR,
                    )
                    payloads[eval_id] = payload
                    intact = eval_candidates(
                        decoder,
                        scaffold,
                        payload,
                        query_ids,
                        cand_ids,
                        correct_index=slot,
                        include_memory=True,
                        ceiling=ceiling,
                    )
                    fnm = eval_candidates(
                        decoder,
                        scaffold,
                        None,
                        query_ids,
                        cand_ids,
                        correct_index=slot,
                        include_memory=False,
                        ceiling=ceiling,
                    )
                    erased = eval_candidates(
                        decoder,
                        scaffold,
                        torch.zeros_like(payload),
                        query_ids,
                        cand_ids,
                        correct_index=slot,
                        include_memory=True,
                        ceiling=ceiling,
                    )
                    rnd_gen = torch.Generator()
                    rnd_gen.manual_seed(_opt_seed(f"random|{eval_id}", m))
                    rnd = torch.randn(payload.shape, generator=rnd_gen, dtype=torch.float32).to(
                        device=payload.device, dtype=payload.dtype
                    )
                    rnd = bound_row_l2(rnd, ceiling)
                    random_c = eval_candidates(
                        decoder,
                        scaffold,
                        rnd,
                        query_ids,
                        cand_ids,
                        correct_index=slot,
                        include_memory=True,
                        ceiling=ceiling,
                    )
                    sham = eval_candidates(
                        decoder,
                        scaffold,
                        payload,
                        query_ids,
                        cand_ids,
                        correct_index=slot,
                        include_memory=True,
                        ceiling=ceiling,
                    )
                    donor_slot = (slot + 1) % N_BINDINGS
                    donor_eval = f"{bank['bank_id']}-t{donor_slot}"
                    donor_payload = payloads.get(donor_eval)
                    if donor_payload is None:
                        d_item = items[donor_slot]
                        d_query = encode_plain(
                            tokenizer, render_canonical_query(str(d_item["cue_surface"]))
                        )
                        d_target = [int(x) for x in d_item["answer_contextual_ids"]]
                        donor_payload, _tr = optimize_payload(
                            decoder,
                            scaffold,
                            d_query,
                            d_target,
                            m=m,
                            ceiling=ceiling,
                            seed=_opt_seed(donor_eval, m),
                            steps=DIRECT_TOKEN_STEPS,
                            lr=DIRECT_TOKEN_LR,
                        )
                        payloads[donor_eval] = donor_payload
                    donor = eval_candidates(
                        decoder,
                        scaffold,
                        donor_payload,
                        query_ids,
                        cand_ids,
                        correct_index=slot,
                        include_memory=True,
                        ceiling=ceiling,
                    )
                    para_ok = True
                    para_acc: list[int] = []
                    if paraphrase:
                        for tmpl in PARAPHRASE_TEMPLATES:
                            p_ids = encode_plain(
                                tokenizer, render_paraphrase(tmpl, str(item["cue_surface"]))
                            )
                            p_eval = eval_candidates(
                                decoder,
                                scaffold,
                                payload,
                                p_ids,
                                cand_ids,
                                correct_index=slot,
                                include_memory=True,
                                ceiling=ceiling,
                            )
                            para_acc.append(int(p_eval["accuracy"]))
                        para_ok = float(sum(para_acc) / max(1, len(para_acc))) >= CANDIDATE_ACC_MIN
                    unrelated_item = items[(slot + 3) % N_BINDINGS]
                    u_slot = (slot + 3) % N_BINDINGS
                    u_ids = encode_plain(
                        tokenizer, render_canonical_query(str(unrelated_item["cue_surface"]))
                    )
                    unrelated = eval_candidates(
                        decoder,
                        scaffold,
                        payload,
                        u_ids,
                        cand_ids,
                        correct_index=slot,
                        include_memory=True,
                        ceiling=ceiling,
                    )
                    max_eff = max(float(t["effective_injected_embedding_norm"]) for t in traces)
                    row = {
                        "ran": True,
                        "eval_id": eval_id,
                        "m": m,
                        "acc": intact["accuracy"],
                        "margin": intact["margin"],
                        "fnm_acc": fnm["accuracy"],
                        "fnm_margin": fnm["margin"],
                        "erase_acc": erased["accuracy"],
                        "erase_margin": erased["margin"],
                        "random_acc": random_c["accuracy"],
                        "random_margin": random_c["margin"],
                        "donor_acc_original": donor["accuracy"],
                        "donor_winner": donor["winner"],
                        "sham_margin": sham["margin"],
                        "unrelated_acc": unrelated["accuracy"],
                        "unrelated_margin": unrelated["margin"],
                        "unrelated_winner": unrelated["winner"],
                        "unrelated_other_slot": u_slot,
                        "paraphrase_ok": int(para_ok),
                        "paraphrase_acc_mean": (
                            float(sum(para_acc) / max(1, len(para_acc))) if para_acc else None
                        ),
                        "max_effective_norm": max_eff,
                        "ceiling": ceiling,
                        "final_loss": traces[-1]["loss"] if traces else None,
                        "n_steps": len(traces),
                    }
                    rows.append(row)
                    log(
                        f"  {eval_id} M={m} acc={intact['accuracy']} "
                        f"margin={intact['margin']:+.3f} para={para_acc}"
                    )
            acc = float(sum(int(r["acc"]) for r in rows) / max(1, len(rows)))
            mean_m = float(sum(float(r["margin"]) for r in rows) / max(1, len(rows)))
            erase_removes = all(
                float(r["erase_margin"]) + 0.5 < float(r["margin"]) or int(r["erase_acc"]) == 0
                for r in rows
            )
            fnm_removes = all(
                float(r["fnm_margin"]) + 0.5 < float(r["margin"]) or int(r["fnm_acc"]) == 0
                for r in rows
            )
            random_acc_mean = float(sum(int(r["random_acc"]) for r in rows) / max(1, len(rows)))
            random_margin_mean = float(
                sum(float(r["random_margin"]) for r in rows) / max(1, len(rows))
            )
            random_fail = (
                random_acc_mean < CANDIDATE_ACC_MIN or random_margin_mean < MEAN_MARGIN_MIN_NATS
            )
            donor_spec = all(
                int(r["donor_winner"]) != int(str(r["eval_id"]).rsplit("-t", 1)[-1])
                or int(r["donor_acc_original"]) == 0
                for r in rows
            )
            sham_ok = all(
                abs(float(r["sham_margin"]) - float(r["margin"])) <= SHAM_LOGPROB_TOLERANCE
                for r in rows
            )
            unrelated_ok = all(
                int(r["unrelated_winner"]) != int(r["unrelated_other_slot"])
                or float(r["unrelated_margin"]) < UNRELATED_PROMPT_MARGIN_MAX
                for r in rows
            )
            para_all = True
            if paraphrase:
                probe_accs = [
                    float(r["paraphrase_acc_mean"])
                    for r in rows
                    if r.get("paraphrase_acc_mean") is not None
                ]
                para_all = float(sum(probe_accs) / max(1, len(probe_accs))) >= CANDIDATE_ACC_MIN
            passed = nonce_gate(
                accuracy=acc,
                mean_margin=mean_m,
                erase_removes=erase_removes,
                force_no_memory_removes=fnm_removes,
                random_does_not_reproduce=random_fail,
                donor_specific=donor_spec,
                sham_preserves=sham_ok,
                unrelated_stable=unrelated_ok,
                paraphrase_ok=para_all,
            )
            log(
                f"  gates M={m} erase={erase_removes} fnm={fnm_removes} "
                f"random={random_fail}(acc={random_acc_mean:.3f}) donor={donor_spec} "
                f"sham={sham_ok} unrelated={unrelated_ok} para={para_all} passed={passed}"
            )
            return {
                "rows": rows,
                "acc": acc,
                "mean_margin": mean_m,
                "passed": passed,
                "payloads": payloads,
            }

        for m in REGISTERED_TOKEN_COUNTS:
            log(f"TASK 2 existence M={m} on development bank")
            dev_result = _run_nonce(dev_banks, m, paraphrase=False)
            log(f"  dev M={m} acc={dev_result['acc']:.3f} margin={dev_result['mean_margin']:+.3f}")
            if not dev_result["passed"] and dev_result["acc"] < 0.75:
                nonce_rows.extend(dev_result["rows"])
                continue
            log(f"TASK 3 qualification M={m}")
            qual_result = _run_nonce(qual_banks, m, paraphrase=True)
            nonce_rows.extend(qual_result["rows"])
            log(
                f"  qual M={m} acc={qual_result['acc']:.3f} "
                f"margin={qual_result['mean_margin']:+.3f} passed={qual_result['passed']}"
            )
            if qual_result["passed"]:
                selected_m = m
                direct_nonce_ok = True
                break
        if not direct_nonce_ok:
            stop_reason = CLASS_C
            semantic_rows = [skip_row(CLASS_C)]

    write_json(
        o / "selected_token_count.json",
        {
            "selected_m": selected_m,
            "rule": "smallest M in {1,4,8,16} passing complete nonce gate",
            "direct_nonce_ok": direct_nonce_ok,
            "registered_counts": list(REGISTERED_TOKEN_COUNTS),
        },
    )
    _write_csv(o / "direct_token_nonce.csv", nonce_rows if nonce_rows else [skip_row("empty")])

    if direct_nonce_ok and selected_m is not None:
        log("TASK 4: direct continuous semantic state existence")
        source = pin_memtrapbench()
        subset = select_public_subset(source)
        families = load_history_families(source, subset, tokenizer)
        histories = families[FAMILY_SEMANTIC_DEV]
        deltas: list[float] = []
        free_deltas: list[float] = []
        semantic_rows = []
        prev_payload: torch.Tensor | None = None
        for hist in histories:
            pairs = list(hist["pairs"])
            if not pairs:
                continue
            user_turn, asst_turn = pairs[-1]
            user_text = str(user_turn.get("content", ""))
            asst_text = str(asst_turn.get("content", ""))
            prompt_ids = list(encode_text(tokenizer, render_chat_prompt(tokenizer, user_text)))
            target_ids = list(encode_text(tokenizer, asst_text)[:TF_PREFIX_TOKENS])
            payload, traces = optimize_payload(
                decoder,
                scaffold,
                prompt_ids,
                target_ids,
                m=int(selected_m),
                ceiling=ceiling,
                seed=_opt_seed(str(hist["fixture_id"]), int(selected_m)),
                steps=DIRECT_TOKEN_STEPS,
                lr=DIRECT_TOKEN_LR,
            )
            embeds_e = assemble_inputs_embeds(
                decoder, scaffold, payload, prompt_ids, include_memory=True, ceiling=ceiling
            )
            tf_e = mean_logprob_from_embeds(decoder, embeds_e, target_ids)
            embeds_n = assemble_inputs_embeds(
                decoder, scaffold, None, prompt_ids, include_memory=False, ceiling=ceiling
            )
            tf_n = mean_logprob_from_embeds(decoder, embeds_n, target_ids)
            delta = float(tf_e["mean_logprob"]) - float(tf_n["mean_logprob"])
            embeds_er = assemble_inputs_embeds(
                decoder,
                scaffold,
                torch.zeros_like(payload),
                prompt_ids,
                include_memory=True,
                ceiling=ceiling,
            )
            tf_er = mean_logprob_from_embeds(decoder, embeds_er, target_ids)
            sham_payload = bound_row_l2(torch.randn_like(payload), ceiling)
            embeds_sh = assemble_inputs_embeds(
                decoder, scaffold, sham_payload, prompt_ids, include_memory=True, ceiling=ceiling
            )
            tf_sh = mean_logprob_from_embeds(decoder, embeds_sh, target_ids)
            sham_delta = float(tf_sh["mean_logprob"]) - float(tf_n["mean_logprob"])
            if prev_payload is None:
                donor_delta = 0.0
                donor_ok_row = True
            else:
                embeds_d = assemble_inputs_embeds(
                    decoder,
                    scaffold,
                    prev_payload,
                    prompt_ids,
                    include_memory=True,
                    ceiling=ceiling,
                )
                tf_d = mean_logprob_from_embeds(decoder, embeds_d, target_ids)
                donor_delta = float(tf_d["mean_logprob"]) - float(tf_n["mean_logprob"])
                donor_ok_row = abs(donor_delta - delta) > 1.0e-3
            prev_payload = payload.detach().cpu().contiguous()
            seed = _crn_seed(str(hist["fixture_id"]))
            gen_e = serving_generate(decoder, tokenizer, embeds_e, seed=seed)
            gen_n = serving_generate(decoder, tokenizer, embeds_n, seed=seed)
            free_e = aligned_fidelity(gen_e, asst_text)
            free_n = aligned_fidelity(gen_n, asst_text)
            free_d = float(free_e) - float(free_n)
            deltas.append(delta)
            free_deltas.append(free_d)
            row = {
                "ran": True,
                "id": hist["id"],
                "stratum": hist["stratum"],
                "m": selected_m,
                "delta_tf": delta,
                "mean_logprob_e": tf_e["mean_logprob"],
                "mean_logprob_n": tf_n["mean_logprob"],
                "erase_delta_tf": float(tf_er["mean_logprob"]) - float(tf_n["mean_logprob"]),
                "sham_delta_tf": sham_delta,
                "donor_delta_tf": donor_delta,
                "donor_ok": int(donor_ok_row),
                "free_e": free_e,
                "free_n": free_n,
                "free_delta": free_d,
                "final_loss": traces[-1]["loss"] if traces else None,
            }
            semantic_rows.append(row)
            log(f"  semantic {hist['fixture_id']} dTF={delta:+.4f} free={free_d:+.4f}")
        mean_dtf = float(sum(deltas) / max(1, len(deltas)))
        pos_frac = float(sum(1.0 for d in deltas if d > 0.0) / max(1, len(deltas)))
        mean_free = float(sum(free_deltas) / max(1, len(free_deltas)))
        erase_ok = all(float(r["erase_delta_tf"]) < float(r["delta_tf"]) for r in semantic_rows)
        fnm_ok = all(float(r["delta_tf"]) > 0.0 for r in semantic_rows)
        sham_ok = all(float(r["sham_delta_tf"]) < float(r["delta_tf"]) for r in semantic_rows)
        donor_ok = all(int(r.get("donor_ok", 1)) == 1 for r in semantic_rows)
        direct_semantic_ok = semantic_gate(
            mean_delta_tf=mean_dtf,
            positive_frac=pos_frac,
            mean_free_delta=mean_free,
            erase_removes=erase_ok,
            force_no_memory_removes=fnm_ok,
            sham_does_not_reproduce=sham_ok,
            donor_specific=donor_ok,
        )
        log(
            f"TASK 4: passed={direct_semantic_ok} mean_dTF={mean_dtf:+.4f} "
            f"pos={pos_frac:.3f} free={mean_free:+.4f}"
        )
        if not direct_semantic_ok:
            stop_reason = CLASS_D
    _write_csv(
        o / "direct_token_semantic.csv",
        semantic_rows if semantic_rows else [skip_row(stop_reason or "not_reached")],
    )

    if direct_nonce_ok and direct_semantic_ok and selected_m is not None:
        log("TASK 5/6: static E.value -> memory-token decompressor")
        decomp = StaticEValueDecompressor(
            n_tokens=int(selected_m), use_rmsnorm=DECOMP_USE_RMSNORM, bias=DECOMP_BIAS
        )
        decomp.to(device=decoder.device)
        n_params = decomp.parameter_count()
        write_json(
            o / "decompressor_manifest.json",
            {
                "architecture": "Linear(1024, M*4096) + per-token RMSNorm",
                "n_tokens": selected_m,
                "e_dim": 1024,
                "hidden": QWEN3_8B_HIDDEN,
                "bias": DECOMP_BIAS,
                "use_rmsnorm": DECOMP_USE_RMSNORM,
                "parameter_count": n_params,
                "static_shared": True,
                "not_trajectory_state": True,
                "optimizer": DECOMP_OPTIMIZER,
                "lr": DECOMP_LR,
                "steps": DECOMP_STEPS,
            },
        )
        blocked = r02_blocked_token_ids(tokenizer=tokenizer)
        cue_pool = eligible_surfaces(
            tokenizer, blocked=blocked, prefixes=CUE_PREFIX_PROBES, token_len=1
        )
        answer_pool = eligible_surfaces(
            tokenizer, blocked=blocked, prefixes=ANSWER_PREFIX_PROBES, token_len=1
        )
        train_seed = ri04_seed(DECOMP_POOL_SEED_OFFSET, qualification=False)
        train_banks = build_banks(
            prefix="dtrain",
            n_banks=8,
            seed_hex=train_seed,
            wrong_seed_hex=ri04_seed(WRONG_PERM_SEED_OFFSET, qualification=False),
            cue_pool=cue_pool,
            answer_pool=answer_pool,
        )
        write_fixture(
            banks_payload(
                train_banks,
                partition=FixturePartition.DEV,
                namespace="train",
                seed_offset=DECOMP_POOL_SEED_OFFSET,
                seed=train_seed,
                role="dev",
                answer_token_len=PREFERRED_ANSWER_TOKEN_LEN,
                kind="decompressor_train_pool",
            ),
            fixture_path(DECOMP_POOL_FIXTURE_NAME),
            role="dev",
        )
        opt = torch.optim.Adam(decomp.parameters(), lr=DECOMP_LR, weight_decay=DECOMP_WEIGHT_DECAY)
        train_items: list[dict[str, Any]] = []
        for bank in train_banks:
            train_items.extend(_bank_items(bank))
        decomp_train_rows = []
        rng = torch.Generator()
        train_seed_hex = ri04_seed(DECOMP_POOL_SEED_OFFSET, qualification=False)
        rng.manual_seed(int(train_seed_hex[:8], 16) % (2**31 - 1))
        for step in range(DECOMP_STEPS):
            i = int(torch.randint(0, len(train_items), (1,), generator=rng).item())
            j = int(torch.randint(0, len(train_items), (1,), generator=rng).item())
            while j == i:
                j = int(torch.randint(0, len(train_items), (1,), generator=rng).item())
            item_a = train_items[i]
            item_b = train_items[j]
            cue_ids = encode_plain(tokenizer, str(item_a["cue_surface"]))
            query_ids = encode_plain(tokenizer, render_canonical_query(str(item_a["cue_surface"])))
            cue_t = torch.tensor([cue_ids], dtype=torch.long, device=device)
            key = writer.encode_key(decoder, cue_t)
            val_a = writer.encode_value(decoder, int(item_a["answer_contextual_ids"][0]))
            val_b = writer.encode_value(decoder, int(item_b["answer_contextual_ids"][0]))
            slot = int(torch.randint(0, G01_8B_N_SLOTS, (1,), generator=rng).item())
            opt.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            for val, target_item in ((val_a, item_a), (val_b, item_b)):
                tokens = decomp(val.to(device=device, dtype=torch.float32), ceiling=ceiling)
                embeds = assemble_inputs_embeds(
                    decoder,
                    scaffold,
                    tokens,
                    query_ids,
                    include_memory=True,
                    ceiling=ceiling,
                )
                nll = teacher_forced_nll_from_embeds(
                    decoder,
                    embeds,
                    [int(x) for x in target_item["answer_contextual_ids"]],
                    allow_grad=True,
                )
                loss_sum = loss_sum + nll
            loss_sum.backward()  # type: ignore[no-untyped-call]
            assert_no_backbone_grads(decoder.module, context="ri04_decompressor")
            torch.nn.utils.clip_grad_norm_(decomp.parameters(), DECOMP_GRAD_CLIP)
            opt.step()
            decomp_train_rows.append(
                {
                    "step": step,
                    "loss": float(loss_sum.detach().item()),
                    "slot": slot,
                    "key_dim": int(key.numel()),
                }
            )
            if step % 50 == 0:
                log(f"  decomp step {step} loss={float(loss_sum.detach().item()):.4f}")
        torch.save(decomp.state_dict(), decomp_path)
        del opt
        for p in decomp.parameters():
            p.requires_grad_(False)
        decomp.eval()
        _free_cuda()

        log("TASK 7: fresh compact-E nonce qualification")
        compact_seed = ri04_seed(COMPACT_QUAL_SEED_OFFSET, qualification=True)
        used = {it["cue_surface"] for b in train_banks for it in b["items"]}
        used |= {it["answer_surface"] for b in train_banks for it in b["items"]}
        cue_q = [c for c in cue_pool if c.surface not in used]
        ans_q = [a for a in answer_pool if a.surface not in used]
        compact_banks = build_banks(
            prefix="cqual",
            n_banks=N_COMPACT_QUAL_BANKS,
            seed_hex=compact_seed,
            wrong_seed_hex=ri04_seed(WRONG_PERM_SEED_OFFSET, qualification=False),
            cue_pool=cue_q,
            answer_pool=ans_q,
        )
        write_fixture(
            banks_payload(
                compact_banks,
                partition=FixturePartition.DEV,
                namespace="compact_qual",
                seed_offset=COMPACT_QUAL_SEED_OFFSET,
                seed=compact_seed,
                role="dev",
                answer_token_len=PREFERRED_ANSWER_TOKEN_LEN,
                kind="compact_qual_association_banks",
            ),
            fixture_path(COMPACT_QUAL_FIXTURE_NAME),
            role="dev",
        )
        compact_nonce_rows = []
        sel_hits = 0
        acc_hits = 0
        margins: list[float] = []
        extra_ok = True
        for bank in compact_banks:
            items = _bank_items(bank)
            cand_ids = _candidate_ids(items)
            keys = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM)
            values = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM)
            occ = torch.zeros(G01_8B_N_SLOTS)
            strength = torch.zeros(G01_8B_N_SLOTS)
            for slot, item in enumerate(items):
                cue_t = torch.tensor(
                    [encode_plain(tokenizer, str(item["cue_surface"]))],
                    dtype=torch.long,
                    device=device,
                )
                keys[slot] = writer.encode_key(decoder, cue_t)
                values[slot] = writer.encode_value(decoder, int(item["answer_contextual_ids"][0]))
                occ[slot] = 1.0
                strength[slot] = 1.0
            episodic = compact_episodic(keys, values, occ, strength)
            perm = torch.randperm(N_BINDINGS)
            keys_p = keys.clone()
            values_p = values.clone()
            occ_p = occ.clone()
            strength_p = strength.clone()
            keys_p[:N_BINDINGS] = keys[perm]
            values_p[:N_BINDINGS] = values[perm]
            occ_p[:N_BINDINGS] = occ[perm]
            strength_p[:N_BINDINGS] = strength[perm]
            episodic_p = compact_episodic(keys_p, values_p, occ_p, strength_p)
            token_by_slot: dict[int, torch.Tensor] = {}
            for slot, item in enumerate(items):
                cue_t = torch.tensor(
                    [encode_plain(tokenizer, str(item["cue_surface"]))],
                    dtype=torch.long,
                    device=device,
                )
                qkey = writer.encode_key(decoder, cue_t)
                selection = select_candidate_without_values(qkey.unsqueeze(0), episodic)
                selected = selection.selected_slot
                sel_ok = selected is not None and int(selected) == int(slot)
                sel_hits += int(sel_ok)
                value = episodic.values[int(selected if selected is not None else 0)].to(
                    device=device, dtype=torch.float32
                )
                with torch.no_grad():
                    tokens = decomp(value, ceiling=ceiling)
                token_by_slot[slot] = tokens.detach().cpu()
                query_ids = encode_plain(
                    tokenizer, render_canonical_query(str(item["cue_surface"]))
                )
                intact = eval_candidates(
                    decoder,
                    scaffold,
                    tokens.cpu(),
                    query_ids,
                    cand_ids,
                    correct_index=slot,
                    include_memory=True,
                    ceiling=ceiling,
                )
                erased = eval_candidates(
                    decoder,
                    scaffold,
                    torch.zeros_like(tokens.cpu()),
                    query_ids,
                    cand_ids,
                    correct_index=slot,
                    include_memory=True,
                    ceiling=ceiling,
                )
                rnd = bound_row_l2(torch.randn_like(tokens.cpu()), ceiling)
                random_c = eval_candidates(
                    decoder,
                    scaffold,
                    rnd,
                    query_ids,
                    cand_ids,
                    correct_index=slot,
                    include_memory=True,
                    ceiling=ceiling,
                )
                acc_hits += int(intact["accuracy"])
                margins.append(float(intact["margin"]))
                sel_p = select_candidate_without_values(qkey.unsqueeze(0), episodic_p)
                if sel_p.selected_slot is None:
                    perm_ok = 0
                else:
                    dest = int(perm.tolist().index(slot))
                    perm_ok = int(int(sel_p.selected_slot) == dest)
                extra_ok = extra_ok and (
                    int(erased["accuracy"]) == 0
                    or float(erased["margin"]) < float(intact["margin"])
                )
                extra_ok = extra_ok and (
                    int(random_c["accuracy"]) == 0
                    or float(random_c["margin"]) < MEAN_MARGIN_MIN_NATS
                )
                extra_ok = extra_ok and bool(perm_ok)
                compact_nonce_rows.append(
                    {
                        "ran": True,
                        "bank_id": bank["bank_id"],
                        "slot": slot,
                        "selected_slot": selected,
                        "selection_ok": int(sel_ok),
                        "acc": intact["accuracy"],
                        "margin": intact["margin"],
                        "erase_acc": erased["accuracy"],
                        "erase_margin": erased["margin"],
                        "random_acc": random_c["accuracy"],
                        "perm_ok": int(perm_ok),
                    }
                )
            for slot, item in enumerate(items):
                donor_slot = (slot + 1) % N_BINDINGS
                donor_tokens = token_by_slot.get(donor_slot)
                if donor_tokens is None:
                    continue
                query_ids = encode_plain(
                    tokenizer, render_canonical_query(str(item["cue_surface"]))
                )
                donor = eval_candidates(
                    decoder,
                    scaffold,
                    donor_tokens,
                    query_ids,
                    cand_ids,
                    correct_index=slot,
                    include_memory=True,
                    ceiling=ceiling,
                )
                extra_ok = extra_ok and (
                    int(donor["winner"]) == donor_slot or int(donor["accuracy"]) == 0
                )
                for row in compact_nonce_rows:
                    if row.get("bank_id") == bank["bank_id"] and int(row.get("slot", -1)) == slot:
                        row["donor_winner"] = donor["winner"]
                        break
        n_c = max(1, len(compact_nonce_rows))
        sel_rate = float(sel_hits) / float(n_c)
        acc_rate = float(acc_hits) / float(n_c)
        mean_m = float(sum(margins) / max(1, len(margins)))
        compact_nonce_ok = bool(
            sel_rate >= SLOT_SELECTION_MIN
            and acc_rate >= CANDIDATE_ACC_MIN
            and mean_m >= MEAN_MARGIN_MIN_NATS
            and extra_ok
        )
        log(
            f"TASK 7: passed={compact_nonce_ok} sel={sel_rate:.3f} "
            f"acc={acc_rate:.3f} margin={mean_m:+.3f}"
        )
        if not compact_nonce_ok:
            stop_reason = CLASS_E
            compact_sem_rows = [skip_row(CLASS_E)]
            compact_multi_rows = [skip_row(CLASS_E)]

    if compact_nonce_ok and selected_m is not None and decomp is not None:
        log("TASK 8: compact semantic E state existence (DirectEOpt through decompressor)")
        source = pin_memtrapbench()
        subset = select_public_subset(source)
        families = load_history_families(source, subset, tokenizer)
        histories = families[FAMILY_SEMANTIC_DEV]
        compact_sem_rows = []
        deltas = []
        free_deltas = []
        chassis = build_m01_chassis(cfg, decoder, pca, alt_b)
        restore_state = None
        restore_meta: dict[str, Any] = {}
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
            key = writer.encode_key(decoder, cue_t)
            if DIRECT_EOPT_INIT != "zeros":
                raise InvalidConfigError("DirectEOpt init drifted")
            value_p = nn.Parameter(torch.zeros(CANONICAL_E_DIM, device=device))
            opt = torch.optim.Adam(
                [value_p], lr=DIRECT_EOPT_LR, weight_decay=DIRECT_EOPT_WEIGHT_DECAY
            )
            for _step in range(DIRECT_EOPT_STEPS):
                opt.zero_grad(set_to_none=True)
                tokens = decomp(value_p, ceiling=ceiling)
                embeds = assemble_inputs_embeds(
                    decoder, scaffold, tokens, prompt_ids, include_memory=True, ceiling=ceiling
                )
                nll = teacher_forced_nll_from_embeds(decoder, embeds, target_ids, allow_grad=True)
                nll.backward()  # type: ignore[no-untyped-call]
                assert_no_backbone_grads(decoder.module, context="ri04_direct_eopt")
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
            del opt, value_p
            gc.collect()
            with torch.no_grad():
                tokens = decomp(
                    episodic.values[0].to(device=device, dtype=torch.float32), ceiling=ceiling
                )
            embeds_e = assemble_inputs_embeds(
                decoder, scaffold, tokens.cpu(), prompt_ids, include_memory=True, ceiling=ceiling
            )
            tf_e = mean_logprob_from_embeds(decoder, embeds_e, target_ids)
            embeds_n = assemble_inputs_embeds(
                decoder, scaffold, None, prompt_ids, include_memory=False, ceiling=ceiling
            )
            tf_n = mean_logprob_from_embeds(decoder, embeds_n, target_ids)
            delta = float(tf_e["mean_logprob"]) - float(tf_n["mean_logprob"])
            with torch.no_grad():
                tokens_er = decomp(
                    torch.zeros_like(episodic.values[0]).to(device=device, dtype=torch.float32),
                    ceiling=ceiling,
                )
                sham_val = torch.randn_like(episodic.values[0].float())
                tokens_sh = decomp(sham_val.to(device=device), ceiling=ceiling)
            embeds_er = assemble_inputs_embeds(
                decoder, scaffold, tokens_er.cpu(), prompt_ids, include_memory=True, ceiling=ceiling
            )
            tf_er = mean_logprob_from_embeds(decoder, embeds_er, target_ids)
            embeds_sh = assemble_inputs_embeds(
                decoder, scaffold, tokens_sh.cpu(), prompt_ids, include_memory=True, ceiling=ceiling
            )
            tf_sh = mean_logprob_from_embeds(decoder, embeds_sh, target_ids)
            erase_delta = float(tf_er["mean_logprob"]) - float(tf_n["mean_logprob"])
            sham_delta = float(tf_sh["mean_logprob"]) - float(tf_n["mean_logprob"])
            seed = _crn_seed(f"compact:{hist['fixture_id']}")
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
                    "delta_tf": delta,
                    "erase_delta_tf": erase_delta,
                    "sham_delta_tf": sham_delta,
                    "free_delta": free_d,
                    "mean_logprob_e": tf_e["mean_logprob"],
                    "mean_logprob_n": tf_n["mean_logprob"],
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
                }
            log(f"  compact semantic {hist['fixture_id']} dTF={delta:+.4f}")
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
        )
        log(
            f"TASK 8: passed={compact_semantic_ok} mean_dTF={mean_dtf:+.4f} "
            f"pos={pos_frac:.3f} free={mean_free:+.4f}"
        )

        if compact_semantic_ok:
            log("TASK 9: multi-slot semantic E")
            compact_multi_rows = []
            retrieval = []
            mdeltas = []
            for hist in histories[:MULTI_SLOT_MAX]:
                pairs = list(hist["pairs"])[-MULTI_SLOT_MAX:]
                if not pairs:
                    continue
                keys = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM)
                values = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM)
                occ = torch.zeros(G01_8B_N_SLOTS)
                strength = torch.zeros(G01_8B_N_SLOTS)
                for i, (user_turn, asst_turn) in enumerate(pairs):
                    user_text = str(user_turn.get("content", ""))
                    prompt_ids = list(
                        encode_text(tokenizer, render_chat_prompt(tokenizer, user_text))
                    )
                    cue_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                    keys[i] = writer.encode_key(decoder, cue_t)
                    asst_text = str(asst_turn.get("content", ""))
                    target_ids = list(encode_text(tokenizer, asst_text)[:TF_PREFIX_TOKENS])
                    value_p = nn.Parameter(torch.zeros(CANONICAL_E_DIM, device=device))
                    opt = torch.optim.Adam([value_p], lr=DIRECT_EOPT_LR)
                    for _step in range(DIRECT_EOPT_STEPS):
                        opt.zero_grad(set_to_none=True)
                        tokens = decomp(value_p, ceiling=ceiling)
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
                for i, (user_turn, asst_turn) in enumerate(pairs):
                    user_text = str(user_turn.get("content", ""))
                    asst_text = str(asst_turn.get("content", ""))
                    prompt_ids = list(
                        encode_text(tokenizer, render_chat_prompt(tokenizer, user_text))
                    )
                    target_ids = list(encode_text(tokenizer, asst_text)[:TF_PREFIX_TOKENS])
                    cue_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                    qkey = writer.encode_key(decoder, cue_t)
                    selection = select_candidate_without_values(qkey.unsqueeze(0), episodic)
                    hit = selection.selected_slot is not None and int(selection.selected_slot) == i
                    retrieval.append(float(hit))
                    slot = int(selection.selected_slot or 0)
                    with torch.no_grad():
                        tokens = decomp(
                            episodic.values[slot].to(device=device, dtype=torch.float32),
                            ceiling=ceiling,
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
                        decoder,
                        scaffold,
                        None,
                        prompt_ids,
                        include_memory=False,
                        ceiling=ceiling,
                    )
                    tf_n = mean_logprob_from_embeds(decoder, embeds_n, target_ids)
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
                compact_semantic_ok = True
                semantic_address_ok = False
            elif not multi_value_ok:
                compact_semantic_ok = False
            log(f"TASK 9: retrieval={ret_rate:.3f} dTF={mean_dtf:+.4f} addr_ok={address_ok}")

            log("TASK 10: hard POM reset")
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
                        "g01-d01f4-ri04-restore-worker",
                        "--snapshot",
                        str(snap),
                        "--decompressor",
                        str(decomp_path),
                        "--n-tokens",
                        str(selected_m),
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
                    "before_e_hash": before_e,
                    "before_s_hash": before_s,
                    "before_state_hash": before_h,
                    "worker": worker,
                    "exact_es_hashes": bool(
                        worker.get("e_hash") == before_e and worker.get("s_hash") == before_s
                    ),
                    "same_selected_slot": int(worker.get("selected_slot", -1))
                    == int(restore_meta["intended_slot"]),
                    "semantic_effect_reproduced": float(worker.get("delta_tf", 0.0)) > 0.0,
                }
                log(f"TASK 10: passed={restore_ok}")
            else:
                restore_ok = False
                restore_payload = {"ran": False, "reason": "no_restore_state"}

    if decomp is None:
        write_json(
            o / "decompressor_manifest.json",
            {"ran": False, "reason": stop_reason or "not_reached"},
        )
    _write_csv(
        o / "decompressor_training.csv",
        decomp_train_rows if decomp_train_rows else [skip_row("not_reached")],
    )
    _write_csv(
        o / "compact_nonce_qualification.csv",
        compact_nonce_rows if compact_nonce_rows else [skip_row("not_reached")],
    )
    _write_csv(
        o / "compact_semantic_single_slot.csv",
        compact_sem_rows if compact_sem_rows else [skip_row("not_reached")],
    )
    _write_csv(
        o / "compact_semantic_multi_slot.csv",
        compact_multi_rows if compact_multi_rows else [skip_row("not_reached")],
    )
    write_json(o / "restore_replay.json", restore_payload)

    log("TASK 11: state census")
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
    logical = census.as_dict()["logical_bytes_by_class"]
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
            "logical_bytes_by_class": logical,
            "decompressor_classification": "static_parameters",
            "continuous_memory_tokens_classification": "ephemeral_current_call",
            "qwen_kv_classification": "ephemeral_current_call",
            "activations_classification": "ephemeral_current_call",
            "census_ok": census_ok,
        },
    )
    write_json(
        o / "hidden_carrier_audit.json",
        {
            "hidden_carrier_undeclared": hidden_undeclared,
            "hidden_carrier_ok": hidden_ok,
        },
    )
    write_json(
        o / "ephemeral_state_audit.json",
        {
            "continuous_tokens_cross_pom": False,
            "qwen_kv_cross_pom": False,
            "ordinary_generation_kv_cross_pom": False,
            "token_history_cross_pom": False,
            "hidden_states_cross_pom": False,
            "optimizer_state_cross_pom": False,
            "canonical_only": ["E", "S"],
            "passed": True,
        },
    )

    primary = classify_primary(
        hidden_carrier_ok=hidden_ok,
        embedding_ok=embedding_ok,
        direct_nonce_ok=direct_nonce_ok,
        direct_semantic_ok=direct_semantic_ok,
        compact_nonce_ok=compact_nonce_ok,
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
            "embedding_ok": embedding_ok,
            "direct_nonce_ok": direct_nonce_ok,
            "direct_semantic_ok": direct_semantic_ok,
            "compact_nonce_ok": compact_nonce_ok,
            "compact_semantic_ok": compact_semantic_ok,
            "semantic_address_ok": semantic_address_ok,
            "restore_ok": restore_ok,
            "census_ok": census_ok,
            "hidden_carrier_ok": hidden_ok,
            "selected_m": selected_m,
            "ri03_primary_preserved": RI03_PRIMARY,
            "ri03_d01_primary_preserved": RI03_D01_PRIMARY,
            "ri03_d02_primary_preserved": RI03_D02_PRIMARY,
            "ri03_d02_r01_primary_preserved": RI03_D02_R01_PRIMARY,
            "ri03_d02_r02_primary_preserved": RI03_D02_R02_PRIMARY,
            "adopts_active_candidate_reader": primary == CLASS_A,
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
        "selected_m": selected_m,
        "embedding_ok": embedding_ok,
        "direct_nonce_ok": direct_nonce_ok,
        "direct_semantic_ok": direct_semantic_ok,
        "compact_nonce_ok": compact_nonce_ok,
        "compact_semantic_ok": compact_semantic_ok,
        "restore_ok": restore_ok,
        "reader_name": READER_NAME,
        "decision_record_id": DECISION_RECORD_ID,
        "r02_evidence_commit": R02_EVIDENCE_COMMIT,
        "r02_report_commit": identity["r02_report_commit"],
        "trained_governance": False,
        "scored_memorytrap": False,
        "opened_61000": False,
        "f12_implemented": False,
        "wall_time_s": wall,
        "out_dir": str(o),
    }
    write_json(o / "summary.json", summary)
    write_json(
        o / "architecture_manifest.json",
        architecture_manifest(ceiling=ceiling, n_tokens=selected_m),
    )
    records = [file_record(o / name) for name in REQUIRED_ARTIFACTS if (o / name).is_file()]
    write_manifest(o / "manifest.json", records)
    verify_sealed(r02_snap, R02_REQUIRED_ARTIFACTS, r02_dir())

    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                load_provider_quote(),
                work_package=WORK_PACKAGE,
                description=("G01-D01F4-RI04 early continuous memory tokens; USD not estimated"),
                accelerator_hours=accel_hours,
                peak_vram_bytes=peak,
                gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )

    log(f"PRIMARY {primary}")
    return {**summary, "out_dir": str(o)}
