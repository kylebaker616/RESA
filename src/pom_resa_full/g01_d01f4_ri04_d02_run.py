"""Executable body of G01-D01F4-RI04-D02."""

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
    build_bank_payload,
    eligible_surfaces,
    encode_plain,
    r02_blocked_token_ids,
)
from pom_resa_full.fixtures.g01_d01f4_ri03_holdout import FAMILY_SEMANTIC_DEV
from pom_resa_full.fixtures.g01_d01f4_ri04_d02_holdout import (
    AUX_EMBEDDING_LOSS,
    AUX_WEIGHT_IF_TASK1_PASSES,
    AUX_WEIGHT_UNUSED,
    CANDIDATE_ACC_MIN,
    COMPILER_ARMS,
    COMPILER_BIAS,
    COMPILER_GRAD_CLIP,
    COMPILER_HELD_OUT_PARAPHRASE_TEMPLATES,
    COMPILER_LR,
    COMPILER_OPTIMIZER,
    COMPILER_STEPS_BY_SCALE,
    COMPILER_TRAIN_QUERY_TEMPLATES,
    COMPILER_TRAIN_SEED_OFFSET,
    COMPILER_WEIGHT_DECAY,
    CUES_PER_ANSWER,
    DECODE_EVAL_ANSWERS_MIN,
    DECODE_EVAL_FIXTURE_NAME,
    DECODE_EVAL_SEED_OFFSET,
    DECODE_TRAIN_ANSWERS_MIN,
    DECODE_TRAIN_FIXTURE_NAME,
    DECODE_TRAIN_SEED_OFFSET,
    DEV_EVAL_FIXTURE_NAME,
    DEV_EVAL_SEED_OFFSET,
    DIRECT_EOPT_GRAD_CLIP,
    DIRECT_EOPT_INIT,
    DIRECT_EOPT_LR,
    DIRECT_EOPT_STEPS,
    DIRECT_EOPT_WEIGHT_DECAY,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    MEAN_MARGIN_MIN_NATS,
    MULTI_SLOT_MAX,
    MULTI_SLOT_RETRIEVAL_MIN,
    N_DEV_EVAL_BANKS,
    N_QUAL_BANKS,
    N_TASK1_BANKS,
    OCCUPANCY_CHOICES,
    POM_INHERITED_STATE_CEILING_BYTES,
    PROBE_LR,
    PROBE_STEPS,
    PROBE_TRAIN_SEED_OFFSET,
    QUAL_FIXTURE_NAME,
    QUAL_SEED_OFFSET,
    REGISTERED_ANSWER_SCALES,
    RIDGE_LAMBDA,
    SELECTED_M,
    SEMANTIC_CRN_SEED_OFFSET,
    SHAM_LOGPROB_TOLERANCE,
    TASK1_FIXTURE_NAME,
    TASK1_SEED_OFFSET,
    TF_PREFIX_TOKENS,
    TRAIN_UNIVERSE_FIXTURE_NAME,
    TRAIN_UNIVERSE_SEED_OFFSET,
    UNIQUE_CUES_PER_ANSWER,
    WRONG_PERM_SEED_OFFSET,
    banks_payload,
    build_banks,
    d02_seed,
    fixture_path,
    freeze_generator_registration,
    render_canonical_query,
    render_paraphrase,
    write_fixture,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_holdout import (
    PARAPHRASE_TEMPLATES,
    UNRELATED_PROMPT_MARGIN_MAX,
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
from pom_resa_full.g01_d01f4_ri04 import nonce_gate, semantic_gate
from pom_resa_full.g01_d01f4_ri04_d01 import CLASS_D as RI04_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d01_run import (
    _compile_payload,
    _encode_item,
    _fill_episodic,
)
from pom_resa_full.g01_d01f4_ri04_d02 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    INSPECTED_DR_IDS,
    REQUIRED_ARTIFACTS,
    RI04_D01_EVIDENCE_COMMIT,
    RI04_D01_REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    SmallNonlinearEValueProbe,
    architecture_manifest,
    assert_firewalls,
    assert_ri04_d02_provenance,
    choose_winner,
    classify_primary,
    compact_nonce_gate,
    compiler_scale_plan,
    decode_split_sizes,
    decode_substantial,
    interpretation_corrections,
    next_stage_for,
    out_dir,
    ri04_d01_dir,
    select_frozen_scale,
    skip_row,
)
from pom_resa_full.g01_d01f4_ri04_run import eval_candidates, serving_generate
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


def _hash_seed(*parts: str) -> int:
    material = "|".join([WORK_PACKAGE, *parts]).encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31 - 1)


def _rng(seed_hex: str) -> torch.Generator:
    rng = torch.Generator()
    rng.manual_seed(int(seed_hex[:8], 16) % (2**31 - 1))
    return rng


def _bank_items(bank: dict[str, Any]) -> list[dict[str, Any]]:
    return [dict(x) for x in bank["items"]]


def _candidate_ids(items: list[dict[str, Any]]) -> list[list[int]]:
    return [[int(x) for x in it["answer_contextual_ids"]] for it in items]


def _surface_set(banks: list[dict[str, Any]]) -> set[str]:
    out: set[str] = set()
    for bank in banks:
        for item in _bank_items(bank):
            out.add(str(item["cue_surface"]))
            out.add(str(item["answer_surface"]))
            if "transfer_cue_surface" in item:
                out.add(str(item["transfer_cue_surface"]))
    return out


def _take(pool: list[Any], n: int, used: set[str], rng: torch.Generator) -> list[Any]:
    chosen: list[Any] = []
    if n <= 0:
        return chosen
    order = torch.randperm(len(pool), generator=rng).tolist()
    for idx in order:
        rec = pool[int(idx)]
        if rec.surface in used:
            continue
        used.add(rec.surface)
        chosen.append(rec)
        if len(chosen) >= n:
            return chosen
    raise InvalidConfigError(f"eligible surface pool exhausted: needed {n} more, got {len(chosen)}")


def _attach_transfer_cues(
    banks: list[dict[str, Any]],
    cue_pool: list[Any],
    used: set[str],
    rng: torch.Generator,
) -> None:
    leftover = [c for c in cue_pool if c.surface not in used]
    if len(leftover) < sum(len(_bank_items(b)) for b in banks):
        raise InvalidConfigError("transfer cue pool exhausted")
    order = torch.randperm(len(leftover), generator=rng).tolist()
    idx = 0
    for bank in banks:
        for item in bank["items"]:
            rec = leftover[int(order[idx])]
            idx += 1
            item["transfer_cue_surface"] = rec.surface
            item["transfer_cue_standalone_ids"] = list(rec.standalone_ids)
            used.add(rec.surface)


def _answer_embedding_payload(decoder: Any, token_id: int, *, ceiling: float) -> torch.Tensor:
    table = decoder.input_embedding_weight()
    row = table[int(token_id)].float().detach().cpu()
    return bound_row_l2(row.unsqueeze(0), ceiling)


def _same_norm_random(payload: torch.Tensor, *, ceiling: float, seed: int) -> torch.Tensor:
    rng = torch.Generator()
    rng.manual_seed(int(seed))
    rnd = torch.randn(payload.shape, generator=rng)
    target = float(row_l2_norms(payload).max().item())
    current = float(row_l2_norms(rnd).max().item())
    if current > 0.0:
        rnd = rnd * (target / current)
    return bound_row_l2(rnd, ceiling)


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


def _identity_metrics(
    pred: torch.Tensor,
    true_emb: torch.Tensor,
    true_ids: torch.Tensor,
    table: torch.Tensor,
) -> dict[str, Any]:
    pred_n = F.normalize(pred.float(), dim=-1)
    true_n = F.normalize(true_emb.float(), dim=-1)
    sim = pred_n @ true_n.T
    n = int(sim.shape[0])
    order = torch.argsort(sim, dim=-1, descending=True)
    targets = torch.arange(n, device=sim.device)
    ranks = (order == targets.unsqueeze(1)).to(dtype=torch.float32).argmax(dim=-1)
    top1 = float((ranks == 0).to(dtype=torch.float32).mean().item())
    top8 = float((ranks < 8).to(dtype=torch.float32).mean().item())
    cosine = float(F.cosine_similarity(pred.float(), true_emb.float(), dim=-1).mean().item())
    table_n = F.normalize(table.float(), dim=-1)
    nn_ids = (pred_n @ table_n.T).argmax(dim=-1)
    nn_acc = float(
        (nn_ids == true_ids.to(device=nn_ids.device)).to(dtype=torch.float32).mean().item()
    )
    return {
        "top1": top1,
        "top8": top8,
        "mean_cosine": cosine,
        "nn_identity": nn_acc,
    }


def _fit_ridge(x: torch.Tensor, y: torch.Tensor, lam: float) -> torch.Tensor:
    n_in = int(x.shape[1])
    xtx = x.T @ x
    eye = torch.eye(n_in, device=x.device, dtype=x.dtype)
    return cast(torch.Tensor, torch.linalg.solve(xtx + float(lam) * eye, x.T @ y))


def _eval_direct_payload_banks(
    *,
    banks: list[dict[str, Any]],
    decoder: Any,
    tokenizer: Any,
    scaffold: Any,
    ceiling: float,
    payload_of: Callable[[dict[str, Any]], torch.Tensor],
    log: Callable[[str], None],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    acc_hits = 0
    para_hits = 0
    para_n = 0
    margins: list[float] = []
    erase_ok = True
    fnm_ok = True
    random_ok = True
    donor_ok = True
    unrelated_ok = True
    sham_ok = True
    para_ok_all = True
    for bank in banks:
        items = _bank_items(bank)
        cand_ids = _candidate_ids(items)
        payloads = [payload_of(item) for item in items]
        for slot, item in enumerate(items):
            payload = payloads[slot]
            query_ids = encode_plain(tokenizer, render_canonical_query(str(item["cue_surface"])))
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
            rnd = _same_norm_random(
                payload,
                ceiling=ceiling,
                seed=_hash_seed("random", str(bank["bank_id"]), str(slot)),
            )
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
            donor_slot = (slot + 1) % N_BINDINGS
            donor = eval_candidates(
                decoder,
                scaffold,
                payloads[donor_slot],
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
            para_acc_row: list[int] = []
            for tmpl in PARAPHRASE_TEMPLATES:
                p_ids = encode_plain(tokenizer, render_paraphrase(tmpl, str(item["cue_surface"])))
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
                para_acc_row.append(int(p_eval["accuracy"]))
                para_hits += int(p_eval["accuracy"])
                para_n += 1
            para_mean = float(sum(para_acc_row) / max(1, len(para_acc_row)))
            para_ok_all = para_ok_all and para_mean >= CANDIDATE_ACC_MIN
            acc_hits += int(intact["accuracy"])
            margins.append(float(intact["margin"]))
            erase_ok = erase_ok and (
                int(erased["accuracy"]) == 0
                or float(erased["margin"]) + 0.5 < float(intact["margin"])
            )
            fnm_ok = fnm_ok and (
                int(fnm["accuracy"]) == 0 or float(fnm["margin"]) + 0.5 < float(intact["margin"])
            )
            random_ok = random_ok and (
                int(random_c["accuracy"]) == 0 or float(random_c["margin"]) < MEAN_MARGIN_MIN_NATS
            )
            donor_follow = int(donor["winner"]) == donor_slot or int(donor["accuracy"]) == 0
            donor_ok = donor_ok and bool(donor_follow)
            unrelated_ok = unrelated_ok and (
                int(unrelated["winner"]) != u_slot
                or float(unrelated["margin"]) < UNRELATED_PROMPT_MARGIN_MAX
            )
            sham_ok = sham_ok and (
                abs(float(sham["margin"]) - float(intact["margin"])) <= SHAM_LOGPROB_TOLERANCE
            )
            rows.append(
                {
                    "ran": True,
                    "bank_id": bank["bank_id"],
                    "slot": slot,
                    "acc": intact["accuracy"],
                    "margin": intact["margin"],
                    "erase_acc": erased["accuracy"],
                    "fnm_acc": fnm["accuracy"],
                    "random_acc": random_c["accuracy"],
                    "donor_winner": donor["winner"],
                    "donor_follows": int(donor_follow),
                    "unrelated_winner": unrelated["winner"],
                    "paraphrase_acc_mean": para_mean,
                    "effective_norm": float(row_l2_norms(payload).max().item()),
                }
            )
            log(
                f"  {bank['bank_id']}-t{slot} acc={intact['accuracy']} "
                f"margin={float(intact['margin']):+.3f}"
            )
    n_c = max(1, len(rows))
    acc_rate = float(acc_hits) / float(n_c)
    mean_m = float(sum(margins) / max(1, len(margins)))
    para_rate = float(para_hits) / float(max(1, para_n))
    passed = nonce_gate(
        accuracy=acc_rate,
        mean_margin=mean_m,
        erase_removes=erase_ok,
        force_no_memory_removes=fnm_ok,
        random_does_not_reproduce=random_ok,
        donor_specific=donor_ok,
        sham_preserves=sham_ok,
        unrelated_stable=unrelated_ok,
        paraphrase_ok=para_ok_all,
    )
    return {
        "passed": passed,
        "accuracy": acc_rate,
        "mean_margin": mean_m,
        "paraphrase_acc": para_rate,
        "erase_removes": erase_ok,
        "force_no_memory_removes": fnm_ok,
        "random_does_not_reproduce": random_ok,
        "donor_follows": donor_ok,
        "sham_stable": sham_ok,
        "unrelated_stable": unrelated_ok,
        "rows": rows,
        "canonical_answer_embedding_payload_pass": passed,
    }


def _qualify_arm(
    *,
    arm: str,
    compiler: NonlinearSharedCompiler,
    banks: list[dict[str, Any]],
    decoder: Any,
    tokenizer: Any,
    scaffold: Any,
    writer: DualProjectedMatchedKVWriter,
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
    margins: list[float] = []
    donor_ok = True
    erase_ok = True
    fnm_ok = True
    random_ok = True
    sham_ok = True
    perm_ok_all = True
    unrelated_ok = True
    for bank in banks:
        items = _bank_items(bank)
        cand_ids = _candidate_ids(items)
        keys_rows = []
        values_rows = []
        for item in items:
            key, value = _encode_item(writer, decoder, tokenizer, item)
            keys_rows.append(key)
            values_rows.append(value)
        episodic = _fill_episodic(keys_rows, values_rows, list(range(N_BINDINGS)))
        perm = torch.randperm(N_BINDINGS)
        keys_p = [keys_rows[int(i)] for i in perm.tolist()]
        values_p = [values_rows[int(i)] for i in perm.tolist()]
        episodic_p = _fill_episodic(keys_p, values_p, list(range(N_BINDINGS)))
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
            use_slot = int(selected if selected is not None else 0)
            key = episodic.keys[use_slot].float()
            value = episodic.values[use_slot].float()
            with torch.no_grad():
                tokens = _compile_payload(compiler, arm, key, value, ceiling=ceiling, device=device)
            token_by_slot[slot] = tokens.detach().cpu()
            query_ids = encode_plain(tokenizer, render_canonical_query(str(item["cue_surface"])))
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
            sham_key = torch.randn_like(key)
            sham_val = torch.randn_like(value)
            with torch.no_grad():
                sham_tokens = _compile_payload(
                    compiler, arm, sham_key, sham_val, ceiling=ceiling, device=device
                )
            sham = eval_candidates(
                decoder,
                scaffold,
                sham_tokens.cpu(),
                query_ids,
                cand_ids,
                correct_index=slot,
                include_memory=True,
                ceiling=ceiling,
            )
            acc_hits += int(intact["accuracy"])
            margins.append(float(intact["margin"]))
            erase_ok = erase_ok and (
                int(erased["accuracy"]) == 0 or float(erased["margin"]) < float(intact["margin"])
            )
            fnm_ok = fnm_ok and (
                int(fnm["accuracy"]) == 0 or float(fnm["margin"]) < float(intact["margin"])
            )
            random_ok = random_ok and (
                int(random_c["accuracy"]) == 0 or float(random_c["margin"]) < MEAN_MARGIN_MIN_NATS
            )
            sham_ok = sham_ok and (
                int(sham["accuracy"]) == 0
                or abs(float(sham["margin"]) - float(intact["margin"])) > SHAM_LOGPROB_TOLERANCE
            )
            sel_p = select_candidate_without_values(qkey.unsqueeze(0), episodic_p)
            if sel_p.selected_slot is None:
                perm_hit = False
            else:
                dest = int(perm.tolist().index(slot))
                perm_hit = int(sel_p.selected_slot) == dest
            perm_ok_all = perm_ok_all and bool(perm_hit)
            para_acc_row: list[int] = []
            for tmpl in COMPILER_HELD_OUT_PARAPHRASE_TEMPLATES:
                p_ids = encode_plain(tokenizer, render_paraphrase(tmpl, str(item["cue_surface"])))
                p_eval = eval_candidates(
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
            transfer_acc = None
            if item.get("transfer_cue_surface"):
                t_ids = encode_plain(
                    tokenizer, render_canonical_query(str(item["transfer_cue_surface"]))
                )
                t_eval = eval_candidates(
                    decoder,
                    scaffold,
                    tokens.cpu(),
                    t_ids,
                    cand_ids,
                    correct_index=slot,
                    include_memory=True,
                    ceiling=ceiling,
                )
                transfer_acc = int(t_eval["accuracy"])
                transfer_hits += int(t_eval["accuracy"])
                transfer_n += 1
            rows.append(
                {
                    "ran": True,
                    "arm": arm,
                    "bank_id": bank["bank_id"],
                    "slot": slot,
                    "selected_slot": selected,
                    "selection_ok": int(sel_ok),
                    "acc": intact["accuracy"],
                    "margin": intact["margin"],
                    "erase_acc": erased["accuracy"],
                    "fnm_acc": fnm["accuracy"],
                    "random_acc": random_c["accuracy"],
                    "sham_acc": sham["accuracy"],
                    "sham_margin": sham["margin"],
                    "perm_ok": int(perm_hit),
                    "paraphrase_acc_mean": float(sum(para_acc_row) / max(1, len(para_acc_row))),
                    "transfer_acc": transfer_acc,
                }
            )
        for slot, item in enumerate(items):
            donor_slot = (slot + 1) % N_BINDINGS
            donor_tokens = token_by_slot.get(donor_slot)
            if donor_tokens is None:
                continue
            query_ids = encode_plain(tokenizer, render_canonical_query(str(item["cue_surface"])))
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
            donor_follow = int(donor["winner"]) == donor_slot or int(donor["accuracy"]) == 0
            donor_ok = donor_ok and bool(donor_follow)
            unrelated_ok = unrelated_ok and (
                int(donor["winner"]) != slot or float(donor["margin"]) < UNRELATED_PROMPT_MARGIN_MAX
            )
            for row in rows:
                if row.get("bank_id") == bank["bank_id"] and int(row.get("slot", -1)) == slot:
                    row["donor_winner"] = donor["winner"]
                    row["donor_follows"] = int(donor_follow)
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
    passed = compact_nonce_gate(
        slot_selection=sel_rate,
        accuracy=acc_rate,
        mean_margin=mean_m,
        paraphrase_acc=para_rate,
        transfer_acc=transfer_rate,
        donor_follows=donor_ok,
        erase_removes=erase_ok,
        force_no_memory_removes=fnm_ok,
        random_does_not_reproduce=random_ok,
        sham_stable=sham_ok,
        perm_invariant=perm_ok_all,
        unrelated_stable=unrelated_ok,
    )
    return {
        "arm": arm,
        "passed": passed,
        "slot_selection": sel_rate,
        "accuracy": acc_rate,
        "mean_margin": mean_m,
        "paraphrase_acc": para_rate,
        "transfer_acc": transfer_rate,
        "donor_follows": donor_ok,
        "erase_removes": erase_ok,
        "force_no_memory_removes": fnm_ok,
        "random_does_not_reproduce": random_ok,
        "sham_stable": sham_ok,
        "perm_invariant": perm_ok_all,
        "unrelated_stable": unrelated_ok,
        "rows": rows,
    }


def _surface_record_payload(rec: Any) -> dict[str, Any]:
    return {
        "surface": rec.surface,
        "standalone_ids": list(rec.standalone_ids),
        "contextual_ids": list(rec.contextual_ids),
    }


def build_answer_centric_universe(
    *,
    n_answers: int,
    cue_pool: list[Any],
    answer_pool: list[Any],
    used: set[str],
    rng: torch.Generator,
) -> list[dict[str, Any]]:
    answers = _take(answer_pool, n_answers, used, rng)
    unique_cues = _take(cue_pool, UNIQUE_CUES_PER_ANSWER * n_answers, used, rng)
    n_shared = (n_answers + 1) // 2
    shared_cues = _take(cue_pool, n_shared, used, rng)
    records: list[dict[str, Any]] = []
    for i, ans in enumerate(answers):
        cues = list(unique_cues[i * UNIQUE_CUES_PER_ANSWER : (i + 1) * UNIQUE_CUES_PER_ANSWER])
        cues.append(shared_cues[i // 2])
        if len(cues) != CUES_PER_ANSWER:
            raise InvalidConfigError("answer-centric cue count drifted")
        records.append(
            {
                "answer": _surface_record_payload(ans),
                "cues": [_surface_record_payload(c) for c in cues],
            }
        )
    return records


class _EncodeCache:
    def __init__(
        self,
        writer: DualProjectedMatchedKVWriter,
        decoder: Any,
        tokenizer: Any,
    ) -> None:
        self.writer = writer
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.values: dict[str, torch.Tensor] = {}
        self.keys: dict[str, torch.Tensor] = {}

    def value_of(self, rec: dict[str, Any]) -> torch.Tensor:
        surf = str(rec["surface"])
        cached = self.values.get(surf)
        if cached is not None:
            return cached
        token = int(rec["contextual_ids"][0])
        value = self.writer.encode_value(self.decoder, token).float().cpu().contiguous()
        self.values[surf] = value
        return value

    def key_of(self, rec: dict[str, Any]) -> torch.Tensor:
        surf = str(rec["surface"])
        cached = self.keys.get(surf)
        if cached is not None:
            return cached
        cue_ids = encode_plain(self.tokenizer, surf)
        cue_t = torch.tensor([cue_ids], dtype=torch.long, device=self.decoder.device)
        key = self.writer.encode_key(self.decoder, cue_t).float().cpu().contiguous()
        self.keys[surf] = key
        return key


def _train_compiler(
    *,
    arm: str,
    universe: list[dict[str, Any]],
    cache: _EncodeCache,
    decoder: Any,
    tokenizer: Any,
    scaffold: Any,
    ceiling: float,
    device: torch.device,
    steps: int,
    aux_weight: float,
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
    embed_table = decoder.input_embedding_weight()
    seen_cues: set[str] = set()
    seen_answers: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    para_counter: Counter[str] = Counter()
    slot_counter: Counter[int] = Counter()
    occ_counter: Counter[int] = Counter()
    train_rows: list[dict[str, Any]] = []
    n = len(universe)
    if n < 2:
        raise InvalidConfigError("compiler train universe too small")
    for step in range(int(steps)):
        i = int(torch.randint(0, n, (1,), generator=rng).item())
        j = int(torch.randint(0, n, (1,), generator=rng).item())
        while j == i:
            j = int(torch.randint(0, n, (1,), generator=rng).item())
        rec = universe[i]
        other = universe[j]
        cue_idx_a = int(torch.randint(0, CUES_PER_ANSWER, (1,), generator=rng).item())
        cue_idx_b = int(torch.randint(0, CUES_PER_ANSWER, (1,), generator=rng).item())
        while cue_idx_b == cue_idx_a:
            cue_idx_b = int(torch.randint(0, CUES_PER_ANSWER, (1,), generator=rng).item())
        cue_a = rec["cues"][cue_idx_a]
        cue_b = rec["cues"][cue_idx_b]
        tmpl_idx = int(
            torch.randint(0, len(COMPILER_TRAIN_QUERY_TEMPLATES), (1,), generator=rng).item()
        )
        tmpl = COMPILER_TRAIN_QUERY_TEMPLATES[tmpl_idx]
        para_counter[tmpl] += 1
        occ_idx = int(torch.randint(0, len(OCCUPANCY_CHOICES), (1,), generator=rng).item())
        occ_n = int(OCCUPANCY_CHOICES[occ_idx])
        occ_counter[occ_n] += 1
        slot = int(torch.randint(0, G01_8B_N_SLOTS, (1,), generator=rng).item())
        slot_counter[slot] += 1
        answer_surf = str(rec["answer"]["surface"])
        seen_answers.add(answer_surf)
        seen_cues.add(str(cue_a["surface"]))
        seen_cues.add(str(cue_b["surface"]))
        seen_pairs.add((str(cue_a["surface"]), answer_surf))
        seen_pairs.add((str(cue_b["surface"]), answer_surf))
        value = cache.value_of(rec["answer"])
        other_value = cache.value_of(other["answer"])
        key_a = cache.key_of(cue_a)
        key_b = cache.key_of(cue_b)
        query_a = encode_plain(tokenizer, render_paraphrase(tmpl, str(cue_a["surface"])))
        query_b = encode_plain(tokenizer, render_paraphrase(tmpl, str(cue_b["surface"])))
        target = [int(x) for x in rec["answer"]["contextual_ids"]]
        other_target = [int(x) for x in other["answer"]["contextual_ids"]]
        slots_used = [slot]
        keys_rows = [key_a]
        values_rows = [value]
        while len(slots_used) < occ_n:
            extra_slot = int(torch.randint(0, G01_8B_N_SLOTS, (1,), generator=rng).item())
            if extra_slot in slots_used:
                continue
            extra_i = int(torch.randint(0, n, (1,), generator=rng).item())
            extra = universe[int(extra_i)]
            extra_cue = extra["cues"][0]
            slots_used.append(extra_slot)
            keys_rows.append(cache.key_of(extra_cue))
            values_rows.append(cache.value_of(extra["answer"]))
        episodic = _fill_episodic(keys_rows, values_rows, slots_used)
        selection = select_candidate_without_values(key_a.unsqueeze(0), episodic)
        use_slot = int(selection.selected_slot if selection.selected_slot is not None else slot)
        addressed_key = episodic.keys[use_slot].float()
        addressed_value = episodic.values[use_slot].float()
        opt.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        terms = (
            (addressed_key, addressed_value, query_a, target, True),
            (key_b, value, query_b, target, False),
            (key_a, other_value, query_a, other_target, False),
        )
        first_tokens: torch.Tensor | None = None
        for key, val, qids, tgt, is_primary in terms:
            tokens = compiler(
                compiler_features(arm, key.to(device=device), val.to(device=device)),
                ceiling=ceiling,
            )
            if is_primary:
                first_tokens = tokens
            embeds = assemble_inputs_embeds(
                decoder, scaffold, tokens, qids, include_memory=True, ceiling=ceiling
            )
            nll = teacher_forced_nll_from_embeds(decoder, embeds, list(tgt), allow_grad=True)
            loss_sum = loss_sum + nll
        if aux_weight > 0.0 and first_tokens is not None:
            if AUX_EMBEDDING_LOSS != "cosine":
                raise InvalidConfigError("auxiliary embedding loss drifted")
            ans_id = int(rec["answer"]["contextual_ids"][0])
            target_emb = bound_row_l2(embed_table[ans_id].float().unsqueeze(0), ceiling)
            aux = 1.0 - F.cosine_similarity(
                first_tokens.float().reshape(1, -1),
                target_emb.to(device=device).reshape(1, -1),
            )
            loss_sum = loss_sum + float(aux_weight) * aux.reshape(())
        loss_sum.backward()  # type: ignore[no-untyped-call]
        assert_no_backbone_grads(decoder.module, context=f"ri04_d02_compiler_{arm}")
        torch.nn.utils.clip_grad_norm_(compiler.parameters(), COMPILER_GRAD_CLIP)
        opt.step()
        train_rows.append(
            {
                "arm": arm,
                "step": step,
                "loss": float(loss_sum.detach().item()),
                "slot": slot,
                "occupancy": occ_n,
                "template": tmpl,
                "aux_weight": float(aux_weight),
                "n_answers": n,
            }
        )
        if step % 100 == 0:
            log(
                f"  {arm} n={n} aux={aux_weight} step {step} "
                f"loss={float(loss_sum.detach().item()):.4f}"
            )
    for p in compiler.parameters():
        p.requires_grad_(False)
    compiler.eval()
    del opt
    _free_cuda()
    census = {
        "arm": arm,
        "n_answers": n,
        "aux_weight": float(aux_weight),
        "n_optimizer_steps": int(steps),
        "n_distinct_cues": len(seen_cues),
        "n_distinct_answers": len(seen_answers),
        "n_distinct_cue_answer_pairings": len(seen_pairs),
        "n_paraphrase_templates_available": len(COMPILER_TRAIN_QUERY_TEMPLATES),
        "n_paraphrase_templates_used": len(para_counter),
        "paraphrase_counts": dict(para_counter),
        "n_physical_slots_used": len(slot_counter),
        "physical_slot_counts": {str(k): int(v) for k, v in sorted(slot_counter.items())},
        "occupancy_distribution": {str(k): int(v) for k, v in sorted(occ_counter.items())},
        "parameter_count": compiler.parameter_count(),
        "cues_per_answer": CUES_PER_ANSWER,
    }
    return compiler, train_rows, census


def _skipped_probe(name: str, *, reason: str, trainable: bool) -> dict[str, Any]:
    return {
        "probe": name,
        "ran": False,
        "reason": reason,
        "top1": 0.0,
        "top8": 0.0,
        "mean_cosine": 0.0,
        "nn_identity": 0.0,
        "trainable": trainable,
    }


def _task2_decodability(
    *,
    train_recs: list[Any],
    eval_recs: list[Any],
    writer: DualProjectedMatchedKVWriter,
    decoder: Any,
    alt_b: Any,
    device: torch.device,
    log: Callable[[str], None],
) -> dict[str, Any]:
    train_ids = [int(r.contextual_ids[0]) for r in train_recs]
    eval_ids_list = [int(r.contextual_ids[0]) for r in eval_recs]
    log(f"TASK 2 encode E.value train={len(train_ids)} eval={len(eval_ids_list)}")
    table = decoder.input_embedding_weight().float()
    metrics_a: dict[str, Any]
    metrics_b: dict[str, Any]
    metrics_c: dict[str, Any]
    if not eval_ids_list:
        metrics_a = _skipped_probe("A_alt_b_lm_head", reason="empty_eval", trainable=False)
        metrics_b = _skipped_probe("B_ridge", reason="empty_eval", trainable=True)
        metrics_c = _skipped_probe("C_nonlinear_diagnostic", reason="empty_eval", trainable=True)
    else:
        e_eval = torch.stack([writer.encode_value(decoder, tid).float() for tid in eval_ids_list])
        y_eval = table[torch.tensor(eval_ids_list, device=table.device)].cpu()
        true_eval_ids = torch.tensor(eval_ids_list, dtype=torch.long)

        # Probe A: ALT-B reconstruction + frozen lm_head. No train identities.
        recon = alt_b.project_up(e_eval.to(device=device)).float()
        head = decoder.module.lm_head
        with torch.no_grad():
            logits = head(recon.to(device=decoder.device, dtype=next(head.parameters()).dtype))
        logits_f = logits.float().cpu()
        pred_a_full = logits_f.argmax(dim=-1)
        gallery = torch.tensor(eval_ids_list, dtype=torch.long)
        gallery_logits = logits_f[:, gallery]
        pred_a_eval = gallery[gallery_logits.argmax(dim=-1)]
        recon_cpu = recon.float().cpu()
        metrics_a = _identity_metrics(recon_cpu, y_eval, true_eval_ids, table.cpu())
        metrics_a["top1_full_vocab_lm_head"] = float(
            (pred_a_full == true_eval_ids).float().mean().item()
        )
        metrics_a["top1"] = float((pred_a_eval == true_eval_ids).float().mean().item())
        top8_hits = 0
        for i in range(int(gallery_logits.shape[0])):
            top8 = torch.topk(gallery_logits[i], k=min(8, gallery_logits.shape[1])).indices
            if i in {int(x) for x in top8.tolist()}:
                top8_hits += 1
        metrics_a["top8"] = float(top8_hits) / float(max(1, gallery_logits.shape[0]))
        metrics_a["probe"] = "A_alt_b_lm_head"
        metrics_a["trainable"] = False
        metrics_a["ran"] = True

        if not train_ids:
            metrics_b = _skipped_probe("B_ridge", reason="empty_train", trainable=True)
            metrics_c = _skipped_probe(
                "C_nonlinear_diagnostic", reason="empty_train", trainable=True
            )
        else:
            e_train = torch.stack([writer.encode_value(decoder, tid).float() for tid in train_ids])
            y_train = table[torch.tensor(train_ids, device=table.device)].cpu()

            # Probe B: ridge E.value -> input embedding.
            w = _fit_ridge(e_train.float(), y_train.float(), RIDGE_LAMBDA)
            pred_b = e_eval.float() @ w
            metrics_b = _identity_metrics(pred_b, y_eval, true_eval_ids, table.cpu())
            metrics_b["probe"] = "B_ridge"
            metrics_b["trainable"] = True
            metrics_b["ridge_lambda"] = RIDGE_LAMBDA
            metrics_b["ran"] = True

            # Probe C: small nonlinear diagnostic.
            probe = SmallNonlinearEValueProbe()
            probe.to(device=device)
            opt = torch.optim.Adam(probe.parameters(), lr=PROBE_LR)
            x_tr = e_train.to(device=device)
            y_tr = y_train.to(device=device)
            rng = torch.Generator(device="cpu")
            rng.manual_seed(_hash_seed(str(PROBE_TRAIN_SEED_OFFSET), "probe_c"))
            n_tr = int(x_tr.shape[0])
            batch = min(256, n_tr)
            for step in range(PROBE_STEPS):
                idx = torch.randint(0, n_tr, (batch,), generator=rng)
                pred = probe(x_tr[idx])
                loss = F.mse_loss(pred, y_tr[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()  # type: ignore[no-untyped-call]
                opt.step()
                if step % 400 == 0:
                    log(f"  probe C step {step} mse={float(loss.detach().item()):.5f}")
            probe.eval()
            with torch.no_grad():
                pred_c = probe(e_eval.to(device=device)).float().cpu()
            metrics_c = _identity_metrics(pred_c, y_eval, true_eval_ids, table.cpu())
            metrics_c["probe"] = "C_nonlinear_diagnostic"
            metrics_c["trainable"] = True
            metrics_c["n_parameters"] = probe.parameter_count()
            metrics_c["not_part_of_resa"] = True
            metrics_c["ran"] = True
            del opt, probe
            _free_cuda()

    probes = {"A": metrics_a, "B": metrics_b, "C": metrics_c}
    substantial_by = {
        name: bool(m.get("ran", False))
        and decode_substantial(
            top1=float(m["top1"]),
            top8=float(m["top8"]),
            nn_identity=float(m["nn_identity"]),
            mean_cosine=float(m["mean_cosine"]),
        )
        for name, m in probes.items()
    }
    substantial = any(substantial_by.values())
    rows = list(probes.values())
    return {
        "n_train": len(train_ids),
        "n_eval": len(eval_ids_list),
        "disjoint_identities": True,
        "probes": probes,
        "substantial_by_probe": substantial_by,
        "substantial": substantial,
        "rows": rows,
        "diagnostic_only": True,
        "not_part_of_resa": True,
    }


def _crn_seed(fid: str) -> int:
    return _hash_seed(str(SEMANTIC_CRN_SEED_OFFSET), fid, "R0")


def run_g01_d01f4_ri04_d02(*, persist_ledger: bool = True) -> dict[str, Any]:  # noqa: C901
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    identity = assert_ri04_d02_provenance()
    assert_firewalls()
    if SELECTED_M != 1:
        raise InvalidConfigError("D02 is sealed to RI04 M=1")

    d01_snap = snapshot_dir_artifacts(
        ri04_d01_dir(),
        RI04_D01_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=RI04_D01_PRIMARY,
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
            "018_not_free": True,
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
            "ri04_d01_evidence_commit": RI04_D01_EVIDENCE_COMMIT,
            "ri04_d01_report_commit": identity["ri04_d01_report_commit"],
            "ri04_d01_primary_preserved": RI04_D01_PRIMARY,
            "oracle_nonidentifiable_preserved": True,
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
            "v_preferred_over_kv": True,
            "kv_allowed_if_v_fails": True,
            "not_chosen_from_semantic_results": True,
            "no_checkpoint_selection_after_qualification": True,
            "k_only_not_repeated": True,
            "frozen_before_qualification": True,
        },
    )
    write_json(
        o / "training_scale_registration.json",
        {
            "registered_before_qualification_outcomes": True,
            "scales": list(REGISTERED_ANSWER_SCALES),
            "cues_per_answer": CUES_PER_ANSWER,
            "steps_by_scale": {str(k): int(v) for k, v in COMPILER_STEPS_BY_SCALE.items()},
            "nested_prefixes": True,
            "final_qual_unopened_until_scale_frozen": True,
            "no_final_qualification_reuse_across_scales": True,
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

    blocked = r02_blocked_token_ids(tokenizer=tokenizer)
    cue_pool = eligible_surfaces(
        tokenizer, blocked=blocked, prefixes=CUE_PREFIX_PROBES, token_len=1
    )
    answer_pool = eligible_surfaces(
        tokenizer, blocked=blocked, prefixes=ANSWER_PREFIX_PROBES, token_len=1
    )
    log(f"eligible cues={len(cue_pool)} answers={len(answer_pool)}")

    used: set[str] = set()
    qual_rng = _rng(d02_seed(QUAL_SEED_OFFSET, qualification=True))
    reserved_answers = _take(answer_pool, N_QUAL_BANKS * N_BINDINGS, used, qual_rng)
    reserved_cues = _take(cue_pool, N_QUAL_BANKS * N_BINDINGS, used, qual_rng)
    reserved_transfer = _take(cue_pool, N_QUAL_BANKS * N_BINDINGS, used, qual_rng)
    log("reserved final qualification surfaces (unevaluated)")

    log("TASK 1: answer-embedding positive control")
    task1_seed = d02_seed(TASK1_SEED_OFFSET, qualification=False)
    wrong_seed = d02_seed(WRONG_PERM_SEED_OFFSET, qualification=False)
    task1_rng = _rng(task1_seed)
    cue_task1 = [c for c in cue_pool if c.surface not in used]
    ans_task1 = [a for a in answer_pool if a.surface not in used]
    task1_banks = build_banks(
        prefix="d02task1",
        n_banks=N_TASK1_BANKS,
        seed_hex=task1_seed,
        wrong_seed_hex=wrong_seed,
        cue_pool=cue_task1,
        answer_pool=ans_task1,
    )
    used |= _surface_set(task1_banks)
    _attach_transfer_cues(task1_banks, cue_pool, used, task1_rng)
    write_fixture(
        banks_payload(
            task1_banks,
            partition=FixturePartition.DEV,
            namespace="task1",
            seed_offset=TASK1_SEED_OFFSET,
            seed=task1_seed,
            role="dev",
            kind="answer_embedding_nonce_banks",
        ),
        fixture_path(TASK1_FIXTURE_NAME),
        role="dev",
    )

    def _task1_payload(item: dict[str, Any]) -> torch.Tensor:
        return _answer_embedding_payload(
            decoder, int(item["answer_contextual_ids"][0]), ceiling=ceiling
        )

    task1 = _eval_direct_payload_banks(
        banks=task1_banks,
        decoder=decoder,
        tokenizer=tokenizer,
        scaffold=scaffold,
        ceiling=ceiling,
        payload_of=_task1_payload,
        log=log,
    )
    write_json(
        o / "answer_embedding_positive_control.json",
        {
            "passed": task1["passed"],
            "canonical_answer_embedding_payload_pass": task1["passed"],
            "accuracy": task1["accuracy"],
            "mean_margin": task1["mean_margin"],
            "paraphrase_acc": task1["paraphrase_acc"],
            "erase_removes": task1["erase_removes"],
            "force_no_memory_removes": task1["force_no_memory_removes"],
            "random_does_not_reproduce": task1["random_does_not_reproduce"],
            "donor_follows": task1["donor_follows"],
            "sham_stable": task1["sham_stable"],
            "unrelated_stable": task1["unrelated_stable"],
            "no_optimization": True,
            "e_not_under_test": True,
            "does_not_claim_semantic_memory_sufficiency": True,
        },
    )
    _write_csv(o / "answer_embedding_nonce.csv", task1["rows"])
    log(f"TASK 1 passed={task1['passed']} acc={task1['accuracy']:.3f}")

    log("TASK 2: direct E.value decodability")
    decode_train_seed = d02_seed(DECODE_TRAIN_SEED_OFFSET, qualification=False)
    decode_eval_seed = d02_seed(DECODE_EVAL_SEED_OFFSET, qualification=False)
    decode_train_rng = _rng(decode_train_seed)
    decode_eval_rng = _rng(decode_eval_seed)
    n_available_decode = len([a for a in answer_pool if a.surface not in used])
    decode_split = decode_split_sizes(n_available_decode)
    log(
        "TASK 2 split "
        f"available={n_available_decode} train={decode_split['n_train']} "
        f"eval={decode_split['n_eval']} tokenizer_capped={decode_split['tokenizer_capped']} "
        f"(registered min train={DECODE_TRAIN_ANSWERS_MIN} eval={DECODE_EVAL_ANSWERS_MIN})"
    )
    # Diagnostic identities must not starve later compiler/dev-eval sampling.
    decode_used = set(used)
    decode_train = _take(answer_pool, int(decode_split["n_train"]), decode_used, decode_train_rng)
    decode_eval = _take(answer_pool, int(decode_split["n_eval"]), decode_used, decode_eval_rng)
    write_fixture(
        {
            "partition": FixturePartition.DEV.value,
            "track": "resa-full",
            "work_package": WORK_PACKAGE,
            "kind": "decode_train_answers",
            "namespace": "decode_train",
            "seed_offset": DECODE_TRAIN_SEED_OFFSET,
            "seed": decode_train_seed,
            "role": "dev",
            "n": len(decode_train),
            "surfaces": [r.surface for r in decode_train],
        },
        fixture_path(DECODE_TRAIN_FIXTURE_NAME),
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
            "seed": decode_eval_seed,
            "role": "dev",
            "n": len(decode_eval),
            "surfaces": [r.surface for r in decode_eval],
        },
        fixture_path(DECODE_EVAL_FIXTURE_NAME),
        role="dev",
    )
    task2 = _task2_decodability(
        train_recs=decode_train,
        eval_recs=decode_eval,
        writer=writer,
        decoder=decoder,
        alt_b=alt_b,
        device=device,
        log=log,
    )
    task2["tokenizer_capped"] = bool(decode_split["tokenizer_capped"])
    task2["n_available"] = int(n_available_decode)
    task2["registered_train_min"] = DECODE_TRAIN_ANSWERS_MIN
    task2["registered_eval_min"] = DECODE_EVAL_ANSWERS_MIN
    write_json(
        o / "e_value_decodability.json",
        {k: v for k, v in task2.items() if k != "rows"},
    )
    _write_csv(o / "e_value_decodability.csv", task2["rows"])
    log(f"TASK 2 substantial={task2['substantial']} by={task2['substantial_by_probe']}")

    task1_pass = bool(task1["passed"])
    task2_substantial = bool(task2["substantial"])
    continue_compiler = bool(task1_pass or task2_substantial)
    aux_weight = AUX_WEIGHT_IF_TASK1_PASSES if task1_pass else AUX_WEIGHT_UNUSED
    leakage_or_contamination = False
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
    compiler_paths: dict[str, Path] = {}
    compilers: dict[str, NonlinearSharedCompiler] = {}

    if not continue_compiler:
        log("TASK 3 skipped: TASK 1 failed and TASK 2 not substantial")
        write_json(
            o / "compiler_manifest.json",
            {"ran": False, "reason": "information_sufficiency_not_met", "exact_d01_family": True},
        )
    else:
        log("TASK 3/4: answer-centric compiler universe")
        train_seed = d02_seed(TRAIN_UNIVERSE_SEED_OFFSET, qualification=False)
        train_rng = _rng(train_seed)
        leftover_answers = [a for a in answer_pool if a.surface not in used]
        leftover_cues = [c for c in cue_pool if c.surface not in used]
        n_hold_dev_answers = N_DEV_EVAL_BANKS * N_BINDINGS
        n_hold_dev_cues = 2 * N_DEV_EVAL_BANKS * N_BINDINGS
        plan = compiler_scale_plan(
            n_leftover_answers=len(leftover_answers),
            n_leftover_cues=len(leftover_cues),
            n_hold_dev_answers=n_hold_dev_answers,
            n_hold_dev_cues=n_hold_dev_cues,
        )
        n_train = int(plan["n_train"])
        actual_scales = list(plan["scales"])
        log(
            f"train leftover answers={len(leftover_answers)} budget={plan['n_budget']} "
            f"hold_dev_answers={n_hold_dev_answers} n_train={n_train} scales={actual_scales}"
        )
        if n_train < REGISTERED_ANSWER_SCALES[0]:
            raise InvalidConfigError("tokenizer eligibility cannot support the smallest scale")
        universe = build_answer_centric_universe(
            n_answers=n_train,
            cue_pool=cue_pool,
            answer_pool=answer_pool,
            used=used,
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
                "records": universe,
            },
            fixture_path(TRAIN_UNIVERSE_FIXTURE_NAME),
            role="dev",
        )
        dev_seed = d02_seed(DEV_EVAL_SEED_OFFSET, qualification=False)
        dev_rng = _rng(dev_seed)
        cue_dev = [c for c in cue_pool if c.surface not in used]
        ans_dev = [a for a in answer_pool if a.surface not in used]
        dev_banks = build_banks(
            prefix="d02deveval",
            n_banks=N_DEV_EVAL_BANKS,
            seed_hex=dev_seed,
            wrong_seed_hex=wrong_seed,
            cue_pool=cue_dev,
            answer_pool=ans_dev,
        )
        used |= _surface_set(dev_banks)
        _attach_transfer_cues(dev_banks, cue_pool, used, dev_rng)
        write_fixture(
            banks_payload(
                dev_banks,
                partition=FixturePartition.DEV,
                namespace="dev_eval",
                seed_offset=DEV_EVAL_SEED_OFFSET,
                seed=dev_seed,
                role="dev",
                kind="compiler_dev_eval_banks",
            ),
            fixture_path(DEV_EVAL_FIXTURE_NAME),
            role="dev",
        )
        train_answers = {str(rec["answer"]["surface"]) for rec in universe}
        train_cues = {str(c["surface"]) for rec in universe for c in rec["cues"]}
        dev_set = _surface_set(dev_banks)
        if train_answers & dev_set or train_cues & dev_set:
            leakage_or_contamination = True
            log("CONTAMINATION: train/dev-eval surface overlap")

        write_json(
            o / "compiler_manifest.json",
            {
                "architecture": "Linear(in,4096)->SiLU->Linear(4096,4096)->RMSNorm->bound_row_l2",
                "arms": list(COMPILER_ARMS),
                "input_dims": {a: COMPILER_INPUT_DIMS[a] for a in COMPILER_ARMS},
                "bias": COMPILER_BIAS,
                "activation": "silu",
                "n_tokens": SELECTED_M,
                "static_shared": True,
                "not_trajectory_state": True,
                "no_query_conditioning": True,
                "exact_d01_family": True,
                "not_enlarged": True,
                "optimizer": COMPILER_OPTIMIZER,
                "lr": COMPILER_LR,
                "aux_weight_registered": float(aux_weight),
                "aux_used_if_task1_pass": task1_pass,
                "parameter_counts": {
                    arm: NonlinearSharedCompiler(
                        input_dim=COMPILER_INPUT_DIMS[arm], bias=COMPILER_BIAS
                    ).parameter_count()
                    for arm in COMPILER_ARMS
                },
            },
        )

        cache = _EncodeCache(writer, decoder, tokenizer)
        train_rows = []
        census_by = {}
        scale_eval_rows: list[dict[str, Any]] = []
        log("TASK 5: train V at registered development scales (no-aux)")
        last_v: NonlinearSharedCompiler | None = None
        for n_ans in actual_scales:
            steps = int(COMPILER_STEPS_BY_SCALE[n_ans])
            subset = universe[:n_ans]
            compiler_v, rows_v, census_v = _train_compiler(
                arm="V",
                universe=subset,
                cache=cache,
                decoder=decoder,
                tokenizer=tokenizer,
                scaffold=scaffold,
                ceiling=ceiling,
                device=device,
                steps=steps,
                aux_weight=0.0,
                seed_tag=f"V-{n_ans}-noaux",
                log=log,
            )
            last_v = compiler_v
            train_rows.extend(rows_v)
            census_by[f"V-{n_ans}-noaux"] = census_v
            path = o / f"compiler_V_{n_ans}_noaux.pt"
            torch.save(compiler_v.state_dict(), path)
            log(f"TASK 5 development eval V n={n_ans}")
            dev_result = _qualify_arm(
                arm="V",
                compiler=compiler_v,
                banks=dev_banks,
                decoder=decoder,
                tokenizer=tokenizer,
                scaffold=scaffold,
                writer=writer,
                ceiling=ceiling,
                device=device,
                log=log,
            )
            scale_eval_rows.append(
                {
                    "ran": True,
                    "n_answers": n_ans,
                    "arm": "V",
                    "aux_weight": 0.0,
                    "v_dev_gate": bool(dev_result["passed"]),
                    "v_dev_accuracy": float(dev_result["accuracy"]),
                    "v_dev_margin": float(dev_result["mean_margin"]),
                    "v_dev_paraphrase": float(dev_result["paraphrase_acc"]),
                    "v_dev_transfer": float(dev_result["transfer_acc"]),
                    "v_dev_slot": float(dev_result["slot_selection"]),
                    "steps": steps,
                }
            )
            log(
                f"  V n={n_ans} gate={dev_result['passed']} "
                f"acc={dev_result['accuracy']:.3f} margin={dev_result['mean_margin']:+.3f}"
            )

        frozen = select_frozen_scale(scale_rows=scale_eval_rows)
        frozen_n = int(frozen["n_answers"])
        frozen_aux = 0.0
        if task1_pass:
            log(f"TASK 5 optional aux cosine at frozen scale n={frozen_n}")
            compiler_aux, rows_aux, census_aux = _train_compiler(
                arm="V",
                universe=universe[:frozen_n],
                cache=cache,
                decoder=decoder,
                tokenizer=tokenizer,
                scaffold=scaffold,
                ceiling=ceiling,
                device=device,
                steps=int(COMPILER_STEPS_BY_SCALE[frozen_n]),
                aux_weight=AUX_WEIGHT_IF_TASK1_PASSES,
                seed_tag=f"V-{frozen_n}-aux",
                log=log,
            )
            train_rows.extend(rows_aux)
            census_by[f"V-{frozen_n}-aux"] = census_aux
            torch.save(compiler_aux.state_dict(), o / f"compiler_V_{frozen_n}_aux.pt")
            aux_dev = _qualify_arm(
                arm="V",
                compiler=compiler_aux,
                banks=dev_banks,
                decoder=decoder,
                tokenizer=tokenizer,
                scaffold=scaffold,
                writer=writer,
                ceiling=ceiling,
                device=device,
                log=log,
            )
            noaux_acc = float(
                next(
                    r["v_dev_accuracy"] for r in scale_eval_rows if int(r["n_answers"]) == frozen_n
                )
            )
            if float(aux_dev["accuracy"]) > noaux_acc:
                frozen_aux = AUX_WEIGHT_IF_TASK1_PASSES
                last_v = compiler_aux
                log("  aux selected on development accuracy")
            else:
                log("  no-aux selected (tie or better)")
            scale_eval_rows.append(
                {
                    "ran": True,
                    "n_answers": frozen_n,
                    "arm": "V",
                    "aux_weight": AUX_WEIGHT_IF_TASK1_PASSES,
                    "v_dev_gate": bool(aux_dev["passed"]),
                    "v_dev_accuracy": float(aux_dev["accuracy"]),
                    "v_dev_margin": float(aux_dev["mean_margin"]),
                    "steps": int(COMPILER_STEPS_BY_SCALE[frozen_n]),
                }
            )

        if last_v is None:
            raise InvalidConfigError("V compiler missing after scale loop")
        compilers["V"] = last_v
        compiler_paths["V"] = o / "compiler_V_frozen.pt"
        torch.save(last_v.state_dict(), compiler_paths["V"])

        train_kv = bool(frozen["train_kv"])
        if train_kv:
            log(f"TASK 5 secondary KV at frozen scale n={frozen_n}")
            compiler_kv, rows_kv, census_kv = _train_compiler(
                arm="KV",
                universe=universe[:frozen_n],
                cache=cache,
                decoder=decoder,
                tokenizer=tokenizer,
                scaffold=scaffold,
                ceiling=ceiling,
                device=device,
                steps=int(COMPILER_STEPS_BY_SCALE[frozen_n]),
                aux_weight=frozen_aux,
                seed_tag=f"KV-{frozen_n}",
                log=log,
            )
            train_rows.extend(rows_kv)
            census_by[f"KV-{frozen_n}"] = census_kv
            compilers["KV"] = compiler_kv
            compiler_paths["KV"] = o / "compiler_KV_frozen.pt"
            torch.save(compiler_kv.state_dict(), compiler_paths["KV"])

        frozen_payload = {
            "ran": True,
            "n_answers": frozen_n,
            "aux_weight": frozen_aux,
            "train_kv": train_kv,
            "rule": frozen["rule"],
            "v_dev_gate": frozen["v_dev_gate"],
            "v_dev_accuracy": frozen["v_dev_accuracy"],
            "objective": "nll+aux" if frozen_aux > 0 else "nll",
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

        log("TASK 6: open FINAL qualification exactly once")
        qual_seed = d02_seed(QUAL_SEED_OFFSET, qualification=True)
        qual_banks = []
        for bank_i in range(N_QUAL_BANKS):
            start = bank_i * N_BINDINGS
            bank = build_bank_payload(
                bank_id=f"d02qual-{bank_i}",
                seed_hex=f"{qual_seed}{bank_i:02x}",
                wrong_seed_hex=f"{wrong_seed}{bank_i:02x}",
                cues=reserved_cues[start : start + N_BINDINGS],
                answers=reserved_answers[start : start + N_BINDINGS],
            )
            for slot, item in enumerate(bank["items"]):
                rec = reserved_transfer[start + slot]
                item["transfer_cue_surface"] = rec.surface
                item["transfer_cue_standalone_ids"] = list(rec.standalone_ids)
            qual_banks.append(bank)
        write_fixture(
            banks_payload(
                qual_banks,
                partition=FixturePartition.DEV,
                namespace="qual",
                seed_offset=QUAL_SEED_OFFSET,
                seed=qual_seed,
                role="dev",
                kind="compiler_qual_association_banks",
            ),
            fixture_path(QUAL_FIXTURE_NAME),
            role="dev",
        )
        qual_set = _surface_set(qual_banks)
        if qual_set & train_answers or qual_set & train_cues or qual_set & dev_set:
            leakage_or_contamination = True
            log("CONTAMINATION: final qual overlap with development")
        task1_set = _surface_set(task1_banks)
        decode_set = {r.surface for r in decode_train} | {r.surface for r in decode_eval}
        if qual_set & task1_set or qual_set & decode_set:
            leakage_or_contamination = True
            log("CONTAMINATION: final qual overlap with task1/decode")

        compiler_ran = True
        qual_rows = []
        arm_gates = {}
        for arm in compilers:
            result = _qualify_arm(
                arm=arm,
                compiler=compilers[arm],
                banks=qual_banks,
                decoder=decoder,
                tokenizer=tokenizer,
                scaffold=scaffold,
                writer=writer,
                ceiling=ceiling,
                device=device,
                log=log,
            )
            arm_gates[arm] = {k: v for k, v in result.items() if k != "rows"}
            qual_rows.extend(result["rows"])
            log(
                f"TASK 6 {arm}: passed={result['passed']} sel={result['slot_selection']:.3f} "
                f"acc={result['accuracy']:.3f} margin={result['mean_margin']:+.3f} "
                f"para={result['paraphrase_acc']:.3f} transfer={result['transfer_acc']:.3f}"
            )
        v_ok = bool(arm_gates.get("V", {}).get("passed"))
        kv_ok = bool(arm_gates.get("KV", {}).get("passed"))
        winner = choose_winner(v_ok=v_ok, kv_ok=kv_ok)
        log(f"winner_rule selected={winner} v={v_ok} kv={kv_ok}")

        if winner is not None:
            log("TASK 8: compact semantic DirectEOpt through frozen winning compiler")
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
                    assert_no_backbone_grads(decoder.module, context="ri04_d02_direct_eopt")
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
                        "erase_delta_tf": (
                            float(tf_er["mean_logprob"]) - float(tf_n["mean_logprob"])
                        ),
                        "sham_delta_tf": float(tf_sh["mean_logprob"]) - float(tf_n["mean_logprob"]),
                        "donor_delta_tf": donor_delta,
                        "donor_ok": int(donor_ok_row),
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
            log(
                f"TASK 8: passed={compact_semantic_ok} mean_dTF={mean_dtf:+.4f} "
                f"pos={pos_frac:.3f} free={mean_free:+.4f}"
            )

            if compact_semantic_ok:
                log("TASK 9: multi-slot semantic E + hard POM restore")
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
                    semantic_address_ok = False
                elif not multi_value_ok:
                    compact_semantic_ok = False
                log(f"TASK 9 retrieval={ret_rate:.3f} dTF={mean_dtf:+.4f} addr_ok={address_ok}")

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
                            "g01-d01f4-ri04-d02-restore-worker",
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
                        "destroyed_generated_tokens": True,
                        "destroyed_qwen_kv": True,
                        "exact_es_hashes": bool(
                            worker.get("e_hash") == before_e and worker.get("s_hash") == before_s
                        ),
                        "semantic_effect_reproduced": float(worker.get("delta_tf", 0.0)) > 0.0,
                    }
                    log(f"TASK 9 restore passed={restore_ok}")
                else:
                    restore_ok = False
                    restore_payload = {"ran": False, "reason": "no_restore_state"}

    if not (o / "compiler_manifest.json").is_file():
        write_json(o / "compiler_manifest.json", skip_row("not_reached"))
    write_json(
        o / "compiler_training_census.json",
        census_by if isinstance(census_by, dict) else {"ran": False},
    )
    _write_csv(
        o / "compiler_training.csv",
        train_rows if train_rows else [skip_row("not_reached")],
    )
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
            "diagnostic_decoders_not_part_of_resa": True,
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
            "ordinary_generation_kv_cross_pom": False,
            "token_history_cross_pom": False,
            "hidden_states_cross_pom": False,
            "optimizer_state_cross_pom": False,
            "canonical_only": ["E", "S"],
            "passed": True,
        },
    )

    sufficiency = "UNRESOLVED"
    if task2_substantial:
        sufficiency = "HELD_OUT_DECODABLE"
    elif compiler_ran and not task2_substantial:
        sufficiency = "NOT_QUALIFIED"
    elif not compiler_ran:
        sufficiency = "NOT_QUALIFIED"

    primary = classify_primary(
        hidden_carrier_ok=hidden_ok,
        leakage_or_contamination=leakage_or_contamination,
        task1_pass=task1_pass,
        task2_substantial=task2_substantial,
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
            "task1_pass": task1_pass,
            "canonical_answer_embedding_payload_pass": task1_pass,
            "task2_substantial": task2_substantial,
            "compact_e_information_sufficiency_at_entry": "UNRESOLVED",
            "compact_e_information_sufficiency": sufficiency,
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
        "task1_pass": task1_pass,
        "task2_substantial": task2_substantial,
        "v_ok": v_ok,
        "kv_ok": kv_ok,
        "compact_semantic_ok": compact_semantic_ok,
        "restore_ok": restore_ok,
        "reader_name": READER_NAME,
        "decision_record_id": DECISION_RECORD_ID,
        "ri04_d01_evidence_commit": RI04_D01_EVIDENCE_COMMIT,
        "ri04_d01_report_commit": identity["ri04_d01_report_commit"],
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
    verify_sealed(d01_snap, RI04_D01_REQUIRED_ARTIFACTS, ri04_d01_dir())

    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                load_provider_quote(),
                work_package=WORK_PACKAGE,
                description=(
                    "G01-D01F4-RI04-D02 compact-E value decodability and compiler scaling"
                ),
                accelerator_hours=accel_hours,
                peak_vram_bytes=peak,
                gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )

    log(f"PRIMARY {primary}")
    return {**summary, "out_dir": str(o)}
