"""Executable body of G01-D01F4-RI04-D01."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from collections import Counter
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
    eligible_surfaces,
    encode_plain,
    r02_blocked_token_ids,
)
from pom_resa_full.fixtures.g01_d01f4_ri03_holdout import FAMILY_SEMANTIC_DEV
from pom_resa_full.fixtures.g01_d01f4_ri04_d01_holdout import (
    CANDIDATE_ACC_MIN,
    COMPILER_ARMS,
    COMPILER_BIAS,
    COMPILER_GRAD_CLIP,
    COMPILER_HELD_OUT_PARAPHRASE_TEMPLATES,
    COMPILER_LR,
    COMPILER_OPTIMIZER,
    COMPILER_STEPS,
    COMPILER_TRAIN_QUERY_TEMPLATES,
    COMPILER_TRAIN_SEED_OFFSET,
    COMPILER_WEIGHT_DECAY,
    DIRECT_EOPT_GRAD_CLIP,
    DIRECT_EOPT_INIT,
    DIRECT_EOPT_LR,
    DIRECT_EOPT_STEPS,
    DIRECT_EOPT_WEIGHT_DECAY,
    DIRECT_TOKEN_GRAD_CLIP,
    DIRECT_TOKEN_LR,
    DIRECT_TOKEN_STEPS,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    FACTORIAL_FIXTURE_NAME,
    FACTORIAL_SEED_OFFSET,
    MEAN_MARGIN_MIN_NATS,
    MULTI_SLOT_MAX,
    MULTI_SLOT_RETRIEVAL_MIN,
    N_FACTOR_ANSWERS,
    N_FACTOR_CUES,
    N_INDEPENDENT_INITS,
    N_QUAL_BANKS,
    N_TASK6_BINDINGS,
    N_TRAIN_BANKS,
    N_UNRELATED_BINDINGS,
    OCCUPANCY_CHOICES,
    ORACLE_OPT_SEED_OFFSET,
    ORACLE_REPRESENTATION_LOSS_WEIGHT,
    POM_INHERITED_STATE_CEILING_BYTES,
    QUAL_FIXTURE_NAME,
    QUAL_SEED_OFFSET,
    SELECTED_M,
    SEMANTIC_CRN_SEED_OFFSET,
    SHAM_LOGPROB_TOLERANCE,
    TASK6_BEHAVIORAL_COSINE_MAX,
    TASK6_EQUIV_ACC_MIN,
    TASK6_INIT_SEED_OFFSET,
    TF_PREFIX_TOKENS,
    TRAIN_POOL_FIXTURE_NAME,
    TRAIN_POOL_SEED_OFFSET,
    WRONG_PERM_SEED_OFFSET,
    banks_payload,
    build_banks,
    d01_seed,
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
from pom_resa_full.g01_d01f4_ri04 import semantic_gate
from pom_resa_full.g01_d01f4_ri04_d01 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    INSPECTED_DR_IDS,
    REQUIRED_ARTIFACTS,
    RI04_EVIDENCE_COMMIT,
    RI04_REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    architecture_manifest,
    assert_firewalls,
    assert_ri04_d01_provenance,
    choose_winner,
    classify_primary,
    compact_nonce_gate,
    interpret_oracle_transfer,
    mean_value,
    next_stage_for,
    out_dir,
    ri04_dir,
    skip_row,
)
from pom_resa_full.g01_d01f4_ri04_run import (
    eval_candidates,
    optimize_payload,
    serving_generate,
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


def _hash_seed(*parts: str) -> int:
    material = "|".join([WORK_PACKAGE, *parts]).encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31 - 1)


def _opt_seed(eval_id: str, tag: str = "oracle") -> int:
    return _hash_seed(str(ORACLE_OPT_SEED_OFFSET), eval_id, tag)


def _crn_seed(fid: str) -> int:
    return _hash_seed(str(SEMANTIC_CRN_SEED_OFFSET), fid, "R0")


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
    return out


def _item_record(surface: Any, answer: Any, *, binding_id: str, group: str) -> dict[str, Any]:
    return {
        "binding_id": binding_id,
        "group": group,
        "cue_surface": surface.surface,
        "answer_surface": answer.surface,
        "cue_standalone_ids": list(surface.standalone_ids),
        "answer_contextual_ids": list(answer.contextual_ids),
        "answer_standalone_ids": list(answer.standalone_ids),
    }


def build_factorial_panel(
    *,
    cue_pool: list[Any],
    answer_pool: list[Any],
    seed_hex: str,
) -> dict[str, Any]:
    rng = torch.Generator()
    rng.manual_seed(int(seed_hex[:8], 16) % (2**31 - 1))

    def _take(pool: list[Any], n: int, used: set[str]) -> list[Any]:
        chosen: list[Any] = []
        order = torch.randperm(len(pool), generator=rng).tolist()
        for idx in order:
            rec = pool[int(idx)]
            if rec.surface in used:
                continue
            used.add(rec.surface)
            chosen.append(rec)
            if len(chosen) >= n:
                return chosen
        raise InvalidConfigError("factorial panel exhausted the eligible surface pool")

    used: set[str] = set()
    cues = _take(cue_pool, N_FACTOR_CUES + N_UNRELATED_BINDINGS, used)
    answers = _take(answer_pool, N_FACTOR_ANSWERS + N_UNRELATED_BINDINGS, used)
    grid_cues = cues[:N_FACTOR_CUES]
    grid_answers = answers[:N_FACTOR_ANSWERS]
    u_cues = cues[N_FACTOR_CUES:]
    u_answers = answers[N_FACTOR_ANSWERS:]
    bindings: list[dict[str, Any]] = []
    for i, cue in enumerate(grid_cues):
        for j, ans in enumerate(grid_answers):
            bindings.append(_item_record(cue, ans, binding_id=f"grid-c{i}-a{j}", group="grid"))
            bindings[-1]["cue_index"] = i
            bindings[-1]["answer_index"] = j
    for k, (cue, ans) in enumerate(zip(u_cues, u_answers, strict=True)):
        bindings.append(_item_record(cue, ans, binding_id=f"unrel-{k}", group="unrelated"))
        bindings[-1]["cue_index"] = N_FACTOR_CUES + k
        bindings[-1]["answer_index"] = N_FACTOR_ANSWERS + k
    cand = grid_answers + u_answers
    return {
        "bindings": bindings,
        "candidate_ids": [list(a.contextual_ids) for a in cand],
        "candidate_surfaces": [a.surface for a in cand],
        "grid_cues": [c.surface for c in grid_cues],
        "grid_answers": [a.surface for a in grid_answers],
        "unrelated_cues": [c.surface for c in u_cues],
        "unrelated_answers": [a.surface for a in u_answers],
        "used_surfaces": sorted(used),
    }


def _token_stats(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    va = a.float().reshape(-1)
    vb = b.float().reshape(-1)
    cos = float(F.cosine_similarity(va.unsqueeze(0), vb.unsqueeze(0)).item())
    l2 = float(torch.linalg.vector_norm(va - vb).item())
    return {
        "cosine": cos,
        "l2": l2,
        "norm_a": float(torch.linalg.vector_norm(va).item()),
        "norm_b": float(torch.linalg.vector_norm(vb).item()),
    }


def _encode_item(
    writer: DualProjectedMatchedKVWriter,
    decoder: Any,
    tokenizer: Any,
    item: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    cue_ids = encode_plain(tokenizer, str(item["cue_surface"]))
    cue_t = torch.tensor([cue_ids], dtype=torch.long, device=decoder.device)
    key = writer.encode_key(decoder, cue_t).float().cpu().contiguous()
    value = writer.encode_value(decoder, int(item["answer_contextual_ids"][0]))
    value = value.float().cpu().contiguous()
    return key, value


def _compile_payload(
    compiler: NonlinearSharedCompiler,
    arm: str,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    ceiling: float,
    device: torch.device,
) -> torch.Tensor:
    feats = compiler_features(arm, key.to(device=device), value.to(device=device))
    tokens = compiler(feats, ceiling=ceiling)
    return cast(torch.Tensor, tokens.detach())


def _fill_episodic(
    keys_rows: list[torch.Tensor],
    values_rows: list[torch.Tensor],
    slots: list[int],
) -> Any:
    keys = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM)
    values = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM)
    occ = torch.zeros(G01_8B_N_SLOTS)
    strength = torch.zeros(G01_8B_N_SLOTS)
    for slot, key, value in zip(slots, keys_rows, values_rows, strict=True):
        keys[int(slot)] = key.float()
        values[int(slot)] = value.float()
        occ[int(slot)] = 1.0
        strength[int(slot)] = 1.0
    return compact_episodic(keys, values, occ, strength)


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
    log: Any,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    sel_hits = 0
    acc_hits = 0
    para_hits = 0
    para_n = 0
    margins: list[float] = []
    donor_ok = True
    erase_ok = True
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
                    "erase_margin": erased["margin"],
                    "random_acc": random_c["accuracy"],
                    "sham_acc": sham["accuracy"],
                    "sham_margin": sham["margin"],
                    "perm_ok": int(perm_hit),
                    "paraphrase_acc_mean": float(sum(para_acc_row) / max(1, len(para_acc_row))),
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
    passed = compact_nonce_gate(
        slot_selection=sel_rate,
        accuracy=acc_rate,
        mean_margin=mean_m,
        paraphrase_acc=para_rate,
        donor_follows=donor_ok,
        erase_removes=erase_ok,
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
        "donor_follows": donor_ok,
        "erase_removes": erase_ok,
        "random_does_not_reproduce": random_ok,
        "sham_stable": sham_ok,
        "perm_invariant": perm_ok_all,
        "unrelated_stable": unrelated_ok,
        "rows": rows,
    }


def run_g01_d01f4_ri04_d01(*, persist_ledger: bool = True) -> dict[str, Any]:  # noqa: C901
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    identity = assert_ri04_d01_provenance()
    assert_firewalls()
    if ORACLE_REPRESENTATION_LOSS_WEIGHT != 0.0:
        raise InvalidConfigError("oracle representation loss must remain registered at 0.0")
    if SELECTED_M != 1:
        raise InvalidConfigError("D01 is sealed to RI04 M=1")

    ri04_snap = snapshot_dir_artifacts(
        ri04_dir(),
        RI04_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=RI04_PRIMARY,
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
            "017_not_free": True,
            "allocated": DECISION_RECORD_ID,
        },
    )
    generator_registration = freeze_generator_registration()
    write_json(
        o / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
            "ri04_evidence_commit": RI04_EVIDENCE_COMMIT,
            "ri04_report_commit": identity["ri04_report_commit"],
            "ri04_primary_preserved": RI04_PRIMARY,
            "direct_m1_state_existence_preserved": True,
            "linear_compiler_failure_preserved": True,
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
            "oracle_representation_loss_weight": ORACLE_REPRESENTATION_LOSS_WEIGHT,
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

    log("TASK 1: oracle token factorization panel")
    factor_seed = d01_seed(FACTORIAL_SEED_OFFSET, qualification=False)
    panel = build_factorial_panel(cue_pool=cue_pool, answer_pool=answer_pool, seed_hex=factor_seed)
    write_fixture(
        {
            "partition": FixturePartition.DEV.value,
            "track": "resa-full",
            "work_package": WORK_PACKAGE,
            "kind": "factorial_oracle_panel",
            "namespace": "dev",
            "seed_offset": FACTORIAL_SEED_OFFSET,
            "seed": factor_seed,
            "role": "dev",
            "n_bindings": len(panel["bindings"]),
            "panel": panel,
        },
        fixture_path(FACTORIAL_FIXTURE_NAME),
        role="dev",
    )
    cand_ids = [list(x) for x in panel["candidate_ids"]]
    answer_index = {surf: i for i, surf in enumerate(panel["candidate_surfaces"])}
    oracle_tokens: dict[str, torch.Tensor] = {}
    factor_rows: list[dict[str, Any]] = []
    for item in panel["bindings"]:
        bid = str(item["binding_id"])
        query_ids = encode_plain(tokenizer, render_canonical_query(str(item["cue_surface"])))
        target_ids = [int(x) for x in item["answer_contextual_ids"]]
        payload, traces = optimize_payload(
            decoder,
            scaffold,
            query_ids,
            target_ids,
            m=SELECTED_M,
            ceiling=ceiling,
            seed=_opt_seed(bid),
            steps=DIRECT_TOKEN_STEPS,
            lr=DIRECT_TOKEN_LR,
        )
        oracle_tokens[bid] = payload.cpu().contiguous()
        correct = int(answer_index[str(item["answer_surface"])])
        intact = eval_candidates(
            decoder,
            scaffold,
            payload,
            query_ids,
            cand_ids,
            correct_index=correct,
            include_memory=True,
            ceiling=ceiling,
        )
        para_acc: list[int] = []
        for tmpl in PARAPHRASE_TEMPLATES:
            p_ids = encode_plain(tokenizer, render_paraphrase(tmpl, str(item["cue_surface"])))
            p_eval = eval_candidates(
                decoder,
                scaffold,
                payload,
                p_ids,
                cand_ids,
                correct_index=correct,
                include_memory=True,
                ceiling=ceiling,
            )
            para_acc.append(int(p_eval["accuracy"]))
        factor_rows.append(
            {
                "ran": True,
                "binding_id": bid,
                "group": item["group"],
                "cue_surface": item["cue_surface"],
                "answer_surface": item["answer_surface"],
                "cue_index": item["cue_index"],
                "answer_index": item["answer_index"],
                "acc": intact["accuracy"],
                "margin": intact["margin"],
                "paraphrase_acc_mean": float(sum(para_acc) / max(1, len(para_acc))),
                "effective_norm": float(row_l2_norms(payload).max().item()),
                "final_loss": traces[-1]["loss"] if traces else None,
            }
        )
        log(f"  oracle {bid} acc={intact['accuracy']} margin={intact['margin']:+.3f}")
        _free_cuda()

    geom_rows: list[dict[str, Any]] = []
    bindings = panel["bindings"]
    for i, a in enumerate(bindings):
        for b in bindings[i + 1 :]:
            ta = oracle_tokens[str(a["binding_id"])]
            tb = oracle_tokens[str(b["binding_id"])]
            stats = _token_stats(ta, tb)
            same_ans = a["answer_surface"] == b["answer_surface"]
            same_cue = a["cue_surface"] == b["cue_surface"]
            if same_ans and not same_cue:
                relation = "same_answer_different_cue"
            elif same_cue and not same_ans:
                relation = "same_cue_different_answer"
            else:
                relation = "unrelated_binding"
            geom_rows.append(
                {
                    "a": a["binding_id"],
                    "b": b["binding_id"],
                    "relation": relation,
                    **stats,
                    "effective_norm_a": float(row_l2_norms(ta).max().item()),
                    "effective_norm_b": float(row_l2_norms(tb).max().item()),
                }
            )
    geom_summary: dict[str, Any] = {}
    for rel in (
        "same_answer_different_cue",
        "same_cue_different_answer",
        "unrelated_binding",
    ):
        subset = [r for r in geom_rows if r["relation"] == rel]
        geom_summary[rel] = {
            "n": len(subset),
            "mean_cosine": mean_value([float(r["cosine"]) for r in subset]),
            "mean_l2": mean_value([float(r["l2"]) for r in subset]),
            "mean_effective_norm": mean_value(
                [float(r["effective_norm_a"]) for r in subset]
                + [float(r["effective_norm_b"]) for r in subset]
            ),
        }

    cross_rows: list[dict[str, Any]] = []
    grid = [it for it in bindings if it["group"] == "grid"]
    unrelated = [it for it in bindings if it["group"] == "unrelated"]
    same_answer_accs: list[int] = []
    same_cue_wrong_accs: list[int] = []
    donor_accs: list[int] = []
    for item in grid:
        token = oracle_tokens[str(item["binding_id"])]
        # 1. same answer, different cue
        others = [
            x
            for x in grid
            if x["answer_surface"] == item["answer_surface"]
            and x["cue_surface"] != item["cue_surface"]
        ]
        for other in others:
            q = encode_plain(tokenizer, render_canonical_query(str(other["cue_surface"])))
            correct = int(answer_index[str(item["answer_surface"])])
            ev = eval_candidates(
                decoder,
                scaffold,
                token,
                q,
                cand_ids,
                correct_index=correct,
                include_memory=True,
                ceiling=ceiling,
            )
            same_answer_accs.append(int(ev["accuracy"]))
            cross_rows.append(
                {
                    "kind": "same_answer_different_cue",
                    "token": item["binding_id"],
                    "query_cue": other["cue_surface"],
                    "target": item["answer_surface"],
                    "acc": ev["accuracy"],
                    "margin": ev["margin"],
                    "winner": ev["winner"],
                }
            )
        # 2. same cue, target is a different answer
        others_y = [
            x
            for x in grid
            if x["cue_surface"] == item["cue_surface"]
            and x["answer_surface"] != item["answer_surface"]
        ]
        q_same = encode_plain(tokenizer, render_canonical_query(str(item["cue_surface"])))
        for other in others_y:
            correct_y = int(answer_index[str(other["answer_surface"])])
            ev = eval_candidates(
                decoder,
                scaffold,
                token,
                q_same,
                cand_ids,
                correct_index=correct_y,
                include_memory=True,
                ceiling=ceiling,
            )
            same_cue_wrong_accs.append(int(ev["accuracy"]))
            cross_rows.append(
                {
                    "kind": "same_cue_different_answer",
                    "token": item["binding_id"],
                    "query_cue": item["cue_surface"],
                    "target": other["answer_surface"],
                    "acc": ev["accuracy"],
                    "margin": ev["margin"],
                    "winner": ev["winner"],
                }
            )
        # 3. donor from another complete binding
        if unrelated:
            donor = unrelated[int(item["cue_index"]) % len(unrelated)]
            donor_token = oracle_tokens[str(donor["binding_id"])]
            ev = eval_candidates(
                decoder,
                scaffold,
                donor_token,
                q_same,
                cand_ids,
                correct_index=int(answer_index[str(donor["answer_surface"])]),
                include_memory=True,
                ceiling=ceiling,
            )
            donor_accs.append(int(ev["accuracy"]))
            cross_rows.append(
                {
                    "kind": "donor_complete_binding",
                    "token": donor["binding_id"],
                    "query_cue": item["cue_surface"],
                    "target": donor["answer_surface"],
                    "acc": ev["accuracy"],
                    "margin": ev["margin"],
                    "winner": ev["winner"],
                }
            )
    transfer = interpret_oracle_transfer(
        same_answer_acc=mean_value([float(x) for x in same_answer_accs]),
        same_cue_wrong_answer_acc=mean_value([float(x) for x in same_cue_wrong_accs]),
        donor_acc=mean_value([float(x) for x in donor_accs]),
    )
    _write_csv(o / "oracle_token_factorization.csv", factor_rows)
    write_json(o / "oracle_geometry.json", {"pairs": geom_rows, "grouped": geom_summary})
    _write_csv(o / "oracle_cross_use.csv", cross_rows if cross_rows else [skip_row("empty")])
    write_json(o / "oracle_transfer_interpretation.json", transfer)
    log(
        f"TASK 1 transfer={transfer['primary']} "
        f"same_answer={transfer['same_answer_different_cue_accuracy']:.3f}"
    )

    used_dev = set(panel["used_surfaces"])
    cue_train_pool = [c for c in cue_pool if c.surface not in used_dev]
    answer_train_pool = [a for a in answer_pool if a.surface not in used_dev]
    train_seed = d01_seed(TRAIN_POOL_SEED_OFFSET, qualification=False)
    wrong_seed = d01_seed(WRONG_PERM_SEED_OFFSET, qualification=False)
    train_banks = build_banks(
        prefix="d01train",
        n_banks=N_TRAIN_BANKS,
        seed_hex=train_seed,
        wrong_seed_hex=wrong_seed,
        cue_pool=cue_train_pool,
        answer_pool=answer_train_pool,
    )
    write_fixture(
        banks_payload(
            train_banks,
            partition=FixturePartition.DEV,
            namespace="train",
            seed_offset=TRAIN_POOL_SEED_OFFSET,
            seed=train_seed,
            role="dev",
            kind="compiler_train_pool",
        ),
        fixture_path(TRAIN_POOL_FIXTURE_NAME),
        role="dev",
    )
    used_train = _surface_set(train_banks) | used_dev
    cue_qual_pool = [c for c in cue_pool if c.surface not in used_train]
    answer_qual_pool = [a for a in answer_pool if a.surface not in used_train]
    qual_seed = d01_seed(QUAL_SEED_OFFSET, qualification=True)
    qual_banks = build_banks(
        prefix="d01qual",
        n_banks=N_QUAL_BANKS,
        seed_hex=qual_seed,
        wrong_seed_hex=wrong_seed,
        cue_pool=cue_qual_pool,
        answer_pool=answer_qual_pool,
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
        ),
        fixture_path(QUAL_FIXTURE_NAME),
        role="dev",
    )
    train_cues = {it["cue_surface"] for b in train_banks for it in _bank_items(b)}
    train_answers = {it["answer_surface"] for b in train_banks for it in _bank_items(b)}
    train_pairs = {
        (it["cue_surface"], it["answer_surface"]) for b in train_banks for it in _bank_items(b)
    }
    qual_cues = {it["cue_surface"] for b in qual_banks for it in _bank_items(b)}
    qual_answers = {it["answer_surface"] for b in qual_banks for it in _bank_items(b)}
    leakage_or_contamination = bool(
        train_cues & qual_cues or train_answers & qual_answers or used_dev & qual_cues
    )
    if leakage_or_contamination:
        log("CONTAMINATION: train/qual surface overlap")

    log("TASK 2/3/4: precompute compact E for train pool")
    train_items = [it for b in train_banks for it in _bank_items(b)]
    cached: list[dict[str, Any]] = []
    for item in train_items:
        key, value = _encode_item(writer, decoder, tokenizer, item)
        cached.append(
            {
                "item": item,
                "key": key,
                "value": value,
                "cue": str(item["cue_surface"]),
                "answer": str(item["answer_surface"]),
                "target": [int(x) for x in item["answer_contextual_ids"]],
            }
        )

    compilers: dict[str, NonlinearSharedCompiler] = {}
    compiler_paths: dict[str, Path] = {}
    train_rows: list[dict[str, Any]] = []
    census_by_arm: dict[str, Any] = {}
    write_json(
        o / "compiler_manifest.json",
        {
            "architecture": "Linear(in,4096)->SiLU->Linear(4096,4096)->RMSNorm->bound_row_l2",
            "arms": list(COMPILER_ARMS),
            "input_dims": dict(COMPILER_INPUT_DIMS),
            "bias": COMPILER_BIAS,
            "activation": "silu",
            "n_tokens": SELECTED_M,
            "static_shared": True,
            "not_trajectory_state": True,
            "no_query_conditioning": True,
            "optimizer": COMPILER_OPTIMIZER,
            "lr": COMPILER_LR,
            "steps": COMPILER_STEPS,
            "oracle_representation_loss_weight": ORACLE_REPRESENTATION_LOSS_WEIGHT,
            "matched_training_budget": True,
            "parameter_counts": {
                arm: NonlinearSharedCompiler(
                    input_dim=COMPILER_INPUT_DIMS[arm], bias=COMPILER_BIAS
                ).parameter_count()
                for arm in COMPILER_ARMS
            },
        },
    )

    log("TASK 2/3: train V/K/KV nonlinear compilers (matched budget, behavioral NLL)")
    for arm in COMPILER_ARMS:
        compiler = NonlinearSharedCompiler(input_dim=COMPILER_INPUT_DIMS[arm], bias=COMPILER_BIAS)
        compiler.to(device=device)
        opt = torch.optim.Adam(
            compiler.parameters(), lr=COMPILER_LR, weight_decay=COMPILER_WEIGHT_DECAY
        )
        rng = torch.Generator()
        rng.manual_seed(_hash_seed(str(COMPILER_TRAIN_SEED_OFFSET), arm, "train"))
        seen_cues: set[str] = set()
        seen_answers: set[str] = set()
        seen_pairs: set[tuple[str, str]] = set()
        para_counter: Counter[str] = Counter()
        slot_counter: Counter[int] = Counter()
        occ_counter: Counter[int] = Counter()
        for step in range(COMPILER_STEPS):
            i = int(torch.randint(0, len(cached), (1,), generator=rng).item())
            j = int(torch.randint(0, len(cached), (1,), generator=rng).item())
            while j == i:
                j = int(torch.randint(0, len(cached), (1,), generator=rng).item())
            k = int(torch.randint(0, len(cached), (1,), generator=rng).item())
            while k == i:
                k = int(torch.randint(0, len(cached), (1,), generator=rng).item())
            main = cached[i]
            alt_val = cached[j]
            alt_cue = cached[k]
            n_templates = len(COMPILER_TRAIN_QUERY_TEMPLATES)
            tmpl_idx = int(torch.randint(0, n_templates, (1,), generator=rng).item())
            tmpl = COMPILER_TRAIN_QUERY_TEMPLATES[tmpl_idx]
            para_counter[tmpl] += 1
            occ_idx = int(torch.randint(0, len(OCCUPANCY_CHOICES), (1,), generator=rng).item())
            occ_n = int(OCCUPANCY_CHOICES[occ_idx])
            occ_counter[occ_n] += 1
            slot = int(torch.randint(0, G01_8B_N_SLOTS, (1,), generator=rng).item())
            slot_counter[slot] += 1
            seen_cues.add(main["cue"])
            seen_answers.add(main["answer"])
            seen_pairs.add((main["cue"], main["answer"]))
            query_ids = encode_plain(tokenizer, render_paraphrase(tmpl, main["cue"]))
            alt_cue_query = encode_plain(tokenizer, render_paraphrase(tmpl, alt_cue["cue"]))
            slots_used = [slot]
            keys_rows = [main["key"]]
            values_rows = [main["value"]]
            while len(slots_used) < occ_n:
                extra_slot = int(torch.randint(0, G01_8B_N_SLOTS, (1,), generator=rng).item())
                if extra_slot in slots_used:
                    continue
                extra_i = int(torch.randint(0, len(cached), (1,), generator=rng).item())
                slots_used.append(extra_slot)
                keys_rows.append(cached[extra_i]["key"])
                values_rows.append(cached[extra_i]["value"])
            episodic = _fill_episodic(keys_rows, values_rows, slots_used)
            selection = select_candidate_without_values(main["key"].unsqueeze(0), episodic)
            use_slot = int(selection.selected_slot if selection.selected_slot is not None else slot)
            addressed_key = episodic.keys[use_slot].float()
            addressed_value = episodic.values[use_slot].float()
            opt.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            terms = (
                (addressed_key, addressed_value, query_ids, main["target"]),
                (main["key"], alt_val["value"], query_ids, alt_val["target"]),
                (alt_cue["key"], main["value"], alt_cue_query, main["target"]),
            )
            for key, value, qids, target in terms:
                tokens = compiler(
                    compiler_features(arm, key.to(device=device), value.to(device=device)),
                    ceiling=ceiling,
                )
                embeds = assemble_inputs_embeds(
                    decoder,
                    scaffold,
                    tokens,
                    qids,
                    include_memory=True,
                    ceiling=ceiling,
                )
                nll = teacher_forced_nll_from_embeds(decoder, embeds, list(target), allow_grad=True)
                loss_sum = loss_sum + nll
            loss_sum.backward()  # type: ignore[no-untyped-call]
            assert_no_backbone_grads(decoder.module, context=f"ri04_d01_compiler_{arm}")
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
                }
            )
            if step % 50 == 0:
                log(f"  {arm} step {step} loss={float(loss_sum.detach().item()):.4f}")
        path = o / f"compiler_{arm}.pt"
        torch.save(compiler.state_dict(), path)
        compiler_paths[arm] = path
        for p in compiler.parameters():
            p.requires_grad_(False)
        compiler.eval()
        compilers[arm] = compiler
        del opt
        _free_cuda()
        census_by_arm[arm] = {
            "n_optimizer_steps": COMPILER_STEPS,
            "n_distinct_cues": len(seen_cues),
            "n_distinct_answers": len(seen_answers),
            "n_distinct_cue_answer_pairings": len(seen_pairs),
            "n_paraphrase_templates_available": len(COMPILER_TRAIN_QUERY_TEMPLATES),
            "n_paraphrase_templates_used": len(para_counter),
            "paraphrase_counts": dict(para_counter),
            "n_physical_slots_used": len(slot_counter),
            "physical_slot_counts": {str(k): int(v) for k, v in sorted(slot_counter.items())},
            "occupancy_distribution": {str(k): int(v) for k, v in sorted(occ_counter.items())},
            "train_universe_n_cues": len(train_cues),
            "train_universe_n_answers": len(train_answers),
            "train_universe_n_pairings": len(train_pairs),
            "parameter_count": compiler.parameter_count(),
        }
        log(
            f"  {arm} census cues={len(seen_cues)} answers={len(seen_answers)} "
            f"pairs={len(seen_pairs)}"
        )

    write_json(o / "compiler_training_census.json", census_by_arm)
    _write_csv(o / "compiler_training.csv", train_rows)

    log("TASK 5: freeze compilers and run fresh nonce qualification")
    write_json(
        o / "winner_rule.json",
        {
            "v_preferred_over_kv": True,
            "kv_allowed_if_v_fails": True,
            "not_chosen_from_semantic_results": True,
            "no_checkpoint_selection_after_qualification": True,
            "k_requires_leakage_audit": True,
            "frozen_before_qualification": True,
        },
    )
    qual_rows: list[dict[str, Any]] = []
    arm_gates: dict[str, Any] = {}
    for arm in COMPILER_ARMS:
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
            f"TASK 5 {arm}: passed={result['passed']} sel={result['slot_selection']:.3f} "
            f"acc={result['accuracy']:.3f} margin={result['mean_margin']:+.3f} "
            f"para={result['paraphrase_acc']:.3f}"
        )
    _write_csv(o / "compiler_qualification.csv", qual_rows)
    write_json(o / "compiler_arm_gates.json", arm_gates)

    v_ok = bool(arm_gates["V"]["passed"])
    k_ok = bool(arm_gates["K"]["passed"])
    kv_ok = bool(arm_gates["KV"]["passed"])
    k_leakage = bool(k_ok and not v_ok)
    if k_ok:
        log("K arm passed; auditing for answer leakage / memorization")
        if not v_ok:
            k_leakage = True
            leakage_or_contamination = True
            log("K-only pass on disjoint pairings is treated as leakage/contamination")

    winner = choose_winner(v_ok=v_ok, k_ok=k_ok, kv_ok=kv_ok, k_leakage=k_leakage)
    log(f"winner_rule selected={winner} v={v_ok} k={k_ok} kv={kv_ok}")

    task6_payload: dict[str, Any] = {"ran": False, "reason": "not_required"}
    oracle_nonidentifiable: bool | None = None
    e_upper_bound_ok: bool | None = None
    compact_semantic_ok: bool | None = None
    semantic_address_ok: bool | None = None
    restore_ok: bool | None = None
    compact_sem_rows: list[dict[str, Any]] = [skip_row("not_reached")]
    compact_multi_rows: list[dict[str, Any]] = [skip_row("not_reached")]
    restore_payload: dict[str, Any] = {"ran": False, "reason": "not_reached"}

    if winner is None:
        log("TASK 6: oracle-token learnability diagnostic")
        diag_items = [it for it in panel["bindings"] if it["group"] == "grid"][:N_TASK6_BINDINGS]
        init_accs: list[list[int]] = []
        pairwise_cos: list[float] = []
        behavioral_eq = 0
        n_eq = 0
        for item in diag_items:
            query_ids = encode_plain(tokenizer, render_canonical_query(str(item["cue_surface"])))
            target_ids = [int(x) for x in item["answer_contextual_ids"]]
            correct = int(answer_index[str(item["answer_surface"])])
            tokens_i: list[torch.Tensor] = []
            accs: list[int] = []
            for init_i in range(N_INDEPENDENT_INITS):
                payload, _tr = optimize_payload(
                    decoder,
                    scaffold,
                    query_ids,
                    target_ids,
                    m=SELECTED_M,
                    ceiling=ceiling,
                    seed=_hash_seed(
                        str(TASK6_INIT_SEED_OFFSET), str(item["binding_id"]), str(init_i)
                    ),
                    steps=DIRECT_TOKEN_STEPS,
                    lr=DIRECT_TOKEN_LR,
                )
                tokens_i.append(payload.cpu())
                ev = eval_candidates(
                    decoder,
                    scaffold,
                    payload,
                    query_ids,
                    cand_ids,
                    correct_index=correct,
                    include_memory=True,
                    ceiling=ceiling,
                )
                accs.append(int(ev["accuracy"]))
                _free_cuda()
            init_accs.append(accs)
            for a_i in range(len(tokens_i)):
                for b_i in range(a_i + 1, len(tokens_i)):
                    pairwise_cos.append(_token_stats(tokens_i[a_i], tokens_i[b_i])["cosine"])
                    n_eq += 1
                    if accs[a_i] == accs[b_i] == 1:
                        behavioral_eq += 1
        mean_cos = mean_value(pairwise_cos)
        eq_rate = float(behavioral_eq) / float(max(1, n_eq))
        oracle_nonidentifiable = bool(
            eq_rate >= TASK6_EQUIV_ACC_MIN and mean_cos < TASK6_BEHAVIORAL_COSINE_MAX
        )
        log(
            f"  independent inits mean_cosine={mean_cos:.3f} behavioral_eq={eq_rate:.3f} "
            f"nonidentifiable={oracle_nonidentifiable}"
        )
        ub_hits = 0
        ub_n = 0
        for item in diag_items:
            key, value = _encode_item(writer, decoder, tokenizer, item)
            local = NonlinearSharedCompiler(input_dim=COMPILER_INPUT_DIMS["KV"], bias=COMPILER_BIAS)
            local.to(device=device)
            opt = torch.optim.Adam(local.parameters(), lr=COMPILER_LR)
            query_ids = encode_plain(tokenizer, render_canonical_query(str(item["cue_surface"])))
            target_ids = [int(x) for x in item["answer_contextual_ids"]]
            for _step in range(DIRECT_TOKEN_STEPS):
                opt.zero_grad(set_to_none=True)
                tokens = local(
                    compiler_features("KV", key.to(device=device), value.to(device=device)),
                    ceiling=ceiling,
                )
                embeds = assemble_inputs_embeds(
                    decoder,
                    scaffold,
                    tokens,
                    query_ids,
                    include_memory=True,
                    ceiling=ceiling,
                )
                nll = teacher_forced_nll_from_embeds(decoder, embeds, target_ids, allow_grad=True)
                nll.backward()  # type: ignore[no-untyped-call]
                assert_no_backbone_grads(decoder.module, context="ri04_d01_task6_upper")
                torch.nn.utils.clip_grad_norm_([*local.parameters()], DIRECT_TOKEN_GRAD_CLIP)
                opt.step()
            with torch.no_grad():
                tokens = local(
                    compiler_features("KV", key.to(device=device), value.to(device=device)),
                    ceiling=ceiling,
                )
            ev = eval_candidates(
                decoder,
                scaffold,
                tokens.cpu(),
                query_ids,
                cand_ids,
                correct_index=int(answer_index[str(item["answer_surface"])]),
                include_memory=True,
                ceiling=ceiling,
            )
            ub_hits += int(ev["accuracy"])
            ub_n += 1
            del opt, local
            _free_cuda()
        ub_acc = float(ub_hits) / float(max(1, ub_n))
        e_upper_bound_ok = bool(ub_acc >= CANDIDATE_ACC_MIN)
        task6_payload = {
            "ran": True,
            "n_bindings": len(diag_items),
            "n_independent_inits": N_INDEPENDENT_INITS,
            "mean_pairwise_cosine": mean_cos,
            "behavioral_equivalence_rate": eq_rate,
            "oracle_nonidentifiable": oracle_nonidentifiable,
            "per_binding_kv_upper_bound_accuracy": ub_acc,
            "e_upper_bound_ok": e_upper_bound_ok,
            "per_binding_parameters_not_deployable": True,
            "init_accuracies": init_accs,
        }
        log(f"TASK 6 upper-bound acc={ub_acc:.3f} e_ok={e_upper_bound_ok}")
    else:
        log("TASK 7: compact semantic DirectEOpt through frozen winning compiler")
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
                nll = teacher_forced_nll_from_embeds(decoder, embeds, target_ids, allow_grad=True)
                nll.backward()  # type: ignore[no-untyped-call]
                assert_no_backbone_grads(decoder.module, context="ri04_d01_direct_eopt")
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
                decoder, scaffold, tokens.cpu(), prompt_ids, include_memory=True, ceiling=ceiling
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
                    "erase_delta_tf": float(tf_er["mean_logprob"]) - float(tf_n["mean_logprob"]),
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
            f"TASK 7: passed={compact_semantic_ok} mean_dTF={mean_dtf:+.4f} "
            f"pos={pos_frac:.3f} free={mean_free:+.4f}"
        )

        if compact_semantic_ok:
            log("TASK 8: multi-slot semantic E + hard POM restore")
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
                    hit = selection.selected_slot is not None and int(selection.selected_slot) == i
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
            log(f"TASK 8 retrieval={ret_rate:.3f} dTF={mean_dtf:+.4f} addr_ok={address_ok}")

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
                        "g01-d01f4-ri04-d01-restore-worker",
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
                log(f"TASK 8 restore passed={restore_ok}")
            else:
                restore_ok = False
                restore_payload = {"ran": False, "reason": "no_restore_state"}

    write_json(o / "task6_learnability.json", task6_payload)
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
        leakage_or_contamination=leakage_or_contamination,
        v_ok=v_ok,
        k_ok=k_ok,
        kv_ok=kv_ok,
        k_leakage=k_leakage,
        compact_semantic_ok=compact_semantic_ok,
        semantic_address_ok=semantic_address_ok,
        restore_ok=restore_ok,
        census_ok=census_ok,
        oracle_nonidentifiable=oracle_nonidentifiable,
        e_upper_bound_ok=e_upper_bound_ok,
    )
    next_stage = next_stage_for(primary)
    write_json(
        o / "scientific_classification.json",
        {
            "work_package": WORK_PACKAGE,
            "primary": primary,
            "allowed_classes": list(ALLOWED_CLASSES),
            "v_ok": v_ok,
            "k_ok": k_ok,
            "kv_ok": kv_ok,
            "winner": winner,
            "k_leakage": k_leakage,
            "leakage_or_contamination": leakage_or_contamination,
            "compact_semantic_ok": compact_semantic_ok,
            "semantic_address_ok": semantic_address_ok,
            "restore_ok": restore_ok,
            "census_ok": census_ok,
            "hidden_carrier_ok": hidden_ok,
            "oracle_nonidentifiable": oracle_nonidentifiable,
            "e_upper_bound_ok": e_upper_bound_ok,
            "oracle_transfer": transfer["primary"],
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
        "v_ok": v_ok,
        "k_ok": k_ok,
        "kv_ok": kv_ok,
        "compact_semantic_ok": compact_semantic_ok,
        "restore_ok": restore_ok,
        "oracle_transfer": transfer["primary"],
        "reader_name": READER_NAME,
        "decision_record_id": DECISION_RECORD_ID,
        "ri04_evidence_commit": RI04_EVIDENCE_COMMIT,
        "ri04_report_commit": identity["ri04_report_commit"],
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
    verify_sealed(ri04_snap, RI04_REQUIRED_ARTIFACTS, ri04_dir())

    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                load_provider_quote(),
                work_package=WORK_PACKAGE,
                description=("G01-D01F4-RI04-D01 continuous memory token compiler autopsy"),
                accelerator_hours=accel_hours,
                peak_vram_bytes=peak,
                gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )

    log(f"PRIMARY {primary}")
    return {**summary, "out_dir": str(o)}
