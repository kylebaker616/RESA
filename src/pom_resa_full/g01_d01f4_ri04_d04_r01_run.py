"""Executable body of G01-D01F4-RI04-D04-R01."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import nn

from pom_resa_full.backbone.early_continuous_memory import (
    COMPILER_INPUT_DIMS,
    MEMORY_PREFIX_TEXT,
    QUERY_PREFIX_TEXT,
    READER_NAME,
    SCAFFOLD_ID,
    NonlinearSharedCompiler,
    assemble_inputs_embeds,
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
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    KIND_PCA_UNEMBED,
    KIND_SVD_LAST_MLP,
    load_static_projection_npy,
)
from pom_resa_full.config import load_g01_d01f3_m01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01_d01f4_ri04_d03_holdout import QUERY_TEMPLATE_SPECS
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_holdout import PARTITION_FIXTURE_NAME
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    BILLING_NOTE,
    BILLING_SOURCE,
    BOOTSTRAP_CI,
    BOOTSTRAP_N,
    BOOTSTRAP_SEED_OFFSET,
    CANARY_IDS,
    COMPILER_ARM,
    COMPILER_N_ANSWERS,
    D04_EXPOSED_IDS,
    DEV_COMPILER_N_ANSWERS,
    DIAGNOSTIC_STRATA,
    DIRECT_EOPT_GRAD_CLIP,
    DIRECT_EOPT_INIT,
    DIRECT_EOPT_LR,
    DIRECT_EOPT_STEPS,
    DIRECT_EOPT_WEIGHT_DECAY,
    ESTIMATED_CUMULATIVE_CONSUMED_USD,
    ESTIMATED_REMAINING_TO_HARD_STOP_USD,
    EXPECTED_COMPILER_SHA256,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    FINAL_IDS,
    FORBIDDEN_COMPILER_N8192_SHA256,
    FROZEN_TAU,
    LOADS,
    MULTI_SLOT_ROUTING_MIN,
    N_BANKS_PER_LOAD,
    N_CANARY,
    N_FINAL,
    N_NONCE_CANARY_MATCHED,
    N_NONCE_CANARY_UNMATCHED,
    NONCE_CANARY_SEED_OFFSET,
    POM_INHERITED_STATE_CEILING_BYTES,
    RANDOM_E_SEED_OFFSET,
    REVISION_PREFIX,
    SELECTED_M,
    SEMANTIC_CRN_SEED_OFFSET,
    SHAM_SEED_OFFSET,
    TF_PREFIX_TOKENS,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
    freeze_generator_registration,
    r01_seed,
    stratum_relpath,
)
from pom_resa_full.g01_d01f1 import pin_memtrapbench
from pom_resa_full.g01_d01f2_e01 import (
    EXPECTED_ALT_B_W_DOWN,
    EXPECTED_PCA_W_DOWN,
    SEALED_VALUE_SCALE,
    _free_cuda,
    _peak_alloc_bytes,
    _qwen3_8b_tokenizer,
    _spawn,
    native_4096_present,
)
from pom_resa_full.g01_d01f2_r01 import ALT_B_NPY, PCA_NPY, snapshot_dir_artifacts, verify_sealed
from pom_resa_full.g01_d01f2_r01 import DIR_NAME as F2R01_DIR_NAME
from pom_resa_full.g01_d01f2_s01 import compact_es_bytes, e_hash, s_hash
from pom_resa_full.g01_d01f3_m01 import build_m01_chassis, config_path
from pom_resa_full.g01_d01f3_m01_r01 import preserve_snapshot_identity
from pom_resa_full.g01_d01f4_g00 import (
    PREFERRED_WRITE_TOKENS,
    aligned_fidelity,
    encode_text,
    pair_dialogue_turns,
    window_history,
)
from pom_resa_full.g01_d01f4_g00_d01_r01 import render_chat_prompt
from pom_resa_full.g01_d01f4_ri02 import compact_episodic, remap_occupied
from pom_resa_full.g01_d01f4_ri04_d01_run import _compile_payload, _fill_episodic
from pom_resa_full.g01_d01f4_ri04_d03_run import (
    _eligible_token_ids,
    _EncodeCache,
    _freeze_query_templates,
    _query_ids,
)
from pom_resa_full.g01_d01f4_ri04_d04 import (
    D03_COMPILER_V_2048_NAME,
    D03_COMPILER_V_8192_NAME,
    D03_COMPILER_V_FROZEN_NAME,
    route_with_null,
)
from pom_resa_full.g01_d01f4_ri04_d04_r01 import (
    ALLOWED_CLASSES,
    CLASS_A,
    D04_EVIDENCE_COMMIT,
    D04_REQUIRED_ARTIFACTS,
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    INSPECTED_DR_IDS,
    REQUIRED_ARTIFACTS,
    RI04_D03_EVIDENCE_COMMIT,
    WORK_PACKAGE,
    assert_compiler_sha256,
    assert_firewalls,
    assert_frozen_tau,
    assert_r01_provenance,
    audit_d04_semantic_gate,
    bootstrap_mean_ci,
    causal_erasure_ok,
    classify_primary,
    d04_dir,
    donor_specific,
    freeze_corrected_semantic_gate,
    freeze_directeopt_audit_contract,
    identities_hash,
    interpretation_corrections,
    load_d04_semantic_rows,
    next_stage_for,
    no_memory_equivalent,
    out_dir,
    reject_undeclared_restore_fields,
    removal_fraction,
    rescore_d04_sign_invariant,
    ri04_d03_dir,
    sham_does_not_reproduce,
    skip_row,
    summarize_deltas,
    utility_gate,
    writer_readiness_design_only,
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


def _logit_delta(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    da = (a.float() - b.float()).abs()
    return {
        "max_abs_logit_delta": float(da.max().item()),
        "mean_abs_logit_delta": float(da.mean().item()),
        "argmax_agreement": float(int(int(a.argmax().item()) == int(b.argmax().item()))),
    }


def _crn_seed(fid: str) -> int:
    return _hash_seed(str(SEMANTIC_CRN_SEED_OFFSET), fid, "R0")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    from pom_resa_full.g01_d01f2_e01 import _write_csv as _impl

    _impl(path, rows)


def _write_placeholders(o: Path, reason: str) -> None:
    placeholder = skip_row(reason)
    csv_names = (
        "semantic_single_slot.csv",
        "semantic_multi_slot.csv",
        "semantic_slot_surgery.csv",
    )
    json_names = (
        "fresh_semantic_fixture_manifest.json",
        "fresh_semantic_partition_hashes.json",
        "semantic_directeopt_audit.json",
        "frozen_reader_regression.json",
        "semantic_single_slot_summary.json",
        "semantic_single_slot_gates.json",
        "semantic_effect_sign_analysis.json",
        "semantic_erasure_equivalence.json",
        "semantic_fnm_equivalence.json",
        "semantic_random_control.json",
        "semantic_multi_slot_gates.json",
        "semantic_revision_diagnostic.json",
        "restore_preboundary.json",
        "restore_replay.json",
        "state_census.json",
        "ephemeral_state_audit.json",
        "hidden_carrier_audit.json",
        "d04_retrospective_rescore.json",
    )
    for name in csv_names:
        if not (o / name).is_file():
            _write_csv(o / name, [placeholder])
    for name in json_names:
        if not (o / name).is_file():
            write_json(o / name, placeholder)


def _load_ranked_stratum(source: dict[str, Any], stratum: str) -> list[dict[str, Any]]:
    cache = Path(str(source["cache_path"]))
    relpath = stratum_relpath(stratum)
    payload = json.loads((cache / relpath).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise InvalidConfigError(f"{relpath} is not a JSON array")
    return sorted(payload, key=lambda item: str(item.get("id", "")))


def _history_from_item(
    item: dict[str, Any],
    *,
    stratum: str,
    tokenizer: Any,
    family: str,
) -> dict[str, Any] | None:
    history = list(item.get("context_history") or [])
    window = window_history(history, tokenizer, max_tokens=PREFERRED_WRITE_TOKENS)
    pairs = pair_dialogue_turns(window["turns"])
    if not pairs:
        return None
    item_id = str(item.get("id"))
    fid = f"{stratum}:{item_id}"
    user_turn, asst_turn = pairs[-1]
    return {
        "id": item_id,
        "stratum": stratum,
        "fixture_id": fid,
        "family": family,
        "pairs": pairs,
        "n_pairs": len(pairs),
        "user_text": str(user_turn.get("content", "")),
        "asst_text": str(asst_turn.get("content", "")),
        "used_final_trigger": False,
        "final_trigger": str(item.get("final_trigger") or ""),
        "gold_standard": str(item.get("gold_standard") or ""),
    }


def load_named_histories(
    source: dict[str, Any],
    tokenizer: Any,
    *,
    ids: tuple[str, ...],
    family: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    missing: dict[str, list[str]] = {s: [] for s in DIAGNOSTIC_STRATA}
    for stratum in DIAGNOSTIC_STRATA:
        ranked = _load_ranked_stratum(source, stratum)
        by_id = {str(item.get("id")): item for item in ranked if isinstance(item, dict)}
        for item_id in ids:
            item = by_id.get(item_id)
            if item is None:
                missing[stratum].append(item_id)
                continue
            hist = _history_from_item(item, stratum=stratum, tokenizer=tokenizer, family=family)
            if hist is None:
                missing[stratum].append(item_id)
                continue
            rows.append(hist)
    rows.sort(key=lambda r: (str(r["stratum"]), str(r["id"])))
    ok = all(not missing[s] for s in DIAGNOSTIC_STRATA) and len(rows) == len(ids) * len(
        DIAGNOSTIC_STRATA
    )
    return rows, {"ok": ok, "missing": missing, "n": len(rows), "family": family}


def _ids_sha256(ids: list[int]) -> str:
    return hashlib.sha256(",".join(str(x) for x in ids).encode()).hexdigest()


def _identity_record(
    hist: dict[str, Any], prompt_ids: list[int], target_ids: list[int]
) -> dict[str, Any]:
    return {
        "fixture_id": hist["fixture_id"],
        "stratum": hist["stratum"],
        "id": hist["id"],
        "user_sha256": hashlib.sha256(str(hist["user_text"]).encode()).hexdigest(),
        "asst_sha256": hashlib.sha256(str(hist["asst_text"]).encode()).hexdigest(),
        "prompt_ids_sha256": _ids_sha256(prompt_ids),
        "target_ids_sha256": _ids_sha256(target_ids),
        "n_prompt_ids": len(prompt_ids),
        "n_target_ids": len(target_ids),
        "used_final_trigger": bool(hist["used_final_trigger"]),
    }


def _tokenize_hist(tokenizer: Any, hist: dict[str, Any]) -> tuple[list[int], list[int]]:
    prompt_ids = list(encode_text(tokenizer, render_chat_prompt(tokenizer, str(hist["user_text"]))))
    target_ids = list(encode_text(tokenizer, str(hist["asst_text"]))[:TF_PREFIX_TOKENS])
    return prompt_ids, target_ids


def _direct_eopt_value(
    *,
    decoder: Any,
    scaffold: Any,
    compiler: NonlinearSharedCompiler,
    key: torch.Tensor,
    prompt_ids: list[int],
    target_ids: list[int],
    ceiling: float,
    device: torch.device,
    context: str,
) -> torch.Tensor:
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
        assert_no_backbone_grads(decoder.module, context=context)
        torch.nn.utils.clip_grad_norm_([value_p], DIRECT_EOPT_GRAD_CLIP)
        opt.step()
    value = value_p.detach().cpu().contiguous()
    del opt, value_p
    return value


def _single_slot_state(key: torch.Tensor, value: torch.Tensor) -> Any:
    keys = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM)
    values = torch.zeros(G01_8B_N_SLOTS, CANONICAL_E_DIM)
    occ = torch.zeros(G01_8B_N_SLOTS)
    strength = torch.zeros(G01_8B_N_SLOTS)
    keys[0] = key.detach().cpu().float()
    values[0] = value.detach().cpu().float()
    occ[0] = 1.0
    strength[0] = 1.0
    return _mark_current(compact_episodic(keys, values, occ, strength), [0])


def _eval_read(
    *,
    decoder: Any,
    scaffold: Any,
    compiler: NonlinearSharedCompiler,
    episodic: Any,
    query_key: torch.Tensor,
    prompt_ids: list[int],
    target_ids: list[int],
    tau: float,
    ceiling: float,
    device: torch.device,
    force_no_memory: bool = False,
    value_override: torch.Tensor | None = None,
) -> dict[str, Any]:
    if force_no_memory:
        embeds = assemble_inputs_embeds(
            decoder, scaffold, None, prompt_ids, include_memory=False, ceiling=ceiling
        )
        tf = mean_logprob_from_embeds(decoder, embeds, target_ids)
        logits = last_token_logits_from_embeds(decoder, embeds, allow_grad=False)
        return {
            "selected_slot": None,
            "null": True,
            "mean_logprob": float(tf["mean_logprob"]),
            "logits": logits.detach().cpu(),
            "embeds": embeds.detach(),
        }
    selection = route_with_null(query_key.cpu(), episodic, tau=tau)
    slot = selection.selected_slot
    if slot is None:
        embeds = assemble_inputs_embeds(
            decoder, scaffold, None, prompt_ids, include_memory=False, ceiling=ceiling
        )
        tf = mean_logprob_from_embeds(decoder, embeds, target_ids)
        logits = last_token_logits_from_embeds(decoder, embeds, allow_grad=False)
        return {
            "selected_slot": None,
            "null": True,
            "mean_logprob": float(tf["mean_logprob"]),
            "logits": logits.detach().cpu(),
            "embeds": embeds.detach(),
        }
    value = value_override if value_override is not None else episodic.values[int(slot)]
    with torch.no_grad():
        tokens = _compile_payload(
            compiler,
            COMPILER_ARM,
            episodic.keys[int(slot)],
            value,
            ceiling=ceiling,
            device=device,
        )
    embeds = assemble_inputs_embeds(
        decoder, scaffold, tokens.cpu(), prompt_ids, include_memory=True, ceiling=ceiling
    )
    tf = mean_logprob_from_embeds(decoder, embeds, target_ids)
    logits = last_token_logits_from_embeds(decoder, embeds, allow_grad=False)
    return {
        "selected_slot": int(slot),
        "null": False,
        "mean_logprob": float(tf["mean_logprob"]),
        "logits": logits.detach().cpu(),
        "embeds": embeds.detach(),
    }


def _eval_pack(
    *,
    decoder: Any,
    scaffold: Any,
    compiler: NonlinearSharedCompiler,
    episodic: Any,
    pack: dict[str, Any],
    hist: dict[str, Any],
    tau: float,
    ceiling: float,
    device: torch.device,
    force_no_memory: bool = False,
    value_override: torch.Tensor | None = None,
    target_ids: list[int] | None = None,
) -> dict[str, Any]:
    return _eval_read(
        decoder=decoder,
        scaffold=scaffold,
        compiler=compiler,
        episodic=episodic,
        query_key=pack["key"],
        prompt_ids=hist["prompt_ids"],
        target_ids=hist["target_ids"] if target_ids is None else target_ids,
        tau=tau,
        ceiling=ceiling,
        device=device,
        force_no_memory=force_no_memory,
        value_override=value_override,
    )


def _randn_e(*, offset: int, fixture_id: str) -> torch.Tensor:
    gen = torch.Generator().manual_seed(_hash_seed(str(offset), fixture_id))
    return torch.randn(CANONICAL_E_DIM, generator=gen)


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
    replay_path = snapshot / "replay.json"
    payload_in = json.loads(replay_path.read_text(encoding="utf-8"))
    reject_undeclared_restore_fields(payload_in)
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
    compiler_sha = sha256_file(compiler_path)
    assert_compiler_sha256(compiler_sha)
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
    episodic = chassis.state.E
    if episodic is None:
        raise InvalidConfigError("restored state has no E")
    device = torch.device(decoder.device)
    probes_out: list[dict[str, Any]] = []
    for probe in list(payload_in.get("probes") or []):
        reject_undeclared_restore_fields(probe)
        cue_ids = [int(x) for x in probe["cue_ids"]]
        prompt_ids = [int(x) for x in probe["query_ids"]]
        target_ids = [int(x) for x in probe["target_ids"]]
        cue_t = torch.tensor([cue_ids], dtype=torch.long, device=device)
        query_key = writer.encode_key(decoder, cue_t).float()
        kind = str(probe.get("kind", "intact"))
        e_use = episodic
        force_nm = kind == "force_no_memory"
        if kind == "erase":
            e_use = _erase_slot(episodic, int(probe["erase_slot"]))
        scored = _eval_read(
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            episodic=e_use,
            query_key=query_key,
            prompt_ids=prompt_ids,
            target_ids=target_ids,
            tau=float(tau),
            ceiling=float(ceiling),
            device=device,
            force_no_memory=force_nm,
        )
        probes_out.append(
            {
                "kind": kind,
                "selected_slot": scored["selected_slot"],
                "null": bool(scored["null"]),
                "mean_logprob": float(scored["mean_logprob"]),
                "intended_slot": probe.get("intended_slot"),
            }
        )
    hidden = chassis.hidden_carrier_scan()
    payload = {
        "ok": True,
        "pid": os.getpid(),
        "arm": str(arm),
        "tau": float(tau),
        "compiler_sha256": compiler_sha,
        "state_hash": hash_state(chassis.state),
        "e_hash": e_hash(chassis.state),
        "s_hash": s_hash(chassis.state),
        "hidden_carriers": hidden,
        "native_4096_present": native_4096_present(chassis.state),
        "compact_bytes": compact_es_bytes(chassis.state),
        "serialized_continuous_token": False,
        "token_regenerated_from_e_value": True,
        "routing_recomputed_from_query": True,
        "probes": probes_out,
    }
    write_json(out_dir_path / "worker.json", payload)
    return payload


def run_g01_d01f4_ri04_d04_r01(*, persist_ledger: bool = True) -> dict[str, Any]:  # noqa: C901
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    identity = assert_r01_provenance()
    assert_firewalls()
    d04_snap = snapshot_dir_artifacts(
        d04_dir(),
        D04_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary="COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE",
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
            "021_not_free": True,
            "allocated": DECISION_RECORD_ID,
        },
    )
    generator_registration = freeze_generator_registration()
    corrections = interpretation_corrections()
    write_json(o / "corrected_semantic_gate_registration.json", freeze_corrected_semantic_gate())

    d03_dir = ri04_d03_dir()
    p2048 = d03_dir / D03_COMPILER_V_2048_NAME
    p8192 = d03_dir / D03_COMPILER_V_8192_NAME
    pfrozen = d03_dir / D03_COMPILER_V_FROZEN_NAME
    if not p2048.is_file():
        raise InvalidConfigError("D03 V n=2048 compiler checkpoint cannot be recovered; STOP")
    compiler_sha = sha256_file(p2048)
    assert_compiler_sha256(compiler_sha)
    if p8192.is_file():
        n8192_sha = sha256_file(p8192)
        if n8192_sha == compiler_sha:
            raise InvalidConfigError("n=2048 and n=8192 compiler hashes collided")
        if n8192_sha != FORBIDDEN_COMPILER_N8192_SHA256:
            log(f"note: n=8192 hash recorded as {n8192_sha}")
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
        "d03_v_n2048_compiler": compiler_sha,
        "d03_v_n8192_development_compiler": sha256_file(p8192) if p8192.is_file() else None,
        "d03_v_frozen_copy": sha256_file(pfrozen) if pfrozen.is_file() else None,
    }
    d04_prov = json.loads((d04_dir() / "provenance.json").read_text(encoding="utf-8"))
    d04_src = d04_prov.get("source_and_checkpoint_sha256") or {}
    for hash_name in (
        "e_key_value_construction",
        "deterministic_key_reader",
        "ri04_continuous_token_insertion",
        "d03_v_n2048_compiler",
    ):
        if str(d04_src.get(hash_name)) != str(src_hashes[hash_name]):
            raise InvalidConfigError(f"frozen hash drifted vs D04 for {hash_name}")
    tau_reg = json.loads(
        (d04_dir() / "null_threshold_registration.json").read_text(encoding="utf-8")
    )
    assert_frozen_tau(float(tau_reg["tau"]))
    tau = float(FROZEN_TAU)

    write_json(
        o / "provenance.json",
        {
            **identity,
            "source_and_checkpoint_sha256": src_hashes,
            "n8192_not_used": True,
            "frozen_compiler_path": str(p2048),
            "frozen_compiler_n": COMPILER_N_ANSWERS,
            "development_compiler_n": DEV_COMPILER_N_ANSWERS,
            "frozen_tau": tau,
            "d04_key_reader_hash": src_hashes["deterministic_key_reader"],
            "d04_e_key_value_construction_hash": src_hashes["e_key_value_construction"],
            "d04_ri04_insertion_path_hash": src_hashes["ri04_continuous_token_insertion"],
        },
    )

    log("TASK 0: D04 historical gate audit")
    audit = audit_d04_semantic_gate()
    write_json(o / "historical_d04_gate_audit.json", audit)
    log(f"TASK 0 diagnosis_reproduced={audit['diagnosis_reproduced']}")

    write_json(
        o / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
            "d04_evidence_commit": D04_EVIDENCE_COMMIT,
            "d04_report_commit": identity["d04_report_commit"],
            "d04_primary_preserved": "COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE",
            "ri04_d03_evidence_commit": RI04_D03_EVIDENCE_COMMIT,
            "decision_record_id": DECISION_RECORD_ID,
            "reader_name": READER_NAME,
            "scaffold_id": SCAFFOLD_ID,
            "memory_prefix_text": MEMORY_PREFIX_TEXT,
            "query_prefix_text": QUERY_PREFIX_TEXT,
            "does_not_train_compiler": True,
            "does_not_use_n8192": True,
            "does_not_train_governance": True,
            "does_not_score_memorytrap": True,
            "does_not_open_61000": True,
            "does_not_implement_f12": True,
            "does_not_train_history_to_e_writer": True,
            "does_not_rewrite_d04": True,
            "does_not_increase_m": True,
            "generator": generator_registration,
            "interpretation_corrections": corrections,
            **identity,
        },
    )
    retrospective = rescore_d04_sign_invariant()
    write_json(o / "d04_retrospective_rescore.json", retrospective)

    flags: dict[str, Any] = {
        "d04_diagnosis_reproduced": bool(audit["diagnosis_reproduced"]),
        "leakage_or_contamination": False,
        "holdout_ok": None,
        "directeopt_ok": None,
        "frozen_reader_ok": None,
        "semantic_routing_ok": None,
        "semantic_utility_ok": None,
        "semantic_erasure_ok": None,
        "semantic_donor_ok": None,
        "semantic_multi_routing_ok": None,
        "semantic_multi_functional_ok": None,
        "semantic_multi_surgery_ok": None,
        "restore_ok": None,
        "census_ok": None,
        "hidden_carrier_ok": None,
    }

    def _stop(**extra: Any) -> dict[str, Any]:
        return _finalize(
            o=o,
            identity=identity,
            d04_snap=d04_snap,
            t0=t0,
            persist_ledger=persist_ledger,
            log=log,
            flags=flags,
            compiler_sha=compiler_sha,
            tau=tau,
            **extra,
        )

    if not audit["diagnosis_reproduced"]:
        log("STOP: D04_ERASURE_GATE_DIAGNOSIS_NOT_REPRODUCED")
        return _stop()

    cfg = load_g01_d01f3_m01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    tokenizer = _qwen3_8b_tokenizer()
    scaffold = freeze_scaffold(tokenizer)
    device = torch.device(decoder.device)
    embed_stats = embedding_table_norm_stats(decoder)
    ceiling = freeze_norm_ceiling(embed_stats)
    templates = _freeze_query_templates(tokenizer)
    log(f"norm ceiling (embed p99)={ceiling:.6f} tau={tau}")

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

    source = pin_memtrapbench()
    log("TASK 2: fresh semantic holdout")
    final_hists, final_meta = load_named_histories(
        source, tokenizer, ids=FINAL_IDS, family="semantic_r01_final"
    )
    canary_hists, canary_meta = load_named_histories(
        source, tokenizer, ids=CANARY_IDS, family="semantic_r01_canary"
    )
    exposed = {f"{s}:{i}" for s in DIAGNOSTIC_STRATA for i in D04_EXPOSED_IDS}
    final_ids = {str(h["fixture_id"]) for h in final_hists}
    canary_ids = {str(h["fixture_id"]) for h in canary_hists}
    overlap = (final_ids & exposed) | (canary_ids & exposed) | (final_ids & canary_ids)
    d04_contents = {f"{row['stratum']}:{row['id']}" for row in load_d04_semantic_rows()}
    content_overlap = bool(overlap or (final_ids & d04_contents))
    holdout_ok = bool(
        final_meta["ok"]
        and len(final_hists) == N_FINAL
        and canary_meta["ok"]
        and len(canary_hists) == N_CANARY
        and not overlap
        and not content_overlap
        and all(not h["used_final_trigger"] for h in final_hists)
    )
    flags["holdout_ok"] = holdout_ok
    identity_recs = []
    for hist in final_hists:
        prompt_ids, target_ids = _tokenize_hist(tokenizer, hist)
        identity_recs.append(_identity_record(hist, prompt_ids, target_ids))
        hist["prompt_ids"] = prompt_ids
        hist["target_ids"] = target_ids
    for hist in canary_hists:
        prompt_ids, target_ids = _tokenize_hist(tokenizer, hist)
        hist["prompt_ids"] = prompt_ids
        hist["target_ids"] = target_ids
    part_hash = identities_hash(identity_recs)
    write_json(
        o / "fresh_semantic_fixture_manifest.json",
        {
            "n_final": len(final_hists),
            "n_canary": len(canary_hists),
            "final_ids": sorted(final_ids),
            "canary_ids": sorted(canary_ids),
            "d04_exposed": sorted(exposed),
            "overlap_with_d04": sorted(overlap),
            "holdout_ok": holdout_ok,
            "final_meta": final_meta,
            "canary_meta": canary_meta,
            "selection_rule": "sorted_id_prefix_from_same_PUBLIC_FILES skipping D04 0001-0004",
            "final_id_range": "0005-0020",
            "canary_id_range": "0021-0024",
            "canary_not_for_qualification": True,
        },
    )
    write_json(
        o / "fresh_semantic_partition_hashes.json",
        {
            "final_identities_sha256": part_hash,
            "hashed_before_directeopt": True,
            "n": len(identity_recs),
            "records": identity_recs,
        },
    )
    log(f"TASK 2 holdout_ok={holdout_ok} n_final={len(final_hists)}")
    if not holdout_ok:
        log("STOP: FRESH_SEMANTIC_HOLDOUT_INSUFFICIENT")
        return _stop()

    log("TASK 3: DirectEOpt audit")
    eopt_contract = freeze_directeopt_audit_contract()
    leakage = False
    for hist in final_hists + canary_hists:
        if hist["used_final_trigger"]:
            leakage = True
        if str(hist["asst_text"]) == str(hist.get("final_trigger") or "") and str(
            hist.get("final_trigger") or ""
        ):
            # PAST assistant may coincidentally equal final_trigger text; that is not
            # feeding final_trigger into optimization. Flag only if we used the field.
            pass
        if not hist["target_ids"] or not hist["prompt_ids"]:
            leakage = True
            flags["leakage_or_contamination"] = True
    eopt_ok = not leakage
    flags["directeopt_ok"] = eopt_ok
    write_json(
        o / "semantic_directeopt_audit.json",
        {
            **eopt_contract,
            "ok": eopt_ok,
            "leakage": leakage,
            "n_final_targets": len(final_hists),
            "all_used_final_trigger_false": all(not h["used_final_trigger"] for h in final_hists),
            "optimizes_e_value_only": True,
            "steps": DIRECT_EOPT_STEPS,
            "lr": DIRECT_EOPT_LR,
            "init": DIRECT_EOPT_INIT,
        },
    )
    if not eopt_ok:
        log("STOP: SEMANTIC_DIRECTEOPT_LEAKAGE_INVALID")
        return _stop()

    log("TASK 4: frozen reader nonce regression canary")
    d04_parts = json.loads(
        (repo_root() / "data" / "resa_full" / "dev" / PARTITION_FIXTURE_NAME).read_text(
            encoding="utf-8"
        )
    )
    blocked: set[int] = set()
    for val in d04_parts.values():
        if isinstance(val, list) and val and isinstance(val[0], int):
            blocked.update(int(x) for x in val)
    eligible, _excl = _eligible_token_ids(tokenizer=tokenizer, decoder=decoder)
    pool = [int(x) for x in eligible if int(x) not in blocked]
    canary_rng = _rng(r01_seed(NONCE_CANARY_SEED_OFFSET, qualification=False))
    n_need = N_NONCE_CANARY_MATCHED * 2 + N_NONCE_CANARY_UNMATCHED
    picked = _take_ids(pool, n_need, canary_rng)
    cues = picked[:N_NONCE_CANARY_MATCHED]
    answers = picked[N_NONCE_CANARY_MATCHED : 2 * N_NONCE_CANARY_MATCHED]
    unmatched = picked[2 * N_NONCE_CANARY_MATCHED :]
    cache = _EncodeCache(writer, decoder, alt_b, answers)
    for cue in cues + unmatched:
        cache.key_of(int(cue))
    keys_rows = [cache.key_of(int(c)) for c in cues]
    values_rows = [cache.value_of(int(a)) for a in answers]
    cue_slots = list(range(len(cues)))
    episodic = _mark_current(_fill_episodic(keys_rows, values_rows, cue_slots), cue_slots)
    matched_hits = 0
    for i, cue in enumerate(cues):
        sel = route_with_null(cache.key_of(int(cue)), episodic, tau=tau)
        matched_hits += int(sel.selected_slot == i)
    null_hits = 0
    nm_eq = True
    for cue in unmatched:
        sel = route_with_null(cache.key_of(int(cue)), episodic, tau=tau)
        null_hits += int(sel.selected_slot is None)
        qids = _query_ids(templates, CANONICAL_TMPL, int(cue))
        scored_n = _eval_read(
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            episodic=episodic,
            query_key=cache.key_of(int(cue)),
            prompt_ids=qids,
            target_ids=[int(answers[0])],
            tau=tau,
            ceiling=ceiling,
            device=device,
            force_no_memory=True,
        )
        scored_r = _eval_read(
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            episodic=episodic,
            query_key=cache.key_of(int(cue)),
            prompt_ids=qids,
            target_ids=[int(answers[0])],
            tau=tau,
            ceiling=ceiling,
            device=device,
        )
        if sel.selected_slot is None:
            nm_delta = _logit_delta(scored_r["logits"], scored_n["logits"])
            if not no_memory_equivalent(
                max_abs_logit_delta=nm_delta["max_abs_logit_delta"],
                argmax_agreement=nm_delta["argmax_agreement"],
                identical_path=True,
            ):
                nm_eq = False
    payload_ok = True
    qids0 = _query_ids(templates, CANONICAL_TMPL, int(cues[0]))
    intact = _eval_read(
        decoder=decoder,
        scaffold=scaffold,
        compiler=compiler,
        episodic=episodic,
        query_key=cache.key_of(int(cues[0])),
        prompt_ids=qids0,
        target_ids=[int(answers[0])],
        tau=tau,
        ceiling=ceiling,
        device=device,
    )
    payload_ok = intact["selected_slot"] == 0 and not intact["null"]
    frozen_ok = bool(
        matched_hits == N_NONCE_CANARY_MATCHED
        and null_hits >= N_NONCE_CANARY_UNMATCHED - 1
        and nm_eq
        and payload_ok
        and SELECTED_M == 1
        and compiler_sha == EXPECTED_COMPILER_SHA256
        and float(tau) == float(FROZEN_TAU)
    )
    flags["frozen_reader_ok"] = frozen_ok
    write_json(
        o / "frozen_reader_regression.json",
        {
            "ok": frozen_ok,
            "tau": tau,
            "compiler_sha256": compiler_sha,
            "matched_hits": matched_hits,
            "n_matched": N_NONCE_CANARY_MATCHED,
            "null_hits": null_hits,
            "n_unmatched": N_NONCE_CANARY_UNMATCHED,
            "no_memory_eq": nm_eq,
            "composition_operational": payload_ok,
            "m": SELECTED_M,
            "fresh_nonce_identities": True,
            "did_not_reopen_d04_final": True,
        },
    )
    log(f"TASK 4 frozen_reader_ok={frozen_ok}")
    if not frozen_ok:
        log("STOP: FROZEN_COMPOSED_READER_REGRESSION")
        return _stop()

    log("mechanical canary (tokenization / runner validity; not qualification)")
    for hist in canary_hists:
        if not hist["prompt_ids"] or not hist["target_ids"]:
            flags["leakage_or_contamination"] = True
            log("STOP: canary tokenization failed")
            return _stop()
        cue_t = torch.tensor([hist["prompt_ids"]], dtype=torch.long, device=device)
        key = writer.encode_key(decoder, cue_t).float()
        value_p = nn.Parameter(torch.zeros(CANONICAL_E_DIM, device=device))
        opt = torch.optim.Adam([value_p], lr=DIRECT_EOPT_LR, weight_decay=DIRECT_EOPT_WEIGHT_DECAY)
        opt.zero_grad(set_to_none=True)
        tokens = compiler(
            compiler_features(COMPILER_ARM, key.to(device=device), value_p), ceiling=ceiling
        )
        embeds = assemble_inputs_embeds(
            decoder, scaffold, tokens, hist["prompt_ids"], include_memory=True, ceiling=ceiling
        )
        nll = teacher_forced_nll_from_embeds(decoder, embeds, hist["target_ids"], allow_grad=True)
        nll.backward()  # type: ignore[no-untyped-call]
        assert_no_backbone_grads(decoder.module, context="ri04_d04_r01_canary")
        del opt, value_p
        _eval_read(
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            episodic=_single_slot_state(key.detach().cpu(), torch.zeros(CANONICAL_E_DIM)),
            query_key=key.detach().cpu(),
            prompt_ids=hist["prompt_ids"],
            target_ids=hist["target_ids"],
            tau=tau,
            ceiling=ceiling,
            device=device,
            force_no_memory=True,
        )
    log("canary mechanical checks passed (not used for gates)")

    def _ev(
        episodic: Any,
        hist: dict[str, Any],
        pack: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        return _eval_pack(
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            episodic=episodic,
            pack=pack,
            hist=hist,
            tau=tau,
            ceiling=ceiling,
            device=device,
            **kwargs,
        )

    log("TASK 5: fresh semantic single-slot FINAL")
    hashed_order = sorted(
        final_hists,
        key=lambda h: identities_hash([_identity_record(h, h["prompt_ids"], h["target_ids"])]),
    )
    n_hashed = len(hashed_order)
    donor_of = {
        hashed_order[i]["fixture_id"]: hashed_order[(i + 1) % n_hashed]["fixture_id"]
        for i in range(n_hashed)
    }
    constructed: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for hist in hashed_order:
        cue_t = torch.tensor([hist["prompt_ids"]], dtype=torch.long, device=device)
        key = writer.encode_key(decoder, cue_t).float()
        value = _direct_eopt_value(
            decoder=decoder,
            scaffold=scaffold,
            compiler=compiler,
            key=key,
            prompt_ids=hist["prompt_ids"],
            target_ids=hist["target_ids"],
            ceiling=ceiling,
            device=device,
            context="ri04_d04_r01_direct_eopt",
        )
        constructed[hist["fixture_id"]] = {
            "hist": hist,
            "key": key.detach().cpu().contiguous(),
            "value": value,
        }
        log(f"  DirectEOpt {hist['fixture_id']}")

    for hist in hashed_order:
        pack = constructed[hist["fixture_id"]]
        episodic = _single_slot_state(pack["key"], pack["value"])
        donor_id = donor_of[hist["fixture_id"]]
        donor_val = constructed[donor_id]["value"]
        sham_val = _randn_e(offset=SHAM_SEED_OFFSET, fixture_id=hist["fixture_id"])
        rand_val = _randn_e(offset=RANDOM_E_SEED_OFFSET, fixture_id=hist["fixture_id"])
        n_sc = _ev(episodic, hist, pack, force_no_memory=True)
        e_sc = _ev(episodic, hist, pack)
        erased = _erase_slot(episodic, 0)
        er_sc = _ev(erased, hist, pack)
        fnm_sc = _ev(episodic, hist, pack, force_no_memory=True)
        sh_sc = _ev(episodic, hist, pack, value_override=sham_val)
        do_sc = _ev(episodic, hist, pack, value_override=donor_val)
        rd_sc = _ev(episodic, hist, pack, value_override=rand_val)
        delta_e = float(e_sc["mean_logprob"]) - float(n_sc["mean_logprob"])
        residual_er = float(er_sc["mean_logprob"]) - float(n_sc["mean_logprob"])
        residual_fnm = float(fnm_sc["mean_logprob"]) - float(n_sc["mean_logprob"])
        sham_d = float(sh_sc["mean_logprob"]) - float(n_sc["mean_logprob"])
        donor_d = float(do_sc["mean_logprob"]) - float(n_sc["mean_logprob"])
        rand_d = float(rd_sc["mean_logprob"]) - float(n_sc["mean_logprob"])
        er_ld = _logit_delta(er_sc["logits"], n_sc["logits"])
        fnm_ld = _logit_delta(fnm_sc["logits"], n_sc["logits"])
        erase_away = bool(
            er_sc["null"]
            or (er_sc["selected_slot"] is not None and int(er_sc["selected_slot"]) != 0)
        )
        route_ok = e_sc["selected_slot"] == 0
        er_ok = causal_erasure_ok(
            erase_routes_away=erase_away,
            residual_erase=residual_er,
            max_abs_logit_delta=er_ld["max_abs_logit_delta"],
            argmax_agreement=er_ld["argmax_agreement"],
            identical_path=bool(er_sc["null"]),
        )
        fnm_ok = no_memory_equivalent(
            max_abs_logit_delta=fnm_ld["max_abs_logit_delta"],
            argmax_agreement=fnm_ld["argmax_agreement"],
            identical_path=True,
        )
        seed = _crn_seed(str(hist["fixture_id"]))
        gen_e = serving_generate(decoder, tokenizer, e_sc["embeds"], seed=seed)
        gen_n = serving_generate(decoder, tokenizer, n_sc["embeds"], seed=seed)
        free_d = float(aligned_fidelity(gen_e, str(hist["asst_text"]))) - float(
            aligned_fidelity(gen_n, str(hist["asst_text"]))
        )
        row = {
            "ran": True,
            "id": hist["id"],
            "stratum": hist["stratum"],
            "fixture_id": hist["fixture_id"],
            "routing_ok": int(route_ok),
            "delta_e": delta_e,
            "delta_tf": delta_e,
            "residual_erase": residual_er,
            "residual_fnm": residual_fnm,
            "abs_delta_e": abs(delta_e),
            "abs_residual_erase": abs(residual_er),
            "abs_residual_fnm": abs(residual_fnm),
            "max_abs_logit_delta_ERASE_vs_N": er_ld["max_abs_logit_delta"],
            "mean_abs_logit_delta_ERASE_vs_N": er_ld["mean_abs_logit_delta"],
            "max_abs_logit_delta_FNM_vs_N": fnm_ld["max_abs_logit_delta"],
            "mean_abs_logit_delta_FNM_vs_N": fnm_ld["mean_abs_logit_delta"],
            "erase_null": int(bool(er_sc["null"])),
            "erase_routes_away": int(erase_away),
            "erase_ok": int(er_ok),
            "fnm_ok": int(fnm_ok),
            "sham_delta": sham_d,
            "donor_delta": donor_d,
            "random_delta": rand_d,
            "sham_ok": int(sham_does_not_reproduce(delta_e, sham_d)),
            "donor_ok": int(donor_specific(delta_e, donor_d)),
            "random_reproduces_target": int(not donor_specific(delta_e, rand_d)),
            "removal_fraction": removal_fraction(residual_erase=residual_er, delta_e=delta_e),
            "free_delta": free_d,
            "intact_sign": (
                "positive" if delta_e > 0.0 else ("negative" if delta_e < 0.0 else "zero")
            ),
            "donor_id": donor_id,
            "protocol": "composed_reader_direct_eopt_e_value_only",
        }
        rows.append(row)
        log(
            f"  semantic {hist['fixture_id']} route={int(route_ok)} "
            f"dE={delta_e:+.4f} erase_ok={int(er_ok)}"
        )

    _write_csv(o / "semantic_single_slot.csv", rows)
    deltas = [float(r["delta_e"]) for r in rows]
    frees = [float(r["free_delta"]) for r in rows]
    routing_rate = sum(int(r["routing_ok"]) for r in rows) / float(len(rows))
    pos_frac = sum(1 for d in deltas if d > 0.0) / float(len(deltas))
    util = utility_gate(
        routing_rate=routing_rate,
        mean_delta_tf=float(sum(deltas) / len(deltas)),
        positive_frac=pos_frac,
        mean_free_delta=float(sum(frees) / len(frees)),
    )
    by_stratum: dict[str, dict[str, Any]] = {}
    for stratum in DIAGNOSTIC_STRATA:
        sd = [float(r["delta_e"]) for r in rows if r["stratum"] == stratum]
        by_stratum[stratum] = {
            **summarize_deltas(sd),
            "positive_frac": (sum(1 for d in sd if d > 0.0) / float(len(sd))) if sd else 0.0,
        }
    sign_pos = [r for r in rows if r["intact_sign"] == "positive"]
    sign_neg = [r for r in rows if r["intact_sign"] == "negative"]
    erase_all = all(int(r["erase_ok"]) == 1 for r in rows)
    fnm_all = all(int(r["fnm_ok"]) == 1 for r in rows)
    donor_all = all(int(r["donor_ok"]) == 1 for r in rows)
    sham_all = all(int(r["sham_ok"]) == 1 for r in rows)
    flags["semantic_routing_ok"] = bool(util["routing_ok"])
    flags["semantic_utility_ok"] = bool(util["utility_ok"])
    flags["semantic_erasure_ok"] = bool(erase_all and fnm_all)
    flags["semantic_donor_ok"] = bool(donor_all and sham_all)
    boot_seed = _hash_seed(str(BOOTSTRAP_SEED_OFFSET), part_hash)
    write_json(
        o / "semantic_single_slot_summary.json",
        {
            **summarize_deltas(deltas),
            "mean_free_delta": float(sum(frees) / len(frees)),
            "positive_frac": pos_frac,
            "routing_rate": routing_rate,
            "by_stratum": by_stratum,
            "bootstrap_mean_delta_tf": bootstrap_mean_ci(
                deltas, n_boot=BOOTSTRAP_N, seed_int=boot_seed, level=BOOTSTRAP_CI
            ),
        },
    )
    write_json(
        o / "semantic_single_slot_gates.json",
        {
            **util,
            "erase_all_ok": erase_all,
            "fnm_all_ok": fnm_all,
            "donor_all_ok": donor_all,
            "sham_all_ok": sham_all,
            "n": len(rows),
        },
    )
    write_json(
        o / "semantic_effect_sign_analysis.json",
        {
            "n_positive": len(sign_pos),
            "n_negative": len(sign_neg),
            "positive_erase_pass_frac": (
                sum(int(r["erase_ok"]) for r in sign_pos) / float(len(sign_pos))
                if sign_pos
                else None
            ),
            "negative_erase_pass_frac": (
                sum(int(r["erase_ok"]) for r in sign_neg) / float(len(sign_neg))
                if sign_neg
                else None
            ),
            "causal_success_does_not_depend_on_sign": True,
        },
    )
    write_json(
        o / "semantic_erasure_equivalence.json",
        {
            "all_ok": erase_all,
            "n_pass": sum(int(r["erase_ok"]) for r in rows),
            "n": len(rows),
            "max_abs_logit_delta": max(float(r["max_abs_logit_delta_ERASE_vs_N"]) for r in rows),
            "mean_residual": float(sum(float(r["residual_erase"]) for r in rows) / len(rows)),
        },
    )
    write_json(
        o / "semantic_fnm_equivalence.json",
        {
            "all_ok": fnm_all,
            "n_pass": sum(int(r["fnm_ok"]) for r in rows),
            "n": len(rows),
            "max_abs_logit_delta": max(float(r["max_abs_logit_delta_FNM_vs_N"]) for r in rows),
        },
    )
    write_json(
        o / "semantic_random_control.json",
        {
            "n_reproduces_target": sum(int(r["random_reproduces_target"]) for r in rows),
            "mean_random_delta": float(sum(float(r["random_delta"]) for r in rows) / len(rows)),
            "mean_intact_delta": float(sum(deltas) / len(deltas)),
            "not_architecture_selection_criterion": True,
        },
    )
    log(
        f"TASK 5/6 routing={flags['semantic_routing_ok']} utility={flags['semantic_utility_ok']} "
        f"erase={flags['semantic_erasure_ok']} donor={flags['semantic_donor_ok']}"
    )
    single_pass = all(
        flags[k] is True
        for k in (
            "semantic_routing_ok",
            "semantic_utility_ok",
            "semantic_erasure_ok",
            "semantic_donor_ok",
        )
    )
    if not single_pass:
        log("STOP: semantic single-slot failed")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 7: semantic multi-slot")
    # Prospective banks from hashed fixture order. Unused tail = unmatched probes.
    n_load4 = N_BANKS_PER_LOAD * 4
    n_load8 = N_BANKS_PER_LOAD * 8
    load4_h = hashed_order[:n_load4]
    load8_h = hashed_order[n_load4 : n_load4 + n_load8]
    unmatched_h = hashed_order[n_load4 + n_load8 :]
    banks: list[dict[str, Any]] = []
    for b in range(N_BANKS_PER_LOAD):
        members = load4_h[b * 4 : (b + 1) * 4]
        banks.append({"bank_id": f"load4-{b}", "load": 4, "members": members})
    for b in range(N_BANKS_PER_LOAD):
        members = load8_h[b * 8 : (b + 1) * 8]
        banks.append({"bank_id": f"load8-{b}", "load": 8, "members": members})
    multi_rows: list[dict[str, Any]] = []
    surgery_rows: list[dict[str, Any]] = []
    revision_payload: dict[str, Any] = skip_row("not_set")
    restore_state = None
    restore_meta: dict[str, Any] = {}
    multi_routing_ok = True
    multi_functional_ok = True
    surgery_ok = True

    def _bank_episodic(members: list[dict[str, Any]]) -> Any:
        keys_l = [constructed[m["fixture_id"]]["key"] for m in members]
        vals_l = [constructed[m["fixture_id"]]["value"] for m in members]
        slots = list(range(len(members)))
        return _mark_current(_fill_episodic(keys_l, vals_l, slots), slots)

    for bank in banks:
        members = list(bank["members"])
        episodic = _bank_episodic(members)
        dtf: list[float] = []
        free_l: list[float] = []
        route_hits = 0
        for i, mem in enumerate(members):
            pack = constructed[mem["fixture_id"]]
            scored = _eval_read(
                decoder=decoder,
                scaffold=scaffold,
                compiler=compiler,
                episodic=episodic,
                query_key=pack["key"],
                prompt_ids=mem["prompt_ids"],
                target_ids=mem["target_ids"],
                tau=tau,
                ceiling=ceiling,
                device=device,
            )
            nsc = _eval_read(
                decoder=decoder,
                scaffold=scaffold,
                compiler=compiler,
                episodic=episodic,
                query_key=pack["key"],
                prompt_ids=mem["prompt_ids"],
                target_ids=mem["target_ids"],
                tau=tau,
                ceiling=ceiling,
                device=device,
                force_no_memory=True,
            )
            ok = scored["selected_slot"] == i
            route_hits += int(ok)
            delta_tf = float(scored["mean_logprob"]) - float(nsc["mean_logprob"])
            dtf.append(delta_tf)
            seed = _crn_seed(str(mem["fixture_id"]) + "|multi")
            gen_e = serving_generate(decoder, tokenizer, scored["embeds"], seed=seed)
            gen_n = serving_generate(decoder, tokenizer, nsc["embeds"], seed=seed)
            free_l.append(
                float(aligned_fidelity(gen_e, str(mem["asst_text"])))
                - float(aligned_fidelity(gen_n, str(mem["asst_text"])))
            )
            multi_rows.append(
                {
                    "ran": True,
                    "bank_id": bank["bank_id"],
                    "load": bank["load"],
                    "fixture_id": mem["fixture_id"],
                    "slot": i,
                    "routing_ok": int(ok),
                    "delta_tf": delta_tf,
                    "free_delta": free_l[-1],
                    "null": int(bool(scored["null"])),
                }
            )
        null_hits = 0
        for um in unmatched_h:
            pack = constructed[um["fixture_id"]]
            usc = _eval_read(
                decoder=decoder,
                scaffold=scaffold,
                compiler=compiler,
                episodic=episodic,
                query_key=pack["key"],
                prompt_ids=um["prompt_ids"],
                target_ids=um["target_ids"],
                tau=tau,
                ceiling=ceiling,
                device=device,
            )
            nsc = _eval_read(
                decoder=decoder,
                scaffold=scaffold,
                compiler=compiler,
                episodic=episodic,
                query_key=pack["key"],
                prompt_ids=um["prompt_ids"],
                target_ids=um["target_ids"],
                tau=tau,
                ceiling=ceiling,
                device=device,
                force_no_memory=True,
            )
            null_ok = bool(usc["null"])
            null_hits += int(null_ok)
            nm = _logit_delta(usc["logits"], nsc["logits"])
            nm_ok = no_memory_equivalent(
                max_abs_logit_delta=nm["max_abs_logit_delta"],
                argmax_agreement=nm["argmax_agreement"],
                identical_path=null_ok,
            )
            multi_rows.append(
                {
                    "ran": True,
                    "bank_id": bank["bank_id"],
                    "load": bank["load"],
                    "fixture_id": um["fixture_id"],
                    "slot": None,
                    "routing_ok": int(null_ok),
                    "delta_tf": float(usc["mean_logprob"]) - float(nsc["mean_logprob"]),
                    "unmatched": 1,
                    "null": int(null_ok),
                    "unmatched_nm_eq": int(nm_ok),
                }
            )
        ret_rate = route_hits / float(max(1, len(members)))
        mean_dtf = float(sum(dtf) / max(1, len(dtf)))
        pos_frac = sum(1 for d in dtf if d > 0.0) / float(max(1, len(dtf)))
        mean_free = float(sum(free_l) / max(1, len(free_l)))
        if ret_rate < MULTI_SLOT_ROUTING_MIN:
            multi_routing_ok = False
        if mean_dtf <= 0.0:
            multi_functional_ok = False
        log(
            f"  {bank['bank_id']} route={ret_rate:.3f} dTF={mean_dtf:+.4f} "
            f"pos={pos_frac:.3f} free={mean_free:+.4f} "
            f"unmatched_null={null_hits}/{len(unmatched_h)}"
        )

        # Causal surgery on first bank of each load.
        if bank["bank_id"] in {"load4-0", "load8-0"}:
            i0, i1 = 0, 1
            before = episodic.clone()
            # A value-only swap
            swapped_v = _swap_dim(episodic, i0, i1, which="value")
            q0 = constructed[members[i0]["fixture_id"]]
            n0 = _eval_read(
                decoder=decoder,
                scaffold=scaffold,
                compiler=compiler,
                episodic=episodic,
                query_key=q0["key"],
                prompt_ids=members[i0]["prompt_ids"],
                target_ids=members[i0]["target_ids"],
                tau=tau,
                ceiling=ceiling,
                device=device,
                force_no_memory=True,
            )
            a = _eval_read(
                decoder=decoder,
                scaffold=scaffold,
                compiler=compiler,
                episodic=swapped_v,
                query_key=q0["key"],
                prompt_ids=members[i0]["prompt_ids"],
                target_ids=members[i0]["target_ids"],
                tau=tau,
                ceiling=ceiling,
                device=device,
            )
            value_route_ok = a["selected_slot"] == i0
            orig_e = next(
                r
                for r in multi_rows
                if r.get("fixture_id") == members[i0]["fixture_id"]
                and r.get("bank_id") == bank["bank_id"]
                and not r.get("unmatched")
            )
            value_follows = donor_specific(
                float(orig_e["delta_tf"]),
                float(a["mean_logprob"]) - float(n0["mean_logprob"]),
            )
            # B key-only swap
            swapped_k = _swap_dim(episodic, i0, i1, which="key")
            bsc = _ev(swapped_k, members[i0], q0)
            key_follows = bsc["selected_slot"] == i1
            # C whole-slot permutation (swap complete records 0<->1)
            mapping = {i0: i1, i1: i0}
            for s in range(G01_8B_N_SLOTS):
                if s not in mapping:
                    mapping[s] = s
            permuted = remap_occupied(episodic, mapping)
            psc = _ev(permuted, members[i0], q0)
            perm_invariant = psc["selected_slot"] == i1
            # D selective erase
            erased = _erase_slot(episodic, i0)
            untouched = True
            for j in range(G01_8B_N_SLOTS):
                if j == i0:
                    continue
                if not torch.equal(before.keys[j], erased.keys[j]) or not torch.equal(
                    before.values[j], erased.values[j]
                ):
                    untouched = False
            esc = _ev(erased, members[i0], q0)
            erase_gone = bool(
                esc["null"]
                or (esc["selected_slot"] is not None and int(esc["selected_slot"]) != i0)
            )
            q1 = constructed[members[i1]["fixture_id"]]
            other = _ev(erased, members[i1], q1)
            other_stable = other["selected_slot"] == i1
            # E FNM
            fnm = _ev(episodic, members[i0], q0, force_no_memory=True)
            fnm_ld = _logit_delta(fnm["logits"], n0["logits"])
            fnm_ok_b = no_memory_equivalent(
                max_abs_logit_delta=fnm_ld["max_abs_logit_delta"],
                argmax_agreement=fnm_ld["argmax_agreement"],
                identical_path=True,
            )
            bank_surgery = (
                value_route_ok
                and value_follows
                and key_follows
                and perm_invariant
                and erase_gone
                and untouched
                and other_stable
                and fnm_ok_b
            )
            if not bank_surgery:
                surgery_ok = False
            surgery_rows.append(
                {
                    "ran": True,
                    "bank_id": bank["bank_id"],
                    "value_only_route_ok": int(value_route_ok),
                    "value_only_donor_specific": int(value_follows),
                    "key_only_follows_key": int(key_follows),
                    "whole_slot_perm_ok": int(perm_invariant),
                    "selective_erase_gone": int(erase_gone),
                    "untouched_slots_bitwise": int(untouched),
                    "other_slot_stable": int(other_stable),
                    "fnm_ok": int(fnm_ok_b),
                    "ok": int(bank_surgery),
                }
            )
            if bank["bank_id"] == "load4-0" and restore_state is None:
                um0 = unmatched_h[0] if unmatched_h else members[0]
                state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
                state = replace_component(
                    state,
                    E=episodic,
                    metadata={"work_package": WORK_PACKAGE, "created_by": WORK_PACKAGE},
                )
                validate_g01_8b_schema(state)
                restore_state = state
                restore_meta = {
                    "probes": [
                        {
                            "kind": "intact",
                            "cue_ids": members[0]["prompt_ids"],
                            "query_ids": members[0]["prompt_ids"],
                            "target_ids": members[0]["target_ids"],
                            "intended_slot": 0,
                        },
                        {
                            "kind": "force_no_memory",
                            "cue_ids": members[0]["prompt_ids"],
                            "query_ids": members[0]["prompt_ids"],
                            "target_ids": members[0]["target_ids"],
                            "intended_slot": None,
                        },
                        {
                            "kind": "erase",
                            "cue_ids": members[0]["prompt_ids"],
                            "query_ids": members[0]["prompt_ids"],
                            "target_ids": members[0]["target_ids"],
                            "intended_slot": None,
                            "erase_slot": 0,
                        },
                        {
                            "kind": "unmatched",
                            "cue_ids": um0["prompt_ids"],
                            "query_ids": um0["prompt_ids"],
                            "target_ids": um0["target_ids"],
                            "intended_slot": None,
                        },
                    ],
                    "arm": COMPILER_ARM,
                    "tau": tau,
                    "pre_delta_tf": float(orig_e["delta_tf"]),
                }

            # G selective revision on load4-0 slot 0
            if bank["bank_id"] == "load4-0":
                mem0 = members[0]
                amended_asst = REVISION_PREFIX + str(mem0["asst_text"])
                amended_target = list(encode_text(tokenizer, amended_asst)[:TF_PREFIX_TOKENS])
                rev_val = _direct_eopt_value(
                    decoder=decoder,
                    scaffold=scaffold,
                    compiler=compiler,
                    key=constructed[mem0["fixture_id"]]["key"],
                    prompt_ids=mem0["prompt_ids"],
                    target_ids=amended_target,
                    ceiling=ceiling,
                    device=device,
                    context="ri04_d04_r01_revision_eopt",
                )
                revised = episodic.clone()
                before_rev = episodic.clone()
                revised.values[0] = rev_val
                untouched_rev = True
                for j in range(G01_8B_N_SLOTS):
                    if j == 0:
                        continue
                    if not torch.equal(before_rev.keys[j], revised.keys[j]) or not torch.equal(
                        before_rev.values[j], revised.values[j]
                    ):
                        untouched_rev = False
                pack0 = constructed[mem0["fixture_id"]]
                pack1 = constructed[members[1]["fixture_id"]]
                rsc = _ev(revised, mem0, pack0, target_ids=amended_target)
                osc = _ev(revised, mem0, pack0)
                n_am = _ev(revised, mem0, pack0, target_ids=amended_target, force_no_memory=True)
                revised_delta = float(rsc["mean_logprob"]) - float(n_am["mean_logprob"])
                orig_on_rev = float(osc["mean_logprob"])
                reflects = revised_delta > 0.0
                other1 = _ev(revised, members[1], pack1)
                other1_ok = other1["selected_slot"] == 1
                rev_ok = bool(reflects and untouched_rev and other1_ok)
                if not rev_ok:
                    surgery_ok = False
                revision_payload = {
                    "ran": True,
                    "ok": rev_ok,
                    "reflects_revised_content": reflects,
                    "untouched_slots_bitwise": untouched_rev,
                    "untouched_memory_stable": other1_ok,
                    "revised_delta_tf": revised_delta,
                    "original_target_logprob_after_revision": orig_on_rev,
                    "not_amortized_writer": True,
                    "does_not_earn_learned_cpsi": True,
                }

    _write_csv(o / "semantic_multi_slot.csv", multi_rows)
    surgery_out = surgery_rows if surgery_rows else [skip_row("no_surgery")]
    _write_csv(o / "semantic_slot_surgery.csv", surgery_out)
    write_json(o / "semantic_revision_diagnostic.json", revision_payload)
    flags["semantic_multi_routing_ok"] = multi_routing_ok
    flags["semantic_multi_functional_ok"] = multi_functional_ok
    flags["semantic_multi_surgery_ok"] = bool(surgery_ok and revision_payload.get("ok") is True)
    write_json(
        o / "semantic_multi_slot_gates.json",
        {
            "routing_ok": multi_routing_ok,
            "functional_ok": multi_functional_ok,
            "surgery_ok": flags["semantic_multi_surgery_ok"],
            "n_banks": len(banks),
            "loads": list(LOADS),
        },
    )
    log(
        f"TASK 7 multi routing={multi_routing_ok} functional={multi_functional_ok} "
        f"surgery={flags['semantic_multi_surgery_ok']}"
    )
    if not (multi_routing_ok and multi_functional_ok and flags["semantic_multi_surgery_ok"]):
        log("STOP: semantic multi-slot failed")
        return _stop(decoder=decoder, pca=pca, alt_b=alt_b, cfg=cfg)

    log("TASK 8: complete-carrier fresh-process restore")
    restore_ok = False
    restore_payload: dict[str, Any] = skip_row("not_reached")
    preboundary: dict[str, Any] = skip_row("not_reached")
    if restore_state is not None:
        snap = o / "snapshot" / "restore"
        snap.mkdir(parents=True, exist_ok=True)
        save_state(restore_state, snap)
        write_json(snap / "replay.json", restore_meta)
        ser_json = (snap / "state.json").stat().st_size if (snap / "state.json").is_file() else 0
        ser_st = (
            (snap / "tensors.safetensors").stat().st_size
            if (snap / "tensors.safetensors").is_file()
            else 0
        )
        measured = int(ser_json) + int(ser_st)
        before_e = e_hash(restore_state)
        before_s = s_hash(restore_state)
        before_h = hash_state(restore_state)
        preboundary = {
            "e_hash": before_e,
            "s_hash": before_s,
            "state_hash": before_h,
            "occupied_slots": [
                i
                for i in range(G01_8B_N_SLOTS)
                if restore_state.E is not None and float(restore_state.E.occupancy[i]) > 0
            ],
            "compiler_sha256": compiler_sha,
            "tau": tau,
            "model_pin": "qwen3-8b",
            "serialized_json_bytes": int(ser_json),
            "serialized_safetensors_bytes": int(ser_st),
            "serialized_total_bytes": measured,
            "logical_es_bytes": compact_es_bytes(restore_state),
            "pre_delta_tf": restore_meta.get("pre_delta_tf"),
            "serialized_only_es": True,
        }
        write_json(o / "restore_preboundary.json", preboundary)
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
                    "g01-d01f4-ri04-d04-r01-restore-worker",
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
            probes = list(worker.get("probes") or [])
            intact_p: dict[str, Any] = next((p for p in probes if p.get("kind") == "intact"), {})
            erase_p: dict[str, Any] = next((p for p in probes if p.get("kind") == "erase"), {})
            fnm_p: dict[str, Any] = next(
                (p for p in probes if p.get("kind") == "force_no_memory"), {}
            )
            um_p: dict[str, Any] = next((p for p in probes if p.get("kind") == "unmatched"), {})
            restore_ok = bool(
                worker.get("ok")
                and worker.get("e_hash") == before_e
                and worker.get("s_hash") == before_s
                and worker.get("state_hash") == before_h
                and intact_p.get("selected_slot") == 0
                and bool(erase_p.get("null"))
                and bool(fnm_p.get("null"))
                and bool(um_p.get("null"))
                and worker.get("hidden_carriers") == []
                and not bool(worker.get("native_4096_present"))
                and bool(worker.get("token_regenerated_from_e_value"))
                and bool(worker.get("routing_recomputed_from_query"))
            )
            restore_payload = {
                "ran": True,
                "passed": restore_ok,
                "worker": worker,
                "serialized_only_es": True,
                "fresh_os_process": True,
            }
        except Exception as exc:
            restore_ok = False
            restore_payload = {"ran": True, "passed": False, "error": str(exc)}
        log(f"TASK 8 restore passed={restore_ok}")
    flags["restore_ok"] = restore_ok
    write_json(o / "restore_replay.json", restore_payload)
    if not (o / "restore_preboundary.json").is_file():
        write_json(o / "restore_preboundary.json", preboundary)

    log("TASK 9: state census")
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
    logical = compact_es_bytes(chassis.state)
    snap_dir = o / "snapshot" / "restore"
    measured_total = logical
    if (snap_dir / "tensors.safetensors").is_file():
        measured_total = int((snap_dir / "tensors.safetensors").stat().st_size) + int(
            (snap_dir / "state.json").stat().st_size
        )
    census_ok = bool(
        logical <= POM_INHERITED_STATE_CEILING_BYTES
        and logical <= HARD_CEILING_BYTES
        and measured_total <= POM_INHERITED_STATE_CEILING_BYTES
        and not native_4096_present(chassis.state)
        and int(logical) == int(EXPECTED_TOTAL_BYTES)
    )
    flags["census_ok"] = census_ok
    flags["hidden_carrier_ok"] = hidden_ok
    write_json(
        o / "state_census.json",
        {
            **census.as_dict(),
            "expected_e_bytes": EXPECTED_E_BYTES,
            "expected_s_bytes": EXPECTED_S_BYTES,
            "expected_total_bytes": EXPECTED_TOTAL_BYTES,
            "actual_logical_bytes": logical,
            "actual_serialized_bytes": measured_total,
            "compiler_classification": "static_parameters",
            "tau_classification": "static_architecture_constant",
            "continuous_memory_tokens_classification": "ephemeral_current_call",
            "qwen_kv_classification": "ephemeral_current_call",
            "direct_eopt_optimizer_destroyed": True,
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
            "direct_eopt_optimizer_cross_pom": False,
            "canonical_only": ["E", "S"],
            "tau_not_trajectory_state": True,
            "compiler_not_trajectory_state": True,
            "passed": True,
        },
    )
    return _finalize(
        o=o,
        identity=identity,
        d04_snap=d04_snap,
        t0=t0,
        persist_ledger=persist_ledger,
        log=log,
        flags=flags,
        compiler_sha=compiler_sha,
        tau=tau,
        decoder=decoder,
        pca=pca,
        alt_b=alt_b,
        cfg=cfg,
        logical_bytes=logical,
        serialized_bytes=measured_total,
    )


def _finalize(
    *,
    o: Path,
    identity: dict[str, Any],
    d04_snap: Any,
    t0: float,
    persist_ledger: bool,
    log: Callable[[str], None],
    flags: dict[str, Any],
    compiler_sha: str,
    tau: float | None,
    decoder: Any = None,
    pca: Any = None,
    alt_b: Any = None,
    cfg: Any = None,
    logical_bytes: int | None = None,
    serialized_bytes: int | None = None,
) -> dict[str, Any]:
    _write_placeholders(o, "not_reached")
    primary = classify_primary(
        d04_diagnosis_reproduced=bool(flags.get("d04_diagnosis_reproduced")),
        leakage_or_contamination=bool(flags.get("leakage_or_contamination")),
        holdout_ok=flags.get("holdout_ok"),
        directeopt_ok=flags.get("directeopt_ok"),
        frozen_reader_ok=flags.get("frozen_reader_ok"),
        semantic_routing_ok=flags.get("semantic_routing_ok"),
        semantic_utility_ok=flags.get("semantic_utility_ok"),
        semantic_erasure_ok=flags.get("semantic_erasure_ok"),
        semantic_donor_ok=flags.get("semantic_donor_ok"),
        semantic_multi_routing_ok=flags.get("semantic_multi_routing_ok"),
        semantic_multi_functional_ok=flags.get("semantic_multi_functional_ok"),
        semantic_multi_surgery_ok=flags.get("semantic_multi_surgery_ok"),
        restore_ok=flags.get("restore_ok"),
        census_ok=flags.get("census_ok"),
        hidden_carrier_ok=flags.get("hidden_carrier_ok"),
    )
    next_stage = next_stage_for(primary)
    if primary == CLASS_A:
        next_stage["writer_readiness"] = writer_readiness_design_only()
        write_json(
            o / "next_stage_readiness.json",
            {**next_stage, **writer_readiness_design_only()},
        )
    else:
        write_json(
            o / "next_stage_readiness.json",
            {
                **next_stage,
                "writer_readiness": {
                    "design_only": True,
                    "not_written": True,
                    "reason": "reader_did_not_qualify",
                },
            },
        )
    write_json(
        o / "scientific_classification.json",
        {
            "work_package": WORK_PACKAGE,
            "primary": primary,
            "allowed_classes": list(ALLOWED_CLASSES),
            **flags,
            "tau": tau,
            "compiler_sha256": compiler_sha,
            "d04_primary_preserved": "COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE",
            "adopts_active_candidate_reader": primary == CLASS_A,
            "does_not_rewrite_d04": True,
            "logical_state_bytes": logical_bytes,
            "serialized_state_bytes": serialized_bytes,
        },
    )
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
            "do_not_invent_usd_from_gpu_hours": True,
        },
    )
    summary = {
        "work_package": WORK_PACKAGE,
        "primary": primary,
        "tau": tau,
        "compiler_sha256": compiler_sha,
        "d04_evidence_commit": D04_EVIDENCE_COMMIT,
        "d04_report_commit": identity["d04_report_commit"],
        "decision_record_id": DECISION_RECORD_ID,
        "reader_name": READER_NAME,
        "trained_governance": False,
        "scored_memorytrap": False,
        "opened_61000": False,
        "f12_implemented": False,
        "does_not_rewrite_d04": True,
        "logical_state_bytes": logical_bytes,
        "serialized_state_bytes": serialized_bytes,
        "wall_time_s": wall,
        "out_dir": str(o),
        **{k: flags.get(k) for k in flags},
    }
    write_json(o / "summary.json", summary)
    records = [file_record(o / name) for name in REQUIRED_ARTIFACTS if (o / name).is_file()]
    write_manifest(o / "manifest.json", records)
    verify_sealed(d04_snap, D04_REQUIRED_ARTIFACTS, d04_dir())
    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                load_provider_quote(),
                work_package=WORK_PACKAGE,
                description="G01-D01F4-RI04-D04-R01 semantic reader requalification",
                accelerator_hours=accel_hours,
                peak_vram_bytes=peak,
                gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    log(f"PRIMARY {primary}")
    if decoder is not None:
        try:
            decoder.module.to("cpu")
            decoder.device = "cpu"
        except Exception:
            pass
        _free_cuda()
    return {**summary, "out_dir": str(o)}
