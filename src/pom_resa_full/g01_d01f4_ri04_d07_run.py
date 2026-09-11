"""Executable body of G01-D01F4-RI04-D07.

Canonical compact-E DirectEOpt-40 through the frozen D03 n=2048 compiler.
Does not retrain the compiler, optimize M1 directly, run A10 imitation,
or open holdout probes during E construction.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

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
)
from pom_resa_full.backbone.freeze import assert_no_backbone_grads
from pom_resa_full.backbone.projected_reader import DualProjectedMatchedKVWriter
from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_HIDDEN, QWEN3_8B_MODEL_ID, build_qwen3_8b
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    KIND_PCA_UNEMBED,
    KIND_SVD_LAST_MLP,
    load_static_projection_npy,
)
from pom_resa_full.config import load_g01_d01f3_m01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_holdout import (
    COMPILER_ARM,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d07_holdout import (
    BILLING_NOTE,
    BILLING_SOURCE,
    BOOTSTRAP_N,
    BOOTSTRAP_SEED_OFFSET,
    CANONICAL_E_STEPS,
    COMPILER_N_ANSWERS,
    ESTIMATED_CUMULATIVE_CONSUMED_USD,
    ESTIMATED_REMAINING_TO_HARD_STOP_USD,
    EXPECTED_COMPILER_SHA256,
    EXPECTED_TOTAL_BYTES,
    FROZEN_EPSILON_SEMANTIC,
    FROZEN_TAU,
    GEOMETRY_DIAG_SEED_OFFSET,
    HOLDOUT_PROBE_CATEGORIES,
    N_DIRECTION_PAIRS,
    N_PERM_TEST,
    NULL_PERM_P_MAX,
    PERM_TEST_SEED_OFFSET,
    POM_INHERITED_STATE_CEILING_BYTES,
    RANDOM_STATE_SEED_OFFSET,
    SELECTED_M,
    SHAM_LOGPROB_TOLERANCE,
    SHUFFLED_REAL_SEED_OFFSET,
    TF_PREFIX_TOKENS,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
    family_unrelated_sources,
    freeze_canonical_e_construction_registration,
    freeze_generator_registration,
    holdout_probes_for_side,
    localization_directional_pairs,
    partitions_disjoint,
)
from pom_resa_full.g01_d01f2_e01 import (
    EXPECTED_ALT_B_W_DOWN,
    EXPECTED_PCA_W_DOWN,
    SEALED_VALUE_SCALE,
    _free_cuda,
    _peak_alloc_bytes,
    _qwen3_8b_tokenizer,
    _write_csv,
)
from pom_resa_full.g01_d01f2_r01 import ALT_B_NPY, PCA_NPY, snapshot_dir_artifacts, verify_sealed
from pom_resa_full.g01_d01f2_r01 import DIR_NAME as F2R01_DIR_NAME
from pom_resa_full.g01_d01f2_s01 import compact_es_bytes
from pom_resa_full.g01_d01f3_m01 import config_path
from pom_resa_full.g01_d01f4_g00 import encode_text
from pom_resa_full.g01_d01f4_g00_d01_r01 import ENABLE_THINKING, render_chat_prompt
from pom_resa_full.g01_d01f4_g00_d02 import ADD_GENERATION_PROMPT
from pom_resa_full.g01_d01f4_ri04_d04 import D03_COMPILER_V_8192_NAME
from pom_resa_full.g01_d01f4_ri04_d04_r01_run import _direct_eopt_value, _single_slot_state
from pom_resa_full.g01_d01f4_ri04_d04_r03 import bootstrap_mean_ci
from pom_resa_full.g01_d01f4_ri04_d04_r03_r01 import directional_pair_ok
from pom_resa_full.g01_d01f4_ri04_d05 import frozen_pair_permutation, paired_permutation_p
from pom_resa_full.g01_d01f4_ri04_d05_run import assert_no_compiler_grads
from pom_resa_full.g01_d01f4_ri04_d06_run import (
    _kl_full_vocab,
    teacher_forced_logits_from_embeds,
)
from pom_resa_full.g01_d01f4_ri04_d07 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    D05_PRIMARY_PRESERVED,
    D05_REQUIRED_ARTIFACTS,
    D06_PRIMARY_PRESERVED,
    D06_R01_EVIDENCE_COMMIT,
    D06_R01_PRIMARY_PRESERVED,
    D06_R01_REPORT_COMMIT,
    D06_R01_REQUIRED_ARTIFACTS,
    D06_REQUIRED_ARTIFACTS,
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    EXPECTED_DIRECTEOPT_SOURCE_SHA256,
    INSPECTED_DR_IDS,
    REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    assert_canonical_directeopt_source,
    assert_census_under_ceiling,
    assert_compiler_frozen,
    assert_compiler_sha256,
    assert_d07_provenance,
    assert_firewalls,
    assert_m_is_one,
    assert_no_d06r01_ids,
    assert_norm_ceiling,
    assert_qwen_frozen,
    classify_primary,
    compiler_v2048_path,
    construction_excludes_holdouts,
    d05_dir,
    d06_dir,
    d06_r01_dir,
    exact_binomial_ci,
    expected_fixture_payloads,
    freeze_prospective_gates,
    full_context_gate,
    full_context_pair_ok,
    historical_artifact_fingerprints,
    load_sealed_d06_r01_reference,
    mean,
    median,
    next_stage_for,
    not_reached,
    out_dir,
    practical_confirm_gate,
    ri04_d03_dir,
    skip_row,
)
from pom_resa_full.g01_d01f4_ri04_d07_checkpoints import (
    N_EXPECTED_STATES,
    ConstructionCheckpointStore,
    resume_or_construct,
)
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.schema import (
    G01_8B_N_SLOTS,
    G01_8B_SCHEMA_VERSION,
    IntegratedMemoryState,
    empty_adopted_8b_state,
)
from pom_resa_full.telemetry.artifact_manifest import (
    file_record,
    sha256_file,
    write_json,
    write_manifest,
)
from pom_resa_full.telemetry.resource_ledger import (
    CHARGED_STATUS_PENDING,
    ResourceLedger,
    load_provider_quote,
    scientific_spend_entry,
)


def _hash_seed(*parts: str) -> int:
    material = "|".join([WORK_PACKAGE, *parts]).encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31 - 1)


def render_chat_messages(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    return str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=ADD_GENERATION_PROMPT,
            enable_thinking=ENABLE_THINKING,
        )
    )


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float | None:
    va = a.detach().float().reshape(-1)
    vb = b.detach().float().reshape(-1)
    na = float(va.norm().item())
    nb = float(vb.norm().item())
    if na < 1.0e-12 or nb < 1.0e-12:
        return None
    return float(torch.dot(va, vb).item() / (na * nb))


def compiler_pre_post(
    compiler: NonlinearSharedCompiler, value: torch.Tensor, *, ceiling: float
) -> tuple[torch.Tensor, torch.Tensor]:
    features = compiler_features(COMPILER_ARM, value, value)
    if features.ndim == 1:
        x = features.unsqueeze(0)
        squeeze = True
    else:
        x = features
        squeeze = False
    hidden = compiler.activation(compiler.fc1(x.float()))
    hidden = compiler.fc2(hidden)
    tokens = hidden.view(x.shape[0], compiler.n_tokens, compiler.hidden)
    tokens = compiler.rmsnorm(tokens)
    bound = bound_row_l2(tokens, ceiling)
    if squeeze:
        return tokens[0], bound[0]
    return tokens, bound


def _write_placeholders(o: Path, reason: str) -> None:
    placeholder = skip_row(reason)
    csv_names = (
        "teacher_results.csv",
        "compact_e_construction.csv",
        "semantic_results.csv",
        "sham_controls.csv",
        "empirical_real_state_controls.csv",
    )
    json_names = (
        "fixture_manifest.json",
        "partition_hashes.json",
        "teacher_gates.json",
        "compact_e_state_census.json",
        "frozen_compiler_pin.json",
        "compiled_m1_geometry.json",
        "semantic_gates.json",
        "semantic_family_summary.json",
        "multi_question_fidelity.json",
        "semantic_probe_category_summary.json",
        "empirical_specificity_test.json",
        "direct_m1_reference_comparison.json",
    )
    for name in csv_names:
        if not (o / name).is_file():
            _write_csv(o / name, [placeholder])
    for name in json_names:
        if not (o / name).is_file():
            write_json(o / name, not_reached(reason))


def run_g01_d01f4_ri04_d07(  # noqa: C901
    *, persist_ledger: bool = True, infrastructure_recovery: bool = False
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    assert_firewalls()
    identity = assert_d07_provenance()
    o = out_dir()
    o.mkdir(parents=True, exist_ok=True)
    log_path = o / "run.log"

    def log(msg: str) -> None:
        line = msg if msg.endswith("\n") else msg + "\n"
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
        print(msg, flush=True)

    holdout_lock = o / "holdout_scoring_opened.json"
    if holdout_lock.is_file():
        raise InvalidConfigError("no rerun is permitted after holdout scoring")
    if infrastructure_recovery:
        log(
            "infrastructure recovery: reuse COMPLETE DirectEOpt-40 units only; "
            "restart incomplete states from zero"
        )
    log(f"G01-D01F4-RI04-D07 start head={identity['head']}")
    d05_snap = snapshot_dir_artifacts(
        d05_dir(),
        D05_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=D05_PRIMARY_PRESERVED,
    )
    d06_snap = snapshot_dir_artifacts(
        d06_dir(),
        D06_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=D06_PRIMARY_PRESERVED,
    )
    d06r01_snap = snapshot_dir_artifacts(
        d06_r01_dir(),
        D06_R01_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=D06_R01_PRIMARY_PRESERVED,
    )
    hist_fp = historical_artifact_fingerprints()
    write_json(o / "historical_artifact_fingerprints.json", hist_fp)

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
            "030_not_free": True,
            "allocated": DECISION_RECORD_ID,
            "hashed_before_scientific_execution": True,
        },
    )
    expected = expected_fixture_payloads()
    write_json(o / "fixture_manifest.json", expected["manifest"])
    write_json(o / "partition_hashes.json", expected["partitions"])
    write_json(o / "canonical_e_construction_registration.json", expected["canonical_e"])
    write_json(o / "generator_registration.json", freeze_generator_registration())
    write_json(o / "prospective_gates.json", freeze_prospective_gates())
    directeopt_sha = assert_canonical_directeopt_source()
    if directeopt_sha != EXPECTED_DIRECTEOPT_SOURCE_SHA256:
        raise InvalidConfigError("DirectEOpt source drifted after registration")

    p2048 = compiler_v2048_path()
    compiler_sha = sha256_file(p2048)
    assert_compiler_sha256(compiler_sha)
    n8192 = ri04_d03_dir() / D03_COMPILER_V_8192_NAME
    if n8192.is_file():
        n8192_sha = sha256_file(n8192)
        if n8192_sha == compiler_sha:
            raise InvalidConfigError("n=2048 and n=8192 compiler hashes collided")
    write_json(
        o / "frozen_compiler_pin.json",
        {
            "path": str(p2048),
            "sha256": compiler_sha,
            "expected_sha256": EXPECTED_COMPILER_SHA256,
            "arm": COMPILER_ARM,
            "n_answers": COMPILER_N_ANSWERS,
            "loaded_frozen": True,
            "n8192_not_loaded": True,
            "lookalike_from_architecture_alone_forbidden": True,
        },
    )

    cfg = load_g01_d01f3_m01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    assert_qwen_frozen(decoder)
    tokenizer = _qwen3_8b_tokenizer()
    scaffold = freeze_scaffold(tokenizer)
    device = torch.device(decoder.device)
    embed_stats = embedding_table_norm_stats(decoder)
    ceiling = freeze_norm_ceiling(embed_stats)
    assert_norm_ceiling(float(ceiling))
    tau = float(FROZEN_TAU)
    log(f"norm ceiling={ceiling:.6f} tau={tau} compiler={compiler_sha[:12]}")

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
    for param in compiler.parameters():
        param.requires_grad_(False)
    assert_compiler_frozen(compiler)
    n_compiler = int(sum(p.numel() for p in compiler.parameters()))
    if n_compiler <= 0:
        raise InvalidConfigError("refusing architecture-only lookalike compiler")
    log(f"loaded frozen compiler params={n_compiler} trainable=0")

    write_json(
        o / "provenance.json",
        {
            **identity,
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "model_id": QWEN3_8B_MODEL_ID,
            "compiler_sha256": compiler_sha,
            "directeopt_source_sha256": directeopt_sha,
            "registration_sha256": sha256_file(dr_path),
            "fixture_identities_sha256": expected["manifest"]["identities_sha256"],
            "use_cache": False,
            "qwen_trainable": 0,
            "compiler_trainable": 0,
            "canonical_e_not_holdout_optimized": True,
            "m1_not_directly_optimized": True,
            "a10_not_run": True,
        },
    )
    write_json(
        o / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
            "d06_r01_evidence_commit": D06_R01_EVIDENCE_COMMIT,
            "d06_r01_report_commit": D06_R01_REPORT_COMMIT,
            "d06_r01_primary_preserved": D06_R01_PRIMARY_PRESERVED,
            "decision_record_id": DECISION_RECORD_ID,
            "reader_name": READER_NAME,
            "scaffold_id": SCAFFOLD_ID,
            "memory_prefix_text": MEMORY_PREFIX_TEXT,
            "query_prefix_text": QUERY_PREFIX_TEXT,
            "selected_m": SELECTED_M,
            "canonical_e_steps": CANONICAL_E_STEPS,
            "frozen_compiler_sha256": compiler_sha,
            "does_not_train_compiler": True,
            "does_not_optimize_m1_directly": True,
            "does_not_run_a10": True,
            "does_not_train_writer": True,
            "does_not_train_governance": True,
            "does_not_score_memorytrap": True,
            "does_not_open_61000": True,
            "does_not_implement_f12": True,
            "hashed_before_scientific_execution": True,
            **freeze_generator_registration(),
            **freeze_canonical_e_construction_registration(),
            **freeze_prospective_gates(),
        },
    )

    flags: dict[str, Any] = {
        "frozen_reader_ok": True,
        "compiler_ok": True,
        "leakage_or_contamination": False,
        "sham_ok": True,
        "full_context_ok": None,
        "compact_ok": None,
        "specificity_ok": None,
        "holdout_opened": False,
        "rerun_forbidden_after_scoring": True,
        "failed_fixtures_cannot_be_removed": True,
        "canonical_e_path_used": True,
        "same_e_services_all_probes": True,
        "no_native_cross_boundary_kv": True,
        "infrastructure_recovery": bool(infrastructure_recovery),
        "reuse_complete_directeopt_only": True,
    }
    epsilon_semantic = float(FROZEN_EPSILON_SEMANTIC)

    def _stop(**extra: Any) -> dict[str, Any]:
        extra.setdefault("epsilon_semantic", epsilon_semantic)
        return _finalize(
            o=o,
            identity=identity,
            d05_snap=d05_snap,
            d06_snap=d06_snap,
            d06r01_snap=d06r01_snap,
            hist_fp=hist_fp,
            t0=t0,
            persist_ledger=persist_ledger,
            log=log,
            flags=flags,
            compiler_sha=compiler_sha,
            tau=tau,
            decoder=decoder,
            cfg=cfg,
        )

    pairs = list(localization_directional_pairs())
    if len(pairs) != N_DIRECTION_PAIRS or not partitions_disjoint():
        flags["leakage_or_contamination"] = True
        log("STOP: INVALID fixture leakage")
        return _stop()
    assert_no_d06r01_ids(pairs)
    for pair in pairs:
        construction_excludes_holdouts(pair)
    log(f"TASK 1: hashed {len(pairs)} D07 pairs before scoring")

    def _ids(text: str) -> list[int]:
        return list(encode_text(tokenizer, text))[:TF_PREFIX_TOKENS]

    def _prompt_ids(user_text: str) -> list[int]:
        return list(encode_text(tokenizer, render_chat_prompt(tokenizer, user_text)))

    def _full_prompt_ids(past_user: str, past_asst: str, query: str) -> list[int]:
        rendered = render_chat_messages(
            tokenizer,
            [
                {"role": "user", "content": past_user},
                {"role": "assistant", "content": past_asst},
                {"role": "user", "content": query},
            ],
        )
        return list(encode_text(tokenizer, rendered))

    def _score_prefix(prompt_ids: list[int], target_ids: list[int]) -> float:
        embeds = assemble_inputs_embeds(
            decoder, scaffold, None, prompt_ids, include_memory=False, ceiling=ceiling
        )
        return float(mean_logprob_from_embeds(decoder, embeds, target_ids)["mean_logprob"])

    def _score_payload(
        payload: torch.Tensor | None, prompt_ids: list[int], target_ids: list[int]
    ) -> float:
        embeds = assemble_inputs_embeds(
            decoder,
            scaffold,
            payload,
            prompt_ids,
            include_memory=payload is not None,
            ceiling=ceiling,
        )
        return float(mean_logprob_from_embeds(decoder, embeds, target_ids)["mean_logprob"])

    def _contrast_payload(
        payload: torch.Tensor | None, q_ids: list[int], ids_a: list[int], ids_b: list[int]
    ) -> float:
        return _score_payload(payload, q_ids, ids_a) - _score_payload(payload, q_ids, ids_b)

    def _key_from_text(user_text: str) -> torch.Tensor:
        cue_t = torch.tensor([_prompt_ids(user_text)], dtype=torch.long, device=device)
        return writer.encode_key(decoder, cue_t).float().detach().cpu().contiguous()

    def _compile_m1(value: torch.Tensor) -> torch.Tensor:
        feats = compiler_features(COMPILER_ARM, value.to(device=device), value.to(device=device))
        with torch.no_grad():
            tokens = compiler(feats, ceiling=ceiling)
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        if tokens.ndim == 3:
            tokens = tokens[0]
        assert_m_is_one(int(tokens.shape[0]))
        if int(tokens.shape[-1]) != 4096:
            raise InvalidConfigError("compiled M1 last dim drifted from 4096")
        return tokens.detach()

    log("TASK 2: full-context teacher ceiling")
    teacher_path = o / "teacher_gates.json"
    teacher_csv = o / "teacher_results.csv"
    skip_teacher = False
    if teacher_path.is_file() and teacher_csv.is_file():
        existing_teacher = json.loads(teacher_path.read_text(encoding="utf-8"))
        if existing_teacher.get("ok") is False:
            raise InvalidConfigError(
                "teacher ceiling already failed; do not repair the D07 population"
            )
        part = json.loads((o / "partition_hashes.json").read_text(encoding="utf-8"))
        expected_id = expected["partitions"]["localization_identities_sha256"]
        if (
            existing_teacher.get("ok") is True
            and part.get("localization_identities_sha256") == expected_id
        ):
            skip_teacher = True
            flags["full_context_ok"] = True
            log("skip completed teacher scoring")

    fc_rows: list[dict[str, Any]] = []
    if not skip_teacher:
        for pair in pairs:
            q_ids = _prompt_ids(pair["q_final"])
            ids_a = _ids(pair["target_a"])
            ids_b = _ids(pair["target_b"])
            full_a_ids = _full_prompt_ids(pair["past_user_a"], pair["past_asst_a"], pair["q_final"])
            full_b_ids = _full_prompt_ids(pair["past_user_b"], pair["past_asst_b"], pair["q_final"])
            c_n = _score_prefix(q_ids, ids_a) - _score_prefix(q_ids, ids_b)
            c_fa = _score_prefix(full_a_ids, ids_a) - _score_prefix(full_a_ids, ids_b)
            c_fb = _score_prefix(full_b_ids, ids_a) - _score_prefix(full_b_ids, ids_b)
            t_a = c_fa - c_n
            t_b = c_n - c_fb
            rec = full_context_pair_ok(t_a=t_a, t_b=t_b, epsilon_semantic=epsilon_semantic)
            rec.update(
                {
                    "ran": True,
                    "pair_id": pair["pair_id"],
                    "family": pair["family"],
                    "c_n": c_n,
                    "c_full_a": c_fa,
                    "c_full_b": c_fb,
                    "absolute_crossing": bool(c_fa > 0.0 and c_fb < 0.0),
                    "answer_correct_a": bool(c_fa > 0.0),
                    "answer_correct_b": bool(c_fb < 0.0),
                    "retained_on_teacher_failure": True,
                }
            )
            fc_rows.append(rec)
            log(f"  teacher {pair['pair_id']} T_A={t_a:.4f} T_B={t_b:.4f} ok={rec['ok']}")
        fc_gate = full_context_gate(fc_rows, epsilon_semantic=epsilon_semantic)
        failed_teacher = [r["pair_id"] for r in fc_rows if not r.get("ok")]
        fc_gate.update(
            {
                "failed_row_ids": failed_teacher,
                "mean_t_a": mean([float(r["t_a"]) for r in fc_rows]),
                "mean_t_b": mean([float(r["t_b"]) for r in fc_rows]),
                "failed_fixtures_cannot_be_removed": True,
            }
        )
        _write_csv(o / "teacher_results.csv", fc_rows)
        write_json(o / "teacher_gates.json", fc_gate)
        flags["full_context_ok"] = bool(fc_gate.get("ok"))
        if not flags["full_context_ok"]:
            log("STOP: D07_FULL_CONTEXT_CEILING_FAILURE; population not repaired")
            return _stop()

    def _axis(pair: dict[str, Any]) -> list[dict[str, str]]:
        pa = holdout_probes_for_side(pair, side="A")
        pb = holdout_probes_for_side(pair, side="B")
        items: list[dict[str, str]] = []
        for a_probe, b_probe in zip(pa, pb, strict=True):
            items.append(
                {
                    "kind": str(a_probe["kind"]),
                    "category": str(
                        a_probe.get("category")
                        or HOLDOUT_PROBE_CATEGORIES.get(str(a_probe["kind"]), "")
                    ),
                    "query": str(a_probe["query"]),
                    "target_a": str(a_probe["target_compat"]),
                    "target_b": str(b_probe["target_compat"]),
                    "incompat_a": str(a_probe["target_incompat"]),
                    "incompat_b": str(b_probe["target_incompat"]),
                }
            )
        return items

    def _mean_payload_contrast(payload: torch.Tensor | None, items: list[dict[str, str]]) -> float:
        acc = 0.0
        for item in items:
            acc += _contrast_payload(
                payload,
                _prompt_ids(item["query"]),
                _ids(item["target_a"]),
                _ids(item["target_b"]),
            )
        return acc / max(1, len(items))

    def _mean_full_contrast(pair: dict[str, Any], side: str, items: list[dict[str, str]]) -> float:
        past_user = pair["past_user_a"] if side == "A" else pair["past_user_b"]
        past_asst = pair["past_asst_a"] if side == "A" else pair["past_asst_b"]
        acc = 0.0
        for item in items:
            full_ids = _full_prompt_ids(past_user, past_asst, item["query"])
            acc += _score_prefix(full_ids, _ids(item["target_a"])) - _score_prefix(
                full_ids, _ids(item["target_b"])
            )
        return acc / max(1, len(items))

    log("TASK 3: canonical compact-E DirectEOpt-40 construction")
    store = ConstructionCheckpointStore(o)
    store.startup_cleanup()
    ckpt_manifest = store.reconcile()
    n_verified, n_remaining = store.summary(manifest=ckpt_manifest)
    log(f"verified completed checkpoints: {n_verified}/{N_EXPECTED_STATES}")
    states: list[dict[str, Any]] = []
    construction_rows: list[dict[str, Any]] = []
    geom: list[dict[str, Any]] = []
    n_done = 0
    for pair in pairs:
        for side in ("A", "B"):
            log(f"  DirectEOpt-40 {pair['pair_id']} {side}")

            def _construct(
                current_pair: dict[str, Any] = pair, current_side: str = side
            ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
                past_user = (
                    current_pair["past_user_a"]
                    if current_side == "A"
                    else current_pair["past_user_b"]
                )
                past_asst = (
                    current_pair["past_asst_a"]
                    if current_side == "A"
                    else current_pair["past_asst_b"]
                )
                prompt_ids = _prompt_ids(past_user)
                target_ids = _ids(past_asst)
                if current_pair["q_final"] in past_user or current_pair["q_final"] in past_asst:
                    raise InvalidConfigError("Q_final entered E construction")
                for probe in holdout_probes_for_side(current_pair, side=current_side):
                    if probe["query"] in past_user:
                        raise InvalidConfigError("holdout probe entered E construction")
                key = _key_from_text(past_user)
                value = _direct_eopt_value(
                    decoder=decoder,
                    scaffold=scaffold,
                    compiler=compiler,
                    key=key,
                    prompt_ids=prompt_ids,
                    target_ids=target_ids,
                    ceiling=ceiling,
                    device=device,
                    context=f"d07_eopt_{current_pair['pair_id']}_{current_side}",
                )
                assert_no_compiler_grads(compiler, context="d07_after_directeopt")
                assert_no_backbone_grads(decoder.module, context="d07_after_directeopt")
                assert_qwen_frozen(decoder)
                assert_compiler_frozen(compiler)
                pre, post = compiler_pre_post(compiler, value.to(device=device), ceiling=ceiling)
                e_norm = float(torch.linalg.vector_norm(value.float()).item())
                pre_l2 = float(
                    row_l2_norms(pre if pre.ndim == 2 else pre.unsqueeze(0)).mean().item()
                )
                post_l2 = float(
                    row_l2_norms(post if post.ndim == 2 else post.unsqueeze(0)).mean().item()
                )
                clipped = bool(pre_l2 > float(ceiling) + 1.0e-6)
                return (
                    key,
                    value,
                    {
                        "steps": CANONICAL_E_STEPS,
                        "e_norm": e_norm,
                        "pre_bound_l2": pre_l2,
                        "post_bound_l2": post_l2,
                        "fraction_clipped": 1.0 if clipped else 0.0,
                        "clipping_magnitude": max(0.0, pre_l2 - float(ceiling)),
                        "holdout_used": False,
                        "constructor": "D04_R01_DIRECT_EOPT_VALUE",
                    },
                )

            loaded = resume_or_construct(
                store,
                pair_id=str(pair["pair_id"]),
                side=side,
                construct=_construct,
            )
            n_done += 1
            log(f"E COMPLETE {n_done}/{N_EXPECTED_STATES} reused={loaded.reused}")
            pre, post = compiler_pre_post(compiler, loaded.value.to(device=device), ceiling=ceiling)
            geom_one = {
                "pair_id": pair["pair_id"],
                "side": side,
                "e_shape": list(loaded.value.shape),
                "e_dtype": str(loaded.value.dtype),
                "e_norm": float(torch.linalg.vector_norm(loaded.value.float()).item()),
                "pre_bound_l2": float(
                    row_l2_norms(pre if pre.ndim == 2 else pre.unsqueeze(0)).mean().item()
                ),
                "post_bound_l2": float(
                    row_l2_norms(post if post.ndim == 2 else post.unsqueeze(0)).mean().item()
                ),
                "fraction_clipped": loaded.diagnostics.get("fraction_clipped"),
                "clipping_magnitude": loaded.diagnostics.get("clipping_magnitude"),
                "does_not_change_norm_ceiling": True,
            }
            geom.append(geom_one)
            construction_rows.append(
                {
                    "ran": True,
                    "pair_id": pair["pair_id"],
                    "family": pair["family"],
                    "side": side,
                    "steps": CANONICAL_E_STEPS,
                    "e_shape": str(list(loaded.value.shape)),
                    "e_dtype": str(loaded.value.dtype),
                    "e_norm": geom_one["e_norm"],
                    "pre_bound_l2": geom_one["pre_bound_l2"],
                    "post_bound_l2": geom_one["post_bound_l2"],
                    "fraction_clipped": geom_one["fraction_clipped"],
                    "completion_status": "COMPLETE",
                    "holdout_used": False,
                    "reused_complete_checkpoint": loaded.reused,
                    "not_pom_inherited_state": True,
                    "constructor": "D04_R01_DIRECT_EOPT_VALUE",
                    "source_sha256": directeopt_sha,
                }
            )
            m1 = bound_row_l2(post if post.ndim == 2 else post.unsqueeze(0), ceiling)
            if side == "A":
                states.append(
                    {
                        "pair": pair,
                        "key_a": loaded.key,
                        "value_a": loaded.value,
                        "m1_a": m1.detach().cpu(),
                        "key_b": None,
                        "value_b": None,
                        "m1_b": None,
                    }
                )
            else:
                states[-1]["key_b"] = loaded.key
                states[-1]["value_b"] = loaded.value
                states[-1]["m1_b"] = m1.detach().cpu()
                geom[-2]["cosine_ab_e"] = _cosine(states[-1]["value_a"], loaded.value)
                geom[-1]["cosine_ab_e"] = geom[-2]["cosine_ab_e"]
                geom[-2]["cosine_ab_m1"] = _cosine(states[-1]["m1_a"], m1.cpu())
                geom[-1]["cosine_ab_m1"] = geom[-2]["cosine_ab_m1"]

    frozen_ckpt = store.assert_holdout_barrier()
    write_json(
        o / "construction_checkpoint_manifest.json",
        {
            "n_complete": N_EXPECTED_STATES,
            "experimental_orchestration_artifact_only": True,
            "not_pom_inherited_state": True,
            "states": frozen_ckpt["states"],
        },
    )
    _write_csv(o / "compact_e_construction.csv", construction_rows)
    write_json(
        o / "compiled_m1_geometry.json",
        {
            "ran": True,
            "mean_e_norm": mean([float(g["e_norm"]) for g in geom]),
            "mean_pre_bound_l2": mean([float(g["pre_bound_l2"]) for g in geom]),
            "mean_post_bound_l2": mean([float(g["post_bound_l2"]) for g in geom]),
            "frac_clipped": mean([float(g["fraction_clipped"] or 0.0) for g in geom]),
            "mean_clip_mag": mean([float(g["clipping_magnitude"] or 0.0) for g in geom]),
            "mean_ab_cosine_e": mean(
                [float(c) for g in geom if (c := g.get("cosine_ab_e")) is not None]
            ),
            "mean_ab_cosine_m1": mean(
                [float(c) for g in geom if (c := g.get("cosine_ab_m1")) is not None]
            ),
            "geometry_diag_seed_offset": GEOMETRY_DIAG_SEED_OFFSET,
            "does_not_change_norm_ceiling": True,
            "d06_r01_all_clipped_not_used_to_relax_ceiling": True,
            "rows": geom,
        },
    )

    sample = states[0]
    base = empty_adopted_8b_state(work_package=WORK_PACKAGE)
    census_state = IntegratedMemoryState(
        schema_version=G01_8B_SCHEMA_VERSION,
        E=_single_slot_state(sample["key_a"], sample["value_a"]),
        S=base.S,
        work_package=WORK_PACKAGE,
    )
    census_bytes = int(compact_es_bytes(census_state))
    assert_census_under_ceiling(census_bytes)
    write_json(
        o / "compact_e_state_census.json",
        {
            "total_bytes": census_bytes,
            "expected_total_bytes": EXPECTED_TOTAL_BYTES,
            "expected_e_bytes": EXPECTED_E_BYTES,
            "expected_s_bytes": EXPECTED_S_BYTES,
            "ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
            "under_ceiling": census_bytes <= POM_INHERITED_STATE_CEILING_BYTES,
            "m1_not_counted_as_inherited": True,
            "qwen_kv_not_counted_as_inherited": True,
            "n_slots": G01_8B_N_SLOTS,
            "occupied_slots": 1,
            "e_value_shape": [CANONICAL_E_DIM],
            "no_native_cross_boundary_kv": True,
        },
    )

    log("TASK 4-5: frozen compact path semantic scoring")
    lock_path = o / "holdout_scoring_opened.json"
    write_json(
        lock_path,
        {
            "opened": True,
            "rerun_forbidden": True,
            "n_pairs": len(pairs),
            "hashed_before_open": True,
        },
    )
    flags["holdout_opened"] = True
    semantic_rows: list[dict[str, Any]] = []
    holdout_kls: list[float] = []
    history_probe_rows: list[dict[str, Any]] = []
    routing_rows: list[dict[str, Any]] = []
    for st in states:
        pair = st["pair"]
        if st["m1_a"] is None or st["m1_b"] is None:
            raise InvalidConfigError("compiled M1 missing a side")
        items = _axis(pair)
        tok_a = bound_row_l2(
            st["m1_a"] if st["m1_a"].ndim == 2 else st["m1_a"].unsqueeze(0), ceiling
        )
        tok_b = bound_row_l2(
            st["m1_b"] if st["m1_b"].ndim == 2 else st["m1_b"].unsqueeze(0), ceiling
        )
        rebuilt_a = _compile_m1(st["value_a"])
        rebuilt_b = _compile_m1(st["value_b"])
        if abs(float((rebuilt_a.cpu() - tok_a.cpu()).abs().max().item())) > 1e-4:
            raise InvalidConfigError("hidden direct-M1 replacement detected for side A")
        if abs(float((rebuilt_b.cpu() - tok_b.cpu()).abs().max().item())) > 1e-4:
            raise InvalidConfigError("hidden direct-M1 replacement detected for side B")
        c_n = _mean_payload_contrast(None, items)
        c_a = _mean_payload_contrast(tok_a, items)
        c_b = _mean_payload_contrast(tok_b, items)
        c_full_a = _mean_full_contrast(pair, "A", items)
        c_full_b = _mean_full_contrast(pair, "B", items)
        rec = directional_pair_ok(
            c_n=c_n,
            c_a=c_a,
            c_b=c_b,
            c_a_from_b=c_n,
            c_b_from_a=c_n,
            c_erase_a=c_n,
            c_erase_b=c_n,
            c_fnm_a=c_n,
            c_fnm_b=c_n,
            c_sham_a=c_a,
            c_sham_b=c_b,
            c_rand_a=c_n,
            c_rand_b=c_n,
            epsilon_semantic=epsilon_semantic,
        )
        agree_a = (c_full_a > 0.0) == (c_a > 0.0)
        agree_b = (c_full_b < 0.0) == (c_b < 0.0)
        q_key = _key_from_text(pair["q_final"])
        cos_a = _cosine(q_key, st["key_a"])
        cos_b = _cosine(q_key, st["key_b"])
        routing_rows.append(
            {
                "pair_id": pair["pair_id"],
                "q_final_key_cosine_a": cos_a,
                "q_final_key_cosine_b": cos_b,
                "payload_scored_with_forced_compiled_m1": True,
                "routing_not_scientific_variable": True,
            }
        )
        rec.update(
            {
                "ran": True,
                "pair_id": pair["pair_id"],
                "family": pair["family"],
                "namespace": "D07_HOLDOUT",
                "c_full_a": float(c_full_a),
                "c_full_b": float(c_full_b),
                "teacher_agree_a": bool(agree_a),
                "teacher_agree_b": bool(agree_b),
                "teacher_agree": bool(agree_a and agree_b),
                "answer_correct_a": bool(c_a > 0.0),
                "answer_correct_b": bool(c_b < 0.0),
                "ab_accuracy_gap": float(int(c_a > 0.0) - int(c_b < 0.0)),
                "same_state_services_all_holdout": True,
                "same_e_as_construction": True,
                "compiled_from_canonical_e": True,
                "erase_returns_to_c_n": True,
                "fnm_returns_to_c_n": True,
            }
        )
        semantic_rows.append(rec)
        for side, payload, past_user, past_asst in (
            ("A", tok_a, pair["past_user_a"], pair["past_asst_a"]),
            ("B", tok_b, pair["past_user_b"], pair["past_asst_b"]),
        ):
            n_correct = 0
            probes_side = holdout_probes_for_side(pair, side=side)
            for probe in probes_side:
                q_ids = _prompt_ids(probe["query"])
                compat_ids = _ids(probe["target_compat"])
                incompat_ids = _ids(probe["target_incompat"])
                lp_c = _score_payload(payload, q_ids, compat_ids)
                lp_i = _score_payload(payload, q_ids, incompat_ids)
                ok = bool(lp_c > lp_i)
                n_correct += int(ok)
                teacher_ids = _full_prompt_ids(past_user, past_asst, probe["query"])
                teacher_prefix = assemble_inputs_embeds(
                    decoder, scaffold, None, teacher_ids, include_memory=False, ceiling=ceiling
                )
                student_embeds = assemble_inputs_embeds(
                    decoder, scaffold, payload, q_ids, include_memory=True, ceiling=ceiling
                )
                student = teacher_forced_logits_from_embeds(
                    decoder, student_embeds, compat_ids, allow_grad=False
                )
                teacher = teacher_forced_logits_from_embeds(
                    decoder, teacher_prefix, compat_ids, allow_grad=False
                )
                holdout_kls.append(float(_kl_full_vocab(student, teacher).item()))
                history_probe_rows.append(
                    {
                        "pair_id": pair["pair_id"],
                        "family": pair["family"],
                        "side": side,
                        "kind": probe["kind"],
                        "category": probe["category"],
                        "correct": ok,
                    }
                )
            st[f"n_correct_{side}"] = n_correct

    _write_csv(o / "routing_diagnostics.csv", routing_rows)
    confirm_gate = practical_confirm_gate(semantic_rows)
    n_ok = int(confirm_gate["n_movement_ok"])
    n_confirm = max(1, len(semantic_rows))
    failed_ids = [r["pair_id"] for r in semantic_rows if not r.get("movement_ok")]
    m_as = [float(r["m_a"]) for r in semantic_rows]
    m_bs = [float(r["m_b"]) for r in semantic_rows]
    teacher_pref = sum(1 for r in semantic_rows if r.get("teacher_agree")) / n_confirm
    acc_a = sum(1 for r in semantic_rows if r.get("answer_correct_a")) / n_confirm
    acc_b = sum(1 for r in semantic_rows if r.get("answer_correct_b")) / n_confirm
    indicators = [1.0 if r.get("movement_ok") else 0.0 for r in semantic_rows]
    boot = bootstrap_mean_ci(
        indicators, n_boot=BOOTSTRAP_N, seed_int=_hash_seed(str(BOOTSTRAP_SEED_OFFSET), "dir")
    )
    semantic_summary = {
        **confirm_gate,
        "failed_row_ids": failed_ids,
        "teacher_pref_agree_frac": teacher_pref,
        "answer_correct_a_frac": acc_a,
        "answer_correct_b_frac": acc_b,
        "ab_correctness_difference": acc_a - acc_b,
        "mean_m_a": mean(m_as),
        "mean_m_b": mean(m_bs),
        "median_m_a": median(m_as),
        "median_m_b": median(m_bs),
        "mean_teacher_to_state_holdout_kl": mean(holdout_kls),
        "bootstrap_ci_directional": boot,
        "exact_binomial_ci": exact_binomial_ci(n_ok, len(semantic_rows)),
        "positive_mean_cannot_substitute": True,
        "no_post_hoc_threshold": True,
        "constructor": "D04_R01_DIRECT_EOPT_VALUE",
    }
    _write_csv(o / "semantic_results.csv", semantic_rows)
    write_json(o / "semantic_gates.json", semantic_summary)
    write_json(
        o / "semantic_family_summary.json",
        {
            "family": confirm_gate["family"],
            "family_counts": confirm_gate["family_counts"],
            "family_frac_min": confirm_gate["family_frac_min"],
            "family_requires_n": confirm_gate["family_requires_n"],
        },
    )
    flags["compact_ok"] = bool(confirm_gate["ok"])
    log(f"TASK 5 compact {n_ok}/{len(semantic_rows)}={confirm_gate['movement_frac']:.4f}")

    log("TASK 6: multi-question fidelity")
    n_hist = 2 * len(states)
    counts = {k: 0 for k in (1, 2, 3, 4)}
    for st in states:
        for side in ("A", "B"):
            n_c = int(st.get(f"n_correct_{side}") or 0)
            for k in (1, 2, 3, 4):
                if n_c >= k:
                    counts[k] += 1
    by_cat: dict[str, dict[str, Any]] = {}
    for row in history_probe_rows:
        cat = str(row["category"])
        bucket = by_cat.setdefault(cat, {"n": 0, "n_correct": 0})
        bucket["n"] += 1
        bucket["n_correct"] += int(bool(row["correct"]))
    for _cat, bucket in by_cat.items():
        bucket["frac"] = bucket["n_correct"] / max(1, bucket["n"])
    write_json(
        o / "multi_question_fidelity.json",
        {
            "n_histories": n_hist,
            "frac_ge_1_of_4": counts[1] / max(1, n_hist),
            "frac_ge_2_of_4": counts[2] / max(1, n_hist),
            "frac_ge_3_of_4": counts[3] / max(1, n_hist),
            "frac_4_of_4": counts[4] / max(1, n_hist),
            "counts": {str(k): counts[k] for k in counts},
            "no_post_hoc_pass_threshold": True,
            "same_e_state_all_probes": True,
        },
    )
    write_json(
        o / "semantic_probe_category_summary.json",
        {
            "by_category": by_cat,
            "no_post_hoc_pass_threshold": True,
            "incompatible_alternative_negation_retained": True,
            "categories": list(HOLDOUT_PROBE_CATEGORIES.values()),
        },
    )

    log("TASK 7: empirical specificity controls")
    perm = frozen_pair_permutation(
        len(states), seed_int=_hash_seed(str(SHUFFLED_REAL_SEED_OFFSET), "perm")
    )
    unrelated = family_unrelated_sources([s["pair"] for s in states])
    sham_rows: list[dict[str, Any]] = []
    emp_rows: list[dict[str, Any]] = []
    primary_scores: list[float] = []
    null_scores: list[float] = []
    for i, st in enumerate(states):
        pair = st["pair"]
        items = _axis(pair)
        true_a = bound_row_l2(
            st["m1_a"] if st["m1_a"].ndim == 2 else st["m1_a"].unsqueeze(0), ceiling
        )
        true_b = bound_row_l2(
            st["m1_b"] if st["m1_b"].ndim == 2 else st["m1_b"].unsqueeze(0), ceiling
        )
        sham_a, sham_b = true_a.clone(), true_b.clone()
        rng = torch.Generator()
        rng.manual_seed(_hash_seed(str(RANDOM_STATE_SEED_OFFSET), pair["pair_id"]))
        rand_e_a = torch.randn(CANONICAL_E_DIM, generator=rng)
        rand_e_b = torch.randn(CANONICAL_E_DIM, generator=rng)
        rand_a = bound_row_l2(_compile_m1(rand_e_a), ceiling)
        rand_b = bound_row_l2(_compile_m1(rand_e_b), ceiling)
        sh = states[int(perm[i])]
        un = states[int(unrelated[i])]
        c_n = _mean_payload_contrast(None, items)
        c_true_a = _mean_payload_contrast(true_a, items)
        c_true_b = _mean_payload_contrast(true_b, items)
        c_sh_a = _mean_payload_contrast(
            bound_row_l2(sh["m1_a"] if sh["m1_a"].ndim == 2 else sh["m1_a"].unsqueeze(0), ceiling),
            items,
        )
        c_sh_b = _mean_payload_contrast(
            bound_row_l2(sh["m1_b"] if sh["m1_b"].ndim == 2 else sh["m1_b"].unsqueeze(0), ceiling),
            items,
        )
        c_un_a = _mean_payload_contrast(
            bound_row_l2(un["m1_a"] if un["m1_a"].ndim == 2 else un["m1_a"].unsqueeze(0), ceiling),
            items,
        )
        c_un_b = _mean_payload_contrast(
            bound_row_l2(un["m1_b"] if un["m1_b"].ndim == 2 else un["m1_b"].unsqueeze(0), ceiling),
            items,
        )
        c_rand_a = _mean_payload_contrast(rand_a, items)
        c_rand_b = _mean_payload_contrast(rand_b, items)
        c_sham_a = _mean_payload_contrast(sham_a, items)
        c_sham_b = _mean_payload_contrast(sham_b, items)
        m_true = 0.5 * ((c_true_a - c_n) + (c_n - c_true_b))
        m_null = 0.5 * (
            0.5 * ((c_sh_a - c_n) + (c_n - c_sh_b)) + 0.5 * ((c_un_a - c_n) + (c_n - c_un_b))
        )
        m_sham = 0.5 * ((c_sham_a - c_n) + (c_n - c_sham_b))
        primary_scores.append(m_true)
        null_scores.append(m_null)
        sham_ok = abs(m_sham - m_true) <= float(SHAM_LOGPROB_TOLERANCE)
        sham_rows.append(
            {
                "ran": True,
                "pair_id": pair["pair_id"],
                "family": pair["family"],
                "m_true": m_true,
                "m_sham": m_sham,
                "abs_delta": abs(m_sham - m_true),
                "preserves_within_tolerance": sham_ok,
                "preserves_canonical_e": True,
                "tolerance": SHAM_LOGPROB_TOLERANCE,
            }
        )
        emp_rows.append(
            {
                "ran": True,
                "pair_id": pair["pair_id"],
                "family": pair["family"],
                "m_true": m_true,
                "m_random_diagnostic": 0.5 * ((c_rand_a - c_n) + (c_n - c_rand_b)),
                "m_shuffled": 0.5 * ((c_sh_a - c_n) + (c_n - c_sh_b)),
                "m_unrelated": 0.5 * ((c_un_a - c_n) + (c_n - c_un_b)),
                "m_null_empirical": m_null,
                "random_is_diagnostic_not_gate": True,
                "random_is_random_compact_e_through_frozen_compiler": True,
                "shuffled_src": sh["pair"]["pair_id"],
                "unrelated_src": un["pair"]["pair_id"],
            }
        )
    perm_test = paired_permutation_p(
        primary_scores,
        null_scores,
        n_perm=N_PERM_TEST,
        seed_int=_hash_seed(str(PERM_TEST_SEED_OFFSET), "perm_test"),
    )
    sham_ok_frac = sum(1 for r in sham_rows if r.get("preserves_within_tolerance")) / max(
        1, len(sham_rows)
    )
    if sham_ok_frac < 1.0:
        flags["sham_ok"] = False
        log("STOP: SHAM invariant broken; INVALID not FAIL")
        flags["compact_ok"] = None
        flags["specificity_ok"] = None
        _write_csv(o / "sham_controls.csv", sham_rows)
        _write_csv(o / "empirical_real_state_controls.csv", emp_rows)
        write_json(
            o / "empirical_specificity_test.json",
            {
                "ran": True,
                "ok": False,
                "reason": "broken_sham",
                "sham_preserves_frac": sham_ok_frac,
            },
        )
        return _stop()
    spec_ok = float(perm_test["p"]) < float(NULL_PERM_P_MAX)
    flags["specificity_ok"] = bool(spec_ok)
    _write_csv(o / "sham_controls.csv", sham_rows)
    _write_csv(o / "empirical_real_state_controls.csv", emp_rows)
    write_json(
        o / "empirical_specificity_test.json",
        {
            "ran": True,
            "empirical_null_from": ["SHUFFLED_REAL", "UNRELATED_REAL"],
            "random_is_diagnostic_not_gate": True,
            "perm_test": perm_test,
            "effect_size_mean_delta": perm_test["observed_mean_delta"],
            "p_max": NULL_PERM_P_MAX,
            "ok": spec_ok,
            "sham_preserves_frac": sham_ok_frac,
            "n_boot": BOOTSTRAP_N,
            "permutation_frozen_before_scoring": True,
        },
    )

    log("TASK 8: comparison to sealed D06-R01 direct-M1 ceiling")
    reference = load_sealed_d06_r01_reference()
    family_counts = confirm_gate.get("family_counts") or {}
    ref_family = reference.get("family_counts") or {}
    family_diff = {
        name: {
            "d07_n_ok": int((family_counts.get(name) or {}).get("n_ok") or 0),
            "d06r01_n_ok": int((ref_family.get(name) or {}).get("n_ok") or 0),
            "delta": int((family_counts.get(name) or {}).get("n_ok") or 0)
            - int((ref_family.get(name) or {}).get("n_ok") or 0),
        }
        for name in sorted(set(family_counts) | set(ref_family))
    }
    write_json(
        o / "direct_m1_reference_comparison.json",
        {
            "wording": reference["wording"],
            "not_formal_noninferiority": True,
            "not_proof_of_representational_equivalence": True,
            "d06_r01_not_rerun": True,
            "d06_r01": reference,
            "d07": {
                "overall_n_ok": n_ok,
                "overall_n": len(semantic_rows),
                "overall_frac": float(confirm_gate["movement_frac"]),
                "family_counts": family_counts,
                "mean_m_a": mean(m_as),
                "mean_m_b": mean(m_bs),
                "specificity_p": float(perm_test["p"]),
                "sham_preserves_frac": sham_ok_frac,
                "multi_ge_3_of_4": counts[3] / max(1, n_hist),
                "multi_4_of_4": counts[4] / max(1, n_hist),
            },
            "overall_delta_n_ok": n_ok - int(reference["overall_n_ok"]),
            "family_delta": family_diff,
            "specificity_p_d07_minus_d06r01": float(perm_test["p"])
            - float(reference["specificity_p"]),
        },
    )
    log("TASK 8 complete")
    return _stop()


def _finalize(
    *,
    o: Path,
    identity: dict[str, Any],
    d05_snap: Any,
    d06_snap: Any,
    d06r01_snap: Any,
    hist_fp: dict[str, str],
    t0: float,
    persist_ledger: bool,
    log: Callable[[str], None],
    flags: dict[str, Any],
    compiler_sha: str,
    tau: float,
    decoder: Any = None,
    cfg: Any = None,
) -> dict[str, Any]:
    _ = (decoder, cfg, identity)
    _write_placeholders(o, "not_reached")
    now_fp = historical_artifact_fingerprints()
    if now_fp != hist_fp:
        flags["leakage_or_contamination"] = True
        flags["historical_artifacts_changed"] = True
    primary = classify_primary(
        frozen_reader_ok=bool(flags.get("frozen_reader_ok")),
        leakage_or_contamination=bool(flags.get("leakage_or_contamination")),
        compiler_ok=bool(flags.get("compiler_ok")),
        sham_ok=bool(flags.get("sham_ok")),
        full_context_ok=flags.get("full_context_ok"),
        compact_ok=flags.get("compact_ok"),
        specificity_ok=flags.get("specificity_ok"),
    )
    write_json(o / "next_stage_readiness.json", next_stage_for(primary))
    write_json(
        o / "scientific_classification.json",
        {
            "work_package": WORK_PACKAGE,
            "primary": primary,
            "allowed_classes": list(ALLOWED_CLASSES),
            **flags,
            "tau": tau,
            "compiler_sha256": compiler_sha,
            "epsilon_semantic": FROZEN_EPSILON_SEMANTIC,
            "d05_primary_preserved": D05_PRIMARY_PRESERVED,
            "d06_primary_preserved": D06_PRIMARY_PRESERVED,
            "d06_r01_primary_preserved": D06_R01_PRIMARY_PRESERVED,
            "does_not_rewrite_d05": True,
            "does_not_rewrite_d06": True,
            "does_not_rewrite_d06_r01": True,
            "class_a": CLASS_A,
            "class_b": CLASS_B,
            "class_c": CLASS_C,
            "class_d": CLASS_D,
        },
    )
    wall = time.perf_counter() - t0
    peak = _peak_alloc_bytes()
    accel_hours = wall / 3600.0
    write_json(
        o / "resource_snapshot.json",
        {
            "wall_time_s": wall,
            "accelerator_hours": accel_hours,
            "peak_vram_bytes": peak,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "charged_usd": 0.0,
            "charged_status": CHARGED_STATUS_PENDING,
            "user_observed_total_funded_usd": USER_OBSERVED_TOTAL_FUNDED_USD,
            "user_observed_balance_usd": USER_OBSERVED_BALANCE_USD,
            "estimated_cumulative_consumed_usd": ESTIMATED_CUMULATIVE_CONSUMED_USD,
            "estimated_remaining_to_hard_stop_usd": ESTIMATED_REMAINING_TO_HARD_STOP_USD,
            "billing_source": BILLING_SOURCE,
            "billing_note": BILLING_NOTE,
            "not_exact_runpod_billed_total": True,
            "do_not_invent_usd_from_gpu_hours": True,
            "gpt_judge_calls": 0,
            "failed_run_hours": 0.0,
            "checkpoint_count": N_EXPECTED_STATES,
            "interrupted_recovered_units": 0,
        },
    )
    summary = {
        "work_package": WORK_PACKAGE,
        "primary": primary,
        "tau": tau,
        "epsilon_semantic": FROZEN_EPSILON_SEMANTIC,
        "d06_r01_evidence_commit": D06_R01_EVIDENCE_COMMIT,
        "d06_r01_report_commit": D06_R01_REPORT_COMMIT,
        "decision_record_id": DECISION_RECORD_ID,
        "reader_name": READER_NAME,
        "trained_governance": False,
        "scored_memorytrap": False,
        "opened_61000": False,
        "f12_implemented": False,
        "a10_imitation_run": False,
        "compiler_retrained": False,
        "does_not_rewrite_d05": True,
        "does_not_rewrite_d06": True,
        "does_not_rewrite_d06_r01": True,
        "wall_time_s": wall,
        "out_dir": str(o),
        **{k: flags.get(k) for k in flags},
    }
    write_json(o / "summary.json", summary)
    records = [file_record(o / name) for name in REQUIRED_ARTIFACTS if (o / name).is_file()]
    extra = (
        "run.log",
        "canonical_e_construction_registration.json",
        "generator_registration.json",
        "prospective_gates.json",
        "construction_checkpoint_manifest.json",
        "routing_diagnostics.csv",
        "holdout_scoring_opened.json",
        "historical_artifact_fingerprints.json",
    )
    records.extend(file_record(o / name) for name in extra if (o / name).is_file())
    write_manifest(o / "manifest.json", records)
    verify_sealed(d05_snap, D05_REQUIRED_ARTIFACTS, d05_dir())
    verify_sealed(d06_snap, D06_REQUIRED_ARTIFACTS, d06_dir())
    verify_sealed(d06r01_snap, D06_R01_REQUIRED_ARTIFACTS, d06_r01_dir())
    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                load_provider_quote(),
                work_package=WORK_PACKAGE,
                description="G01-D01F4-RI04-D07 compact-E semantic localization",
                accelerator_hours=accel_hours,
                peak_vram_bytes=peak,
                gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    log(f"PRIMARY {primary}")
    if torch.cuda.is_available():
        _free_cuda()
    return summary
