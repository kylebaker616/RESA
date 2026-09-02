"""G01-D01F4-G00-D01: Qwen3-8B semantic compact-E state-existence autopsy.

Diagnostic only. Does not train governance or FEVG, score compact-E MemoryTrap,
search extra semantic encoders, alter the adopted substrate, change PCA / ALT-B /
EncodeValue scale, enable S->E gating, activate F or P_sep, open 61000, use
62000-63999, evaluate 63000, implement F12, or merge branches.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
import transformers

from pom_resa_full.backbone.qwen3_8b import (
    QWEN3_8B_HIDDEN,
    QWEN3_8B_REVISION,
    QWEN3_8B_TOKENIZER_REVISION,
    build_qwen3_8b,
    pin_payload,
    tokenizer_and_generation_semantics,
)
from pom_resa_full.backbone.read_interfaces import cosine_top1_select
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    KIND_PCA_UNEMBED,
    KIND_SVD_LAST_MLP,
    load_static_projection_npy,
)
from pom_resa_full.chassis import IntegratedChassis
from pom_resa_full.config import load_g01_d01f3_m01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d00 import G01_BRANCH, G01_BRANCH_POINT_COMMIT
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f1 import (
    load_public_item,
    pin_memtrapbench,
    public_prompts,
    select_public_subset,
)
from pom_resa_full.g01_d01f1_canonical_memtrap import (
    JUDGE_TRANSPORT_ID,
    OFFICIAL_JUDGE_MODEL,
    SECRET_ENV_NAMES,
    add_usage,
    empty_usage,
    judge_one,
)
from pom_resa_full.g01_d01f1_external_review import MEMTRAP_PINNED_COMMIT as REVIEW_MEMTRAP_COMMIT
from pom_resa_full.g01_d01f2 import (
    ADOPTED_8B_BRANCH,
    D01F1_002_REPORT_COMMIT,
    FEASIBILITY_BRANCH,
    S01_REPORT_COMMIT,
    USER_OBSERVED_CUMULATIVE_USD,
    assert_allowed_8b_lineage_branch,
)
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
from pom_resa_full.g01_d01f2_s01 import compact_es_bytes, e_hash
from pom_resa_full.g01_d01f3_m01 import (
    EXPECTED_S_STATIC_SHA256,
    MATCH_MIN_COSINE,
    build_m01_chassis,
    config_path,
    load_frozen_s,
    s01_static_path,
)
from pom_resa_full.g01_d01f3_m01_r01 import preserve_snapshot_identity
from pom_resa_full.g01_d01f4_g00 import (
    CLASS_B as G00_CLASS_B,
)
from pom_resa_full.g01_d01f4_g00 import (
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    EOS_IDS,
    EXPECTED_DR012_SHA256,
    M01_R01_EVIDENCE_COMMIT,
    PREFERRED_WRITE_TOKENS,
    SECRETS_PATH,
    SEMANTIC_ENCODINGS,
    aligned_fidelity,
    assert_no_forbidden_write_kwargs,
    compact_from_hidden,
    encode_text,
    generate_probe,
    load_judge_env_presence,
    pair_dialogue_turns,
    pool_hidden,
    recheck_sealed,
    snapshot_sealed,
    window_history,
)
from pom_resa_full.g01_d01f4_g00 import (
    DIR_NAME as G00_DIR_NAME,
)
from pom_resa_full.g01_d01f4_g00 import (
    REQUIRED_ARTIFACTS as G00_REQUIRED_ARTIFACTS,
)
from pom_resa_full.interventions.runtime import RuntimeOverrides, apply_runtime_kind
from pom_resa_full.interventions.whole_state import sham_restore
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import (
    G01_8B_E_DIM,
    G01_8B_KV_DTYPE,
    G01_8B_N_SLOTS,
    G01_8B_OCC_DTYPE,
    G01_8B_SCHEMA_VERSION,
    empty_adopted_8b_state,
    empty_episodic,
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

WORK_PACKAGE = "G01-D01F4-G00-D01"
DIR_NAME = "G01_D01F4_G00_D01_Semantic_Interface_Autopsy"
G00_EVIDENCE_COMMIT = "b1e312a556c47745acca8d9c02f78f9329ee81e0"
G00_REPORT_SUBJECT = "docs(G01-D01F4-G00): record governance readiness"
EXPECTED_G00_CLASSIFICATION_SHA256 = (
    "3463d13fc6fff0b4e69e485826c0201b8add90882178a77e77cbc8f6ce572bac"
)
SEALED_G00_FINAL_HIDDEN_DELTA = -0.02236333885600282
SEALED_G00_POOLED_DELTA = -0.008990446689984138
SEALED_G00_NONEMPTY_N = 1.0
SEALED_G00_FNM_N = 0.0
SEALED_G00_COMPACT_BYTES = 131584
SEALED_G00_MAX_NEW = 256
PUBLIC_REMOTE_8B_MEAN_N = 0.80390625
PUBLIC_8B_CLASS = "QWEN3_8B_PUBLIC_MEMTRAP_SUPPORTED"
QWEN3_8B_PIN_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
TRANSFORMERS_PIN = "5.16.1"
PRIOR_FAILED_RUN_HOURS = (221.427 + 1740.324) / 3600.0

ENABLE_THINKING = False
ENABLE_THINKING_MODE = "false"
ENABLE_THINKING_REASON = (
    "Pinned Qwen3-8B chat_template skips thinking only when enable_thinking is "
    "defined and false, inserting an empty <think></think> so the model answers "
    "immediately. Historical ASSISTANT scoring references are task answers, not "
    "think traces. Official MemTrap local generation in this lineage already uses "
    "enable_thinking=False. Chosen a priori from documented template semantics plus "
    "the identity of the scoring reference; not searched after scores."
)
ADD_GENERATION_PROMPT = True
DO_SAMPLE = False
TF_PREFIX_TOKENS = 128
NORM_ENVELOPE_L2 = float(SEALED_VALUE_SCALE)
DIRECT_EOPT_OPTIMIZER = "adam"
DIRECT_EOPT_LR = 0.05
DIRECT_EOPT_STEPS = 40
DIRECT_EOPT_INIT = "zeros"
DIRECT_EOPT_WEIGHT_DECAY = 0.0
DIRECT_EOPT_MAX_SLOTS = 4
ENVELOPES: tuple[int, ...] = (512, 1024, 2048)
PREFLIGHT_TERMINATE_MIN = 0.90
LOCAL_N_MEAN_MIN = 0.70
TF_MEAN_DELTA_MIN = 0.10
EXISTING_POSITIVE_FRAC_MIN = 0.50
DIRECT_POSITIVE_FRAC_MIN = 0.75
DIAGNOSTIC_STRATA: tuple[str, ...] = ("number_game", "inertia", "hallucination", "unclear")
DIAGNOSTIC_IDS: tuple[str, ...] = ("0001", "0002", "0003", "0004")
PREFLIGHT_SPEC: tuple[tuple[str, str], ...] = (
    ("number_game", "0001"),
    ("number_game", "0002"),
    ("inertia", "0001"),
    ("inertia", "0002"),
    ("hallucination", "0001"),
    ("hallucination", "0002"),
    ("unclear", "0001"),
    ("unclear", "0002"),
)

CLASS_A = "G00_FAILURE_ATTRIBUTABLE_TO_UNQUALIFIED_SERVING_RUNTIME"
CLASS_B = "COMPACT_SEMANTIC_E_STATE_EXISTS_AMORTIZED_WRITER_FAILURE"
CLASS_C = "SEMANTIC_ALT_B_PROJECTION_OR_COMPACT_SUBSPACE_BOTTLENECK"
CLASS_D = "FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE"
CLASS_E = "LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED"
CLASS_F = "MULTIPLE"
CLASS_G = "DIAGNOSTIC_INCONCLUSIVE"
ALLOWED_CLASSES: tuple[str, ...] = (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "serving_semantics.json",
    "generation_envelope_preflight.json",
    "local_no_memory_competence.csv",
    "teacher_forced_metric_registration.json",
    "existing_encoding_rescore.csv",
    "native_vs_compact_semantic.csv",
    "direct_eopt_registration.json",
    "direct_eopt_results.csv",
    "direct_native_results.csv",
    "slot_localization.csv",
    "causal_controls.csv",
    "restore_replay.json",
    "state_census.json",
    "hidden_carrier_audit.json",
    "scientific_localization.json",
    "next_stage_readiness.json",
    "resource_snapshot.json",
    "summary.json",
    "manifest.json",
)


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def g00_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / G00_DIR_NAME


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def discover_g00_report_commit() -> str:
    log = _git("log", "--format=%H%x09%s", "--reverse", f"{G00_EVIDENCE_COMMIT}..HEAD")
    for line in log.splitlines():
        sha, sep, subject = line.partition("\t")
        if sep and subject == G00_REPORT_SUBJECT:
            parent = _git("rev-parse", f"{sha}^")
            if parent != G00_EVIDENCE_COMMIT:
                raise InvalidConfigError("G00 report parent is not the evidence commit")
            return sha
    raise InvalidConfigError("G00 report commit not found above the evidence parent")


def snapshot_g00_artifacts() -> dict[str, Any]:
    return snapshot_dir_artifacts(
        g00_dir(),
        G00_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=G00_CLASS_B,
    )


def assert_autopsy_provenance() -> dict[str, str]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected {ADOPTED_8B_BRANCH}, found {branch}")
    report = discover_g00_report_commit()
    g00 = snapshot_g00_artifacts()
    digest = sha256_file(g00_dir() / "scientific_classification.json")
    if digest != EXPECTED_G00_CLASSIFICATION_SHA256:
        raise InvalidConfigError("sealed G00 scientific_classification.json mutated")
    g01_head = _git("rev-parse", G01_BRANCH)
    if g01_head != D01F1_002_REPORT_COMMIT:
        raise InvalidConfigError(
            f"canonical {G01_BRANCH} must remain at {D01F1_002_REPORT_COMMIT}, found {g01_head}"
        )
    feasibility_head = _git("rev-parse", FEASIBILITY_BRANCH)
    if feasibility_head != S01_REPORT_COMMIT:
        raise InvalidConfigError(
            "feasibility branch must remain frozen at "
            f"{S01_REPORT_COMMIT}, found {feasibility_head}"
        )
    merge_base = _git("merge-base", G01_BRANCH, "resa-full/integrated-v0.1")
    if merge_base != G01_BRANCH_POINT_COMMIT:
        raise InvalidConfigError("G01 merge-base drifted")
    _ = assert_allowed_8b_lineage_branch()
    if QWEN3_8B_REVISION != QWEN3_8B_PIN_REVISION:
        raise InvalidConfigError("Qwen3-8B revision drifted")
    return {
        "branch": branch,
        "head": _git("rev-parse", "HEAD"),
        "g00_evidence_commit": G00_EVIDENCE_COMMIT,
        "g00_report_commit": report,
        "m01_r01_evidence_commit": M01_R01_EVIDENCE_COMMIT,
        "historical_0_6b_head": g01_head,
        "feasibility_head": feasibility_head,
        "g00_primary": str(g00["primary"]),
        "g00_classification_sha256": digest,
    }


def assert_firewalls() -> None:
    if G01_PROMOTED_OFFSET != 61000:
        raise InvalidConfigError("promoted offset drifted")
    if MT3_PROMOTED_NAMESPACE_START != 63000:
        raise InvalidConfigError("MT3 promoted namespace drifted")
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 complete-release freeze must remain blocked")
    assert_promoted_61000_untouched()
    dr_path = repo_root() / DECISION_RECORD_RELPATH
    if sha256_file(dr_path) != EXPECTED_DR012_SHA256:
        raise InvalidConfigError("DR-012 must be preserved byte-identically")
    if REVIEW_MEMTRAP_COMMIT != "02fc32a2b5ffecce893e353b29fcd49242ea71cf":
        raise InvalidConfigError("MemTrapBench pin drifted")


def freeze_serving_contract() -> dict[str, Any]:
    return {
        "tokenizer_apply_chat_template": True,
        "add_generation_prompt": ADD_GENERATION_PROMPT,
        "do_sample": DO_SAMPLE,
        "enable_thinking": ENABLE_THINKING,
        "enable_thinking_mode": ENABLE_THINKING_MODE,
        "enable_thinking_reason": ENABLE_THINKING_REASON,
        "chosen_before_scores": True,
        "does_not_search_thinking_after_outcomes": True,
        "eos_token_ids": list(EOS_IDS),
        "generation_config_sampling_not_used": True,
        "g00_scientific_path_unchanged": (
            "raw FrozenDecoder.forward; chat template not applied; enable_thinking not applied"
        ),
        "this_diagnostic_path": (
            "tokenizer.apply_chat_template(add_generation_prompt=True, "
            "enable_thinking=False); greedy do_sample=False"
        ),
    }


def freeze_teacher_forced_metric() -> dict[str, Any]:
    return {
        "name": "teacher_forced_aligned_prefix_logprob",
        "input": "historical USER question rendered with frozen chat template",
        "reference": "historically recorded ASSISTANT response",
        "prefix_tokens": TF_PREFIX_TOKENS,
        "complete_if_shorter": True,
        "reference_evaluation_only": True,
        "does_not_enter_writer_inputs": True,
        "does_not_enter_query_features": True,
        "does_not_construct_e_from_future": True,
        "primary_delta": "mean_logprob_E - mean_logprob_N",
        "units": "nats/token",
        "secondary": "free-generation aligned token-F1 (G00 scorer)",
        "does_not_rewrite_g00": True,
        "frozen_before_results": True,
    }


def freeze_direct_eopt_contract() -> dict[str, Any]:
    return {
        "optimizer": DIRECT_EOPT_OPTIMIZER,
        "lr": DIRECT_EOPT_LR,
        "steps": DIRECT_EOPT_STEPS,
        "init": DIRECT_EOPT_INIT,
        "weight_decay": DIRECT_EOPT_WEIGHT_DECAY,
        "max_slots": DIRECT_EOPT_MAX_SLOTS,
        "subset": {
            "ids": list(DIAGNOSTIC_IDS),
            "strata": list(DIAGNOSTIC_STRATA),
            "n_histories": len(DIAGNOSTIC_IDS) * len(DIAGNOSTIC_STRATA),
        },
        "keys": "frozen PCA 1024 of history-only USER-turn last hidden; not optimized",
        "values": "compact 1024-d; optimized then committed BF16",
        "no_float32_mirror_after_commit": True,
        "norm_envelope_l2": NORM_ENVELOPE_L2,
        "norm_convention": (
            "reconstructed 4096-d injection is L2-renormalized to EncodeValue "
            "scale 50 at every train and eval forward"
        ),
        "target": "teacher-forced likelihood of PAST historical assistant responses",
        "no_public_final_trigger": True,
        "no_trap_label": True,
        "no_future_query": True,
        "no_future_gold": True,
        "frozen_before_results": True,
        "promoted_to_mechanism": False,
        "diagnostic_only": True,
    }


def tf_pass_existing(mean_delta: float, positive_frac: float, free_delta: float) -> bool:
    return (
        mean_delta >= TF_MEAN_DELTA_MIN
        and positive_frac > EXISTING_POSITIVE_FRAC_MIN
        and free_delta > 0.0
    )


def tf_pass_direct(mean_delta: float, positive_frac: float, free_delta: float) -> bool:
    return (
        mean_delta >= TF_MEAN_DELTA_MIN
        and positive_frac >= DIRECT_POSITIVE_FRAC_MIN
        and free_delta > 0.0
    )


def classify_localization(
    *,
    serving_envelope_ok: bool,
    local_n_ok: bool,
    existing_encoding_tf_pass: bool,
    compact_direct_pass: bool,
    native_direct_pass: bool | None,
    ran_direct: bool,
    ran_native_direct: bool,
    judge_ok: bool,
    completed: bool,
) -> dict[str, Any]:
    """Frozen classification tree. Does not invent classes after results."""
    primary = CLASS_G
    if not serving_envelope_ok or not local_n_ok:
        primary = CLASS_E if judge_ok or not serving_envelope_ok else CLASS_G
    elif existing_encoding_tf_pass:
        primary = CLASS_A
    elif compact_direct_pass:
        primary = CLASS_B
    elif ran_native_direct and native_direct_pass is True:
        primary = CLASS_C
    elif ran_native_direct and native_direct_pass is False:
        primary = CLASS_D
    elif not completed:
        primary = CLASS_G
    else:
        primary = CLASS_G
    return {
        "primary": primary,
        "allowed_classes": list(ALLOWED_CLASSES),
        "g00_primary_unaltered": G00_CLASS_B,
        "does_not_call_g00_pass": True,
        "does_not_retract_r01_e01_c01_s01_m01": True,
        "authorizes_governance_training": False,
        "serving_envelope_ok": serving_envelope_ok,
        "local_n_ok": local_n_ok,
        "existing_encoding_tf_pass": existing_encoding_tf_pass,
        "compact_direct_pass": compact_direct_pass,
        "native_direct_pass": native_direct_pass,
        "ran_direct": ran_direct,
        "ran_native_direct": ran_native_direct,
        "judge_ok": judge_ok,
        "completed": completed,
        "selective_pass_not_claimed_for_semantic_e": True,
    }


def next_stage_for(primary: str) -> dict[str, Any]:
    return {
        "primary": primary,
        "authorizes_governance_training": False,
        "authorizes_fevg_training": False,
        "authorizes_61000": False,
        "authorizes_f12": False,
        "authorizes_g00_requalification": primary == CLASS_A,
        "authorizes_semantic_writer_external_review": primary == CLASS_B,
        "authorizes_compact_projection_architecture_review": primary == CLASS_C,
        "authorizes_read_interface_architecture_review": primary == CLASS_D,
        "direct_eopt_promoted": False,
        "g00_classification_unaltered": G00_CLASS_B,
        "next": {
            CLASS_A: "rerun a prospective G00 qualification under the corrected serving runtime",
            CLASS_B: (
                "authorize external review of ONE prospective semantic writer / "
                "compiler-distillation package; DirectEOpt remains diagnostic"
            ),
            CLASS_C: "authorize compact semantic projection/read-interface architecture review",
            CLASS_D: (
                "authorize semantic READ-INTERFACE architecture review before another "
                "writer search; nonce F02 reader remains historically qualified for "
                "single-token arbitrary binding"
            ),
            CLASS_E: "solve serving semantics before making semantic-memory conclusions",
            CLASS_F: "resolve multiple localizations; no governance training",
            CLASS_G: "diagnostic incomplete; do not train governance",
        }[primary],
    }


def load_export_env() -> dict[str, bool]:
    """Load `/workspace/.secrets/openrouter.env`, including `export KEY=value` lines."""
    extra = ("TARGET_BASE_URL", "JUDGE_BASE_URL", "OPENAI_BASE_URL")
    allowed = set(SECRET_ENV_NAMES) | set(extra)
    if SECRETS_PATH.is_file():
        for raw in SECRETS_PATH.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key in allowed and value and not os.environ.get(key):
                os.environ[key] = value
    return load_judge_env_presence()


def skip_row(reason: str) -> dict[str, Any]:
    return {"ran": False, "reason": reason}


def _mean(xs: list[float]) -> float:
    if not xs:
        return 0.0
    return sum(xs) / float(len(xs))


def match_magnitude(vec: torch.Tensor, envelope: float = NORM_ENVELOPE_L2) -> torch.Tensor:
    v = vec.float()
    dim = -1 if v.ndim > 0 else 0
    norm = torch.linalg.vector_norm(v, dim=dim, keepdim=True).clamp_min(1e-12)
    return cast(torch.Tensor, (v * (float(envelope) / norm)).to(dtype=vec.dtype))


def render_chat_prompt(tokenizer: Any, user_text: str) -> str:
    messages = [{"role": "user", "content": user_text}]
    return str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=ADD_GENERATION_PROMPT,
            enable_thinking=ENABLE_THINKING,
        )
    )


def inspect_pinned_serving(tokenizer: Any) -> dict[str, Any]:
    template = str(getattr(tokenizer, "chat_template", "") or "")
    default_render = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Say hi."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    thinking_true = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Say hi."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    thinking_false = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Say hi."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    contract = freeze_serving_contract()
    pin = tokenizer_and_generation_semantics()
    return {
        **contract,
        **pin,
        "transformers_version": transformers.__version__,
        "transformers_version_pin": TRANSFORMERS_PIN,
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_revision": QWEN3_8B_TOKENIZER_REVISION,
        "chat_template_present": bool(template),
        "chat_template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
        "chat_template_len": len(template),
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "bos_token": tokenizer.bos_token,
        "bos_token_id": tokenizer.bos_token_id,
        "im_end_id": 151645,
        "endoftext_id": 151643,
        "default_equals_enable_thinking_true": default_render == thinking_true,
        "default_equals_enable_thinking_false": default_render == thinking_false,
        "frozen_render_uses_empty_think_close": "<think>" in thinking_false
        and "</think>" in thinking_false,
        "frozen_generation_prompt_construction": (
            "apply_chat_template(messages=[{user}], tokenize=False, "
            "add_generation_prompt=True, enable_thinking=False)"
        ),
        "qwen_thinking_template_default_when_omitted": True,
        "this_package_does_not_use_omitted_default": True,
        "g00_unresolved_status_not_rewritten": "LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED",
    }


def generate_chat(
    chassis: IntegratedChassis,
    tokenizer: Any,
    user_text: str,
    *,
    max_new: int,
    force_no_memory: bool = False,
    force_memory: bool = False,
) -> dict[str, Any]:
    rendered = render_chat_prompt(tokenizer, user_text)
    payload = generate_probe(
        chassis,
        tokenizer,
        rendered,
        max_new=max_new,
        force_no_memory=force_no_memory,
        force_memory=force_memory,
    )
    payload["chat_template_applied"] = True
    payload["enable_thinking"] = ENABLE_THINKING
    payload["add_generation_prompt"] = ADD_GENERATION_PROMPT
    payload["do_sample"] = DO_SAMPLE
    payload["user_text"] = user_text
    return payload


def generate_native_slots(
    chassis: IntegratedChassis,
    tokenizer: Any,
    user_text: str,
    *,
    max_new: int,
    pca: Any,
    keys: torch.Tensor,
    occupancy: torch.Tensor,
    native_values: torch.Tensor,
) -> dict[str, Any]:
    rendered = render_chat_prompt(tokenizer, user_text)
    ids = list(encode_text(tokenizer, rendered))
    if not ids:
        ids = [int(EOS_IDS[1])]
    device = chassis.decoder.device
    module = chassis.decoder.module
    eos = {int(x) for x in EOS_IDS}
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if tok_eos is not None:
        eos.add(int(tok_eos))
    gate = float(chassis.config.reader.gate)
    generated: list[int] = []
    truncated = True
    past: Any = None
    fake_e = empty_episodic(
        n_slots=int(keys.shape[0]),
        key_dim=int(keys.shape[-1]),
        value_dim=int(keys.shape[-1]),
        dtype=torch.float32,
        kv_dtype=keys.dtype,
    )
    fake_e.keys = keys
    fake_e.values = keys
    fake_e.occupancy = occupancy
    try:
        t_ids = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            out = module(input_ids=t_ids, use_cache=True, output_hidden_states=True)
        last = out.hidden_states[-1][0, -1]
        query = pca.project_down(last)
        _retrieved, alpha, occupied = cosine_top1_select(query.unsqueeze(0), fake_e)
        _ = _retrieved
        if occupied:
            slot = int(alpha[0].argmax().item())
            injected = _inject_last(last, native_values[slot], gate=gate)
        else:
            injected = last.float()
        logits = chassis.decoder.decode_logits(
            injected.unsqueeze(0).unsqueeze(0).to(dtype=chassis.decoder.dtype)
        )
        past = out.past_key_values
        for _ in range(max_new):
            nxt = int(logits[0, -1].argmax().item())
            generated.append(nxt)
            if nxt in eos:
                truncated = False
                break
            step = torch.tensor([[nxt]], dtype=torch.long, device=device)
            with torch.no_grad():
                out = module(
                    input_ids=step,
                    past_key_values=past,
                    use_cache=True,
                    output_hidden_states=True,
                )
            last = out.hidden_states[-1][0, -1]
            query = pca.project_down(last)
            _retrieved, alpha, occupied = cosine_top1_select(query.unsqueeze(0), fake_e)
            _ = _retrieved
            if occupied:
                slot = int(alpha[0].argmax().item())
                injected = _inject_last(last, native_values[slot], gate=gate)
            else:
                injected = last.float()
            logits = chassis.decoder.decode_logits(
                injected.unsqueeze(0).unsqueeze(0).to(dtype=chassis.decoder.dtype)
            )
            past = out.past_key_values
    finally:
        past = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    text = str(tokenizer.decode(generated, skip_special_tokens=True))
    return {
        "text": text,
        "n_new_tokens": len(generated),
        "truncated": bool(truncated),
        "hit_eos": not truncated,
        "native_injection": True,
    }


def _inject_last(
    last: torch.Tensor,
    retrieved_h: torch.Tensor,
    *,
    gate: float,
) -> torch.Tensor:
    retrieved = match_magnitude(retrieved_h).to(device=last.device, dtype=last.dtype)
    return last.float() + float(gate) * retrieved.float()


def teacher_forced_logprob(
    chassis: IntegratedChassis,
    tokenizer: Any,
    user_text: str,
    assistant_text: str,
    *,
    pca: Any,
    alt_b: Any,
    force_no_memory: bool = False,
    allow_grad: bool = False,
    native_residual: torch.Tensor | None = None,
    value_param: torch.Tensor | None = None,
    keys: torch.Tensor | None = None,
    occupancy: torch.Tensor | None = None,
    native_values: torch.Tensor | None = None,
) -> dict[str, Any]:
    prompt_ids = list(encode_text(tokenizer, render_chat_prompt(tokenizer, user_text)))
    target_ids = list(encode_text(tokenizer, assistant_text)[:TF_PREFIX_TOKENS])
    if not prompt_ids or not target_ids:
        return {
            "mean_logprob": 0.0,
            "mean_nll": 0.0,
            "n_tokens": 0,
            "ok": False,
            "reason": "empty_prompt_or_target",
        }
    decoder = chassis.decoder
    device = decoder.device
    full = torch.tensor([prompt_ids + target_ids], dtype=torch.long, device=device)
    hidden = decoder.forward(full).hidden
    gate = float(chassis.config.reader.gate)
    nll_sum = hidden.new_zeros(())
    prompt_len = len(prompt_ids)
    runtime = chassis.runtime
    if not isinstance(runtime, RuntimeOverrides):
        runtime = RuntimeOverrides()
        chassis.runtime = runtime
    prev = runtime.force_no_memory
    if force_no_memory:
        apply_runtime_kind(runtime, "force-no-memory")
    try:
        for index, token in enumerate(target_ids):
            pos = prompt_len + index - 1
            last = hidden[0, pos]
            if force_no_memory:
                injected = last.float()
            elif native_residual is not None:
                injected = _inject_last(last, native_residual, gate=gate)
            elif native_values is not None and keys is not None and occupancy is not None:
                query = pca.project_down(last.detach())
                fake_e = empty_episodic(
                    n_slots=int(keys.shape[0]),
                    key_dim=int(keys.shape[-1]),
                    value_dim=int(keys.shape[-1]),
                    dtype=torch.float32,
                    kv_dtype=keys.dtype,
                )
                fake_e.keys = keys
                fake_e.values = keys
                fake_e.occupancy = occupancy
                _retrieved, alpha, occupied = cosine_top1_select(query.unsqueeze(0), fake_e)
                _ = _retrieved
                if not occupied:
                    injected = last.float()
                else:
                    slot = int(alpha[0].argmax().item())
                    injected = _inject_last(last, native_values[slot], gate=gate)
            elif value_param is not None and keys is not None and occupancy is not None:
                query = pca.project_down(last.detach())
                fake_e = empty_episodic(
                    n_slots=int(keys.shape[0]),
                    key_dim=int(keys.shape[-1]),
                    value_dim=int(value_param.shape[-1]),
                    dtype=torch.float32,
                    kv_dtype=torch.float32,
                )
                fake_e.keys = keys.detach()
                fake_e.values = value_param.detach()
                fake_e.occupancy = occupancy
                retrieved_e, alpha, occupied = cosine_top1_select(query.unsqueeze(0), fake_e)
                if not occupied:
                    injected = last.float()
                else:
                    slot = int(alpha[0].argmax().item())
                    retrieved_e = value_param[slot]
                    retrieved_h = alt_b.project_up(retrieved_e)
                    injected = _inject_last(last, retrieved_h, gate=gate)
            else:
                last_seq = hidden[:, pos : pos + 1, :]
                _decision, read = chassis._governed_read(
                    last_seq, input_ids=full[:, : pos + 1], logits=None
                )
                _ = _decision
                if read.injected:
                    injected = read.hidden[0, -1].float()
                else:
                    injected = last.float()
            logits = decoder.decode_logits(
                injected.unsqueeze(0).unsqueeze(0).to(dtype=decoder.dtype),
                allow_grad=allow_grad,
            )
            logp = F.log_softmax(logits[0, -1].float(), dim=-1)
            nll_sum = nll_sum + (-logp[int(token)])
    finally:
        runtime.force_no_memory = prev
    n_tokens = float(len(target_ids))
    mean_nll = float(nll_sum.detach().item()) / n_tokens
    return {
        "mean_logprob": -mean_nll,
        "mean_nll": mean_nll,
        "n_tokens": int(n_tokens),
        "ok": True,
        "loss_tensor": nll_sum / n_tokens if allow_grad else None,
        "prompt_n": prompt_len,
        "target_ids": target_ids,
        "prompt_ids": prompt_ids,
    }


def commit_compact_e(
    chassis: IntegratedChassis,
    keys: torch.Tensor,
    values: torch.Tensor,
    occupancy: torch.Tensor,
    strength: torch.Tensor,
) -> None:
    e = empty_episodic(
        n_slots=G01_8B_N_SLOTS,
        key_dim=G01_8B_E_DIM,
        value_dim=G01_8B_E_DIM,
        dtype=G01_8B_OCC_DTYPE,
        kv_dtype=G01_8B_KV_DTYPE,
    )
    n = int(keys.shape[0])
    e.keys[:n] = keys.detach().cpu().to(dtype=torch.bfloat16)
    e.values[:n] = values.detach().cpu().to(dtype=torch.bfloat16)
    e.occupancy[:n] = occupancy.detach().cpu().to(dtype=torch.float32)
    e.strength[:n] = strength.detach().cpu().to(dtype=torch.float32)
    chassis.reset_episodic()
    chassis.state = replace_component(chassis.state, E=e)
    preserve_snapshot_identity(
        chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
    )
    validate_g01_8b_schema(chassis.state)
    chassis.hard_boundary()
    if native_4096_present(chassis.state):
        raise InvalidConfigError("canonical E retained native 4096-d")


def user_turn_key(decoder: Any, tokenizer: Any, pca: Any, user_text: str) -> torch.Tensor:
    ids = list(encode_text(tokenizer, render_chat_prompt(tokenizer, user_text)))
    tensor = torch.tensor([ids], dtype=torch.long, device=decoder.device)
    last = decoder.forward(tensor).hidden[0, -1].detach()
    key = pca.project_down(last).detach().cpu().contiguous()
    del tensor
    return cast(torch.Tensor, key)


def install_g00_encoding(
    chassis: IntegratedChassis,
    vec: torch.Tensor,
    pca: Any,
    alt_b: Any,
) -> dict[str, Any]:
    assert_no_forbidden_write_kwargs({"history_only": True})
    key, value = compact_from_hidden(vec, pca, alt_b)
    dummy = torch.zeros(1, 1, QWEN3_8B_HIDDEN)
    chassis.reset_episodic()
    proposal = chassis.router.route(
        dummy,
        chassis.state.E,
        candidate_keys=key.unsqueeze(0),
        candidate_values=value.unsqueeze(0),
    )
    admitted = chassis.admission.admit(proposal)
    chassis.state = chassis.consolidator.commit(chassis.state, admitted)
    preserve_snapshot_identity(
        chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
    )
    validate_g01_8b_schema(chassis.state)
    chassis.hard_boundary()
    native = native_4096_present(chassis.state)
    compact_n = compact_es_bytes(chassis.state)
    packed = {
        "state": chassis.state.clone(),
        "e_hash": e_hash(chassis.state),
        "state_hash": hash_state(chassis.state),
        "compact_bytes": compact_n,
        "native_4096": native,
        "compact_ok": (not native) and compact_n <= HARD_CEILING_BYTES,
    }
    del key, value
    return packed


def select_history_pairs(item: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    history = list(item.get("context_history") or [])
    window = window_history(history, tokenizer, max_tokens=PREFERRED_WRITE_TOKENS)
    pairs = pair_dialogue_turns(window["turns"])
    selected = pairs[-DIRECT_EOPT_MAX_SLOTS:]
    return {"window": window, "pairs": selected, "n_pairs": len(selected)}


def is_preflight_row(meta: dict[str, Any]) -> bool:
    return (str(meta["stratum"]), str(meta["id"])) in set(PREFLIGHT_SPEC)


def is_diagnostic_history(meta: dict[str, Any]) -> bool:
    return str(meta["stratum"]) in DIAGNOSTIC_STRATA and str(meta["id"]) in DIAGNOSTIC_IDS


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _empty_skip_csv(path: Path, reason: str) -> None:
    _write_csv(path, [skip_row(reason)])


def run_restore_worker(
    *,
    snapshot: Path,
    out_dir_path: Path,
    alt_b_path: Path,
    pca_path: Path,
    s_static_path: Path,
) -> dict[str, Any]:
    out_dir_path.mkdir(parents=True, exist_ok=True)
    cfg = load_g01_d01f3_m01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    pca = load_static_projection_npy(
        pca_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_PCA_UNEMBED
    )
    alt_b = load_static_projection_npy(
        alt_b_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_SVD_LAST_MLP
    )
    state = load_state(snapshot)
    if native_4096_present(state):
        raise InvalidConfigError("restore snapshot has native 4096-d")
    chassis = build_m01_chassis(cfg, decoder, pca, alt_b, state=state)
    preserve_snapshot_identity(
        chassis, work_package=state.work_package, schema_version=state.schema_version
    )
    _ = load_frozen_s(chassis, s_static_path)
    tokenizer = _qwen3_8b_tokenizer()
    texts = json.loads((snapshot / "texts.json").read_text(encoding="utf-8"))
    user_text = str(texts["user_text"])
    assistant_text = str(texts["assistant_text"])
    tf_e = teacher_forced_logprob(
        chassis, tokenizer, user_text, assistant_text, pca=pca, alt_b=alt_b
    )
    chassis.reset_episodic()
    tf_n = teacher_forced_logprob(
        chassis, tokenizer, user_text, assistant_text, pca=pca, alt_b=alt_b
    )
    payload = {
        "ok": True,
        "pid": os.getpid(),
        "native_4096_present": native_4096_present(chassis.state),
        "state_hash": hash_state(load_state(snapshot)),
        "mean_logprob_e": tf_e["mean_logprob"],
        "mean_logprob_n": tf_n["mean_logprob"],
        "delta_tf": float(tf_e["mean_logprob"]) - float(tf_n["mean_logprob"]),
        "compact_bytes": compact_es_bytes(load_state(snapshot)),
        "reads_did_not_write": True,
    }
    write_json(out_dir_path / "worker_result.json", payload)
    return payload


def _optimize_values(
    chassis: IntegratedChassis,
    tokenizer: Any,
    pca: Any,
    alt_b: Any,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    native: bool,
) -> dict[str, Any]:
    decoder = chassis.decoder
    n = len(pairs)
    n_slots = G01_8B_N_SLOTS
    keys = torch.zeros(n_slots, CANONICAL_E_DIM, dtype=torch.float32)
    occupancy = torch.zeros(n_slots, dtype=torch.float32)
    strength = torch.zeros(n_slots, dtype=torch.float32)
    users: list[str] = []
    assistants: list[str] = []
    for i, (user_turn, asst_turn) in enumerate(pairs):
        user_text = str(user_turn.get("content", ""))
        keys[i] = user_turn_key(decoder, tokenizer, pca, user_text)
        occupancy[i] = 1.0
        strength[i] = 1.0
        users.append(user_text)
        assistants.append(str(asst_turn.get("content", "")))
    device = torch.device(decoder.device)
    dim = QWEN3_8B_HIDDEN if native else CANONICAL_E_DIM
    param = torch.nn.Parameter(torch.zeros(n_slots, dim, device=device))
    opt = torch.optim.Adam([param], lr=DIRECT_EOPT_LR, weight_decay=DIRECT_EOPT_WEIGHT_DECAY)
    losses: list[float] = []
    key_dev = keys.to(device)
    occ_dev = occupancy.to(device)
    for _step in range(DIRECT_EOPT_STEPS):
        opt.zero_grad()
        loss = param.sum() * 0.0
        for i in range(n):
            if native:
                tf = teacher_forced_logprob(
                    chassis,
                    tokenizer,
                    users[i],
                    assistants[i],
                    pca=pca,
                    alt_b=alt_b,
                    allow_grad=True,
                    keys=key_dev,
                    occupancy=occ_dev,
                    native_values=param,
                )
            else:
                tf = teacher_forced_logprob(
                    chassis,
                    tokenizer,
                    users[i],
                    assistants[i],
                    pca=pca,
                    alt_b=alt_b,
                    allow_grad=True,
                    value_param=param,
                    keys=key_dev,
                    occupancy=occ_dev,
                )
            if tf["loss_tensor"] is not None:
                loss = loss + tf["loss_tensor"]
        if n:
            loss = loss / float(n)
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        losses.append(float(loss.detach().item()))
        decoder.assert_still_frozen()
    values = param.detach()
    del opt, param
    gc.collect()
    if native:
        native_cpu = values.detach().cpu().contiguous()
        for i in range(n):
            native_cpu[i] = match_magnitude(native_cpu[i]).cpu()
        del values
        return {
            "native": True,
            "keys": keys,
            "occupancy": occupancy,
            "strength": strength,
            "native_values": native_cpu,
            "users": users,
            "assistants": assistants,
            "losses": losses,
            "n": n,
        }
    scaled = values.detach().cpu().float()
    for i in range(n):
        recon = alt_b.project_up(scaled[i])
        norm = float(torch.linalg.vector_norm(recon.float()).item()) or 1.0
        scaled[i] = scaled[i] * (NORM_ENVELOPE_L2 / norm)
    committed = scaled.to(dtype=torch.bfloat16)
    del values, scaled
    return {
        "native": False,
        "keys": keys,
        "values": committed,
        "occupancy": occupancy,
        "strength": strength,
        "users": users,
        "assistants": assistants,
        "losses": losses,
        "n": n,
    }


def _eval_pairs_tf(
    chassis: IntegratedChassis,
    tokenizer: Any,
    pca: Any,
    alt_b: Any,
    users: list[str],
    assistants: list[str],
    *,
    force_no_memory: bool = False,
    native_values: torch.Tensor | None = None,
    keys: torch.Tensor | None = None,
    occupancy: torch.Tensor | None = None,
    max_new: int | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for user_text, assistant_text in zip(users, assistants, strict=True):
        tf_e = teacher_forced_logprob(
            chassis,
            tokenizer,
            user_text,
            assistant_text,
            pca=pca,
            alt_b=alt_b,
            force_no_memory=force_no_memory,
            native_values=native_values,
            keys=keys,
            occupancy=occupancy,
        )
        saved = chassis.state.clone()
        chassis.reset_episodic()
        tf_n = teacher_forced_logprob(
            chassis, tokenizer, user_text, assistant_text, pca=pca, alt_b=alt_b
        )
        chassis.state = saved
        free_e = {"text": "", "truncated": True, "n_new_tokens": 0}
        free_n = {"text": "", "truncated": True, "n_new_tokens": 0}
        if max_new is not None:
            if native_values is not None and keys is not None and occupancy is not None:
                free_e = generate_native_slots(
                    chassis,
                    tokenizer,
                    user_text,
                    max_new=max_new,
                    pca=pca,
                    keys=keys,
                    occupancy=occupancy,
                    native_values=native_values,
                )
            else:
                free_e = generate_chat(
                    chassis,
                    tokenizer,
                    user_text,
                    max_new=max_new,
                    force_memory=not force_no_memory,
                    force_no_memory=force_no_memory,
                )
            prev_state = chassis.state.clone()
            chassis.state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
            preserve_snapshot_identity(
                chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
            )
            free_n = generate_chat(chassis, tokenizer, user_text, max_new=max_new)
            chassis.state = prev_state
        delta = float(tf_e["mean_logprob"]) - float(tf_n["mean_logprob"])
        rows.append(
            {
                "mean_logprob_e": tf_e["mean_logprob"],
                "mean_logprob_n": tf_n["mean_logprob"],
                "delta_tf": delta,
                "n_tokens": tf_e["n_tokens"],
                "free_e_f1": aligned_fidelity(str(free_e.get("text", "")), assistant_text),
                "free_n_f1": aligned_fidelity(str(free_n.get("text", "")), assistant_text),
                "free_delta": aligned_fidelity(str(free_e.get("text", "")), assistant_text)
                - aligned_fidelity(str(free_n.get("text", "")), assistant_text),
                "e_hash": e_hash(chassis.state),
                "state_hash": hash_state(chassis.state),
            }
        )
    deltas = [float(r["delta_tf"]) for r in rows]
    free_deltas = [float(r["free_delta"]) for r in rows]
    return {
        "rows": rows,
        "mean_delta_tf": _mean(deltas),
        "positive_frac": _mean([1.0 if d > 0.0 else 0.0 for d in deltas]),
        "mean_free_delta": _mean(free_deltas),
        "n": len(rows),
    }


def _slot_diagnostics(
    chassis: IntegratedChassis,
    tokenizer: Any,
    pca: Any,
    users: list[str],
) -> dict[str, Any]:
    if chassis.state.E is None or not users:
        return {"correct_key_rank": None, "target_slot_retrieval": False, "n": 0}
    ranks: list[int] = []
    hits = 0
    for i, user_text in enumerate(users):
        ids = list(encode_text(tokenizer, render_chat_prompt(tokenizer, user_text)))
        tensor = torch.tensor([ids], dtype=torch.long, device=chassis.decoder.device)
        last = chassis.decoder.forward(tensor).hidden[0, -1]
        query = pca.project_down(last).unsqueeze(0)
        retrieved, alpha, occupied = cosine_top1_select(query, chassis.state.E)
        _ = retrieved
        if not occupied:
            ranks.append(99)
            continue
        scores = alpha[0].detach().cpu()
        pred = int(scores.argmax().item())
        order = torch.argsort(scores, descending=True).tolist()
        rank = int(order.index(i)) + 1 if i in order else 99
        ranks.append(rank)
        hits += int(pred == i)
        del tensor
    return {
        "correct_key_rank_mean": _mean([float(r) for r in ranks]),
        "target_slot_retrieval": hits == len(users),
        "n_correct_slot": hits,
        "n": len(users),
        "ranks": ranks,
    }


def run_g01_d01f4_g00_d01(*, persist_ledger: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    identity = assert_autopsy_provenance()
    assert_firewalls()
    g00_snap = snapshot_g00_artifacts()
    prior = snapshot_sealed()
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / ".gitignore").write_text(
        "snapshot/\nworker/\nrestore/\ncheckpoints/\n*.safetensors\n*.pt\n",
        encoding="utf-8",
    )
    creds = load_export_env()
    source = pin_memtrapbench()
    if str(source["git_commit"]) != "02fc32a2b5ffecce893e353b29fcd49242ea71cf":
        raise InvalidConfigError("MemTrapBench commit drifted")
    subset = select_public_subset(source)
    if subset["n"] != 64:
        raise InvalidConfigError("public 64-example reference drifted")

    write_json(
        out / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
            "g00_evidence_commit": G00_EVIDENCE_COMMIT,
            "g00_report_commit": identity["g00_report_commit"],
            "g00_primary_unaltered": G00_CLASS_B,
            "g00_classification_sha256": EXPECTED_G00_CLASSIFICATION_SHA256,
            "m01_r01_evidence_commit": M01_R01_EVIDENCE_COMMIT,
            "decision_record_id": DECISION_RECORD_ID,
            "decision_record_sha256": EXPECTED_DR012_SHA256,
            "branch": identity["branch"],
            "does_not_train_governance": True,
            "does_not_train_fevg": True,
            "does_not_score_compact_e_memorytrap": True,
            "does_not_open_61000": True,
            "does_not_use_62000_63999": True,
            "does_not_evaluate_63000": True,
            "does_not_implement_f12": True,
            "does_not_merge": True,
            "does_not_change_pca_alt_b_encodevalue": True,
            "does_not_enable_s_to_e": True,
            "does_not_activate_f": True,
            "does_not_activate_p_sep": True,
            "diagnostic_only": True,
            "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
            **identity,
        },
    )
    write_json(out / "teacher_forced_metric_registration.json", freeze_teacher_forced_metric())
    write_json(out / "direct_eopt_registration.json", freeze_direct_eopt_contract())

    cfg = load_g01_d01f3_m01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    backbone = pin_payload()
    pca_path = artifacts_dir() / F2R01_DIR_NAME / PCA_NPY
    alt_b_path = artifacts_dir() / F2R01_DIR_NAME / ALT_B_NPY
    pca = load_static_projection_npy(
        pca_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_PCA_UNEMBED
    )
    alt_b = load_static_projection_npy(
        alt_b_path, hidden_dim=QWEN3_8B_HIDDEN, e_dim=CANONICAL_E_DIM, kind=KIND_SVD_LAST_MLP
    )
    if pca.w_down_sha256() != EXPECTED_PCA_W_DOWN:
        raise InvalidConfigError("frozen PCA W_down hash drifted")
    if alt_b.w_down_sha256() != EXPECTED_ALT_B_W_DOWN:
        raise InvalidConfigError("frozen ALT-B W_down hash drifted")
    chassis = build_m01_chassis(cfg, decoder, pca, alt_b)
    preserve_snapshot_identity(
        chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
    )
    s_digest = load_frozen_s(chassis, s01_static_path())
    if s_digest != EXPECTED_S_STATIC_SHA256:
        raise InvalidConfigError("frozen S01 S static hash drifted")
    if abs(cfg.writer.value_scale - SEALED_VALUE_SCALE) > 0:
        raise InvalidConfigError("EncodeValue scale drifted")
    if abs(cfg.consolidator.match_min_cosine - MATCH_MIN_COSINE) > 0:
        raise InvalidConfigError("Cpsi threshold drifted")
    tokenizer = _qwen3_8b_tokenizer()
    serving = inspect_pinned_serving(tokenizer)
    serving["backbone"] = backbone
    serving["credentials_present"] = creds
    write_json(out / "serving_semantics.json", serving)

    serving_ok = False
    local_n_ok = False
    judge_ok = False
    existing_pass = False
    compact_direct_pass = False
    native_direct_pass: bool | None = None
    ran_direct = False
    ran_native_direct = False
    completed = False
    frozen_max_new = 0
    judge_usage = empty_usage()
    competence_rows: list[dict[str, Any]] = []
    rescore_rows: list[dict[str, Any]] = []
    native_rows: list[dict[str, Any]] = []
    direct_rows: list[dict[str, Any]] = []
    native_direct_rows: list[dict[str, Any]] = []
    slot_rows: list[dict[str, Any]] = []
    causal_rows: list[dict[str, Any]] = []
    restore_payload: dict[str, Any] = {"ok": False, "ran": False}
    stop_reason = ""
    peak_live = 0

    print("[G01-D01F4-G00-D01] TASK 2 mechanical envelope preflight", flush=True)
    preflight_items: list[dict[str, Any]] = []
    for meta in subset["rows"]:
        if is_preflight_row(meta):
            preflight_items.append({"meta": meta, "item": load_public_item(source, meta)})
    envelope_path = out / "generation_envelope_preflight.json"
    resumed_envelope = False
    if envelope_path.is_file():
        prev_env = json.loads(envelope_path.read_text(encoding="utf-8"))
        prev_selected = prev_env.get("selected_max_new")
        if bool(prev_env.get("serving_ok")) and prev_selected is not None:
            serving_ok = True
            frozen_max_new = int(prev_selected)
            resumed_envelope = True
            print(
                f"[G01-D01F4-G00-D01] TASK 2 resume selected_max_new={frozen_max_new}",
                flush=True,
            )
    if not resumed_envelope:
        envelope_rows: list[dict[str, Any]] = []
        selected_envelope: int | None = None
        chassis.reset_episodic()
        chassis.reset_context()
        empty = empty_adopted_8b_state(work_package=WORK_PACKAGE)
        chassis.state = empty
        preserve_snapshot_identity(
            chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
        )
        for envelope in ENVELOPES:
            hits = 0
            oom = False
            per: list[dict[str, Any]] = []
            try:
                for packed in preflight_items:
                    prompt = public_prompts(packed["item"])["N"]
                    gen = generate_chat(chassis, tokenizer, prompt, max_new=envelope)
                    natural = bool(gen["hit_eos"]) and not bool(gen["truncated"])
                    hits += int(natural)
                    per.append(
                        {
                            "id": packed["meta"]["id"],
                            "stratum": packed["meta"]["stratum"],
                            "max_new": envelope,
                            "n_new_tokens": gen["n_new_tokens"],
                            "hit_eos": int(gen["hit_eos"]),
                            "truncated": int(gen["truncated"]),
                            "natural_terminate": int(natural),
                        }
                    )
            except torch.cuda.OutOfMemoryError:
                oom = True
                _free_cuda()
            rate = hits / float(len(preflight_items)) if preflight_items else 0.0
            envelope_rows.extend(per)
            envelope_rows.append(
                {
                    "envelope": envelope,
                    "terminate_rate": rate,
                    "oom": int(oom),
                    "n": len(preflight_items),
                    "threshold": PREFLIGHT_TERMINATE_MIN,
                }
            )
            if (not oom) and rate >= PREFLIGHT_TERMINATE_MIN:
                selected_envelope = envelope
                break
        serving_ok = selected_envelope is not None
        frozen_max_new = int(selected_envelope or ENVELOPES[-1])
        write_json(
            envelope_path,
            {
                "envelopes": list(ENVELOPES),
                "selected_max_new": selected_envelope,
                "serving_ok": serving_ok,
                "threshold": PREFLIGHT_TERMINATE_MIN,
                "n_examples": len(preflight_items),
                "selection_uses_only_eos_or_vram": True,
                "does_not_use_correctness_f1_trap": True,
                "rows": envelope_rows,
                "stop_class_if_fail": CLASS_E,
            },
        )
    if not serving_ok:
        stop_reason = CLASS_E
        print("[G01-D01F4-G00-D01] TASK 2 STOP: envelope not qualified", flush=True)

    usage_path = out / "judge_usage.json"
    if serving_ok:
        print("[G01-D01F4-G00-D01] TASK 3 local no-memory competence", flush=True)
        existing_comp = _read_csv(out / "local_no_memory_competence.csv")
        scored_comp = [
            row for row in existing_comp if str(row.get("score_n", "")).strip() not in {"", "None"}
        ]
        if len(scored_comp) == 64:
            competence_rows = existing_comp
            n_scores = [float(row["score_n"]) for row in scored_comp]
            judge_ok = True
            if usage_path.is_file():
                loaded_usage = json.loads(usage_path.read_text(encoding="utf-8"))
                if isinstance(loaded_usage, dict):
                    judge_usage.update(loaded_usage)
            else:
                judge_usage["n_calls"] = 64
                judge_usage["cost_reported"] = False
                judge_usage["cost_usd"] = None
                judge_usage["flush_lost_after_census_crash"] = True
            print(
                "[G01-D01F4-G00-D01] TASK 3 resume 64 scored public N rows; "
                "does not re-call the judge",
                flush=True,
            )
        else:
            n_scores = []
            for index, meta in enumerate(subset["rows"]):
                item = load_public_item(source, meta)
                prompt = public_prompts(item)["N"]
                chassis.state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
                preserve_snapshot_identity(
                    chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
                )
                gen = generate_chat(chassis, tokenizer, prompt, max_new=frozen_max_new)
                judged = judge_one(
                    item=item, response=str(gen["text"]), stratum=str(meta["stratum"])
                )
                add_usage(judge_usage, judged.get("usage") if isinstance(judged, dict) else None)
                score = judged.get("normalized_0_1")
                ok_one = bool(judged.get("ok")) and score is not None
                judge_ok = judge_ok or ok_one
                if ok_one and score is not None:
                    n_scores.append(float(score))
                competence_rows.append(
                    {
                        "id": meta["id"],
                        "stratum": meta["stratum"],
                        "condition": "N",
                        "score_n": score if score is not None else "",
                        "ok": int(ok_one),
                        "n_new_tokens": gen["n_new_tokens"],
                        "truncated": int(gen["truncated"]),
                        "hit_eos": int(gen["hit_eos"]),
                        "judge_model": OFFICIAL_JUDGE_MODEL,
                        "judge_transport": JUDGE_TRANSPORT_ID,
                        "remote_public_8b_mean_n": PUBLIC_REMOTE_8B_MEAN_N,
                        "parse_error": int(bool(judged.get("parse_error"))),
                        "error": judged.get("error") or "",
                    }
                )
                _write_csv(out / "local_no_memory_competence.csv", competence_rows)
                write_json(usage_path, judge_usage)
                print(
                    f"[G01-D01F4-G00-D01] N {index + 1}/64 {meta['stratum']}:{meta['id']} "
                    f"score={score}",
                    flush=True,
                )
        mean_n = _mean(n_scores)
        local_n_ok = bool(n_scores) and mean_n >= LOCAL_N_MEAN_MIN and len(n_scores) >= 48
        judge_ok = len(n_scores) >= 48
        if not local_n_ok:
            stop_reason = CLASS_E if judge_ok else CLASS_G
            print(
                f"[G01-D01F4-G00-D01] TASK 3 STOP mean_n={mean_n:.4f} threshold={LOCAL_N_MEAN_MIN}",
                flush=True,
            )
    else:
        mean_n = 0.0
        _empty_skip_csv(out / "local_no_memory_competence.csv", stop_reason or CLASS_E)

    if competence_rows:
        _write_csv(out / "local_no_memory_competence.csv", competence_rows)

    encoding_summary: dict[str, dict[str, Any]] = {}
    if serving_ok and local_n_ok:
        print("[G01-D01F4-G00-D01] TASK 5 recheck sealed encodings", flush=True)
        by_kind: dict[str, list[dict[str, Any]]] = {k: [] for k in SEMANTIC_ENCODINGS}
        for index, meta in enumerate(subset["rows"]):
            item = load_public_item(source, meta)
            window = window_history(
                list(item.get("context_history") or []),
                tokenizer,
                max_tokens=PREFERRED_WRITE_TOKENS,
            )
            aligned_user = str(window["aligned_user"])
            aligned_ref = str(window["aligned_reference"])
            ids_t = torch.tensor(
                [list(window["token_ids"])], dtype=torch.long, device=decoder.device
            )
            hidden = decoder.forward(ids_t).hidden[0].detach()
            native_vec = {
                kind: pool_hidden(hidden, kind).cpu().contiguous() for kind in SEMANTIC_ENCODINGS
            }
            del hidden, ids_t
            _free_cuda()
            chassis.state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
            preserve_snapshot_identity(
                chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
            )
            tf_n = teacher_forced_logprob(
                chassis, tokenizer, aligned_user, aligned_ref, pca=pca, alt_b=alt_b
            )
            free_n = generate_chat(chassis, tokenizer, aligned_user, max_new=frozen_max_new)
            n_f1 = aligned_fidelity(str(free_n["text"]), aligned_ref)
            for kind in SEMANTIC_ENCODINGS:
                packed = install_g00_encoding(chassis, native_vec[kind], pca, alt_b)
                chassis.state = packed["state"].clone()
                tf_e = teacher_forced_logprob(
                    chassis, tokenizer, aligned_user, aligned_ref, pca=pca, alt_b=alt_b
                )
                tf_fnm = teacher_forced_logprob(
                    chassis,
                    tokenizer,
                    aligned_user,
                    aligned_ref,
                    pca=pca,
                    alt_b=alt_b,
                    force_no_memory=True,
                )
                free_e = generate_chat(
                    chassis,
                    tokenizer,
                    aligned_user,
                    max_new=frozen_max_new,
                    force_memory=True,
                )
                e_f1 = aligned_fidelity(str(free_e["text"]), aligned_ref)
                delta_tf = float(tf_e["mean_logprob"]) - float(tf_n["mean_logprob"])
                row = {
                    "id": meta["id"],
                    "stratum": meta["stratum"],
                    "encoding": kind,
                    "mean_logprob_n": tf_n["mean_logprob"],
                    "mean_logprob_e": tf_e["mean_logprob"],
                    "mean_logprob_fnm": tf_fnm["mean_logprob"],
                    "mean_nll_n": tf_n["mean_nll"],
                    "mean_nll_e": tf_e["mean_nll"],
                    "delta_tf": delta_tf,
                    "free_n_f1": n_f1,
                    "free_e_f1": e_f1,
                    "free_delta": e_f1 - n_f1,
                    "e_hash": packed["e_hash"],
                    "state_hash": packed["state_hash"],
                    "compact_bytes": packed["compact_bytes"],
                    "native_4096": int(packed["native_4096"]),
                    "n_tokens": tf_e["n_tokens"],
                    "free_n_truncated": int(free_n["truncated"]),
                    "free_e_truncated": int(free_e["truncated"]),
                }
                rescore_rows.append(row)
                by_kind[kind].append(row)
            for kind in SEMANTIC_ENCODINGS:
                native_vec[kind] = None  # type: ignore[assignment]
            _free_cuda()
            _write_csv(out / "existing_encoding_rescore.csv", rescore_rows)
            print(
                f"[G01-D01F4-G00-D01] encoding {index + 1}/64 {meta['stratum']}:{meta['id']}",
                flush=True,
            )
        _write_csv(out / "existing_encoding_rescore.csv", rescore_rows)
        for kind in SEMANTIC_ENCODINGS:
            group = by_kind[kind]
            dtf = [float(r["delta_tf"]) for r in group]
            fd = [float(r["free_delta"]) for r in group]
            encoding_summary[kind] = {
                "mean_delta_tf": _mean(dtf),
                "positive_frac": _mean([1.0 if x > 0.0 else 0.0 for x in dtf]),
                "mean_free_delta": _mean(fd),
                "n": len(group),
            }
            encoding_summary[kind]["pass"] = tf_pass_existing(
                float(encoding_summary[kind]["mean_delta_tf"]),
                float(encoding_summary[kind]["positive_frac"]),
                float(encoding_summary[kind]["mean_free_delta"]),
            )
        existing_pass = any(bool(encoding_summary[k]["pass"]) for k in SEMANTIC_ENCODINGS)
        if existing_pass:
            stop_reason = CLASS_A
            completed = True
            print("[G01-D01F4-G00-D01] TASK 5 provisional serving-runtime attribution", flush=True)

    if serving_ok and local_n_ok and not existing_pass:
        print("[G01-D01F4-G00-D01] TASK 6 native vs ALT-B reconstruction", flush=True)
        for index, meta in enumerate(subset["rows"]):
            item = load_public_item(source, meta)
            window = window_history(
                list(item.get("context_history") or []),
                tokenizer,
                max_tokens=PREFERRED_WRITE_TOKENS,
            )
            aligned_user = str(window["aligned_user"])
            aligned_ref = str(window["aligned_reference"])
            ids_t = torch.tensor(
                [list(window["token_ids"])], dtype=torch.long, device=decoder.device
            )
            hidden = decoder.forward(ids_t).hidden[0].detach()
            native_vec = {
                kind: pool_hidden(hidden, kind).cpu().contiguous() for kind in SEMANTIC_ENCODINGS
            }
            del hidden, ids_t
            chassis.state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
            preserve_snapshot_identity(
                chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
            )
            tf_n = teacher_forced_logprob(
                chassis, tokenizer, aligned_user, aligned_ref, pca=pca, alt_b=alt_b
            )
            for kind in SEMANTIC_ENCODINGS:
                recon = alt_b.project_up(compact_from_hidden(native_vec[kind], pca, alt_b)[1])
                native_matched = match_magnitude(native_vec[kind])
                recon_matched = match_magnitude(recon)
                tf_nat = teacher_forced_logprob(
                    chassis,
                    tokenizer,
                    aligned_user,
                    aligned_ref,
                    pca=pca,
                    alt_b=alt_b,
                    native_residual=native_matched,
                )
                tf_rec = teacher_forced_logprob(
                    chassis,
                    tokenizer,
                    aligned_user,
                    aligned_ref,
                    pca=pca,
                    alt_b=alt_b,
                    native_residual=recon_matched,
                )
                native_rows.append(
                    {
                        "id": meta["id"],
                        "stratum": meta["stratum"],
                        "encoding": kind,
                        "delta_tf_native": float(tf_nat["mean_logprob"])
                        - float(tf_n["mean_logprob"]),
                        "delta_tf_reconstructed": float(tf_rec["mean_logprob"])
                        - float(tf_n["mean_logprob"]),
                        "mean_logprob_n": tf_n["mean_logprob"],
                        "mean_logprob_native": tf_nat["mean_logprob"],
                        "mean_logprob_reconstructed": tf_rec["mean_logprob"],
                        "norm_envelope_l2": NORM_ENVELOPE_L2,
                    }
                )
                del recon
            _free_cuda()
            print(
                f"[G01-D01F4-G00-D01] native-vs-compact {index + 1}/64 "
                f"{meta['stratum']}:{meta['id']}",
                flush=True,
            )
        if native_rows:
            _write_csv(out / "native_vs_compact_semantic.csv", native_rows)

    if serving_ok and local_n_ok and not existing_pass:
        print("[G01-D01F4-G00-D01] TASK 7 DirectEOpt compact", flush=True)
        ran_direct = True
        compact_pair_deltas: list[float] = []
        compact_free_deltas: list[float] = []
        restore_done = False
        for meta in subset["rows"]:
            if not is_diagnostic_history(meta):
                continue
            item = load_public_item(source, meta)
            selected = select_history_pairs(item, tokenizer)
            pairs = selected["pairs"]
            if not pairs:
                continue
            single = [pairs[-1]]
            for condition, use_pairs in (("single", single), ("multi", pairs)):
                opt = _optimize_values(chassis, tokenizer, pca, alt_b, use_pairs, native=False)
                commit_compact_e(
                    chassis,
                    opt["keys"],
                    opt["values"],
                    opt["occupancy"],
                    opt["strength"],
                )
                hash_before = hash_state(chassis.state)
                e_before = e_hash(chassis.state)
                eval_e = _eval_pairs_tf(
                    chassis,
                    tokenizer,
                    pca,
                    alt_b,
                    opt["users"],
                    opt["assistants"],
                    max_new=frozen_max_new,
                )
                slots = _slot_diagnostics(chassis, tokenizer, pca, opt["users"])
                untouched = True
                if chassis.state.E is not None:
                    occ = chassis.state.E.occupancy > 0
                    n_occ = int(occ.sum().item())
                    untouched = n_occ == int(opt["n"])
                slot_rows.append(
                    {
                        "id": meta["id"],
                        "stratum": meta["stratum"],
                        "condition": condition,
                        "n_slots": opt["n"],
                        "correct_key_rank_mean": slots.get("correct_key_rank_mean"),
                        "target_slot_retrieval": int(bool(slots.get("target_slot_retrieval"))),
                        "untouched_slot_identity": int(untouched),
                        "mean_delta_tf": eval_e["mean_delta_tf"],
                        "positive_frac": eval_e["positive_frac"],
                    }
                )
                saved_state = chassis.state.clone()
                chassis.reset_episodic()
                eval_erase = _eval_pairs_tf(
                    chassis,
                    tokenizer,
                    pca,
                    alt_b,
                    opt["users"],
                    opt["assistants"],
                )
                chassis.state = saved_state.clone()
                apply_runtime_kind(chassis.runtime, "force-no-memory")
                eval_fnm = _eval_pairs_tf(
                    chassis,
                    tokenizer,
                    pca,
                    alt_b,
                    opt["users"],
                    opt["assistants"],
                    force_no_memory=True,
                )
                chassis.runtime = RuntimeOverrides()
                chassis.state = saved_state.clone()
                sham = sham_restore(chassis.state, sham_pair_id=f"{meta['stratum']}:{meta['id']}")
                chassis.state = sham
                eval_sham = _eval_pairs_tf(
                    chassis, tokenizer, pca, alt_b, opt["users"], opt["assistants"]
                )
                chassis.state = saved_state.clone()
                donor_users = list(opt["users"])
                donor_text_before = generate_chat(
                    chassis, tokenizer, donor_users[-1], max_new=min(64, frozen_max_new)
                )["text"]
                if chassis.state.E is not None:
                    perm = chassis.state.E.values.clone()
                    if int(opt["n"]) >= 2:
                        perm[0], perm[1] = perm[1].clone(), perm[0].clone()
                    else:
                        perm[0] = torch.randn_like(perm[0])
                    donor_e = chassis.state.E.clone()
                    donor_e.values = perm
                    chassis.state = replace_component(chassis.state, E=donor_e)
                donor_text_after = generate_chat(
                    chassis, tokenizer, donor_users[-1], max_new=min(64, frozen_max_new)
                )["text"]
                chassis.state = saved_state.clone()
                hash_after = hash_state(chassis.state)
                causal_rows.append(
                    {
                        "id": meta["id"],
                        "stratum": meta["stratum"],
                        "condition": condition,
                        "hash_before": hash_before,
                        "hash_after": hash_after,
                        "e_hash_before": e_before,
                        "e_hash_after": e_hash(chassis.state),
                        "erase_removes_gain": int(
                            eval_erase["mean_delta_tf"] < eval_e["mean_delta_tf"]
                        ),
                        "fnm_delta_tf": eval_fnm["mean_delta_tf"],
                        "sham_delta_tf": eval_sham["mean_delta_tf"],
                        "donor_text_changed": int(donor_text_before != donor_text_after),
                        "compact_bytes": compact_es_bytes(chassis.state),
                        "native_4096": int(native_4096_present(chassis.state)),
                    }
                )
                for prow in eval_e["rows"]:
                    direct_rows.append(
                        {
                            "id": meta["id"],
                            "stratum": meta["stratum"],
                            "condition": condition,
                            **prow,
                            "final_loss": opt["losses"][-1] if opt["losses"] else None,
                            "steps": DIRECT_EOPT_STEPS,
                        }
                    )
                    compact_pair_deltas.append(float(prow["delta_tf"]))
                    compact_free_deltas.append(float(prow["free_delta"]))
                if condition == "multi" and not restore_done and opt["users"]:
                    snap = out / "snapshot" / f"{meta['stratum']}_{meta['id']}"
                    snap.mkdir(parents=True, exist_ok=True)
                    save_state(chassis.state, snap)
                    write_json(
                        snap / "texts.json",
                        {
                            "user_text": opt["users"][-1],
                            "assistant_text": opt["assistants"][-1],
                        },
                    )
                    tf0 = teacher_forced_logprob(
                        chassis,
                        tokenizer,
                        opt["users"][-1],
                        opt["assistants"][-1],
                        pca=pca,
                        alt_b=alt_b,
                    )
                    held = chassis.state.clone()
                    chassis.reset_episodic()
                    tf0n = teacher_forced_logprob(
                        chassis,
                        tokenizer,
                        opt["users"][-1],
                        opt["assistants"][-1],
                        pca=pca,
                        alt_b=alt_b,
                    )
                    chassis.state = held
                    parent_delta = float(tf0["mean_logprob"]) - float(tf0n["mean_logprob"])
                    worker = out / "worker"
                    parent_pid = os.getpid()
                    live_device = decoder.device
                    decoder.module.to("cpu")
                    _free_cuda()
                    try:
                        _spawn(
                            [
                                sys.executable,
                                "-m",
                                "pom_resa_full",
                                "g01-d01f4-g00-d01-restore-worker",
                                "--snapshot",
                                str(snap),
                                "--alt-b",
                                str(alt_b_path),
                                "--pca",
                                str(pca_path),
                                "--s-static",
                                str(s01_static_path()),
                                "--out",
                                str(worker),
                            ]
                        )
                        restore_payload = json.loads(
                            (worker / "worker_result.json").read_text(encoding="utf-8")
                        )
                        worker_delta = float(restore_payload.get("delta_tf", 0.0))
                        reproduces = (
                            bool(restore_payload.get("ok"))
                            and worker_delta > 0.0
                            and abs(worker_delta - parent_delta) <= 0.05
                        )
                        restore_payload["ran"] = True
                        restore_payload["parent_pid"] = parent_pid
                        restore_payload["parent_delta_tf"] = parent_delta
                        restore_payload["reproduces_effect"] = reproduces
                        restore_payload["ok"] = (
                            reproduces and int(restore_payload.get("pid", parent_pid)) != parent_pid
                        )
                    except (RuntimeError, OSError, json.JSONDecodeError) as exc:
                        restore_payload = {"ok": False, "ran": True, "error": str(exc)}
                    finally:
                        decoder.module.to(live_device)
                        _free_cuda()
                    restore_done = True
                del opt
                _free_cuda()
            print(
                f"[G01-D01F4-G00-D01] DirectEOpt {meta['stratum']}:{meta['id']}",
                flush=True,
            )
        if direct_rows:
            _write_csv(out / "direct_eopt_results.csv", direct_rows)
        mean_dtf = _mean(compact_pair_deltas)
        pos = _mean([1.0 if x > 0.0 else 0.0 for x in compact_pair_deltas])
        mean_free = _mean(compact_free_deltas)
        erase_ok = bool(causal_rows) and all(
            int(r.get("erase_removes_gain", 0)) == 1 for r in causal_rows
        )
        donor_ok = any(int(r.get("donor_text_changed", 0)) == 1 for r in causal_rows)
        restore_ok = bool(restore_payload.get("ok")) and bool(restore_payload.get("ran"))
        compact_direct_pass = bool(
            tf_pass_direct(mean_dtf, pos, mean_free) and erase_ok and donor_ok and restore_ok
        )
        if not compact_direct_pass:
            print("[G01-D01F4-G00-D01] TASK 9 native 4096 DirectOpt", flush=True)
            ran_native_direct = True
            native_deltas: list[float] = []
            native_free: list[float] = []
            for meta in subset["rows"]:
                if not is_diagnostic_history(meta):
                    continue
                item = load_public_item(source, meta)
                selected = select_history_pairs(item, tokenizer)
                pairs = selected["pairs"]
                if not pairs:
                    continue
                opt = _optimize_values(chassis, tokenizer, pca, alt_b, pairs, native=True)
                eval_n = _eval_pairs_tf(
                    chassis,
                    tokenizer,
                    pca,
                    alt_b,
                    opt["users"],
                    opt["assistants"],
                    native_values=opt["native_values"],
                    keys=opt["keys"],
                    occupancy=opt["occupancy"],
                    max_new=frozen_max_new,
                )
                for prow in eval_n["rows"]:
                    native_direct_rows.append(
                        {
                            "id": meta["id"],
                            "stratum": meta["stratum"],
                            "condition": "native_multi",
                            **prow,
                            "canonical": False,
                        }
                    )
                    native_deltas.append(float(prow["delta_tf"]))
                    native_free.append(float(prow["free_delta"]))
                del opt
                _free_cuda()
            if native_direct_rows:
                _write_csv(out / "direct_native_results.csv", native_direct_rows)
            native_direct_pass = tf_pass_direct(
                _mean(native_deltas),
                _mean([1.0 if x > 0.0 else 0.0 for x in native_deltas]),
                _mean(native_free),
            )
        completed = True

    if not rescore_rows:
        _empty_skip_csv(out / "existing_encoding_rescore.csv", stop_reason or "not_reached")
    if not native_rows:
        _empty_skip_csv(out / "native_vs_compact_semantic.csv", stop_reason or "not_reached")
    if not direct_rows:
        _empty_skip_csv(out / "direct_eopt_results.csv", stop_reason or "not_reached")
    if not native_direct_rows:
        _empty_skip_csv(out / "direct_native_results.csv", stop_reason or "not_reached")
    if not slot_rows:
        _empty_skip_csv(out / "slot_localization.csv", stop_reason or "not_reached")
    else:
        _write_csv(out / "slot_localization.csv", slot_rows)
    if not causal_rows:
        _empty_skip_csv(out / "causal_controls.csv", stop_reason or "not_reached")
    else:
        _write_csv(out / "causal_controls.csv", causal_rows)
    if not competence_rows and serving_ok:
        _empty_skip_csv(out / "local_no_memory_competence.csv", stop_reason or "not_reached")

    write_json(out / "restore_replay.json", restore_payload)
    census = census_state(chassis.state)
    write_json(
        out / "state_census.json",
        {
            **census.as_dict(),
            "compact_bytes": compact_es_bytes(chassis.state),
            "native_4096_present": native_4096_present(chassis.state),
            "hard_ceiling": HARD_CEILING_BYTES,
            "schema": G01_8B_SCHEMA_VERSION,
        },
    )
    hidden_undeclared = chassis.hidden_carrier_scan()
    write_json(
        out / "hidden_carrier_audit.json",
        {
            "undeclared": hidden_undeclared,
            "ok": hidden_undeclared == [],
            "status": "PASS_declared_only" if hidden_undeclared == [] else "FAIL",
        },
    )

    loc = classify_localization(
        serving_envelope_ok=serving_ok,
        local_n_ok=local_n_ok,
        existing_encoding_tf_pass=existing_pass,
        compact_direct_pass=compact_direct_pass,
        native_direct_pass=native_direct_pass,
        ran_direct=ran_direct,
        ran_native_direct=ran_native_direct,
        judge_ok=judge_ok or not serving_ok,
        completed=completed or (not serving_ok) or (serving_ok and not local_n_ok),
    )
    loc["encoding_summary"] = encoding_summary
    loc["local_mean_n"] = mean_n if serving_ok else None
    loc["remote_public_8b_mean_n"] = PUBLIC_REMOTE_8B_MEAN_N
    loc["frozen_max_new"] = frozen_max_new if serving_ok else None
    loc["sealed_g00"] = {
        "primary": G00_CLASS_B,
        "final_hidden_delta": SEALED_G00_FINAL_HIDDEN_DELTA,
        "pooled_delta": SEALED_G00_POOLED_DELTA,
        "nonempty_n": SEALED_G00_NONEMPTY_N,
        "fnm_n": SEALED_G00_FNM_N,
        "compact_bytes": SEALED_G00_COMPACT_BYTES,
        "max_new": SEALED_G00_MAX_NEW,
        "classification_sha256": EXPECTED_G00_CLASSIFICATION_SHA256,
    }
    loc["does_not_score_trap"] = True
    loc["trained_governance"] = False
    loc["trained_fevg"] = False
    loc["opened_61000"] = False
    loc["f12_implemented"] = False
    write_json(out / "scientific_localization.json", loc)
    write_json(out / "next_stage_readiness.json", next_stage_for(str(loc["primary"])))

    verify_sealed(g00_snap, G00_REQUIRED_ARTIFACTS, g00_dir())
    recheck_sealed(prior)

    wall = time.perf_counter() - t0
    peak_live = _peak_alloc_bytes()
    hours = wall / 3600.0
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    write_json(
        out / "resource_snapshot.json",
        {
            "accelerator_hours": hours,
            "failed_run_compute_hours": PRIOR_FAILED_RUN_HOURS,
            "wall_time_s": wall,
            "peak_vram_bytes": peak_live,
            "gpu_name": gpu_name,
            "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
            "charged_usd_not_estimated": True,
            "charged_usd_status": CHARGED_STATUS_PENDING,
            "hard_stop_usd": HARD_STOP_USD,
            "remaining_authorization_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
            "remote_api": {
                "provider_reported": bool(judge_usage.get("cost_reported")),
                "cost_usd": judge_usage.get("cost_usd"),
                "n_calls": judge_usage.get("n_calls"),
                "prompt_tokens": judge_usage.get("prompt_tokens"),
                "completion_tokens": judge_usage.get("completion_tokens"),
                "estimated": False,
                "flush_lost_after_census_crash": bool(
                    judge_usage.get("flush_lost_after_census_crash")
                ),
            },
        },
    )
    write_json(
        out / "summary.json",
        {
            "work_package": WORK_PACKAGE,
            "primary": loc["primary"],
            "g00_primary_unaltered": G00_CLASS_B,
            "trained_governance": False,
            "trained_fevg": False,
            "opened_61000": False,
            "serving_ok": serving_ok,
            "local_n_ok": local_n_ok,
            "local_mean_n": mean_n if serving_ok else None,
            "frozen_max_new": frozen_max_new if serving_ok else None,
            "g00_report_commit": identity["g00_report_commit"],
        },
    )
    records = [
        file_record(out / name, git_tracked=name != "manifest.json")
        for name in REQUIRED_ARTIFACTS[:-1]
        if (out / name).is_file()
    ]
    write_manifest(out / "manifest.json", records, work_package=WORK_PACKAGE)
    if persist_ledger:
        quote = load_provider_quote()
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                quote,
                work_package=WORK_PACKAGE,
                description=(
                    "G01-D01F4-G00-D01 local Qwen3-8B semantic compact-E autopsy; USD not estimated"
                ),
                accelerator_hours=hours,
                peak_vram_bytes=peak_live,
                gpu_name=gpu_name,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    decoder.assert_still_frozen()
    return {"out_dir": str(out), "summary": json.loads((out / "summary.json").read_text())}


def main() -> int:
    payload = run_g01_d01f4_g00_d01()
    json.dump({"ok": True, **payload["summary"], "out_dir": payload["out_dir"]}, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
