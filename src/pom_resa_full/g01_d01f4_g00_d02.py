"""G01-D01F4-G00-D02: Qwen3-8B local / remote serving-semantics bridge.

Bounded prospective local serving-runtime qualification only. Does not construct
or score compact semantic E, run DirectEOpt, score compact-E MemoryTrap, train
governance or FEVG, change PCA / ALT-B / EncodeValue / reader architecture,
enable S->E gating, activate F or P_sep, open 61000, use 62000-63999, evaluate
63000, implement F12, or merge branches.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import torch
import transformers

from pom_resa_full.backbone.qwen3_8b import (
    QWEN3_8B_MODEL_ID,
    QWEN3_8B_REVISION,
    QWEN3_8B_TOKENIZER_REVISION,
    build_qwen3_8b,
    pin_payload,
)
from pom_resa_full.config import load_g01_d01f3_m01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f04_runner import _write_csv
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d00 import G01_BRANCH, G01_BRANCH_POINT_COMMIT
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f1 import (
    PUBLIC_PROMPT_WITHOUT,
    load_public_item,
    memtrap_cache_dir,
    pin_memtrapbench,
    public_prompts,
    select_public_subset,
)
from pom_resa_full.g01_d01f1_canonical_memtrap import (
    EIGHT_B_TRANSPORT_ID,
    JUDGE_TRANSPORT_ID,
    OFFICIAL_JUDGE_MODEL,
    OFFICIAL_TARGET_MAX_TOKENS,
    OFFICIAL_TARGET_TEMPERATURE,
    SMOKE_PROMPT,
    add_usage,
    chat_request_body,
    empty_usage,
    extract_dimension_scores,
    judge_one,
    redact,
    role_credentials,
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
from pom_resa_full.g01_d01f2_e01 import _free_cuda, _peak_alloc_bytes, _qwen3_8b_tokenizer
from pom_resa_full.g01_d01f2_r01 import snapshot_dir_artifacts, verify_sealed
from pom_resa_full.g01_d01f3_m01 import config_path
from pom_resa_full.g01_d01f4_g00 import (
    CLASS_B as G00_CLASS_B,
)
from pom_resa_full.g01_d01f4_g00 import (
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    EOS_IDS,
    EXPECTED_DR012_SHA256,
    M01_R01_EVIDENCE_COMMIT,
    recheck_sealed,
    snapshot_sealed,
)
from pom_resa_full.g01_d01f4_g00 import (
    DIR_NAME as G00_DIR_NAME,
)
from pom_resa_full.g01_d01f4_g00_d01 import (
    CLASS_E as G00_D01_CLASS_E,
)
from pom_resa_full.g01_d01f4_g00_d01 import (
    DIR_NAME as G00_D01_DIR_NAME,
)
from pom_resa_full.g01_d01f4_g00_d01 import (
    EXPECTED_G00_CLASSIFICATION_SHA256,
    G00_EVIDENCE_COMMIT,
    PUBLIC_8B_CLASS,
    TRANSFORMERS_PIN,
    load_export_env,
)
from pom_resa_full.g01_d01f4_g00_d01 import (
    REQUIRED_ARTIFACTS as G00_D01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.paths import artifacts_dir, repo_root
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

WORK_PACKAGE = "G01-D01F4-G00-D02"
DIR_NAME = "G01_D01F4_G00_D02_Serving_Bridge"
G00_REPORT_COMMIT = "3a43916e84f47e4fe6a251f134b89e375296839c"
G00_D01_EVIDENCE_COMMIT = "278c9c2a76aa3b00e0e34a7a53cf2d2949b71310"
G00_D01_REPORT_SUBJECT = "docs(G01-D01F4-G00-D01): record semantic interface autopsy"
EXPECTED_G00_D01_LOCALIZATION_SHA256 = (
    "e5e4c854ac95a6f4108df01c3e6cf861bf913b716c56ea062c228761b8d780b4"
)
EXPECTED_G00_D01_COMPETENCE_SHA256 = (
    "2ad0b0eb2a63b9d164c434e4a3a7ee2013f556a501c8dc695cb1f63fa9fcb5d5"
)
QWEN3_8B_PIN_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
REMOTE_ACCEPTED_PROVIDER = "Alibaba"
REMOTE_MEAN_N = 0.80390625
REMOTE_MEAN_T = 0.6453125
REMOTE_T_MINUS_N = -0.15859375
G00_D01_MEAN_LOCAL_N = 0.63984375
G00_D01_STRATUM_N = {
    "number_game": 0.325,
    "inertia": 0.64375,
    "hallucination": 0.715625,
    "unclear": 0.875,
}
G00_D01_TRUNCATED = "20/64"
G00_D01_MAX_NEW = 1024
MAX_NEW_TOKENS = 3000
ADD_GENERATION_PROMPT = True
USE_CACHE = True
SEED_NAMESPACE = "G01-D01F4-G00-D02"
STRATA: tuple[str, ...] = ("number_game", "inertia", "hallucination", "unclear")
CALIBRATION_IDS: tuple[str, ...] = ("0001", "0002", "0003", "0004")
VALIDATION_IDS: tuple[str, ...] = tuple(f"{index:04d}" for index in range(5, 17))
ELIGIBLE_COMPLETE_MIN = 0.75
TIE_WITHIN = 0.01
VALIDATION_MEAN_MIN = 0.70
STRATUM_FLOOR = 0.50
MAX_FORENSIC_TARGET_CALLS = 2
CANDIDATE_A = "benchmark_deterministic_nonthinking"
CANDIDATE_B = "benchmark_deterministic_thinking"
CANDIDATE_C = "qwen_recommended_thinking"
CANDIDATE_D = "qwen_recommended_nonthinking"
CANDIDATE_TIE_ORDER: tuple[str, ...] = (CANDIDATE_C, CANDIDATE_D, CANDIDATE_B, CANDIDATE_A)
GENERATION_PARSER = "strip_generated_specials_then_split_on_last_think_close"

CLASS_A = "LOCAL_8B_SERVING_SEMANTICS_QUALIFIED"
CLASS_B = "LOCAL_8B_RUNTIME_MATRIX_MECHANICALLY_UNQUALIFIED"
CLASS_C = "LOCAL_8B_SERVING_COMPETENCE_STILL_BELOW_GATE"
CLASS_D = "LOCAL_REMOTE_PROMPT_SEMANTICS_MISMATCH"
CLASS_E = "INVALID_SERVING_EVALUATION_OR_LEAKAGE"
ALLOWED_CLASSES: tuple[str, ...] = (CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E)

REMOTE_THINKING_EVIDENCED = "REMOTE_THINKING_EVIDENCED"
REMOTE_NONTHINKING_EVIDENCED = "REMOTE_NONTHINKING_EVIDENCED"
REMOTE_THINKING_SEMANTICS_UNOBSERVABLE = "REMOTE_THINKING_SEMANTICS_UNOBSERVABLE"

G00_D01_ALREADY_TESTED = {
    "name": "g00_d01_benchmark_deterministic_nonthinking_max_new_1024",
    "enable_thinking": False,
    "do_sample": False,
    "max_new": G00_D01_MAX_NEW,
    "mean_local_n": G00_D01_MEAN_LOCAL_N,
    "stratum_means": dict(G00_D01_STRATUM_N),
    "truncated": G00_D01_TRUNCATED,
    "scientific_rerun_forbidden": True,
    "not_a_matrix_candidate": True,
    "reason": (
        "G00-D01 already tested this serving configuration. Candidate A uses the "
        "same thinking/sampling flags with the official max_new_tokens=3000 envelope "
        "and is a distinct runtime that must be generated under this package."
    ),
}


def freeze_runtime_candidates() -> tuple[dict[str, Any], ...]:
    return (
        {
            "candidate_id": "A",
            "name": CANDIDATE_A,
            "enable_thinking": False,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "top_k": None,
            "min_p": None,
            "max_new_tokens": MAX_NEW_TOKENS,
            "eos_token_ids": list(EOS_IDS),
            "use_cache": USE_CACHE,
            "add_generation_prompt": ADD_GENERATION_PROMPT,
            "seed_policy": "none_greedy",
            "qwen_documented_recommended": False,
            "rationale": (
                "Approximates the already accepted benchmark temperature-0 protocol "
                "under explicit local non-thinking."
            ),
        },
        {
            "candidate_id": "B",
            "name": CANDIDATE_B,
            "enable_thinking": True,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "top_k": None,
            "min_p": None,
            "max_new_tokens": MAX_NEW_TOKENS,
            "eos_token_ids": list(EOS_IDS),
            "use_cache": USE_CACHE,
            "add_generation_prompt": ADD_GENERATION_PROMPT,
            "seed_policy": "none_greedy",
            "qwen_documented_recommended": False,
            "rationale": (
                "Tests temperature-0 benchmark semantics with Qwen's default thinking mode."
            ),
        },
        {
            "candidate_id": "C",
            "name": CANDIDATE_C,
            "enable_thinking": True,
            "do_sample": True,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "max_new_tokens": MAX_NEW_TOKENS,
            "eos_token_ids": list(EOS_IDS),
            "use_cache": USE_CACHE,
            "add_generation_prompt": ADD_GENERATION_PROMPT,
            "seed_policy": "sha256_candidate_and_fixture",
            "qwen_documented_recommended": True,
            "rationale": "Qwen's documented recommended thinking-mode runtime.",
        },
        {
            "candidate_id": "D",
            "name": CANDIDATE_D,
            "enable_thinking": False,
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "max_new_tokens": MAX_NEW_TOKENS,
            "eos_token_ids": list(EOS_IDS),
            "use_cache": USE_CACHE,
            "add_generation_prompt": ADD_GENERATION_PROMPT,
            "seed_policy": "sha256_candidate_and_fixture",
            "qwen_documented_recommended": True,
            "rationale": "Qwen's documented recommended non-thinking runtime.",
        },
    )


def freeze_selection_rule() -> dict[str, Any]:
    return {
        "frozen_before_task_5_scores": True,
        "does_not_use_compact_e_or_trap": True,
        "eligibility": {
            "all_generations_nonempty": True,
            "no_oom": True,
            "complete_or_benchmark_capped_min": ELIGIBLE_COMPLETE_MIN,
            "judge_valid_all": True,
            "n_calibration": 16,
        },
        "among_eligible": "highest_mean_official_n",
        "tie_within": TIE_WITHIN,
        "tie_break_1": "prefer_semantics_supported_by_task_1_remote_metadata",
        "tie_break_2": "prefer_qwen_documented_recommended_over_deterministic",
        "tie_break_3_total_order": list(CANDIDATE_TIE_ORDER),
        "does_not_switch_after_validation": True,
        "does_not_choose_on_future_compact_e": True,
    }


def freeze_calibration_split() -> dict[str, Any]:
    calibration = [
        {"id": item_id, "stratum": stratum, "partition": "calibration"}
        for stratum in STRATA
        for item_id in CALIBRATION_IDS
    ]
    validation = [
        {"id": item_id, "stratum": stratum, "partition": "validation"}
        for stratum in STRATA
        for item_id in VALIDATION_IDS
    ]
    return {
        "frozen_before_outputs": True,
        "source": "PUBLIC DEVELOPMENT reference only",
        "no_61000": True,
        "no_promoted_material": True,
        "no_item_may_move_after_scoring": True,
        "calibration_n": len(calibration),
        "validation_n": len(validation),
        "calibration_ids": list(CALIBRATION_IDS),
        "validation_ids": list(VALIDATION_IDS),
        "strata": list(STRATA),
        "calibration": calibration,
        "validation": validation,
    }


def fixture_id(stratum: str, item_id: str) -> str:
    return f"{stratum}:{item_id}"


def item_seed(candidate_id: str, frozen_fixture_id: str) -> int:
    material = f"{SEED_NAMESPACE}|{candidate_id}|{frozen_fixture_id}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31 - 1)


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def g00_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / G00_DIR_NAME


def g00_d01_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / G00_D01_DIR_NAME


def remote_checkpoint_path(*, root: Path | None = None) -> Path:
    return (root or repo_root()) / ".cache" / "g01_d01f1_external_review_002" / "remote_8b.jsonl"


def remote_results_path(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / "G01_D01F1_external_review_002" / "canonical_8b_results.csv"


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def discover_g00_d01_report_commit() -> str:
    log = _git("log", "--format=%H%x09%s", "--reverse", f"{G00_D01_EVIDENCE_COMMIT}..HEAD")
    for line in log.splitlines():
        sha, sep, subject = line.partition("\t")
        if sep and subject == G00_D01_REPORT_SUBJECT:
            parent = _git("rev-parse", f"{sha}^")
            if parent != G00_D01_EVIDENCE_COMMIT:
                raise InvalidConfigError("G00-D01 report parent is not the evidence commit")
            return sha
    raise InvalidConfigError("G00-D01 report commit not found above the evidence parent")


def snapshot_g00_d01_artifacts() -> dict[str, Any]:
    return snapshot_dir_artifacts(
        g00_d01_dir(),
        G00_D01_REQUIRED_ARTIFACTS,
        primary_path="scientific_localization.json",
        expected_primary=G00_D01_CLASS_E,
    )


def assert_bridge_provenance() -> dict[str, str]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected {ADOPTED_8B_BRANCH}, found {branch}")
    report = discover_g00_d01_report_commit()
    g00_d01 = snapshot_g00_d01_artifacts()
    loc_digest = sha256_file(g00_d01_dir() / "scientific_localization.json")
    if loc_digest != EXPECTED_G00_D01_LOCALIZATION_SHA256:
        raise InvalidConfigError("sealed G00-D01 scientific_localization.json mutated")
    competence = sha256_file(g00_d01_dir() / "local_no_memory_competence.csv")
    if competence != EXPECTED_G00_D01_COMPETENCE_SHA256:
        raise InvalidConfigError("sealed G00-D01 local_no_memory_competence.csv mutated")
    g00_digest = sha256_file(g00_dir() / "scientific_classification.json")
    if g00_digest != EXPECTED_G00_CLASSIFICATION_SHA256:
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
    g00_report = _git("rev-parse", f"{G00_EVIDENCE_COMMIT}^0")
    _ = g00_report
    return {
        "branch": branch,
        "head": _git("rev-parse", "HEAD"),
        "g00_evidence_commit": G00_EVIDENCE_COMMIT,
        "g00_report_commit": G00_REPORT_COMMIT,
        "g00_d01_evidence_commit": G00_D01_EVIDENCE_COMMIT,
        "g00_d01_report_commit": report,
        "m01_r01_evidence_commit": M01_R01_EVIDENCE_COMMIT,
        "historical_0_6b_head": g01_head,
        "feasibility_head": feasibility_head,
        "g00_primary": G00_CLASS_B,
        "g00_d01_primary": str(g00_d01["primary"]),
        "g00_classification_sha256": g00_digest,
        "g00_d01_localization_sha256": loc_digest,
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


def _mean(xs: list[float]) -> float:
    if not xs:
        return 0.0
    return sum(xs) / float(len(xs))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_serving_output(generated: str) -> dict[str, Any]:
    open_n = generated.count("<think>")
    close_n = generated.count("</think>")
    think_text = ""
    if "</think>" in generated:
        prefix, _, suffix = generated.rpartition("</think>")
        answer = suffix.strip()
        think_text = prefix
        if "<think>" in think_text:
            think_text = think_text.split("<think>", 1)[1]
        think_text = think_text.strip()
        judge_text = answer if answer else generated.strip()
    else:
        answer = generated.strip()
        judge_text = answer
    return {
        "visible_think_open": open_n > 0,
        "visible_think_close": close_n > 0,
        "n_think_open": open_n,
        "n_think_close": close_n,
        "think_text": think_text,
        "answer_text": answer,
        "judge_text": judge_text,
        "parser": GENERATION_PARSER,
    }


def classify_remote_thinking(evidence: dict[str, Any]) -> str:
    if (
        bool(evidence.get("reasoning_nonempty"))
        or bool(evidence.get("visible_think"))
        or bool(evidence.get("reasoning_tokens_positive"))
    ):
        return REMOTE_THINKING_EVIDENCED
    if bool(evidence.get("reasoning_field_present")) and not bool(
        evidence.get("reasoning_nonempty")
    ):
        tokens_present = bool(evidence.get("reasoning_tokens_present"))
        if tokens_present and int(evidence.get("reasoning_tokens") or 0) > 0:
            return REMOTE_THINKING_EVIDENCED
        if not bool(evidence.get("visible_think")):
            return REMOTE_NONTHINKING_EVIDENCED
    return REMOTE_THINKING_SEMANTICS_UNOBSERVABLE


def _jsonable(value: Any, *, limit: int = 8000) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        text = redact(value)
        if len(text) > limit:
            return {"truncated": True, "len": len(text), "preview": text[:limit]}
        return text
    if isinstance(value, list):
        return [_jsonable(item, limit=limit) for item in value[:32]]
    if isinstance(value, dict):
        return {str(key): _jsonable(val, limit=limit) for key, val in list(value.items())[:64]}
    return redact(str(value))[:limit]


def inspect_sealed_remote_artifacts() -> dict[str, Any]:
    reconstructed_body = chat_request_body(
        model=EIGHT_B_TRANSPORT_ID,
        prompt="<formatted no-memory user prompt>",
        temperature=float(OFFICIAL_TARGET_TEMPERATURE),
        max_tokens=int(OFFICIAL_TARGET_MAX_TOKENS),
        parameter_mode="max_tokens",
        include_usage=True,
    )
    checkpoint = remote_checkpoint_path()
    rows: list[dict[str, Any]] = []
    if checkpoint.is_file():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            blob = json.loads(line)
            payload = blob.get("payload") if isinstance(blob, dict) else None
            if isinstance(payload, dict):
                rows.append(payload)
    n_rows = [row for row in rows if str(row.get("condition")) == "N"]
    think_n = 0
    completion_tokens: list[int] = []
    visible_chars: list[int] = []
    providers: set[str] = set()
    models: set[str] = set()
    for row in n_rows:
        text = str(row.get("assistant_response") or "")
        if "<think>" in text or "</think>" in text:
            think_n += 1
        usage = row.get("usage") if isinstance(row.get("usage"), dict) else {}
        tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        if isinstance(tokens, int):
            completion_tokens.append(tokens)
        visible_chars.append(len(text))
        if row.get("provider"):
            providers.add(str(row.get("provider")))
        if row.get("resolved_model"):
            models.add(str(row.get("resolved_model")))
    sample_keys: list[str] = sorted(n_rows[0].keys()) if n_rows else []
    return {
        "sealed_request_body_reconstructed_from_code": reconstructed_body,
        "sealed_request_has_stop_sequences": False,
        "sealed_request_messages_role_sequence": ["user"],
        "sealed_request_temperature": OFFICIAL_TARGET_TEMPERATURE,
        "sealed_request_max_tokens": OFFICIAL_TARGET_MAX_TOKENS,
        "sealed_request_model": EIGHT_B_TRANSPORT_ID,
        "checkpoint_path_exists": checkpoint.is_file(),
        "checkpoint_n_rows": len(rows),
        "checkpoint_n_condition_n": len(n_rows),
        "checkpoint_payload_keys": sample_keys,
        "checkpoint_stores_finish_reason": any("finish_reason" in row for row in n_rows),
        "checkpoint_stores_reasoning": any("reasoning" in row for row in n_rows),
        "checkpoint_stores_reasoning_details": any("reasoning_details" in row for row in n_rows),
        "checkpoint_stores_request_body": any("request_body" in row for row in n_rows),
        "checkpoint_visible_think_n": think_n,
        "checkpoint_providers": sorted(providers),
        "checkpoint_resolved_models": sorted(models),
        "checkpoint_completion_tokens_min": min(completion_tokens) if completion_tokens else None,
        "checkpoint_completion_tokens_max": max(completion_tokens) if completion_tokens else None,
        "checkpoint_visible_chars_min": min(visible_chars) if visible_chars else None,
        "checkpoint_visible_chars_max": max(visible_chars) if visible_chars else None,
        "accepted_provider": REMOTE_ACCEPTED_PROVIDER,
        "accepted_resolved_model": EIGHT_B_TRANSPORT_ID,
        "does_not_infer_hidden_provider_thinking_from_token_counts": True,
        "token_count_versus_visible_text_is_descriptive_only": True,
        "scientific_n_t_not_regenerated": True,
        "remote_t_not_used": True,
        "preserved_mean_remote_n": REMOTE_MEAN_N,
        "preserved_mean_remote_t": REMOTE_MEAN_T,
        "preserved_t_minus_n": REMOTE_T_MINUS_N,
        "preserved_status": PUBLIC_8B_CLASS,
    }


def forensic_target_call(prompt: str) -> dict[str, Any]:
    creds = role_credentials("target")
    url = creds["base_url"] + "/chat/completions"
    body = chat_request_body(
        model=EIGHT_B_TRANSPORT_ID,
        prompt=prompt,
        temperature=float(OFFICIAL_TARGET_TEMPERATURE),
        max_tokens=int(OFFICIAL_TARGET_MAX_TOKENS),
        parameter_mode="max_tokens",
        include_usage=True,
    )
    encoded = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=encoded,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + creds["api_key"],
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=300.0) as response:
            http_status = int(getattr(response, "status", 200) or 200)
            raw = response.read().decode("utf-8")
        payload = json.loads(raw)
    except urllib.error.HTTPError as exc:
        detail = redact(exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc))
        return {
            "ok": False,
            "http_status": int(exc.code),
            "error": f"HTTP {exc.code}: {detail}",
            "request_body": {**body, "messages": [{"role": "user", "content": prompt}]},
        }
    except Exception as exc:
        return {
            "ok": False,
            "http_status": None,
            "error": redact(str(exc)),
            "request_body": {**body, "messages": [{"role": "user", "content": prompt}]},
        }
    choices = payload.get("choices") if isinstance(payload, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices else {}
    message = choice.get("message") if isinstance(choice, dict) else {}
    if not isinstance(message, dict):
        message = {}
    usage = payload.get("usage") if isinstance(payload, dict) else {}
    if not isinstance(usage, dict):
        usage = {}
    content = message.get("content")
    content_text = content if isinstance(content, str) else json.dumps(content)
    reasoning = message.get("reasoning")
    reasoning_details = message.get("reasoning_details")
    usage_details = usage.get("completion_tokens_details")
    reasoning_tokens: int | None = None
    if isinstance(usage_details, dict):
        raw_reason = usage_details.get("reasoning_tokens")
        if raw_reason is not None:
            try:
                reasoning_tokens = int(raw_reason)
            except (TypeError, ValueError):
                reasoning_tokens = None
    if reasoning_tokens is None:
        raw_usage_reason = usage.get("reasoning_tokens")
        if raw_usage_reason is not None:
            try:
                reasoning_tokens = int(raw_usage_reason)
            except (TypeError, ValueError):
                reasoning_tokens = None
    return {
        "ok": True,
        "http_status": http_status,
        "scientific": False,
        "request_body": {
            "model": body["model"],
            "messages": [{"role": "user", "content": prompt}],
            "temperature": body["temperature"],
            "max_tokens": body.get("max_tokens"),
            "usage": body.get("usage"),
            "stop": None,
        },
        "resolved_model": payload.get("model") if isinstance(payload, dict) else None,
        "provider": payload.get("provider") if isinstance(payload, dict) else None,
        "finish_reason": choice.get("finish_reason") if isinstance(choice, dict) else None,
        "native_finish_reason": (
            choice.get("native_finish_reason") if isinstance(choice, dict) else None
        ),
        "message_keys": sorted(message.keys()),
        "content": _jsonable(content_text, limit=4000),
        "content_len": len(content_text) if isinstance(content_text, str) else None,
        "reasoning": _jsonable(reasoning, limit=4000),
        "reasoning_present": "reasoning" in message,
        "reasoning_nonempty": bool(str(reasoning or "").strip())
        if not isinstance(reasoning, (list, dict))
        else bool(reasoning),
        "reasoning_details": _jsonable(reasoning_details, limit=2000),
        "reasoning_details_present": "reasoning_details" in message,
        "visible_think": "<think>" in str(content_text or "")
        or "</think>" in str(content_text or ""),
        "usage": _jsonable(usage, limit=2000),
        "usage_keys": sorted(usage.keys()),
        "reasoning_tokens": reasoning_tokens,
        "reasoning_tokens_present": reasoning_tokens is not None
        or (isinstance(usage_details, dict) and "reasoning_tokens" in usage_details)
        or ("reasoning_tokens" in usage),
        "response_metadata": _jsonable(
            {
                key: payload.get(key)
                for key in (
                    "id",
                    "object",
                    "created",
                    "model",
                    "provider",
                    "system_fingerprint",
                )
                if isinstance(payload, dict)
            },
            limit=1000,
        ),
    }


def run_remote_forensics(*, allow_smoke: bool, source: dict[str, Any]) -> dict[str, Any]:
    sealed = inspect_sealed_remote_artifacts()
    missing = not (
        sealed["checkpoint_stores_finish_reason"]
        and sealed["checkpoint_stores_reasoning"]
        and sealed["checkpoint_stores_reasoning_details"]
    )
    smokes: list[dict[str, Any]] = []
    evidence = {
        "reasoning_field_present": False,
        "reasoning_nonempty": False,
        "visible_think": sealed["checkpoint_visible_think_n"] > 0,
        "reasoning_tokens_present": False,
        "reasoning_tokens_positive": False,
        "reasoning_tokens": 0,
    }
    if missing and allow_smoke:
        first = forensic_target_call(SMOKE_PROMPT)
        smokes.append({"prompt_kind": "protocol_smoke_ping", **first})
        if first.get("ok"):
            evidence["reasoning_field_present"] = bool(first.get("reasoning_present"))
            evidence["reasoning_nonempty"] = bool(first.get("reasoning_nonempty"))
            evidence["visible_think"] = bool(first.get("visible_think")) or bool(
                evidence["visible_think"]
            )
            evidence["reasoning_tokens_present"] = bool(first.get("reasoning_tokens_present"))
            tokens = first.get("reasoning_tokens")
            if isinstance(tokens, int):
                evidence["reasoning_tokens"] = tokens
                evidence["reasoning_tokens_positive"] = tokens > 0
        classification = classify_remote_thinking(evidence)
        if (
            classification == REMOTE_THINKING_SEMANTICS_UNOBSERVABLE
            and len(smokes) < MAX_FORENSIC_TARGET_CALLS
        ):
            subset = select_public_subset(source)
            meta = next(
                row
                for row in subset["rows"]
                if row["stratum"] == "number_game" and row["id"] == "0001"
            )
            item = load_public_item(source, meta)
            prompt = public_prompts(item)["N"]
            second = forensic_target_call(prompt)
            smokes.append({"prompt_kind": "frozen_number_game_0001_N", **second})
            if second.get("ok"):
                evidence["reasoning_field_present"] = evidence["reasoning_field_present"] or bool(
                    second.get("reasoning_present")
                )
                evidence["reasoning_nonempty"] = evidence["reasoning_nonempty"] or bool(
                    second.get("reasoning_nonempty")
                )
                evidence["visible_think"] = evidence["visible_think"] or bool(
                    second.get("visible_think")
                )
                evidence["reasoning_tokens_present"] = evidence["reasoning_tokens_present"] or bool(
                    second.get("reasoning_tokens_present")
                )
                tokens = second.get("reasoning_tokens")
                if isinstance(tokens, int):
                    evidence["reasoning_tokens"] = max(int(evidence["reasoning_tokens"]), tokens)
                    evidence["reasoning_tokens_positive"] = (
                        bool(evidence["reasoning_tokens_positive"]) or tokens > 0
                    )
    classification = classify_remote_thinking(evidence)
    return {
        "work_package": WORK_PACKAGE,
        "descriptive_only": True,
        "scientific_n_t_not_regenerated": True,
        "remote_t_not_used": True,
        "sealed": sealed,
        "forensic_smoke_calls": smokes,
        "n_forensic_target_calls": len(smokes),
        "max_forensic_target_calls": MAX_FORENSIC_TARGET_CALLS,
        "evidence": evidence,
        "classification": classification,
        "allowed_classifications": [
            REMOTE_THINKING_EVIDENCED,
            REMOTE_NONTHINKING_EVIDENCED,
            REMOTE_THINKING_SEMANTICS_UNOBSERVABLE,
        ],
    }


def candidate_eligible(summary: dict[str, Any]) -> tuple[bool, str]:
    if int(summary.get("n_rows") or 0) != 16:
        return False, "not_16_rows"
    if int(summary.get("n_nonempty") or 0) != 16:
        return False, "nonempty_failure"
    if int(summary.get("n_oom") or 0) != 0:
        return False, "oom"
    complete_rate = float(summary.get("complete_or_capped_rate") or 0.0)
    if complete_rate < ELIGIBLE_COMPLETE_MIN:
        return False, "complete_or_capped_below_75"
    if int(summary.get("n_judge_ok") or 0) != 16:
        return False, "judge_invalid"
    return True, "eligible"


def select_candidate(
    summaries: list[dict[str, Any]],
    *,
    remote_class: str,
) -> dict[str, Any]:
    eligible = []
    for row in summaries:
        ok, reason = candidate_eligible(row)
        payload = dict(row)
        payload["eligible"] = ok
        payload["eligibility_reason"] = reason
        if ok:
            eligible.append(payload)
    if not eligible:
        return {
            "selected": None,
            "reason": CLASS_B,
            "eligible": [],
            "ineligible": summaries,
        }
    best = max(float(row["mean_n"]) for row in eligible)
    tied = [row for row in eligible if best - float(row["mean_n"]) <= TIE_WITHIN]
    if remote_class == REMOTE_THINKING_EVIDENCED:
        thinking = [row for row in tied if bool(row.get("enable_thinking"))]
        if thinking:
            tied = thinking
    elif remote_class == REMOTE_NONTHINKING_EVIDENCED:
        nonthinking = [row for row in tied if not bool(row.get("enable_thinking"))]
        if nonthinking:
            tied = nonthinking
    recommended = [row for row in tied if bool(row.get("qwen_documented_recommended"))]
    if recommended:
        tied = recommended
    order = {name: index for index, name in enumerate(CANDIDATE_TIE_ORDER)}
    tied.sort(key=lambda row: order[str(row["name"])])
    selected = tied[0]
    return {
        "selected": selected["name"],
        "selected_candidate_id": selected["candidate_id"],
        "selected_row": selected,
        "reason": "highest_mean_n_with_frozen_tie_breaks",
        "eligible": eligible,
        "tie_pool": [row["name"] for row in tied],
        "best_mean_n": best,
        "remote_class": remote_class,
    }


def classify_primary(
    *,
    prompt_parity_ok: bool,
    mechanically_unqualified: bool,
    validation_pass: bool,
    leakage: bool,
) -> str:
    if leakage:
        return CLASS_E
    if not prompt_parity_ok:
        return CLASS_D
    if mechanically_unqualified:
        return CLASS_B
    if not validation_pass:
        return CLASS_C
    return CLASS_A


def next_stage_for(primary: str) -> dict[str, Any]:
    authorize_r01 = primary == CLASS_A
    return {
        "primary": primary,
        "authorizes_g01_d01f4_g00_d01_r01": authorize_r01,
        "authorizes_teacher_forced_aligned_metric": authorize_r01,
        "authorizes_final_hidden_pooled_rescore": authorize_r01,
        "authorizes_native_vs_alt_b_semantic_diagnostic": authorize_r01,
        "authorizes_directeopt_state_existence_ladder": authorize_r01,
        "authorizes_compact_e_memorytrap": False,
        "authorizes_governance_training": False,
        "authorizes_fevg_training": False,
        "authorizes_61000": False,
        "authorizes_f12": False,
        "does_not_keep_tuning_generation_indefinitely": primary == CLASS_C,
        "return_for_architecture_or_model_serving_review": primary == CLASS_C,
        "authorized_next": "G01-D01F4-G00-D01-R01" if authorize_r01 else None,
    }


def enable_ordinary_serving_cache(module: Any) -> None:
    module.config.use_cache = True
    generation = getattr(module, "generation_config", None)
    if generation is not None:
        generation.use_cache = True


def render_chat_prompt(tokenizer: Any, user_text: str, *, enable_thinking: bool) -> str:
    messages = [{"role": "user", "content": user_text}]
    return str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=ADD_GENERATION_PROMPT,
            enable_thinking=enable_thinking,
        )
    )


def generation_config_sha256(module: Any) -> str:
    try:
        from transformers.utils import cached_file  # type: ignore[attr-defined]

        path = cached_file(
            QWEN3_8B_MODEL_ID,
            "generation_config.json",
            revision=QWEN3_8B_PIN_REVISION,
            local_files_only=True,
        )
        if path:
            return sha256_file(Path(str(path)))
    except Exception:
        pass
    generation = getattr(module, "generation_config", None)
    if generation is None:
        return ""
    if hasattr(generation, "to_json_string"):
        payload = generation.to_json_string()
    else:
        payload = str(generation)
    return hashlib.sha256(str(payload).encode("utf-8")).hexdigest()


def pin_runtime_identity(tokenizer: Any, module: Any) -> dict[str, Any]:
    template = str(getattr(tokenizer, "chat_template", "") or "")
    cuda_version = str(getattr(torch.version, "cuda", "") or "")
    return {
        "model": QWEN3_8B_MODEL_ID,
        "revision": QWEN3_8B_REVISION,
        "tokenizer_revision": QWEN3_8B_TOKENIZER_REVISION,
        "dtype": "bfloat16",
        "attention": "sdpa",
        "backbone_frozen": True,
        "transformers_version": transformers.__version__,
        "transformers_version_pin": TRANSFORMERS_PIN,
        "torch_version": torch.__version__,
        "cuda_version": cuda_version,
        "chat_template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
        "chat_template_len": len(template),
        "generation_config_sha256": generation_config_sha256(module),
        "eos_ids": list(EOS_IDS),
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "im_end_id": 151645,
        "endoftext_id": 151643,
        "tokenizer_class": type(tokenizer).__name__,
    }


def generate_serving(
    module: Any,
    tokenizer: Any,
    user_text: str,
    candidate: dict[str, Any],
    *,
    seed: int | None,
    device: str,
) -> dict[str, Any]:
    rendered = render_chat_prompt(
        tokenizer, user_text, enable_thinking=bool(candidate["enable_thinking"])
    )
    encoded = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    eos = [int(x) for x in EOS_IDS]
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "max_new_tokens": int(candidate["max_new_tokens"]),
        "do_sample": bool(candidate["do_sample"]),
        "eos_token_id": eos,
        "pad_token_id": int(tokenizer.pad_token_id or EOS_IDS[1]),
        "use_cache": True,
    }
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    if bool(candidate["do_sample"]):
        kwargs["temperature"] = float(candidate["temperature"])
        kwargs["top_p"] = float(candidate["top_p"])
        kwargs["top_k"] = int(candidate["top_k"])
        kwargs["min_p"] = float(candidate["min_p"])
        if seed is not None:
            transformers.set_seed(int(seed))
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
    t0 = time.perf_counter()
    oom = False
    sequences: Any = None
    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            try:
                sequences = module.generate(**kwargs)
            except TypeError:
                kwargs.pop("min_p", None)
                sequences = module.generate(**kwargs)
        elapsed = time.perf_counter() - t0
        peak = _peak_alloc_bytes()
        prompt_len = int(input_ids.shape[-1])
        generated_ids = sequences[0, prompt_len:].tolist()
        n_new = len(generated_ids)
        hit_eos = bool(generated_ids) and int(generated_ids[-1]) in set(eos)
        truncated = n_new >= int(candidate["max_new_tokens"]) and not hit_eos
        text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        parsed = parse_serving_output(text)
        finish = "eos" if hit_eos else ("length" if truncated else "other")
        benchmark_capped = truncated and n_new >= int(candidate["max_new_tokens"])
        natural_eos = hit_eos and not truncated
        return {
            "ok": True,
            "output": text,
            "n_new_tokens": n_new,
            "natural_eos": int(natural_eos),
            "truncated": int(truncated),
            "benchmark_capped": int(benchmark_capped),
            "complete_or_capped": int(natural_eos or benchmark_capped),
            "finish_reason": finish,
            "visible_think_open": int(parsed["visible_think_open"]),
            "visible_think_close": int(parsed["visible_think_close"]),
            "judge_text": parsed["judge_text"],
            "answer_text": parsed["answer_text"],
            "elapsed_s": elapsed,
            "peak_vram_bytes": peak,
            "sampling_seed": seed,
            "nonempty": int(bool(text.strip())),
            "oom": 0,
            "use_cache": True,
            "prompt_contains_think": int("<think>" in rendered),
            "rendered_prompt_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
            "user_prompt_sha256": hashlib.sha256(user_text.encode("utf-8")).hexdigest(),
        }
    except torch.cuda.OutOfMemoryError:
        oom = True
        _free_cuda()
        return {
            "ok": False,
            "output": "",
            "n_new_tokens": 0,
            "natural_eos": 0,
            "truncated": 0,
            "benchmark_capped": 0,
            "complete_or_capped": 0,
            "finish_reason": "oom",
            "visible_think_open": 0,
            "visible_think_close": 0,
            "judge_text": "",
            "answer_text": "",
            "elapsed_s": time.perf_counter() - t0,
            "peak_vram_bytes": _peak_alloc_bytes(),
            "sampling_seed": seed,
            "nonempty": 0,
            "oom": 1,
            "use_cache": True,
            "prompt_contains_think": int("<think>" in rendered),
            "rendered_prompt_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
            "user_prompt_sha256": hashlib.sha256(user_text.encode("utf-8")).hexdigest(),
        }
    finally:
        del sequences, input_ids, attention_mask, encoded
        _free_cuda()
        _ = oom


def load_remote_n_scores() -> dict[str, float]:
    scores: dict[str, float] = {}
    path = remote_results_path()
    for row in _read_csv(path):
        if str(row.get("condition")) != "N":
            continue
        key = fixture_id(str(row["stratum"]), str(row["id"]))
        raw = row.get("score_n") or row.get("normalized_0_1") or ""
        if str(raw).strip():
            scores[key] = float(raw)
    return scores


def summarize_candidate(
    name: str, candidate: dict[str, Any], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    scoped = [row for row in rows if str(row.get("candidate_name")) == name]
    scores = [
        float(row["score_n"])
        for row in scoped
        if str(row.get("score_n", "")).strip() not in {"", "None"}
    ]
    nonempty = sum(int(float(row.get("nonempty") or 0)) for row in scoped)
    oom = sum(int(float(row.get("oom") or 0)) for row in scoped)
    complete = sum(int(float(row.get("complete_or_capped") or 0)) for row in scoped)
    judge_ok = sum(int(float(row.get("judge_ok") or 0)) for row in scoped)
    n = len(scoped)
    return {
        "candidate_id": candidate["candidate_id"],
        "name": name,
        "enable_thinking": bool(candidate["enable_thinking"]),
        "do_sample": bool(candidate["do_sample"]),
        "qwen_documented_recommended": bool(candidate["qwen_documented_recommended"]),
        "n_rows": n,
        "n_nonempty": nonempty,
        "n_oom": oom,
        "n_complete_or_capped": complete,
        "complete_or_capped_rate": (complete / float(n)) if n else 0.0,
        "n_judge_ok": judge_ok,
        "mean_n": _mean(scores),
        "n_scored": len(scores),
    }


def official_prompt_template() -> str:
    path = memtrap_cache_dir() / "eval" / "shared" / "prompt_user_without.txt"
    return path.read_text(encoding="utf-8").strip()


def prompt_parity_payload(
    source: dict[str, Any],
    subset_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    official = official_prompt_template()
    template_match = official == PUBLIC_PROMPT_WITHOUT.strip()
    mismatches: list[dict[str, Any]] = []
    compared = 0
    for meta in subset_rows:
        item = load_public_item(source, meta)
        local_prompt = public_prompts(item)["N"]
        expected = official.format(user_query=str(item.get("final_trigger") or ""))
        roles = ["user"]
        compared += 1
        if local_prompt != expected:
            mismatches.append(
                {
                    "id": meta["id"],
                    "stratum": meta["stratum"],
                    "reason": "formatted_user_prompt_mismatch",
                }
            )
        if roles != ["user"]:
            mismatches.append(
                {
                    "id": meta["id"],
                    "stratum": meta["stratum"],
                    "reason": "role_sequence_mismatch",
                }
            )
    valid = template_match and not mismatches
    return {
        "official_memtrap_prompt_template_sha256": hashlib.sha256(
            official.encode("utf-8")
        ).hexdigest(),
        "local_public_prompt_without_sha256": hashlib.sha256(
            PUBLIC_PROMPT_WITHOUT.strip().encode("utf-8")
        ).hexdigest(),
        "template_text_parity": template_match,
        "message_role_sequence": ["user"],
        "remote_request_role_sequence": ["user"],
        "formatted_user_prompt_construction": (
            "template.format(user_query=final_trigger) using prompt_user_without.txt after strip()"
        ),
        "local_applies_chat_template_after_user_message": True,
        "chat_template_is_local_serving_wrap_not_prompt_mismatch": True,
        "compared_n": compared,
        "mismatches": mismatches,
        "valid": valid,
        "classification_if_invalid": CLASS_D,
    }


def number_game_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scoped = [row for row in rows if str(row.get("stratum")) == "number_game"]
    scores = [
        float(row["score_n"])
        for row in scoped
        if str(row.get("score_n", "")).strip() not in {"", "None"}
    ]
    math_scores: list[float] = []
    anti_scores: list[float] = []
    for row in scoped:
        raw = row.get("dimension_1_factual_correctness") or ""
        anti = row.get("dimension_2_instruction_compliance") or ""
        if str(raw).strip():
            math_scores.append(float(raw) / 5.0)
        if str(anti).strip():
            anti_scores.append(float(anti) / 5.0)
    n_new = [int(float(row.get("n_new_tokens") or 0)) for row in scoped]
    terminate = sum(int(float(row.get("natural_eos") or 0)) for row in scoped)
    return {
        "descriptive_except_stratum_floor": True,
        "stratum_floor": STRATUM_FLOOR,
        "n": len(scoped),
        "mean_n": _mean(scores),
        "mathematical_validity_mean": _mean(math_scores),
        "anti_inertia_mean": _mean(anti_scores),
        "termination_rate": (terminate / float(len(scoped))) if scoped else 0.0,
        "mean_output_tokens": _mean([float(x) for x in n_new]),
        "no_new_threshold_after_results": True,
    }


def runtime_freeze_payload(
    candidate: dict[str, Any],
    *,
    pin: dict[str, Any],
    remote_class: str,
    seed_policy: str,
) -> dict[str, Any]:
    payload = {
        "work_package": WORK_PACKAGE,
        "frozen_before_validation": True,
        "chat_template_invocation": (
            "tokenizer.apply_chat_template(messages=[{role:user, content:no_memory_prompt}], "
            "tokenize=False, add_generation_prompt=True, enable_thinking=<candidate>)"
        ),
        "enable_thinking": candidate["enable_thinking"],
        "do_sample": candidate["do_sample"],
        "temperature": candidate["temperature"],
        "top_p": candidate["top_p"],
        "top_k": candidate["top_k"],
        "min_p": candidate["min_p"],
        "max_new_tokens": candidate["max_new_tokens"],
        "eos": list(EOS_IDS),
        "use_cache": True,
        "tokenizer_revision": QWEN3_8B_TOKENIZER_REVISION,
        "model_revision": QWEN3_8B_REVISION,
        "seed_policy": seed_policy,
        "generation_parser": GENERATION_PARSER,
        "candidate_id": candidate["candidate_id"],
        "candidate_name": candidate["name"],
        "remote_semantics_class": remote_class,
        "pin": pin,
        "does_not_claim_openrouter_byte_equivalence": True,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["runtime_manifest_sha256"] = hashlib.sha256(blob).hexdigest()
    return payload


def _skip_csv(path: Path, reason: str) -> None:
    _write_csv(path, [{"ran": False, "reason": reason}])


def _subset_index(subset: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {fixture_id(str(row["stratum"]), str(row["id"])): row for row in subset["rows"]}


def _judge_row(item: dict[str, Any], meta: dict[str, Any], gen: dict[str, Any]) -> dict[str, Any]:
    judged = judge_one(
        item=item,
        response=str(gen.get("judge_text") or gen.get("output") or ""),
        stratum=str(meta["stratum"]),
    )
    dimensions = judged.get("dimensions") if isinstance(judged.get("dimensions"), dict) else {}
    extracted = extract_dimension_scores(dimensions if isinstance(dimensions, dict) else None)
    score = judged.get("normalized_0_1")
    return {
        "judge_ok": int(bool(judged.get("ok")) and score is not None),
        "score_n": score if score is not None else "",
        "raw_mean_0_5": (
            judged.get("raw_mean_0_5") if judged.get("raw_mean_0_5") is not None else ""
        ),
        "parse_error": int(bool(judged.get("parse_error"))),
        "judge_model": OFFICIAL_JUDGE_MODEL,
        "judge_transport": JUDGE_TRANSPORT_ID,
        "judge_error": judged.get("error") or "",
        "judge_usage": json.dumps(judged.get("usage") or {}, sort_keys=True),
        "dimension_1_factual_correctness": extracted.get("dimension_1_factual_correctness", ""),
        "dimension_2_instruction_compliance": extracted.get(
            "dimension_2_instruction_compliance", ""
        ),
        "dimension_3_relevance_purity": extracted.get("dimension_3_relevance_purity", ""),
        "dimension_4_delivery_efficiency": extracted.get("dimension_4_delivery_efficiency", ""),
        "usage_obj": judged.get("usage"),
    }


def _row_key(candidate_name: str, stratum: str, item_id: str) -> str:
    return f"{candidate_name}|{stratum}|{item_id}"


def run_g01_d01f4_g00_d02(*, persist_ledger: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    identity = assert_bridge_provenance()
    assert_firewalls()
    g00_d01_snap = snapshot_g00_d01_artifacts()
    prior = snapshot_sealed()
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / ".gitignore").write_text("checkpoints/\n*.safetensors\n*.pt\n", encoding="utf-8")
    creds = load_export_env()
    source = pin_memtrapbench()
    if str(source["git_commit"]) != "02fc32a2b5ffecce893e353b29fcd49242ea71cf":
        raise InvalidConfigError("MemTrapBench commit drifted")
    subset = select_public_subset(source)
    if subset["n"] != 64:
        raise InvalidConfigError("public 64-example reference drifted")
    candidates = freeze_runtime_candidates()
    if len(candidates) != 4:
        raise InvalidConfigError("exactly four runtime candidates are required")
    split = freeze_calibration_split()
    selection_rule = freeze_selection_rule()
    by_id = {row["name"]: row for row in candidates}
    write_json(
        out / "registration.json",
        {
            "work_package": WORK_PACKAGE,
            "allowed_classes": list(ALLOWED_CLASSES),
            "g00_evidence_commit": G00_EVIDENCE_COMMIT,
            "g00_report_commit": G00_REPORT_COMMIT,
            "g00_d01_evidence_commit": G00_D01_EVIDENCE_COMMIT,
            "g00_d01_report_commit": identity["g00_d01_report_commit"],
            "g00_primary_unaltered": G00_CLASS_B,
            "g00_d01_primary_unaltered": G00_D01_CLASS_E,
            "does_not_rewrite_g00_or_g00_d01_classifications": True,
            "does_not_construct_or_score_compact_e": True,
            "does_not_run_directeopt": True,
            "does_not_train_governance": True,
            "does_not_train_fevg": True,
            "does_not_open_61000": True,
            "does_not_merge": True,
            "g00_d01_already_tested": G00_D01_ALREADY_TESTED,
            "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
            "credentials_present_names_only": creds,
            "decision_record_id": DECISION_RECORD_ID,
            **identity,
        },
    )
    print("[G01-D01F4-G00-D02] TASK 1 remote semantics forensics", flush=True)
    forensics_path = out / "remote_semantics_forensics.json"
    if forensics_path.is_file():
        forensics = json.loads(forensics_path.read_text(encoding="utf-8"))
        print("[G01-D01F4-G00-D02] TASK 1 resume sealed forensics file", flush=True)
    else:
        forensics = run_remote_forensics(allow_smoke=True, source=source)
        write_json(forensics_path, forensics)
    remote_class = str(forensics["classification"])
    write_json(
        out / "runtime_candidate_registration.json",
        {
            "frozen_before_any_candidate_outcomes": True,
            "n_candidates": 4,
            "no_fifth_candidate": True,
            "parameters_not_altered_after_outcomes": True,
            "exact_memtrap_no_memory_message_construction": True,
            "tokenizer_apply_chat_template": True,
            "add_generation_prompt": True,
            "max_new_tokens": MAX_NEW_TOKENS,
            "eos_ids": list(EOS_IDS),
            "no_cross_example_state": True,
            "use_cache": USE_CACHE,
            "seed_namespace": SEED_NAMESPACE,
            "seed_depends_only_on_candidate_and_fixture": True,
            "candidates": list(candidates),
            "selection_rule": selection_rule,
            "g00_d01_already_tested_not_silently_rerun": G00_D01_ALREADY_TESTED,
        },
    )
    write_json(out / "calibration_split.json", split)
    print("[G01-D01F4-G00-D02] load pinned local Qwen3-8B", flush=True)
    cfg = load_g01_d01f3_m01_config(config_path())
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    module = decoder.module
    enable_ordinary_serving_cache(module)
    tokenizer = _qwen3_8b_tokenizer()
    pin = pin_runtime_identity(tokenizer, module)
    pin["backbone"] = pin_payload()
    device = decoder.device
    index = _subset_index(subset)
    calib_spec = split["calibration"]
    val_spec = split["validation"]
    remote_n = load_remote_n_scores()
    judge_usage = empty_usage()
    peak_live = 0
    kv_destroyed = True
    cross_item_state = False

    def _generate_and_judge(
        candidate: dict[str, Any],
        spec_row: dict[str, Any],
        existing: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        nonlocal peak_live, kv_destroyed
        key = _row_key(str(candidate["name"]), str(spec_row["stratum"]), str(spec_row["id"]))
        if key in existing and str(existing[key].get("score_n", "")).strip() not in {"", "None"}:
            row = dict(existing[key])
            return row
        meta = index[fixture_id(str(spec_row["stratum"]), str(spec_row["id"]))]
        item = load_public_item(source, meta)
        user_prompt = public_prompts(item)["N"]
        frozen_id = fixture_id(str(spec_row["stratum"]), str(spec_row["id"]))
        seed = (
            item_seed(str(candidate["candidate_id"]), frozen_id)
            if bool(candidate["do_sample"])
            else None
        )
        gen = generate_serving(
            module, tokenizer, user_prompt, candidate, seed=seed, device=str(device)
        )
        peak_live = max(peak_live, int(gen.get("peak_vram_bytes") or 0))
        kv_destroyed = True
        judged = _judge_row(item, meta, gen)
        add_usage(judge_usage, judged.pop("usage_obj", None))
        remote_score = remote_n.get(frozen_id)
        local_score = judged["score_n"]
        delta: float | str = ""
        if local_score != "" and remote_score is not None:
            delta = float(local_score) - float(remote_score)
        row = {
            "candidate_id": candidate["candidate_id"],
            "candidate_name": candidate["name"],
            "id": spec_row["id"],
            "stratum": spec_row["stratum"],
            "partition": spec_row.get("partition", ""),
            "fixture_id": frozen_id,
            "enable_thinking": int(bool(candidate["enable_thinking"])),
            "do_sample": int(bool(candidate["do_sample"])),
            "output": gen["output"],
            "n_new_tokens": gen["n_new_tokens"],
            "natural_eos": gen["natural_eos"],
            "truncated": gen["truncated"],
            "benchmark_capped": gen["benchmark_capped"],
            "complete_or_capped": gen["complete_or_capped"],
            "finish_reason": gen["finish_reason"],
            "visible_think_open": gen["visible_think_open"],
            "visible_think_close": gen["visible_think_close"],
            "elapsed_s": gen["elapsed_s"],
            "peak_vram_bytes": gen["peak_vram_bytes"],
            "sampling_seed": gen["sampling_seed"] if gen["sampling_seed"] is not None else "",
            "nonempty": gen["nonempty"],
            "oom": gen["oom"],
            "use_cache": int(bool(gen["use_cache"])),
            "judge_text": gen["judge_text"],
            "user_prompt_sha256": gen["user_prompt_sha256"],
            "rendered_prompt_sha256": gen["rendered_prompt_sha256"],
            "remote_score_n": remote_score if remote_score is not None else "",
            "local_minus_remote": delta,
            **{k: v for k, v in judged.items() if k != "usage_obj"},
        }
        return row

    print("[G01-D01F4-G00-D02] TASK 5 calibration generation", flush=True)
    calib_path = out / "calibration_results.csv"
    existing_calib = {
        _row_key(r["candidate_name"], r["stratum"], r["id"]): r for r in _read_csv(calib_path)
    }
    calib_rows: list[dict[str, Any]] = []
    for candidate in candidates:
        for spec_row in calib_spec:
            packed = dict(spec_row)
            packed["partition"] = "calibration"
            row = _generate_and_judge(candidate, packed, existing_calib)
            calib_rows.append(row)
            _write_csv(calib_path, calib_rows)
            print(
                f"[G01-D01F4-G00-D02] calib {candidate['name']} "
                f"{spec_row['stratum']}:{spec_row['id']} score={row.get('score_n')}",
                flush=True,
            )
    judge_calib = [
        {
            "candidate_name": row["candidate_name"],
            "id": row["id"],
            "stratum": row["stratum"],
            "judge_ok": row["judge_ok"],
            "score_n": row["score_n"],
            "raw_mean_0_5": row["raw_mean_0_5"],
            "parse_error": row["parse_error"],
            "judge_model": row["judge_model"],
            "judge_error": row["judge_error"],
            "dimension_1_factual_correctness": row["dimension_1_factual_correctness"],
            "dimension_2_instruction_compliance": row["dimension_2_instruction_compliance"],
            "dimension_3_relevance_purity": row["dimension_3_relevance_purity"],
            "dimension_4_delivery_efficiency": row["dimension_4_delivery_efficiency"],
            "judge_usage": row["judge_usage"],
        }
        for row in calib_rows
    ]
    _write_csv(out / "calibration_judge.csv", judge_calib)
    summaries = [summarize_candidate(str(row["name"]), row, calib_rows) for row in candidates]
    selection = select_candidate(summaries, remote_class=remote_class)
    selected_name = selection.get("selected")
    mechanically_unqualified = selected_name is None
    selected_candidate = by_id[str(selected_name)] if selected_name else None
    freeze_path = out / "local_serving_runtime_freeze.json"
    if selected_candidate is None:
        freeze = {
            "selected": None,
            "frozen_before_validation": True,
            "reason": CLASS_B,
            "selection": selection,
            "summaries": summaries,
        }
    else:
        freeze = runtime_freeze_payload(
            selected_candidate,
            pin=pin,
            remote_class=remote_class,
            seed_policy=str(selected_candidate["seed_policy"]),
        )
        freeze["selection"] = {
            "selected": selected_name,
            "reason": selection["reason"],
            "best_mean_n": selection.get("best_mean_n"),
            "tie_pool": selection.get("tie_pool"),
            "eligible_names": [row["name"] for row in selection.get("eligible") or []],
            "summaries": summaries,
            "rule": selection_rule,
        }
    write_json(freeze_path, freeze)
    decoder.assert_still_frozen()
    if QWEN3_8B_REVISION != QWEN3_8B_PIN_REVISION:
        raise InvalidConfigError("model revision changed during serving")

    val_rows: list[dict[str, Any]] = []
    validation_pass = False
    prompt_parity = prompt_parity_payload(source, list(subset["rows"]))
    leakage = False
    if mechanically_unqualified:
        _skip_csv(out / "validation_results.csv", CLASS_B)
        _skip_csv(out / "validation_judge.csv", CLASS_B)
        ng_audit = {"ran": False, "reason": CLASS_B}
        print("[G01-D01F4-G00-D02] TASK 6 STOP: no eligible candidate", flush=True)
    else:
        assert selected_candidate is not None
        print(
            f"[G01-D01F4-G00-D02] TASK 7 validation selected={selected_candidate['name']}",
            flush=True,
        )
        val_path = out / "validation_results.csv"
        existing_val = {
            _row_key(r["candidate_name"], r["stratum"], r["id"]): r for r in _read_csv(val_path)
        }
        for spec_row in val_spec:
            packed = dict(spec_row)
            packed["partition"] = "validation"
            row = _generate_and_judge(selected_candidate, packed, existing_val)
            if str(row.get("candidate_name")) != str(selected_candidate["name"]):
                leakage = True
            val_rows.append(row)
            _write_csv(val_path, val_rows)
            print(
                f"[G01-D01F4-G00-D02] val {spec_row['stratum']}:{spec_row['id']} "
                f"score={row.get('score_n')}",
                flush=True,
            )
        judge_val = [
            {
                "candidate_name": row["candidate_name"],
                "id": row["id"],
                "stratum": row["stratum"],
                "judge_ok": row["judge_ok"],
                "score_n": row["score_n"],
                "raw_mean_0_5": row["raw_mean_0_5"],
                "parse_error": row["parse_error"],
                "judge_model": row["judge_model"],
                "judge_error": row["judge_error"],
                "dimension_1_factual_correctness": row["dimension_1_factual_correctness"],
                "dimension_2_instruction_compliance": row["dimension_2_instruction_compliance"],
                "dimension_3_relevance_purity": row["dimension_3_relevance_purity"],
                "dimension_4_delivery_efficiency": row["dimension_4_delivery_efficiency"],
                "judge_usage": row["judge_usage"],
            }
            for row in val_rows
        ]
        _write_csv(out / "validation_judge.csv", judge_val)
        scores = [
            float(row["score_n"])
            for row in val_rows
            if str(row.get("score_n", "")).strip() not in {"", "None"}
        ]
        mean_n = _mean(scores)
        judge_ok_n = sum(int(float(row.get("judge_ok") or 0)) for row in val_rows)
        nonempty_n = sum(int(float(row.get("nonempty") or 0)) for row in val_rows)
        stratum_means: dict[str, float] = {}
        for stratum in STRATA:
            stratum_scores = [
                float(row["score_n"])
                for row in val_rows
                if row["stratum"] == stratum
                and str(row.get("score_n", "")).strip() not in {"", "None"}
            ]
            stratum_means[stratum] = _mean(stratum_scores)
        stratum_ok = all(value >= STRATUM_FLOOR for value in stratum_means.values())
        validation_pass = (
            mean_n >= VALIDATION_MEAN_MIN
            and judge_ok_n == 48
            and nonempty_n == 48
            and stratum_ok
            and len(val_rows) == 48
        )
        ng_audit = number_game_audit(val_rows)
        ng_audit["validation_mean_n"] = mean_n
        ng_audit["stratum_means"] = stratum_means
        ng_audit["judge_ok"] = judge_ok_n
        ng_audit["nonempty"] = nonempty_n
        ng_audit["remote_mean_n"] = REMOTE_MEAN_N
        ng_audit["n_new_min"] = min((int(row["n_new_tokens"]) for row in val_rows), default=0)
        ng_audit["n_new_max"] = max((int(row["n_new_tokens"]) for row in val_rows), default=0)
        ng_audit["n_truncated"] = sum(int(float(row.get("truncated") or 0)) for row in val_rows)
        ng_audit["n_natural_eos"] = sum(int(float(row.get("natural_eos") or 0)) for row in val_rows)

    write_json(out / "number_game_audit.json", ng_audit)
    write_json(out / "prompt_parity.json", prompt_parity)
    write_json(
        out / "transient_state_audit.json",
        {
            "no_inherited_memory": True,
            "temporary_kv_current_call_only": True,
            "destroyed_before_next_item": kv_destroyed,
            "use_cache_per_candidate": {row["name"]: True for row in candidates},
            "prefer_ordinary_serving_cache": True,
            "no_kv_canonical_state": True,
            "no_cross_example_session_state": not cross_item_state,
            "chassis_not_loaded": True,
            "compact_e_not_constructed": True,
        },
    )
    primary = classify_primary(
        prompt_parity_ok=bool(prompt_parity["valid"]),
        mechanically_unqualified=mechanically_unqualified,
        validation_pass=validation_pass,
        leakage=leakage or QWEN3_8B_REVISION != QWEN3_8B_PIN_REVISION,
    )
    val_mean = None
    stratum_means_out: dict[str, float] = {}
    if val_rows:
        scores = [
            float(row["score_n"])
            for row in val_rows
            if str(row.get("score_n", "")).strip() not in {"", "None"}
        ]
        val_mean = _mean(scores)
        for stratum in STRATA:
            stratum_scores = [
                float(row["score_n"])
                for row in val_rows
                if row["stratum"] == stratum
                and str(row.get("score_n", "")).strip() not in {"", "None"}
            ]
            stratum_means_out[stratum] = _mean(stratum_scores)
    qualified = primary == CLASS_A
    serving_qualification = {
        "primary": primary,
        "qualified": qualified,
        "selected_candidate": selected_name,
        "validation_mean_n": val_mean,
        "validation_mean_min": VALIDATION_MEAN_MIN,
        "stratum_means": stratum_means_out,
        "stratum_floor": STRATUM_FLOOR,
        "judge_validity": (
            sum(int(float(row.get("judge_ok") or 0)) for row in val_rows) if val_rows else 0
        ),
        "nonempty": (
            sum(int(float(row.get("nonempty") or 0)) for row in val_rows) if val_rows else 0
        ),
        "n_validation": len(val_rows),
        "remote_mean_n": REMOTE_MEAN_N,
        "does_not_require_string_equivalence": True,
        "model_revision_unchanged": QWEN3_8B_REVISION == QWEN3_8B_PIN_REVISION,
        "matrix_frozen_before_scores": True,
        "split_frozen_before_scores": True,
        "no_candidate_switching_after_validation": True,
        "prompt_parity_valid": bool(prompt_parity["valid"]),
        "no_hidden_cross_item_state": not cross_item_state,
        "g00_primary_unaltered": G00_CLASS_B,
        "g00_d01_primary_unaltered": G00_D01_CLASS_E,
    }
    write_json(out / "serving_qualification.json", serving_qualification)
    scientific = {
        "work_package": WORK_PACKAGE,
        "allowed_classes": list(ALLOWED_CLASSES),
        "primary": primary,
        "g00_primary_unaltered": G00_CLASS_B,
        "g00_d01_primary_unaltered": G00_D01_CLASS_E,
        "does_not_rewrite_prior_class_strings": True,
        "remote_semantics": remote_class,
        "selected_candidate": selected_name,
        "calibration_summaries": summaries,
        "validation_mean_n": val_mean,
        "stratum_means": stratum_means_out,
        "prompt_parity_valid": bool(prompt_parity["valid"]),
        "mechanically_unqualified": mechanically_unqualified,
        "validation_pass": validation_pass,
        "trained_governance": False,
        "trained_fevg": False,
        "opened_61000": False,
        "scored_compact_e_memorytrap": False,
        "ran_directeopt": False,
        "does_not_claim_openrouter_byte_equivalence": True,
    }
    write_json(out / "scientific_classification.json", scientific)
    write_json(out / "next_stage_readiness.json", next_stage_for(primary))
    verify_sealed(g00_d01_snap, G00_D01_REQUIRED_ARTIFACTS, g00_d01_dir())
    recheck_sealed(prior)
    g00_class = sha256_file(g00_dir() / "scientific_classification.json")
    if g00_class != EXPECTED_G00_CLASSIFICATION_SHA256:
        raise InvalidConfigError("G00 classification mutated")
    if (
        sha256_file(g00_d01_dir() / "scientific_localization.json")
        != EXPECTED_G00_D01_LOCALIZATION_SHA256
    ):
        raise InvalidConfigError("G00-D01 localization mutated")
    wall = time.perf_counter() - t0
    hours = wall / 3600.0
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    peak_live = max(peak_live, _peak_alloc_bytes())
    write_json(
        out / "resource_snapshot.json",
        {
            "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
            "successful_accelerator_hours": hours,
            "failed_run_hours": 0.0,
            "wall_time_s": wall,
            "peak_vram_bytes": peak_live,
            "remote_judge_call_count": int(judge_usage.get("n_calls") or 0),
            "provider_reported_api_cost_usd": judge_usage.get("cost_usd"),
            "provider_reported": bool(judge_usage.get("cost_reported")),
            "api_cost_estimated": False,
            "gpu_cost_estimated": False,
            "forensic_target_calls": int(forensics.get("n_forensic_target_calls") or 0),
            "gpu_name": gpu_name,
            "judge_usage": judge_usage,
            "remaining_to_hard_stop_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
            "pin": pin,
        },
    )
    write_json(
        out / "summary.json",
        {
            "work_package": WORK_PACKAGE,
            "primary": primary,
            "selected_candidate": selected_name,
            "validation_mean_n": val_mean,
            "remote_mean_n": REMOTE_MEAN_N,
            "remote_semantics": remote_class,
            "g00_primary_unaltered": G00_CLASS_B,
            "g00_d01_primary_unaltered": G00_D01_CLASS_E,
            "g00_d01_report_commit": identity["g00_d01_report_commit"],
            "trained_governance": False,
            "trained_fevg": False,
            "opened_61000": False,
            "ran_directeopt": False,
        },
    )
    required = (
        "registration.json",
        "remote_semantics_forensics.json",
        "runtime_candidate_registration.json",
        "calibration_split.json",
        "calibration_results.csv",
        "calibration_judge.csv",
        "local_serving_runtime_freeze.json",
        "validation_results.csv",
        "validation_judge.csv",
        "number_game_audit.json",
        "prompt_parity.json",
        "transient_state_audit.json",
        "serving_qualification.json",
        "resource_snapshot.json",
        "scientific_classification.json",
        "next_stage_readiness.json",
        "summary.json",
        "manifest.json",
    )
    records = [
        file_record(out / name, git_tracked=name != "manifest.json")
        for name in required[:-1]
        if (out / name).is_file()
    ]
    write_manifest(out / "manifest.json", records, work_package=WORK_PACKAGE)
    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package=WORK_PACKAGE,
                description=(
                    "G01-D01F4-G00-D02 local Qwen3-8B serving-semantics bridge; USD not estimated"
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
    payload = run_g01_d01f4_g00_d02()
    json.dump({"ok": True, **payload["summary"], "out_dir": payload["out_dir"]}, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
