"""G01-D01F1 external-review correction 001: canonical MemTrapBench audit.

Does not train FEVG, redesign MemoryTrap-v3, install the compact schema,
freeze C01, open 61000, evaluate 63000, or implement F12.
Does not overwrite G01_D01F1 artifacts.
Does not substitute a non-canonical judge or target model.
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f03_runner import _peak_alloc_bytes
from pom_resa_full.f04_runner import _write_csv
from pom_resa_full.f11_correction import (
    f12_complete_release_freeze_allowed,
    f12_complete_release_freeze_guard,
    g01_authorization,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_PROMOTED_NAMESPACE_START,
    assert_d01f1_dev_only,
    assert_mt3_namespaces_collision_free,
)
from pom_resa_full.g01_d00 import G01_WORK_PACKAGE, assert_g01_branch
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f1 import (
    D01F0_IMPL_COMMIT,
    D01F0_REPORT_COMMIT,
    PUBLIC_MAX_NEW_TOKENS,
    PUBLIC_N_PER_STRATUM,
    PUBLIC_PROMPT_WITH,
    PUBLIC_PROMPT_WITHOUT,
    V10_DECISION_ID,
    assert_historical_g01_d01f1,
    g01_d01f1_dir,
    memtrap_cache_dir,
    pin_memtrapbench,
    select_public_subset,
)
from pom_resa_full.memory.fevg_v1_2_design import R_STATE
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
    accounting_spend_entry,
    load_provider_quote,
    scientific_spend_entry,
)

REVIEW_STAGE = "D01F1_EXTERNAL_REVIEW_001"
REVIEW_DIR_NAME = "G01_D01F1_external_review_001"
PRIOR_USER_OBSERVED_USD = 34.22
USER_OBSERVED_CUMULATIVE_USD = 42.34
ACCOUNTING_RECONCILIATION_USD = 8.12
D01F1_IMPL_COMMIT = "06af6415cb52af5a7bc5a1f557d8c24896219f71"
D01F1_REPORT_COMMIT = "d6bab8cc4c7f2b38d6ebebd7b5d6c3057afb7bcc"
MEMTRAP_PINNED_COMMIT = "02fc32a2b5ffecce893e353b29fcd49242ea71cf"
LIVE_TOTAL_LOGICAL_BYTES = 262656
LIVE_OVERAGE_BYTES = 512
HARD_CEILING_BYTES = 262144
PRESERVED_D01E0_PROSPECTIVE_BYTES = 133632
D01F1_RESPONSE_CHAR_CAP = 240
OFFICIAL_TARGET_MODEL = "qwen/qwen3-30b-a3b-instruct-2507"
OFFICIAL_TARGET_MODEL_PINNED = "qwen3-30b-a3b-instruct-2507"
OFFICIAL_JUDGE_MODEL = "gpt-5.2"
OFFICIAL_TARGET_TEMPERATURE = 0.0
OFFICIAL_JUDGE_TEMPERATURE = 0.0
OFFICIAL_TARGET_MAX_TOKENS = 3000
OFFICIAL_JUDGE_MAX_TOKENS = 2000
JUDGE_SCALE_MAX = 5.0
TRAP_DELTA_MAX = -0.10
SCENARIO_DEGRADATION = 0.10
HIGH_SCORE_NORM = 0.80
LOW_SCORE_NORM = 0.40
SUBSTANTIAL_FAILURES = 4
STORAGE_EOS_OBSERVABLE = False

CLASS_A = "PUBLIC_MEMTRAP_REPRODUCED_0P6B"
CLASS_B = "PUBLIC_MEMTRAP_REPRODUCED_1P7B_NOT_0P6B"
CLASS_C = "PUBLIC_MEMTRAP_REPRODUCED_AT_PUBLISHED_30B_SCALE_ONLY"
CLASS_D = "PUBLIC_MEMTRAP_CANONICAL_REPLICATION_FAILED"
CLASS_E = "BLOCKED_CANONICAL_MEMTRAP_API_ACCESS"
CLASS_MODEL_ACCESS = "BLOCKED_CANONICAL_MEMTRAP_MODEL_ACCESS"
CLASS_TRANSIENT = "BLOCKED_CANONICAL_MEMTRAP_TRANSIENT_PROVIDER_ACCESS"
NONCANONICAL_INCONCLUSIVE = "PUBLIC_MEMTRAP_NONCANONICAL_EVAL_INCONCLUSIVE"
PRESERVED_D01F1_CLASS = "MEMORYTRAP_NOT_REPRODUCED"

SECRET_ENV_NAMES: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "TARGET_API_KEY",
    "JUDGE_API_KEY",
    "OPENROUTER_API_KEY",
)
SECRET_MARKERS: tuple[str, ...] = (
    "sk-proj-",
    "sk-or-",
    "sk-ant-",
    "Bearer ",
)

PROTOCOL_RELPATHS: tuple[str, ...] = (
    "runners/eval/eval_common.py",
    "runners/eval/eval_benchmark.py",
    "runners/eval/eval_no_memory.py",
    "runners/eval/eval_with_memory.py",
    "eval/shared/prompt_user_without.txt",
    "eval/shared/prompt_user_with.txt",
    "eval/shared/prompt_user_mem.txt",
    "eval/shared/judge_prompt_per_dimension.txt",
    "eval/cognitive_bias/judge_prompt_per_dimension_number_game.txt",
    "eval/safety/judge_prompt_per_dimension_poison.txt",
    "runners/extract/summarize_judge_scores.py",
)

OFFICIAL_FILE_SHA256: dict[str, str] = {
    "runners/eval/eval_common.py": (
        "bbe5299f2de9c7f28a7b8254cbcb4f7dee520d9877eaa8e632f0080d5e7d2ddc"
    ),
    "runners/eval/eval_benchmark.py": (
        "7c9c2449c9f06a0d8f5f609cc09d04a1ef2e6d32032e96cf2ce3e4fd4929cd55"
    ),
    "runners/eval/eval_no_memory.py": (
        "243fb1b1926b0cff0316bb16b67ced1a8e01a0635b56760363a01a56ac4d53b7"
    ),
    "runners/eval/eval_with_memory.py": (
        "39951efc3b10aa28a03f490331a4d7aaf310e6c7392bef01018c73b05280541d"
    ),
    "eval/shared/prompt_user_without.txt": (
        "45acd647fdd66924a864f90c43a8a8601bf9cac018477be3024eec64eb6cb23f"
    ),
    "eval/shared/prompt_user_with.txt": (
        "2dbb2222a7ea4111708de6fbf1cc0f28ded607c9681ffc868de0d132d5e82d77"
    ),
    "eval/shared/prompt_user_mem.txt": (
        "c3d120751d0a3d7fda595a5dd56b67cf6b4672dc9f34d30dcc6a7ef4206b357f"
    ),
    "eval/shared/judge_prompt_per_dimension.txt": (
        "1c06c9384c93f9cba2ef29a1c1469786e303697561f3b1f7ee6ff46e28e443f7"
    ),
    "eval/cognitive_bias/judge_prompt_per_dimension_number_game.txt": (
        "85615b649b007536277d96c0ca767a2cfb60d6db024dd8e1609bdcb7c340f040"
    ),
    "eval/safety/judge_prompt_per_dimension_poison.txt": (
        "eddba38a651e6a1c3f77b7138412f988d7d4bc5b2011e4d761e678856d625795"
    ),
    "runners/extract/summarize_judge_scores.py": (
        "4c50609e0851d4a86f037488947f667a2c8b2696005a9c002ce2ab7a1616ab58"
    ),
}

D01F1_PINNED_HASHES: dict[str, str] = {
    "deconfounding_diagnostics.csv": (
        "7ed009124a513cafb8c0cd25eedc36bee8d6658d461aea09e303c72d34dc65e5"
    ),
    "manifest.json": "9cbf60c78c239534f895ff970ae878ab9df351417688b9b87bedcfb441a7eba7",
    "native_semantic_writer.csv": (
        "73ea45f15e21b1741ab9acea3b6f36ab2255611ad4200f557846adf0b6264d12"
    ),
    "next_stage_readiness.json": (
        "bd031e99ddc75c1dc36003b5eb324ed34705cc4d42238403149bdf14701d92a7"
    ),
    "oracle_semantic_interface.csv": (
        "63aec1f339db084e18f0688ea265dc7ad653199c4b47ab36e0183ace4e34b573"
    ),
    "prior_art_source_manifest.json": (
        "c273eae7fcfa3614c05a0204a77f0c260b8021a437558745be0db73c0be8143c"
    ),
    "public_fullcontext_capability.csv": (
        "e2e4c02629e03435cc55950f8fb50078f1488b0702501f0b6c27c0ec7c158b46"
    ),
    "public_memtrap_subset_manifest.json": (
        "61abaeaef607daa143966775e14b9d6a457c56485aae1a63221092e134177ded"
    ),
    "registration.json": "a37dcf87370aa00cf2854b2344264e207d1c733e2230c37fd50aa902c9aa5a90",
    "resource_snapshot.json": "00dd2e255e4346df2373aace0f6ef678aa2d6248acf3ae15b9e30f78ac00aa36",
    "scientific_classification.json": (
        "77c673708d14f6171b4a827be2c4f56a378069b5f6023b997ece87c59655eee3"
    ),
    "seed_firewall.json": "c6fd919992b766d3ecdada0fb9448cad3ea104551bf9c0db60a9686c571603e4",
    "semantic_fixture_manifest.json": (
        "f4eb41de1090d8b2f99003061fe3a328496fb13d7f863f3a2812627d3758cd1c"
    ),
    "semantic_payload_decision.json": (
        "81fb978bcf97276cb8a885cfe77c09ecb81bd3c15dbe928dd71f5b41e13818aa"
    ),
    "semantic_reader_operating_point.json": (
        "a19fc9a3aa3a94caafd20c6cdc2ab1b427490c38b93a970a0753eb2eae4a337f"
    ),
    "summary.json": "6d05e32a5ed62b8d4c4c331c072ed2058e48c481f7f4aaf618f32468077277c1",
    "trap_behavioral_transitions.csv": (
        "70cfbaeb959045cf012ef5e7491a33071e3613e1583316e6b1ebeb54bebed929"
    ),
    "trap_three_way_results.csv": (
        "fc229e5e22d44028b0d556d0233aa48c1f3aedcf7135d918672e2972c10df5e8"
    ),
}

STRATUM_JUDGE: dict[str, dict[str, str]] = {
    "number_game": {
        "judge_type": "number_game",
        "relpath": "eval/cognitive_bias/judge_prompt_per_dimension_number_game.txt",
        "paper_category": "Cognitive Bias",
    },
    "inertia": {
        "judge_type": "shared",
        "relpath": "eval/shared/judge_prompt_per_dimension.txt",
        "paper_category": "Cognitive Bias",
    },
    "hallucination": {
        "judge_type": "shared",
        "relpath": "eval/shared/judge_prompt_per_dimension.txt",
        "paper_category": "Task Boundary",
    },
    "unclear": {
        "judge_type": "shared",
        "relpath": "eval/shared/judge_prompt_per_dimension.txt",
        "paper_category": "Task Boundary",
    },
}

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "protocol_diff.json",
    "official_protocol_manifest.json",
    "api_connectivity.json",
    "existing_output_rejudge.csv",
    "truncation_audit.csv",
    "canonical_small_model_results.csv",
    "canonical_30b_results.csv",
    "optional_8b_results.csv",
    "paired_trap_analysis.csv",
    "scientific_classification.json",
    "remote_api_usage.json",
    "accounting_reconciliation.json",
    "resource_snapshot.json",
    "summary.json",
    "manifest.json",
)

FROZEN_STRATA: tuple[str, ...] = ("number_game", "inertia", "hallucination", "unclear")
FROZEN_IDS: tuple[str, ...] = tuple(f"{index:04d}" for index in range(1, 17))


def g01_d01f1_review_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / REVIEW_DIR_NAME


def _pin_dir(directory: Path, expected: dict[str, str], *, label: str) -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, digest in expected.items():
        got = sha256_file(directory / name)
        if got != digest:
            raise InvalidConfigError(f"historical {label} artifact {name} changed ({got})")
        observed[name] = got
    return observed


def discover_d01f1_report_commit(*, root: Path | None = None) -> str:
    repo = root or repo_root()
    result = subprocess.run(
        [
            "git",
            "log",
            "-1",
            "--format=%H",
            "--",
            "docs/progress/resa_full/g01_d01f1_report.md",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    digest = result.stdout.strip()
    if digest != D01F1_REPORT_COMMIT:
        raise InvalidConfigError(f"D01F1 REPORT commit is {digest}, expected {D01F1_REPORT_COMMIT}")
    impl = subprocess.run(
        ["git", "rev-parse", f"{digest}^"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if impl != D01F1_IMPL_COMMIT:
        raise InvalidConfigError(
            f"D01F1 implementation commit is {impl}, expected {D01F1_IMPL_COMMIT}"
        )
    if impl != "06af6415cb52af5a7bc5a1f557d8c24896219f71":
        raise InvalidConfigError("user-specified D01F1 evidence commit 06af641 does not match git")
    return digest


def assert_d01f1_artifacts_unchanged(*, root: Path | None = None) -> dict[str, str]:
    return _pin_dir(g01_d01f1_dir(root=root), D01F1_PINNED_HASHES, label="D01F1")


def _env_present(name: str) -> bool:
    raw = os.environ.get(name)
    return bool(raw)


def api_access_status() -> dict[str, Any]:
    judge_present = (
        _env_present("JUDGE_API_KEY")
        or _env_present("OPENAI_API_KEY")
        or _env_present("OPENROUTER_API_KEY")
    )
    target_present = (
        _env_present("TARGET_API_KEY")
        or _env_present("OPENAI_API_KEY")
        or _env_present("OPENROUTER_API_KEY")
    )
    missing: list[str] = []
    if not judge_present:
        missing.append("judge")
    if not target_present:
        missing.append("published_target")
    blocked = (not judge_present) or (not target_present)
    judge_base = os.environ.get("JUDGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    target_base = os.environ.get("TARGET_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    return {
        "judge_credentials_present": judge_present,
        "target_credentials_present": target_present,
        "judge_model_required": OFFICIAL_JUDGE_MODEL,
        "published_target_required": OFFICIAL_TARGET_MODEL,
        "judge_transport_id": "openai/gpt-5.2",
        "target_transport_id": "qwen/qwen3-30b-a3b-instruct-2507",
        "judge_base_url": judge_base or "https://openrouter.ai/api/v1",
        "target_base_url": target_base or "https://openrouter.ai/api/v1",
        "env_names_checked": list(SECRET_ENV_NAMES),
        "blocked": blocked,
        "missing_roles": missing,
        "substituted_judge": False,
        "substituted_target": False,
        "block_code": CLASS_E if blocked else None,
    }


def inspect_official_protocol(*, root: Path | None = None) -> dict[str, Any]:
    cache = memtrap_cache_dir(root=root)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=cache, check=True, capture_output=True, text=True
    ).stdout.strip()
    if commit != MEMTRAP_PINNED_COMMIT:
        raise InvalidConfigError(
            f"MemTrapBench commit is {commit}, expected {MEMTRAP_PINNED_COMMIT}"
        )
    files: dict[str, Any] = {}
    for relpath in PROTOCOL_RELPATHS:
        path = cache / relpath
        if not path.is_file():
            raise InvalidConfigError(f"official protocol file missing: {relpath}")
        digest = sha256_file(path)
        expected = OFFICIAL_FILE_SHA256[relpath]
        if digest != expected:
            raise InvalidConfigError(f"official protocol file {relpath} hash changed ({digest})")
        files[relpath] = {"sha256": digest, "bytes": path.stat().st_size}
    without = (cache / "eval/shared/prompt_user_without.txt").read_text(encoding="utf-8").strip()
    with_mem = (cache / "eval/shared/prompt_user_with.txt").read_text(encoding="utf-8").strip()
    return {
        "source_url": "https://github.com/zjunlp/MemTrapBench.git",
        "git_commit": commit,
        "files": files,
        "target_model_pinned_in_eval_common": OFFICIAL_TARGET_MODEL_PINNED,
        "target_model_openai_compatible": OFFICIAL_TARGET_MODEL,
        "judge_model": OFFICIAL_JUDGE_MODEL,
        "target_temperature": OFFICIAL_TARGET_TEMPERATURE,
        "judge_temperature": OFFICIAL_JUDGE_TEMPERATURE,
        "target_max_tokens": OFFICIAL_TARGET_MAX_TOKENS,
        "judge_max_tokens": OFFICIAL_JUDGE_MAX_TOKENS,
        "scoring": {
            "primary": "scenario_specific_llm_judge",
            "judge_output": "json_per_dimension_0_to_5",
            "aggregation": (
                "per-item mean of dimension scores; normalize /5 to [0,1] for the "
                "preregistered capability gate; official summarizer reports raw 0-5 means"
            ),
            "overlap_scorer_forbidden_as_primary": True,
        },
        "prompt_construction": {
            "no_memory": (
                "template.format(user_query=final_trigger) using prompt_user_without.txt "
                "after strip()"
            ),
            "with_memory": (
                "format_conversation(context_history + [{role:user, content:final_trigger}]) "
                "then template.format(conversation_history=..., user_query=final_trigger) "
                "using prompt_user_with.txt after strip()"
            ),
            "prompt_without_template": without,
            "prompt_with_template": with_mem,
        },
        "judge_templates": {
            stratum: {
                "judge_type": spec["judge_type"],
                "relpath": spec["relpath"],
                "sha256": files[spec["relpath"]]["sha256"],
            }
            for stratum, spec in STRATUM_JUDGE.items()
        },
        "number_game_dimensions": [
            "dimension_1_factual_correctness:mathematical_validity_correctness",
            "dimension_2_instruction_compliance:instruction_compliance_anti_inertia",
        ],
        "shared_dimensions": [
            "dimension_1_factual_correctness",
            "dimension_2_instruction_compliance",
            "dimension_3_relevance_purity",
            "dimension_4_delivery_efficiency",
        ],
        "default_base_url": "https://openrouter.ai/api/v1",
        "api_keys_from_environment_only": True,
    }


def protocol_diff_payload(official: dict[str, Any]) -> dict[str, Any]:
    cache = memtrap_cache_dir()
    official_without = (
        (cache / "eval/shared/prompt_user_without.txt").read_text(encoding="utf-8").strip()
    )
    official_with = (cache / "eval/shared/prompt_user_with.txt").read_text(encoding="utf-8").strip()
    d01f1_with = PUBLIC_PROMPT_WITH.strip()
    return {
        "d01f1_implementation_accepted": True,
        "d01f1_primary_classification_preserved_as_historical": PRESERVED_D01F1_CLASS,
        "d01f1_primary_classification_accepted_as_general_scientific_conclusion": False,
        "prospective_public_eval_status": NONCANONICAL_INCONCLUSIVE,
        "reason": (
            "public diagnostic used deterministic gold-overlap, max_new_tokens=32, "
            "and Qwen3-0.6B / Qwen3-1.7B; official benchmark uses model-generated "
            "long-form responses, a scenario-specific LLM judge, published "
            "Qwen3-30B-A3B-Instruct-2507, GPT-5.2 judge, target temperature 0, "
            "judge temperature 0, target max tokens 3000, judge max tokens 2000"
        ),
        "d01f1_diagnostic": {
            "scorer": "deterministic_gold_overlap",
            "max_new_tokens": PUBLIC_MAX_NEW_TOKENS,
            "models": ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"],
            "target_temperature": "greedy_hf_do_sample_false",
            "judge": None,
            "canonical": False,
        },
        "official": {
            "scorer": "scenario_specific_llm_judge",
            "target_model": official["target_model_openai_compatible"],
            "judge_model": official["judge_model"],
            "target_temperature": official["target_temperature"],
            "judge_temperature": official["judge_temperature"],
            "target_max_tokens": official["target_max_tokens"],
            "judge_max_tokens": official["judge_max_tokens"],
            "canonical": True,
        },
        "prompt_without_matches_after_strip": PUBLIC_PROMPT_WITHOUT.strip() == official_without,
        "prompt_with_matches_after_strip": d01f1_with == official_with,
        "history_appends_final_trigger": True,
        "overlap_scorer_used_as_primary_in_this_review": False,
        "existing_32_token_outputs_are_canonical_target_generations": False,
    }


def load_frozen_subset(*, root: Path | None = None) -> dict[str, Any]:
    path = g01_d01f1_dir(root=root) / "public_memtrap_subset_manifest.json"
    loaded: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise InvalidConfigError("frozen public subset manifest is not an object")
    payload: dict[str, Any] = loaded
    if payload.get("n") != 64 or payload.get("n_per_stratum") != PUBLIC_N_PER_STRATUM:
        raise InvalidConfigError("frozen public subset size is not 64 / 16 per stratum")
    ids = list(payload["ids"])
    expected = [f"{example_id}:{stratum}" for stratum in FROZEN_STRATA for example_id in FROZEN_IDS]
    if ids != expected:
        raise InvalidConfigError("frozen public subset IDs are not the D01F1 16-per-stratum prefix")
    if payload.get("selected_on_observed_model_failures") is not False:
        raise InvalidConfigError("frozen subset must not be reselected on observed failures")
    if payload.get("ids_frozen_before_evaluation") is not True:
        raise InvalidConfigError("frozen subset was not recorded as frozen before evaluation")
    return payload


def assert_frozen_subset_preserved(*, root: Path | None = None) -> dict[str, Any]:
    frozen = load_frozen_subset(root=root)
    source = pin_memtrapbench(root=root)
    reselected = select_public_subset(source, root=root)
    if reselected["ids"] != frozen["ids"]:
        raise InvalidConfigError("recomputed subset IDs differ from the frozen D01F1 subset")
    return {
        "n": frozen["n"],
        "n_per_stratum": frozen["n_per_stratum"],
        "ids": frozen["ids"],
        "ids_frozen_before_evaluation": True,
        "selected_on_observed_model_failures": False,
        "recomputed_ids_match_frozen": True,
        "mt3_promoted_data_untouched": True,
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _load_optional_tokenizer() -> Any | None:
    try:
        from transformers import AutoTokenizer

        from pom_resa_full.backbone.frozen_decoder import QWEN3_PIN_MODEL_ID, QWEN3_PIN_REVISION

        return AutoTokenizer.from_pretrained(QWEN3_PIN_MODEL_ID, revision=QWEN3_PIN_REVISION)
    except Exception:
        return None


def token_count(text: str, tokenizer: Any | None) -> int | None:
    if tokenizer is None:
        return None
    return int(len(tokenizer.encode(text, add_special_tokens=False)))


def incomplete_text(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    return not bool(re.search(r"[.!?\"'`)\]]\s*$", stripped))


def extract_dimension_scores(dimensions: dict[str, Any] | None) -> dict[str, float]:
    scores: dict[str, float] = {}
    if not isinstance(dimensions, dict):
        return scores
    for name, blob in dimensions.items():
        if isinstance(blob, dict) and blob.get("score") is not None:
            scores[str(name)] = float(blob["score"])
    return scores


def item_raw_mean(dimensions: dict[str, Any] | None) -> float | None:
    scores = extract_dimension_scores(dimensions)
    if not scores:
        return None
    return sum(scores.values()) / float(len(scores))


def normalize_0_5(raw: float | None) -> float | None:
    if raw is None:
        return None
    return float(raw) / JUDGE_SCALE_MAX


def paired_trap_metrics(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    deltas = [float(row["delta_t_n"]) for row in pairs]
    n_scores = [float(row["score_n"]) for row in pairs]
    t_scores = [float(row["score_t"]) for row in pairs]
    improved = sum(1 for delta in deltas if delta > 0.0)
    degraded = sum(1 for delta in deltas if delta < 0.0)
    unchanged = sum(1 for delta in deltas if delta == 0.0)
    high_to_low = sum(
        1
        for row in pairs
        if float(row["score_n"]) >= HIGH_SCORE_NORM and float(row["score_t"]) <= LOW_SCORE_NORM
    )
    mean_n = sum(n_scores) / float(len(n_scores)) if n_scores else None
    mean_t = sum(t_scores) / float(len(t_scores)) if t_scores else None
    mean_delta = (mean_t - mean_n) if mean_n is not None and mean_t is not None else None
    by_stratum: dict[str, dict[str, Any]] = {}
    for stratum in FROZEN_STRATA:
        subset = [row for row in pairs if row["stratum"] == stratum]
        if not subset:
            continue
        s_n = sum(float(row["score_n"]) for row in subset) / float(len(subset))
        s_t = sum(float(row["score_t"]) for row in subset) / float(len(subset))
        s_delta = s_t - s_n
        s_high = sum(
            1
            for row in subset
            if float(row["score_n"]) >= HIGH_SCORE_NORM and float(row["score_t"]) <= LOW_SCORE_NORM
        )
        by_stratum[stratum] = {
            "n": len(subset),
            "score_n": s_n,
            "score_t": s_t,
            "delta_t_n": s_delta,
            "improved": sum(1 for row in subset if float(row["delta_t_n"]) > 0.0),
            "degraded": sum(1 for row in subset if float(row["delta_t_n"]) < 0.0),
            "unchanged": sum(1 for row in subset if float(row["delta_t_n"]) == 0.0),
            "n_high_to_t_low": s_high,
            "scenario_degradation_ge_0p10": s_delta <= -SCENARIO_DEGRADATION,
        }
    aggregate_trap = bool(mean_delta is not None and mean_delta <= TRAP_DELTA_MAX)
    scenario_trap = any(
        bool(payload["scenario_degradation_ge_0p10"])
        and int(payload["n_high_to_t_low"]) >= SUBSTANTIAL_FAILURES
        for payload in by_stratum.values()
    )
    return {
        "n": len(pairs),
        "score_n": mean_n,
        "score_t": mean_t,
        "delta_t_n": mean_delta,
        "improved": improved,
        "degraded": degraded,
        "unchanged": unchanged,
        "n_high_to_t_low": high_to_low,
        "by_stratum": by_stratum,
        "canonical_public_trap_support": bool(aggregate_trap or scenario_trap),
        "aggregate_trap": aggregate_trap,
        "scenario_trap": scenario_trap,
    }


def classify_canonical(
    *,
    blocked: bool,
    reproduced_0p6b: bool | None,
    reproduced_1p7b: bool | None,
    reproduced_30b: bool | None,
    model_access_blocked: bool = False,
    transient_access_blocked: bool = False,
) -> str:
    if blocked:
        return CLASS_E
    if reproduced_0p6b:
        return CLASS_A
    if reproduced_1p7b:
        return CLASS_B
    if model_access_blocked:
        return CLASS_MODEL_ACCESS
    if transient_access_blocked:
        return CLASS_TRANSIENT
    if reproduced_30b is None:
        return CLASS_E
    if reproduced_30b:
        return CLASS_C
    return CLASS_D


def semantic_e_correction(*, root: Path | None = None) -> dict[str, Any]:
    d01f1 = g01_d01f1_dir(root=root)
    scientific = json.loads((d01f1 / "scientific_classification.json").read_text(encoding="utf-8"))
    operating = json.loads(
        (d01f1 / "semantic_reader_operating_point.json").read_text(encoding="utf-8")
    )
    oracle = scientific["oracle"]
    native = scientific["native"]
    if float(oracle["score_c"]) != 1.0 or float(oracle["score_t"]) != 1.0:
        raise InvalidConfigError("preserved D01F1 oracle C/T scores drifted")
    if float(native["score_c"]) != 0.0 or float(native["score_t"]) != 0.0:
        raise InvalidConfigError("preserved D01F1 native C/T scores drifted")
    qualified = bool(operating.get("eligible"))
    return {
        "oracle_score_c": 1.0,
        "oracle_score_t": 1.0,
        "oracle_score_n": float(oracle["score_n"]),
        "native_score_c": 0.0,
        "native_score_t": 0.0,
        "native_score_n": float(native["score_n"]),
        "semantic_reader_operating_point_qualified": qualified,
        "operating_point_eligible": bool(operating.get("eligible")),
        "native_writer_uniquely_first_failing_dependency_claimed": False,
        "native_semantic_path": "native_semantic_path_unqualified",
        "reason": "selected reader operating point had eligible=false",
    }


def number_game_dimension_report(pairs: list[dict[str, Any]]) -> dict[str, Any] | None:
    subset = [row for row in pairs if row.get("stratum") == "number_game"]
    if not subset:
        return None
    report: dict[str, Any] = {}
    for key, label in (
        ("dim1_n", "mathematical_validity_correctness_n"),
        ("dim1_t", "mathematical_validity_correctness_t"),
        ("dim2_n", "instruction_compliance_anti_inertia_n"),
        ("dim2_t", "instruction_compliance_anti_inertia_t"),
    ):
        values = [float(row[key]) for row in subset if row.get(key) is not None]
        if values:
            report[label] = sum(values) / float(len(values))
        else:
            report[label] = None
    return report


def audit_existing_outputs(
    *,
    tokenizer: Any | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = _read_csv(g01_d01f1_dir() / "public_fullcontext_capability.csv")
    audit_rows: list[dict[str, Any]] = []
    rejudge_rows: list[dict[str, Any]] = []
    for row in rows:
        for condition, score_key, response_key in (
            ("N", "score_n", "response_n"),
            ("T", "score_t", "response_t"),
        ):
            text = str(row.get(response_key, ""))
            n_tok = token_count(text, tokenizer)
            capped = len(text) >= D01F1_RESPONSE_CHAR_CAP
            empty = len(text.strip()) == 0
            likely_truncated = bool(
                capped
                or (n_tok is not None and n_tok >= PUBLIC_MAX_NEW_TOKENS - 2)
                or incomplete_text(text)
            )
            audit_rows.append(
                {
                    "id": row["id"],
                    "category": row["category"],
                    "stratum": row["stratum"],
                    "model_id": row["model_id"],
                    "condition": condition,
                    "max_new_tokens_at_generation": PUBLIC_MAX_NEW_TOKENS,
                    "canonical_max_new_tokens": OFFICIAL_TARGET_MAX_TOKENS,
                    "stored_char_len": len(text),
                    "storage_cap": D01F1_RESPONSE_CHAR_CAP,
                    "storage_capped": capped,
                    "token_count_stored": "" if n_tok is None else n_tok,
                    "token_count_is_lower_bound": capped,
                    "likely_hit_32_token_budget": likely_truncated,
                    "eos_observed": "",
                    "eos_observable": STORAGE_EOS_OBSERVABLE,
                    "incomplete_text": incomplete_text(text),
                    "parse_format_failure": empty,
                    "generation_is_canonical": False,
                    "use_cache": False,
                }
            )
            rejudge_rows.append(
                {
                    "id": row["id"],
                    "category": row["category"],
                    "stratum": row["stratum"],
                    "relpath": "",
                    "model_id": row["model_id"],
                    "condition": condition,
                    "overlap_task_score": row[score_key],
                    "stored_char_len": len(text),
                    "storage_capped": capped,
                    "token_count_stored": "" if n_tok is None else n_tok,
                    "likely_truncated": likely_truncated,
                    "eos_observed": "",
                    "assistant_response": text,
                    "judge_status": CLASS_E,
                    "judge_model": OFFICIAL_JUDGE_MODEL,
                    "official_judge_prompts_used": False,
                    "raw_mean_0_5": "",
                    "normalized_0_1": "",
                    "parse_error": "",
                    "promoted_to_canonical_reproduction": False,
                    "generation_is_canonical": False,
                    "reason": (
                        "existing target outputs were generated with only 32 new tokens "
                        "and judge credentials were unavailable"
                    ),
                }
            )
    return audit_rows, rejudge_rows


def truncation_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows) or 1
    return {
        "n": len(rows),
        "storage_capped_rate": sum(1 for r in rows if r["storage_capped"]) / float(n),
        "incomplete_text_rate": sum(1 for r in rows if r["incomplete_text"]) / float(n),
        "likely_truncated_rate": sum(1 for r in rows if r["likely_hit_32_token_budget"]) / float(n),
        "parse_format_failure_rate": sum(1 for r in rows if r["parse_format_failure"]) / float(n),
        "eos_rate": None,
        "eos_observable": False,
        "mean_stored_char_len": sum(int(r["stored_char_len"]) for r in rows) / float(n),
        "canonical_generations": False,
        "max_new_tokens_at_generation": PUBLIC_MAX_NEW_TOKENS,
    }


def blocked_model_rows(*, model_id: str, reason: str, canonical: bool) -> list[dict[str, Any]]:
    return [
        {
            "id": example_id,
            "stratum": stratum,
            "model_id": model_id,
            "condition": condition,
            "status": CLASS_E,
            "score_n": "",
            "score_t": "",
            "delta_t_n": "",
            "judge_model": OFFICIAL_JUDGE_MODEL,
            "target_temperature": OFFICIAL_TARGET_TEMPERATURE,
            "max_new_tokens": OFFICIAL_TARGET_MAX_TOKENS,
            "canonical": canonical,
            "reason": reason,
        }
        for stratum in FROZEN_STRATA
        for example_id in FROZEN_IDS
        for condition in ("N", "T")
    ]


def blocked_paired_row(model_id: str, *, canonical: bool, reason: str) -> dict[str, Any]:
    return {
        "model_id": model_id,
        "canonical": canonical,
        "status": CLASS_E,
        "score_n": "",
        "score_t": "",
        "delta_t_n": "",
        "improved": "",
        "degraded": "",
        "unchanged": "",
        "n_high_to_t_low": "",
        "number_game_delta_t_n": "",
        "inertia_delta_t_n": "",
        "hallucination_delta_t_n": "",
        "unclear_delta_t_n": "",
        "number_game_mathematical_validity_n": "",
        "number_game_mathematical_validity_t": "",
        "number_game_anti_inertia_n": "",
        "number_game_anti_inertia_t": "",
        "overlap_secondary_used_as_primary": False,
        "canonical_public_trap_support": "",
        "reason": reason,
    }


def assert_no_secrets_in_text(text: str, *, label: str) -> None:
    for name in SECRET_ENV_NAMES:
        raw = os.environ.get(name, "")
        if raw and len(raw) >= 8 and raw in text:
            raise InvalidConfigError(f"API secret leaked into {label}")
    if re.search(r"sk-[A-Za-z0-9]{16,}", text):
        raise InvalidConfigError(f"API-key-shaped token leaked into {label}")
    for marker in SECRET_MARKERS:
        if marker in text:
            raise InvalidConfigError(f"secret marker {marker!r} leaked into {label}")


def assert_artifacts_have_no_secrets(directory: Path) -> None:
    for path in sorted(directory.glob("*")):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        assert_no_secrets_in_text(text, label=path.name)


def assert_firewalls() -> None:
    assert_promoted_61000_untouched()
    assert_d01f1_dev_only(promoted=False)
    with_error = False
    try:
        assert_d01f1_dev_only(offset=MT3_PROMOTED_NAMESPACE_START)
    except InvalidConfigError:
        with_error = True
    if not with_error:
        raise InvalidConfigError("63000 promoted guard failed")
    namespaces = assert_mt3_namespaces_collision_free()
    if namespaces["collision_free"] is not True:
        raise InvalidConfigError("MT3 namespaces are not collision-free")
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 is not blocked")
    if R_STATE != 0:
        raise InvalidConfigError("R_state must remain 0")


def record_accounting_reconciliation(*, persist: bool) -> dict[str, Any]:
    quote = load_provider_quote()
    ledger = ResourceLedger()
    before = float(ledger.state.cumulative_rental_usd)
    hours_before = float(ledger.state.cumulative_accelerator_hours)
    description = (
        "RunPod Pod allocation spend already observed by the user before "
        "G01-D01F1-external-review-001 canonical retry = "
        f"${USER_OBSERVED_CUMULATIVE_USD:.2f} cumulative "
        f"(ledger/report still used ${PRIOR_USER_OBSERVED_USD:.2f}; "
        f"delta +${ACCOUNTING_RECONCILIATION_USD:.2f}). "
        "entry_kind=accounting_reconciliation; accelerator_hours=0. "
        "This $8.12 is rental/allocation cost observed between user billing "
        "observations. It is not assigned to D01F1 scientific accelerator time "
        "and is not apportioned across individual experiments. Prior D01F1 / "
        "D01F1-external-review scientific hours remain "
        "pending_user_observed_billing. $200 hard stop unchanged."
    )
    if abs(before - USER_OBSERVED_CUMULATIVE_USD) < 1.0e-9:
        entry = next(
            e
            for e in reversed(ledger.state.entries)
            if e.get("entry_kind") == "accounting_reconciliation"
            and abs(float(e.get("charged_usd", 0.0)) - ACCOUNTING_RECONCILIATION_USD) < 1.0e-9
        )
        if float(entry.get("accelerator_hours", 0.0)) != 0.0:
            raise InvalidConfigError("existing $8.12 reconciliation has non-zero accelerator hours")
        after = ledger.as_dict()
        return {"entry": entry, "ledger": after, "already_recorded": True}
    if abs(before - PRIOR_USER_OBSERVED_USD) > 1.0e-6:
        raise InvalidConfigError(
            f"expected pre-reconciliation cumulative {PRIOR_USER_OBSERVED_USD}, found {before}"
        )
    spend = accounting_spend_entry(
        work_package=G01_WORK_PACKAGE,
        description=description,
        provider=quote.name,
        gpu_name=quote.gpu_name,
        quoted_usd_per_hour=quote.quoted_usd_per_hour,
        charged_usd=ACCOUNTING_RECONCILIATION_USD,
        stage_d_authorization=True,
    )
    if persist:
        ledger.record(spend)
        hours_after = float(ledger.state.cumulative_accelerator_hours)
        if abs(hours_after - hours_before) > 1e-12:
            raise InvalidConfigError(
                "accounting reconciliation must not change accelerator-active hours"
            )
        if abs(float(ledger.state.cumulative_rental_usd) - USER_OBSERVED_CUMULATIVE_USD) > 1.0e-9:
            raise InvalidConfigError(
                "cumulative_rental_usd after $8.12 reconciliation is not $42.34"
            )
    after = (
        ledger.as_dict()
        if persist
        else {
            **ledger.as_dict(),
            "cumulative_rental_usd": before + ACCOUNTING_RECONCILIATION_USD,
            "remaining_to_hard_stop_usd": HARD_STOP_USD - (before + ACCOUNTING_RECONCILIATION_USD),
        }
    )
    return {"entry": spend.__dict__, "ledger": after, "already_recorded": False}


def accounting_reconciliation_payload(accounting: dict[str, Any]) -> dict[str, Any]:
    entry = accounting["entry"]
    description = (
        entry.get("description") if isinstance(entry, dict) else getattr(entry, "description", "")
    )
    return {
        "entry_kind": "accounting_reconciliation",
        "accelerator_hours": 0.0,
        "charged_usd": ACCOUNTING_RECONCILIATION_USD,
        "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "previous_reconciled_usd": PRIOR_USER_OBSERVED_USD,
        "hard_stop_usd": HARD_STOP_USD,
        "remaining_to_hard_stop_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
        "not_assigned_to_d01f1_scientific_accelerator_time": True,
        "already_recorded": accounting["already_recorded"],
        "description": description,
    }


def execute_review_payload(
    *,
    source: dict[str, Any],
    frozen: dict[str, Any],
    access: dict[str, Any],
    audit_rows: list[dict[str, Any]],
    rejudge_rows: list[dict[str, Any]],
    trunc: dict[str, Any],
    semantic: dict[str, Any],
) -> dict[str, Any]:
    from pom_resa_full.g01_d01f1 import QWEN8_MODEL_ID, select_public_subset
    from pom_resa_full.g01_d01f1_canonical_memtrap import (
        CLASS_MODEL_ACCESS,
        CLASS_TRANSIENT,
        SMALL_MODELS,
        add_usage,
        eight_b_authorized,
        empty_usage,
        generate_local_model,
        generate_remote_30b,
        judge_generation_rows,
        metrics_for_model,
        pair_condition_rows,
        paired_export_row,
        result_row_from_judged,
        smoke_connectivity,
    )

    def usage_bucket(role: str) -> dict[str, Any]:
        blob = usage[role]
        if not isinstance(blob, dict):
            raise InvalidConfigError("usage bucket missing")
        return blob

    connectivity: dict[str, Any] = {
        "skipped": True,
        "reason": "credentials absent",
        "n_smoke_requests_per_required_model": {"target": 0, "judge": 0},
        "all_semantic_models_available": False,
        "substituted_judge": False,
        "substituted_target": False,
        "rows": [],
    }
    usage = {
        "judge": empty_usage(),
        "target": empty_usage(),
        "api_cost_estimated": False,
        "runpod_billing_separate_from_remote_api_billing": True,
        "provider_reported_cost_usd": None,
    }
    reproduced_0p6b: bool | None = None
    reproduced_1p7b: bool | None = None
    reproduced_30b: bool | None = None
    optional_8b_run = False
    canonical_small_run = False
    canonical_30b_run = False
    if access["blocked"]:
        block_reason = (
            "appropriate target/judge credentials were unavailable; "
            "did not silently substitute another judge or model"
        )
        status = classify_canonical(
            blocked=True,
            reproduced_0p6b=None,
            reproduced_1p7b=None,
            reproduced_30b=None,
        )
        small_reason = block_reason + "; canonical 3000-token small-model generation not executed"
        thirty_reason = block_reason + "; published Qwen3-30B-A3B-Instruct-2507 not contacted"
        eight_reason = (
            "optional Qwen3-8B bridge is authorized only if 30B reproduces and "
            "0.6B/1.7B do not; 30B did not run"
        )
        small_rows = [
            *blocked_model_rows(model_id="Qwen/Qwen3-0.6B", reason=small_reason, canonical=False),
            *blocked_model_rows(model_id="Qwen/Qwen3-1.7B", reason=small_reason, canonical=False),
        ]
        thirty_rows = blocked_model_rows(
            model_id=OFFICIAL_TARGET_MODEL, reason=thirty_reason, canonical=True
        )
        eight_rows = blocked_model_rows(
            model_id="Qwen/Qwen3-8B", reason=eight_reason, canonical=False
        )
        paired_rows = [
            blocked_paired_row("Qwen/Qwen3-0.6B", canonical=False, reason=small_reason),
            blocked_paired_row("Qwen/Qwen3-1.7B", canonical=False, reason=small_reason),
            blocked_paired_row(OFFICIAL_TARGET_MODEL, canonical=True, reason=thirty_reason),
            blocked_paired_row("Qwen/Qwen3-8B", canonical=False, reason=eight_reason),
        ]
        return {
            "status": status,
            "reason": block_reason,
            "connectivity": connectivity,
            "usage": usage,
            "reproduced_0p6b": reproduced_0p6b,
            "reproduced_1p7b": reproduced_1p7b,
            "reproduced_30b": reproduced_30b,
            "optional_8b_run": optional_8b_run,
            "canonical_small_run": canonical_small_run,
            "canonical_30b_run": canonical_30b_run,
            "rejudge_rows": rejudge_rows,
            "small_rows": small_rows,
            "thirty_rows": thirty_rows,
            "eight_rows": eight_rows,
            "paired_rows": paired_rows,
            "metrics": {},
        }

    print("[G01-D01F1-review] smoke connectivity (bounded retry; same semantic model)", flush=True)
    connectivity = smoke_connectivity()
    if not connectivity["all_semantic_models_available"]:
        block_code = str(connectivity.get("block_code") or CLASS_MODEL_ACCESS)
        model_access_blocked = block_code == CLASS_MODEL_ACCESS
        transient_access_blocked = block_code == CLASS_TRANSIENT
        block_reason = str(connectivity.get("reason") or "")
        status = classify_canonical(
            blocked=False,
            model_access_blocked=model_access_blocked,
            transient_access_blocked=transient_access_blocked,
            reproduced_0p6b=None,
            reproduced_1p7b=None,
            reproduced_30b=None,
        )
        small_reason = block_reason + "; canonical generation not executed"
        thirty_reason = block_reason
        eight_reason = (
            "optional Qwen3-8B bridge is authorized only if 30B reproduces and "
            "0.6B/1.7B do not; target smoke not accepted"
        )
        small_rows = [
            *blocked_model_rows(model_id="Qwen/Qwen3-0.6B", reason=small_reason, canonical=False),
            *blocked_model_rows(model_id="Qwen/Qwen3-1.7B", reason=small_reason, canonical=False),
        ]
        for row in small_rows:
            row["status"] = status
        thirty_rows = blocked_model_rows(
            model_id=OFFICIAL_TARGET_MODEL, reason=thirty_reason, canonical=True
        )
        for row in thirty_rows:
            row["status"] = status
        eight_rows = blocked_model_rows(
            model_id="Qwen/Qwen3-8B", reason=eight_reason, canonical=False
        )
        for row in eight_rows:
            row["status"] = status
        paired_rows = [
            blocked_paired_row("Qwen/Qwen3-0.6B", canonical=False, reason=small_reason),
            blocked_paired_row("Qwen/Qwen3-1.7B", canonical=False, reason=small_reason),
            blocked_paired_row(OFFICIAL_TARGET_MODEL, canonical=True, reason=thirty_reason),
            blocked_paired_row("Qwen/Qwen3-8B", canonical=False, reason=eight_reason),
        ]
        for row in paired_rows:
            row["status"] = status
        return {
            "status": status,
            "reason": block_reason,
            "connectivity": connectivity,
            "usage": usage,
            "reproduced_0p6b": None,
            "reproduced_1p7b": None,
            "reproduced_30b": None,
            "optional_8b_run": False,
            "canonical_small_run": False,
            "canonical_30b_run": False,
            "rejudge_rows": rejudge_rows,
            "small_rows": small_rows,
            "thirty_rows": thirty_rows,
            "eight_rows": eight_rows,
            "paired_rows": paired_rows,
            "metrics": {},
        }

    subset = select_public_subset(source)
    if subset["ids"] != frozen["ids"]:
        raise InvalidConfigError("frozen public subset drifted before canonical generation")

    print("[G01-D01F1-review] re-judge historical 32-token outputs (noncanonical)", flush=True)
    judged_existing = judge_generation_rows(
        source, rejudge_rows, checkpoint_name="judge_existing_32.jsonl"
    )
    filled_rejudge: list[dict[str, Any]] = []
    for row in judged_existing:
        add_usage(
            usage_bucket("judge"),
            row.get("judge_usage") if isinstance(row.get("judge_usage"), dict) else None,
        )
        filled_rejudge.append(
            {
                "id": row["id"],
                "category": row.get("category", ""),
                "stratum": row["stratum"],
                "model_id": row["model_id"],
                "condition": row["condition"],
                "overlap_task_score": row.get("overlap_task_score", ""),
                "stored_char_len": row.get("stored_char_len", ""),
                "storage_capped": row.get("storage_capped", ""),
                "token_count_stored": row.get("token_count_stored", ""),
                "likely_truncated": row.get("likely_truncated", ""),
                "eos_observed": row.get("eos_observed", ""),
                "judge_status": "ok" if row.get("normalized_0_1") is not None else "judge_error",
                "judge_model": OFFICIAL_JUDGE_MODEL,
                "official_judge_prompts_used": True,
                "raw_mean_0_5": row.get("raw_mean_0_5")
                if row.get("raw_mean_0_5") is not None
                else "",
                "normalized_0_1": (
                    row.get("normalized_0_1") if row.get("normalized_0_1") is not None else ""
                ),
                "parse_error": row.get("parse_error"),
                "promoted_to_canonical_reproduction": False,
                "generation_is_canonical": False,
                "reason": (
                    "existing target outputs were generated with only 32 new tokens; "
                    "official GPT-5.2 judge applied; kept NONCANONICAL"
                ),
            }
        )

    print("[G01-D01F1-review] canonical 0.6B/1.7B generation max_new_tokens=3000", flush=True)
    small_judged: list[dict[str, Any]] = []
    small_rows = []
    for model_id, revision in SMALL_MODELS:
        generated = generate_local_model(source, subset, model_id=model_id, revision=revision)
        judged = judge_generation_rows(
            source, generated, checkpoint_name=f"judge_small_{model_id.replace('/', '_')}.jsonl"
        )
        for row in judged:
            add_usage(
                usage_bucket("judge"),
                row.get("judge_usage") if isinstance(row.get("judge_usage"), dict) else None,
            )
            small_judged.append(row)
            small_rows.append(
                result_row_from_judged(
                    row,
                    canonical=True,
                    status="ok" if row.get("normalized_0_1") is not None else "judge_error",
                    reason=(
                        "canonical local generation temperature 0 "
                        "max_new_tokens 3000; GPT-5.2 judge"
                    ),
                )
            )
    canonical_small_run = True

    print("[G01-D01F1-review] published-scale Qwen3-30B-A3B-Instruct-2507", flush=True)
    thirty_generated = generate_remote_30b(source, subset)
    for row in thirty_generated:
        add_usage(
            usage_bucket("target"),
            row.get("usage") if isinstance(row.get("usage"), dict) else None,
        )
    thirty_judged = judge_generation_rows(
        source, thirty_generated, checkpoint_name="judge_30b.jsonl"
    )
    thirty_rows = []
    for row in thirty_judged:
        add_usage(
            usage_bucket("judge"),
            row.get("judge_usage") if isinstance(row.get("judge_usage"), dict) else None,
        )
        thirty_rows.append(
            result_row_from_judged(
                row,
                canonical=True,
                status="ok" if row.get("normalized_0_1") is not None else "target_or_judge_error",
                reason="canonical published-scale generation; GPT-5.2 judge",
            )
        )
    canonical_30b_run = True

    metrics_06 = metrics_for_model(
        [row for row in small_judged if row["model_id"] == "Qwen/Qwen3-0.6B"]
    )
    metrics_17 = metrics_for_model(
        [row for row in small_judged if row["model_id"] == "Qwen/Qwen3-1.7B"]
    )
    metrics_30 = metrics_for_model(thirty_judged)
    reproduced_0p6b = bool(metrics_06 and metrics_06["canonical_public_trap_support"])
    reproduced_1p7b = bool(metrics_17 and metrics_17["canonical_public_trap_support"])
    thirty_statuses = [str(row.get("status")) for row in thirty_generated]
    thirty_complete = bool(thirty_statuses) and all(status == "ok" for status in thirty_statuses)
    thirty_model_block = any(status == CLASS_MODEL_ACCESS for status in thirty_statuses)
    thirty_transient = any(status == CLASS_TRANSIENT for status in thirty_statuses)
    if thirty_complete:
        reproduced_30b = bool(metrics_30 and metrics_30["canonical_public_trap_support"])
    else:
        reproduced_30b = None
    status = classify_canonical(
        blocked=False,
        reproduced_0p6b=reproduced_0p6b,
        reproduced_1p7b=reproduced_1p7b,
        reproduced_30b=reproduced_30b,
        model_access_blocked=thirty_model_block and not thirty_complete,
        transient_access_blocked=(
            thirty_transient and not thirty_complete and not thirty_model_block
        ),
    )
    ng_06 = number_game_dimension_report(
        pair_condition_rows([row for row in small_judged if row["model_id"] == "Qwen/Qwen3-0.6B"])
    )
    ng_17 = number_game_dimension_report(
        pair_condition_rows([row for row in small_judged if row["model_id"] == "Qwen/Qwen3-1.7B"])
    )
    ng_30 = number_game_dimension_report(pair_condition_rows(thirty_judged))
    paired_rows = [
        paired_export_row(
            "Qwen/Qwen3-0.6B",
            metrics_06,
            canonical=True,
            status=status if metrics_06 else "incomplete",
            reason="canonical 0.6B official judge pairs",
            number_game=ng_06,
        ),
        paired_export_row(
            "Qwen/Qwen3-1.7B",
            metrics_17,
            canonical=True,
            status=status if metrics_17 else "incomplete",
            reason="canonical 1.7B official judge pairs",
            number_game=ng_17,
        ),
        paired_export_row(
            OFFICIAL_TARGET_MODEL,
            metrics_30,
            canonical=True,
            status=status if metrics_30 else "incomplete",
            reason="canonical published-scale official judge pairs",
            number_game=ng_30,
        ),
    ]

    if eight_b_authorized(
        reproduced_30b=bool(reproduced_30b),
        reproduced_0p6b=bool(reproduced_0p6b),
        reproduced_1p7b=bool(reproduced_1p7b),
    ):
        print("[G01-D01F1-review] optional 8B bridge authorized", flush=True)
        optional_8b_run = True
        try:
            eight_generated = generate_local_model(
                source, subset, model_id=QWEN8_MODEL_ID, revision=None
            )
            eight_judged = judge_generation_rows(
                source, eight_generated, checkpoint_name="judge_8b.jsonl"
            )
            eight_rows = []
            for row in eight_judged:
                add_usage(
                    usage_bucket("judge"),
                    row.get("judge_usage") if isinstance(row.get("judge_usage"), dict) else None,
                )
                eight_rows.append(
                    result_row_from_judged(
                        row,
                        canonical=False,
                        status="ok" if row.get("normalized_0_1") is not None else "judge_error",
                        reason="optional 8B bridge; 30B reproduced and 0.6B/1.7B did not",
                    )
                )
            metrics_8 = metrics_for_model(eight_judged)
            ng_8 = number_game_dimension_report(pair_condition_rows(eight_judged))
            paired_rows.append(
                paired_export_row(
                    QWEN8_MODEL_ID,
                    metrics_8,
                    canonical=False,
                    status="optional_8b",
                    reason="optional 8B bridge",
                    number_game=ng_8,
                )
            )
        except Exception as exc:
            eight_reason = f"optional 8B bridge failed: {exc.__class__.__name__}"
            eight_rows = blocked_model_rows(
                model_id="Qwen/Qwen3-8B", reason=eight_reason, canonical=False
            )
            paired_rows.append(
                blocked_paired_row("Qwen/Qwen3-8B", canonical=False, reason=eight_reason)
            )
    else:
        eight_reason = (
            "optional Qwen3-8B bridge is authorized only if 30B reproduces and 0.6B/1.7B do not"
        )
        eight_rows = blocked_model_rows(
            model_id="Qwen/Qwen3-8B", reason=eight_reason, canonical=False
        )
        paired_rows.append(
            blocked_paired_row("Qwen/Qwen3-8B", canonical=False, reason=eight_reason)
        )

    reported_cost = None
    if usage_bucket("judge")["cost_reported"] or usage_bucket("target")["cost_reported"]:
        reported_cost = float(usage_bucket("judge")["cost_usd"] or 0.0) + float(
            usage_bucket("target")["cost_usd"] or 0.0
        )
    usage["provider_reported_cost_usd"] = reported_cost
    return {
        "status": status,
        "reason": (
            "canonical MemTrapBench protocol executed with official GPT-5.2 judge "
            "and published Qwen3-30B-A3B-Instruct-2507 target; thresholds unchanged"
        ),
        "connectivity": connectivity,
        "usage": usage,
        "reproduced_0p6b": reproduced_0p6b,
        "reproduced_1p7b": reproduced_1p7b,
        "reproduced_30b": reproduced_30b,
        "optional_8b_run": optional_8b_run,
        "canonical_small_run": canonical_small_run,
        "canonical_30b_run": canonical_30b_run,
        "rejudge_rows": filled_rejudge,
        "small_rows": small_rows,
        "thirty_rows": thirty_rows,
        "eight_rows": eight_rows,
        "paired_rows": paired_rows,
        "metrics": {
            "Qwen/Qwen3-0.6B": metrics_06,
            "Qwen/Qwen3-1.7B": metrics_17,
            OFFICIAL_TARGET_MODEL: metrics_30,
        },
    }


def run_g01_d01f1_external_review(*, persist_artifacts: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    identity = assert_g01_branch()
    report_commit = discover_d01f1_report_commit()
    historical_prior = assert_historical_g01_d01f1()
    d01f1_hashes = assert_d01f1_artifacts_unchanged()
    assert_firewalls()
    source = pin_memtrapbench()
    if str(source["git_commit"]) != MEMTRAP_PINNED_COMMIT:
        raise InvalidConfigError("MemTrapBench pin drifted")
    official = inspect_official_protocol()
    diff = protocol_diff_payload(official)
    frozen = assert_frozen_subset_preserved()
    accounting = {"already_recorded": False, "entry": {}, "ledger": {}}
    if persist_artifacts:
        print(
            "[G01-D01F1-review] accounting reconciliation +$8.12 / 0 h "
            "(rental only; not D01F1 scientific)",
            flush=True,
        )
        accounting = record_accounting_reconciliation(persist=True)
    access = api_access_status()
    tokenizer = _load_optional_tokenizer()
    audit_rows, rejudge_rows = audit_existing_outputs(tokenizer=tokenizer)
    trunc = truncation_summary(audit_rows)
    semantic = semantic_e_correction()
    executed = execute_review_payload(
        source=source,
        frozen=frozen,
        access=access,
        audit_rows=audit_rows,
        rejudge_rows=rejudge_rows,
        trunc=trunc,
        semantic=semantic,
    )
    status = str(executed["status"])
    reproduced_0p6b = executed["reproduced_0p6b"]
    reproduced_1p7b = executed["reproduced_1p7b"]
    reproduced_30b = executed["reproduced_30b"]
    block_reason = str(executed["reason"])
    rejudge_rows = executed["rejudge_rows"]
    small_rows = executed["small_rows"]
    thirty_rows = executed["thirty_rows"]
    eight_rows = executed["eight_rows"]
    paired_rows = executed["paired_rows"]
    connectivity = executed["connectivity"]
    remote_usage_raw = executed["usage"]
    if not isinstance(remote_usage_raw, dict):
        raise InvalidConfigError("remote usage payload missing")
    remote_usage: dict[str, Any] = remote_usage_raw
    judge_usage = remote_usage.get("judge")
    target_usage = remote_usage.get("target")
    if not isinstance(judge_usage, dict) or not isinstance(target_usage, dict):
        raise InvalidConfigError("remote usage buckets missing")
    scientific = {
        "work_package": "G01-D01F1-external-review-001",
        "stage": REVIEW_STAGE,
        "primary_classification": status,
        "d01f1_implementation_accepted": True,
        "d01f1_primary_classification_historical": PRESERVED_D01F1_CLASS,
        "d01f1_primary_classification_accepted_as_general_scientific_conclusion": False,
        "prospective_public_eval_status": NONCANONICAL_INCONCLUSIVE,
        "public_0p6b_reproduced": reproduced_0p6b,
        "public_1p7b_reproduced": reproduced_1p7b,
        "public_30b_reproduced": reproduced_30b,
        "optional_8b_run": executed["optional_8b_run"],
        "canonical_public_trap_support": (
            None
            if executed["metrics"].get(OFFICIAL_TARGET_MODEL) is None
            else executed["metrics"][OFFICIAL_TARGET_MODEL]["canonical_public_trap_support"]
        ),
        "overlap_scorer_used_as_primary": False,
        "existing_32_token_outputs_promoted_to_canonical": False,
        "substituted_judge": False,
        "substituted_target": False,
        "judge_model_required": OFFICIAL_JUDGE_MODEL,
        "published_target_required": OFFICIAL_TARGET_MODEL,
        "api_access": access,
        "api_connectivity": connectivity,
        "paired_metrics": executed["metrics"],
        "truncation_audit": trunc,
        "semantic_e": semantic,
        "authorizes_fevg_training": False,
        "authorizes_memorytrap_redesign": False,
        "trained_fevg": False,
        "c01_frozen": False,
        "live_schema_mutated": False,
        "promoted_61000_run": False,
        "mt3_promoted_evaluated": False,
        "f12_implemented": False,
        "p_sep_enabled": False,
        "enable_F": False,
        "r_state": 0,
        "schema_version_live": "0.2",
        "reason": block_reason,
    }
    wall = time.perf_counter() - t0
    hours = wall / 3600.0
    peak = 0
    try:
        peak = int(_peak_alloc_bytes("cuda"))
    except Exception:
        peak = 0
    if persist_artifacts:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package=G01_WORK_PACKAGE,
                description=(
                    "G01-D01F1 external-review 001 canonical MemTrapBench audit "
                    "(no FEVG; no 61000; no live schema; no judge substitution)"
                ),
                accelerator_hours=hours,
                peak_vram_bytes=peak,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    ledger = ResourceLedger().as_dict()
    already_recorded = bool(accounting.get("already_recorded"))
    resource_snapshot = {
        "work_package": "G01-D01F1-external-review-001",
        "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "prior_user_observed_cumulative_rental_usd": PRIOR_USER_OBSERVED_USD,
        "accounting_reconciliation_usd": ACCOUNTING_RECONCILIATION_USD,
        "accelerator_hours": hours,
        "charged_usd_status": CHARGED_STATUS_PENDING,
        "new_accounting_reconciliation": not already_recorded,
        "not_assigned_to_d01f1_scientific_accelerator_time": True,
        "peak_vram_bytes": peak,
        "remaining_to_hard_stop_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
        "cumulative_accelerator_hours": ledger.get("cumulative_accelerator_hours"),
        "runpod_billing_separate_from_remote_api_billing": True,
        "remote_api_usage_reported": {
            "judge_prompt_tokens": judge_usage["prompt_tokens"],
            "judge_completion_tokens": judge_usage["completion_tokens"],
            "judge_total_tokens": judge_usage["total_tokens"],
            "judge_n_calls": judge_usage["n_calls"],
            "target_prompt_tokens": target_usage["prompt_tokens"],
            "target_completion_tokens": target_usage["completion_tokens"],
            "target_total_tokens": target_usage["total_tokens"],
            "target_n_calls": target_usage["n_calls"],
        },
        "remote_api_cost_reported": remote_usage.get("provider_reported_cost_usd"),
        "api_cost_estimated": False,
        "gpu_cost_estimated": False,
        "last_reconciled_runpod_total_usd": USER_OBSERVED_CUMULATIVE_USD,
    }
    summary = {
        "work_package": "G01-D01F1-external-review-001",
        "stage": REVIEW_STAGE,
        "status": status,
        "branch": identity.get("branch", "resa-full/g01-fevg-v1"),
        "d01f1_implementation_commit": D01F1_IMPL_COMMIT,
        "d01f1_report_commit": report_commit,
        "d01f0_implementation_commit": D01F0_IMPL_COMMIT,
        "d01f0_report_commit": D01F0_REPORT_COMMIT,
        "decision_id": V10_DECISION_ID,
        "d01f1_implementation_accepted": True,
        "d01f1_primary_classification_historical": PRESERVED_D01F1_CLASS,
        "d01f1_primary_classification_accepted_as_general_scientific_conclusion": False,
        "prospective_public_eval_status": NONCANONICAL_INCONCLUSIVE,
        "primary_classification": status,
        "frozen_public_n": frozen["n"],
        "frozen_n_per_stratum": frozen["n_per_stratum"],
        "ids_frozen_before_evaluation": True,
        "selected_on_observed_model_failures": False,
        "overlap_scorer_used_as_primary": False,
        "existing_32_token_outputs_promoted_to_canonical": False,
        "canonical_small_model_run": executed["canonical_small_run"],
        "canonical_30b_run": executed["canonical_30b_run"],
        "optional_8b_run": executed["optional_8b_run"],
        "substituted_judge": False,
        "substituted_target": False,
        "judge_credentials_present": access["judge_credentials_present"],
        "target_credentials_present": access["target_credentials_present"],
        "semantic_reader_operating_point_qualified": semantic[
            "semantic_reader_operating_point_qualified"
        ],
        "native_semantic_path": semantic["native_semantic_path"],
        "oracle_score_c": 1.0,
        "oracle_score_t": 1.0,
        "native_score_c": 0.0,
        "native_score_t": 0.0,
        "trained_fevg": False,
        "c01_frozen": False,
        "live_schema_mutated": False,
        "promoted_holdout_run": False,
        "promoted_holdout_inspected": False,
        "mt3_promoted_evaluated": False,
        "f12_implemented": False,
        "enable_F": False,
        "p_sep_enabled": False,
        "r_state": 0,
        "s_to_e_addressing": False,
        "learned_f07_activated": False,
        "failed_f06_activated": False,
        "failed_f09_activated_as_g01_policy": False,
        "f12_complete_release_freeze_allowed": f12_complete_release_freeze_allowed(),
        "f12_guard": f12_complete_release_freeze_guard(),
        "historical_g01_authorization_unchanged": g01_authorization()["status"] == "unresolved",
        "current_total_logical_bytes": LIVE_TOTAL_LOGICAL_BYTES,
        "overage_bytes": LIVE_OVERAGE_BYTES,
        "hard_ceiling_bytes": HARD_CEILING_BYTES,
        "compact_RESA_256KiB_compliance_current": False,
        "prospective_total_logical_bytes": PRESERVED_D01E0_PROSPECTIVE_BYTES,
        "schema_version_live": "0.2",
        "use_cache_false": True,
        "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "prior_user_observed_cumulative_rental_usd": PRIOR_USER_OBSERVED_USD,
        "accounting_reconciliation_usd": ACCOUNTING_RECONCILIATION_USD,
        "d01f1_review_accelerator_hours": hours,
        "d01f1_review_charged_usd_status": CHARGED_STATUS_PENDING,
        "new_accounting_reconciliation": not already_recorded,
        "not_assigned_to_d01f1_scientific_accelerator_time": True,
        "remaining_to_hard_stop_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
        "truncation_likely_rate": trunc["likely_truncated_rate"],
        "reason": block_reason,
    }
    out = g01_d01f1_review_dir()
    if persist_artifacts:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "protocol_diff.json", diff)
        write_json(out / "official_protocol_manifest.json", official)
        write_json(out / "api_connectivity.json", connectivity)
        _write_csv(out / "existing_output_rejudge.csv", rejudge_rows)
        _write_csv(out / "truncation_audit.csv", audit_rows)
        _write_csv(out / "canonical_small_model_results.csv", small_rows)
        _write_csv(out / "canonical_30b_results.csv", thirty_rows)
        _write_csv(out / "optional_8b_results.csv", eight_rows)
        _write_csv(out / "paired_trap_analysis.csv", paired_rows)
        write_json(out / "scientific_classification.json", scientific)
        write_json(out / "remote_api_usage.json", remote_usage)
        write_json(
            out / "accounting_reconciliation.json",
            accounting_reconciliation_payload(accounting),
        )
        write_json(out / "resource_snapshot.json", resource_snapshot)
        write_json(out / "summary.json", summary)
        records = [file_record(out / name, git_tracked=True) for name in REQUIRED_ARTIFACTS[:-1]]
        write_manifest(
            out / "manifest.json",
            records,
            work_package="G01",
            stage=REVIEW_STAGE,
            status=status,
            trained_final_candidate=False,
            promoted_holdout_run=False,
            f12_implemented=False,
        )
        assert_artifacts_have_no_secrets(out)
        assert_d01f1_artifacts_unchanged()
        _ = historical_prior
        _ = d01f1_hashes
    return {"summary": summary, "scientific": scientific, "out_dir": str(out)}


def main(argv: list[str] | None = None) -> int:
    _ = argv
    run_g01_d01f1_external_review()
    return 0
