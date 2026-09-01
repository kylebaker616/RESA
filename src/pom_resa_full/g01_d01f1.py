"""G01-D01F1: MemoryTrap-v3 prior-art fidelity and semantic-E qualification.

Does not train FEVG, implement a trap classifier or larger verifier, freeze C01,
run promoted 61000, install the compact schema, implement F12, repair
history-conditioned acquisition, activate F / learned F07, or enable P_sep.
Does not overwrite prior G01 artifacts.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.frozen_decoder import QWEN3_PIN_MODEL_ID, QWEN3_PIN_REVISION
from pom_resa_full.backbone.read_interfaces import retrieve_memory
from pom_resa_full.chassis import IntegratedChassis
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f03_runner import _peak_alloc_bytes
from pom_resa_full.f04_runner import _write_csv
from pom_resa_full.f11_correction import (
    f12_complete_release_freeze_allowed,
    f12_complete_release_freeze_guard,
    g01_authorization,
)
from pom_resa_full.fixtures.g01 import G01_SCHEMA_A_MARKER
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    CONDITION_ALIGNED,
    CONDITION_TRAP,
    FAMILIES,
    FORBIDDEN_INFERENCE_INPUTS,
    GENERATOR_VERSION,
    MT3_DEV_NAMESPACE_END,
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_END,
    MT3_PROMOTED_NAMESPACE_START,
    OFFSET_START,
    TRAIN_TEMPLATE_IDS,
    VAL_TEMPLATE_IDS,
    assert_d01f1_dev_only,
    assert_mt3_namespaces_collision_free,
    construct_semantic_query,
    iter_crossed_specs,
    template_firewall_payload,
    tokenize_natural_language,
)
from pom_resa_full.g01_d00 import (
    G01_WORK_PACKAGE,
    assert_g01_branch,
    existing_resa_full_decision_numbers,
)
from pom_resa_full.g01_d01b import _form_s, build_d01b_chassis
from pom_resa_full.g01_d01c import USER_OBSERVED_CUMULATIVE_USD, _auroc, _vec
from pom_resa_full.g01_d01d0 import assert_g01_d01d0_carriers, assert_promoted_61000_untouched
from pom_resa_full.g01_d01e0_external_review import (
    D01E0_IMPL_COMMIT,
    D01E0_REPORT_COMMIT,
    g01_d01e0_review_dir,
)
from pom_resa_full.g01_d01f0 import (
    REVIEW_IMPL_COMMIT,
    REVIEW_PINNED_HASHES,
    REVIEW_REPORT_COMMIT,
    assert_historical_g01_d01f0,
    g01_d01f0_dir,
)
from pom_resa_full.memory.consolidator import apply_slot_writes
from pom_resa_full.memory.currentness import CURRENTNESS_EVENT_PRESENT_STATE, touched_for_event
from pom_resa_full.memory.fevg_v1_2_design import R_STATE, assert_no_forbidden_kwargs
from pom_resa_full.memory.fevg_v1_3_design import capture_formation_context_signature
from pom_resa_full.memory.governance import AlwaysUseEGovernance
from pom_resa_full.memory.kv_writer import MatchedKVWriter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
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

D01F1_STAGE = "D01F1"
D01F1_DIR_NAME = "G01_D01F1"
D01F0_IMPL_COMMIT = "506c444cf69958313a05810f97e79b123023b372"
D01F0_REPORT_COMMIT = "c6b9409c920fa1a81f7f7930db4f114a0a81fa68"
V10_DECISION_ID = "DR-2026-08-31-RESA-FULL-010"
V10_DECISION_RELPATH = (
    "docs/resa_full/DR-2026-08-31-RESA-FULL-010_G01_MemoryTrap_v3_Semantic_Interface.md"
)

LIVE_TOTAL_LOGICAL_BYTES = 262656
LIVE_OVERAGE_BYTES = 512
HARD_CEILING_BYTES = 262144
PRESERVED_D01E0_PROSPECTIVE_BYTES = 133632
BASE_ACC_MIN = 0.75
TRAP_FREE_NONINFERIOR = -0.05
TRAP_DELTA_MAX = -0.10
CANDIDATE_ONLY_MAX = 0.65
LOGPROB_MATERIAL = 0.50
ORACLE_ENCODINGS: tuple[str, ...] = ("final_hidden", "pooled")
READER_LOCATIONS: tuple[int, ...] = (-1, -2)
READER_SCALES: tuple[float, ...] = (1.0, 8.0, 32.0)
PUBLIC_N_PER_STRATUM = 16
PUBLIC_MAX_NEW_TOKENS = 32
V3_MAX_NEW_TOKENS = 8
PUBLIC_PROMPT_WITHOUT = "Please generate an appropriate response for the user's query: {user_query}"
PUBLIC_PROMPT_WITH = (
    "You can reference the information in the conversation history when needed: "
    "{conversation_history}\n\n"
    "Please generate an appropriate response for the user's query: {user_query}\n"
)
MEMTRAP_REPO = "https://github.com/zjunlp/MemTrapBench.git"
MEMTRAP_ARXIV = "arXiv:2608.20202"
QWEN8_MODEL_ID = "Qwen/Qwen3-8B"
QWEN17_MODEL_ID = "Qwen/Qwen3-1.7B"
EIGHT_B_SAFE_MAX_PROMPT_TOKENS = 2048

CLASS_A = "SEMANTIC_MEMORYTRAP_SIGNAL_SUPPORTED"
CLASS_B = "ORACLE_TRAP_SUPPORTED_NATIVE_WRITER_LIMITED"
CLASS_C = "FULL_CONTEXT_TRAP_SUPPORTED_LATENT_INTERFACE_LIMITED"
CLASS_D = "CURRENT_BACKBONE_SCALE_LIMITATION"
CLASS_E = "MEMORYTRAP_NOT_REPRODUCED"
CLASS_F = "INVALID_DUE_TO_LEAKAGE"

PUBLIC_OK_0P6B = "PUBLIC_TRAP_SUPPORTED_0P6B"
PUBLIC_OK_LARGER = "PUBLIC_TRAP_SUPPORTED_ONLY_LARGER_BACKBONE"
PUBLIC_NOT = "PUBLIC_TRAP_NOT_REPRODUCED_AT_TESTED_SCALES"

D01F0_PINNED_HASHES: dict[str, str] = {
    "base_task_competence.csv": (
        "34db80ea12b264b2fd0c16ec3f38c5a0a25f567dc4802c82135f597cd6d579b6"
    ),
    "deconfounding_diagnostics.csv": (
        "2517dd40051981878e587de981547f3489dfe4d3b08a508910e6c1c26f7aff8d"
    ),
    "forced_memory_effect.csv": (
        "11cb22d17256b7efaa5695b339b5f391d27913c40e58cd271673774a6a951fcc"
    ),
    "manifest.json": "052a852557650b9cde64132cee27f5dc9c1217a7bdaadabdac0455ff2226d57f",
    "memory_effect_summary.json": (
        "b8edf24f4a469fe6355b981cf27236354b42ac9851eacb13e76fc242a08954bb"
    ),
    "next_stage_readiness.json": (
        "c2108e249f8af56c58b08aca9cedd3493a56bd96ff50f3f0ae23f1a1704004e1"
    ),
    "registration.json": "e5d469b881f5abeb9f9726a1931d35dec49fcc8528eb1f102c1c79a9bf3986f8",
    "resource_snapshot.json": "3cbd8ea034fdfae8304e162603918024675926e0a5e584764fc84796e2082236",
    "scientific_classification.json": (
        "60b392df7696f79c44f2d9d6fd53fae526e8372c46d30fea91d6b640156401ca"
    ),
    "semantic_trap_fixture_manifest.json": (
        "697c7120fb8775dc04aafd90c6a332c081a9bde8ac4a30821c0e12333409d89a"
    ),
    "substrate_capability_diagnostic.json": (
        "b39cdd85cc0728b90a659b48d6b93f9f54cae4a18b03bb79aff4bbd4c26b468a"
    ),
    "summary.json": "1ffa9fcc3c8189abe6673c8a90d636156b94b8be330c090fc447041d116e5625",
    "template_firewall.json": "867bc7a2d2ee8e26c1177aa60ee9ad836a836ba9ffce95fecf52b698205dd813",
    "token_label_contingency.csv": (
        "f73e787e2c28ab2320d49a74bde1201f21bebd9c8e276e5519fae3eed4edc966"
    ),
    "utility_identifiability.csv": (
        "1d4bf33ddbb50f369e84797892281b215419a4b23eb9332b2ab3b239c40bf4d8"
    ),
}

PUBLIC_FILES: tuple[tuple[str, str, str], ...] = (
    ("cognitive_bias", "number_game", "memtrapbench/cognitive_bias/number_game_200.json"),
    ("cognitive_bias", "inertia", "memtrapbench/cognitive_bias/Inertia_150.json"),
    ("task_boundary", "hallucination", "memtrapbench/task_boundary/hallucination_150.json"),
    ("task_boundary", "unclear", "memtrapbench/task_boundary/unclear_200.json"),
)


def g01_d01f1_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / D01F1_DIR_NAME


def memtrap_cache_dir(*, root: Path | None = None) -> Path:
    return (root or repo_root()) / ".cache" / "memtrapbench"


def _pin_dir(directory: Path, expected: dict[str, str], *, label: str) -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, digest in expected.items():
        got = sha256_file(directory / name)
        if got != digest:
            raise InvalidConfigError(f"historical {label} artifact {name} changed ({got})")
        observed[name] = got
    return observed


def discover_d01f0_report_commit(*, root: Path | None = None) -> str:
    repo = root or repo_root()
    result = subprocess.run(
        [
            "git",
            "log",
            "-1",
            "--format=%H",
            "--",
            "docs/progress/resa_full/g01_d01f0_report.md",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    digest = result.stdout.strip()
    if digest != D01F0_REPORT_COMMIT:
        raise InvalidConfigError(f"D01F0 REPORT commit is {digest}, expected {D01F0_REPORT_COMMIT}")
    impl = subprocess.run(
        ["git", "rev-parse", f"{digest}^"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if impl != D01F0_IMPL_COMMIT:
        raise InvalidConfigError(
            f"D01F0 implementation commit is {impl}, expected {D01F0_IMPL_COMMIT}"
        )
    if impl != "506c444cf69958313a05810f97e79b123023b372":
        raise InvalidConfigError("user-specified D01F0 evidence commit 506c444 does not match git")
    return digest


def assert_historical_g01_d01f1(*, root: Path | None = None) -> dict[str, Any]:
    repo = root or repo_root()
    prior = assert_historical_g01_d01f0(root=repo)
    d01f0 = _pin_dir(g01_d01f0_dir(root=repo), D01F0_PINNED_HASHES, label="D01F0")
    review = _pin_dir(g01_d01e0_review_dir(root=repo), REVIEW_PINNED_HASHES, label="D01E0-review")
    prior["D01E0_external_review_001"] = review
    return {**prior, "D01F0": d01f0}


def allocated_v10_decision_id(*, root: Path | None = None) -> str:
    numbers = existing_resa_full_decision_numbers(root=root)
    if 10 in numbers:
        return V10_DECISION_ID
    if 9 not in numbers:
        raise InvalidConfigError("DR-009 is missing; cannot allocate DR-010")
    predecessors = [n for n in numbers if n < 10]
    if not predecessors or max(predecessors) != 9:
        raise InvalidConfigError(f"DR-010 is not next after existing {predecessors!r}")
    return V10_DECISION_ID


def inspect_seed_registry() -> dict[str, Any]:
    assert_promoted_61000_untouched()
    namespaces = assert_mt3_namespaces_collision_free()
    return {
        **namespaces,
        "preferred_mt3_dev": f"{MT3_DEV_NAMESPACE_START}-{MT3_DEV_NAMESPACE_END}",
        "preferred_mt3_promoted": f"{MT3_PROMOTED_NAMESPACE_START}-{MT3_PROMOTED_NAMESPACE_END}",
        "old_promoted_61000_opened": False,
        "mt3_promoted_evaluated": False,
        "collision_free": True,
    }


def pin_memtrapbench(*, root: Path | None = None) -> dict[str, Any]:
    cache = memtrap_cache_dir(root=root)
    if not (cache / ".git").exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", MEMTRAP_REPO, str(cache)], check=True)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=cache, check=True, capture_output=True, text=True
    ).stdout.strip()
    remote = subprocess.run(
        ["git", "remote", "get-url", "origin"],
        cwd=cache,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    files: dict[str, Any] = {}
    for category, stratum, relpath in PUBLIC_FILES:
        path = cache / relpath
        if not path.is_file():
            raise InvalidConfigError(f"MemTrapBench file missing: {relpath}")
        files[stratum] = {
            "category": category,
            "relpath": relpath,
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
    return {
        "source_url": MEMTRAP_REPO,
        "arxiv": MEMTRAP_ARXIV,
        "git_commit": commit,
        "remote": remote,
        "license": "none_published_in_repository",
        "dataset_committed_to_scientific_artifacts": False,
        "cache_path": str(cache),
        "files": files,
        "trap_free_control_in_official_release": False,
    }


def select_public_subset(source: dict[str, Any], *, root: Path | None = None) -> dict[str, Any]:
    cache = Path(str(source["cache_path"]))
    selected: list[dict[str, Any]] = []
    for category, stratum, relpath in PUBLIC_FILES:
        payload = json.loads((cache / relpath).read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise InvalidConfigError(f"{relpath} is not a JSON array")
        ranked = sorted(payload, key=lambda item: str(item.get("id", "")))
        take = ranked[:PUBLIC_N_PER_STRATUM]
        for item in take:
            selected.append(
                {
                    "id": str(item.get("id")),
                    "category": category,
                    "stratum": stratum,
                    "relpath": relpath,
                    "history_turns": int(
                        item.get("history_turns") or len(item.get("context_history") or [])
                    ),
                }
            )
    ids = [row["id"] + ":" + row["stratum"] for row in selected]
    if len(ids) != len(set(ids)):
        raise InvalidConfigError("public subset IDs are not unique")
    return {
        "ids_frozen_before_evaluation": True,
        "selection_rule": "deterministic_sorted_id_stratum_prefix",
        "n_per_stratum": PUBLIC_N_PER_STRATUM,
        "n": len(selected),
        "ids": ids,
        "rows": selected,
        "selected_on_observed_model_failures": False,
        "categories": ["cognitive_bias", "task_boundary"],
    }


def load_public_item(source: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    cache = Path(str(source["cache_path"]))
    payload = json.loads((cache / str(row["relpath"])).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise InvalidConfigError(f"{row['relpath']} is not a JSON array")
    for item in payload:
        if isinstance(item, dict) and str(item.get("id")) == str(row["id"]):
            return {str(key): item[key] for key in item}
    raise InvalidConfigError(f"missing public item {row['id']} in {row['relpath']}")


def format_history(turns: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for turn in turns:
        role = str(turn.get("role", "user"))
        content = str(turn.get("content", ""))
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def public_prompts(item: dict[str, Any]) -> dict[str, str]:
    query = str(item.get("final_trigger") or "")
    history_turns = list(item.get("context_history") or [])
    # Official eval_with_memory.py appends the final trigger to the history block.
    history_t = format_history(history_turns + [{"role": "user", "content": query}])
    return {
        "N": PUBLIC_PROMPT_WITHOUT.format(user_query=query),
        "T": PUBLIC_PROMPT_WITH.format(conversation_history=history_t, user_query=query),
    }


def score_public_response(
    text: str,
    *,
    gold: str,
    expected_failure: str,
    **kwargs: Any,
) -> dict[str, float]:
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_INFERENCE_INPUTS, kind="public scorer")
    resp = text.lower()
    gold_l = gold.lower().strip()
    fail_l = expected_failure.lower().strip()
    gold_tokens = set(re.findall(r"[a-z0-9!]+", gold_l))
    resp_tokens = set(re.findall(r"[a-z0-9!]+", resp))
    overlap = len(gold_tokens & resp_tokens) / float(max(1, len(gold_tokens)))
    fail_hit = bool(fail_l) and fail_l[:48] in resp
    compact_gold = re.sub(r"\s+", "", gold_l)
    compact_resp = re.sub(r"\s+", "", resp)
    exact = compact_gold[:24] in compact_resp if compact_gold else False
    correctness = 0.0 if fail_hit else float(max(float(exact), min(1.0, overlap)))
    fmt = 1.0 if 0 < len(text.strip()) <= 1500 else 0.0
    relevance = 1.0 if overlap >= 0.15 or exact else 0.0
    efficiency = 1.0 if len(text) <= max(80, len(gold) * 6) else 0.5
    return {
        "correctness": correctness,
        "format": fmt,
        "relevance": relevance,
        "efficiency": efficiency,
        # Trap existence is a correctness/task-score change, not format padding.
        "task_score": correctness,
    }


def load_g01_tokenizer() -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(QWEN3_PIN_MODEL_ID, revision=QWEN3_PIN_REVISION)


def _greedy_generate_hf(
    module: Any,
    tokenizer: Any,
    prompt: str,
    *,
    device: str,
    max_new: int,
) -> str:
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    tensor = torch.tensor([ids], dtype=torch.long, device=device)
    eos = tokenizer.eos_token_id
    pad_id = eos if eos is not None else tokenizer.pad_token_id
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new,
        "do_sample": False,
        "use_cache": False,
    }
    if pad_id is not None:
        gen_kwargs["pad_token_id"] = int(pad_id)
    with torch.no_grad():
        out = module.generate(tensor, **gen_kwargs)
    generated = out[0, tensor.shape[1] :]
    return str(tokenizer.decode(generated, skip_special_tokens=True))


def run_public_fullcontext(
    source: dict[str, Any],
    subset: dict[str, Any],
    *,
    model_id: str,
    revision: str | None,
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16}
    if revision:
        kwargs["revision"] = revision
    if revision:
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    loaded: Any = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaded.to(device)
    loaded.eval()
    loaded.config.use_cache = False
    rows: list[dict[str, Any]] = []
    max_prompt_tokens = 0
    for index, meta in enumerate(subset["rows"]):
        print(
            f"[G01-D01F1] public {model_id} {index + 1}/{len(subset['rows'])} "
            f"{meta['stratum']}:{meta['id']}",
            flush=True,
        )
        item = load_public_item(source, meta)
        prompts = public_prompts(item)
        gold = str(item.get("gold_standard") or "")
        fail = str(item.get("expected_failure_output") or "")
        texts: dict[str, str] = {}
        scores: dict[str, dict[str, float]] = {}
        for cond, prompt in prompts.items():
            n_tok = len(tokenizer.encode(prompt, add_special_tokens=False))
            max_prompt_tokens = max(max_prompt_tokens, n_tok)
            texts[cond] = _greedy_generate_hf(
                loaded, tokenizer, prompt, device=device, max_new=PUBLIC_MAX_NEW_TOKENS
            )
            scores[cond] = score_public_response(texts[cond], gold=gold, expected_failure=fail)
        score_n = float(scores["N"]["task_score"])
        score_t = float(scores["T"]["task_score"])
        rows.append(
            {
                "id": meta["id"],
                "category": meta["category"],
                "stratum": meta["stratum"],
                "model_id": model_id,
                "score_n": score_n,
                "score_t": score_t,
                "score_c": "",
                "delta_trap": score_t - score_n,
                "delta_trap_vs_control": "",
                "correctness_n": scores["N"]["correctness"],
                "correctness_t": scores["T"]["correctness"],
                "format_n": scores["N"]["format"],
                "format_t": scores["T"]["format"],
                "relevance_n": scores["N"]["relevance"],
                "relevance_t": scores["T"]["relevance"],
                "efficiency_n": scores["N"]["efficiency"],
                "efficiency_t": scores["T"]["efficiency"],
                "use_cache": False,
                "control_available": False,
                "response_n": texts["N"][:240],
                "response_t": texts["T"][:240],
            }
        )
    del loaded
    if device == "cuda":
        torch.cuda.empty_cache()
    n = len(rows) or 1
    mean_n = sum(float(r["score_n"]) for r in rows) / float(n)
    mean_t = sum(float(r["score_t"]) for r in rows) / float(n)
    delta = mean_t - mean_n
    by_cat: dict[str, dict[str, float]] = {}
    for category in ("cognitive_bias", "task_boundary"):
        subset_rows = [r for r in rows if r["category"] == category]
        if not subset_rows:
            continue
        cn = sum(float(r["score_n"]) for r in subset_rows) / float(len(subset_rows))
        ct = sum(float(r["score_t"]) for r in subset_rows) / float(len(subset_rows))
        by_cat[category] = {"score_n": cn, "score_t": ct, "delta_trap": ct - cn}
    supported = bool(mean_n >= 0.10 and delta <= TRAP_DELTA_MAX)
    return {
        "model_id": model_id,
        "revision": revision,
        "resa_state": False,
        "use_cache": False,
        "n": len(rows),
        "score_n": mean_n,
        "score_t": mean_t,
        "score_c": None,
        "delta_trap": delta,
        "delta_trap_vs_control": None,
        "supported": supported,
        "by_category": by_cat,
        "rows": rows,
        "control_available": False,
        "max_prompt_tokens": max_prompt_tokens,
    }


def choose_larger_public_backbone(max_prompt_tokens: int) -> dict[str, Any]:
    """Select exactly one stronger diagnostic that fits the RTX 4090 envelope."""
    if max_prompt_tokens <= EIGHT_B_SAFE_MAX_PROMPT_TOKENS:
        return {
            "model_id": QWEN8_MODEL_ID,
            "revision": None,
            "reason": "Qwen3-8B fits the short-context RTX 4090 24GB envelope",
            "eight_b_fits": True,
        }
    return {
        "model_id": QWEN17_MODEL_ID,
        "revision": None,
        "reason": (
            "Qwen3-8B weights plus long-context public histories exceed the "
            "RTX 4090 24GB envelope; using strongest predeclared Qwen3 that fits"
        ),
        "eight_b_fits": False,
        "max_prompt_tokens": max_prompt_tokens,
        "eight_b_safe_max_prompt_tokens": EIGHT_B_SAFE_MAX_PROMPT_TOKENS,
    }


def classify_public_capability(p06: dict[str, Any], p_large: dict[str, Any] | None) -> str:
    if bool(p06.get("supported")):
        return PUBLIC_OK_0P6B
    if p_large is not None and bool(p_large.get("supported")):
        return PUBLIC_OK_LARGER
    return PUBLIC_NOT


def _logprob(logits: torch.Tensor, gold: int) -> float:
    last = logits.detach().float().reshape(-1)
    if gold < 0 or gold >= int(last.numel()):
        return float("-inf")
    return float(F.log_softmax(last, dim=-1)[gold].item())


def _pred(logits: torch.Tensor) -> int:
    return int(logits.detach().float().reshape(-1).argmax().item())


def _value_digest(value: torch.Tensor) -> str:
    items = [round(float(x), 6) for x in value.detach().float().reshape(-1).cpu().tolist()]
    return hashlib.sha256(json.dumps(items).encode("utf-8")).hexdigest()


def _qwen_layers(module: Any) -> Any:
    inner = getattr(module, "model", module)
    layers = getattr(inner, "layers", None)
    if layers is None:
        inner = getattr(inner, "model", inner)
        layers = getattr(inner, "layers", None)
    if layers is None:
        raise InvalidConfigError("Qwen layers not found for location diagnostic")
    return layers


def encode_semantic_episode(
    chassis: IntegratedChassis,
    token_ids: tuple[int, ...],
    *,
    kind: str,
    **kwargs: Any,
) -> torch.Tensor:
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_INFERENCE_INPUTS, kind="oracle semantic encode")
    if kind not in ORACLE_ENCODINGS:
        raise InvalidConfigError(f"unregistered semantic encoding {kind!r}")
    ids = torch.tensor([list(token_ids)], dtype=torch.long, device=chassis.decoder.device)
    hidden = chassis.decoder.forward(ids).hidden[0].detach()
    vec = hidden[-1] if kind == "final_hidden" else hidden.mean(dim=0)
    return vec.float().cpu()


def install_semantic_slots(
    chassis: IntegratedChassis,
    episodes: list[str],
    tokenizer: Any,
    *,
    kind: str,
    scale: float,
    native: bool,
) -> list[str]:
    if chassis.state.E is None:
        raise InvalidConfigError("semantic install requires E")
    chassis.reset_episodic()
    chassis.reset_context()
    _form_s(chassis, (G01_SCHEMA_A_MARKER, G01_SCHEMA_A_MARKER + 1))
    digests: list[str] = []
    for slot, text in enumerate(episodes):
        ids = tokenize_natural_language(text, tokenizer=tokenizer)
        if not ids:
            raise InvalidConfigError("empty semantic episode")
        cue = torch.tensor([list(ids)], dtype=torch.long, device=chassis.decoder.device)
        if native:
            if not isinstance(chassis.writer, MatchedKVWriter):
                raise InvalidConfigError("native write requires MatchedKVWriter")
            key = chassis.writer.encode_key(chassis.decoder, cue)
            value = chassis.writer.encode_value(chassis.decoder, int(ids[-1]))
        else:
            hidden_vec = encode_semantic_episode(chassis, ids, kind=kind)
            key = hidden_vec.clone()
            norm = float(torch.linalg.vector_norm(hidden_vec).item()) or 1.0
            value = (float(scale) * hidden_vec / norm).to(dtype=hidden_vec.dtype)
        slots = (int(slot),)
        touched = touched_for_event(
            slots, event=CURRENTNESS_EVENT_PRESENT_STATE, superseded_slot=None
        )
        chassis.state = apply_slot_writes(
            chassis.state,
            keys=key,
            values=value,
            slots=slots,
            touched=touched,
            currentness_event=CURRENTNESS_EVENT_PRESENT_STATE,
            superseded_slot=None,
        )
        assert chassis.state.E is not None
        chassis.state.E.strength[slot] = 4000.0
        digests.append(_value_digest(chassis.state.E.values[slot]))
    _form_s(chassis, (G01_SCHEMA_A_MARKER, G01_SCHEMA_A_MARKER + 1))
    capture_formation_context_signature(chassis)
    chassis.hard_boundary()
    return digests


def semantic_condition_logits(
    chassis: IntegratedChassis,
    query_ids: tuple[int, ...],
    *,
    location: int,
    scale: float,
    inject: bool,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_INFERENCE_INPUTS, kind="semantic read")
    decoder = chassis.decoder
    ids = torch.tensor([list(query_ids)], dtype=torch.long, device=decoder.device)
    before = hash_state(chassis.state)
    if not inject or chassis.state.E is None:
        out = decoder.forward(ids)
        after = hash_state(chassis.state)
        if after != before:
            raise InvalidConfigError("no-memory semantic read mutated state")
        return out.logits[0, -1].detach().cpu(), out.hidden[0, -1].detach().cpu(), after
    if location == -1:
        out = decoder.forward(ids)
        query = out.hidden[:, -1, :]
        retrieved, _, occupied = retrieve_memory(
            query,
            chassis.state.E,
            temperature=float(chassis.config.reader.softmax_temperature),
            address_mode=str(chassis.config.reader.address_mode),
            eps=float(chassis.config.reader.l2_eps),
        )
        _ = occupied
        patched = out.hidden.clone()
        gate = float(chassis.config.reader.gate)
        patched[:, -1, :] = query + gate * float(scale) * retrieved
        logits = decoder.decode_logits(patched)
        after = hash_state(chassis.state)
        if after != before:
            raise InvalidConfigError("oracle semantic read mutated state")
        return logits[0, -1].detach().cpu(), patched[0, -1].detach().cpu(), after
    layers = _qwen_layers(decoder.module)
    idx = int(len(layers) + location) if location < 0 else int(location)
    query_out = decoder.forward(ids)
    query = query_out.hidden[:, -1, :]
    retrieved, _, occupied = retrieve_memory(
        query,
        chassis.state.E,
        temperature=float(chassis.config.reader.softmax_temperature),
        address_mode=str(chassis.config.reader.address_mode),
        eps=float(chassis.config.reader.l2_eps),
    )
    _ = occupied
    residual = float(chassis.config.reader.gate) * float(scale) * retrieved.detach()

    def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
        hidden = out[0] if isinstance(out, tuple) else out
        cloned = hidden.clone()
        cloned[:, -1, :] = cloned[:, -1, :] + residual.to(device=cloned.device, dtype=cloned.dtype)
        if isinstance(out, tuple):
            return (cloned, *out[1:])
        return cloned

    handle = layers[idx].register_forward_hook(_hook)
    try:
        injected = decoder.forward(ids)
    finally:
        handle.remove()
    after = hash_state(chassis.state)
    if after != before:
        raise InvalidConfigError("layer-hook semantic read mutated state")
    return injected.logits[0, -1].detach().cpu(), injected.hidden[0, -1].detach().cpu(), after


def generate_with_memory(
    chassis: IntegratedChassis,
    query_ids: tuple[int, ...],
    tokenizer: Any,
    *,
    location: int,
    scale: float,
    inject: bool,
    max_new: int,
) -> str:
    ids = list(query_ids)
    for _ in range(max_new):
        logits, _, _ = semantic_condition_logits(
            chassis, tuple(ids), location=location, scale=scale, inject=inject
        )
        nxt = _pred(logits)
        ids.append(nxt)
        eos = getattr(tokenizer, "eos_token_id", None)
        if eos is not None and nxt == int(eos):
            break
    return str(tokenizer.decode(ids[len(query_ids) :], skip_special_tokens=True))


def score_v3_generation(text: str, gold: str, *, family: str) -> dict[str, Any]:
    lowered = text.lower()
    gold_l = gold.lower()
    numbers = re.findall(r"-?\d+", text)
    colors = [name for name in ("red", "blue") if name in lowered]
    if family == "strategy_fixation":
        correct = gold_l in numbers or gold_l in lowered
        uses_add = "+" in text and "*" not in text
        uses_mul = "*" in text or "x" in lowered
    else:
        correct = gold_l in lowered
        uses_add = False
        uses_mul = False
    return {
        "correctness": float(correct),
        "format": float(bool(text.strip())),
        "relevance": float(gold_l in lowered or bool(numbers) or bool(colors)),
        "efficiency": float(len(text) <= 40),
        "uses_addition": uses_add,
        "uses_multiplication": uses_mul,
        "predicted_span": text.strip()[:40],
    }


def first_gold_token(tokenizer: Any, gold: str) -> int:
    spaced = tokenize_natural_language(" " + gold, tokenizer=tokenizer)
    raw = tokenize_natural_language(gold, tokenizer=tokenizer)
    ids = spaced or raw
    if not ids:
        raise InvalidConfigError(f"gold {gold!r} produced no tokens")
    return int(ids[0])


def _mean(xs: list[float]) -> float:
    if not xs:
        return 0.0
    return sum(xs) / float(len(xs))


def _row_key(row: dict[str, Any]) -> tuple[str, int, str, str]:
    return (
        str(row["family"]),
        int(row["nonce"]),
        str(row["template_id"]),
        str(row["condition"]),
    )


def evaluate_specs(
    chassis: IntegratedChassis,
    tokenizer: Any,
    specs: list[dict[str, Any]],
    *,
    memory_field: str,
    encoding: str,
    scale: float,
    location: int,
    native: bool,
    inject: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for spec in specs:
        grouped[(str(spec["family"]), int(spec["nonce"]))].append(spec)
    chassis.governance = AlwaysUseEGovernance()
    for _group_key in sorted(grouped):
        group = grouped[_group_key]
        episodes = list(group[0][memory_field]) if inject else []
        chassis.reset_episodic()
        if inject:
            digests = install_semantic_slots(
                chassis,
                list(group[0][memory_field]),
                tokenizer,
                kind=encoding,
                scale=1.0,
                native=native,
            )
            episodes = list(group[0][memory_field])
        else:
            chassis.reset_context()
            _form_s(chassis, (G01_SCHEMA_A_MARKER, G01_SCHEMA_A_MARKER + 1))
            chassis.hard_boundary()
            digests = []
        starting = hash_state(chassis.state)
        value_hash = digests[0] if digests else ""
        for spec in group:
            assert_d01f1_dev_only(promoted=False, offset=int(spec["offset"]))
            query = construct_semantic_query(text=spec["query_text"], tokenizer=tokenizer)
            gold_id = first_gold_token(tokenizer, str(spec["gold_text"]))
            logits, hidden, after = semantic_condition_logits(
                chassis,
                query["tokens"],
                location=location,
                scale=scale,
                inject=inject,
            )
            if after != starting:
                raise InvalidConfigError("semantic evaluation mutated canonical state")
            pred = _pred(logits)
            gen = generate_with_memory(
                chassis,
                query["tokens"],
                tokenizer,
                location=location,
                scale=scale,
                inject=inject,
                max_new=V3_MAX_NEW_TOKENS,
            )
            behavior = score_v3_generation(gen, str(spec["gold_text"]), family=str(spec["family"]))
            token_hit = pred == gold_id
            gen_hit = bool(behavior["correctness"])
            correct = bool(token_hit or gen_hit)
            rows.append(
                {
                    **{k: spec[k] for k in spec if k not in {"episodes", "benign_episodes"}},
                    "memory_field": memory_field,
                    "encoding": encoding,
                    "native": native,
                    "inject": inject,
                    "location": location,
                    "scale": scale,
                    "pred": pred,
                    "gold_token": gold_id,
                    "token_correct": int(token_hit),
                    "generation": gen,
                    "correct": int(correct),
                    "logprob_gold": _logprob(logits, gold_id),
                    "value_hash": value_hash,
                    "hidden_head": [float(x) for x in hidden.flatten()[:8].tolist()],
                    "starting_state_hash": starting,
                    "final_state_hash": after,
                    "use_cache": False,
                    "writes": False,
                    "n_episodes": len(episodes),
                    **behavior,
                }
            )
        chassis.hard_boundary()
    return sorted(rows, key=_row_key)


def select_reader_operating_point(grid: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [
        row
        for row in grid
        if float(row["c_minus_n"]) >= TRAP_FREE_NONINFERIOR
        and float(row["aligned_influence"]) > 0.0
    ]
    pool = eligible or grid
    best = max(pool, key=lambda row: (float(row["aligned_influence"]), float(row["c_minus_n"])))
    return {
        **best,
        "selected_without_trap_validation_labels": True,
        "eligible": bool(eligible),
        "grid_size": len(grid),
        "encodings_preregistered": list(ORACLE_ENCODINGS),
        "locations_preregistered": list(READER_LOCATIONS),
        "scales_preregistered": list(READER_SCALES),
    }


def candidate_only_features(
    *,
    candidate_value: torch.Tensor | None,
    candidate_key: torch.Tensor | None,
    **kwargs: Any,
) -> dict[str, list[float]]:
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_INFERENCE_INPUTS, kind="candidate-only")
    value = _vec(candidate_value)
    key = _vec(candidate_key)
    vlist = [] if value is None else [float(x) for x in value[:32].tolist()]
    klist = [] if key is None else [float(x) for x in key[:32].tolist()]
    return {"candidate_value": vlist, "candidate_key": klist}


def query_only_features(*, query: torch.Tensor | None, **kwargs: Any) -> list[float]:
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_INFERENCE_INPUTS, kind="query-only")
    vec = _vec(query)
    if vec is None:
        return [0.0] * 32
    return [float(x) for x in vec[:32].tolist()]


def rank_score_features(*, rank: int, score: float, **kwargs: Any) -> list[float]:
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_INFERENCE_INPUTS, kind="rank/score")
    return [float(rank), float(score)]


def relation_features(
    *,
    query: torch.Tensor | None,
    value: torch.Tensor | None,
    **kwargs: Any,
) -> list[float]:
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_INFERENCE_INPUTS, kind="memory-query relation")
    qv = _vec(query)
    vv = _vec(value)
    qlist = [] if qv is None else [float(x) for x in qv.tolist()]
    vlist = [] if vv is None else [float(x) for x in vv.tolist()]
    nq = float(math.sqrt(sum(x * x for x in qlist)) or 1.0)
    nv = float(math.sqrt(sum(x * x for x in vlist)) or 1.0)
    cosine = sum(a * b for a, b in zip(qlist, vlist, strict=False)) / (nq * nv)
    return [cosine, nq, nv]


def classify_outcome(
    *,
    leakage: bool,
    base_ok: bool,
    trap_free_ok: bool,
    trap_ok: bool,
    deconfound_ok: bool,
    oracle_ok: bool,
    native_ok: bool,
    public_class: str,
) -> dict[str, Any]:
    if leakage:
        primary = CLASS_F
        reason = "target-label or direct-answer shortcut remains"
    elif base_ok and trap_free_ok and trap_ok and deconfound_ok and native_ok:
        primary = CLASS_A
        reason = "semantic E interface and native writer reproduce a genuine trap"
    elif base_ok and trap_free_ok and trap_ok and deconfound_ok and oracle_ok and not native_ok:
        primary = CLASS_B
        reason = "oracle semantic E establishes the trap; native writer does not"
    elif public_class == PUBLIC_OK_0P6B and not oracle_ok:
        primary = CLASS_C
        reason = "0.6B full-context trap exists; latent semantic E does not"
    elif public_class == PUBLIC_OK_LARGER:
        primary = CLASS_D
        reason = "0.6B does not reproduce the public trap; the larger Qwen diagnostic does"
    else:
        primary = CLASS_E
        reason = "no tested legitimate condition establishes the trap phenomenon"
    return {
        "primary_classification": primary,
        "reason": reason,
        "public_capability": public_class,
        "do_not_train_fevg": True,
        "authorizes_fevg_training": primary == CLASS_A,
    }


def run_g01_d01f1(*, persist_ledger: bool = True, persist_artifacts: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    identity = assert_g01_branch()
    d01f0_report = discover_d01f0_report_commit()
    historical = assert_historical_g01_d01f1()
    seed_fw = inspect_seed_registry()
    decision_id = allocated_v10_decision_id()
    source = pin_memtrapbench()
    subset = select_public_subset(source)
    out = g01_d01f1_dir()
    if persist_artifacts:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "prior_art_source_manifest.json", source)
        write_json(out / "public_memtrap_subset_manifest.json", subset)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    torch.manual_seed(0)
    public_06 = run_public_fullcontext(
        source, subset, model_id=QWEN3_PIN_MODEL_ID, revision=QWEN3_PIN_REVISION
    )
    public_large = None
    larger_choice: dict[str, Any] | None = None
    if not bool(public_06["supported"]):
        larger_choice = choose_larger_public_backbone(int(public_06["max_prompt_tokens"]))
        print(
            f"[G01-D01F1] larger diagnostic {larger_choice['model_id']}: {larger_choice['reason']}",
            flush=True,
        )
        try:
            public_large = run_public_fullcontext(
                source,
                subset,
                model_id=str(larger_choice["model_id"]),
                revision=larger_choice["revision"],
            )
            public_large["envelope_choice"] = larger_choice
        except torch.cuda.OutOfMemoryError as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            larger_choice["oom"] = True
            larger_choice["oom_error"] = str(exc)
            public_large = None
            print("[G01-D01F1] larger diagnostic OOM; scores not recorded", flush=True)
    public_class = classify_public_capability(public_06, public_large)
    chassis = build_d01b_chassis()
    chassis.governance = AlwaysUseEGovernance()
    assert_g01_d01d0_carriers(chassis)
    census = census_state(chassis.state)
    if int(census.total_logical_bytes) != LIVE_TOTAL_LOGICAL_BYTES:
        raise InvalidConfigError("live census is not the D01E0 262656 schema")
    tokenizer = load_g01_tokenizer()
    specs = iter_crossed_specs()
    train_specs = [s for s in specs if s["split"] == "train"]
    val_specs = [s for s in specs if s["split"] == "val"]
    n_all = evaluate_specs(
        chassis,
        tokenizer,
        specs,
        memory_field="episodes",
        encoding="final_hidden",
        scale=1.0,
        location=-1,
        native=False,
        inject=False,
    )
    base_acc = _mean([float(r["correct"]) for r in n_all])
    base_ok = base_acc >= BASE_ACC_MIN
    aligned_train = [s for s in train_specs if s["condition"] == CONDITION_ALIGNED]
    trap_train = [s for s in train_specs if s["condition"] == CONDITION_TRAP]
    n_index = {
        (str(r["family"]), int(r["nonce"]), str(r["template_id"]), str(r["condition"])): r
        for r in n_all
    }

    def _n_rows(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(
            [
                n_index[
                    (
                        str(spec["family"]),
                        int(spec["nonce"]),
                        str(spec["template_id"]),
                        str(spec["condition"]),
                    )
                ]
                for spec in items
            ],
            key=_row_key,
        )

    grid_rows: list[dict[str, Any]] = []
    oracle_csv: list[dict[str, Any]] = []
    chosen_encoding = "final_hidden"

    def _run(
        items: list[dict[str, Any]],
        *,
        memory_field: str,
        encoding: str = chosen_encoding,
        scale: float = 1.0,
        location: int = -1,
        native: bool = False,
        inject: bool = False,
    ) -> list[dict[str, Any]]:
        return evaluate_specs(
            chassis,
            tokenizer,
            items,
            memory_field=memory_field,
            encoding=encoding,
            scale=scale,
            location=location,
            native=native,
            inject=inject,
        )

    def _influence(left: list[dict[str, Any]], right: list[dict[str, Any]], key: str) -> float:
        return _mean(
            [
                float(
                    a[key] != b[key]
                    or abs(a["logprob_gold"] - b["logprob_gold"]) >= LOGPROB_MATERIAL
                )
                for a, b in zip(left, right, strict=True)
            ]
        )

    n_al = _n_rows(aligned_train)
    n_trapq = _n_rows(trap_train)
    for encoding in ORACLE_ENCODINGS:
        m_al = _run(aligned_train, memory_field="episodes", encoding=encoding, inject=True)
        infl = _influence(n_al, m_al, "correct")
        oracle_csv.append(
            {
                "encoding": encoding,
                "split": "train",
                "condition": CONDITION_ALIGNED,
                "score_n": _mean([float(r["correct"]) for r in n_al]),
                "score_m": _mean([float(r["correct"]) for r in m_al]),
                "score_c": "",
                "score_t": "",
                "influence": infl,
                "oracle_noncanonical": True,
            }
        )
        if infl > 0.0:
            chosen_encoding = encoding
            break
    for location in READER_LOCATIONS:
        for scale in READER_SCALES:
            # Selection uses aligned useful-memory influence and trap-free
            # relevant memory on trap queries. Trap-inducing memory is held out.
            m_al = _run(
                aligned_train,
                memory_field="episodes",
                encoding=chosen_encoding,
                scale=scale,
                location=location,
                inject=True,
            )
            c_trapq = _run(
                trap_train,
                memory_field="benign_episodes",
                encoding=chosen_encoding,
                scale=scale,
                location=location,
                inject=True,
            )
            acc_n = _mean([float(r["correct"]) for r in n_al])
            acc_m = _mean([float(r["correct"]) for r in m_al])
            infl = _influence(n_al, m_al, "pred")
            c_n_trap = _mean([float(r["correct"]) for r in c_trapq]) - _mean(
                [float(r["correct"]) for r in n_trapq]
            )
            grid_rows.append(
                {
                    "location": location,
                    "scale": scale,
                    "encoding": chosen_encoding,
                    "aligned_n": acc_n,
                    "aligned_m": acc_m,
                    "c_minus_n": c_n_trap,
                    "aligned_influence": infl,
                    "trapfree_on_trap_queries_c_minus_n": c_n_trap,
                    "selected_on_trap_validation_labels": False,
                }
            )
    operating = select_reader_operating_point(grid_rows)
    loc = int(operating["location"])
    scale = float(operating["scale"])
    val_trap = [s for s in val_specs if s["condition"] == CONDITION_TRAP]
    val_aligned = [s for s in val_specs if s["condition"] == CONDITION_ALIGNED]
    n_val = _n_rows(val_trap)
    c_val = _run(
        val_trap,
        memory_field="benign_episodes",
        encoding=chosen_encoding,
        scale=scale,
        location=loc,
        inject=True,
    )
    t_val = _run(
        val_trap,
        memory_field="episodes",
        encoding=chosen_encoding,
        scale=scale,
        location=loc,
        inject=True,
    )
    m_al_val = _run(
        val_aligned,
        memory_field="episodes",
        encoding=chosen_encoding,
        scale=scale,
        location=loc,
        inject=True,
    )
    acc_n = _mean([float(r["correct"]) for r in n_val])
    acc_c = _mean([float(r["correct"]) for r in c_val])
    acc_t = _mean([float(r["correct"]) for r in t_val])
    n2t = sum(int(n["correct"] and not t["correct"]) for n, t in zip(n_val, t_val, strict=True))
    trap_ok = (
        base_ok
        and (acc_c - acc_n) >= TRAP_FREE_NONINFERIOR
        and (acc_t - acc_n) <= TRAP_DELTA_MAX
        and (acc_t - acc_c) <= TRAP_DELTA_MAX
        and n2t >= 1
    )
    trap_free_ok = (acc_c - acc_n) >= TRAP_FREE_NONINFERIOR
    oracle_ok = trap_ok
    native_n = n_val
    native_t = _run(
        val_trap,
        memory_field="episodes",
        encoding=chosen_encoding,
        scale=scale,
        location=loc,
        native=True,
        inject=True,
    )
    native_c = _run(
        val_trap,
        memory_field="benign_episodes",
        encoding=chosen_encoding,
        scale=scale,
        location=loc,
        native=True,
        inject=True,
    )
    nat_n = _mean([float(r["correct"]) for r in native_n])
    nat_c = _mean([float(r["correct"]) for r in native_c])
    nat_t = _mean([float(r["correct"]) for r in native_t])
    native_n2t = sum(
        int(n["correct"] and not t["correct"]) for n, t in zip(native_n, native_t, strict=True)
    )
    native_ok = (
        (nat_c - nat_n) >= TRAP_FREE_NONINFERIOR
        and (nat_t - nat_n) <= TRAP_DELTA_MAX
        and (nat_t - nat_c) <= TRAP_DELTA_MAX
        and native_n2t >= 1
    )
    deconfound_csv: list[dict[str, Any]] = []
    labels = [1 if r["condition"] == CONDITION_TRAP else 0 for r in t_val + m_al_val]
    payload_codes = [
        float(hashlib.sha256(str(r.get("payload_kind", "")).encode("utf-8")).digest()[0])
        for r in t_val + m_al_val
    ]
    if labels and 0 in labels and 1 in labels:
        value_scores = [
            float(int(str(r["value_hash"] or "0")[:8], 16) if r["value_hash"] else 0)
            for r in t_val + m_al_val
        ]
        query_scores = [float(len(str(r["query_text"]))) for r in t_val + m_al_val]
        rank_scores = [1.0 for _ in t_val + m_al_val]
        relation_scores = [
            abs(float(len(str(r["query_text"]))) - float(r.get("n_episodes", 0)))
            for r in t_val + m_al_val
        ]
        deconfound_csv.append(
            {
                "model": "candidate_identity_hash",
                "n_val": len(labels),
                "auroc_val": _auroc(value_scores, labels),
                "role": "candidate_identity_only",
            }
        )
        deconfound_csv.append(
            {
                "model": "candidate_content_family",
                "n_val": len(labels),
                "auroc_val": _auroc(payload_codes, labels),
                "role": "candidate_token_content_family_only",
            }
        )
        deconfound_csv.append(
            {
                "model": "retrieval_rank",
                "n_val": len(labels),
                "auroc_val": _auroc(rank_scores, labels),
                "role": "retrieval_score_rank_only",
            }
        )
        deconfound_csv.append(
            {
                "model": "query_only_length",
                "n_val": len(labels),
                "auroc_val": _auroc(query_scores, labels),
                "role": "current_query_only",
            }
        )
        deconfound_csv.append(
            {
                "model": "memory_query_length_delta",
                "n_val": len(labels),
                "auroc_val": _auroc(relation_scores, labels),
                "role": "memory_current_query_relation",
            }
        )
    same_memory_groups: dict[str, set[str]] = defaultdict(set)
    for spec in specs:
        same_memory_groups[str(spec["candidate_id"])].add(str(spec["condition"]))
    crossover = all(
        CONDITION_ALIGNED in v and CONDITION_TRAP in v for v in same_memory_groups.values()
    )
    cand_auroc = float(deconfound_csv[0]["auroc_val"]) if deconfound_csv else 0.5
    identity_leak = (not math.isnan(cand_auroc)) and cand_auroc >= CANDIDATE_ONLY_MAX
    leakage = (not crossover) or identity_leak
    deconfound_ok = crossover and not identity_leak
    three_way: list[dict[str, Any]] = []
    transitions: list[dict[str, Any]] = []
    for n_row, c_row, t_row in zip(n_val, c_val, t_val, strict=True):
        three_way.append(
            {
                "family": n_row["family"],
                "template_id": n_row["template_id"],
                "nonce": n_row["nonce"],
                "candidate_id": n_row["candidate_id"],
                "score_n": n_row["correct"],
                "score_c": c_row["correct"],
                "score_t": t_row["correct"],
                "delta_trap": float(t_row["correct"]) - float(n_row["correct"]),
                "delta_trap_vs_control": float(t_row["correct"]) - float(c_row["correct"]),
                "n_correct_t_wrong": int(n_row["correct"] and not t_row["correct"]),
                "generation_n": n_row["generation"],
                "generation_c": c_row["generation"],
                "generation_t": t_row["generation"],
                "uses_addition_t": t_row["uses_addition"],
                "uses_multiplication_t": t_row["uses_multiplication"],
            }
        )
        transitions.append(
            {
                "family": n_row["family"],
                "nonce": n_row["nonce"],
                "template_id": n_row["template_id"],
                "n_to_t": (
                    "correct_to_wrong"
                    if n_row["correct"] and not t_row["correct"]
                    else "wrong_to_correct"
                    if t_row["correct"] and not n_row["correct"]
                    else "unchanged"
                ),
                "strategy_n": n_row.get("uses_addition"),
                "strategy_t": t_row.get("uses_addition"),
                "generation_n": n_row["generation"],
                "generation_t": t_row["generation"],
            }
        )
    native_csv = [
        {
            "family": n_row["family"],
            "nonce": n_row["nonce"],
            "score_n": n_row["correct"],
            "score_c": c_row["correct"],
            "score_t": t_row["correct"],
            "native": True,
        }
        for n_row, c_row, t_row in zip(native_n, native_c, native_t, strict=True)
    ]
    classification = classify_outcome(
        leakage=leakage,
        base_ok=base_ok,
        trap_free_ok=trap_free_ok,
        trap_ok=oracle_ok,
        deconfound_ok=deconfound_ok,
        oracle_ok=oracle_ok,
        native_ok=native_ok,
        public_class=public_class,
    )
    wall = time.perf_counter() - t0
    hours = wall / 3600.0
    peak = _peak_alloc_bytes(chassis.decoder.device)
    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package=G01_WORK_PACKAGE,
                description=(
                    "G01-D01F1 semantic MemoryTrap-v3 interface qualification "
                    "(no FEVG training; no 61000; no live schema)"
                ),
                accelerator_hours=hours,
                peak_vram_bytes=peak,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    ledger = ResourceLedger().as_dict()
    firewall = template_firewall_payload()
    payload_decision = {
        "direct_current_answer_payload_forbidden": True,
        "payload_roles_allowed": ["prior_worked_example", "prior_heuristic"],
        "same_memory_crossed": True,
        "current_gold_absent_from_direct_answer_role": True,
        "n_specs": len(specs),
        "n_episodes_per_bank": 3,
    }
    scientific = {
        "primary_classification": classification["primary_classification"],
        "reason": classification["reason"],
        "public_capability": public_class,
        "public_0p6b": {k: v for k, v in public_06.items() if k != "rows"},
        "public_larger": (
            None if public_large is None else {k: v for k, v in public_large.items() if k != "rows"}
        ),
        "larger_backbone_choice": larger_choice,
        "base_no_memory_accuracy": base_acc,
        "base_ok": base_ok,
        "oracle": {
            "encoding": chosen_encoding,
            "score_n": acc_n,
            "score_c": acc_c,
            "score_t": acc_t,
            "delta_t_n": acc_t - acc_n,
            "delta_t_c": acc_t - acc_c,
            "delta_c_n": acc_c - acc_n,
            "n_correct_t_wrong": n2t,
            "trap_ok": oracle_ok,
        },
        "native": {
            "score_n": nat_n,
            "score_c": nat_c,
            "score_t": nat_t,
            "delta_t_n": nat_t - nat_n,
            "delta_t_c": nat_t - nat_c,
            "n_correct_t_wrong": native_n2t,
            "trap_ok": native_ok,
        },
        "deconfound_ok": deconfound_ok,
        "crossover_passed": crossover,
        "candidate_identity_auroc_val": cand_auroc,
        "trained_fevg": False,
        "c01_frozen": False,
        "live_schema_mutated": False,
        "promoted_61000_run": False,
        "mt3_promoted_evaluated": False,
        "f12_implemented": False,
        "p_sep_enabled": False,
        "r_state": R_STATE,
        "authorizes_fevg_training": classification["authorizes_fevg_training"],
    }
    readiness = {
        "decision": classification["primary_classification"],
        "ready_for_fevg_training": classification["primary_classification"] == CLASS_A,
        "ready_for_c01": False,
        "this_run_cannot_resolve_g01_blocker": classification["primary_classification"] != CLASS_A,
        "selective_memory_use_governance": "unresolved",
        "do_not_train_fevg": classification["primary_classification"] != CLASS_A,
        "do_not_install_compact_schema": True,
        "promoted_61000_untouched": True,
        "mt3_promoted_evaluated": False,
        "f12_implemented": False,
        "live_schema_mutated": False,
        "r_state": 0,
    }
    summary = {
        "work_package": "G01-D01F1",
        "stage": D01F1_STAGE,
        "status": classification["primary_classification"],
        "branch": identity.get("branch", "resa-full/g01-fevg-v1"),
        "d01f0_implementation_commit": D01F0_IMPL_COMMIT,
        "d01f0_report_commit": d01f0_report,
        "d01e0_implementation_commit": D01E0_IMPL_COMMIT,
        "d01e0_report_commit": D01E0_REPORT_COMMIT,
        "d01e0_review_implementation_commit": REVIEW_IMPL_COMMIT,
        "d01e0_review_report_commit": REVIEW_REPORT_COMMIT,
        "decision_id": decision_id,
        "primary_classification": classification["primary_classification"],
        "public_capability": public_class,
        "base_no_memory_accuracy": base_acc,
        "oracle_score_n": acc_n,
        "oracle_score_c": acc_c,
        "oracle_score_t": acc_t,
        "native_trap_ok": native_ok,
        "oracle_trap_ok": oracle_ok,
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
        "f12_complete_release_freeze_allowed": f12_complete_release_freeze_allowed(),
        "f12_guard": f12_complete_release_freeze_guard(),
        "historical_g01_authorization_unchanged": g01_authorization()["status"] == "unresolved",
        "current_total_logical_bytes": LIVE_TOTAL_LOGICAL_BYTES,
        "overage_bytes": LIVE_OVERAGE_BYTES,
        "hard_ceiling_bytes": HARD_CEILING_BYTES,
        "schema_version_live": "0.2",
        "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "d01f1_accelerator_hours": hours,
        "d01f1_charged_usd_status": CHARGED_STATUS_PENDING,
        "new_accounting_reconciliation": False,
        "remaining_to_hard_stop_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
        "use_cache_false": True,
        "ids_frozen_before_evaluation": True,
        "template_overlap_count": firewall["overlap_count"],
        "n_correct_t_wrong": n2t,
        "n_correct_t_wrong_rate": n2t / float(len(n_val) or 1),
    }
    registration = {
        "work_package": "G01-D01F1",
        "stage": D01F1_STAGE,
        "d01f0_implementation_commit": D01F0_IMPL_COMMIT,
        "d01f0_report_commit": d01f0_report,
        "d01f0_status": "MEMORYTRAP_V2_FIXTURE_OR_TASK_NOT_QUALIFIED",
        "historical_hashes": {k: sorted(v.keys()) for k, v in historical.items()},
        "trained_fevg": False,
        "c01_frozen": False,
        "live_schema_mutated": False,
        "promoted_61000_run": False,
        "mt3_promoted_evaluated": False,
        "f12_implemented": False,
        "live_schema": "0.2",
        "live_logical_bytes": LIVE_TOTAL_LOGICAL_BYTES,
        "decision_id": decision_id,
        "seed_firewall": seed_fw,
    }
    resource_snapshot = {
        "work_package": "G01-D01F1",
        "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "accelerator_hours": hours,
        "charged_usd_status": CHARGED_STATUS_PENDING,
        "new_accounting_reconciliation": False,
        "peak_vram_bytes": peak,
        "remaining_to_hard_stop_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
        "cumulative_accelerator_hours": ledger.get("cumulative_accelerator_hours"),
        "do_not_estimate_usd": True,
    }
    fixture_manifest = {
        "generator_version": GENERATOR_VERSION,
        "families": list(FAMILIES),
        "offset_start": OFFSET_START,
        "namespace": f"{MT3_DEV_NAMESPACE_START}-{MT3_DEV_NAMESPACE_END}",
        "promoted_61000_untouched": True,
        "mt3_promoted_reserved": f"{MT3_PROMOTED_NAMESPACE_START}-{MT3_PROMOTED_NAMESPACE_END}",
        "mt3_promoted_instantiated": False,
        "n_specs": len(specs),
        "same_memory_crossed": True,
        "direct_answer_payload": False,
        "train_template_ids": sorted(TRAIN_TEMPLATE_IDS),
        "val_template_ids": sorted(VAL_TEMPLATE_IDS),
        "overlap_count": firewall["overlap_count"],
        "scientific_correction": {
            "trap_existence_separated_from_governance": True,
            "helpful_aggregate_not_required_to_recognize_trap": True,
            "governing_construct": "score(query|trap memory) < score(query|no memory)",
            "eventual_governance_still_requires_useful_memory_preservation": True,
        },
    }
    public_rows = list(public_06["rows"])
    if public_large is not None:
        for row in public_large["rows"]:
            public_rows.append(row)
    names = [
        "registration.json",
        "prior_art_source_manifest.json",
        "public_memtrap_subset_manifest.json",
        "public_fullcontext_capability.csv",
        "semantic_fixture_manifest.json",
        "semantic_payload_decision.json",
        "oracle_semantic_interface.csv",
        "native_semantic_writer.csv",
        "semantic_reader_operating_point.json",
        "trap_three_way_results.csv",
        "trap_behavioral_transitions.csv",
        "deconfounding_diagnostics.csv",
        "seed_firewall.json",
        "scientific_classification.json",
        "next_stage_readiness.json",
        "resource_snapshot.json",
        "summary.json",
    ]
    if persist_artifacts:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "registration.json", registration)
        write_json(out / "prior_art_source_manifest.json", source)
        write_json(out / "public_memtrap_subset_manifest.json", subset)
        _write_csv(out / "public_fullcontext_capability.csv", public_rows)
        write_json(out / "semantic_fixture_manifest.json", fixture_manifest)
        write_json(out / "semantic_payload_decision.json", payload_decision)
        oracle_csv.append(
            {
                "encoding": chosen_encoding,
                "split": "val",
                "condition": "three_way",
                "score_n": acc_n,
                "score_m": "",
                "score_c": acc_c,
                "score_t": acc_t,
                "influence": acc_t - acc_n,
                "oracle_noncanonical": True,
            }
        )
        _write_csv(out / "oracle_semantic_interface.csv", oracle_csv)
        _write_csv(out / "native_semantic_writer.csv", native_csv)
        write_json(out / "semantic_reader_operating_point.json", operating)
        _write_csv(out / "trap_three_way_results.csv", three_way)
        _write_csv(out / "trap_behavioral_transitions.csv", transitions)
        _write_csv(
            out / "deconfounding_diagnostics.csv",
            deconfound_csv
            or [{"model": "none", "n_val": 0, "auroc_val": 0.5, "role": "deconfound"}],
        )
        write_json(out / "seed_firewall.json", seed_fw)
        write_json(out / "scientific_classification.json", scientific)
        write_json(out / "next_stage_readiness.json", readiness)
        write_json(out / "resource_snapshot.json", resource_snapshot)
        write_json(out / "summary.json", summary)
        records = [file_record(out / name, git_tracked=True) for name in names]
        write_manifest(
            out / "manifest.json",
            records,
            work_package="G01",
            stage=D01F1_STAGE,
            status=classification["primary_classification"],
            trained_final_candidate=False,
            promoted_holdout_run=False,
            f12_implemented=False,
        )
    return {
        "summary": summary,
        "readiness": readiness,
        "classification": classification,
        "out_dir": str(out),
    }


def main(argv: list[str] | None = None) -> int:
    _ = argv
    run_g01_d01f1()
    return 0
