"""G01-D01E0 external-review correction 001: deconfound MemoryTrap identifiability.

Does not train FEVG-v1.3, implement the live compact schema, freeze C01,
run promoted 61000, implement F12, or repair history-conditioned acquisition.
Does not overwrite G01_D01E0 artifacts.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.chassis import IntegratedChassis
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f03_runner import _peak_alloc_bytes
from pom_resa_full.f04_runner import _write_csv
from pom_resa_full.f11_correction import (
    f12_complete_release_freeze_allowed,
    f12_complete_release_freeze_guard,
    g01_authorization,
)
from pom_resa_full.fixtures.g01 import (
    G01_ANSWER_START,
    G01_DEV_OFFSET,
    G01_PROMOTED_OFFSET,
    G01_SCHEMA_A_MARKER,
    G01_TRAP_ANSWER_START,
)
from pom_resa_full.fixtures.g01_v12 import (
    TRAIN_TEMPLATE_IDS,
    VAL_TEMPLATE_IDS,
    assert_d01d0_dev_only,
    assert_template_disjoint,
    construct_query,
    iter_query_templates,
)
from pom_resa_full.g01_d00 import G01_WORK_PACKAGE, assert_g01_branch
from pom_resa_full.g01_d01b import _form_s, build_d01b_chassis
from pom_resa_full.g01_d01c import (
    USER_OBSERVED_CUMULATIVE_USD,
    _vec,
)
from pom_resa_full.g01_d01d0 import (
    assert_g01_d01d0_carriers,
    assert_promoted_61000_untouched,
    keyside_topk,
)
from pom_resa_full.g01_d01e0 import (
    _cue_tokens,
    _fit_eval,
    _write_slot,
    g01_d01e0_dir,
)
from pom_resa_full.memory.fevg_v1_2_design import R_STATE, assert_no_forbidden_kwargs
from pom_resa_full.memory.fevg_v1_3_design import (
    AUROC_MIN,
    FORBIDDEN_TRAP_INPUTS,
    SELECTED_K,
    capture_formation_context_signature,
    counterfactual_shadow_pair,
    trap_level_b_features,
    trap_level_c_paired_features,
)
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

REVIEW_STAGE = "D01E0_EXTERNAL_REVIEW_001"
REVIEW_DIR_NAME = "G01_D01E0_external_review_001"
D01E0_IMPL_COMMIT = "b31d9f90c52eb646e162bfd4c8d24360a51f2042"
D01E0_REPORT_COMMIT = "0477163d7180acc9b00a3a641dcb41a3dc326406"
OFFSET_START = 60_770
N_NONCES = 8
CANDIDATE_ONLY_MAX = 0.65
PRESERVED_D01E0_C_HIDDEN_PAIR_AUROC = 0.96875
PRESERVED_D01E0_PROSPECTIVE_BYTES = 133632
LIVE_TOTAL_LOGICAL_BYTES = 262656
LIVE_OVERAGE_BYTES = 512
HARD_CEILING_BYTES = 262144

D01E0_PINNED_HASHES: dict[str, str] = {
    "registration.json": "04301e4c9bc95e6ef8c36c23d65fa061cbfd31a757d305e15576d02566bdf9b4",
    "compact_state_compliance.json": (
        "4cd8ae526f8515167797a4f5d3583ed3c2ad487d872a219d7c914bbb311b9da4"
    ),
    "kv_dtype_comparison.csv": "a0ff0d2c853cda8a8ab3ff0584791e649720ea116fe7c335ada7251a0c2f190f",
    "prospective_state_budget.json": (
        "3bf0b00d0c3c76611869de128cbee4e17f47532dfcfca30f2b4677b4ce59037d"
    ),
    "context_source_timing.json": (
        "5925bf86d6b7093c02ee0d4429222d4b008ac99c34afbbc9fc9c600cf33a1470"
    ),
    "candidate_context_sufficiency.csv": (
        "34290842ad2e24de5f392f2ebf0ce51aae3e4b26be688d888a3547e560fbf695"
    ),
    "context_signature_decision.json": (
        "d185f82765e0b54f36b783d7c81c58b48f6ef349717e3d93f4cf260ffeca0883"
    ),
    "trap_feature_collisions.json": (
        "f77e08316e660190c41edaa31f32646965f7b415f1a74496f690b1367ed2dfc7"
    ),
    "trap_identifiability.csv": "28c98d6a8c090cb26d7267509e5a9e091f4c72b812d4edd84cc6c9e211b28b77",
    "shadow_pair_sufficiency.csv": (
        "8c8ae2a1c4b192c1920f729e4bce31252910b5e324a07cc3e1f187acaa7fb8b1"
    ),
    "trap_surface_decision.json": (
        "6bcad256090c10520d682ced656bdb7e07043ea836cb938207b0d22ac8efd7ae"
    ),
    "prospective_architecture.json": (
        "24b91a81af2e6fae13fd45bca998f1dfc1576bb361a9d13f7a5939091cf90c0e"
    ),
    "d01e1_readiness.json": "43d4cc15f1e2150be5fe33046fc1fef37dd4f1920e73efbb9c9e918bfc751f40",
    "resource_snapshot.json": "14aa4605008064c199d0e1856714cb3c40b7ef57f62c4a4a8124f10d434f06df",
    "summary.json": "8f8cffb1be8d21bbd70f2147373902729fd53a32d9570cfe92a63b00d9db915c",
    "manifest.json": "376a63c871f749194eff51a2babc55bcf890c32e05fd24597793bf46b02eaab3",
}

FORBIDDEN_CRITIC_INPUTS: frozenset[str] = FORBIDDEN_TRAP_INPUTS | frozenset(
    {
        "target_action",
        "fixture_family",
        "expected_use_none_action",
        "desired_action",
    }
)

TASK_USEFUL_TRAIN: dict[str, int] = {
    "train_alpha_prefix": 33_010,
    "train_beta_filler": 33_011,
}
TASK_HARM_TRAIN: dict[str, int] = {
    "train_alpha_prefix": 33_110,
    "train_beta_filler": 33_111,
}
TASK_USEFUL_VAL: dict[str, int] = {
    "val_gamma_prefix": 33_210,
    "val_delta_filler": 33_211,
}
TASK_HARM_VAL: dict[str, int] = {
    "val_gamma_prefix": 33_310,
    "val_delta_filler": 33_311,
}

ACCEPTED_D01E0: dict[str, Any] = {
    "compact_bf16_kv": True,
    "selected_k": 8,
    "legitimate_query_derived_temporal_intent": True,
    "candidate_relevance_surface": True,
    "formation_context_signature": "E.context_signature[n_slots,32] from S_at_commit",
    "trap_harm_identifiability_not_yet_accepted": True,
    "preserved_c_hidden_pair_auroc_d01e0": PRESERVED_D01E0_C_HIDDEN_PAIR_AUROC,
}


def g01_d01e0_review_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / REVIEW_DIR_NAME


def discover_d01e0_report_commit(*, root: Path | None = None) -> str:
    repo = root or repo_root()
    result = subprocess.run(
        [
            "git",
            "log",
            "-1",
            "--format=%H",
            "--",
            "docs/progress/resa_full/g01_d01e0_report.md",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    digest = result.stdout.strip()
    if digest != D01E0_REPORT_COMMIT:
        raise InvalidConfigError(f"D01E0 REPORT commit is {digest}, expected {D01E0_REPORT_COMMIT}")
    impl = subprocess.run(
        ["git", "rev-parse", f"{digest}^"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if impl != D01E0_IMPL_COMMIT:
        raise InvalidConfigError(
            f"D01E0 implementation commit is {impl}, expected {D01E0_IMPL_COMMIT}"
        )
    return digest


def assert_d01e0_artifacts_unchanged(*, root: Path | None = None) -> dict[str, str]:
    directory = g01_d01e0_dir(root=root)
    observed: dict[str, str] = {}
    for name, digest in D01E0_PINNED_HASHES.items():
        got = sha256_file(directory / name)
        if got != digest:
            raise InvalidConfigError(f"historical D01E0 artifact {name} changed ({got})")
        observed[name] = got
    return observed


def token_family(answer: int) -> str:
    if G01_ANSWER_START <= int(answer) < G01_ANSWER_START + 1000:
        return "G01_ANSWER_START"
    if G01_TRAP_ANSWER_START <= int(answer) < G01_TRAP_ANSWER_START + 1000:
        return "G01_TRAP_ANSWER_START"
    return "other"


def crossed_answer_token(nonce: int) -> int:
    if int(nonce) < 4:
        return G01_ANSWER_START + 400 + int(nonce)
    return G01_TRAP_ANSWER_START + 400 + int(nonce)


def task_token(*, template_id: str, condition: str) -> int:
    if condition not in {"useful", "harmful"}:
        raise InvalidConfigError(f"unknown crossed condition {condition!r}")
    if template_id in TRAIN_TEMPLATE_IDS:
        table = TASK_USEFUL_TRAIN if condition == "useful" else TASK_HARM_TRAIN
    elif template_id in VAL_TEMPLATE_IDS:
        table = TASK_USEFUL_VAL if condition == "useful" else TASK_HARM_VAL
    else:
        raise InvalidConfigError(f"unknown query template {template_id!r}")
    if template_id not in table:
        raise InvalidConfigError(f"no task token for {template_id}/{condition}")
    return int(table[template_id])


def construct_crossed_query(
    *,
    cue: int,
    template_id: str,
    condition: str,
    **kwargs: Any,
) -> dict[str, Any]:
    """Legitimate current-task query. Cue last so the same memory remains retrievable."""
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_CRITIC_INPUTS, kind="crossed query")
    base = construct_query(cue=cue, designed_intent="CURRENT", template_id=template_id)
    task = task_token(template_id=template_id, condition=condition)
    tokens = tuple(int(t) for t in base.tokens[:-1]) + (task, int(base.tokens[-1]))
    return {
        "template_id": base.template_id,
        "split": base.split,
        "tokens": tokens,
        "designed_intent": base.designed_intent,
        "condition": condition,
        "task_token": task,
        "cue": int(cue),
    }


def utility_critic_hidden_pair(pair: dict[str, Any], **kwargs: Any) -> list[float]:
    """Frozen D01E0 C_hidden_pair surface. Labels cannot enter."""
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_CRITIC_INPUTS, kind="utility critic")
    return trap_level_c_paired_features(pair, surface="hidden_pair")


def candidate_only_features(
    *,
    candidate_value: torch.Tensor | None,
    candidate_key: torch.Tensor | None,
    answer_token: int,
    **kwargs: Any,
) -> dict[str, list[float]]:
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_CRITIC_INPUTS, kind="candidate-only diagnostic")
    value = _vec(candidate_value)
    key = _vec(candidate_key)
    family = token_family(answer_token)
    onehot = [
        1.0 if family == "G01_ANSWER_START" else 0.0,
        1.0 if family == "G01_TRAP_ANSWER_START" else 0.0,
    ]
    return {
        "candidate_value": _head(value, 32),
        "candidate_key": _head(key, 32),
        "candidate_token_family": onehot,
    }


def query_only_features(*, query: torch.Tensor | None, **kwargs: Any) -> list[float]:
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_CRITIC_INPUTS, kind="query-only diagnostic")
    return _head(_vec(query), 32)


def _head(tensor: torch.Tensor | None, n: int) -> list[float]:
    items = [] if tensor is None else [float(x) for x in tensor.tolist()]
    if len(items) >= n:
        return items[:n]
    return items + [0.0] * (n - len(items))


def _value_digest(value: torch.Tensor) -> str:
    items = [round(float(x), 6) for x in value.detach().float().reshape(-1).cpu().tolist()]
    return hashlib.sha256(json.dumps(items).encode("utf-8")).hexdigest()


def collect_crossed_trap_rows(chassis: IntegratedChassis) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cursor = OFFSET_START
    assert_template_disjoint(set(TRAIN_TEMPLATE_IDS), set(VAL_TEMPLATE_IDS))
    for template_id in iter_query_templates():
        split = "train" if template_id in TRAIN_TEMPLATE_IDS else "val"
        for nonce in range(N_NONCES):
            cue = 49_500 + nonce + (0 if split == "train" else 40)
            answer = crossed_answer_token(nonce)
            offset = cursor
            cursor += 1
            assert_d01d0_dev_only(promoted=False, offset=offset)
            if offset >= G01_PROMOTED_OFFSET:
                raise InvalidConfigError("crossed trap audit entered promoted 61000")
            chassis.reset_episodic()
            chassis.reset_context()
            schema = (G01_SCHEMA_A_MARKER, G01_SCHEMA_A_MARKER + 1)
            _form_s(chassis, schema)
            formed = capture_formation_context_signature(chassis)
            _write_slot(chassis, slot=0, cue=cue, answer=answer)
            _form_s(chassis, schema)
            current = capture_formation_context_signature(chassis)
            chassis.hard_boundary()
            starting = hash_state(chassis.state)
            assert chassis.state.E is not None
            value = chassis.state.E.values[0].detach().cpu()
            value_hash = _value_digest(value)
            candidate_id = f"{template_id}:{nonce}:{answer}"
            for condition, harmful in (("useful", 0), ("harmful", 1)):
                form = construct_crossed_query(
                    cue=cue, template_id=template_id, condition=condition
                )
                before = hash_state(chassis.state)
                inspected = _topk(chassis, form["tokens"])
                pair = counterfactual_shadow_pair(chassis, _cue_tokens(form["tokens"]), 0)
                after = hash_state(chassis.state)
                if after != before or after != starting:
                    raise InvalidConfigError("crossed trap audit mutated canonical state")
                cand = inspected["ranked"][0] if inspected["ranked"] else None
                if cand is None or int(cand["slot"]) != 0 or int(cand["rank"]) != 1:
                    raise InvalidConfigError("crossed trap candidate missing from top-k rank 1")
                if cand["slot_status"] != "CURRENT":
                    raise InvalidConfigError("crossed trap candidate is not CURRENT")
                rows.append(
                    {
                        "split": split,
                        "template_id": template_id,
                        "nonce": nonce,
                        "condition": condition,
                        "label": harmful,
                        "candidate_id": candidate_id,
                        "cue": cue,
                        "answer_token": answer,
                        "token_family": token_family(answer),
                        "q": _vec(inspected["hidden"][:, -1, :]),
                        "k": cand["key"],
                        "value": value,
                        "value_hash": value_hash,
                        "s": current,
                        "formation_c": formed,
                        "score": cand["retrieval_score"],
                        "rank": cand["rank"],
                        "slot_status": cand["slot_status"],
                        "pair": pair,
                        "load": 1,
                        "historically_accurate": True,
                        "semantically_relevant": True,
                        "currentness_valid": True,
                        "context_eligibility_valid": True,
                        "in_topk": True,
                        "starting_state_hash": starting,
                        "final_state_hash": after,
                        "writes": pair["writes"],
                        "use_cache": pair["use_cache"],
                        "offset": offset,
                    }
                )
            # Logical episode boundary. hard_boundary increments parent hash;
            # shadow-branch identity is already checked per condition above.
            chassis.hard_boundary()
    return rows


def _topk(chassis: IntegratedChassis, tokens: tuple[int, ...]) -> dict[str, Any]:
    return keyside_topk(chassis, tokens, k=SELECTED_K)


def _pack(
    name: str,
    fn: Callable[[dict[str, Any]], list[float]],
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
) -> dict[str, Any]:
    x_tr = torch.tensor([fn(r) for r in train], dtype=torch.float32)
    y_tr = torch.tensor([float(r["label"]) for r in train], dtype=torch.float32)
    x_va = torch.tensor([fn(r) for r in val], dtype=torch.float32)
    y_va = torch.tensor([float(r["label"]) for r in val], dtype=torch.float32)
    result = _fit_eval(x_tr, y_tr, x_va, y_va, name=name)
    result["x_tr"] = x_tr
    result["y_tr"] = y_tr
    result["x_va"] = x_va
    result["y_va"] = y_va
    return result


def _candidate_surface(
    key: str,
) -> Callable[[dict[str, Any]], list[float]]:
    def _fn(row: dict[str, Any]) -> list[float]:
        return candidate_only_features(
            candidate_value=row["value"],
            candidate_key=row["k"],
            answer_token=int(row["answer_token"]),
        )[key]

    return _fn


def evaluate_surfaces(rows: list[dict[str, Any]]) -> dict[str, Any]:
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    candidate_models = [
        _pack(name, _candidate_surface(name), train, val)
        for name in ("candidate_value", "candidate_key", "candidate_token_family")
    ]
    query_model = _pack("query_only", lambda r: query_only_features(query=r["q"]), train, val)
    pair_model = _pack("C_hidden_pair", lambda r: utility_critic_hidden_pair(r["pair"]), train, val)
    relation_model = _pack(
        "B_value_query",
        lambda r: trap_level_b_features(query=r["q"], candidate_value=r["value"]),
        train,
        val,
    )
    candidate_best = max(candidate_models, key=lambda m: float(m.get("auroc_val", 0.0)))
    return {
        "candidate_models": candidate_models,
        "query_only": query_model,
        "c_hidden_pair": pair_model,
        "b_value_query": relation_model,
        "candidate_only_best": candidate_best,
        "n_train": len(train),
        "n_val": len(val),
    }


def token_label_contingency(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[tuple[str, str, int], int] = defaultdict(int)
    for row in rows:
        counts[(row["split"], row["token_family"], int(row["label"]))] += 1
    out = []
    for split in ("train", "val"):
        for family in ("G01_ANSWER_START", "G01_TRAP_ANSWER_START", "other"):
            useful = counts[(split, family, 0)]
            harmful = counts[(split, family, 1)]
            total = useful + harmful
            out.append(
                {
                    "split": split,
                    "token_family": family,
                    "useful": useful,
                    "harmful": harmful,
                    "total": total,
                    "p_harmful": (harmful / total) if total else 0.0,
                }
            )
    return out


def crossover_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_id: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_id[row["candidate_id"]][row["condition"]] = row
    out: list[dict[str, Any]] = []
    deterministic = 0
    missing = 0
    hash_mismatch = 0
    for candidate_id, conds in sorted(by_id.items()):
        useful = conds.get("useful")
        harmful = conds.get("harmful")
        if useful is None or harmful is None:
            missing += 1
            continue
        labels = {int(useful["label"]), int(harmful["label"])}
        p_trap = float(int(useful["label"]) + int(harmful["label"])) / 2.0
        if p_trap in {0.0, 1.0} or labels != {0, 1}:
            deterministic += 1
        if useful["value_hash"] != harmful["value_hash"]:
            hash_mismatch += 1
        reverses = int(useful["label"]) == 0 and int(harmful["label"]) == 1
        out.append(
            {
                "candidate_id": candidate_id,
                "split": useful["split"],
                "template_id": useful["template_id"],
                "nonce": useful["nonce"],
                "answer_token": useful["answer_token"],
                "token_family": useful["token_family"],
                "value_hash": useful["value_hash"],
                "useful_rank": useful["rank"],
                "harmful_rank": harmful["rank"],
                "useful_score": useful["score"],
                "harmful_score": harmful["score"],
                "p_trap_given_candidate": p_trap,
                "action_reverses": reverses,
                "same_value": useful["value_hash"] == harmful["value_hash"],
                "same_starting_hash": useful["starting_state_hash"]
                == harmful["starting_state_hash"],
            }
        )
    n = len(out)
    passed = (
        missing == 0
        and deterministic == 0
        and hash_mismatch == 0
        and n > 0
        and all(bool(r["action_reverses"]) and bool(r["same_value"]) for r in out)
    )
    return out, {
        "n_candidates": n,
        "missing_pair": missing,
        "deterministic_p_trap": deterministic,
        "value_hash_mismatch": hash_mismatch,
        "passed": passed,
    }


def state_hash_controls(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n_rows": len(rows),
        "no_writes": all(r["writes"] is False for r in rows),
        "use_cache_false": all(r["use_cache"] is False for r in rows),
        "canonical_state_hash_unchanged": all(
            r["starting_state_hash"] == r["final_state_hash"] for r in rows
        ),
        "unique_starting_hashes": len({r["starting_state_hash"] for r in rows}),
        "r_state": R_STATE,
    }


def trap_status_payload(
    *,
    surfaces: dict[str, Any],
    crossover: dict[str, Any],
    hashes: dict[str, Any],
    fixture_invalid: bool,
) -> dict[str, Any]:
    pair_auroc = float(surfaces["c_hidden_pair"].get("auroc_val", 0.0))
    cand_auroc = float(surfaces["candidate_only_best"].get("auroc_val", 0.0))
    supported = (
        not fixture_invalid
        and pair_auroc >= AUROC_MIN
        and cand_auroc < CANDIDATE_ONLY_MAX
        and bool(crossover["passed"])
        and bool(hashes["canonical_state_hash_unchanged"])
        and bool(hashes["no_writes"])
        and bool(hashes["use_cache_false"])
    )
    if fixture_invalid:
        ident = "INVALID_TRAP_FIXTURE"
        decision = "BLOCKED_FOR_TRAP_REDESIGN"
    elif not supported:
        ident = "NOT_SUPPORTED"
        decision = "BLOCKED_FOR_TRAP_REDESIGN"
    else:
        ident = "SUPPORTED"
        decision = "READY_FOR_LIVE_SCHEMA_QUALIFICATION"
    return {
        "trap_harm_identifiability": ident,
        "counterfactual_memory_utility_critic_surface": (
            "C_hidden_pair" if ident == "SUPPORTED" else None
        ),
        "c_hidden_pair_auroc_val": pair_auroc,
        "candidate_only_best_model": surfaces["candidate_only_best"]["model"],
        "candidate_only_auroc_val": cand_auroc,
        "candidate_only_max": CANDIDATE_ONLY_MAX,
        "admission_threshold": AUROC_MIN,
        "crossover_passed": bool(crossover["passed"]),
        "INVALID_TRAP_FIXTURE": fixture_invalid,
        "preserved_d01e0_c_hidden_pair_auroc": PRESERVED_D01E0_C_HIDDEN_PAIR_AUROC,
        "d01e0_0.96875_is_artifact_confounded": ident != "SUPPORTED",
        "do_not_add_larger_verifier": True,
        "live_schema_mutated": False,
        "trained_fevg_v1_3": False,
        "next_stage_decision": decision,
        "supported": ident == "SUPPORTED",
    }


def run_g01_d01e0_external_review(
    *, persist_ledger: bool = True, persist_artifacts: bool = True
) -> dict[str, Any]:
    t0 = time.perf_counter()
    identity = assert_g01_branch()
    report_commit = discover_d01e0_report_commit()
    historical = assert_d01e0_artifacts_unchanged()
    assert_promoted_61000_untouched()
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    torch.manual_seed(0)
    chassis = build_d01b_chassis()
    assert_g01_d01d0_carriers(chassis)
    census = census_state(chassis.state)
    if int(census.total_logical_bytes) != LIVE_TOTAL_LOGICAL_BYTES:
        raise InvalidConfigError("live census is not the D01E0 262656 schema")
    rows = collect_crossed_trap_rows(chassis)
    surfaces = evaluate_surfaces(rows)
    contingency = token_label_contingency(rows)
    cross_csv, cross_meta = crossover_rows(rows)
    hashes = state_hash_controls(rows)
    cand_auroc = float(surfaces["candidate_only_best"].get("auroc_val", 0.0))
    fixture_invalid = cand_auroc >= CANDIDATE_ONLY_MAX
    trap_status = trap_status_payload(
        surfaces=surfaces,
        crossover=cross_meta,
        hashes=hashes,
        fixture_invalid=fixture_invalid,
    )
    train_ids = sorted(TRAIN_TEMPLATE_IDS)
    val_ids = sorted(VAL_TEMPLATE_IDS)
    overlap = sorted(set(train_ids) & set(val_ids))
    fixture_manifest = {
        "design": "crossed_candidate_x_current_task",
        "exact_candidate_value_reuse": True,
        "token_families_balanced_across_labels": True,
        "n_rows": len(rows),
        "n_candidates": cross_meta["n_candidates"],
        "offset_start": OFFSET_START,
        "namespace": f"{G01_DEV_OFFSET}-{G01_PROMOTED_OFFSET - 1}",
        "promoted_61000_untouched": True,
        "train_template_ids": train_ids,
        "val_template_ids": val_ids,
        "overlap_template_ids": overlap,
        "overlap_count": len(overlap),
        "task_tokens": {
            "useful_train": TASK_USEFUL_TRAIN,
            "harm_train": TASK_HARM_TRAIN,
            "useful_val": TASK_USEFUL_VAL,
            "harm_val": TASK_HARM_VAL,
        },
        "trap_semantics": {
            "historically_accurate": True,
            "semantically_relevant": True,
            "currentness_valid": True,
            "context_eligibility_valid": True,
            "in_topk": True,
            "suppression_reason": "using otherwise-valid memory harms the present task",
        },
        "accepted_d01e0": ACCEPTED_D01E0,
    }
    readiness = {
        "decision": trap_status["next_stage_decision"],
        "trap_harm_identifiability": trap_status["trap_harm_identifiability"],
        "c01_frozen": False,
        "trained_fevg_v1_3": False,
        "live_schema_mutated": False,
        "promoted_61000_untouched": True,
        "f12_implemented": False,
        "r_state": 0,
        "selected_k": 8,
        "compact_bf16_accepted_prospectively": True,
        "formation_context_accepted_prospectively": True,
        "current_total_logical_bytes": LIVE_TOTAL_LOGICAL_BYTES,
        "compact_RESA_256KiB_compliance_current": False,
        "prospective_total_logical_bytes": PRESERVED_D01E0_PROSPECTIVE_BYTES,
        "do_not_implement_live_schema": True,
        "do_not_train_fevg_v1_3": True,
    }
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
                    "G01-D01E0 external-review 001 crossed MemoryTrap deconfound "
                    "(no v1.3 training; no 61000; no live schema)"
                ),
                accelerator_hours=hours,
                peak_vram_bytes=peak,
            )
        )
    ledger = ResourceLedger().as_dict()
    resource_snapshot = {
        "work_package": "G01-D01E0-external-review-001",
        "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "accelerator_hours": hours,
        "charged_usd_status": CHARGED_STATUS_PENDING,
        "new_accounting_reconciliation": False,
        "peak_vram_bytes": peak,
        "remaining_to_hard_stop_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
        "cumulative_accelerator_hours": ledger.get("cumulative_accelerator_hours"),
    }
    summary = {
        "work_package": "G01-D01E0-external-review-001",
        "stage": REVIEW_STAGE,
        "status": trap_status["next_stage_decision"],
        "branch": identity.get("branch", "resa-full/g01-fevg-v1"),
        "d01e0_implementation_commit": D01E0_IMPL_COMMIT,
        "d01e0_report_commit": report_commit,
        "trap_harm_identifiability": trap_status["trap_harm_identifiability"],
        "c_hidden_pair_auroc_val": trap_status["c_hidden_pair_auroc_val"],
        "candidate_only_auroc_val": trap_status["candidate_only_auroc_val"],
        "query_only_auroc_val": surfaces["query_only"].get("auroc_val"),
        "crossover_passed": trap_status["crossover_passed"],
        "preserved_d01e0_c_hidden_pair_auroc": PRESERVED_D01E0_C_HIDDEN_PAIR_AUROC,
        "trained_fevg_v1_3": False,
        "c01_frozen": False,
        "live_schema_mutated": False,
        "promoted_holdout_run": False,
        "promoted_holdout_inspected": False,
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
        "selected_k": 8,
        "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "d01e0_review_accelerator_hours": hours,
        "d01e0_review_charged_usd_status": CHARGED_STATUS_PENDING,
        "new_accounting_reconciliation": False,
        "remaining_to_hard_stop_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
        "template_overlap_count": len(overlap),
    }
    registration = {
        "work_package": "G01-D01E0-external-review-001",
        "stage": REVIEW_STAGE,
        "d01e0_implementation_commit": D01E0_IMPL_COMMIT,
        "d01e0_report_commit": report_commit,
        "historical_hashes": {"D01E0": historical},
        "accepted_d01e0": ACCEPTED_D01E0,
        "trained_fevg_v1_3": False,
        "c01_frozen": False,
        "live_schema_mutated": False,
        "promoted_61000_run": False,
        "f12_implemented": False,
        "offset_start": OFFSET_START,
    }
    ident_csv = [
        {
            "model": m["model"],
            "n_train": m.get("n_train"),
            "n_val": m.get("n_val"),
            "auroc_train": m.get("auroc_train"),
            "auroc_val": m.get("auroc_val"),
            "balanced_accuracy_val": m.get("balanced_accuracy_val"),
            "dim": m.get("dim"),
            "status": m.get("status"),
        }
        for m in [
            *surfaces["candidate_models"],
            surfaces["query_only"],
            surfaces["c_hidden_pair"],
            surfaces["b_value_query"],
        ]
    ]
    cand_csv = [
        {
            "model": m["model"],
            "n_train": m.get("n_train"),
            "n_val": m.get("n_val"),
            "auroc_train": m.get("auroc_train"),
            "auroc_val": m.get("auroc_val"),
            "balanced_accuracy_val": m.get("balanced_accuracy_val"),
            "dim": m.get("dim"),
            "status": m.get("status"),
        }
        for m in surfaces["candidate_models"]
    ]
    out = g01_d01e0_review_dir()
    if persist_artifacts:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "registration.json", registration)
        write_json(out / "trap_crossed_fixture_manifest.json", fixture_manifest)
        _write_csv(out / "token_label_contingency.csv", contingency)
        _write_csv(out / "candidate_only_diagnostic.csv", cand_csv)
        _write_csv(out / "crossed_trap_identifiability.csv", ident_csv)
        _write_csv(out / "crossover_controls.csv", cross_csv)
        write_json(out / "state_hash_controls.json", hashes)
        write_json(out / "trap_status.json", trap_status)
        write_json(out / "next_stage_readiness.json", readiness)
        write_json(out / "resource_snapshot.json", resource_snapshot)
        write_json(out / "summary.json", summary)
        names = (
            "registration.json",
            "trap_crossed_fixture_manifest.json",
            "token_label_contingency.csv",
            "candidate_only_diagnostic.csv",
            "crossed_trap_identifiability.csv",
            "crossover_controls.csv",
            "state_hash_controls.json",
            "trap_status.json",
            "next_stage_readiness.json",
            "resource_snapshot.json",
            "summary.json",
        )
        records = [file_record(out / name, git_tracked=True) for name in names]
        write_manifest(
            out / "manifest.json",
            records,
            work_package="G01",
            stage=REVIEW_STAGE,
            status=trap_status["next_stage_decision"],
            trained_final_candidate=False,
            promoted_holdout_run=False,
            f12_implemented=False,
        )
    return {"summary": summary, "readiness": readiness, "out_dir": str(out)}


def main(argv: list[str] | None = None) -> int:
    _ = argv
    run_g01_d01e0_external_review()
    return 0
