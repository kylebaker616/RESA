"""G01-D01F3-M01-D01: full-bank router / slot-intervention failure autopsy.

Diagnostic only. Does not train governance or FEVG, rerun M01, change the
reader / EncodeValue scale / PCA / ALT-B / Cpsi threshold, open 61000, use
62000-63999, evaluate 63000, implement F12, merge branches, or repair the
sealed FirstEmpty failure.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_HIDDEN, build_qwen3_8b, pin_payload
from pom_resa_full.backbone.read_interfaces import (
    cosine_top1_select,
    select_candidate_without_values,
)
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    KIND_PCA_UNEMBED,
    KIND_SVD_LAST_MLP,
    load_static_projection_npy,
    tensor_sha256,
)
from pom_resa_full.chassis import IntegratedChassis
from pom_resa_full.config import load_g01_d01f3_m01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.oracle_payload import permute_values
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import eligible_token_ids
from pom_resa_full.fixtures.g01_d01f3_m01_holdout import (
    GOVERNING_SEED_OFFSET,
    M01_HOLDOUT_NAMESPACE,
    N_POOL,
    blocked_tokens,
    iter_e_holdout_episodes,
    m01_seed,
    sample_pool,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d00 import G01_BRANCH, G01_BRANCH_POINT_COMMIT
from pom_resa_full.g01_d01f2 import (
    ADOPTED_8B_BRANCH,
    D01F1_002_REPORT_COMMIT,
    FEASIBILITY_BRANCH,
    S01_REPORT_COMMIT,
    USER_OBSERVED_CUMULATIVE_USD,
    assert_allowed_8b_lineage_branch,
)
from pom_resa_full.g01_d01f2_c01 import EXPECTED_E01_ROUTER_SHA256
from pom_resa_full.g01_d01f2_e01 import (
    EXPECTED_ALT_B_W_DOWN,
    EXPECTED_PCA_W_DOWN,
    SEALED_VALUE_SCALE,
    _free_cuda,
    _peak_alloc_bytes,
    _qwen3_8b_tokenizer,
    _write_csv,
    r01_holdout_path,
    run_episode_writes,
    slot_interventions,
)
from pom_resa_full.g01_d01f2_r01 import ALT_B_NPY, PCA_NPY, snapshot_dir_artifacts, verify_sealed
from pom_resa_full.g01_d01f3_m01 import (
    CLASS_B as M01_CLASS_B,
)
from pom_resa_full.g01_d01f3_m01 import (
    DIR_NAME as M01_DIR_NAME,
)
from pom_resa_full.g01_d01f3_m01 import (
    REQUIRED_ARTIFACTS as M01_REQUIRED_ARTIFACTS,
)
from pom_resa_full.g01_d01f3_m01 import (
    assert_firewalls,
    assert_m01_provenance,
    build_m01_chassis,
    config_path,
    e01_dir,
    r01_dir,
)
from pom_resa_full.interventions.slot_swap import assert_untouched_slots, substitute_slot
from pom_resa_full.memory.sparse_router import FirstEmptyRouter, IndependentScoreTopKRouter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.schema import EpisodicState, IntegratedMemoryState, replace_component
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
from pom_resa_full.training.curriculum import PersistenceEpisode, cue_ids

WORK_PACKAGE = "G01-D01F3-M01-D01"
DIR_NAME = "G01_D01F3_M01_D01_Router_Autopsy"
M01_EVIDENCE_COMMIT = "3ca720e26e579a55b2b81b08d0ab8a1479c83a6a"
M01_REPORT_SUBJECT = "docs(G01-D01F3-M01): record 8B substrate adoption"
M01_REPORT_COMMIT = "a1df5d639c4da593d3bd7ccc91dd5a856e85fa0d"
PROTECTED_M01_DIR = M01_DIR_NAME
N_SLOTS = 32
PERMUTATION_MASTER_SEED = 20260901
N_PERMUTATIONS = 8
SEALED_E_PLAIN = 0.9841269841
SEALED_E_VARIANT = 0.9722222222
SEALED_N32_PLAIN = 31 / 32

CLASS_A = "TRUE_FIRST_EMPTY_ROUTER_FUNCTIONAL_REGRESSION"
CLASS_B = "PHYSICAL_SLOT_INDEX_DEPENDENCE"
CLASS_C = "TARGETED_INTERVENTION_ROUTER_INDEX_CONFOUND"
CLASS_D = "READER_OR_BINDING_FULL_CAPACITY_ROBUSTNESS_FAILURE"
CLASS_E = "MULTIPLE"
CLASS_F = "DIAGNOSTIC_INCONCLUSIVE"
ALLOWED_CLASSES: tuple[str, ...] = (CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "failing_binding_trace.json",
    "donor_intervention_trace.json",
    "permutation_equivariance.csv",
    "learned_router_same_holdout.csv",
    "router_state_semantic_comparison.json",
    "canonicalized_state_results.csv",
    "reader_margin_analysis.csv",
    "intervention_semantics_audit.json",
    "scientific_localization.json",
    "next_stage_readiness.json",
    "resource_snapshot.json",
    "summary.json",
    "manifest.json",
)


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def discover_m01_report_commit() -> str:
    log = _git("log", "--format=%H%x09%s", "--reverse", f"{M01_EVIDENCE_COMMIT}..HEAD")
    for line in log.splitlines():
        sha, sep, subject = line.partition("\t")
        if sep and subject == M01_REPORT_SUBJECT:
            parent = _git("rev-parse", f"{sha}^")
            if parent != M01_EVIDENCE_COMMIT:
                raise InvalidConfigError("M01 report parent is not the evidence commit")
            return sha
    raise InvalidConfigError("M01 report commit not found above the evidence parent")


def assert_autopsy_provenance() -> dict[str, str]:
    pin = assert_m01_provenance()
    if pin["branch"] != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected {ADOPTED_8B_BRANCH}, found {pin['branch']}")
    report = discover_m01_report_commit()
    if report != M01_REPORT_COMMIT:
        raise InvalidConfigError(f"discovered M01 REPORT {report} != {M01_REPORT_COMMIT}")
    parent = _git("rev-parse", f"{report}^")
    if parent != M01_EVIDENCE_COMMIT:
        raise InvalidConfigError("M01 report commit must have evidence parent 3ca720e")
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
    return {
        **pin,
        "m01_evidence_commit": M01_EVIDENCE_COMMIT,
        "m01_report_commit": report,
        "historical_0_6b_head": g01_head,
        "feasibility_head": feasibility_head,
    }


def snapshot_m01_artifacts() -> dict[str, Any]:
    return snapshot_dir_artifacts(
        artifacts_dir() / M01_DIR_NAME,
        M01_REQUIRED_ARTIFACTS,
        primary_path="scientific_classification.json",
        expected_primary=M01_CLASS_B,
    )


def frozen_slot_permutations(
    n_slots: int = N_SLOTS,
    n_perm: int = N_PERMUTATIONS,
    seed: int = PERMUTATION_MASTER_SEED,
) -> list[list[int]]:
    """Prospectively fixed random permutations. Identity is excluded."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    identity = tuple(range(int(n_slots)))
    seen: set[tuple[int, ...]] = set()
    perms: list[list[int]] = []
    guard = 0
    while len(perms) < int(n_perm):
        guard += 1
        if guard > 10_000:
            raise InvalidConfigError("unable to sample distinct slot permutations")
        sampled = torch.randperm(int(n_slots), generator=generator).tolist()
        candidate = tuple(int(x) for x in sampled)
        if candidate == identity or candidate in seen:
            continue
        seen.add(candidate)
        perms.append(list(candidate))
    return perms


def permute_episodic(episodic: EpisodicState, perm: Sequence[int]) -> EpisodicState:
    """Move the binding at source i to physical slot perm[i]."""
    n = int(episodic.keys.shape[0])
    if len(perm) != n or sorted(int(x) for x in perm) != list(range(n)):
        raise InvalidConfigError("perm must be a permutation of physical slots")
    dest = torch.tensor([int(x) for x in perm], dtype=torch.long)
    keys = torch.empty_like(episodic.keys)
    values = torch.empty_like(episodic.values)
    occupancy = torch.empty_like(episodic.occupancy)
    strength = torch.empty_like(episodic.strength)
    keys[dest] = episodic.keys
    values[dest] = episodic.values
    occupancy[dest] = episodic.occupancy
    strength[dest] = episodic.strength
    status = None
    if episodic.slot_status is not None:
        status = torch.empty_like(episodic.slot_status)
        status[dest] = episodic.slot_status
    return EpisodicState(
        keys=keys,
        values=values,
        occupancy=occupancy,
        strength=strength,
        slot_status=status,
        _omit_slot_status=episodic._omit_slot_status,
    )


def canonicalize_by_write_order(
    episodic: EpisodicState, writes: list[dict[str, Any]]
) -> tuple[EpisodicState, list[int], bool]:
    """Place write_index i into physical slot i. Diagnostic; independent of both routers."""
    n = int(episodic.keys.shape[0])
    perm = list(range(n))
    assigned_src: set[int] = set()
    assigned_dest: set[int] = set()
    unique = True
    for row in writes:
        src = int(row["selected_slot"])
        dest = int(row["write_index"])
        if src in assigned_src or dest in assigned_dest:
            unique = False
            continue
        perm[src] = dest
        assigned_src.add(src)
        assigned_dest.add(dest)
    leftover_src = [i for i in range(n) if i not in assigned_src]
    leftover_dest = [i for i in range(n) if i not in assigned_dest]
    for src, dest in zip(leftover_src, leftover_dest, strict=True):
        perm[src] = dest
    return permute_episodic(episodic, perm), perm, unique


def slot_hashes(episodic: EpisodicState) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n = int(episodic.keys.shape[0])
    for idx in range(n):
        rec = {
            "slot": idx,
            "key_sha256": tensor_sha256(episodic.keys[idx].contiguous()),
            "value_sha256": tensor_sha256(episodic.values[idx].contiguous()),
            "occupancy": float(episodic.occupancy[idx].item()),
            "strength": float(episodic.strength[idx].item()),
            "occupancy_sha256": tensor_sha256(episodic.occupancy[idx : idx + 1].contiguous()),
            "strength_sha256": tensor_sha256(episodic.strength[idx : idx + 1].contiguous()),
        }
        if episodic.slot_status is not None:
            rec["slot_status"] = int(episodic.slot_status[idx].item())
            rec["slot_status_sha256"] = tensor_sha256(
                episodic.slot_status[idx : idx + 1].contiguous()
            )
        payload = "".join(
            [
                str(rec["key_sha256"]),
                str(rec["value_sha256"]),
                str(rec["occupancy_sha256"]),
                str(rec["strength_sha256"]),
                str(rec.get("slot_status_sha256", "")),
            ]
        )
        rec["content_sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        rows.append(rec)
    return rows


def _last_logprobs(logits: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(logits[0, -1].float(), dim=-1)


def _cue_to_slot(writes: list[dict[str, Any]]) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for row in writes:
        mapping[int(row["cue_token"])] = int(row["selected_slot"])
    return mapping


def _cue_to_write_index(writes: list[dict[str, Any]]) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for row in writes:
        mapping[int(row["cue_token"])] = int(row["write_index"])
    return mapping


def probe_trace(
    chassis: IntegratedChassis,
    episode: PersistenceEpisode,
    writes: list[dict[str, Any]],
    *,
    state_label: str,
) -> list[dict[str, Any]]:
    assert chassis.state.E is not None
    cue_slot = _cue_to_slot(writes)
    cue_write = _cue_to_write_index(writes)
    rows: list[dict[str, Any]] = []
    for probe_index, event in enumerate(episode.probes):
        cue = cue_ids(event)
        logits = chassis.probe(cue)
        logp = _last_logprobs(logits)
        pred = int(logits[0, -1].argmax().item())
        query = chassis.writer.encode_key(chassis.decoder, cue)
        selection = select_candidate_without_values(query, chassis.state.E)
        retrieved = selection.selected_slot
        provenance = cue_slot.get(int(event.cue_token), -1)
        scores = selection.scores.detach().float().cpu()
        correct_rank = -1
        if provenance >= 0 and provenance < int(scores.numel()):
            target_score = float(scores[provenance].item())
            occupied = [
                i for i, occ in enumerate(chassis.state.E.occupancy.tolist()) if float(occ) > 0.0
            ]
            correct_rank = 1 + sum(
                1 for idx in occupied if float(scores[idx].item()) > target_score
            )
        rows.append(
            {
                "state_label": state_label,
                "probe_index": probe_index,
                "binding_id": f"write{cue_write.get(int(event.cue_token), probe_index)}",
                "write_index": cue_write.get(int(event.cue_token), -1),
                "cue_token": int(event.cue_token),
                "registered_answer": int(event.answer_token),
                "baseline_prediction": pred,
                "correct": int(pred == int(event.answer_token)),
                "retrieved_slot": retrieved if retrieved is not None else -1,
                "correct_semantic_slot": provenance,
                "correct_slot_rank": correct_rank,
                "top1_cosine": float(selection.top1_score),
                "top2_cosine": float(selection.top2_score),
                "top1_top2_margin": float(selection.score_margin),
                "target_logprob": float(logp[int(event.answer_token)].item()),
                "predicted_token_logprob": float(logp[pred].item()),
                "retrieval_matches_provenance": int(
                    retrieved is not None and int(retrieved) == int(provenance)
                ),
            }
        )
    return rows


def _occupied_order(episodic: EpisodicState) -> list[int]:
    return [i for i, occ in enumerate(episodic.occupancy.tolist()) if float(occ) > 0.0]


def _donor_source_slot(episodic: EpisodicState, target_slot: int, *, shift: int = 1) -> int:
    occupied = _occupied_order(episodic)
    if not occupied:
        return target_slot
    pos = occupied.index(int(target_slot))
    return int(occupied[(pos + int(shift)) % len(occupied)])


def install_learned_router(chassis: IntegratedChassis, router_path: Path) -> str:
    digest = sha256_file(router_path)
    if digest != EXPECTED_E01_ROUTER_SHA256:
        raise InvalidConfigError("sealed E01 router SHA-256 drifted")
    n_slots = int(chassis.config.episodic.n_slots)
    router = IndependentScoreTopKRouter(
        hidden_dim=CANONICAL_E_DIM, n_slots=n_slots, top_k=int(chassis.writer_spec.top_k)
    )
    mapped = torch.load(router_path, map_location="cpu", weights_only=True)
    router.load_state_dict(mapped)
    router.eval()
    for param in router.parameters():
        param.requires_grad_(False)
    chassis.router = router
    return digest


def sealed_n32_plain_episode() -> tuple[PersistenceEpisode, list[int]]:
    tokenizer = _qwen3_8b_tokenizer()
    blocked = blocked_tokens(r01_path=r01_holdout_path(), tokenizer=tokenizer)
    eligible = eligible_token_ids(tokenizer, blocked=blocked)
    e_pool = sample_pool(
        eligible=eligible,
        seed_hex=m01_seed(GOVERNING_SEED_OFFSET, namespace=M01_HOLDOUT_NAMESPACE),
        n=N_POOL,
        exclude=set(),
    )
    matches = [
        episode
        for episode in iter_e_holdout_episodes(e_pool)
        if episode.n_bindings == N_SLOTS and episode.variant == "plain"
    ]
    if len(matches) != 1:
        raise InvalidConfigError("sealed 68000 n=32 plain episode is not unique")
    return matches[0], e_pool


def audit_intervention_semantics() -> dict[str, Any]:
    source = inspect.getsource(slot_interventions)
    uses_cosine = "cosine_top1_select" in source
    uses_probe0 = "episode.probes[0]" in source
    uses_argmax_alpha = "alpha[0].argmax" in source
    fallback_zero = "if occupied else 0" in source
    permute_donor = "permute_values" in source
    substitute = "substitute_slot" in source
    physical_write_order = "target_slot = 0" in source and not uses_cosine
    meaning = (
        "slot selected by current cosine retrieval of probes[0]"
        if uses_cosine and uses_probe0
        else "unresolved"
    )
    if physical_write_order:
        meaning = "physical slot index expected from write order"
    return {
        "function": "pom_resa_full.g01_d01f2_e01.slot_interventions",
        "kind": "targeted_correct_slot_donor",
        "historical_m01_not_rewritten": True,
        "correct_slot_means": meaning,
        "targets_cosine_retrieval_of_probe0": bool(
            uses_cosine and uses_probe0 and uses_argmax_alpha
        ),
        "targets_registered_write_provenance": False,
        "targets_physical_write_order_index": bool(physical_write_order),
        "unoccupied_fallback_physical_slot_0": bool(fallback_zero),
        "donor_construction": (
            "permute_values shift=1 over occupied slots in increasing physical index order"
            if permute_donor
            else "unknown"
        ),
        "copies_donor_key_and_value_into_target_slot": bool(substitute),
        "these_are_not_automatically_equivalent": True,
        "source_excerpt_present": "target_slot = int(alpha[0].argmax().item()) if occupied else 0"
        in source,
        "do_not_rewrite_historical_m01": True,
    }


def classify_localization(
    *,
    permutation_ordinary_prediction_invariant: bool,
    permutation_retrieved_semantic_invariant: bool,
    permutation_intervention_outcome_invariant: bool,
    same_semantic_binding_fails_across_assignments: bool,
    retrieval_slot_equals_provenance_slot: bool,
    intervention_targets_cosine_retrieval: bool,
    intervention_targets_write_order_index: bool,
    donor_identity_changed_when_permuted: bool,
    learned_router_targeted_ok: bool,
    first_empty_targeted_ok: bool,
    learned_ordinary_n_correct: int,
    first_empty_ordinary_n_correct: int,
    learned_is_slot_permutation_of_first_empty: bool,
    learned_kv_identical_after_canonicalize: bool,
) -> dict[str, Any]:
    """Frozen A–F tree. Evaluated after scores; no class invented post hoc."""
    physical = (not permutation_ordinary_prediction_invariant) or (
        not permutation_retrieved_semantic_invariant
    )
    confound = (
        intervention_targets_write_order_index
        or (intervention_targets_cosine_retrieval and not retrieval_slot_equals_provenance_slot)
        or (
            (not permutation_intervention_outcome_invariant)
            and permutation_ordinary_prediction_invariant
            and donor_identity_changed_when_permuted
        )
    )
    robustness = bool(same_semantic_binding_fails_across_assignments)
    learned_superior = (
        learned_router_targeted_ok
        and not first_empty_targeted_ok
        and learned_ordinary_n_correct > first_empty_ordinary_n_correct
        and not learned_is_slot_permutation_of_first_empty
        and not learned_kv_identical_after_canonicalize
    )
    contradiction = (
        learned_is_slot_permutation_of_first_empty
        and learned_kv_identical_after_canonicalize
        and learned_router_targeted_ok
        and not first_empty_targeted_ok
        and permutation_ordinary_prediction_invariant
        and permutation_intervention_outcome_invariant
    )
    hits: list[str] = []
    if physical:
        hits.append(CLASS_B)
    if confound:
        hits.append(CLASS_C)
    if robustness:
        hits.append(CLASS_D)
    true_a = learned_superior and not hits and not contradiction
    if true_a:
        primary = CLASS_A
        hits = [CLASS_A]
    elif contradiction and not hits:
        primary = CLASS_F
    elif not hits:
        primary = CLASS_F
    elif len(hits) == 1:
        primary = hits[0]
    else:
        primary = CLASS_E
    return {
        "primary": primary,
        "hits": hits,
        "allowed_classes": list(ALLOWED_CLASSES),
        "physical_slot_index_dependence": physical,
        "targeted_intervention_router_index_confound": confound,
        "reader_or_binding_full_capacity_robustness_failure": robustness,
        "true_first_empty_router_functional_regression": true_a,
        "diagnostic_contradiction_permutation_equivalent_states_disagree": contradiction,
        "learned_router_utility_earned": bool(true_a),
    }


def next_stage_for(primary: str) -> dict[str, Any]:
    return {
        "primary": primary,
        "authorizes_substrate_adoption": False,
        "authorizes_governance_training": False,
        "governance_training_authorized": False,
        "authorizes_learned_router_restoration": primary == CLASS_A,
        "authorizes_rerun_m01": False,
        "authorizes_repair": False,
        "authorizes_61000": False,
        "authorizes_63000": False,
        "authorizes_f12": False,
        "does_not_train_fevg": True,
        "return_for_external_review": True,
        "authorized_action": "stop and return for external review; do not repair in this package",
    }


def _set_e(chassis: IntegratedChassis, episodic: EpisodicState) -> None:
    chassis.state = replace_component(chassis.state, E=episodic.clone())


def _intervention_rows(
    chassis: IntegratedChassis, episode: PersistenceEpisode
) -> tuple[bool, list[dict[str, Any]]]:
    saved = chassis.state.clone()
    ok, rows = slot_interventions(chassis, episode)
    chassis.state = saved
    return ok, rows


def _write_map_from_rows(writes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    for row in writes:
        compact.append(
            {
                "write_index": int(row["write_index"]),
                "cue_token": int(row["cue_token"]),
                "answer_token": int(row["answer_token"]),
                "selected_slot": int(row["selected_slot"]),
                "role": row.get("role"),
            }
        )
    return compact


def _semantic_id(write_index: int, cue: int, answer: int) -> str:
    return f"w{write_index}:cue{cue}:ans{answer}"


def targeted_donor_trace(
    chassis: IntegratedChassis,
    episode: PersistenceEpisode,
    writes: list[dict[str, Any]],
) -> dict[str, Any]:
    assert chassis.state.E is not None
    original = chassis.state.clone()
    assert original.E is not None
    probe0 = episode.probes[0]
    cue0 = cue_ids(probe0)
    before_logits = chassis.probe(cue0)
    before_pred = int(before_logits[0, -1].argmax().item())
    before_logp = _last_logprobs(before_logits)
    query0 = chassis.writer.encode_key(chassis.decoder, cue0)
    before_sel = select_candidate_without_values(query0, original.E)
    _, alpha, occupied = cosine_top1_select(query0.unsqueeze(0), original.E)
    target_slot = int(alpha[0].argmax().item()) if occupied else 0
    provenance_slot = _cue_to_slot(writes).get(int(probe0.cue_token), -1)
    write_index = _cue_to_write_index(writes).get(int(probe0.cue_token), -1)
    donor_src = _donor_source_slot(original.E, target_slot)
    donor_write = next((w for w in writes if int(w["selected_slot"]) == donor_src), None)
    before_hashes = slot_hashes(original.E)
    donor_e = permute_values(original.E)
    donor_state = IntegratedMemoryState(E=donor_e, work_package=original.work_package)
    swapped = substitute_slot(original, donor_state, target_slot)
    assert swapped.E is not None
    untouched_ok = True
    try:
        assert_untouched_slots(original.E, swapped.E, touched={int(target_slot)})
    except Exception:
        untouched_ok = False
    key_changed = not torch.equal(
        original.E.keys[target_slot].cpu(), swapped.E.keys[target_slot].cpu()
    )
    value_changed = not torch.equal(
        original.E.values[target_slot].cpu(), swapped.E.values[target_slot].cpu()
    )
    occ_changed = not torch.equal(
        original.E.occupancy[target_slot].cpu(), swapped.E.occupancy[target_slot].cpu()
    )
    str_changed = not torch.equal(
        original.E.strength[target_slot].cpu(), swapped.E.strength[target_slot].cpu()
    )
    status_changed = False
    if original.E.slot_status is not None and swapped.E.slot_status is not None:
        status_changed = not torch.equal(
            original.E.slot_status[target_slot].cpu(), swapped.E.slot_status[target_slot].cpu()
        )
    intended_semantic = int(target_slot) == int(provenance_slot)
    chassis.state = swapped
    after_logits = chassis.probe(cue0)
    after_pred = int(after_logits[0, -1].argmax().item())
    after_logp = _last_logprobs(after_logits)
    after_sel = select_candidate_without_values(query0, swapped.E)
    after_hashes = slot_hashes(swapped.E)
    donor_answer = int(donor_write["answer_token"]) if donor_write is not None else -1
    chassis.state = original
    return {
        "probe_index": 0,
        "probe_token": int(probe0.cue_token),
        "original_answer_token": int(probe0.answer_token),
        "binding_id": _semantic_id(write_index, int(probe0.cue_token), int(probe0.answer_token)),
        "write_index": write_index,
        "slot_selected_before_intervention": target_slot,
        "key_stored_in_that_slot_sha256": tensor_sha256(original.E.keys[target_slot].contiguous()),
        "value_stored_in_that_slot_sha256": tensor_sha256(
            original.E.values[target_slot].contiguous()
        ),
        "provenance_slot": provenance_slot,
        "retrieval_equals_provenance": int(target_slot) == int(provenance_slot),
        "donor_binding_identity": (
            _semantic_id(
                int(donor_write["write_index"]),
                int(donor_write["cue_token"]),
                int(donor_write["answer_token"]),
            )
            if donor_write is not None
            else None
        ),
        "donor_slot": donor_src,
        "donor_key_sha256": tensor_sha256(original.E.keys[donor_src].contiguous()),
        "donor_value_sha256": tensor_sha256(original.E.values[donor_src].contiguous()),
        "donor_answer_token": donor_answer,
        "exact_slot_modified": target_slot,
        "key_was_changed": bool(key_changed),
        "value_was_changed": bool(value_changed),
        "occupancy_changed": bool(occ_changed),
        "strength_changed": bool(str_changed),
        "slot_status_changed": bool(status_changed),
        "prediction_before": before_pred,
        "prediction_after": after_pred,
        "target_logit_before": float(before_logits[0, -1, int(probe0.answer_token)].item()),
        "target_logit_after": float(after_logits[0, -1, int(probe0.answer_token)].item()),
        "target_logprob_before": float(before_logp[int(probe0.answer_token)].item()),
        "target_logprob_after": float(after_logp[int(probe0.answer_token)].item()),
        "donor_answer_logit_before": (
            float(before_logits[0, -1, donor_answer].item()) if donor_answer >= 0 else None
        ),
        "donor_answer_logit_after": (
            float(after_logits[0, -1, donor_answer].item()) if donor_answer >= 0 else None
        ),
        "retrieval_top1_before": before_sel.selected_slot,
        "retrieval_top1_after": after_sel.selected_slot,
        "retrieval_top1_cosine_before": float(before_sel.top1_score),
        "retrieval_top1_cosine_after": float(after_sel.top1_score),
        "retrieval_margin_before": float(before_sel.score_margin),
        "retrieval_margin_after": float(after_sel.score_margin),
        "hashes_before": before_hashes,
        "hashes_after": after_hashes,
        "proof_exactly_intended_semantic_slot_modified": bool(intended_semantic and untouched_ok),
        "untouched_slots_byte_identical": bool(untouched_ok),
        "m01_targeted_changed_criterion": after_pred != int(probe0.answer_token),
        "prediction_actually_changed": before_pred != after_pred,
    }


def _margin_row(
    traces: list[dict[str, Any]],
    donor: dict[str, Any],
    *,
    state_label: str,
    fail_binding_id: str,
    intervention_ok: bool | None,
) -> dict[str, Any]:
    match = next((row for row in traces if row["binding_id"] == fail_binding_id), traces[0])
    return {
        "state_label": state_label,
        "binding_id": match["binding_id"],
        "correct_key_rank": match["correct_slot_rank"],
        "nearest_other_margin": match["top1_top2_margin"],
        "retrieved_slot": match["retrieved_slot"],
        "correct_semantic_slot": match["correct_semantic_slot"],
        "target_logprob": match["target_logprob"],
        "predicted_token_logprob": match["predicted_token_logprob"],
        "prediction": match["baseline_prediction"],
        "registered_answer": match["registered_answer"],
        "ordinary_correct": match["correct"],
        "donor_answer_logit_before": donor.get("donor_answer_logit_before"),
        "donor_answer_logit_after": donor.get("donor_answer_logit_after"),
        "target_logit_before": donor.get("target_logit_before"),
        "target_logit_after": donor.get("target_logit_after"),
        "intervention_ok": intervention_ok,
        "intervention_probe_binding_id": donor.get("binding_id"),
    }


def run_g01_d01f3_m01_d01(*, persist_ledger: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    identity = assert_autopsy_provenance()
    assert_firewalls()
    if G01_PROMOTED_OFFSET != 61000:
        raise InvalidConfigError("promoted offset drifted")
    if MT3_PROMOTED_NAMESPACE_START != 63000:
        raise InvalidConfigError("MT3 promoted namespace drifted")
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 complete-release freeze must remain blocked")
    m01_snap = snapshot_m01_artifacts()
    out = out_dir()
    if out.name == PROTECTED_M01_DIR:
        raise InvalidConfigError("refusing to write into sealed M01 directory")
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    perms = frozen_slot_permutations()
    audit = audit_intervention_semantics()
    classification_order = list(ALLOWED_CLASSES)
    registration = {
        "work_package": WORK_PACKAGE,
        "purpose": "Full-Bank Router / Slot-Intervention Failure Autopsy",
        "diagnostic_only": True,
        "does_not_train_governance": True,
        "does_not_train_fevg": True,
        "does_not_rerun_full_m01": True,
        "does_not_change_reader": True,
        "does_not_change_encode_value_scale": True,
        "does_not_change_pca": True,
        "does_not_change_alt_b": True,
        "does_not_change_cpsi_threshold": True,
        "does_not_open_61000": True,
        "does_not_use_62000_63999": True,
        "does_not_evaluate_63000": True,
        "does_not_implement_f12": True,
        "does_not_merge_branches": True,
        "does_not_repair": True,
        "does_not_regenerate_fixture": True,
        "replays_sealed_n32_m01_state_only": True,
        "branch": identity["branch"],
        "m01_evidence_commit": M01_EVIDENCE_COMMIT,
        "m01_report_commit": identity["m01_report_commit"],
        "feasibility_branch": FEASIBILITY_BRANCH,
        "feasibility_head": identity["feasibility_head"],
        "historical_0_6b_branch": G01_BRANCH,
        "historical_0_6b_head": identity["historical_0_6b_head"],
        "sealed_m01_primary": M01_CLASS_B,
        "sealed_observation": {
            "first_empty_routing_all_registered_writes": True,
            "weighted_plain_accuracy": SEALED_E_PLAIN,
            "weighted_variant_accuracy": SEALED_E_VARIANT,
            "n8_targeted_correct_slot_donor": "PASS",
            "n32_targeted_correct_slot_donor": "FAIL",
            "n32_plain": "31/32",
            "n32_wrong_valid_whole_e_donor": "PASS",
            "n32_sham": "PASS",
            "n32_erase_others": "PASS",
            "n32_untouched_slot_identity": "PASS",
            "do_not_alter_historical_classification": True,
        },
        "permutation_master_seed": PERMUTATION_MASTER_SEED,
        "n_permutations": N_PERMUTATIONS,
        "permutations": perms,
        "learned_router_sha256": EXPECTED_E01_ROUTER_SHA256,
        "learned_router_is_diagnostic_comparator_only": True,
        "do_not_train_learned_router": True,
        "do_not_adopt_learned_router": True,
        "encode_value_scale": SEALED_VALUE_SCALE,
        "allowed_classes": classification_order,
        "classification_order": classification_order,
        "backbone_pin": pin_payload(),
        "holdout_namespace": M01_HOLDOUT_NAMESPACE,
        "governing_seed_offset": GOVERNING_SEED_OFFSET,
    }
    write_json(out / "registration.json", registration)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    cfg = load_g01_d01f3_m01_config(config_path())
    if abs(cfg.writer.value_scale - SEALED_VALUE_SCALE) > 0:
        raise InvalidConfigError("writer value_scale drifted from sealed 50")
    decoder = build_qwen3_8b(cfg.chassis.backbone)
    decoder.assert_still_frozen()
    pca = load_static_projection_npy(
        r01_dir() / PCA_NPY,
        hidden_dim=QWEN3_8B_HIDDEN,
        e_dim=CANONICAL_E_DIM,
        kind=KIND_PCA_UNEMBED,
    )
    alt_b = load_static_projection_npy(
        r01_dir() / ALT_B_NPY,
        hidden_dim=QWEN3_8B_HIDDEN,
        e_dim=CANONICAL_E_DIM,
        kind=KIND_SVD_LAST_MLP,
    )
    if pca.w_down_sha256() != EXPECTED_PCA_W_DOWN:
        raise InvalidConfigError("frozen key PCA W_down hash drifted")
    if alt_b.w_down_sha256() != EXPECTED_ALT_B_W_DOWN:
        raise InvalidConfigError("frozen ALT-B W_down hash drifted")
    episode, e_pool = sealed_n32_plain_episode()
    registration["n32_plain_episode"] = {
        "n_bindings": episode.n_bindings,
        "variant": episode.variant,
        "seed": episode.seed,
        "partition": episode.partition,
        "n_probes": len(episode.probes),
        "pool_n": len(e_pool),
        "reconstructed_from_frozen_68000_generator": True,
        "fixture_not_regenerated": True,
    }
    write_json(out / "registration.json", registration)

    chassis = build_m01_chassis(cfg, decoder, pca, alt_b)
    if not isinstance(chassis.router, FirstEmptyRouter):
        raise InvalidConfigError("M01 replay chassis must start as FirstEmptyRouter")
    fe_writes = run_episode_writes(
        chassis, episode, train_router=False, optimizer=None, entropy_weight=0.0
    )
    assert chassis.state.E is not None
    fe_state = chassis.state.E.clone()
    fe_n_occ = int((fe_state.occupancy > 0).sum().item())
    fe_traces = probe_trace(chassis, episode, fe_writes, state_label="first_empty")
    fe_ordinary_fail = [row for row in fe_traces if int(row["correct"]) == 0]
    fe_ok, fe_irows = _intervention_rows(chassis, episode)
    fe_donor = targeted_donor_trace(chassis, episode, fe_writes)
    fe_targeted = next(
        (row for row in fe_irows if row.get("kind") == "targeted_correct_slot_donor"), {}
    )

    perm_csv: list[dict[str, Any]] = []
    perm_fail_sets: list[set[str]] = []
    perm_targeted_ok: list[int] = []
    perm_donor_ids: list[str | None] = []
    perm_pred_invariant = True
    perm_sem_invariant = True
    perm_int_invariant = True
    fe_pred = [int(row["baseline_prediction"]) for row in fe_traces]
    fe_sem = [int(row["write_index"]) for row in fe_traces]
    fe_retr_sem = []
    write_by_slot = {int(w["selected_slot"]): int(w["write_index"]) for w in fe_writes}
    for row in fe_traces:
        retrieved = int(row["retrieved_slot"])
        fe_retr_sem.append(write_by_slot.get(retrieved, -1))
    fe_targeted_ok = int(fe_targeted.get("ok", 0))
    perm_margin_rows: list[dict[str, Any]] = []
    for p_i, perm in enumerate(perms):
        permuted = permute_episodic(fe_state, perm)
        _set_e(chassis, permuted)
        perm_writes = []
        for row in fe_writes:
            moved = dict(row)
            moved["selected_slot"] = int(perm[int(row["selected_slot"])])
            perm_writes.append(moved)
        traces = probe_trace(chassis, episode, perm_writes, state_label=f"perm_{p_i}")
        preds = [int(row["baseline_prediction"]) for row in traces]
        sem = [int(row["write_index"]) for row in traces]
        retr = []
        slot_map = {int(w["selected_slot"]): int(w["write_index"]) for w in perm_writes}
        for row in traces:
            retr.append(slot_map.get(int(row["retrieved_slot"]), -1))
        pred_ok = preds == fe_pred
        sem_ok = retr == fe_retr_sem and sem == fe_sem
        _ok_i, i_rows = _intervention_rows(chassis, episode)
        targeted = next(
            (row for row in i_rows if row.get("kind") == "targeted_correct_slot_donor"), {}
        )
        donor = targeted_donor_trace(chassis, episode, perm_writes)
        int_ok = int(targeted.get("ok", 0)) == fe_targeted_ok
        perm_pred_invariant = perm_pred_invariant and pred_ok
        perm_sem_invariant = perm_sem_invariant and sem_ok
        perm_int_invariant = perm_int_invariant and int_ok
        fail_ids = [row["binding_id"] for row in traces if int(row["correct"]) == 0]
        perm_fail_sets.append(set(fail_ids))
        perm_targeted_ok.append(int(targeted.get("ok", 0)))
        perm_donor_ids.append(donor.get("donor_binding_identity"))
        perm_csv.append(
            {
                "perm_index": p_i,
                "perm": json.dumps(perm),
                "ordinary_n_correct": sum(int(r["correct"]) for r in traces),
                "ordinary_prediction_invariant": int(pred_ok),
                "retrieved_semantic_binding_invariant": int(sem_ok),
                "intervention_ok": int(targeted.get("ok", 0)),
                "intervention_outcome_invariant": int(int_ok),
                "donor_binding_identity": donor.get("donor_binding_identity"),
                "target_slot": donor.get("exact_slot_modified"),
                "provenance_slot": donor.get("provenance_slot"),
                "retrieval_equals_provenance": int(donor.get("retrieval_equals_provenance", 0)),
            }
        )
        if fe_ordinary_fail:
            perm_margin_rows.append(
                _margin_row(
                    traces,
                    donor,
                    state_label=f"perm_{p_i}",
                    fail_binding_id=str(fe_ordinary_fail[0]["binding_id"]),
                    intervention_ok=bool(targeted.get("ok", 0)),
                )
            )
        _set_e(chassis, fe_state)

    chassis.reset_episodic()
    router_digest = install_learned_router(chassis, e01_dir() / "router_static.pt")
    learned_writes = run_episode_writes(
        chassis, episode, train_router=False, optimizer=None, entropy_weight=0.0
    )
    assert chassis.state.E is not None
    learned_state = chassis.state.E.clone()
    learned_traces = probe_trace(chassis, episode, learned_writes, state_label="learned_router")
    _learned_ok, learned_irows = _intervention_rows(chassis, episode)
    learned_donor = targeted_donor_trace(chassis, episode, learned_writes)
    learned_csv: list[dict[str, Any]] = []
    for row in learned_traces:
        learned_csv.append(
            {
                "kind": "ordinary",
                "router": "IndependentScoreTopKRouter",
                **{k: v for k, v in row.items() if k != "state_label"},
            }
        )
    for item in learned_irows:
        learned_csv.append(
            {
                "kind": f"intervention:{item.get('kind')}",
                "router": "IndependentScoreTopKRouter",
                "ok": item.get("ok"),
                "accuracy": item.get("accuracy", item.get("ok")),
                "target_slot": item.get("target_slot"),
                "pred0": item.get("pred0"),
                "pred1": item.get("pred1"),
            }
        )
    learned_alloc = _write_map_from_rows(learned_writes)

    fe_canon, fe_canon_perm, fe_unique = canonicalize_by_write_order(fe_state, fe_writes)
    learned_canon, learned_canon_perm, learned_unique = canonicalize_by_write_order(
        learned_state, learned_writes
    )
    kv_identical = True
    slot_cmp: list[dict[str, Any]] = []
    n_cmp = int(fe_canon.keys.shape[0])
    for idx in range(n_cmp):
        key_eq = torch.equal(fe_canon.keys[idx].cpu(), learned_canon.keys[idx].cpu())
        val_eq = torch.equal(fe_canon.values[idx].cpu(), learned_canon.values[idx].cpu())
        occ_eq = torch.equal(fe_canon.occupancy[idx].cpu(), learned_canon.occupancy[idx].cpu())
        kv_identical = kv_identical and key_eq and val_eq and occ_eq
        slot_cmp.append(
            {
                "canonical_slot": idx,
                "keys_equal": bool(key_eq),
                "values_equal": bool(val_eq),
                "occupancy_equal": bool(occ_eq),
                "first_empty_key_sha256": tensor_sha256(fe_canon.keys[idx].contiguous()),
                "learned_key_sha256": tensor_sha256(learned_canon.keys[idx].contiguous()),
                "first_empty_value_sha256": tensor_sha256(fe_canon.values[idx].contiguous()),
                "learned_value_sha256": tensor_sha256(learned_canon.values[idx].contiguous()),
            }
        )
    is_permutation_only = bool(kv_identical and fe_unique and learned_unique)

    _set_e(chassis, fe_canon)
    canon_writes = []
    for row in fe_writes:
        moved = dict(row)
        moved["selected_slot"] = int(row["write_index"])
        canon_writes.append(moved)
    canon_traces = probe_trace(chassis, episode, canon_writes, state_label="canonical_write_order")
    _canon_ok, canon_irows = _intervention_rows(chassis, episode)
    canon_donor = targeted_donor_trace(chassis, episode, canon_writes)
    canon_csv: list[dict[str, Any]] = []
    for row in canon_traces:
        canon_csv.append({"kind": "ordinary", **row})
    for item in canon_irows:
        canon_csv.append(
            {
                "kind": f"intervention:{item.get('kind')}",
                "ok": item.get("ok"),
                "accuracy": item.get("accuracy", item.get("ok")),
                "target_slot": item.get("target_slot"),
            }
        )

    ordinary_fail_ids = {row["binding_id"] for row in fe_ordinary_fail}
    intervention_binding = str(fe_donor["binding_id"])
    same_probe = intervention_binding in ordinary_fail_ids
    fail_id = next(iter(ordinary_fail_ids), intervention_binding)
    learned_fail_ids = {row["binding_id"] for row in learned_traces if int(row["correct"]) == 0}
    canon_fail_ids = {row["binding_id"] for row in canon_traces if int(row["correct"]) == 0}
    learned_targeted = next(
        (row for row in learned_irows if row.get("kind") == "targeted_correct_slot_donor"), {}
    )
    canon_targeted = next(
        (row for row in canon_irows if row.get("kind") == "targeted_correct_slot_donor"), {}
    )
    ordinary_same_across = bool(
        len(ordinary_fail_ids) == 1
        and fail_id in learned_fail_ids
        and fail_id in canon_fail_ids
        and perm_fail_sets
        and all(fail_id in group for group in perm_fail_sets)
    )
    intervention_fails_across = (
        fe_targeted_ok == 0
        and int(learned_targeted.get("ok", 0)) == 0
        and int(canon_targeted.get("ok", 0)) == 0
        and bool(perm_targeted_ok)
        and all(int(flag) == 0 for flag in perm_targeted_ok)
    )
    same_across = ordinary_same_across or intervention_fails_across
    donor_changed = any(d != fe_donor.get("donor_binding_identity") for d in perm_donor_ids)
    learned_targeted_ok = bool(int(learned_targeted.get("ok", 0)) == 1)
    learned_n_correct = int(sum(int(r["correct"]) for r in learned_traces))
    fe_n_correct = int(sum(int(r["correct"]) for r in fe_traces))
    loc = classify_localization(
        permutation_ordinary_prediction_invariant=perm_pred_invariant,
        permutation_retrieved_semantic_invariant=perm_sem_invariant,
        permutation_intervention_outcome_invariant=perm_int_invariant,
        same_semantic_binding_fails_across_assignments=bool(same_across),
        retrieval_slot_equals_provenance_slot=bool(fe_donor["retrieval_equals_provenance"]),
        intervention_targets_cosine_retrieval=bool(audit["targets_cosine_retrieval_of_probe0"]),
        intervention_targets_write_order_index=bool(audit["targets_physical_write_order_index"]),
        donor_identity_changed_when_permuted=bool(donor_changed),
        learned_router_targeted_ok=learned_targeted_ok,
        first_empty_targeted_ok=bool(fe_targeted_ok == 1),
        learned_ordinary_n_correct=learned_n_correct,
        first_empty_ordinary_n_correct=fe_n_correct,
        learned_is_slot_permutation_of_first_empty=is_permutation_only,
        learned_kv_identical_after_canonicalize=kv_identical,
    )
    localization_inputs = {
        "permutation_ordinary_prediction_invariant": perm_pred_invariant,
        "permutation_retrieved_semantic_invariant": perm_sem_invariant,
        "permutation_intervention_outcome_invariant": perm_int_invariant,
        "same_semantic_binding_fails_across_assignments": bool(same_across),
        "retrieval_slot_equals_provenance_slot": bool(fe_donor["retrieval_equals_provenance"]),
        "intervention_targets_cosine_retrieval": bool(audit["targets_cosine_retrieval_of_probe0"]),
        "intervention_targets_write_order_index": bool(audit["targets_physical_write_order_index"]),
        "donor_identity_changed_when_permuted": bool(donor_changed),
        "learned_router_targeted_ok": learned_targeted_ok,
        "first_empty_targeted_ok": bool(fe_targeted_ok == 1),
        "learned_ordinary_n_correct": learned_n_correct,
        "first_empty_ordinary_n_correct": fe_n_correct,
        "learned_is_slot_permutation_of_first_empty": is_permutation_only,
        "learned_kv_identical_after_canonicalize": kv_identical,
        "ordinary_same_across_assignments": ordinary_same_across,
        "intervention_fails_across_assignments": intervention_fails_across,
    }

    failing_binding = {
        "ordinary_31_of_32_failures": fe_ordinary_fail,
        "n_ordinary_failures": len(fe_ordinary_fail),
        "targeted_donor_subject_binding_id": intervention_binding,
        "ordinary_and_targeted_are_same_probe": same_probe,
        "first_empty_probes": fe_traces,
        "sealed_n32_plain_31_32_preserved": len(fe_ordinary_fail) == 1
        and localization_inputs["first_empty_ordinary_n_correct"] == 31,
        "first_empty_n_occupied": fe_n_occ,
        "do_not_alter_historical_classification": True,
        "thresholds_unchanged": True,
    }
    write_json(out / "failing_binding_trace.json", failing_binding)
    write_json(
        out / "donor_intervention_trace.json",
        {
            "first_empty": fe_donor,
            "learned_router": learned_donor,
            "canonical": canon_donor,
            "m01_intervention_rows": fe_irows,
            "m01_intervention_ok": bool(fe_ok),
        },
    )
    _write_csv(out / "permutation_equivariance.csv", perm_csv)
    _write_csv(out / "learned_router_same_holdout.csv", learned_csv)
    write_json(
        out / "router_state_semantic_comparison.json",
        {
            "primary_question": (
                "Does the learned router actually change the semantic memory set, "
                "or merely its physical slot permutation?"
            ),
            "answer": (
                "merely_physical_slot_permutation"
                if is_permutation_only
                else "materially_different_semantic_key_value_content"
            ),
            "learned_router_sha256": router_digest,
            "learned_router_trained_this_package": False,
            "learned_router_adopted": False,
            "first_empty_n_occupied": fe_n_occ,
            "learned_n_occupied": int((learned_state.occupancy > 0).sum().item()),
            "first_empty_allocation": _write_map_from_rows(fe_writes),
            "learned_router_allocation": learned_alloc,
            "first_empty_canonical_perm_source_to_dest": fe_canon_perm,
            "learned_canonical_perm_source_to_dest": learned_canon_perm,
            "unique_slot_assignment_first_empty": fe_unique,
            "unique_slot_assignment_learned": learned_unique,
            "canonical_slot_comparison": slot_cmp,
            "kv_identical_after_canonicalize": kv_identical,
            "is_physical_permutation_only": is_permutation_only,
            "why_if_different": (
                None
                if is_permutation_only
                else (
                    "After sorting both banks by registered write order, at least one "
                    "canonical slot disagrees in key, value, or occupancy. Possible "
                    "causes are Cpsi overwrite collapsing two writes, a non-unique "
                    "router assignment, or a writer/event divergence."
                )
            ),
        },
    )
    _write_csv(out / "canonicalized_state_results.csv", canon_csv)
    margin_rows = [
        _margin_row(
            fe_traces,
            fe_donor,
            state_label="first_empty",
            fail_binding_id=fail_id,
            intervention_ok=bool(fe_targeted_ok),
        ),
        _margin_row(
            learned_traces,
            learned_donor,
            state_label="learned_router",
            fail_binding_id=fail_id,
            intervention_ok=bool(int(learned_targeted.get("ok", 0))),
        ),
        _margin_row(
            canon_traces,
            canon_donor,
            state_label="canonical_write_order",
            fail_binding_id=fail_id,
            intervention_ok=bool(
                int(
                    next(
                        (
                            row
                            for row in canon_irows
                            if row.get("kind") == "targeted_correct_slot_donor"
                        ),
                        {},
                    ).get("ok", 0)
                )
            ),
        ),
    ]
    margin_rows.extend(perm_margin_rows)
    _write_csv(out / "reader_margin_analysis.csv", margin_rows)
    audit["retrieval_equals_provenance_first_empty"] = bool(fe_donor["retrieval_equals_provenance"])
    audit["retrieval_equals_provenance_learned"] = bool(
        learned_donor["retrieval_equals_provenance"]
    )
    audit["if_index_valid_for_one_router_only"] = (
        "TARGETED_INTERVENTION_ROUTER_INDEX_CONFOUND"
        if loc["targeted_intervention_router_index_confound"]
        else "not_classified_as_index_confound"
    )
    write_json(out / "intervention_semantics_audit.json", audit)

    scientific = {
        "work_package": WORK_PACKAGE,
        "allowed_classes": list(ALLOWED_CLASSES),
        "primary": loc["primary"],
        "hits": loc["hits"],
        "classification_inputs": localization_inputs,
        "true_first_empty_router_functional_regression": loc[
            "true_first_empty_router_functional_regression"
        ],
        "physical_slot_index_dependence": loc["physical_slot_index_dependence"],
        "targeted_intervention_router_index_confound": loc[
            "targeted_intervention_router_index_confound"
        ],
        "reader_or_binding_full_capacity_robustness_failure": loc[
            "reader_or_binding_full_capacity_robustness_failure"
        ],
        "learned_router_utility_earned": loc["learned_router_utility_earned"],
        "sealed_m01_primary_unaltered": M01_CLASS_B,
        "ordinary_and_targeted_same_binding": same_probe,
        "first_empty_ordinary_n_correct": localization_inputs["first_empty_ordinary_n_correct"],
        "learned_ordinary_n_correct": localization_inputs["learned_ordinary_n_correct"],
        "canonical_ordinary_n_correct": int(sum(int(r["correct"]) for r in canon_traces)),
        "first_empty_targeted_ok": localization_inputs["first_empty_targeted_ok"],
        "learned_targeted_ok": localization_inputs["learned_router_targeted_ok"],
        "canonical_targeted_ok": bool(
            int(
                next(
                    (
                        row
                        for row in canon_irows
                        if row.get("kind") == "targeted_correct_slot_donor"
                    ),
                    {},
                ).get("ok", 0)
            )
            == 1
        ),
        "learned_is_physical_permutation_of_first_empty": is_permutation_only,
        "do_not_infer_utility_from_label_learned_router": True,
        "trained_governance": False,
        "trained_fevg": False,
        "repaired": False,
        "opened_61000": False,
        "evaluated_63000": False,
        "m01_evidence_commit": M01_EVIDENCE_COMMIT,
        "m01_report_commit": identity["m01_report_commit"],
    }
    write_json(out / "scientific_localization.json", scientific)
    write_json(out / "next_stage_readiness.json", next_stage_for(loc["primary"]))

    wall = time.perf_counter() - t0
    peak = _peak_alloc_bytes()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    resource = {
        "accelerator_hours": wall / 3600.0,
        "wall_time_s": wall,
        "peak_vram_bytes": peak,
        "gpu_name": gpu_name,
        "charged_usd_status": CHARGED_STATUS_PENDING,
        "charged_usd_not_estimated": True,
        "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "subsequent_charged_usd_status": "pending_user_observed_billing",
        "prior_8_12_reconciliation_already_recorded": True,
        "new_accounting_reconciliation": False,
        "hard_stop_usd": HARD_STOP_USD,
        "remaining_authorization_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
        "backbone_frozen_count": decoder.parameter_counts()["frozen"],
        "backbone_trainable_count": decoder.parameter_counts()["trainable"],
    }
    write_json(out / "resource_snapshot.json", resource)
    summary = {
        "work_package": WORK_PACKAGE,
        "primary": loc["primary"],
        "sealed_m01_primary": M01_CLASS_B,
        "ordinary_and_targeted_same_binding": same_probe,
        "learned_is_physical_permutation_of_first_empty": is_permutation_only,
        "learned_router_utility_earned": loc["learned_router_utility_earned"],
        "trained_governance": False,
        "trained_fevg": False,
        "repaired": False,
        "reran_m01": False,
        "opened_61000": False,
        "f12_implemented": False,
        "accelerator_hours": wall / 3600.0,
        "wall_time_s": wall,
        "last_user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "m01_evidence_commit": M01_EVIDENCE_COMMIT,
        "m01_report_commit": identity["m01_report_commit"],
        "out_dir": str(out),
    }
    write_json(out / "summary.json", summary)
    records = [file_record(out / name, git_tracked=True) for name in REQUIRED_ARTIFACTS[:-1]]
    write_manifest(
        out / "manifest.json",
        records,
        work_package=WORK_PACKAGE,
        status=loc["primary"],
        trained_fevg=False,
        selective_pass_claimed=False,
    )
    verify_sealed(m01_snap, M01_REQUIRED_ARTIFACTS, artifacts_dir() / M01_DIR_NAME)
    decoder.assert_still_frozen()
    _free_cuda()
    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package=WORK_PACKAGE,
                description=(
                    "G01-D01F3-M01-D01 local Qwen3-8B router/slot-intervention autopsy; "
                    "USD not estimated"
                ),
                accelerator_hours=wall / 3600.0,
                peak_vram_bytes=peak,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    return {"summary": summary, "out_dir": str(out), "localization": scientific}


def main() -> int:
    payload = run_g01_d01f3_m01_d01()
    print(json.dumps({"ok": True, "primary": payload["summary"]["primary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
