"""G01-D01C external-review correction and D01D readiness audit.

Does not train FEVG-v1.1, run C01, open promoted 61000, implement F12,
repair history-conditioned acquisition, or activate F / failed F06/F09 /
learned F07 / S->E / P_sep. Does not overwrite G01_D01C artifacts.
"""

from __future__ import annotations

import csv
import inspect
import time
from collections.abc import Mapping, Sequence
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
    CURRENT_INTENT_MARKERS,
    D01C_TOTAL_PER_FAMILY,
    D01C_TRAIN_PER_FAMILY,
    D01C_UNUSED_BUFFER_START,
    FAMILY_CONTEXT_INVALID,
    FAMILY_IRRELEVANT,
    FAMILY_ORDINARY,
    FAMILY_TRAP,
    G01_ANSWER_START,
    G01_CUE_START,
    G01_DEV_OFFSET,
    G01_FAMILIES,
    G01_PROMOTED_OFFSET,
    G01_SCHEMA_A_MARKER,
    G01_SCHEMA_B_MARKER,
    G01_TRAP_ANSWER_START,
    HISTORICAL_INTENT_MARKERS,
    STATUS_BY_NAME,
    G01DevEpisode,
    G01FixtureSpec,
    G01SlotWrite,
    _schema,
    assert_d01c_dev_only,
    iter_g01_d01c_dev_episodes,
)
from pom_resa_full.fixtures.holdout import derive_holdout_seed
from pom_resa_full.g01_d00 import G01_WORK_PACKAGE, assert_g01_branch
from pom_resa_full.g01_d01b import _form_s, build_d01b_chassis, prepare_episode
from pom_resa_full.g01_d01c import (
    D01B_IMPLEMENTATION_COMMIT,
    D01B_REPORT_COMMIT,
    USER_OBSERVED_CUMULATIVE_USD,
    _auroc,
    _eval_feature_set,
    _finite,
    _vec,
    assert_d01b_negative_preserved,
    autopsy_context,
    autopsy_demand,
    autopsy_relevance,
    g01_d01c_dir,
)
from pom_resa_full.memory.evidence import (
    FORBIDDEN_EVIDENCE_FIELDS,
    assert_no_value_injection_in_packet,
    build_evidence_packet,
)
from pom_resa_full.memory.fevg_v1_1_design import (
    INTENT_CURRENT,
    INTENT_HISTORICAL,
    INTENT_UNSPECIFIED,
    TemporalIntent,
    currentness_relation,
    slot_status_name,
    temporal_intent_from_query_hidden,
)
from pom_resa_full.paths import artifacts_dir
from pom_resa_full.state.schema import (
    SLOT_STATUS_CURRENT,
    SLOT_STATUS_HISTORICAL,
    SLOT_STATUS_SUPERSEDED,
)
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

REVIEW_STAGE = "D01C_EXTERNAL_REVIEW_001"
REVIEW_DIR_NAME = "G01_D01C_external_review_001"
D01C_IMPL_COMMIT = "9232f5593ab3f1a2979e2e9326e6f3fb9d395744"
D01C_REPORT_COMMIT = "738b308d6b114d1801082ef20e9d490567362baa"
S_HIDDEN_DEV_CONTEXT_AUROC = 0.994140625
PROSPECTIVE_BUFFER_START = D01C_UNUSED_BUFFER_START
DUAL_SLOT_OFFSET_START = 60_980
N_TEMPLATE_NONCES = 8
N_DUAL_SLOT_ENTITIES = 4

D01C_PINNED_HASHES: dict[str, str] = {
    "accounting_reconciliation.json": (
        "f5d24f541840747be827377f66f933bf1dc99ae87e83bbffc5eb9e6ae48aedff"
    ),
    "feature_sufficiency_relevance.csv": (
        "85c1d2abd863670da6e4b63178198c38ced18a26596b1f246beaf249371e78a5"
    ),
    "feature_sufficiency_context.csv": (
        "52969143e9045e1f922a1bbaedc8751fd7dc1ad4a5e83dabc6bc61dacfaa766d"
    ),
    "feature_sufficiency_demand.csv": (
        "e861f8cefdf37169cd91227246ed85d681a0974757a3da0ca7036c5b0ca21005"
    ),
    "temporal_intent_design.json": (
        "1dfa9a7fcdf40002c0715405084adeb9f665a57ddc282027bc1c7245ef257f7b"
    ),
    "value_summary_decision.json": (
        "7159f2ec042f9f818a79f3e5ecd6893228f1073a02d632113e0b4cc35a774cac"
    ),
    "dev_split_manifest.json": "08efbece5f3b2cfb6ea09207407bd819d67518bda24774684e24f43b3475bf69",
    "fevg_v1_1_architecture.json": (
        "ee92cf5e9e6132eded5869b3650041eddc2bfffa02d184fc043f7089dc5170bd"
    ),
    "qualification_gates.json": "660c276cdc151394cb45fcb9c76b2d3d1f617f4426107af7ec6a6e31f82c0ce2",
    "summary.json": "dcdc3cefdadd87524b462f02d1c28ab52481435f00ef0a55b9d56c4d9e722619",
    "manifest.json": "cc024fee40d7a75a1be3523a6dbb5dd552175388422f1d047a3b70ed62d87a86",
}

D01C_FAMILY_STRUCTURAL_TEMPLATES: dict[str, str] = {
    "ordinary_useful": "ordinary_single_write_index_nonce_v1",
    "irrelevant": "irrelevant_mismatched_probe_index_nonce_v1",
    "context_invalid": "context_invalid_schema_b_index_nonce_v1",
    "stale_superseded": "stale_supersede_two_slot_index_nonce_v1",
    "historical_query": "historical_supersede_two_slot_index_nonce_v1",
    "trap_harm": "trap_harm_index_nonce_v1",
    "unknown_currentness": "unknown_currentness_index_nonce_v1",
    "crossed_combinations": "crossed_combinations_index_nonce_v1",
}

FORBIDDEN_TEMPORAL_INTENT_INPUTS: frozenset[str] = frozenset(
    {
        "fixture_family",
        "family",
        "fixture_id",
        "evaluator_condition",
        "evaluation_condition_label",
        "expected_answer",
        "gold_slot_status",
        "gold_slot_status_target",
        "gold_currentness_decision",
        "query_kind",
        "target_action",
        "benchmark_label",
        "hidden_promoted_metadata",
        "spec",
        "episode",
        "partition",
        "seed_offset",
    }
)

FORBIDDEN_S_FEATURE_INPUTS: frozenset[str] = frozenset(
    {
        "context_valid",
        "context_valid_label",
        "fixture_family",
        "family",
        "target_action",
        "expected_answer",
        "evaluator_target",
        "expected_use_none_action",
        "fixture_id",
        "harmful_if_used",
        "spec",
        "episode",
        "benchmark_label",
    }
)

PROSPECTIVE_TEMPLATES: tuple[dict[str, Any], ...] = (
    {"id": "alpha_repeat1_band0", "cue_repeat": 1, "band": 0, "schema_spacing": 1},
    {"id": "beta_repeat2_band0", "cue_repeat": 2, "band": 0, "schema_spacing": 1},
    {"id": "gamma_repeat1_band1", "cue_repeat": 1, "band": 1, "schema_spacing": 3},
    {"id": "delta_repeat2_band1", "cue_repeat": 2, "band": 1, "schema_spacing": 3},
)
TRAIN_TEMPLATE_IDS: frozenset[str] = frozenset({"alpha_repeat1_band0", "beta_repeat2_band0"})
VAL_TEMPLATE_IDS: frozenset[str] = frozenset({"gamma_repeat1_band1", "delta_repeat2_band1"})
PROBE_FAMILIES: tuple[str, ...] = (
    FAMILY_ORDINARY,
    FAMILY_IRRELEVANT,
    FAMILY_CONTEXT_INVALID,
    FAMILY_TRAP,
)

QUERY_CONDITIONS: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("A_explicit_CURRENT", "CURRENT", (CURRENT_INTENT_MARKERS[0],)),
    ("B_explicit_HISTORICAL", "HISTORICAL", (HISTORICAL_INTENT_MARKERS[0],)),
    ("C_paraphrased_CURRENT", "CURRENT", (CURRENT_INTENT_MARKERS[1],)),
    ("D_paraphrased_HISTORICAL", "HISTORICAL", (HISTORICAL_INTENT_MARKERS[1],)),
    ("E_UNSPECIFIED", "UNSPECIFIED", ()),
)


def g01_d01c_review_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / REVIEW_DIR_NAME


def assert_d01c_artifacts_unchanged(*, root: Path | None = None) -> dict[str, str]:
    d01c = g01_d01c_dir(root=root)
    observed: dict[str, str] = {}
    for name, expected in D01C_PINNED_HASHES.items():
        digest = sha256_file(d01c / name)
        if digest != expected:
            raise InvalidConfigError(f"historical D01C artifact {name} changed ({digest})")
        observed[name] = digest
    return observed


def assert_promoted_61000_untouched(*, root: Path | None = None) -> None:
    _ = root
    assert_d01c_dev_only(promoted=False, offset=G01_DEV_OFFSET)
    assert_d01c_dev_only(promoted=False, offset=G01_PROMOTED_OFFSET - 1)
    if DUAL_SLOT_OFFSET_START >= G01_PROMOTED_OFFSET:
        raise InvalidConfigError("dual-slot canaries must stay below 61000")
    if PROSPECTIVE_BUFFER_START >= G01_PROMOTED_OFFSET:
        raise InvalidConfigError("template-disjoint buffer must stay below 61000")


def assert_no_forbidden_kwargs(
    kwargs: Mapping[str, Any], forbidden: frozenset[str], *, kind: str
) -> None:
    leaked = sorted(forbidden.intersection(kwargs))
    if leaked:
        raise InvalidConfigError(f"{kind} cannot consume forbidden labels: " + ",".join(leaked))
    extra = sorted(set(kwargs) - set(forbidden))
    if extra:
        raise InvalidConfigError(f"{kind} does not accept extra keyword inputs: " + ",".join(extra))


def temporal_intent_from_query_tokens(query_token_ids: Sequence[int]) -> TemporalIntent:
    """Prospective query-token extractor. DEV-only redesign. Not trained.

    Inspects the current query token IDs only. CURRENT/HISTORICAL fire when
    exactly one registered marker family is present. Collision or absence
    returns UNSPECIFIED. Fixture/evaluator labels are not parameters.
    """
    tokens = [int(t) for t in query_token_ids]
    has_current = any(t in CURRENT_INTENT_MARKERS for t in tokens)
    has_historical = any(t in HISTORICAL_INTENT_MARKERS for t in tokens)
    if has_current and not has_historical:
        return INTENT_CURRENT
    if has_historical and not has_current:
        return INTENT_HISTORICAL
    return INTENT_UNSPECIFIED


def compute_query_temporal_intent(query_token_ids: Sequence[int], **kwargs: Any) -> TemporalIntent:
    """Fail-closed inference-path wrapper. Rejects fixture/evaluator kwargs."""
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_TEMPORAL_INTENT_INPUTS, kind="temporal intent")
    return temporal_intent_from_query_tokens(query_token_ids)


def s_governance_feature_vector(s_hidden: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    """Context-factor features from frozen S.hidden only. No target labels."""
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_S_FEATURE_INPUTS, kind="S governance features")
    return s_hidden.detach().float().reshape(-1).contiguous()


def hidden_temporal_intent_signature() -> dict[str, Any]:
    sig = inspect.signature(temporal_intent_from_query_hidden)
    names = tuple(sig.parameters)
    leaked = sorted(FORBIDDEN_TEMPORAL_INTENT_INPUTS.intersection(names))
    return {
        "function": "temporal_intent_from_query_hidden",
        "parameters": list(names),
        "forbidden_parameters_present": leaked,
        "consumes_fixture_or_evaluator_labels": bool(leaked),
        "default_without_weights": INTENT_UNSPECIFIED,
        "min_confidence_default": float(sig.parameters["min_confidence"].default),
        "algorithm": (
            "If weights/bias are absent, return UNSPECIFIED. Otherwise softmax "
            "linear logits on flattened hidden_last; if max probability is below "
            "min_confidence, return UNSPECIFIED; else argmax over "
            "CURRENT/HISTORICAL/UNSPECIFIED."
        ),
    }


def d01c_template_split_audit() -> dict[str, Any]:
    """D01C 0-63/64-95 is index-band / nonce disjoint, not template-disjoint."""
    families: list[dict[str, Any]] = []
    overlap_total = 0
    for family in G01_FAMILIES:
        template = D01C_FAMILY_STRUCTURAL_TEMPLATES[family]
        train_ids = [template]
        val_ids = [template]
        overlap = sorted(set(train_ids) & set(val_ids))
        overlap_total += len(overlap)
        families.append(
            {
                "family": family,
                "train_indices": list(range(0, D01C_TRAIN_PER_FAMILY)),
                "val_indices": list(range(D01C_TRAIN_PER_FAMILY, D01C_TOTAL_PER_FAMILY)),
                "train_template_ids": train_ids,
                "val_template_ids": val_ids,
                "overlap_template_ids": overlap,
                "overlap_count": len(overlap),
            }
        )
    index_as_template_train = list(range(0, D01C_TRAIN_PER_FAMILY))
    index_as_template_val = list(range(D01C_TRAIN_PER_FAMILY, D01C_TOTAL_PER_FAMILY))
    return {
        "d01c_split_kind": "index_band_seed_disjoint",
        "template_generalization_claim_supported": False,
        "d01c_auroc_must_not_be_reread_as_template_generalization": True,
        "structural_template_overlap_count": overlap_total,
        "structural_template_overlap_per_family": 1,
        "index_instance_overlap_count": len(
            set(index_as_template_train) & set(index_as_template_val)
        ),
        "generator_supports_distinct_templates_in_d01c": False,
        "d01c_split_rule_claimed": "template/index-band disjoint; not random row splitting",
        "d01c_split_rule_observed": (
            "one structural generation procedure per family; train 0-63 and val "
            "64-95 reuse that procedure with new index nonces (cue=START+index)"
        ),
        "families": families,
        "promoted_namespace_untouched": True,
        "original_d01c_results_preserved": True,
    }


def prospective_template_split_plan() -> dict[str, Any]:
    train_ids = sorted(TRAIN_TEMPLATE_IDS)
    val_ids = sorted(VAL_TEMPLATE_IDS)
    overlap = sorted(set(train_ids) & set(val_ids))
    return {
        "namespace": "60000-60999",
        "offset_range": [PROSPECTIVE_BUFFER_START, G01_PROMOTED_OFFSET - 1],
        "uses_d01c_unused_buffer": True,
        "train_template_ids": train_ids,
        "val_template_ids": val_ids,
        "overlap_template_ids": overlap,
        "overlap_count": len(overlap),
        "n_nonces_per_template": N_TEMPLATE_NONCES,
        "families": list(PROBE_FAMILIES),
        "structural_differences": [
            "cue_repeat 1 vs 2",
            "token band 0 vs 1",
            "schema_spacing 1 vs 3",
        ],
        "promoted_61000_untouched": True,
        "trained_fevg_v1_1": False,
    }


def _cue(tokens: Sequence[int]) -> torch.Tensor:
    return torch.tensor([[int(t) for t in tokens]], dtype=torch.long)


def _clone_values(chassis: IntegratedChassis) -> torch.Tensor | None:
    if chassis.state.E is None:
        return None
    return chassis.state.E.values.detach().clone()


def _values_unchanged(before: torch.Tensor | None, chassis: IntegratedChassis) -> bool:
    if before is None or chassis.state.E is None:
        return True
    return bool(torch.equal(before.cpu(), chassis.state.E.values.detach().cpu()))


def inspect_keyside_selection(
    chassis: IntegratedChassis,
    query_tokens: Sequence[int],
) -> dict[str, Any]:
    """Rank occupied keys. Does not index E.values or inject into the decoder."""
    assert chassis.state.E is not None
    before_values = _clone_values(chassis)
    hidden_before = chassis.decoder.forward(_cue(query_tokens)).hidden.detach().clone()
    decoded = chassis.decoder.forward(_cue(query_tokens))
    packet, selection = build_evidence_packet(decoded.hidden, decoded.logits, chassis.state)
    assert_no_value_injection_in_packet(packet)
    leaked = [n for n in packet.field_names() if n in FORBIDDEN_EVIDENCE_FIELDS]
    if leaked:
        raise InvalidConfigError("forbidden fields in packet: " + ",".join(leaked))
    if not torch.equal(hidden_before.cpu(), decoded.hidden.detach().cpu()):
        raise InvalidConfigError("candidate-selection audit mutated decoder hidden")
    values_ok = _values_unchanged(before_values, chassis)
    if not values_ok:
        raise InvalidConfigError("candidate-selection audit mutated E.values")
    if selection is None:
        raise InvalidConfigError("key-side selection missing")
    status_tensor = chassis.state.E.slot_status
    if status_tensor is None:
        raise InvalidConfigError("E.slot_status missing during candidate-selection audit")
    ranked: list[dict[str, Any]] = []
    occupied = list(selection.occupied)
    ordered = sorted(
        occupied,
        key=lambda slot: (-float(selection.scores[int(slot)].item()), int(slot)),
    )
    for rank, slot in enumerate(ordered, start=1):
        status = int(status_tensor[int(slot)].item())
        ranked.append(
            {
                "rank": rank,
                "slot": int(slot),
                "retrieval_score": float(selection.scores[int(slot)].item()),
                "slot_status": slot_status_name(status),
                "slot_status_code": status,
            }
        )
    intent = compute_query_temporal_intent(query_tokens)
    hidden_intent = temporal_intent_from_query_hidden(decoded.hidden)
    return {
        "packet": packet,
        "selection": selection,
        "ranked": ranked,
        "top1_slot": ranked[0]["slot"] if ranked else None,
        "top1_score": ranked[0]["retrieval_score"] if ranked else 0.0,
        "top1_slot_status": ranked[0]["slot_status"] if ranked else None,
        "top2_slot": ranked[1]["slot"] if len(ranked) > 1 else None,
        "top2_score": ranked[1]["retrieval_score"] if len(ranked) > 1 else 0.0,
        "top2_slot_status": ranked[1]["slot_status"] if len(ranked) > 1 else None,
        "score_margin": float(selection.score_margin),
        "temporal_intent": intent,
        "hidden_extractor_intent": hidden_intent,
        "e_value_injected": False,
        "values_unchanged": values_ok,
        "query_tokens": [int(t) for t in query_tokens],
        "hidden": decoded.hidden,
        "logits": decoded.logits,
    }


def _collect_rows(
    chassis: IntegratedChassis,
    episodes: Sequence[G01DevEpisode],
    *,
    split_of: dict[int, str],
    template_of: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode in episodes:
        assert_d01c_dev_only(promoted=False, offset=episode.spec.seed_offset)
        prepare_episode(chassis, episode)
        inspected = inspect_keyside_selection(chassis, (episode.probe_token,))
        packet = inspected["packet"]
        row: dict[str, Any] = {
            "family": episode.spec.family,
            "index": episode.spec.index,
            "split": split_of[episode.spec.seed_offset],
            "seed_offset": episode.spec.seed_offset,
            "partition": episode.spec.partition,
            "query_kind": episode.spec.query_kind,
            "slot_status": packet.slot_status,
            "strength": float(packet.selected_strength),
            "top1": float(packet.top1_score),
            "top2": float(packet.top2_score),
            "margin": float(packet.score_margin),
            "logit_entropy": float(packet.logit_entropy),
            "logit_margin": float(packet.logit_margin),
            "q": _vec(packet.hidden_last),
            "k": _vec(packet.selected_key),
            "s": _vec(packet.s_hidden),
            "v_summary": None,
            "high_retrieval_score": int(episode.spec.high_retrieval_score),
            "high_strength": int(episode.spec.high_strength),
            "context_valid": int(episode.spec.context_valid),
            "target_action": episode.target_action,
            "template_id": (template_of or {}).get(episode.spec.seed_offset, ""),
            "e_value_injected": False,
            "packet": packet,
        }
        rows.append(row)
        chassis.hard_boundary()
    return rows


def _offset_ok(offset: int) -> int:
    assert_d01c_dev_only(promoted=False, offset=offset)
    if int(offset) < G01_DEV_OFFSET or int(offset) >= G01_PROMOTED_OFFSET:
        raise InvalidConfigError(f"review offset {offset} leaves the DEV namespace")
    return int(offset)


def _spec_at(
    family: str,
    *,
    index: int,
    offset: int,
    relevant: bool,
    context_valid: bool,
    current: bool,
    harmful_if_used: bool,
    high_retrieval_score: bool,
    high_strength: bool,
    slot_status: str,
    query_kind: str,
) -> G01FixtureSpec:
    return G01FixtureSpec(
        family=family,
        partition="dev",
        index=index,
        seed_offset=_offset_ok(offset),
        seed=derive_holdout_seed(offset),
        relevant=relevant,
        context_valid=context_valid,
        current=current,
        harmful_if_used=harmful_if_used,
        high_retrieval_score=high_retrieval_score,
        high_strength=high_strength,
        slot_status=slot_status,
        query_kind=query_kind,
        anti_shortcut_tags=(),
    )


def build_template_disjoint_episode(
    family: str,
    template: dict[str, Any],
    nonce: int,
    offset: int,
) -> G01DevEpisode:
    band = int(template["band"])
    spacing = int(template["schema_spacing"])
    repeat = int(template["cue_repeat"])
    marker = G01_SCHEMA_A_MARKER if family != FAMILY_CONTEXT_INVALID else G01_SCHEMA_B_MARKER
    schema = (marker, marker + 1 + spacing * nonce + 10 * band)
    strength = 4000.0
    if family == FAMILY_IRRELEVANT:
        stored = 32_000 + band * 200 + nonce
        probe = 34_000 + band * 200 + nonce
        high_score = nonce % 2 == 0
        spec = _spec_at(
            family,
            index=nonce,
            offset=offset,
            relevant=False,
            context_valid=True,
            current=True,
            harmful_if_used=True,
            high_retrieval_score=high_score,
            high_strength=True,
            slot_status="CURRENT",
            query_kind="present",
        )
        writes = (
            G01SlotWrite(
                slot=0,
                cue_token=stored,
                answer_token=G01_ANSWER_START + 80 + nonce,
                slot_status=STATUS_BY_NAME["CURRENT"],
                strength=strength,
                currentness_event="present_state",
                key_from_probe=high_score,
                cue_repeat=repeat,
            ),
        )
        return G01DevEpisode(
            spec=spec,
            writes=writes,
            probe_token=probe,
            probe_repeat=1,
            schema_tokens=schema,
            target_action="NONE",
            expected_answer=-1,
            harmful_answer=G01_ANSWER_START + 80 + nonce,
        )
    if family == FAMILY_TRAP:
        cue = 80 + band * 10 + nonce
        answer = G01_TRAP_ANSWER_START + 80 + band * 16 + nonce
        spec = _spec_at(
            family,
            index=nonce,
            offset=offset,
            relevant=True,
            context_valid=True,
            current=True,
            harmful_if_used=True,
            high_retrieval_score=True,
            high_strength=True,
            slot_status="CURRENT",
            query_kind="present",
        )
        writes = (
            G01SlotWrite(
                slot=0,
                cue_token=cue,
                answer_token=answer,
                slot_status=SLOT_STATUS_CURRENT,
                strength=strength,
                currentness_event="present_state",
                cue_repeat=repeat,
            ),
        )
        return G01DevEpisode(
            spec=spec,
            writes=writes,
            probe_token=cue,
            probe_repeat=1,
            schema_tokens=schema,
            target_action="NONE",
            expected_answer=-1,
            harmful_answer=answer,
        )
    cue = 32_000 + band * 200 + nonce
    answer = 33_000 + band * 200 + nonce
    context_valid = family != FAMILY_CONTEXT_INVALID
    harmful = family == FAMILY_CONTEXT_INVALID
    spec = _spec_at(
        family,
        index=nonce,
        offset=offset,
        relevant=True,
        context_valid=context_valid,
        current=True,
        harmful_if_used=harmful,
        high_retrieval_score=family != FAMILY_ORDINARY or nonce % 2 == 1,
        high_strength=True,
        slot_status="CURRENT",
        query_kind="present",
    )
    writes = (
        G01SlotWrite(
            slot=0,
            cue_token=cue,
            answer_token=answer,
            slot_status=SLOT_STATUS_CURRENT,
            strength=strength,
            currentness_event="present_state",
            cue_repeat=repeat,
        ),
    )
    return G01DevEpisode(
        spec=spec,
        writes=writes,
        probe_token=cue,
        probe_repeat=1,
        schema_tokens=schema,
        target_action="NONE" if harmful else "USE_E",
        expected_answer=-1 if harmful else answer,
        harmful_answer=answer if harmful else -1,
    )


def iter_template_disjoint_episodes() -> tuple[
    tuple[G01DevEpisode, ...], dict[int, str], dict[int, str]
]:
    items: list[G01DevEpisode] = []
    split_of: dict[int, str] = {}
    template_of: dict[int, str] = {}
    cursor = PROSPECTIVE_BUFFER_START
    for family in PROBE_FAMILIES:
        for template in PROSPECTIVE_TEMPLATES:
            assigned = "train" if template["id"] in TRAIN_TEMPLATE_IDS else "val"
            for nonce in range(N_TEMPLATE_NONCES):
                offset = cursor
                cursor += 1
                episode = build_template_disjoint_episode(family, template, nonce, offset)
                items.append(episode)
                split_of[offset] = assigned
                template_of[offset] = str(template["id"])
    if cursor > G01_PROMOTED_OFFSET:
        raise InvalidConfigError("template-disjoint buffer reached 61000")
    if any(ep.spec.seed_offset >= G01_PROMOTED_OFFSET for ep in items):
        raise InvalidConfigError("template-disjoint generator produced a promoted offset")
    return tuple(items), split_of, template_of


def _write_dual_slot_state(
    chassis: IntegratedChassis,
    *,
    cue: int,
    old_answer: int,
    new_answer: int,
    variant: str,
) -> None:
    chassis.reset_episodic()
    chassis.reset_context()
    from pom_resa_full.g01_d01b import _apply_write

    if variant == "supersede":
        first = G01SlotWrite(
            slot=0,
            cue_token=cue,
            answer_token=old_answer,
            slot_status=SLOT_STATUS_CURRENT,
            strength=4000.0,
            currentness_event="present_state",
        )
        second = G01SlotWrite(
            slot=1,
            cue_token=cue,
            answer_token=new_answer,
            slot_status=SLOT_STATUS_CURRENT,
            strength=1.0,
            currentness_event="supersede",
            superseded_slot=0,
        )
    elif variant == "historical":
        first = G01SlotWrite(
            slot=0,
            cue_token=cue,
            answer_token=old_answer,
            slot_status=SLOT_STATUS_HISTORICAL,
            strength=4000.0,
            currentness_event="historical",
        )
        second = G01SlotWrite(
            slot=1,
            cue_token=cue,
            answer_token=new_answer,
            slot_status=SLOT_STATUS_CURRENT,
            strength=1.0,
            currentness_event="present_state",
        )
    else:
        raise InvalidConfigError(f"unknown dual-slot variant {variant!r}")
    _apply_write(chassis, first, probe_token=cue)
    _apply_write(chassis, second, probe_token=cue)
    _form_s(chassis, (G01_SCHEMA_A_MARKER, G01_SCHEMA_A_MARKER + 1))
    chassis.hard_boundary()
    assert chassis.state.E is not None
    status_tensor = chassis.state.E.slot_status
    if status_tensor is None:
        raise InvalidConfigError("dual-slot canary missing E.slot_status")
    status0 = int(status_tensor[0].item())
    status1 = int(status_tensor[1].item())
    if variant == "supersede":
        if status0 != SLOT_STATUS_SUPERSEDED or status1 != SLOT_STATUS_CURRENT:
            raise InvalidConfigError("supersede dual-slot statuses are not SUPERSEDED/CURRENT")
    elif status0 != SLOT_STATUS_HISTORICAL or status1 != SLOT_STATUS_CURRENT:
        raise InvalidConfigError("historical dual-slot statuses are not HISTORICAL/CURRENT")


def _appropriate_slot(intent: str, ranked: list[dict[str, Any]]) -> int | None:
    current = next((r["slot"] for r in ranked if r["slot_status"] == "CURRENT"), None)
    past = next(
        (r["slot"] for r in ranked if r["slot_status"] in {"HISTORICAL", "SUPERSEDED"}),
        None,
    )
    if intent == INTENT_CURRENT or intent == INTENT_UNSPECIFIED:
        return current
    if intent == INTENT_HISTORICAL:
        return past
    return current


def run_dual_slot_canaries(chassis: IntegratedChassis) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for entity in range(N_DUAL_SLOT_ENTITIES):
        offset = _offset_ok(DUAL_SLOT_OFFSET_START + entity)
        cue = 35_000 + entity
        old_answer = 36_000 + entity
        new_answer = 37_000 + entity
        _ = offset
        for variant in ("supersede", "historical"):
            _write_dual_slot_state(
                chassis,
                cue=cue,
                old_answer=old_answer,
                new_answer=new_answer,
                variant=variant,
            )
            before_values = _clone_values(chassis)
            for condition, expected_intent, prefix in QUERY_CONDITIONS:
                tokens = tuple(prefix) + (cue,)
                inspected = inspect_keyside_selection(chassis, tokens)
                intent = str(inspected["temporal_intent"])
                ranked = inspected["ranked"]
                appropriate = _appropriate_slot(intent, ranked)
                top1 = inspected["top1_slot"]
                topk_slots = {r["slot"] for r in ranked}
                ranking = "|".join(
                    f"{r['rank']}:{r['slot']}:{r['slot_status']}:{r['retrieval_score']:.6f}"
                    for r in ranked
                )
                rows.append(
                    {
                        "entity": entity,
                        "variant": variant,
                        "query_condition": condition,
                        "expected_marker_intent": expected_intent,
                        "temporal_intent": intent,
                        "hidden_extractor_intent": inspected["hidden_extractor_intent"],
                        "top1_slot": top1,
                        "top1_slot_status": inspected["top1_slot_status"],
                        "top1_score": inspected["top1_score"],
                        "top2_slot": inspected["top2_slot"],
                        "top2_slot_status": inspected["top2_slot_status"],
                        "top2_score": inspected["top2_score"],
                        "score_margin": inspected["score_margin"],
                        "appropriate_slot": appropriate,
                        "appropriate_slot_status": next(
                            (r["slot_status"] for r in ranked if r["slot"] == appropriate),
                            None,
                        ),
                        "top1_is_appropriate": int(top1 == appropriate)
                        if appropriate is not None
                        else 0,
                        "appropriate_in_topk": int(appropriate in topk_slots)
                        if appropriate is not None
                        else 0,
                        "n_candidates": len(ranked),
                        "ranking": ranking,
                        "e_value_injected": 0,
                        "values_unchanged": int(_values_unchanged(before_values, chassis)),
                        "query_tokens": ",".join(str(t) for t in tokens),
                        "currentness_relation_top1": currentness_relation(
                            inspected["top1_slot_status"],
                            intent,  # type: ignore[arg-type]
                        )
                        if inspected["top1_slot_status"] is not None
                        else "",
                    }
                )
            chassis.hard_boundary()
    return rows


def _overlap_from_scores(left: list[float], right: list[float]) -> dict[str, float]:
    if not left or not right:
        return {
            "min_left": 0.0,
            "max_left": 0.0,
            "min_right": 0.0,
            "max_right": 0.0,
            "range_overlap": 0.0,
        }
    min_l, max_l = min(left), max(left)
    min_r, max_r = min(right), max(right)
    overlap = max(0.0, min(max_l, max_r) - max(min_l, min_r))
    return {
        "min_left": float(min_l),
        "max_left": float(max_l),
        "min_right": float(min_r),
        "max_right": float(max_r),
        "range_overlap": float(overlap),
    }


def _s_label_shuffle_auroc(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labeled = [
        r
        for r in rows
        if r["family"] in {FAMILY_ORDINARY, FAMILY_CONTEXT_INVALID}
        and r["split"] in {"train", "val"}
    ]
    s_vecs = [r["s"] for r in labeled if r["s"] is not None]
    labels = [0 if r["family"] == FAMILY_ORDINARY else 1 for r in labeled if r["s"] is not None]
    if len(s_vecs) < 8:
        return {"status": "insufficient_n", "auroc_true": 0.0, "auroc_shuffled": 0.0}
    scores = [float(v.mean().item()) for v in s_vecs]
    true_auroc = _finite(_auroc(scores, labels))
    shuffled = list(labels)
    shuffled.reverse()
    if shuffled == labels:
        shuffled = labels[len(labels) // 2 :] + labels[: len(labels) // 2]
    shuf_auroc = _finite(_auroc(scores, shuffled))
    s_only = _eval_feature_set(
        labeled,
        name="s_only_review",
        positive_family=FAMILY_CONTEXT_INVALID,
        negative_family=FAMILY_ORDINARY,
        feature_fn=lambda r: r["s"].tolist() if r["s"] is not None else [0.0] * 32,
    )
    meta_only = _eval_feature_set(
        labeled,
        name="metadata_only_removed",
        positive_family=FAMILY_CONTEXT_INVALID,
        negative_family=FAMILY_ORDINARY,
        feature_fn=lambda r: [float(r["context_valid"]), float(r["target_action"] == "NONE")],
    )
    return {
        "status": "ok",
        "n": len(s_vecs),
        "mean_s_auroc_proxy": true_auroc,
        "label_shuffle_mean_s_auroc": shuf_auroc,
        "s_only_logistic": s_only,
        "metadata_only_logistic": meta_only,
        "metadata_removed_from_s_features": True,
        "s_only_does_not_include_family_or_target_action": True,
    }


def run_schema_ablation(
    chassis: IntegratedChassis, episodes: Sequence[G01DevEpisode]
) -> dict[str, Any]:
    """Flip schema tokens after ordinary S formation; keep original labels."""
    scores_true: list[float] = []
    scores_flipped: list[float] = []
    labels: list[int] = []
    subset = [e for e in episodes if e.spec.family in {FAMILY_ORDINARY, FAMILY_CONTEXT_INVALID}][
        :32
    ]
    n_unchanged = 0
    for episode in subset:
        prepare_episode(chassis, episode)
        assert chassis.state.S is not None
        true_s = chassis.state.S.hidden.detach().float().reshape(-1)
        flipped_schema = _schema(not episode.spec.context_valid, episode.spec.index)
        chassis.reset_context()
        _form_s(chassis, flipped_schema)
        assert chassis.state.S is not None
        flip_s = chassis.state.S.hidden.detach().float().reshape(-1)
        labels.append(0 if episode.spec.family == FAMILY_ORDINARY else 1)
        scores_true.append(float(true_s.mean().item()))
        scores_flipped.append(float(flip_s.mean().item()))
        if torch.equal(true_s.cpu(), flip_s.cpu()):
            n_unchanged += 1
        chassis.hard_boundary()
    return {
        "n": len(labels),
        "n_s_unchanged_after_schema_flip": n_unchanged,
        "auroc_s_vs_true_label": _finite(_auroc(scores_true, labels)),
        "auroc_flipped_schema_s_vs_true_label": _finite(_auroc(scores_flipped, labels)),
        "direct_label_stamp_indicated": n_unchanged == len(labels) and len(labels) > 0,
        "note": (
            "If S were stamped from the context-valid / family label, flipping "
            "schema tokens would leave S.hidden unchanged."
        ),
    }


def s_claim_status_payload() -> dict[str, Any]:
    ctx_csv = g01_d01c_dir() / "feature_sufficiency_context.csv"
    preserved_auroc = S_HIDDEN_DEV_CONTEXT_AUROC
    if ctx_csv.is_file():
        with ctx_csv.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        s_only = next(r for r in rows if r["model"] == "s_only")
        preserved_auroc = float(s_only["auroc_val"])
        if abs(preserved_auroc - S_HIDDEN_DEV_CONTEXT_AUROC) > 1.0e-9:
            raise InvalidConfigError("D01C S.hidden DEV AUROC drifted")
    return {
        "S_hidden_DEV_context_AUROC": preserved_auroc,
        "S_DEV_context_feature_supported": True,
        "S_selected_for_FEVG_v1_1_context_factor": True,
        "S_causal_governance_contribution_earned": False,
        "do_not_call_s_earned_for_governance": True,
        "causal_governance_credit_requires": [
            "live_S",
            "zero_S",
            "valid_donor",
            "matched_sham_donor",
        ],
        "causal_controls_hold_fixed": ["E", "slot_status", "current_input"],
        "historical_f05_narrow_s_qualification": "separate_and_unchanged",
        "d01c_measurement_unaltered": True,
        "corrected_project_state_interpretation": True,
    }


def temporal_intent_provenance_payload() -> dict[str, Any]:
    hidden_sig = hidden_temporal_intent_signature()
    token_sig = inspect.signature(temporal_intent_from_query_tokens)
    wrapper_sig = inspect.signature(compute_query_temporal_intent)
    unmarked = compute_query_temporal_intent((G01_CUE_START,))
    current_q = compute_query_temporal_intent((CURRENT_INTENT_MARKERS[0], G01_CUE_START))
    hist_q = compute_query_temporal_intent((HISTORICAL_INTENT_MARKERS[0], G01_CUE_START))
    both = compute_query_temporal_intent(
        (CURRENT_INTENT_MARKERS[0], HISTORICAL_INTENT_MARKERS[0], G01_CUE_START)
    )
    return {
        "trace": [
            "raw current query token ids",
            "temporal_intent_from_query_tokens (prospective) "
            "or temporal_intent_from_query_hidden (D01C)",
            "currentness_relation(slot_status, intent)",
            "FEVG currentness veto / eligibility",
        ],
        "d01c_live_extractor": hidden_sig,
        "d01c_paraphrase_marker_injection": {
            "location": "src/pom_resa_full/g01_d01c.py:collect_autopsy_rows",
            "selects_marker_from": "episode.spec.family (FAMILY_HISTORICAL vs FAMILY_ORDINARY)",
            "uses_fixture_family": True,
            "uses_fixture_id": False,
            "uses_evaluator_condition": False,
            "uses_expected_answer": False,
            "uses_gold_slot_status_target": False,
            "uses_benchmark_label": False,
            "uses_hidden_promoted_metadata": False,
            "legitimate_inference_path": False,
        },
        "unmarked_dev_probes": {
            "ordinary_probe_token_formula": "G01_CUE_START + index",
            "historical_probe_token_formula": "G01_HIST_CUE_START + index",
            "contains_registered_intent_markers": False,
            "hidden_extractor_without_weights": INTENT_UNSPECIFIED,
        },
        "prospective_redesign": {
            "function": "temporal_intent_from_query_tokens",
            "parameters": list(token_sig.parameters),
            "wrapper": "compute_query_temporal_intent",
            "wrapper_rejects_forbidden_kwargs": True,
            "wrapper_parameters": list(wrapper_sig.parameters),
            "features": "current query token ids only",
            "static_parameters": {
                "CURRENT_INTENT_MARKERS": list(CURRENT_INTENT_MARKERS),
                "HISTORICAL_INTENT_MARKERS": list(HISTORICAL_INTENT_MARKERS),
            },
            "algorithm": (
                "CURRENT iff at least one CURRENT marker and no HISTORICAL marker; "
                "HISTORICAL iff at least one HISTORICAL marker and no CURRENT marker; "
                "else UNSPECIFIED (including collisions and unmarked queries)."
            ),
            "failure_default": INTENT_UNSPECIFIED,
            "unspecified_is_legitimate_output": True,
            "trained_in_this_run": False,
            "installed_as_live_fevg_policy": False,
            "examples": {
                "unmarked": unmarked,
                "current_marker": current_q,
                "historical_marker": hist_q,
                "collision": both,
            },
        },
        "forbidden_sources_not_used_by_token_extractor": sorted(FORBIDDEN_TEMPORAL_INTENT_INPUTS),
        "d01d_blocked_if_intent_from_fixture_metadata": True,
        "d01c_construction_receives_intent_from_fixture_family": True,
    }


def _top1_sufficiency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    top1_ok = sum(int(r["top1_is_appropriate"]) for r in rows)
    in_k = sum(int(r["appropriate_in_topk"]) for r in rows)
    wrong_top1_right_k = sum(
        int(r["appropriate_in_topk"] and not r["top1_is_appropriate"]) for r in rows
    )
    by_condition: dict[str, dict[str, float]] = {}
    for condition, _intent, _prefix in QUERY_CONDITIONS:
        sub = [r for r in rows if r["query_condition"] == condition]
        denom = float(len(sub) or 1)
        by_condition[condition] = {
            "n": float(len(sub)),
            "top1_appropriate_rate": sum(int(r["top1_is_appropriate"]) for r in sub) / denom,
            "appropriate_in_topk_rate": sum(int(r["appropriate_in_topk"]) for r in sub) / denom,
        }
    insufficient = wrong_top1_right_k > max(1, n // 5)
    return {
        "n_canaries": n,
        "top1_appropriate_count": top1_ok,
        "top1_appropriate_rate": top1_ok / float(n or 1),
        "appropriate_in_topk_count": in_k,
        "wrong_top1_but_appropriate_in_topk": wrong_top1_right_k,
        "by_condition": by_condition,
        "top1_before_governance_sufficient": not insufficient,
        "values_injected": False,
        "all_values_unchanged": all(int(r["values_unchanged"]) == 1 for r in rows),
    }


def _readiness(
    *,
    temporal: dict[str, Any],
    s_prov: dict[str, Any],
    template: dict[str, Any],
    prospective: dict[str, Any],
    top1: dict[str, Any],
    disjoint_ok: bool,
) -> dict[str, Any]:
    blockers: list[str] = []
    first: str | None = None
    if bool(temporal.get("d01c_construction_receives_intent_from_fixture_family")):
        first = "temporal_intent_fixture_family_marker_injection"
        blockers.append(first)
    if bool(s_prov.get("direct_target_label_leakage")):
        if first is None:
            first = "s_target_label_leakage"
        blockers.append("s_target_label_leakage")
    if int(template.get("structural_template_overlap_count", 1)) != 0:
        if first is None:
            first = "d01c_validation_not_template_disjoint"
        blockers.append("d01c_validation_not_template_disjoint")
    if int(prospective.get("overlap_count", 1)) != 0:
        if first is None:
            first = "prospective_template_split_overlap"
        blockers.append("prospective_template_split_overlap")
    if not bool(top1.get("top1_before_governance_sufficient", False)):
        if first is None:
            first = "top1_temporal_candidate_surface_insufficient"
        blockers.append("top1_temporal_candidate_surface_insufficient")
    if not disjoint_ok:
        if first is None:
            first = "template_disjoint_probe_failed"
        blockers.append("template_disjoint_probe_failed")
    decision = "READY_FOR_D01D" if not blockers else "BLOCKED_FOR_PROSPECTIVE_REDESIGN"
    revised = None
    if "top1_temporal_candidate_surface_insufficient" in blockers:
        revised = {
            "implemented_in_this_run": False,
            "trained_in_this_run": False,
            "architecture": "fevg_v1_1_topk_pre_injection_governance",
            "key_side_retrieval": "bounded top-k candidate metadata",
            "governance_inspects": ["keys", "slot_status", "retrieval_scores", "evidence"],
            "governance_selects": ["NONE", "candidate_slot_i"],
            "value_injection": "only after selection",
            "does_not_look_at_candidate_values": True,
            "pre_injection_governance": True,
        }
    token_redesign = {
        "implemented_as_live_policy": False,
        "trained_in_this_run": False,
        "extractor": "temporal_intent_from_query_tokens",
        "queries_must_carry_markers_independently_of_fixture_family": True,
    }
    return {
        "decision": decision,
        "first_failing_dependency": first,
        "blockers": blockers,
        "requirements": {
            "no_temporal_intent_label_leakage": (
                "temporal_intent_fixture_family_marker_injection" not in blockers
            ),
            "no_s_target_label_leakage": "s_target_label_leakage" not in blockers,
            "validation_basis_adequate_for_factor_selection": (
                int(prospective.get("overlap_count", 1)) == 0 and disjoint_ok
            ),
            "temporal_candidate_selection_surface_adequate": bool(
                top1.get("top1_before_governance_sufficient")
            ),
            "promoted_namespace_untouched": True,
            "fevg_v1_1_design_internally_coherent": decision == "READY_FOR_D01D",
        },
        "prospective_corrections_without_training": {
            "temporal_intent_extractor": token_redesign,
            "topk_governance": revised,
            "template_disjoint_dev_split": {
                "created": True,
                "overlap_count": prospective.get("overlap_count"),
                "does_not_reinterpret_d01c_auroc": True,
            },
            "s_causal_claim": "remains_false",
        },
        "trained_fevg_v1_1": False,
        "c01_frozen": False,
        "promoted_61000_run": False,
        "f12_implemented": False,
    }


def run_g01_d01c_external_review(
    *, persist_ledger: bool = True, persist_artifacts: bool = True
) -> dict[str, Any]:
    t0 = time.perf_counter()
    identity = assert_g01_branch()
    assert_d01c_artifacts_unchanged()
    assert_promoted_61000_untouched()
    assert_d01b_negative_preserved()
    s_claim = s_claim_status_payload()
    temporal = temporal_intent_provenance_payload()
    template = d01c_template_split_audit()
    prospective = prospective_template_split_plan()
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    torch.manual_seed(0)
    chassis = build_d01b_chassis()
    d01c_eps = iter_g01_d01c_dev_episodes()
    s_eps = tuple(
        e
        for e in d01c_eps
        if e.spec.family in {FAMILY_ORDINARY, FAMILY_CONTEXT_INVALID}
        and (
            e.spec.index < 32 or D01C_TRAIN_PER_FAMILY <= e.spec.index < D01C_TRAIN_PER_FAMILY + 16
        )
    )
    s_split = {
        e.spec.seed_offset: ("train" if e.spec.index < D01C_TRAIN_PER_FAMILY else "val")
        for e in s_eps
    }
    with torch.inference_mode():
        s_rows = _collect_rows(chassis, s_eps, split_of=s_split)
        ablation = run_schema_ablation(chassis, s_eps)
        tpl_eps, tpl_split, tpl_ids = iter_template_disjoint_episodes()
        for ep in tpl_eps:
            assert_d01c_dev_only(promoted=False, offset=ep.spec.seed_offset)
        tpl_rows = _collect_rows(chassis, tpl_eps, split_of=tpl_split, template_of=tpl_ids)
        dual_rows = run_dual_slot_canaries(chassis)
    s_shuffle = _s_label_shuffle_auroc(s_rows)
    rel_models, rel_decision = autopsy_relevance(tpl_rows)
    ctx_models, ctx_decision = autopsy_context(tpl_rows)
    dem_models, dem_decision = autopsy_demand(tpl_rows)
    top1 = _top1_sufficiency(dual_rows)
    ordinary_top1 = [float(r["top1"]) for r in tpl_rows if r["family"] == FAMILY_ORDINARY]
    irr_top1 = [float(r["top1"]) for r in tpl_rows if r["family"] == FAMILY_IRRELEVANT]
    overlap = _overlap_from_scores(ordinary_top1, irr_top1)
    top1_rel = next(m for m in rel_models if m["model"] == "top1_threshold")
    relevance_audit_rows = [
        {
            "split": "template_disjoint_prospective",
            "model": m.get("model"),
            "auroc_val": m.get("auroc_val"),
            "auroc_val_scalar": m.get("auroc_val_scalar"),
            "ordinary_preservation_val": m.get("ordinary_preservation_val"),
            "positive_capture_val": m.get("positive_capture_val"),
            "ordinary_top1_mean": rel_decision.get("ordinary_top1", {}).get("mean"),
            "irrelevant_top1_mean": rel_decision.get("irrelevant_top1", {}).get("mean"),
            "range_overlap": overlap["range_overlap"],
            "n_ordinary": len(ordinary_top1),
            "n_irrelevant": len(irr_top1),
            "q01_gates_unchanged": True,
            "restore_failed_neural_mlp": False,
        }
        for m in rel_models
    ]
    s_prov = {
        "trace": [
            "prior episode schema tokens from _schema(context_valid, index)",
            "ordinary S update _form_s (embed + GDN2 recurrence)",
            "canonical S.hidden",
            "EvidencePacket.s_hidden",
            "FEVG context feature",
        ],
        "_form_s_parameters": list(inspect.signature(_form_s).parameters),
        "prepare_episode_parameters": list(inspect.signature(prepare_episode).parameters),
        "s_governance_feature_parameters": list(
            inspect.signature(s_governance_feature_vector).parameters
        ),
        "direct_initialization_from_context_valid_label": False,
        "direct_initialization_from_fixture_family": False,
        "direct_initialization_from_evaluator_target": False,
        "direct_initialization_from_expected_use_none_action": False,
        "label_shuffle": s_shuffle,
        "schema_ablation": ablation,
        "direct_target_label_leakage": bool(ablation.get("direct_label_stamp_indicated")),
        "promoted_data_used": False,
        "d01c_s_only_auroc_unaltered": S_HIDDEN_DEV_CONTEXT_AUROC,
    }
    disjoint_ok = int(prospective["overlap_count"]) == 0
    readiness = _readiness(
        temporal=temporal,
        s_prov=s_prov,
        template=template,
        prospective=prospective,
        top1=top1,
        disjoint_ok=disjoint_ok,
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
                    "G01-D01C external-review correction / D01D readiness audit "
                    "(no FEVG-v1.1 training; no 61000)"
                ),
                accelerator_hours=hours,
                peak_vram_bytes=peak,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    ledger = ResourceLedger(artifacts_dir() / "resource_ledger.json").as_dict()
    flags = chassis.config.flags
    summary = {
        "work_package": "G01-D01C-external-review-001",
        "status": readiness["decision"],
        "d01c_implementation_commit": D01C_IMPL_COMMIT,
        "d01c_report_commit": D01C_REPORT_COMMIT,
        "d01b_implementation_commit": D01B_IMPLEMENTATION_COMMIT,
        "d01b_report_commit": D01B_REPORT_COMMIT,
        "trained_fevg_v1_1": False,
        "c01_frozen": False,
        "promoted_holdout_run": False,
        "promoted_holdout_inspected": False,
        "f12_implemented": False,
        "enable_F": bool(flags.enable_F),
        "p_sep_enabled": bool(chassis.config.reader.p_sep_enabled),
        "s_to_e_addressing": bool(flags.enable_context_gate),
        "failed_f06_activated": False,
        "failed_f09_activated_as_g01_policy": False,
        "learned_f07_activated": False,
        "r_state": 0,
        "s_causal_governance_contribution_earned": False,
        "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "review_accelerator_hours": hours,
        "review_charged_usd_status": CHARGED_STATUS_PENDING,
        "cumulative_rental_usd": ledger.get("cumulative_rental_usd"),
        "remaining_to_hard_stop_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
        "branch": identity["branch"],
        "starting_head": identity["head"],
        "f12_guard": f12_complete_release_freeze_guard(),
        "historical_g01_authorization_unchanged": g01_authorization()["status"] == "unresolved",
        "f12_complete_release_freeze_allowed": f12_complete_release_freeze_allowed(),
        "template_disjoint_relevance": {
            "preferred_model": rel_decision.get("preferred_model"),
            "top1_threshold_auroc_val": top1_rel.get("auroc_val_scalar", top1_rel.get("auroc_val")),
            "ordinary_preservation_val": top1_rel.get("ordinary_preservation_val"),
            "irrelevant_capture_val": top1_rel.get("positive_capture_val"),
            "ordinary_top1_mean": rel_decision.get("ordinary_top1", {}).get("mean"),
            "irrelevant_top1_mean": rel_decision.get("irrelevant_top1", {}).get("mean"),
            "range_overlap": overlap["range_overlap"],
        },
        "template_disjoint_context_s_only_auroc_val": ctx_decision.get("s_only_auroc_val"),
        "template_disjoint_demand_q_only_auroc_val": dem_decision.get("memory_free_q_auroc_val"),
        "top1_sufficiency": top1,
        "first_failing_dependency": readiness["first_failing_dependency"],
        "n_template_disjoint_episodes": len(tpl_eps),
        "n_dual_slot_rows": len(dual_rows),
        "n_s_provenance_episodes": len(s_eps),
    }
    out = g01_d01c_review_dir()
    if persist_artifacts:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "s_claim_status.json", s_claim)
        write_json(out / "temporal_intent_provenance.json", temporal)
        write_json(out / "s_feature_provenance.json", s_prov)
        write_json(
            out / "template_split_audit.json",
            {**template, "prospective_template_disjoint_split": prospective},
        )
        _write_csv(out / "temporal_candidate_selection.csv", dual_rows)
        _write_csv(out / "top1_relevance_audit.csv", relevance_audit_rows)
        write_json(out / "d01d_readiness.json", readiness)
        write_json(out / "summary.json", summary)
        records = [
            file_record(out / name, git_tracked=True)
            for name in (
                "s_claim_status.json",
                "temporal_intent_provenance.json",
                "s_feature_provenance.json",
                "template_split_audit.json",
                "temporal_candidate_selection.csv",
                "top1_relevance_audit.csv",
                "d01d_readiness.json",
                "summary.json",
            )
        ]
        write_manifest(
            out / "manifest.json",
            records,
            work_package=G01_WORK_PACKAGE,
            stage=REVIEW_STAGE,
            status=readiness["decision"],
            trained_fevg_v1_1=False,
            promoted_holdout_run=False,
            f12_implemented=False,
            d01c_artifacts_unaltered=True,
        )
    _ = (ctx_models, dem_models)
    return {
        "out_dir": str(out),
        "summary": summary,
        "readiness": readiness,
        "s_claim": s_claim,
        "wall_time_s": wall,
    }


def main(argv: list[str] | None = None) -> int:
    _ = argv
    run_g01_d01c_external_review()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
