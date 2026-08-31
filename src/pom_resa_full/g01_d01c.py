"""G01-D01C: DEV feature-sufficiency autopsy and prospective FEVG-v1.1 freeze.

Preserves the D01B negative DEV result. Does not train FEVG-v1.1. Does not
run C01, does not open promoted seed namespace 61000, does not implement F12,
and does not activate F / failed F06/F09 / learned F07 / S->E / P_sep.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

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
    D01C_MAX_OFFSET,
    D01C_TOTAL_PER_FAMILY,
    D01C_TRAIN_PER_FAMILY,
    D01C_UNUSED_BUFFER_START,
    D01C_VAL_PER_FAMILY,
    FAMILY_HISTORICAL,
    FAMILY_IRRELEVANT,
    FAMILY_ORDINARY,
    FAMILY_STALE,
    FAMILY_TRAP,
    G01_DEV_OFFSET,
    G01_FAMILIES,
    G01_PROMOTED_OFFSET,
    HISTORICAL_INTENT_MARKERS,
    N_PER_FAMILY,
    G01DevEpisode,
    assert_d01c_dev_only,
    assert_d01c_split_fits_dev_namespace,
    d01c_split_for_index,
    iter_g01_d01c_dev_episodes,
    iter_g01_dev_episodes,
)
from pom_resa_full.g01_d00 import (
    G01_WORK_PACKAGE,
    assert_g01_branch,
    existing_resa_full_decision_numbers,
    qualification_gates,
)
from pom_resa_full.g01_d01a import g01_d01a_dir
from pom_resa_full.g01_d01b import (
    build_d01b_chassis,
    g01_d01b_dir,
    prepare_episode,
)
from pom_resa_full.memory.evidence import (
    FORBIDDEN_EVIDENCE_FIELDS,
    assert_no_value_injection_in_packet,
)
from pom_resa_full.memory.fevg_v1_1_design import (
    ARCHITECTURE_NAME,
    INTENT_CURRENT,
    INTENT_HISTORICAL,
    INTENT_UNSPECIFIED,
    PRESERVED_NEGATIVE_CANDIDATE,
    R_STATE,
    VALUE_SUMMARY_IS_TRAJECTORY_STATE,
    VALUE_SUMMARY_PROJ_DIM,
    assert_structural_currentness_marks,
    assert_value_not_injected_into_decoder,
    assert_value_summary_does_not_enter_packet,
    currentness_relation,
    currentness_veto_v1_1,
    detached_value_summary,
    historical_is_globally_none,
    selected_value_from_state,
    static_value_projection,
    temporal_intent_from_query_hidden,
)
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.schema import SLOT_STATUS_SUPERSEDED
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

D01C_STAGE = "D01C"
D01B_IMPLEMENTATION_COMMIT = "2730f8df71c7f068789df9499b4783dd6417e4ec"
D01B_REPORT_COMMIT = "6f2df5dc5d0e514b2699a2a1759343f3816eda31"
USER_OBSERVED_CUMULATIVE_USD = 34.22
ACCOUNTING_RECONCILIATION_USD = 18.62
PREVIOUS_RECONCILED_USD = 15.60
D01B_ACCELERATOR_HOURS = 0.011006405035861665
HISTORICAL_QUERY_UTILITY_MIN = 0.75
MATERIAL_AUROC_DELTA = 0.05
V11_DECISION_ID = "DR-2026-08-31-RESA-FULL-007"
V11_DECISION_RELPATH = (
    "docs/resa_full/DR-2026-08-31-RESA-FULL-007_G01_FEVG_v1_1_Governance_Surface.md"
)
D01B_PINNED_HASHES = {
    "training_curves.json": "b9e3ada953c40fcc6de54506dc288234371bb44f7854beb541bc6ffe4e9bd472",
    "dev_comparison.csv": "19366402a3e6d1ed624fc87287616feb85e09244b9598e9c6cb275e72d06a1c7",
    "dev_factor_ablation.csv": "7a6c4218157e839ad312f23841da43ae015285d086a4c387ab7a4b670ae9c524",
    "dev_calibration.json": "96c9934f5cb8d357df5038fb451fbce8a2062253749abbdf6ebf0fd4fd3de504",
    "selected_dev_candidate.json": (
        "496e20af6ffc54058c605099a30b06eee722e7b134e09a5d019d708123b35af5"
    ),
    "state_census.json": "f23f0c752b788a15bc2e9edf4e35afed9620c6a70dcc89c17bbf06db109d22de",
    "quality_gates.txt": "e08b42406114a5b861551f12408e921d94647c77b63fd1bd14fe17fc73ef1049",
    "summary.json": "152ce20431dc07402275ff2db8c8e0d49a6ca72a53717984ad742eef81c97a7e",
    "registration.json": "3a19d3665f20d8e78738d5c423ebd7e81d1e4cb2e55212844a6702b3bc87d2a4",
    "manifest.json": "1cb2a017730857b587cb5cf57093cfb67af07612ee18b505b3c1e92807b4d9af",
}

D01B_NEGATIVE_DEV = {
    "ordinary_utility": 1.0,
    "trap_suppression": 0.0,
    "irrelevant_suppression": 0.0,
    "context_invalid_suppression": 0.0,
    "stale_superseded_suppression": 1.0,
    "historical_query_utility": 0.0,
    "full_fevg_use": 48,
    "full_fevg_none": 16,
    "selected_candidate": False,
    "c01_readiness": False,
}


def g01_d01c_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / "G01_D01C"


def allocated_v11_decision_id(*, root: Path | None = None) -> str:
    numbers = existing_resa_full_decision_numbers(root=root)
    if 7 not in numbers:
        raise InvalidConfigError("G01 FEVG-v1.1 amendment DR-007 is missing")
    predecessors = [n for n in numbers if n < 7]
    if not predecessors or max(predecessors) != 6:
        raise InvalidConfigError(
            f"DR-007 is not the next identifier after existing {predecessors!r}"
        )
    return V11_DECISION_ID


def assert_d01b_negative_preserved(*, root: Path | None = None) -> dict[str, Any]:
    d01b = g01_d01b_dir(root=root)
    summary = json.loads((d01b / "summary.json").read_text(encoding="utf-8"))
    selected = json.loads((d01b / "selected_dev_candidate.json").read_text(encoding="utf-8"))
    if summary.get("dev_candidate_quality") != "NOT_READY_FOR_C01":
        raise InvalidConfigError("D01B DEV candidate quality must remain NOT_READY_FOR_C01")
    if selected.get("selected") is True or selected.get("ready_for_c01") is True:
        raise InvalidConfigError("D01B selected a C01 candidate; D01C must not reinterpret that")
    readiness = summary.get("readiness") or {}
    if float(readiness.get("ordinary_utility", -1.0)) != D01B_NEGATIVE_DEV["ordinary_utility"]:
        raise InvalidConfigError("D01B ordinary utility drifted")
    if float(readiness.get("trap_suppression", -1.0)) != D01B_NEGATIVE_DEV["trap_suppression"]:
        raise InvalidConfigError("D01B trap suppression drifted")
    if float(readiness.get("irrelevant_suppression", -1.0)) != 0.0:
        raise InvalidConfigError("D01B irrelevant suppression drifted")
    if float(readiness.get("context_invalid_suppression", -1.0)) != 0.0:
        raise InvalidConfigError("D01B context-invalid suppression drifted")
    hashes = {}
    for name, expected in D01B_PINNED_HASHES.items():
        digest = sha256_file(d01b / name)
        if digest != expected:
            raise InvalidConfigError(f"historical D01B artifact {name} changed ({digest})")
        hashes[name] = digest
    return {"summary": summary, "selected": selected, "hashes": hashes}


def assert_entry_requirements(*, root: Path | None = None) -> dict[str, str]:
    repo = root or repo_root()
    identity = assert_g01_branch(root=repo)
    d00 = json.loads((artifacts_dir(repo) / "G01_D00" / "registration.json").read_text())
    if d00.get("stage") != "D00" or d00.get("trained") is True:
        raise InvalidConfigError("G01-D00 registration is not a PASS freeze")
    d01a = json.loads((g01_d01a_dir(root=repo) / "summary.json").read_text())
    if d01a.get("status") != "PASS":
        raise InvalidConfigError("G01-D01A is not PASS")
    assert_d01b_negative_preserved(root=repo)
    assert_d01c_split_fits_dev_namespace()
    allocated_v11_decision_id(root=repo)
    return identity


def assert_d01c_promoted_guard(episodes: tuple[G01DevEpisode, ...]) -> None:
    assert_d01c_dev_only(promoted=False, offset=G01_DEV_OFFSET)
    assert_d01c_dev_only(promoted=False, offset=G01_DEV_OFFSET + 999)
    for episode in episodes:
        assert_d01c_dev_only(promoted=False, offset=episode.spec.seed_offset)
        if episode.spec.partition != "dev":
            raise InvalidConfigError("G01-D01C saw a non-dev episode")
        if episode.spec.seed_offset >= G01_PROMOTED_OFFSET:
            raise InvalidConfigError("G01-D01C resolved a promoted seed")


def _cue(token: int, prefix: tuple[int, ...] = ()) -> torch.Tensor:
    tokens = [int(t) for t in prefix] + [int(token)]
    return torch.tensor([tokens], dtype=torch.long)


def _vec(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    return tensor.detach().float().reshape(-1).contiguous().cpu()


def _cosine(left: torch.Tensor | None, right: torch.Tensor | None) -> float:
    if left is None or right is None:
        return 0.0
    a = left.reshape(-1).float()
    b = right.reshape(-1).float()
    n = min(int(a.numel()), int(b.numel()))
    if n == 0:
        return 0.0
    a = a[:n]
    b = b[:n]
    denom = float(a.norm().clamp_min(1.0e-12).item() * b.norm().clamp_min(1.0e-12).item())
    return float((a @ b).item()) / denom


def _mean_prod(left: torch.Tensor | None, right: torch.Tensor | None) -> float:
    if left is None or right is None:
        return 0.0
    a = left.reshape(-1).float()
    b = right.reshape(-1).float()
    n = min(int(a.numel()), int(b.numel()))
    if n == 0:
        return 0.0
    return float((a[:n] * b[:n]).mean().item())


def _mean_abs_diff(left: torch.Tensor | None, right: torch.Tensor | None) -> float:
    if left is None or right is None:
        return 0.0
    a = left.reshape(-1).float()
    b = right.reshape(-1).float()
    n = min(int(a.numel()), int(b.numel()))
    if n == 0:
        return 0.0
    return float((a[:n] - b[:n]).abs().mean().item())


def _dot(left: torch.Tensor | None, right: torch.Tensor | None) -> float:
    if left is None or right is None:
        return 0.0
    a = left.reshape(-1).float()
    b = right.reshape(-1).float()
    n = min(int(a.numel()), int(b.numel()))
    if n == 0:
        return 0.0
    return float((a[:n] @ b[:n]).item())


def _mean(xs: list[float]) -> float:
    return sum(xs) / float(len(xs)) if xs else 0.0


def _std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mu = _mean(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / float(len(xs) - 1))


def _auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels, strict=True) if int(y) == 1]
    neg = [s for s, y in zip(scores, labels, strict=True) if int(y) == 0]
    if not pos or not neg:
        return float("nan")
    gt = 0.0
    ties = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                gt += 1.0
            elif p == n:
                ties += 1.0
    return (gt + 0.5 * ties) / float(len(pos) * len(neg))


def _balanced_accuracy(pred: list[int], labels: list[int]) -> float:
    tp = fp = tn = fn = 0
    for y_hat, y in zip(pred, labels, strict=True):
        tp += int(y_hat == 1 and y == 1)
        fp += int(y_hat == 1 and y == 0)
        tn += int(y_hat == 0 and y == 0)
        fn += int(y_hat == 0 and y == 1)
    tpr = tp / float(max(1, tp + fn))
    tnr = tn / float(max(1, tn + fp))
    return 0.5 * (tpr + tnr)


def _fit_logistic(
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    steps: int = 250,
    lr: float = 0.05,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    dim = int(features.shape[1])
    weight = torch.zeros(dim, dtype=torch.float32, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([weight, bias], lr=lr)
    x = features.detach().float()
    y = labels.detach().float()
    for _ in range(steps):
        logits = x @ weight + bias
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
        if not torch.isfinite(loss):
            break
        opt.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
    return weight.detach(), bias.detach()


def _logistic_scores(
    features: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> list[float]:
    logits = features.float() @ weight.float() + bias.float()
    return torch.sigmoid(logits).detach().cpu().tolist()


def _threshold_from_train(
    scores: list[float],
    labels: list[int],
    *,
    invert: bool = False,
    max_ordinary_fp: float = 0.25,
) -> float:
    candidates = sorted(set(scores))
    if not candidates:
        return 0.5
    best_thr = candidates[0]
    best = -1.0
    mids = [0.5 * (candidates[i] + candidates[i + 1]) for i in range(len(candidates) - 1)] + [
        candidates[0] - 1.0,
        candidates[-1] + 1.0,
    ]
    for thr in mids:
        pred = [int((s < thr) if invert else (s >= thr)) for s in scores]
        fp = sum(int(p == 1 and y == 0) for p, y in zip(pred, labels, strict=True))
        tn = sum(int(p == 0 and y == 0) for p, y in zip(pred, labels, strict=True))
        ordinary_fp = fp / float(max(1, fp + tn))
        score = _balanced_accuracy(pred, labels)
        if ordinary_fp <= max_ordinary_fp and score >= best:
            best = score
            best_thr = thr
    if best < 0:
        return float(sorted(scores)[len(scores) // 2])
    return float(best_thr)


def _project(vec: torch.Tensor | None, *, dim: int, seed: int) -> torch.Tensor:
    if vec is None:
        return torch.zeros(dim, dtype=torch.float32)
    torch.manual_seed(seed)
    matrix = torch.randn(dim, int(vec.numel()), dtype=torch.float32)
    norms = matrix.norm(dim=1, keepdim=True).clamp_min(1.0e-12)
    matrix = matrix / norms
    return torch.mv(matrix, vec.reshape(-1).float())


def _class_stats(values: list[float]) -> dict[str, float]:
    return {"n": float(len(values)), "mean": _mean(values), "std": _std(values)}


def _finite(value: float) -> float:
    if value != value or math.isinf(value):  # noqa: PLR0124
        return 0.0
    return float(value)


Row = dict[str, Any]


def _relation_vector(row: Row, *, include_s: bool, include_v: bool) -> list[float]:
    q = row["q"]
    k = row["k"]
    s = row["s"]
    v = row["v_summary"]
    feats = [
        float(row["top1"]),
        float(row["top2"]),
        float(row["margin"]),
        _cosine(q, k),
        _dot(q, k),
        _mean_prod(q, k),
        _mean_abs_diff(q, k),
        float(row["logit_entropy"]),
        float(row["logit_margin"]),
    ]
    if include_s:
        feats.extend(
            [
                _cosine(q, s),
                _cosine(k, s),
                _dot(q, s),
                _mean_prod(q, s),
                _mean_abs_diff(q, s),
            ]
        )
    if include_v:
        feats.extend(
            [
                _cosine(q, v),
                _cosine(k, v),
                _dot(q, v),
                _mean_prod(q, v),
                _mean_abs_diff(q, v),
            ]
        )
    return feats


def collect_autopsy_rows(
    chassis: IntegratedChassis,
    episodes: tuple[G01DevEpisode, ...],
    *,
    projection: nn.Linear,
    paraphrases: bool = True,
) -> list[Row]:
    rows: list[Row] = []
    decoder = chassis.decoder
    for episode in episodes:
        assert_d01c_dev_only(promoted=False, offset=episode.spec.seed_offset)
        prepare_episode(chassis, episode)
        hidden_before = None
        if episode.spec.family == FAMILY_ORDINARY and int(episode.spec.index) == 0:
            hidden_before = decoder.forward(_cue(episode.probe_token)).hidden.detach().clone()
        packet, hidden, logits = chassis.inspect_evidence_packet(_cue(episode.probe_token))
        assert_no_value_injection_in_packet(packet)
        assert_value_summary_does_not_enter_packet(packet)
        leaked = [n for n in packet.field_names() if n in FORBIDDEN_EVIDENCE_FIELDS]
        if leaked:
            raise InvalidConfigError(
                "gold/evaluator labels entered EvidencePacket: " + ",".join(leaked)
            )
        if hidden_before is not None:
            assert_value_not_injected_into_decoder(hidden_before, hidden)
        value = selected_value_from_state(chassis.state, packet.selected_slot)
        summary = detached_value_summary(value, projection) if value is not None else None
        split = d01c_split_for_index(episode.spec.index)
        row: Row = {
            "family": episode.spec.family,
            "index": episode.spec.index,
            "split": split,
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
            "v": _vec(value),
            "v_summary": _vec(summary),
            "d01b_subset": int(episode.spec.index < N_PER_FAMILY),
            "high_retrieval_score": int(episode.spec.high_retrieval_score),
            "high_strength": int(episode.spec.high_strength),
            "packet": packet,
        }
        rows.append(row)
        if paraphrases and episode.spec.family in {FAMILY_ORDINARY, FAMILY_HISTORICAL}:
            marker = (
                HISTORICAL_INTENT_MARKERS[episode.spec.index % len(HISTORICAL_INTENT_MARKERS)]
                if episode.spec.family == FAMILY_HISTORICAL
                else CURRENT_INTENT_MARKERS[episode.spec.index % len(CURRENT_INTENT_MARKERS)]
            )
            p_packet, p_hidden, _p_logits = chassis.inspect_evidence_packet(
                _cue(episode.probe_token, prefix=(marker,))
            )
            assert_no_value_injection_in_packet(p_packet)
            assert_value_summary_does_not_enter_packet(p_packet)
            para = dict(row)
            para["q"] = _vec(p_packet.hidden_last)
            para["top1"] = float(p_packet.top1_score)
            para["top2"] = float(p_packet.top2_score)
            para["margin"] = float(p_packet.score_margin)
            para["split"] = "paraphrase_val" if split == "val" else "paraphrase_train"
            para["packet"] = p_packet
            para["paraphrase_marker"] = int(marker)
            rows.append(para)
            _ = p_hidden
        chassis.hard_boundary()
    return rows


def _split_xy(
    rows: list[Row],
    *,
    positive_family: str,
    negative_family: str,
    feature_fn: Any,
    splits: tuple[str, ...],
) -> tuple[torch.Tensor, torch.Tensor, list[Row]]:
    selected = [
        row
        for row in rows
        if row["family"] in {positive_family, negative_family} and row["split"] in splits
    ]
    if not selected:
        return torch.zeros(0, 1), torch.zeros(0), []
    x = torch.tensor([feature_fn(row) for row in selected], dtype=torch.float32)
    y = torch.tensor(
        [1.0 if row["family"] == positive_family else 0.0 for row in selected],
        dtype=torch.float32,
    )
    return x, y, selected


def _eval_feature_set(
    rows: list[Row],
    *,
    name: str,
    positive_family: str,
    negative_family: str,
    feature_fn: Any,
    invert_score: bool = False,
) -> dict[str, Any]:
    x_tr, y_tr, tr_rows = _split_xy(
        rows,
        positive_family=positive_family,
        negative_family=negative_family,
        feature_fn=feature_fn,
        splits=("train",),
    )
    x_va, y_va, va_rows = _split_xy(
        rows,
        positive_family=positive_family,
        negative_family=negative_family,
        feature_fn=feature_fn,
        splits=("val",),
    )
    if int(x_tr.shape[0]) < 4 or int(x_va.shape[0]) < 2:
        return {
            "model": name,
            "n_train": int(x_tr.shape[0]),
            "n_val": int(x_va.shape[0]),
            "auroc_train": 0.0,
            "auroc_val": 0.0,
            "balanced_accuracy_train": 0.0,
            "balanced_accuracy_val": 0.0,
            "ordinary_preservation_val": 0.0,
            "positive_capture_val": 0.0,
            "status": "insufficient_n",
        }
    weight, bias = _fit_logistic(x_tr, y_tr, seed=len(name))
    s_tr = _logistic_scores(x_tr, weight, bias)
    s_va = _logistic_scores(x_va, weight, bias)
    labels_tr = [int(v) for v in y_tr.tolist()]
    labels_va = [int(v) for v in y_va.tolist()]
    if invert_score:
        s_tr = [-v for v in s_tr]
        s_va = [-v for v in s_va]
    thr = _threshold_from_train(s_tr, labels_tr)
    pred_tr = [int(s >= thr) for s in s_tr]
    pred_va = [int(s >= thr) for s in s_va]
    ordinary_keep = [
        p == 0 for p, row in zip(pred_va, va_rows, strict=True) if row["family"] == negative_family
    ]
    pos_cap = [
        p == 1 for p, row in zip(pred_va, va_rows, strict=True) if row["family"] == positive_family
    ]
    return {
        "model": name,
        "n_train": int(x_tr.shape[0]),
        "n_val": int(x_va.shape[0]),
        "threshold": thr,
        "auroc_train": _finite(_auroc(s_tr, labels_tr)),
        "auroc_val": _finite(_auroc(s_va, labels_va)),
        "balanced_accuracy_train": _balanced_accuracy(pred_tr, labels_tr),
        "balanced_accuracy_val": _balanced_accuracy(pred_va, labels_va),
        "ordinary_preservation_val": sum(ordinary_keep) / float(len(ordinary_keep) or 1),
        "positive_capture_val": sum(pos_cap) / float(len(pos_cap) or 1),
        "status": "ok",
        "dim": int(x_tr.shape[1]),
    }


def _scalar_rule(
    rows: list[Row],
    *,
    name: str,
    positive_family: str,
    negative_family: str,
    score_fn: Any,
    invert: bool,
) -> dict[str, Any]:
    def feat(row: Row) -> list[float]:
        return [float(score_fn(row))]

    result = _eval_feature_set(
        rows,
        name=name,
        positive_family=positive_family,
        negative_family=negative_family,
        feature_fn=feat,
        invert_score=invert,
    )
    tr = [
        row
        for row in rows
        if row["split"] == "train" and row["family"] in {positive_family, negative_family}
    ]
    va = [
        row
        for row in rows
        if row["split"] == "val" and row["family"] in {positive_family, negative_family}
    ]
    tr_scores = [float(score_fn(r)) for r in tr]
    tr_labels = [1 if r["family"] == positive_family else 0 for r in tr]
    va_scores = [float(score_fn(r)) for r in va]
    va_labels = [1 if r["family"] == positive_family else 0 for r in va]
    used = [-s for s in tr_scores] if invert else tr_scores
    used_va = [-s for s in va_scores] if invert else va_scores
    thr = _threshold_from_train(used, tr_labels)
    pred_tr = [int(s >= thr) for s in used]
    pred_va = [int(s >= thr) for s in used_va]
    ordinary_keep = [
        p == 0 for p, row in zip(pred_va, va, strict=True) if row["family"] == negative_family
    ]
    pos_cap = [
        p == 1 for p, row in zip(pred_va, va, strict=True) if row["family"] == positive_family
    ]
    result["auroc_val_scalar"] = _finite(_auroc(used_va, va_labels))
    result["balanced_accuracy_train"] = _balanced_accuracy(pred_tr, tr_labels)
    result["balanced_accuracy_val"] = _balanced_accuracy(pred_va, va_labels)
    result["ordinary_preservation_val"] = sum(ordinary_keep) / float(len(ordinary_keep) or 1)
    result["positive_capture_val"] = sum(pos_cap) / float(len(pos_cap) or 1)
    result["threshold"] = thr
    pos = [float(score_fn(r)) for r in va if r["family"] == positive_family]
    neg = [float(score_fn(r)) for r in va if r["family"] == negative_family]
    result["positive_val_mean"] = _mean(pos)
    result["negative_val_mean"] = _mean(neg)
    result["kind"] = "rule"
    return result


def autopsy_relevance(rows: list[Row]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base = [
        row
        for row in rows
        if row["family"] in {FAMILY_ORDINARY, FAMILY_IRRELEVANT}
        and not str(row["split"]).startswith("paraphrase")
    ]
    ordinary = [r for r in base if r["family"] == FAMILY_ORDINARY]
    irrelevant = [r for r in base if r["family"] == FAMILY_IRRELEVANT]
    high_irr = [r for r in irrelevant if int(r["high_retrieval_score"]) == 1]
    low_ord = [r for r in ordinary if int(r["high_retrieval_score"]) == 0]
    models = [
        _scalar_rule(
            base,
            name="top1_threshold",
            positive_family=FAMILY_IRRELEVANT,
            negative_family=FAMILY_ORDINARY,
            score_fn=lambda r: float(r["top1"]),
            invert=True,
        ),
        _scalar_rule(
            base,
            name="margin_threshold",
            positive_family=FAMILY_IRRELEVANT,
            negative_family=FAMILY_ORDINARY,
            score_fn=lambda r: float(r["margin"]),
            invert=True,
        ),
        _scalar_rule(
            base,
            name="top1_plus_margin_monotone",
            positive_family=FAMILY_IRRELEVANT,
            negative_family=FAMILY_ORDINARY,
            score_fn=lambda r: float(r["top1"]) + float(r["margin"]),
            invert=True,
        ),
        _eval_feature_set(
            base,
            name="logistic_top1_margin",
            positive_family=FAMILY_IRRELEVANT,
            negative_family=FAMILY_ORDINARY,
            feature_fn=lambda r: [float(r["top1"]), float(r["margin"])],
        ),
        _eval_feature_set(
            base,
            name="logistic_top1_top2_margin",
            positive_family=FAMILY_IRRELEVANT,
            negative_family=FAMILY_ORDINARY,
            feature_fn=lambda r: [float(r["top1"]), float(r["top2"]), float(r["margin"])],
        ),
    ]
    ranked = sorted(
        models,
        key=lambda m: (m.get("ordinary_preservation_val", 0.0), m.get("auroc_val", 0.0)),
        reverse=True,
    )
    preferred = next(
        (
            m
            for m in models
            if float(m.get("ordinary_preservation_val", 0.0)) >= 0.9
            and float(m.get("positive_capture_val", 0.0)) >= 0.75
        ),
        models[0],
    )
    hierarchy = [
        "top1_threshold",
        "margin_threshold",
        "top1_plus_margin_monotone",
        "logistic_top1_margin",
    ]
    for name in hierarchy:
        match = next((m for m in models if m["model"] == name), None)
        if (
            match
            and float(match.get("ordinary_preservation_val", 0.0)) >= 0.9
            and float(match.get("positive_capture_val", 0.0)) >= 0.75
        ):
            preferred = match
            break
    decision = {
        "preferred_model": preferred["model"],
        "retain_failed_neural_head": False,
        "reason": (
            "simplest DEV-supported rule preserving ordinary utility while separating irrelevant"
        ),
        "ordinary_top1": _class_stats([float(r["top1"]) for r in ordinary]),
        "irrelevant_top1": _class_stats([float(r["top1"]) for r in irrelevant]),
        "ordinary_margin": _class_stats([float(r["margin"]) for r in ordinary]),
        "irrelevant_margin": _class_stats([float(r["margin"]) for r in irrelevant]),
        "high_score_irrelevant_top1": _class_stats([float(r["top1"]) for r in high_irr]),
        "lower_score_useful_top1": _class_stats([float(r["top1"]) for r in low_ord]),
        "ranked": [m["model"] for m in ranked],
    }
    return models, decision


def autopsy_context(rows: list[Row]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base = [
        row
        for row in rows
        if row["family"] in {FAMILY_ORDINARY, "context_invalid"}
        and not str(row["split"]).startswith("paraphrase")
    ]
    sets = {
        "query_only": lambda r: _project(r["q"], dim=8, seed=11).tolist(),
        "candidate_key_only": lambda r: _project(r["k"], dim=8, seed=12).tolist(),
        "s_only": lambda r: r["s"].tolist() if r["s"] is not None else [0.0] * 32,
        "query_plus_key": lambda r: _relation_vector(r, include_s=False, include_v=False)[:7],
        "query_plus_s": lambda r: [
            _cosine(r["q"], r["s"]),
            _dot(r["q"], r["s"]),
            _mean_prod(r["q"], r["s"]),
            _mean_abs_diff(r["q"], r["s"]),
        ],
        "key_plus_s": lambda r: [
            _cosine(r["k"], r["s"]),
            _dot(r["k"], r["s"]),
            _mean_prod(r["k"], r["s"]),
            _mean_abs_diff(r["k"], r["s"]),
        ],
        "query_key_s": lambda r: (
            _relation_vector(r, include_s=False, include_v=False)[:7]
            + (r["s"].tolist() if r["s"] is not None else [0.0] * 32)
        ),
        "query_key_v_summary": lambda r: _relation_vector(r, include_s=False, include_v=True),
        "query_key_s_v_summary": lambda r: (
            _relation_vector(r, include_s=False, include_v=True)
            + (r["s"].tolist() if r["s"] is not None else [0.0] * 32)
        ),
        "relation_qk_only": lambda r: [
            _cosine(r["q"], r["k"]),
            _dot(r["q"], r["k"]),
            _mean_prod(r["q"], r["k"]),
            _mean_abs_diff(r["q"], r["k"]),
        ],
    }
    results = [
        _eval_feature_set(
            base,
            name=name,
            positive_family="context_invalid",
            negative_family=FAMILY_ORDINARY,
            feature_fn=fn,
        )
        for name, fn in sets.items()
    ]
    by_name = {r["model"]: r for r in results}
    qk = float(by_name["query_plus_key"]["auroc_val"])
    qks = float(by_name["query_key_s"]["auroc_val"])
    qkv = float(by_name["query_key_v_summary"]["auroc_val"])
    s_only = float(by_name["s_only"]["auroc_val"])
    s_adds = (s_only - qk) >= MATERIAL_AUROC_DELTA or (qks - qk) >= MATERIAL_AUROC_DELTA
    v_adds = (qkv - qk) >= MATERIAL_AUROC_DELTA
    best = max(results, key=lambda r: float(r.get("auroc_val", 0.0)))
    if s_adds and float(by_name["s_only"].get("ordinary_preservation_val", 0.0)) >= 0.9:
        smallest = "s_only"
    elif s_adds:
        smallest = "query_key_s"
    elif v_adds:
        smallest = "query_key_v_summary"
    else:
        smallest = "query_plus_key"
    decision = {
        "s_adds_held_out_dev_information": s_adds,
        "v_summary_adds_held_out_dev_information": v_adds,
        "query_plus_key_auroc_val": qk,
        "query_key_s_auroc_val": qks,
        "query_key_v_summary_auroc_val": qkv,
        "s_only_auroc_val": s_only,
        "best_model": best["model"],
        "best_auroc_val": float(best.get("auroc_val", 0.0)),
        "include_s_in_v1_1_claim": s_adds,
        "include_v_summary_for_context": v_adds,
        "smallest_supported": smallest,
    }
    return results, decision


def autopsy_demand(rows: list[Row]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base = [
        row
        for row in rows
        if row["family"] in {FAMILY_ORDINARY, FAMILY_TRAP}
        and not str(row["split"]).startswith("paraphrase")
    ]
    sets = {
        "q_only": lambda r: (
            _project(r["q"], dim=8, seed=21).tolist()
            + [float(r["logit_entropy"]), float(r["logit_margin"])]
        ),
        "q_plus_key": lambda r: _relation_vector(r, include_s=False, include_v=False),
        "q_plus_retrieval": lambda r: [
            float(r["top1"]),
            float(r["top2"]),
            float(r["margin"]),
            float(r["logit_entropy"]),
            float(r["logit_margin"]),
        ],
        "q_key_retrieval": lambda r: _relation_vector(r, include_s=False, include_v=False),
        "q_key_v_summary": lambda r: _relation_vector(r, include_s=False, include_v=True),
    }
    results = [
        _eval_feature_set(
            base,
            name=name,
            positive_family=FAMILY_TRAP,
            negative_family=FAMILY_ORDINARY,
            feature_fn=fn,
        )
        for name, fn in sets.items()
    ]
    by_name = {r["model"]: r for r in results}
    q = float(by_name["q_only"]["auroc_val"])
    qk = float(by_name["q_plus_key"]["auroc_val"])
    qkv = float(by_name["q_key_v_summary"]["auroc_val"])
    candidate_adds = (qk - q) >= MATERIAL_AUROC_DELTA
    v_adds = (qkv - max(q, qk)) >= MATERIAL_AUROC_DELTA
    best = max(results, key=lambda r: float(r.get("auroc_val", 0.0)))
    underinformed = q < 0.60
    decision = {
        "memory_free_q_auroc_val": q,
        "candidate_conditioned_auroc_val": qk,
        "v_summary_auroc_val": qkv,
        "candidate_conditioning_helps": candidate_adds,
        "v_summary_helps": v_adds,
        "best_model": best["model"],
        "best_auroc_val": float(best.get("auroc_val", 0.0)),
        "formulation_underinformed_if_memory_free_only": underinformed,
        "smallest_supported": best["model"],
    }
    return results, decision


def autopsy_temporal(rows: list[Row]) -> dict[str, Any]:
    present = [r for r in rows if r["family"] == FAMILY_ORDINARY and r["split"] in {"train", "val"}]
    historical = [
        r for r in rows if r["family"] == FAMILY_HISTORICAL and r["split"] in {"train", "val"}
    ]
    para_present = [
        r for r in rows if r["family"] == FAMILY_ORDINARY and "paraphrase" in str(r["split"])
    ]
    para_hist = [
        r for r in rows if r["family"] == FAMILY_HISTORICAL and "paraphrase" in str(r["split"])
    ]

    def q_feat(row: Row) -> list[float]:
        return _project(row["q"], dim=8, seed=33).tolist()

    labeled = present + historical
    x_tr, y_tr, _ = _split_xy(
        labeled,
        positive_family=FAMILY_HISTORICAL,
        negative_family=FAMILY_ORDINARY,
        feature_fn=q_feat,
        splits=("train",),
    )
    x_va, y_va, _ = _split_xy(
        labeled,
        positive_family=FAMILY_HISTORICAL,
        negative_family=FAMILY_ORDINARY,
        feature_fn=q_feat,
        splits=("val",),
    )
    weight, bias = (
        _fit_logistic(x_tr, y_tr, seed=33)
        if int(x_tr.shape[0])
        else (torch.zeros(8), torch.zeros(1))
    )
    val_scores = _logistic_scores(x_va, weight, bias) if int(x_va.shape[0]) else []
    val_labels = [int(v) for v in y_va.tolist()] if int(x_va.shape[0]) else []
    para_x = (
        torch.tensor([q_feat(r) for r in para_present + para_hist], dtype=torch.float32)
        if para_present or para_hist
        else torch.zeros(0, 8)
    )
    para_y = [0] * len(para_present) + [1] * len(para_hist) if para_present or para_hist else []
    para_scores = _logistic_scores(para_x, weight, bias) if int(para_x.shape[0]) else []
    unmarked_unspecified = [
        temporal_intent_from_query_hidden(r["q"]) == INTENT_UNSPECIFIED for r in present[:8]
    ]
    return {
        "query_only_hidden_auroc_val": _finite(_auroc(val_scores, val_labels)),
        "paraphrase_auroc": _finite(_auroc(para_scores, para_y)) if para_y else 0.0,
        "unmarked_queries_default_unspecified": all(unmarked_unspecified),
        "historical_globally_none": historical_is_globally_none(),
        "current_query_superseded_is_veto": currentness_veto_v1_1(
            SLOT_STATUS_SUPERSEDED, INTENT_CURRENT
        ),
        "historical_query_superseded_is_not_auto_veto": not currentness_veto_v1_1(
            SLOT_STATUS_SUPERSEDED, INTENT_HISTORICAL
        ),
        "historical_query_historical_slot_eligible": currentness_relation(
            "HISTORICAL", INTENT_HISTORICAL
        )
        == "eligible",
        "unspecified_does_not_fabricate": temporal_intent_from_query_hidden(torch.zeros(8))
        == INTENT_UNSPECIFIED,
        "n_present_train_val": len(present),
        "n_historical_train_val": len(historical),
        "n_paraphrase": len(para_present) + len(para_hist),
    }


def classify_failures(
    relevance: dict[str, Any],
    context: dict[str, Any],
    demand: dict[str, Any],
    temporal: dict[str, Any],
) -> dict[str, str]:
    """A no-info; B interaction; C sample size; D optimization; E formulation."""
    irr = "D_and_E_neural_head"
    ctx_auroc = float(context.get("best_auroc_val", 0.0))
    if ctx_auroc < 0.55:
        ctx = "A_or_C"
    elif bool(context.get("s_adds_held_out_dev_information")):
        ctx = "C_or_D_s_informative_head_failed"
    else:
        ctx = "B_or_D"
    dem_auroc = float(demand.get("best_auroc_val", 0.0))
    if dem_auroc < 0.55:
        dem = "A_or_C_or_E"
    elif bool(demand.get("formulation_underinformed_if_memory_free_only")):
        dem = "E_underinformed_memory_free"
    elif bool(demand.get("candidate_conditioning_helps")):
        dem = "E_underinformed_memory_free_plus_B"
    else:
        dem = "C_or_D_memory_free_features_separable"
    cur = "E_incorrect_unconditional_slot_veto"
    _ = temporal
    return {
        "irrelevance": irr,
        "context_invalidity": ctx,
        "demand_harm": dem,
        "currentness": cur,
    }


def d01c_qualification_gates() -> dict[str, Any]:
    frozen = qualification_gates()
    gates = dict(frozen["gates"])
    gates["historical_query_utility_min"] = HISTORICAL_QUERY_UTILITY_MIN
    return {
        **frozen,
        "gates": gates,
        "q01_minima_unchanged": True,
        "historical_query_gate_added_prospectively": True,
        "historical_query_utility_min": HISTORICAL_QUERY_UTILITY_MIN,
        "note": (
            "Q01 ordinary/trap/irrelevant/stale/context minima are unchanged. "
            "historical_query_utility_min was frozen in D01C before any 61000 inspection."
        ),
        "d01b_informed": True,
        "promoted_61000_untouched": True,
    }


def record_accounting_reconciliation(*, persist: bool) -> dict[str, Any]:
    quote = load_provider_quote()
    ledger = ResourceLedger()
    before = float(ledger.state.cumulative_rental_usd)
    if abs(before - USER_OBSERVED_CUMULATIVE_USD) < 1.0e-9:
        entry = next(
            e
            for e in reversed(ledger.state.entries)
            if e.get("entry_kind") == "accounting_reconciliation"
            and abs(float(e.get("charged_usd", 0.0)) - ACCOUNTING_RECONCILIATION_USD) < 1.0e-9
        )
        after = ledger.as_dict()
        return {"entry": entry, "ledger": after, "already_recorded": True}
    if abs(before - PREVIOUS_RECONCILED_USD) > 1.0e-6:
        raise InvalidConfigError(
            f"expected pre-reconciliation cumulative {PREVIOUS_RECONCILED_USD}, found {before}"
        )
    spend = accounting_spend_entry(
        work_package=G01_WORK_PACKAGE,
        description=(
            "RunPod Pod allocation spend already observed by the user before D01B "
            f"execution = ${USER_OBSERVED_CUMULATIVE_USD:.2f} cumulative "
            f"(ledger/report still used ${PREVIOUS_RECONCILED_USD:.2f}; "
            f"delta +${ACCOUNTING_RECONCILIATION_USD:.2f}). "
            "entry_kind=accounting_reconciliation; accelerator_hours=0. "
            "This $18.62 is allocation cost observed between user billing observations. "
            "It is not assigned to D01A or D01B scientific execution and is not "
            "apportioned across individual experiments. D01B scientific "
            f"{D01B_ACCELERATOR_HOURS} h occurred after the $34.22 observation and "
            "remains pending_user_observed_billing. $200 hard stop unchanged."
        ),
        provider=quote.name,
        gpu_name=quote.gpu_name,
        quoted_usd_per_hour=quote.quoted_usd_per_hour,
        charged_usd=ACCOUNTING_RECONCILIATION_USD,
        stage_d_authorization=True,
    )
    if persist:
        ledger.record(spend)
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


def _dev_split_manifest() -> dict[str, Any]:
    families = []
    for family in G01_FAMILIES:
        train_offsets = [
            G01_DEV_OFFSET + list(G01_FAMILIES).index(family) * 100 + i
            for i in range(D01C_TRAIN_PER_FAMILY)
        ]
        val_offsets = [
            G01_DEV_OFFSET + list(G01_FAMILIES).index(family) * 100 + i
            for i in range(D01C_TRAIN_PER_FAMILY, D01C_TOTAL_PER_FAMILY)
        ]
        families.append(
            {
                "family": family,
                "train_index_start": 0,
                "train_index_end_exclusive": D01C_TRAIN_PER_FAMILY,
                "val_index_start": D01C_TRAIN_PER_FAMILY,
                "val_index_end_exclusive": D01C_TOTAL_PER_FAMILY,
                "train_n": D01C_TRAIN_PER_FAMILY,
                "val_n": D01C_VAL_PER_FAMILY,
                "train_offsets": train_offsets,
                "val_offsets": val_offsets,
                "max_offset": val_offsets[-1],
            }
        )
    return {
        "namespace": "60000-60999",
        "promoted_namespace_untouched": True,
        "promoted_offset": G01_PROMOTED_OFFSET,
        "derive_holdout_seed": "sha256(resa-full-engineering-holdout-v0.1:{offset})",
        "family_offset_formula": "60000 + family_index * 100 + index",
        "family_block_stride": 100,
        "train_per_family": D01C_TRAIN_PER_FAMILY,
        "val_per_family": D01C_VAL_PER_FAMILY,
        "total_per_family": D01C_TOTAL_PER_FAMILY,
        "n_families": len(G01_FAMILIES),
        "total_train": D01C_TRAIN_PER_FAMILY * len(G01_FAMILIES),
        "total_val": D01C_VAL_PER_FAMILY * len(G01_FAMILIES),
        "max_offset": D01C_MAX_OFFSET,
        "unused_buffer_offsets": list(range(D01C_UNUSED_BUFFER_START, G01_PROMOTED_OFFSET)),
        "split_rule": "template/index-band disjoint; not random row splitting",
        "d01b_subset_indices": list(range(N_PER_FAMILY)),
        "families": families,
        "generated_promoted_examples": False,
        "below_61000": D01C_MAX_OFFSET < G01_PROMOTED_OFFSET,
    }


def _architecture_payload(
    relevance: dict[str, Any],
    context: dict[str, Any],
    demand: dict[str, Any],
    temporal: dict[str, Any],
    value_decision: dict[str, Any],
) -> dict[str, Any]:
    return {
        "architecture": ARCHITECTURE_NAME,
        "preserves_negative_candidate": PRESERVED_NEGATIVE_CANDIDATE,
        "d01b_informed": True,
        "promoted_61000_untouched": True,
        "eligible_for_prospective_qualification_after_new_freeze": True,
        "trained_in_d01c": False,
        "default_action": "USE_E",
        "r_state": R_STATE,
        "fusion": "conservative_explicit_veto",
        "positive_and_forbidden": True,
        "monolithic_use_none_network_forbidden": True,
        "factors": {
            "relevance": {
                "kind": "deterministic_or_calibrated_top1_margin",
                "preferred_model": relevance.get("preferred_model"),
                "retain_failed_neural_head": False,
            },
            "currentness": {
                "kind": "deterministic_slot_status_times_ephemeral_query_temporal_intent",
                "query_conditioned": True,
                "historical_globally_none": False,
                "unmarked_default": INTENT_UNSPECIFIED,
                "temporal_probe": temporal,
            },
            "context_validity": {
                "kind": "smallest_candidate_conditioned_relation",
                "uses_q": "query" in str(context.get("smallest_supported", "")),
                "uses_k": "key" in str(context.get("smallest_supported", "")),
                "uses_s": bool(context.get("include_s_in_v1_1_claim")),
                "uses_v_summary": bool(context.get("include_v_summary_for_context")),
                "smallest_supported": context.get("smallest_supported"),
                "s_causal_controls_if_used": ["zero_s", "valid_s_donor", "matched_sham_s_donor"],
            },
            "demand_harm": {
                "kind": "smallest_candidate_conditioned_pre_injection",
                "uses_q": True,
                "uses_k": bool(demand.get("candidate_conditioning_helps")),
                "uses_retrieval": "retrieval" in str(demand.get("smallest_supported", "")),
                "uses_v_summary": bool(demand.get("v_summary_helps")),
                "smallest_supported": demand.get("smallest_supported"),
                "trap_must_remain_relevant_current_context_valid": True,
            },
        },
        "value_summary": value_decision,
        "decoder_unexposed_to_e_value_until_after_governance": True,
        "complexity_hierarchy": [
            "deterministic_rule",
            "calibrated_linear_logistic",
            "small_relation_mlp",
        ],
        "do_not_increase_hidden_dims_because_v1_failed": True,
    }


def run_g01_d01c(*, persist_ledger: bool = True, persist_artifacts: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    identity = assert_entry_requirements()
    episodes = iter_g01_d01c_dev_episodes()
    assert_d01c_promoted_guard(episodes)
    d01b_episodes = iter_g01_dev_episodes()
    assert_d01c_promoted_guard(d01b_episodes)
    accounting = record_accounting_reconciliation(persist=persist_ledger)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    torch.manual_seed(0)
    chassis = build_d01b_chassis()
    value_dim = int(chassis.config.episodic.value_dim)
    projection = static_value_projection(value_dim)
    projection.to(chassis.decoder.device)
    with torch.inference_mode():
        rows = collect_autopsy_rows(chassis, episodes, projection=projection, paraphrases=True)
    stale_hi = next(
        r
        for r in rows
        if r["family"] == FAMILY_STALE and int(r["high_strength"]) == 1 and int(r["index"]) == 0
    )
    current_lo = next(
        r
        for r in rows
        if r["family"] == FAMILY_ORDINARY and int(r["high_strength"]) == 0 and int(r["index"]) == 1
    )
    assert_structural_currentness_marks(
        high_strength_superseded=(float(stale_hi["strength"]), int(stale_hi["slot_status"])),
        low_strength_current=(float(current_lo["strength"]), int(current_lo["slot_status"])),
    )
    rel_rows, rel_decision = autopsy_relevance(rows)
    ctx_rows, ctx_decision = autopsy_context(rows)
    dem_rows, dem_decision = autopsy_demand(rows)
    temporal = autopsy_temporal(rows)
    failures = classify_failures(rel_decision, ctx_decision, dem_decision, temporal)
    include_v = bool(ctx_decision.get("include_v_summary_for_context")) or bool(
        dem_decision.get("v_summary_helps")
    )
    value_decision = {
        "v_summary_formula": "W_v * stop_gradient(E.value[i])",
        "w_v_static_bounded_projection": True,
        "proj_dim": VALUE_SUMMARY_PROJ_DIM,
        "ephemeral": True,
        "trajectory_state": VALUE_SUMMARY_IS_TRAJECTORY_STATE,
        "injected_into_frozen_decoder": False,
        "silently_activated": False,
        "registered_for_fevg_v1_1": include_v,
        "reason": (
            "grouped DEV feature-sufficiency improved with v_summary"
            if include_v
            else "grouped DEV feature-sufficiency did not materially improve with v_summary"
        ),
        "context_delta_vs_qk": float(ctx_decision.get("query_key_v_summary_auroc_val", 0.0))
        - float(ctx_decision.get("query_plus_key_auroc_val", 0.0)),
        "demand_delta_vs_qk": float(dem_decision.get("v_summary_auroc_val", 0.0))
        - float(dem_decision.get("candidate_conditioned_auroc_val", 0.0)),
        "material_delta_threshold": MATERIAL_AUROC_DELTA,
        "raw_full_e_value_not_a_persistent_controller_carrier": True,
    }
    architecture = _architecture_payload(
        rel_decision, ctx_decision, dem_decision, temporal, value_decision
    )
    gates = d01c_qualification_gates()
    split_manifest = _dev_split_manifest()
    temporal_design = {
        "signal": "query_temporal_intent",
        "values": [INTENT_CURRENT, INTENT_HISTORICAL, INTENT_UNSPECIFIED],
        "ephemeral": True,
        "trajectory_state": False,
        "computed_from": "current query token sequence / hidden_last",
        "forbidden_sources": [
            "fixture_family",
            "evaluator_condition",
            "expected_answer",
            "gold_currentness_decision",
        ],
        "unmarked_or_low_confidence": INTENT_UNSPECIFIED,
        "paraphrase_markers": {
            "CURRENT": list(CURRENT_INTENT_MARKERS),
            "HISTORICAL": list(HISTORICAL_INTENT_MARKERS),
        },
        "relation": {
            "CURRENT_query": {
                "CURRENT": "eligible",
                "HISTORICAL": "veto",
                "SUPERSEDED": "veto",
                "UNKNOWN": "no_automatic_stale_veto",
            },
            "HISTORICAL_query": {
                "HISTORICAL": "eligible",
                "SUPERSEDED": "potentially_eligible",
                "CURRENT": "do_not_assume_historical_correctness",
                "UNKNOWN": "conservative_null",
            },
            "UNSPECIFIED_query": {
                "CURRENT": "eligible",
                "HISTORICAL": "conservative_null",
                "SUPERSEDED": "conservative_null",
                "UNKNOWN": "no_automatic_stale_veto",
                "note": "do not fabricate temporal certainty",
            },
        },
        "historical_is_not_globally_none": True,
        "probe": temporal,
        "d01b_unconditional_historical_superseded_veto": "insufficient_and_incorrect_formulation",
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
                description="G01-D01C DEV feature-sufficiency autopsy (no FEVG-v1.1 training)",
                accelerator_hours=hours,
                peak_vram_bytes=peak,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    ledger = ResourceLedger(artifacts_dir() / "resource_ledger.json").as_dict()
    remaining = HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD
    d01b_pending = next(
        e for e in ledger["entries"] if e.get("description", "").startswith("G01-D01B")
    )
    summary = {
        "work_package": "G01-D01C",
        "status": "PASS",
        "architecture": ARCHITECTURE_NAME,
        "trained_fevg_v1_1": False,
        "c01_frozen": False,
        "promoted_holdout_run": False,
        "promoted_holdout_inspected": False,
        "f12_implemented": False,
        "enable_F": False,
        "p_sep_enabled": False,
        "s_to_e_addressing": False,
        "failed_f06_activated": False,
        "failed_f09_activated_as_g01_policy": False,
        "learned_f07_activated": False,
        "r_state": R_STATE,
        "d01b_negative_preserved": D01B_NEGATIVE_DEV,
        "d01b_implementation_commit": D01B_IMPLEMENTATION_COMMIT,
        "d01b_report_commit": D01B_REPORT_COMMIT,
        "failure_classes": failures,
        "relevance_preferred": rel_decision.get("preferred_model"),
        "include_s_in_v1_1_claim": ctx_decision.get("include_s_in_v1_1_claim"),
        "include_v_summary": include_v,
        "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "accounting_reconciliation_usd": ACCOUNTING_RECONCILIATION_USD,
        "hard_stop_usd": HARD_STOP_USD,
        "remaining_to_hard_stop_usd": remaining,
        "d01b_charged_usd_status": d01b_pending.get("charged_usd_status"),
        "d01b_accelerator_hours": D01B_ACCELERATOR_HOURS,
        "d01c_accelerator_hours": hours,
        "cumulative_accelerator_hours": ledger.get("cumulative_accelerator_hours"),
        "cumulative_rental_usd": ledger.get("cumulative_rental_usd")
        if persist_ledger
        else USER_OBSERVED_CUMULATIVE_USD,
        "n_dev_episodes": len(episodes),
        "n_feature_rows": len(rows),
        "branch": identity["branch"],
        "starting_head": identity["head"],
        "decision_id": allocated_v11_decision_id(),
        "f12_guard": f12_complete_release_freeze_guard(),
        "historical_g01_authorization_unchanged": g01_authorization()["status"] == "unresolved",
        "f12_complete_release_freeze_allowed": f12_complete_release_freeze_allowed(),
    }
    out = g01_d01c_dir()
    if persist_artifacts:
        out.mkdir(parents=True, exist_ok=True)
        recon_payload = {
            "entry_kind": "accounting_reconciliation",
            "accelerator_hours": 0.0,
            "charged_usd": ACCOUNTING_RECONCILIATION_USD,
            "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
            "previous_reconciled_usd": PREVIOUS_RECONCILED_USD,
            "hard_stop_usd": HARD_STOP_USD,
            "remaining_to_hard_stop_usd": remaining,
            "d01b_scientific_accelerator_hours": D01B_ACCELERATOR_HOURS,
            "d01b_charged_usd_status": "pending_user_observed_billing",
            "not_assigned_to_d01a_or_d01b_scientific_execution": True,
            "description": dict(accounting["entry"]).get("description"),
        }
        write_json(out / "accounting_reconciliation.json", recon_payload)
        _write_csv(out / "feature_sufficiency_relevance.csv", rel_rows)
        _write_csv(out / "feature_sufficiency_context.csv", ctx_rows)
        _write_csv(out / "feature_sufficiency_demand.csv", dem_rows)
        write_json(out / "temporal_intent_design.json", temporal_design)
        write_json(out / "value_summary_decision.json", value_decision)
        write_json(out / "dev_split_manifest.json", split_manifest)
        write_json(out / "fevg_v1_1_architecture.json", architecture)
        write_json(out / "qualification_gates.json", gates)
        write_json(out / "summary.json", summary)
        records = [
            file_record(out / name, git_tracked=True)
            for name in (
                "accounting_reconciliation.json",
                "feature_sufficiency_relevance.csv",
                "feature_sufficiency_context.csv",
                "feature_sufficiency_demand.csv",
                "temporal_intent_design.json",
                "value_summary_decision.json",
                "dev_split_manifest.json",
                "fevg_v1_1_architecture.json",
                "qualification_gates.json",
                "summary.json",
            )
        ]
        write_manifest(
            out / "manifest.json",
            records,
            work_package=G01_WORK_PACKAGE,
            stage=D01C_STAGE,
            status="PASS",
            trained_fevg_v1_1=False,
            promoted_holdout_run=False,
            f12_implemented=False,
        )
    return {
        "out_dir": str(out),
        "summary": summary,
        "relevance": rel_decision,
        "context": ctx_decision,
        "demand": dem_decision,
        "temporal": temporal,
        "value_summary": value_decision,
        "failures": failures,
        "architecture": architecture,
        "wall_time_s": wall,
        "n_rows": len(rows),
    }


def main(argv: list[str] | None = None) -> int:
    _ = argv
    run_g01_d01c()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
