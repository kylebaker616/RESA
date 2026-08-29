"""SQualification-v1: geometry diagnostic, deployed readout, causal donor swap."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from pom_resa_full.config import ThresholdSpec
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.memory.context_state import GDN2ContextState
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import ContextState, IntegratedMemoryState, replace_component


def pairwise_cosines(states: list[torch.Tensor]) -> list[float]:
    values: list[float] = []
    stacked = [s.float().reshape(-1) for s in states]
    for i in range(len(stacked)):
        left = F.normalize(stacked[i].unsqueeze(0), dim=-1).squeeze(0)
        for j in range(i + 1, len(stacked)):
            right = F.normalize(stacked[j].unsqueeze(0), dim=-1).squeeze(0)
            values.append(float((left * right).sum().item()))
    return values


def effective_rank(states: list[torch.Tensor]) -> dict[str, float]:
    """Participation ratio of the centered covariance spectrum."""
    if len(states) < 2:
        return {"effective_rank": 0.0, "participation_ratio": 0.0, "n": float(len(states))}
    mat = torch.stack([s.float().reshape(-1) for s in states], dim=0)
    centered = mat - mat.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / float(max(1, mat.shape[0] - 1))
    eig = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    total = float(eig.sum().item())
    if total <= 0.0:
        return {
            "effective_rank": 0.0,
            "participation_ratio": 0.0,
            "n": float(mat.shape[0]),
            "leading_eig": 0.0,
        }
    frac = eig / eig.sum()
    pr = float((frac.sum() ** 2 / (frac.pow(2).sum().clamp_min(1e-12))).item())
    return {
        "effective_rank": pr,
        "participation_ratio": pr,
        "n": float(mat.shape[0]),
        "leading_eig": float(eig.max().item()),
        "eig_sum": total,
    }


def within_between_distance(
    labeled: list[tuple[int, torch.Tensor]],
) -> dict[str, float]:
    by_label: dict[int, list[torch.Tensor]] = {}
    for label, tensor in labeled:
        by_label.setdefault(int(label), []).append(tensor.float().reshape(-1))
    within: list[float] = []
    between: list[float] = []
    labels = sorted(by_label)
    for lab, group in by_label.items():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                within.append(float((group[i] - group[j]).norm().item()))
        for other in labels:
            if other <= lab:
                continue
            for left in group:
                for right in by_label[other]:
                    between.append(float((left - right).norm().item()))
    return {
        "mean_within": float(sum(within) / len(within)) if within else 0.0,
        "mean_between": float(sum(between) / len(between)) if between else 0.0,
        "n_within": float(len(within)),
        "n_between": float(len(between)),
    }


def geometry_warning(
    *,
    mean_pairwise_cosine: float,
    rank: float,
    thresholds: ThresholdSpec,
) -> bool:
    return (mean_pairwise_cosine > thresholds.s_geometry_max_mean_cosine) or (
        rank < thresholds.s_geometry_min_effective_rank
    )


def deployed_readout_row(
    module: GDN2ContextState,
    state: ContextState,
    *,
    schema_id: int,
    seed: int,
    partition: str,
    variant: str,
) -> dict[str, Any]:
    logits = module.readout.logits(state.hidden)
    pred = int(logits.argmax().item())
    return {
        "schema_id": schema_id,
        "predicted": pred,
        "correct": int(pred == schema_id),
        "logit_0": float(logits[0].item()),
        "logit_1": float(logits[1].item()),
        "seed": seed,
        "partition": partition,
        "variant": variant,
    }


def flattened_probe_accuracy(
    states: list[tuple[int, torch.Tensor]],
) -> float:
    """Diagnostic linear probe on flattened S. Cannot replace deployed readout."""
    if len(states) < 4:
        return 0.0
    x = torch.stack([s.float().reshape(-1) for _, s in states], dim=0)
    y = torch.tensor([lab for lab, _ in states], dtype=torch.long)
    n, dim = x.shape
    probe = torch.nn.Linear(dim, 2)
    opt = torch.optim.SGD(probe.parameters(), lr=0.1)
    for _ in range(80):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(probe(x), y)
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
    pred = probe(x).argmax(dim=-1)
    return float((pred == y).float().mean().item())


def sham_state(template: ContextState, *, seed: int) -> ContextState:
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(template.hidden.shape, generator=g, dtype=torch.float32)
    scale = float(template.hidden.float().norm().clamp_min(1e-12).item())
    sham = F.normalize(noise.reshape(1, -1), dim=-1).reshape_as(template.hidden) * scale
    return ContextState(hidden=sham)


def donor_swap_row(
    module: GDN2ContextState,
    recipient: IntegratedMemoryState,
    donor_s: ContextState,
    *,
    expected_schema: int,
    kind: str,
    seed: int,
) -> dict[str, Any]:
    if recipient.E is None:
        raise InvalidConfigError("SQ3 recipient must keep E present (may be empty)")
    e_hash_before = hash_state(replace_component(recipient, S=None))
    swapped = replace_component(recipient, S=donor_s.clone())
    e_hash_after = hash_state(replace_component(swapped, S=None))
    logits = module.readout.logits(swapped.S.hidden if swapped.S is not None else donor_s.hidden)
    pred = int(logits.argmax().item())
    return {
        "kind": kind,
        "expected_schema": expected_schema,
        "predicted": pred,
        "correct": int(pred == expected_schema),
        "e_hash_unchanged": int(e_hash_before == e_hash_after),
        "seed": seed,
        "logit_0": float(logits[0].item()),
        "logit_1": float(logits[1].item()),
    }


def classify_squal(
    *,
    readout_acc: float,
    donor_acc: float,
    sham_acc: float,
    e_hash_ok: bool,
    thresholds: ThresholdSpec,
) -> str:
    if readout_acc < thresholds.squal_readout_min_accuracy:
        return "SQUAL_FAIL_READOUT"
    if (not e_hash_ok) or donor_acc < thresholds.squal_donor_min_accuracy:
        return "SQUAL_FAIL_CAUSAL"
    if sham_acc > thresholds.squal_sham_max_accuracy:
        return "SQUAL_FAIL_CAUSAL"
    return "SQUAL_PASS"
