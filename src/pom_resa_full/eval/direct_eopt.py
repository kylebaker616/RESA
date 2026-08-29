"""DirectEOpt-v1: optimize E with frozen reader/backbone. Diagnostic only.

Not part of the amortized writer path. Used only if the forward writer fails
despite a qualified reader and adequate key geometry.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.frozen_decoder import FrozenDecoder
from pom_resa_full.chassis import IntegratedChassis
from pom_resa_full.config import DirectEOptSpec
from pom_resa_full.eval.oracle_payload import encode_key
from pom_resa_full.state.schema import EpisodicState, IntegratedMemoryState
from pom_resa_full.training.curriculum import BindingEvent, cue_ids
from pom_resa_full.training.objectives import probe_nll


def run_direct_eopt(
    chassis: IntegratedChassis,
    decoder: FrozenDecoder,
    targets: tuple[BindingEvent, ...],
    spec: DirectEOptSpec,
    *,
    value_scale: float,
) -> dict[str, Any]:
    """Optimize E.values; keys frozen to cue last-hidden. Writer is not used."""
    _ = value_scale
    n = len(targets)
    n_slots = int(chassis.config.episodic.n_slots)
    key_dim = int(chassis.config.episodic.key_dim)
    keys = torch.zeros(n_slots, key_dim)
    occupancy = torch.zeros(n_slots)
    strength = torch.zeros(n_slots)
    queries: list[torch.Tensor] = []
    answers: list[int] = []
    for i, event in enumerate(targets):
        keys[i] = encode_key(decoder, cue_ids(event))
        occupancy[i] = 1.0
        strength[i] = 1.0
        queries.append(decoder.forward(cue_ids(event)).hidden[0, -1].detach().float().cpu())
        answers.append(event.answer_token)
    device = torch.device(decoder.device)
    key_dev = keys.to(device=device)
    param = torch.nn.Parameter(torch.zeros(n_slots, key_dim, device=device))
    opt = torch.optim.Adam([param], lr=spec.lr)
    losses: list[float] = []
    decoder.assert_still_frozen()
    gate = float(chassis.config.reader.gate)
    eps = float(chassis.config.reader.l2_eps)
    n_occ = n
    for _ in range(spec.steps):
        opt.zero_grad()
        loss = param.sum() * 0.0
        k_hat = F.normalize(key_dev[:n_occ].float(), dim=-1)
        for i, query in enumerate(queries):
            q_hat = F.normalize(query.to(device=device).float(), dim=-1)
            scores = k_hat @ q_hat
            slot = int(scores.argmax().item())
            retrieved = param[slot]
            injected = query.to(device=device).float() + gate * retrieved
            logits = decoder.decode_logits(
                injected.unsqueeze(0).unsqueeze(0).to(dtype=decoder.dtype),
                allow_grad=True,
            )
            loss = loss + probe_nll(logits, answers[i])
        if n:
            loss = loss / float(n)
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        losses.append(float(loss.detach().item()))
        decoder.assert_still_frozen()
        _ = eps
    final = EpisodicState(
        keys=keys.detach(),
        values=param.detach().cpu(),
        occupancy=occupancy,
        strength=strength,
    )
    chassis.state = IntegratedMemoryState(E=final, work_package="F03-direct-eopt")
    correct = 0
    for event in targets:
        logits = chassis.probe(cue_ids(event))
        pred = int(logits[0, -1].argmax().item())
        if pred == event.answer_token:
            correct += 1
    acc = correct / float(n) if n else 0.0
    return {
        "promoted_to_main_path": False,
        "steps": spec.steps,
        "final_loss": losses[-1] if losses else None,
        "accuracy": acc,
        "n": n,
        "useful_e_exists": acc >= 0.75,
        "trainable_writer_parameters": 0,
        "optimized": "E.values",
        "reader_frozen": True,
        "backbone_frozen": True,
    }
