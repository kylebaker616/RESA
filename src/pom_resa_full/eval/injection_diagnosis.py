"""F02-D01 development-only Qwen injection autopsy. Not a qualification rerun."""

from __future__ import annotations

import math
import unicodedata
from typing import Any

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.frozen_decoder import FrozenDecoder
from pom_resa_full.eval.oracle_payload import encode_value

# Sealed in DR-2026-08-29-RESA-FULL-002 before this module executed any scale sweep.
SEALED_VALUE_SCALE_GRID: tuple[float, ...] = (
    0.01,
    0.05,
    0.1,
    0.5,
    1.0,
    2.0,
    5.0,
    10.0,
    25.0,
    50.0,
)
SEALED_F02_VALUE_SCALE = 50.0
PRINTABLE_NONCE_STRINGS: tuple[str, ...] = tuple(f"resa-d01-nonce-{i:02d}" for i in range(8))
PROTECTED_ARTIFACT_DIRS = frozenset({"F02", "F02_qwen06b"})


def classify_decoded_token(token_id: int, decoded: str, special_ids: set[int]) -> list[str]:
    labels: list[str] = []
    if token_id in special_ids:
        labels.append("special")
    if decoded == "":
        labels.append("empty")
    elif decoded.isspace():
        labels.append("whitespace")
    stripped = decoded.strip()
    if stripped.startswith("<") and stripped.endswith(">") and "0x" in stripped.lower():
        labels.append("byte-like")
    if decoded and all(unicodedata.category(ch).startswith("C") for ch in decoded):
        labels.append("control")
    if decoded and not decoded.isprintable() and "control" not in labels:
        labels.append("nonprintable")
    if not labels:
        labels.append("ordinary")
    return labels


def vector_norms(tensor: torch.Tensor) -> dict[str, Any]:
    flat = tensor.detach().float().reshape(-1)
    l2 = float(torch.linalg.vector_norm(flat).item())
    rms = l2 / math.sqrt(max(flat.numel(), 1))
    return {
        "l2": l2,
        "rms": rms,
        "numel": int(flat.numel()),
        "dtype": str(tensor.dtype).replace("torch.", ""),
        "shape": list(tensor.shape),
    }


def logit_summary(logits: torch.Tensor, target_id: int, *, top_k: int = 8) -> dict[str, Any]:
    last = logits[0, -1].detach().float()
    finite = bool(torch.isfinite(last).all().item())
    logp = F.log_softmax(last, dim=-1)
    top = torch.topk(last, k=min(top_k, last.numel()))
    pred = int(last.argmax().item())
    return {
        "target_id": target_id,
        "target_logit": float(last[target_id].item()),
        "target_logprob": float(logp[target_id].item()),
        "argmax": pred,
        "argmax_logit": float(last[pred].item()),
        "max_abs_logit": float(last.abs().max().item()),
        "finite": finite,
        "has_nan": bool(torch.isnan(last).any().item()),
        "has_inf": bool(torch.isinf(last).any().item()),
        "saturated": (not finite) or float(last.abs().max().item()) > 1.0e4,
        "top": [
            {"id": int(i.item()), "logit": float(v.item())}
            for v, i in zip(top.values, top.indices, strict=True)
        ],
    }


def algebra_canary(
    decoder: FrozenDecoder,
    cue_ids: torch.Tensor,
    answer_token: int,
    *,
    value_scale: float,
) -> dict[str, Any]:
    """lm_head on h, h+V, h-V with no extra transformer block."""
    decoded = decoder.forward(cue_ids)
    hidden = decoded.hidden
    h = hidden[:, -1, :]
    unit = encode_value(decoder, answer_token, value_scale=1.0)
    v = (value_scale * unit).to(device=h.device, dtype=h.dtype)
    weight = decoder.unembedding_weight().detach().to(device=h.device, dtype=torch.float32)
    w_target = weight[answer_token]
    v_f = v.detach().float().reshape(-1)
    h_f = h.detach().float().reshape(-1)
    variants = {
        "h": h,
        "h_plus_V": h + v,
        "h_minus_V": h - v,
    }
    rows: dict[str, Any] = {}
    for name, vec in variants.items():
        logits = decoder.decode_logits(vec.unsqueeze(1))
        rows[name] = {
            **logit_summary(logits, answer_token),
            "hidden_norms": vector_norms(vec),
        }
    competing = []
    base_top = {item["id"] for item in rows["h"]["top"]}
    plus_top = {item["id"] for item in rows["h_plus_V"]["top"]}
    for tok in sorted(base_top | plus_top | {answer_token}):
        competing.append(
            {
                "id": tok,
                "logit_h": float(decoder.decode_logits(h.unsqueeze(1))[0, -1, tok].float().item()),
                "logit_h_plus_V": float(
                    decoder.decode_logits((h + v).unsqueeze(1))[0, -1, tok].float().item()
                ),
            }
        )
    direction = "UNRESOLVED"
    delta = rows["h_plus_V"]["target_logit"] - rows["h"]["target_logit"]
    if rows["h_plus_V"]["has_nan"] or rows["h_plus_V"]["has_inf"] or rows["h_plus_V"]["saturated"]:
        direction = "SCALE_OR_PRECISION_DOMINATED"
    elif delta > 0.25:
        direction = "A_REJECTED_direction_increases_target_logit"
    elif delta < -0.25:
        direction = "A_COMPATIBLE_direction_decreases_target_logit"
    else:
        direction = "WEAK_OR_NULL_DIRECTION"
    return {
        "value_scale": value_scale,
        "answer_token": answer_token,
        "hidden_from_forward_matches_last_token": True,
        "h_norms": vector_norms(h),
        "V_norms": vector_norms(v),
        "unit_unembed_norms": vector_norms(unit),
        "unembedding_row_norm": float(torch.linalg.vector_norm(w_target).item()),
        "dot_W_target_V": float(torch.dot(w_target, v_f).item()),
        "dot_W_target_h": float(torch.dot(w_target, h_f).item()),
        "cosine_h_V": float(F.cosine_similarity(h_f.unsqueeze(0), v_f.unsqueeze(0)).item()),
        "variants": rows,
        "competing_logit_changes": competing,
        "target_logit_delta_h_plus_V": delta,
        "algebra_direction_call": direction,
        "measured_shapes": {
            "hidden": list(hidden.shape),
            "hidden_dtype": str(hidden.dtype).replace("torch.", ""),
            "logits_native": list(decoded.logits.shape),
            "logits_native_dtype": str(decoded.logits.dtype).replace("torch.", ""),
        },
    }


def injection_path_map(*, hidden_shape: list[int], hidden_dtype: str) -> dict[str, Any]:
    return {
        "backbone": "Qwen3ForCausalLM",
        "final_norm": "Qwen3RMSNorm model.norm before last_hidden_state",
        "lm_head": "Linear hidden->vocab, bias=False, tied to embed_tokens",
        "frozen_decoder_tap": "outputs.last_hidden_state (post-RMSNorm)",
        "measured_hidden": {"shape": hidden_shape, "dtype": hidden_dtype},
        "interfaces": {
            "gated_residual": {
                "query": "hidden[:, -1, :] post-final-RMSNorm",
                "value_enters": "last-token residual add: h <- h + g * mix(V)",
                "relative_to_final_rmsnorm": "after",
                "transformer_block_after_injection": False,
                "norm_after_injection": False,
                "lm_head_applied_to": "injected last-hidden (decode_logits)",
            },
            "cross_attention": {
                "query": "hidden[:, -1:, :] post-final-RMSNorm",
                "value_enters": "identity multi-head attn over occupied V, residual add",
                "relative_to_final_rmsnorm": "after",
                "transformer_block_after_injection": False,
                "norm_after_injection": False,
                "lm_head_applied_to": "injected last-hidden (decode_logits)",
            },
            "kv_prefix": {
                "query": "none at last-hidden; V rows become prefix inputs_embeds",
                "value_enters": "cat(V_occupied, token_embeds) then full transformer re-forward",
                "relative_to_final_rmsnorm": (
                    "before (prefix exists prior to all 28 layers and RMSNorm)"
                ),
                "transformer_block_after_injection": True,
                "norm_after_injection": True,
                "lm_head_applied_to": "re-forward logits with prefix positions dropped",
            },
        },
    }


def audit_token_ids(
    tokenizer: Any,
    token_ids: list[int],
) -> list[dict[str, Any]]:
    special = set(int(i) for i in tokenizer.all_special_ids)
    rows: list[dict[str, Any]] = []
    for token_id in token_ids:
        decoded = tokenizer.decode([token_id], skip_special_tokens=False)
        encoded = tokenizer.encode(decoded, add_special_tokens=False)
        rows.append(
            {
                "token_id": token_id,
                "decoded": decoded,
                "decoded_repr": repr(decoded),
                "labels": classify_decoded_token(token_id, decoded, special),
                "reencoded_ids": [int(x) for x in encoded],
                "round_trip_identity": encoded == [token_id],
            }
        )
    return rows


def printable_nonce_lengths(tokenizer: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for text in PRINTABLE_NONCE_STRINGS:
        ids = tokenizer.encode(text, add_special_tokens=False)
        rows.append(
            {
                "text": text,
                "n_tokens": len(ids),
                "token_ids": [int(x) for x in ids],
                "used_for_qualification": False,
            }
        )
    return rows
