"""G01-D01F2-D01 development-only 8B reader/projection autopsy helpers.

Not a qualification rerun. Cannot SELECTIVE_PASS. Native 4096-d vectors are
diagnostic only and are never inherited POM state.
"""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.frozen_decoder import FrozenDecoder
from pom_resa_full.backbone.memory_interface import MemoryInterface, MemoryReadResult
from pom_resa_full.backbone.read_interfaces import cosine_matrix, cosine_top1_select
from pom_resa_full.backbone.static_projection import StaticSharedProjection
from pom_resa_full.config import ReaderSpec
from pom_resa_full.eval.injection_diagnosis import logit_summary, vector_norms
from pom_resa_full.eval.oracle_payload import OracleBinding, encode_key, encode_value
from pom_resa_full.memory.governance import GovernanceDecision
from pom_resa_full.state.schema import EpisodicState, IntegratedMemoryState
from pom_resa_full.telemetry.traces import ReadTrace

# EncodeValue absolute scale: multiplier of the L2-normalized frozen unembed row.
# 50.0 is the sealed historical F02 EncodeValue convention, not an extra factor.
PREREGISTERED_SCALE_GRID: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0)
SEALED_ENCODE_VALUE_SCALE = 50.0
SCALE_CONVENTION = "encode_value_absolute_l2_unit_unembed_multiplier"

CLASS_A = "NATIVE_OUTPUT_DIRECTION_FAILURE"
CLASS_B = "INJECTION_LOCATION_OR_IMPLEMENTATION_FAILURE"
CLASS_C = "PCA_PROJECTION_FUNCTIONALLY_DESTRUCTIVE"
CLASS_D = "ADDRESSABILITY_FAILURE"
CLASS_E = "MULTIPLE"
CLASS_F = "DIAGNOSTIC_INCONCLUSIVE"
ALLOWED_CLASSES: tuple[str, ...] = (CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F)

ALT_A_ID = "ALT-A"
ALT_A_KIND = "svd_unembed_ncenter_tied"
ALT_B_ID = "ALT-B"
ALT_B_KIND = "svd_last_mlp_down_proj_tied"
PREREGISTERED_PROJECTION_ALTERNATIVES: tuple[dict[str, Any], ...] = (
    {
        "id": ALT_A_ID,
        "kind": ALT_A_KIND,
        "canonical_e_dim": 1024,
        "uses_f02_labels": False,
        "principle": (
            "output-aware rank-1024 SVD of ALL frozen lm_head/unembedding rows; "
            "no centering; no cue/answer subset"
        ),
    },
    {
        "id": ALT_B_ID,
        "kind": ALT_B_KIND,
        "canonical_e_dim": 1024,
        "uses_f02_labels": False,
        "principle": (
            "deterministic SVD of frozen last-layer MLP down_proj columns in hidden space"
        ),
    },
)


def _trace(
    *,
    interface: str,
    occupied: list[int],
    alpha: torch.Tensor | None,
    decision: GovernanceDecision,
    injected: bool,
    layer: int,
) -> ReadTrace:
    from pom_resa_full.backbone.read_interfaces import _trace as base_trace

    return base_trace(
        interface=interface,
        occupied=occupied,
        alpha=alpha,
        decision=decision,
        injected=injected,
        layer=layer,
    )


class CorrectSlotBypassProjectedInterface(MemoryInterface):
    """Diagnostic: inject the registered slot's projected value. Not a reader."""

    variant = "gated_residual"
    name = "correct_slot_bypass_projected_diagnostic"

    def __init__(
        self,
        spec: ReaderSpec,
        projection: StaticSharedProjection,
        cue_token_to_slot: dict[int, int],
    ) -> None:
        self.spec = spec
        self.projection = projection
        self.cue_token_to_slot = dict(cue_token_to_slot)

    def is_noop(self) -> bool:
        return False

    def read(
        self,
        hidden: torch.Tensor,
        state: IntegratedMemoryState,
        decision: GovernanceDecision,
        *,
        decoder: object | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> MemoryReadResult:
        _ = decoder
        if decision.source == "NONE" or decision.injection_strength == 0.0 or state.E is None:
            return MemoryReadResult(
                hidden=hidden,
                injected=False,
                source="NONE",
                trace=_trace(
                    interface=self.variant,
                    occupied=[],
                    alpha=None,
                    decision=decision,
                    injected=False,
                    layer=self.spec.injection_layer,
                ),
            )
        if input_ids is None:
            return MemoryReadResult(
                hidden=hidden,
                injected=False,
                source="NONE",
                trace=_trace(
                    interface=self.variant,
                    occupied=[],
                    alpha=None,
                    decision=decision,
                    injected=False,
                    layer=self.spec.injection_layer,
                ),
            )
        cue = int(input_ids[0, -1].item())
        slot = self.cue_token_to_slot.get(cue)
        if slot is None or float(state.E.occupancy[slot].item()) <= 0.0:
            return MemoryReadResult(
                hidden=hidden,
                injected=False,
                source="NONE",
                trace=_trace(
                    interface=self.variant,
                    occupied=[],
                    alpha=None,
                    decision=decision,
                    injected=False,
                    layer=self.spec.injection_layer,
                ),
            )
        last = hidden[:, -1, :]
        value_e = state.E.values[slot].to(device=last.device)
        retrieved_h = self.projection.project_up(value_e).to(device=last.device, dtype=last.dtype)
        n = int(state.E.keys.shape[0])
        alpha = torch.zeros(1, n, device=last.device, dtype=torch.float32)
        alpha[0, slot] = 1.0
        injected_hidden = hidden.clone()
        delta = self.spec.gate * decision.injection_strength * retrieved_h
        injected_hidden[:, -1, :] = last + delta
        return MemoryReadResult(
            hidden=injected_hidden,
            injected=True,
            source="E",
            trace=_trace(
                interface=self.variant,
                occupied=[slot],
                alpha=alpha,
                decision=decision,
                injected=True,
                layer=self.spec.injection_layer,
            ),
        )


def native_value(decoder: FrozenDecoder, answer_token: int, *, scale: float) -> torch.Tensor:
    return encode_value(decoder, answer_token, value_scale=scale)


def algebra_at_lm_head(
    decoder: FrozenDecoder,
    cue_ids: torch.Tensor,
    answer_token: int,
    value: torch.Tensor,
) -> dict[str, Any]:
    """Apply lm_head to h, h+V, h-V. No projection, no address, no extra block."""
    decoded = decoder.forward(cue_ids)
    hidden = decoded.hidden
    h = hidden[:, -1, :]
    v = value.to(device=h.device, dtype=h.dtype).reshape(-1)
    if int(v.numel()) != int(h.shape[-1]):
        raise ValueError("diagnostic value dim must match lm_head input hidden dim")
    weight = decoder.unembedding_weight().detach().to(device=h.device, dtype=torch.float32)
    w_target = weight[answer_token]
    h_f = h.detach().float().reshape(-1)
    v_f = v.detach().float()
    variants = {"h": h, "h_plus_V": h + v, "h_minus_V": h - v}
    rows: dict[str, Any] = {}
    for name, vec in variants.items():
        logits = decoder.decode_logits(vec.unsqueeze(1))
        rows[name] = {**logit_summary(logits, answer_token), "hidden_norms": vector_norms(vec)}
    delta = rows["h_plus_V"]["target_logit"] - rows["h"]["target_logit"]
    plus = rows["h_plus_V"]
    raises = bool(delta > 0.0)
    argmax_ok = int(plus["argmax"]) == int(answer_token)
    finite = bool(plus["finite"] and not plus["has_nan"] and not plus["has_inf"])
    return {
        "answer_token": answer_token,
        "h_norms": vector_norms(h),
        "V_norms": vector_norms(v),
        "dot_W_target_h": float(torch.dot(w_target, h_f).item()),
        "dot_W_target_V": float(torch.dot(w_target, v_f).item()),
        "cosine_h_V": float(F.cosine_similarity(h_f.unsqueeze(0), v_f.unsqueeze(0)).item()),
        "variants": rows,
        "target_logit_delta_h_plus_V": delta,
        "raises_target_logit": raises,
        "argmax_is_target": argmax_ok,
        "finite": finite,
        "saturated": bool(plus["saturated"]),
        "direction_valid_for_binding": bool(raises and argmax_ok and finite),
        "hidden_from_forward_matches_last_token": True,
        "measured_shapes": {
            "hidden": list(hidden.shape),
            "hidden_dtype": str(hidden.dtype).replace("torch.", ""),
            "logits_native": list(decoded.logits.shape),
        },
    }


def reconstruction_metrics(
    decoder: FrozenDecoder,
    cue_ids: torch.Tensor,
    answer_token: int,
    v_native: torch.Tensor,
    projection: StaticSharedProjection,
) -> dict[str, Any]:
    z = projection.project_down(v_native)
    v_recon = projection.project_up(z)
    native_f = v_native.detach().float().reshape(-1)
    recon_f = v_recon.detach().float().reshape(-1).to(device=native_f.device)
    rel_l2 = float(
        (
            torch.linalg.vector_norm(native_f - recon_f)
            / torch.linalg.vector_norm(native_f).clamp_min(1.0e-12)
        ).item()
    )
    cosine = float(F.cosine_similarity(native_f.unsqueeze(0), recon_f.unsqueeze(0)).item())
    native_alg = algebra_at_lm_head(decoder, cue_ids, answer_token, v_native)
    recon_alg = algebra_at_lm_head(decoder, cue_ids, answer_token, v_recon)
    return {
        "cosine_native_recon": cosine,
        "relative_l2": rel_l2,
        "z_dim": int(z.reshape(-1).numel()),
        "native": native_alg,
        "recon": recon_alg,
        "dot_W_target_V_native": native_alg["dot_W_target_V"],
        "dot_W_target_V_recon": recon_alg["dot_W_target_V"],
        "argmax_h_plus_native": native_alg["variants"]["h_plus_V"]["argmax"],
        "argmax_h_plus_recon": recon_alg["variants"]["h_plus_V"]["argmax"],
        "logprob_lift_native": (
            native_alg["variants"]["h_plus_V"]["target_logprob"]
            - native_alg["variants"]["h"]["target_logprob"]
        ),
        "logprob_lift_recon": (
            recon_alg["variants"]["h_plus_V"]["target_logprob"]
            - recon_alg["variants"]["h"]["target_logprob"]
        ),
        "recon_argmax_is_target": bool(recon_alg["argmax_is_target"]),
        "native_argmax_is_target": bool(native_alg["argmax_is_target"]),
    }


def last_mlp_down_proj_weight(decoder: FrozenDecoder) -> torch.Tensor:
    module = decoder.module
    inner = getattr(module, "model", None)
    if inner is None:
        raise RuntimeError("Qwen3-8B missing model.model")
    layers = getattr(inner, "layers", None)
    if layers is None or len(layers) < 1:
        raise RuntimeError("Qwen3-8B missing decoder layers")
    mlp = layers[-1].mlp
    down = getattr(mlp, "down_proj", None)
    if down is None:
        raise RuntimeError("Qwen3-8B last layer missing mlp.down_proj")
    return cast(torch.Tensor, down.weight.detach())


def map_injection_path(decoder: FrozenDecoder, cue_ids: torch.Tensor) -> dict[str, Any]:
    """Hook the exact local Qwen3-8B scientific forward. No retuning."""
    module = decoder.module
    decoder.module.eval()
    inner = getattr(module, "model", None)
    if inner is None:
        raise RuntimeError("expected Qwen3ForCausalLM.model")
    events: list[dict[str, Any]] = []
    lm_head_input: dict[str, Any] | None = None
    norm_input: dict[str, Any] | None = None
    norm_output: dict[str, Any] | None = None

    def _tensor_meta(name: str, tensor: torch.Tensor) -> dict[str, Any]:
        return {
            "name": name,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).replace("torch.", ""),
            "storage_id": int(id(tensor)),
        }

    def _embed_hook(_mod: Any, _inputs: Any, output: Any) -> None:
        out = output[0] if isinstance(output, tuple) else output
        if torch.is_tensor(out):
            events.append(_tensor_meta("token_embeddings", out))

    def _block_hook(index: int) -> Any:
        def hook(_mod: Any, _inputs: Any, output: Any) -> None:
            out = output[0] if isinstance(output, tuple) else output
            if torch.is_tensor(out):
                events.append(_tensor_meta(f"decoder_block_{index}", out))

        return hook

    def _norm_hook(_mod: Any, inputs: Any, output: Any) -> None:
        nonlocal norm_input, norm_output
        inp = inputs[0] if isinstance(inputs, tuple) else inputs
        out = output[0] if isinstance(output, tuple) else output
        if torch.is_tensor(inp):
            meta = _tensor_meta("final_rmsnorm_input", inp)
            events.append(meta)
            norm_input = meta
        if torch.is_tensor(out):
            meta = _tensor_meta("final_rmsnorm_output", out)
            events.append(meta)
            norm_output = meta

    def _lm_hook(_mod: Any, inputs: Any, output: Any) -> None:
        nonlocal lm_head_input
        inp = inputs[0] if isinstance(inputs, tuple) else inputs
        out = output[0] if isinstance(output, tuple) else output
        if torch.is_tensor(inp):
            lm_head_input = _tensor_meta("lm_head_input", inp)
            events.append(lm_head_input)
        if torch.is_tensor(out):
            events.append(_tensor_meta("lm_head_output", out))

    handles = []
    embed = cast(torch.nn.Module, inner.embed_tokens)
    handles.append(embed.register_forward_hook(_embed_hook))
    layers = inner.layers
    for i, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(_block_hook(i)))
    handles.append(inner.norm.register_forward_hook(_norm_hook))
    lm_head = cast(torch.nn.Module, module.lm_head)
    handles.append(lm_head.register_forward_hook(_lm_hook))
    decoded = decoder.forward(cue_ids)
    for handle in handles:
        handle.remove()
    last_hidden = decoded.hidden
    last_meta = _tensor_meta("last_hidden_state_returned_by_HF", last_hidden)
    same_as_norm_out = False
    same_as_lm_in = False
    if norm_output is not None:
        same_as_norm_out = list(last_hidden.shape) == list(norm_output["shape"]) and str(
            last_hidden.dtype
        ).replace("torch.", "") == str(norm_output["dtype"])
    if lm_head_input is not None:
        same_as_lm_in = list(last_hidden.shape) == list(lm_head_input["shape"]) and str(
            last_hidden.dtype
        ).replace("torch.", "") == str(lm_head_input["dtype"])
    # Empirical equality of last_hidden vs hooked lm_head input (scientific path).
    allclose_lm = False
    if lm_head_input is not None:
        # Re-run is unnecessary: decoder.forward already applied lm_head to last_hidden.
        recon = decoder.decode_logits(last_hidden)
        allclose_lm = bool(
            torch.allclose(recon.float(), decoded.logits.float(), atol=1.0e-5, rtol=1.0e-5)
        )
    embed_w = getattr(embed, "weight", None)
    head_w = getattr(lm_head, "weight", None)
    tied = (
        isinstance(embed_w, torch.Tensor)
        and isinstance(head_w, torch.Tensor)
        and int(embed_w.data_ptr()) == int(head_w.data_ptr())
    )
    return {
        "backbone": type(module).__name__,
        "n_decoder_blocks": int(len(layers)),
        "use_cache": False,
        "model_eval": True,
        "backbone_frozen": True,
        "events": events,
        "final_rmsnorm_input": norm_input,
        "final_rmsnorm_output": norm_output,
        "last_hidden_state_returned_by_HF": last_meta,
        "lm_head_input": lm_head_input,
        "lm_head": {
            "module": "lm_head",
            "bias": bool(getattr(module.lm_head, "bias", None) is not None),
            "tied_to_embed": tied,
        },
        "last_hidden_matches_final_rmsnorm_output_shape": same_as_norm_out,
        "last_hidden_matches_lm_head_input_shape": same_as_lm_in,
        "decode_logits_on_last_hidden_equals_forward_logits": allclose_lm,
        "projected_reader_injection": {
            "relative_to_final_rmsnorm": "after",
            "between_additional_transform_and_lm_head": False,
            "directly_into_lm_head_input": True,
            "tensor_object_modified": (
                "clone of FrozenDecoder.forward last_hidden_state; last-token residual "
                "h <- h + g * project_up(retrieved_E); then FrozenDecoder.decode_logits"
            ),
            "hook_ordering": [
                "token_embeddings",
                "decoder_block_0 .. decoder_block_{n-1}",
                "final_rmsnorm_input",
                "final_rmsnorm_output == last_hidden_state",
                "lm_head_input (scientific decode_logits after optional residual add)",
                "lm_head_output",
            ],
            "injection_layer_config": -1,
            "transformer_block_after_injection": False,
            "norm_after_injection": False,
        },
    }


def native_single_slot_bank(
    decoder: FrozenDecoder,
    binding: OracleBinding,
    *,
    n_slots: int,
    value_scale: float,
) -> EpisodicState:
    hidden = decoder.hidden_dim()
    keys = torch.zeros(n_slots, hidden)
    values = torch.zeros(n_slots, hidden)
    occupancy = torch.zeros(n_slots)
    strength = torch.zeros(n_slots)
    keys[binding.slot] = encode_key(decoder, binding.cue_ids())
    values[binding.slot] = native_value(decoder, binding.answer_token, scale=value_scale)
    occupancy[binding.slot] = 1.0
    strength[binding.slot] = 1.0
    return EpisodicState(keys=keys, values=values, occupancy=occupancy, strength=strength)


def projected_single_slot_bank(
    decoder: FrozenDecoder,
    binding: OracleBinding,
    projection: StaticSharedProjection,
    *,
    n_slots: int,
    value_scale: float,
) -> EpisodicState:
    e_dim = projection.e_dim
    keys = torch.zeros(n_slots, e_dim)
    values = torch.zeros(n_slots, e_dim)
    occupancy = torch.zeros(n_slots)
    strength = torch.zeros(n_slots)
    keys[binding.slot] = (
        projection.project_down(encode_key(decoder, binding.cue_ids())).detach().cpu()
    )
    values[binding.slot] = (
        projection.project_down(native_value(decoder, binding.answer_token, scale=value_scale))
        .detach()
        .cpu()
    )
    occupancy[binding.slot] = 1.0
    strength[binding.slot] = 1.0
    return EpisodicState(keys=keys, values=values, occupancy=occupancy, strength=strength)


def key_geometry_report(
    decoder: FrozenDecoder,
    bindings: list[OracleBinding],
    projection: StaticSharedProjection,
) -> dict[str, Any]:
    native_keys = [encode_key(decoder, b.cue_ids()).float() for b in bindings]
    native_para = [
        encode_key(decoder, torch.tensor([[b.cue_token, b.cue_token]], dtype=torch.long)).float()
        for b in bindings
    ]
    proj_keys = [projection.project_down(k).float().cpu() for k in native_keys]
    proj_para = [projection.project_down(k).float().cpu() for k in native_para]

    def _pair_cos(vecs: list[torch.Tensor]) -> list[float]:
        out: list[float] = []
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                out.append(
                    float(F.cosine_similarity(vecs[i].unsqueeze(0), vecs[j].unsqueeze(0)).item())
                )
        return out

    def _norms(vecs: list[torch.Tensor]) -> dict[str, float]:
        ns = [float(torch.linalg.vector_norm(v).item()) for v in vecs]
        return {
            "min": min(ns) if ns else 0.0,
            "max": max(ns) if ns else 0.0,
            "mean": float(sum(ns) / len(ns)) if ns else 0.0,
        }

    def _score_matrix(queries: list[torch.Tensor], keys: list[torch.Tensor]) -> list[list[float]]:
        q = torch.stack(queries)
        k = torch.stack(keys).to(device=q.device, dtype=q.dtype)
        scores = cosine_matrix(q, k, eps=1.0e-12)
        return [[float(x) for x in row] for row in scores.cpu().tolist()]

    native_distinct = _pair_cos(native_keys)
    proj_distinct = _pair_cos(proj_keys)
    native_para_c = [
        float(F.cosine_similarity(native_keys[i].unsqueeze(0), native_para[i].unsqueeze(0)).item())
        for i in range(len(bindings))
    ]
    proj_para_c = [
        float(F.cosine_similarity(proj_keys[i].unsqueeze(0), proj_para[i].unsqueeze(0)).item())
        for i in range(len(bindings))
    ]
    native_scores = _score_matrix(native_keys, native_keys)
    proj_scores = _score_matrix(proj_keys, proj_keys)

    def _ranks(matrix: list[list[float]]) -> list[int]:
        ranks: list[int] = []
        for i, row in enumerate(matrix):
            order = sorted(range(len(row)), key=lambda j: row[j], reverse=True)
            ranks.append(int(order.index(i) + 1))
        return ranks

    return {
        "p_sep_enabled": False,
        "p_sep_not_licensed": True,
        "native_4096": {
            "distinct_pair_cosine": native_distinct,
            "mean_distinct": (
                float(sum(native_distinct) / len(native_distinct)) if native_distinct else 0.0
            ),
            "paraphrase_repeat_cosine": native_para_c,
            "mean_paraphrase": (
                float(sum(native_para_c) / len(native_para_c)) if native_para_c else 0.0
            ),
            "norm_distribution": _norms(native_keys),
            "cue_key_score_matrix": native_scores,
            "correct_slot_rank": _ranks(native_scores),
        },
        "projected_1024": {
            "distinct_pair_cosine": proj_distinct,
            "mean_distinct": (
                float(sum(proj_distinct) / len(proj_distinct)) if proj_distinct else 0.0
            ),
            "paraphrase_repeat_cosine": proj_para_c,
            "mean_paraphrase": float(sum(proj_para_c) / len(proj_para_c)) if proj_para_c else 0.0,
            "norm_distribution": _norms(proj_keys),
            "cue_key_score_matrix": proj_scores,
            "correct_slot_rank": _ranks(proj_scores),
        },
    }


def cosine_top1_address_diagnostic(
    decoder: FrozenDecoder,
    bindings: list[OracleBinding],
    projection: StaticSharedProjection,
    intact: EpisodicState,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    n_ok = 0
    for binding in bindings:
        hidden = encode_key(decoder, binding.cue_ids())
        query = projection.project_down(hidden).unsqueeze(0)
        _retrieved, alpha, occupied = cosine_top1_select(query, intact, eps=1.0e-12)
        selected = int(alpha[0].argmax().item()) if occupied else None
        ok = selected == binding.slot
        n_ok += int(ok)
        rows.append(
            {
                "binding_id": binding.id,
                "registered_slot": binding.slot,
                "selected_slot": selected,
                "correct": ok,
            }
        )
    return {
        "address_mode": "cosine_top1_v1",
        "n_correct": n_ok,
        "n_bindings": len(bindings),
        "all_correct": n_ok == len(bindings),
        "rows": rows,
        "not_a_reader_candidate": True,
        "cannot_selective_pass": True,
    }


def classify_localization(
    *,
    native_direction_valid: bool,
    native_o1_pass: bool | None,
    projection_preserved: bool | None,
    recon_o1_any_scale: bool | None,
    bypass_pass: bool | None,
    address_pass: bool | None,
) -> dict[str, Any]:
    """Frozen causal tree. Do not invent a class after seeing results.

    Order: native direction -> injection O1 -> projection -> addressability.
    """
    earliest: str | None = None
    hits: list[str] = []
    if not native_direction_valid:
        return {
            "primary": CLASS_A,
            "earliest_causal_dependency": CLASS_A,
            "hits": [CLASS_A],
            "authorizes_e_training": False,
            "selective_pass_claimed": False,
        }
    if native_o1_pass is not True:
        primary = CLASS_B if native_o1_pass is False else CLASS_F
        return {
            "primary": primary,
            "earliest_causal_dependency": primary,
            "hits": [primary],
            "authorizes_e_training": False,
            "selective_pass_claimed": False,
        }
    if projection_preserved is False:
        hits.append(CLASS_C)
        earliest = CLASS_C
    if bypass_pass is True and address_pass is False:
        hits.append(CLASS_D)
        if earliest is None:
            earliest = CLASS_D
    if bypass_pass is False and recon_o1_any_scale is True:
        if CLASS_C not in hits:
            hits.append(CLASS_C)
        if earliest is None:
            earliest = CLASS_C
    if not hits:
        if address_pass is False:
            return {
                "primary": CLASS_D,
                "earliest_causal_dependency": CLASS_D,
                "hits": [CLASS_D],
                "authorizes_e_training": False,
                "selective_pass_claimed": False,
            }
        return {
            "primary": CLASS_F,
            "earliest_causal_dependency": CLASS_F,
            "hits": [CLASS_F],
            "authorizes_e_training": False,
            "selective_pass_claimed": False,
        }
    if len(hits) == 1:
        return {
            "primary": hits[0],
            "earliest_causal_dependency": hits[0],
            "hits": hits,
            "authorizes_e_training": False,
            "selective_pass_claimed": False,
        }
    return {
        "primary": CLASS_E,
        "earliest_causal_dependency": earliest,
        "hits": hits,
        "authorizes_e_training": False,
        "selective_pass_claimed": False,
    }


def flatten_algebra_row(
    binding: OracleBinding,
    payload: dict[str, Any],
    *,
    pathway: str,
    scale: float,
) -> dict[str, Any]:
    plus = payload["variants"]["h_plus_V"]
    minus = payload["variants"]["h_minus_V"]
    base = payload["variants"]["h"]
    return {
        "binding_id": binding.id,
        "slot": binding.slot,
        "cue_token": binding.cue_token,
        "answer_token": binding.answer_token,
        "pathway": pathway,
        "encode_value_scale": scale,
        "target_logit_h": base["target_logit"],
        "target_logit_h_plus_V": plus["target_logit"],
        "target_logit_h_minus_V": minus["target_logit"],
        "target_logprob_h": base["target_logprob"],
        "target_logprob_h_plus_V": plus["target_logprob"],
        "target_logprob_h_minus_V": minus["target_logprob"],
        "argmax_h": base["argmax"],
        "argmax_h_plus_V": plus["argmax"],
        "argmax_h_minus_V": minus["argmax"],
        "dot_W_target_h": payload["dot_W_target_h"],
        "dot_W_target_V": payload["dot_W_target_V"],
        "cosine_h_V": payload["cosine_h_V"],
        "h_norm": payload["h_norms"]["l2"],
        "V_norm": payload["V_norms"]["l2"],
        "has_nan": int(bool(plus["has_nan"])),
        "has_inf": int(bool(plus["has_inf"])),
        "saturated": int(bool(plus["saturated"])),
        "raises_target": int(bool(payload["raises_target_logit"])),
        "argmax_is_target": int(bool(payload["argmax_is_target"])),
        "direction_valid": int(bool(payload["direction_valid_for_binding"])),
    }
