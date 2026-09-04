"""G01-D01F4-RI04-D03 fixtures: large-universe token-ID compiler scaling.

Collision-free with all prior seed ranges including RI04-D02 79000-79999.
Preferred D03 seed range: 80000-80999.

Answers are frozen-tokenizer TOKEN IDS. Correctness is never defined by
decoded token text. Qualification identities are disjoint from every
development set. FINAL qualification is not evaluated until a training
scale is frozen.

Does not open 61000. Does not rewrite RI04, RI04-D01, or RI04-D02.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.injection_diagnosis import classify_decoded_token
from pom_resa_full.fixtures.firewall import FixturePartition, open_fixture, partition_root
from pom_resa_full.fixtures.g01 import G01_DEV_OFFSET, G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f4_ri03_d02_r02_holdout import N_BINDINGS
from pom_resa_full.fixtures.g01_d01f4_ri04_holdout import (
    CANDIDATE_ACC_MIN,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    MEAN_MARGIN_MIN_NATS,
    POM_INHERITED_STATE_CEILING_BYTES,
    SHAM_LOGPROB_TOLERANCE,
    SLOT_SELECTION_MIN,
    TF_MEAN_DELTA_MIN,
    TF_POSITIVE_FRAC_MIN,
    TF_PREFIX_TOKENS,
    UNRELATED_PROMPT_MARGIN_MAX,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed
from pom_resa_full.paths import repo_root

D03_DEV_NAMESPACE = "resa-full-g01-d01f4-ri04-d03-development-v0.1"
D03_QUAL_NAMESPACE = "resa-full-g01-d01f4-ri04-d03-qualification-v0.1"

PARTITION_SEED_OFFSET = 80_050
DECODE_EVAL_SEED_OFFSET = 80_100
TRAIN_UNIVERSE_SEED_OFFSET = 80_200
DEV_EVAL_SEED_OFFSET = 80_300
QUAL_SEED_OFFSET = 80_400
COMPILER_TRAIN_SEED_OFFSET = 80_500
SEMANTIC_CRN_SEED_OFFSET = 80_700
WRONG_PERM_SEED_OFFSET = 80_800
RESTORE_SEED_OFFSET = 80_900

N_DEV_EVAL_BANKS = 8
N_QUAL_BANKS = 16
MIN_QUAL_EVALUATIONS = N_BINDINGS * N_QUAL_BANKS
SEED_NAMESPACE = "G01-D01F4-RI04-D03"
REGISTERED_REPLICATE_ID = "R0"
SELECTED_M = 1

ELIGIBLE_TOKEN_TARGET_MIN = 16_384
DECODE_EVAL_ANSWERS = 2_048
N_DEV_EVAL_ANSWERS = N_DEV_EVAL_BANKS * N_BINDINGS
N_QUAL_ANSWERS = N_QUAL_BANKS * N_BINDINGS

TOKEN_UNIVERSE_FIXTURE_NAME = "g01_d01f4_ri04_d03_token_universe.json"
DECODE_EVAL_FIXTURE_NAME = "g01_d01f4_ri04_d03_decode_eval_answers.json"
TRAIN_UNIVERSE_FIXTURE_NAME = "g01_d01f4_ri04_d03_compiler_train_universe.json"
DEV_EVAL_FIXTURE_NAME = "g01_d01f4_ri04_d03_compiler_dev_eval_banks.json"
QUAL_FIXTURE_NAME = "g01_d01f4_ri04_d03_compiler_qual_association_banks.json"

COMPILER_ARMS: tuple[str, ...] = ("V", "KV")
COMPILER_ACTIVATION = "silu"
COMPILER_BIAS = False
COMPILER_USE_RMSNORM = True
COMPILER_OPTIMIZER = "adam"
COMPILER_LR = 1.0e-3
COMPILER_WEIGHT_DECAY = 0.0
COMPILER_GRAD_CLIP = 1.0

REGISTERED_ANSWER_SCALES: tuple[int, ...] = (128, 512, 2048, 8192)
OPTIONAL_ANSWER_SCALE = 16_384
MAX_TRAIN_ANSWERS = OPTIONAL_ANSWER_SCALE
CUES_PER_ANSWER = 4
MIN_EXPOSURES_PER_ANSWER = 4
N_TRAIN_QUERY_PARAPHRASES = 3


# Each optimizer step is one paired A/B unit. Answer A is the selected
# identity for that unit. steps(n) = n * MIN_EXPOSURES_PER_ANSWER so each
# training identity is selected as A at least four times in expectation.
def steps_for_scale(n_answers: int) -> int:
    return int(n_answers) * int(MIN_EXPOSURES_PER_ANSWER)


# Query wording is frozen prefix/infix TOKEN SEQUENCES around a raw cue id.
# Cue and answer identities are never decoded to define correctness.
QUERY_TEMPLATE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("canonical", "", " -> "),
    ("query", "query ", " -> "),
    ("lookup", "lookup ", " -> "),
)
HELD_OUT_QUERY_TEMPLATE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("ask", "ask ", " -> "),
    ("find", "find ", " -> "),
)

OCCUPANCY_CHOICES: tuple[int, ...] = (1, 2, 4, 8)

MARGIN_AUX_WEIGHT = 0.5
SWAP_AUX_WEIGHT = 0.5
RANDOM_AUX_WEIGHT = 0.5
MARGIN_TAU_NATS = 1.0

ALT_B_LM_HEAD_TOP1_MIN = 0.95
DECODE_EVAL_SAMPLE_MIN = 512

POSITIVE_SCALE_TREND_MIN_DELTA = 0.05

DIRECT_EOPT_OPTIMIZER = "adam"
DIRECT_EOPT_LR = 0.05
DIRECT_EOPT_STEPS = 40
DIRECT_EOPT_INIT = "zeros"
DIRECT_EOPT_WEIGHT_DECAY = 0.0
DIRECT_EOPT_GRAD_CLIP = 1.0

MULTI_SLOT_MAX = 4
MULTI_SLOT_RETRIEVAL_MIN = 0.875
NO_MEMORY_ACC_MAX = 0.25

EXCLUDED_DECODE_LABELS: frozenset[str] = frozenset({"special", "empty", "control"})
EXCLUSION_RULE_V1 = (
    "exclude tokenizer special ids, pad/bos/eos/unk/mask ids, added special "
    "tokens, Qwen <|...|> reserved content, empty decode, unicode-control-only "
    "decode, and unembedding rows with non-finite or non-positive L2. "
    "Do not require printable surfaces. Do not require decode/re-encode "
    "round-trip. Do not use token text as the answer identity."
)
EXCLUSION_RULE_V2 = (
    "V1 plus unembedding L2 at or above the 10th percentile of the V1-eligible "
    "pool. Mechanical encoder-assumption filter only. Not selected from "
    "compiler outcomes."
)

FORBIDDEN_SEED_OFFSETS: frozenset[int] = frozenset(
    {0, 10_000, 20_000, 30_000, 40_000, 50_000, 51_000, 52_000, 53_000}
)
FORBIDDEN_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (G01_DEV_OFFSET, G01_DEV_OFFSET + 999),
    (G01_PROMOTED_OFFSET, G01_PROMOTED_OFFSET + 999),
    (MT3_DEV_NAMESPACE_START, MT3_DEV_NAMESPACE_START + 999),
    (MT3_PROMOTED_NAMESPACE_START, MT3_PROMOTED_NAMESPACE_START + 999),
    (64_000, 79_999),
)


def assert_offset_collision_free(offset: int) -> None:
    value = int(offset)
    if value in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {value} collides with an inspected namespace")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= value <= end:
            raise InvalidConfigError(f"seed offset {value} collides with reserved [{start},{end}]")
    if not (80_000 <= value <= 80_999):
        raise InvalidConfigError(f"RI04-D03 seed offset {value} is outside preferred 80000-80999")
    if G01_PROMOTED_OFFSET <= value <= G01_PROMOTED_OFFSET + 999:
        raise InvalidConfigError("RI04-D03 must not open 61000")
    if D03_DEV_NAMESPACE == HOLDOUT_NAMESPACE or D03_QUAL_NAMESPACE == HOLDOUT_NAMESPACE:
        raise InvalidConfigError("RI04-D03 namespaces must not reuse the generic holdout name")
    if D03_DEV_NAMESPACE == D03_QUAL_NAMESPACE:
        raise InvalidConfigError("RI04-D03 development and qualification namespaces must differ")


def d03_seed(offset: int, *, qualification: bool) -> str:
    assert_offset_collision_free(offset)
    namespace = D03_QUAL_NAMESPACE if qualification else D03_DEV_NAMESPACE
    return derive_holdout_seed(int(offset), namespace=namespace)


def reserved_tokenizer_ids(tokenizer: Any) -> set[int]:
    ids: set[int] = {int(i) for i in tokenizer.all_special_ids}
    for attr in ("pad_token_id", "bos_token_id", "eos_token_id", "unk_token_id", "mask_token_id"):
        value = getattr(tokenizer, attr, None)
        if value is not None:
            ids.add(int(value))
    added = getattr(tokenizer, "added_tokens_decoder", None) or {}
    for tid, tok in added.items():
        ids.add(int(tid))
        if bool(getattr(tok, "special", False)):
            ids.add(int(tid))
        content = str(getattr(tok, "content", "") or "")
        if content.startswith("<|") and content.endswith("|>"):
            ids.add(int(tid))
    return ids


def token_exclusion_reason(
    tokenizer: Any,
    token_id: int,
    *,
    reserved: set[int],
    special_ids: set[int],
) -> str | None:
    tid = int(token_id)
    if tid in reserved:
        return "reserved_or_special"
    decoded = str(tokenizer.decode([tid], skip_special_tokens=False))
    labels = classify_decoded_token(tid, decoded, special_ids)
    if "empty" in labels:
        return "empty"
    if "control" in labels:
        return "control"
    stripped = decoded.strip()
    if stripped.startswith("<|") and stripped.endswith("|>"):
        return "model_reserved_surface"
    return None


def freeze_generator_registration() -> dict[str, Any]:
    return {
        "work_package": "G01-D01F4-RI04-D03",
        "seed_namespace": SEED_NAMESPACE,
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "dev_namespace": D03_DEV_NAMESPACE,
        "qual_namespace": D03_QUAL_NAMESPACE,
        "partition_seed_offset": PARTITION_SEED_OFFSET,
        "decode_eval_seed_offset": DECODE_EVAL_SEED_OFFSET,
        "train_universe_seed_offset": TRAIN_UNIVERSE_SEED_OFFSET,
        "dev_eval_seed_offset": DEV_EVAL_SEED_OFFSET,
        "qual_seed_offset": QUAL_SEED_OFFSET,
        "compiler_train_seed_offset": COMPILER_TRAIN_SEED_OFFSET,
        "semantic_crn_seed_offset": SEMANTIC_CRN_SEED_OFFSET,
        "wrong_perm_seed_offset": WRONG_PERM_SEED_OFFSET,
        "restore_seed_offset": RESTORE_SEED_OFFSET,
        "forbidden_ranges": list(FORBIDDEN_SEED_RANGES),
        "selected_m": SELECTED_M,
        "n_dev_eval_banks": N_DEV_EVAL_BANKS,
        "n_qual_banks": N_QUAL_BANKS,
        "n_bindings": N_BINDINGS,
        "min_qual_evaluations": MIN_QUAL_EVALUATIONS,
        "registered_answer_scales": list(REGISTERED_ANSWER_SCALES),
        "optional_answer_scale": OPTIONAL_ANSWER_SCALE,
        "cues_per_answer": CUES_PER_ANSWER,
        "min_exposures_per_answer": MIN_EXPOSURES_PER_ANSWER,
        "steps_rule": "n_answers * MIN_EXPOSURES_PER_ANSWER",
        "n_train_query_paraphrases": N_TRAIN_QUERY_PARAPHRASES,
        "decode_eval_answers": DECODE_EVAL_ANSWERS,
        "eligible_token_target_min": ELIGIBLE_TOKEN_TARGET_MIN,
        "occupancy_choices": list(OCCUPANCY_CHOICES),
        "query_template_specs": [list(x) for x in QUERY_TEMPLATE_SPECS],
        "held_out_query_template_specs": [list(x) for x in HELD_OUT_QUERY_TEMPLATE_SPECS],
        "does_not_open_61000": True,
        "does_not_rewrite_ri04": True,
        "does_not_rewrite_ri04_d01": True,
        "does_not_rewrite_ri04_d02": True,
        "answers_are_token_ids": True,
        "no_decode_reencode_roundtrip": True,
        "no_token_text_answer_correctness": True,
        "exclusion_rule_v1": EXCLUSION_RULE_V1,
        "exclusion_rule_v2": EXCLUSION_RULE_V2,
        "alt_b_lm_head_top1_min": ALT_B_LM_HEAD_TOP1_MIN,
        "margin_aux_weight": MARGIN_AUX_WEIGHT,
        "swap_aux_weight": SWAP_AUX_WEIGHT,
        "random_aux_weight": RANDOM_AUX_WEIGHT,
        "margin_tau_nats": MARGIN_TAU_NATS,
        "positive_scale_trend_min_delta": POSITIVE_SCALE_TREND_MIN_DELTA,
        "winner_rule": (
            "V only initially. KV opened only if V shows a clear positive "
            "scale trend and then fails FINAL qualification. One matched KV "
            "arm at the frozen scale. No architecture search."
        ),
        "no_checkpoint_selection_after_qualification": True,
        "final_qual_unopened_until_scale_frozen": True,
        "no_direct_oracle_vector_regression": True,
        "pom_inherited_state_ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
        "expected_e_bytes": EXPECTED_E_BYTES,
        "expected_s_bytes": EXPECTED_S_BYTES,
        "expected_total_bytes": EXPECTED_TOTAL_BYTES,
        "sham_logprob_tolerance": SHAM_LOGPROB_TOLERANCE,
        "unrelated_prompt_margin_max": UNRELATED_PROMPT_MARGIN_MAX,
        "gates": {
            "candidate_acc_min": CANDIDATE_ACC_MIN,
            "mean_margin_min_nats": MEAN_MARGIN_MIN_NATS,
            "slot_selection_min": SLOT_SELECTION_MIN,
            "tf_mean_delta_min": TF_MEAN_DELTA_MIN,
            "tf_positive_frac_min": TF_POSITIVE_FRAC_MIN,
            "tf_prefix_tokens": TF_PREFIX_TOKENS,
            "alt_b_lm_head_top1_min": ALT_B_LM_HEAD_TOP1_MIN,
        },
        "compiler": {
            "arms": list(COMPILER_ARMS),
            "activation": COMPILER_ACTIVATION,
            "bias": COMPILER_BIAS,
            "use_rmsnorm": COMPILER_USE_RMSNORM,
            "optimizer": COMPILER_OPTIMIZER,
            "lr": COMPILER_LR,
            "weight_decay": COMPILER_WEIGHT_DECAY,
            "grad_clip": COMPILER_GRAD_CLIP,
            "exact_d01_family": True,
            "not_enlarged": True,
            "no_query_conditioning": True,
            "primary_arm": "V",
            "kv_fallback_only": True,
        },
        "direct_eopt": {
            "optimizer": DIRECT_EOPT_OPTIMIZER,
            "lr": DIRECT_EOPT_LR,
            "steps": DIRECT_EOPT_STEPS,
            "init": DIRECT_EOPT_INIT,
            "weight_decay": DIRECT_EOPT_WEIGHT_DECAY,
            "grad_clip": DIRECT_EOPT_GRAD_CLIP,
        },
        "scale_selection_rule": (
            "smallest V development scale with candidate accuracy >= 0.875, "
            "held-out paraphrase accuracy >= 0.875, donor/swap success >= 0.875, "
            "and clean erase / force_no_memory / random controls; else the "
            "largest registered scale. No post-hoc checkpoint selection."
        ),
        "optional_16384_rule": (
            "Register 16384 BEFORE seeing its outcomes if and only if V "
            "candidate accuracy at 8192 exceeds accuracy at 2048 by any "
            "positive amount AND wall time so far is under 10800 seconds."
        ),
        "kv_fallback_rule": (
            "Open KV only if V shows a clear positive scale trend "
            "(largest-minus-smallest candidate accuracy >= 0.05 and "
            "largest >= second-largest) AND V then fails FINAL qualification."
        ),
    }


def fixture_path(name: str, *, root: Path | None = None) -> Path:
    return partition_root(FixturePartition.DEV, root or repo_root()) / name


def write_fixture(payload: dict[str, Any], path: Path, *, role: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    opened = open_fixture(path, command_role=role)
    if opened.get("partition") != payload["partition"]:
        raise InvalidConfigError("RI04-D03 fixture partition drifted")
    return path


def load_banks(path: Path, *, role: str, root: Path | None = None) -> list[dict[str, Any]]:
    payload = open_fixture(path, command_role=role, root=root)
    banks = payload.get("banks")
    if not isinstance(banks, list) or len(banks) < 1:
        raise InvalidConfigError("RI04-D03 fixture must contain at least 1 bank")
    return [dict(bank) for bank in banks]


def banks_payload(
    banks: list[dict[str, Any]],
    *,
    partition: FixturePartition,
    namespace: str,
    seed_offset: int,
    seed: str,
    role: str,
    kind: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "partition": partition.value,
        "track": "resa-full",
        "work_package": "G01-D01F4-RI04-D03",
        "kind": kind,
        "namespace": namespace,
        "seed_offset": int(seed_offset),
        "seed": seed,
        "role": role,
        "n_banks": len(banks),
        "n_bindings_per_bank": N_BINDINGS,
        "answers_are_token_ids": True,
        "note": (
            "Fresh G01-D01F4-RI04-D03 development/qualification banks. "
            "Token-ID answers. Not confirmatory. Not promoted. Not a "
            "MemoryTrap trigger. Disjoint from RI04/D01/D02 qualification."
        ),
        "banks": banks,
    }
    if extra:
        payload.update(extra)
    return payload


__all__ = [
    "N_BINDINGS",
    "assert_offset_collision_free",
    "d03_seed",
    "freeze_generator_registration",
    "reserved_tokenizer_ids",
    "steps_for_scale",
    "token_exclusion_reason",
    "CANDIDATE_ACC_MIN",
    "EXPECTED_E_BYTES",
    "EXPECTED_S_BYTES",
    "EXPECTED_TOTAL_BYTES",
    "MEAN_MARGIN_MIN_NATS",
    "POM_INHERITED_STATE_CEILING_BYTES",
    "SHAM_LOGPROB_TOLERANCE",
    "SLOT_SELECTION_MIN",
    "TF_MEAN_DELTA_MIN",
    "TF_POSITIVE_FRAC_MIN",
    "TF_PREFIX_TOKENS",
    "UNRELATED_PROMPT_MARGIN_MAX",
]
