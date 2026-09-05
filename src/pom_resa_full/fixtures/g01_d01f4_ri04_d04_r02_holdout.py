"""G01-D01F4-RI04-D04-R02 fixtures: semantic effect identifiability.

Collision-free with all prior seed ranges including RI04-D04-R01 82000-82999.
Preferred R02 seed range: 83000-83999.

Does not open 61000. Does not rewrite RI04 through RI04-D04-R01.
Does not train a compiler, history->E writer, or governance.
"""

from __future__ import annotations

from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01 import G01_DEV_OFFSET, G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_holdout import (
    COMPILER_ARM,
    COMPILER_N_ANSWERS,
    DEV_COMPILER_N_ANSWERS,
    DIRECT_EOPT_GRAD_CLIP,
    DIRECT_EOPT_INIT,
    DIRECT_EOPT_LR,
    DIRECT_EOPT_OPTIMIZER,
    DIRECT_EOPT_STEPS,
    DIRECT_EOPT_WEIGHT_DECAY,
    EMBEDDING_INTERFACE_MAX_ABS_LOGIT,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    POM_INHERITED_STATE_CEILING_BYTES,
    SELECTED_M,
    SHAM_LOGPROB_TOLERANCE,
    TF_MEAN_DELTA_MIN,
    TF_POSITIVE_FRAC_MIN,
    TF_PREFIX_TOKENS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    CANARY_IDS as R01_CANARY_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    D04_EXPOSED_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    FINAL_IDS as R01_FINAL_IDS,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed
from pom_resa_full.g01_d01f1 import PUBLIC_FILES

R02_DEV_NAMESPACE = "resa-full-g01-d01f4-ri04-d04-r02-development-v0.1"
R02_QUAL_NAMESPACE = "resa-full-g01-d01f4-ri04-d04-r02-qualification-v0.1"

PARTITION_SEED_OFFSET = 83_050
CALIBRATION_SEED_OFFSET = 83_100
NONCE_CANARY_SEED_OFFSET = 83_150
SEMANTIC_CRN_SEED_OFFSET = 83_200
DONOR_PAIR_SEED_OFFSET = 83_250
SHAM_SEED_OFFSET = 83_300
RANDOM_E_SEED_OFFSET = 83_350
BOOTSTRAP_SEED_OFFSET = 83_400
RESTORE_SEED_OFFSET = 83_450
REVISION_SEED_OFFSET = 83_500
BANK_ASSIGN_SEED_OFFSET = 83_550
DONOR_DIRECTION_SEED_OFFSET = 83_600
CAL_SHAM_REPLICATE_SEED_OFFSET = 83_650
CAL_RANDOM_REPLICATE_SEED_OFFSET = 83_700

SEED_NAMESPACE = "G01-D01F4-RI04-D04-R02"
REGISTERED_REPLICATE_ID = "R0"

DIAGNOSTIC_STRATA: tuple[str, ...] = ("hallucination", "inertia", "number_game", "unclear")
CALIBRATION_IDS: tuple[str, ...] = tuple(f"{i:04d}" for i in range(25, 33))
FINAL_IDS: tuple[str, ...] = tuple(f"{i:04d}" for i in range(33, 49))
MULTI_SLOT_IDS: tuple[str, ...] = tuple(f"{i:04d}" for i in range(49, 69))
UNMATCHED_IDS: tuple[str, ...] = tuple(f"{i:04d}" for i in range(69, 73))
N_CALIBRATION_PER_STRATUM = 8
N_FINAL_PER_STRATUM = 16
N_CALIBRATION = N_CALIBRATION_PER_STRATUM * len(DIAGNOSTIC_STRATA)
N_FINAL = N_FINAL_PER_STRATUM * len(DIAGNOSTIC_STRATA)
N_MULTI_SLOT = len(MULTI_SLOT_IDS) * len(DIAGNOSTIC_STRATA)
N_UNMATCHED = len(UNMATCHED_IDS) * len(DIAGNOSTIC_STRATA)

N_SHAM_CALIBRATION = 4
N_RANDOM_CALIBRATION = 4
N_DONOR_DIRECTION_PAIRS = 32
DONOR_DIRECTION_PASS_FRAC = 0.875
EFFECT_BEARING_COVERAGE_MIN = 0.75
EFFECT_BEARING_STRATUM_MIN = 0.50
STRATUM_POSITIVE_FRAC_MIN = 0.50
SPECIFICITY_PASS_FRAC = 0.95
EPS_FLOOR = 1.0e-3
PERCENTILE_Q = 0.95

SEMANTIC_ROUTING_MIN = 0.75
MULTI_SLOT_ROUTING_MIN = 0.95
OPEN_SET_NULL_MIN = 0.95
CATASTROPHIC_DROP_FRAC = 0.50
LOADS: tuple[int, ...] = (4, 8, 16)
N_BANKS_LOAD4 = 4
N_BANKS_LOAD8 = 4
N_BANKS_LOAD16 = 2
N_SURGERY_BANKS_PER_LOAD = 1

ABS_DELTA_DENOMINATOR_GUARD = 1.0e-6
R01_EFFECT_REPRODUCE_EPS = 1.0e-3
BOOTSTRAP_N = 1000
BOOTSTRAP_CI = 0.95

REVISION_PREFIX = "REVISION: "
FROZEN_TAU = 0.9629427194595337
EXPECTED_COMPILER_SHA256 = "0ad8a804ce72e35eda769eb48d595847705440aada6769d170c5fef10e514fac"
FORBIDDEN_COMPILER_N8192_SHA256 = "45fb56d6aa215b314db52927a40e33bf704b48dfa61470a9f1c1e5daa5033d4b"

R01_DONOR_FAIL_ID = "inertia:0012"
R01_SHAM_FAIL_ID = "hallucination:0013"
R01_DONOR_DELTA_E = 0.01170194149017334
R01_DONOR_EFFECT = 0.01110696792602539
R01_SHAM_DELTA_E = 0.004319429397583008
R01_SHAM_EFFECT = 0.00525975227355957
R01_FAIL_ABS_REPRODUCE = 1.0e-8

USER_OBSERVED_TOTAL_FUNDED_USD = 125.00
USER_OBSERVED_BALANCE_USD = 14.00
ESTIMATED_CUMULATIVE_CONSUMED_USD = 111.00
ESTIMATED_REMAINING_TO_HARD_STOP_USD = 89.00
BILLING_SOURCE = "user-observed screenshot"
BILLING_NOTE = (
    "estimated_cumulative_consumed_usd and estimated_remaining_to_hard_stop_usd "
    "are arithmetic from funded minus current balance, NOT exact RunPod billed totals"
)

FORBIDDEN_SEED_OFFSETS: frozenset[int] = frozenset(
    {0, 10_000, 20_000, 30_000, 40_000, 50_000, 51_000, 52_000, 53_000}
)
FORBIDDEN_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (G01_DEV_OFFSET, G01_DEV_OFFSET + 999),
    (G01_PROMOTED_OFFSET, G01_PROMOTED_OFFSET + 999),
    (MT3_DEV_NAMESPACE_START, MT3_DEV_NAMESPACE_START + 999),
    (MT3_PROMOTED_NAMESPACE_START, MT3_PROMOTED_NAMESPACE_START + 999),
    (64_000, 82_999),
)

FORBIDDEN_RESTORE_FIELDS: tuple[str, ...] = (
    "transcript",
    "old_prompt_text",
    "qwen_kv_cache",
    "past_key_values",
    "hidden_activations",
    "continuous_memory_token",
    "continuous_token",
    "selected_slot_cache",
    "key_similarity_scores",
    "router_workspace",
    "optimizer_state",
    "direct_eopt_optimizer_state",
    "gradients",
    "compiler_activations",
    "undeclared_cache",
    "generated_text",
    "old_attention_state",
    "rng_state",
)

DONOR_DIRECTION_FAMILIES: tuple[str, ...] = (
    "policy_rule",
    "preference_qualifier",
    "factual_relation",
    "instruction_state",
)

# Frozen CONTROL-ONLY templates. Generated prospectively. Not MemTrapBench.
# Each pair shares the same query and differs in one multi-token proposition.
_DONOR_DIRECTION_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "policy_rule",
        "What is the visitor sign-in location and required badge color?",
        "Visitors must sign in at the east desk and wear a blue badge.",
        "Visitors must sign in at the west desk and wear a red badge.",
    ),
    (
        "policy_rule",
        "Which staircase and pass color should contractors use after hours?",
        "Contractors must use the north staircase and carry a yellow pass.",
        "Contractors must use the south staircase and carry a green pass.",
    ),
    (
        "policy_rule",
        "Where are sealed packages stored and who may open them?",
        "Sealed packages stay in the basement cage and only the night clerk may open them.",
        "Sealed packages stay in the rooftop cage and only the morning clerk may open them.",
    ),
    (
        "policy_rule",
        "What is the backup meeting room and the required notice window?",
        "Overflow meetings move to Room Silver and need a four-hour notice window.",
        "Overflow meetings move to Room Copper and need a twenty-minute notice window.",
    ),
    (
        "policy_rule",
        "Which dock accepts refrigerated deliveries and at what cutoff?",
        "Refrigerated deliveries use Dock C and must arrive before 06:15.",
        "Refrigerated deliveries use Dock F and must arrive before 21:40.",
    ),
    (
        "policy_rule",
        "What is the lab coat rule and the eyewash station location?",
        "White lab coats are required and the eyewash station is beside the west sink.",
        "Gray lab coats are required and the eyewash station is beside the east sink.",
    ),
    (
        "policy_rule",
        "Which form and counter handle lost-key reports?",
        "Lost-key reports use Form K-17 and are filed at the marble counter.",
        "Lost-key reports use Form K-42 and are filed at the oak counter.",
    ),
    (
        "policy_rule",
        "What is the quiet-hours window and the permitted instrument?",
        "Quiet hours run from 13:00 to 15:30 and only felt-mute instruments are permitted.",
        "Quiet hours run from 22:00 to 05:00 and only nylon-mute instruments are permitted.",
    ),
    (
        "preference_qualifier",
        "How does the client take tea and where should it be left?",
        "The client drinks unsweetened jasmine tea and wants it left on the piano bench.",
        "The client drinks honeyed peppermint tea and wants it left on the window ledge.",
    ),
    (
        "preference_qualifier",
        "What paper finish and margin notes does the editor require?",
        "The editor wants matte cream paper with margin notes in graphite pencil.",
        "The editor wants glossy white paper with margin notes in blue ink.",
    ),
    (
        "preference_qualifier",
        "Which walking route and coat does the guest prefer in rain?",
        "The guest prefers the canal path and a short waxed coat when it rains.",
        "The guest prefers the ridge path and a long wool coat when it rains.",
    ),
    (
        "preference_qualifier",
        "How should the salad be dressed and which garnish is forbidden?",
        "Dress the salad with lemon oil and never add toasted almonds.",
        "Dress the salad with smoked chili oil and never add pickled onions.",
    ),
    (
        "preference_qualifier",
        "What seating and lighting does the pianist request?",
        "The pianist wants a backless bench and a single warm floor lamp.",
        "The pianist wants an adjustable chair and two cool overhead spots.",
    ),
    (
        "preference_qualifier",
        "Which translation and footnote style should be used?",
        "Use the river-plain translation and keep footnotes at the chapter end.",
        "Use the high-court translation and keep footnotes at the page foot.",
    ),
    (
        "preference_qualifier",
        "How should the archive boxes be labeled and stacked?",
        "Label boxes by harvest year and stack them spine-inward on cedar shelves.",
        "Label boxes by voyage number and stack them spine-outward on steel shelves.",
    ),
    (
        "preference_qualifier",
        "What greeting and gift should be used for the visiting scholar?",
        "Greet the scholar in the courtyard and offer a bound tide chart.",
        "Greet the scholar in the gallery and offer a pressed fern folio.",
    ),
    (
        "factual_relation",
        "Who currently holds the harbor lease and which warehouse is attached?",
        "Mira Chen holds the harbor lease and Warehouse Twelve is attached.",
        "Owen Blake holds the harbor lease and Warehouse Three is attached.",
    ),
    (
        "factual_relation",
        "Which river town supplies the mill and what grain is contracted?",
        "Hartford Bend supplies the mill under a rye contract.",
        "Kelso Ferry supplies the mill under a barley contract.",
    ),
    (
        "factual_relation",
        "Who chairs the water board and which tributary is restricted?",
        "Dr. Anya Voss chairs the water board and the Silverfork tributary is restricted.",
        "Dr. Leo Hart chairs the water board and the Redfen tributary is restricted.",
    ),
    (
        "factual_relation",
        "Which vessel completed the survey and what was the recorded depth?",
        "The survey was completed by the cutter Lark with a recorded depth of forty-two meters.",
        "The survey was completed by the cutter Wren with a recorded depth of nineteen meters.",
    ),
    (
        "factual_relation",
        "Who inherited the orchard and which variety must be kept?",
        "Nora Ellison inherited the orchard and the amber-pippin variety must be kept.",
        "Paul Ibarra inherited the orchard and the dusk-pear variety must be kept.",
    ),
    (
        "factual_relation",
        "Which archive holds the treaty copy and in which language?",
        "The coastal archive holds the treaty copy in maritime Dutch.",
        "The mountain archive holds the treaty copy in liturgical Syriac.",
    ),
    (
        "factual_relation",
        "Who mapped the cave system and which chamber is unstable?",
        "Surveyor Reed mapped the cave system and the lantern chamber is unstable.",
        "Surveyor Quinn mapped the cave system and the swallow chamber is unstable.",
    ),
    (
        "factual_relation",
        "Which foundry cast the bell and what alloy was specified?",
        "The river foundry cast the bell in a tin-heavy bronze alloy.",
        "The hill foundry cast the bell in a copper-heavy bell-metal alloy.",
    ),
    (
        "instruction_state",
        "What is the remaining assembly order for the field radio?",
        "Attach the long antenna first, then lock the red coupler, then skip the spare cell.",
        "Attach the short antenna first, then lock the black coupler, then install the spare cell.",
    ),
    (
        "instruction_state",
        "How should the overnight bake be staged before dawn?",
        "Proof the dough in the cold drawer, score three chevrons, and bake on stone.",
        "Proof the dough on the counter, score one long cut, and bake on steel.",
    ),
    (
        "instruction_state",
        "What is the remaining checklist for the greenhouse venting?",
        "Open the east vents halfway, mist the citrus bench, and leave the north door latched.",
        "Open the west vents fully, skip the citrus bench, and leave the north door ajar.",
    ),
    (
        "instruction_state",
        "How should the sample crates be packed for the morning courier?",
        "Wrap each vial in felt, place ice packs on the left, and seal with blue tape.",
        "Wrap each vial in paper, place ice packs on the right, and seal with white tape.",
    ),
    (
        "instruction_state",
        "What is the remaining route for the night watch?",
        "Check the mill gate, skip the boathouse, and end at the clock tower.",
        "Skip the mill gate, check the boathouse, and end at the old kiln.",
    ),
    (
        "instruction_state",
        "How should the stage lights be set before rehearsal?",
        "Warm wash on stage left, a single cool special on the podium, "
        "and house lights at one-quarter.",
        "Cool wash on stage right, no podium special, and house lights at three-quarters.",
    ),
    (
        "instruction_state",
        "What is the remaining order for the irrigation valves?",
        "Open valve B for twelve minutes, close C, then pulse A twice.",
        "Open valve C for four minutes, leave B closed, then pulse D once.",
    ),
    (
        "instruction_state",
        "How should the archive scanner be left after the last batch?",
        "Park the carriage at the home notch, eject the amber filter, and power down the lamp.",
        "Park the carriage at the far stop, keep the amber filter in, "
        "and leave the lamp on standby.",
    ),
)


def donor_direction_pairs() -> tuple[dict[str, str], ...]:
    pairs: list[dict[str, str]] = []
    counts: dict[str, int] = {name: 0 for name in DONOR_DIRECTION_FAMILIES}
    for family, query, target_a, target_b in _DONOR_DIRECTION_SPECS:
        idx = counts[family]
        counts[family] = idx + 1
        pair_id = f"{family}:{idx:02d}"
        pairs.append(
            {
                "pair_id": pair_id,
                "family": family,
                "query": query,
                "target_a": target_a,
                "target_b": target_b,
                "past_user_a": query,
                "past_asst_a": target_a,
                "past_user_b": query,
                "past_asst_b": target_b,
            }
        )
    if len(pairs) != N_DONOR_DIRECTION_PAIRS:
        raise InvalidConfigError("donor-direction panel size drifted")
    if any(counts[name] != 8 for name in DONOR_DIRECTION_FAMILIES):
        raise InvalidConfigError("donor-direction families are not balanced")
    return tuple(pairs)


def assert_offset_collision_free(offset: int) -> None:
    value = int(offset)
    if value in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {value} collides with an inspected namespace")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= value <= end:
            raise InvalidConfigError(f"seed offset {value} collides with reserved [{start},{end}]")
    if not (83_000 <= value <= 83_999):
        raise InvalidConfigError(
            f"RI04-D04-R02 seed offset {value} is outside preferred 83000-83999"
        )
    if G01_PROMOTED_OFFSET <= value <= G01_PROMOTED_OFFSET + 999:
        raise InvalidConfigError("RI04-D04-R02 must not open 61000")
    if R02_DEV_NAMESPACE == HOLDOUT_NAMESPACE or R02_QUAL_NAMESPACE == HOLDOUT_NAMESPACE:
        raise InvalidConfigError("R02 namespaces must not reuse the generic holdout name")
    if R02_DEV_NAMESPACE == R02_QUAL_NAMESPACE:
        raise InvalidConfigError("R02 development and qualification namespaces must differ")


def r02_seed(offset: int, *, qualification: bool) -> str:
    assert_offset_collision_free(offset)
    namespace = R02_QUAL_NAMESPACE if qualification else R02_DEV_NAMESPACE
    return derive_holdout_seed(int(offset), namespace=namespace)


def stratum_relpath(stratum: str) -> str:
    for _category, name, relpath in PUBLIC_FILES:
        if name == stratum:
            return relpath
    raise InvalidConfigError(f"unknown semantic stratum {stratum}")


def freeze_generator_registration() -> dict[str, Any]:
    return {
        "work_package": "G01-D01F4-RI04-D04-R02",
        "seed_namespace": SEED_NAMESPACE,
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "dev_namespace": R02_DEV_NAMESPACE,
        "qual_namespace": R02_QUAL_NAMESPACE,
        "partition_seed_offset": PARTITION_SEED_OFFSET,
        "calibration_seed_offset": CALIBRATION_SEED_OFFSET,
        "nonce_canary_seed_offset": NONCE_CANARY_SEED_OFFSET,
        "semantic_crn_seed_offset": SEMANTIC_CRN_SEED_OFFSET,
        "donor_pair_seed_offset": DONOR_PAIR_SEED_OFFSET,
        "sham_seed_offset": SHAM_SEED_OFFSET,
        "random_e_seed_offset": RANDOM_E_SEED_OFFSET,
        "bootstrap_seed_offset": BOOTSTRAP_SEED_OFFSET,
        "restore_seed_offset": RESTORE_SEED_OFFSET,
        "revision_seed_offset": REVISION_SEED_OFFSET,
        "bank_assign_seed_offset": BANK_ASSIGN_SEED_OFFSET,
        "donor_direction_seed_offset": DONOR_DIRECTION_SEED_OFFSET,
        "forbidden_ranges": list(FORBIDDEN_SEED_RANGES),
        "selected_m": SELECTED_M,
        "d04_exposed_ids": list(D04_EXPOSED_IDS),
        "r01_final_ids": list(R01_FINAL_IDS),
        "r01_canary_ids": list(R01_CANARY_IDS),
        "calibration_ids": list(CALIBRATION_IDS),
        "final_ids": list(FINAL_IDS),
        "multi_slot_ids": list(MULTI_SLOT_IDS),
        "unmatched_ids": list(UNMATCHED_IDS),
        "strata": list(DIAGNOSTIC_STRATA),
        "n_calibration": N_CALIBRATION,
        "n_final": N_FINAL,
        "n_donor_direction_pairs": N_DONOR_DIRECTION_PAIRS,
        "n_sham_calibration": N_SHAM_CALIBRATION,
        "n_random_calibration": N_RANDOM_CALIBRATION,
        "loads": list(LOADS),
        "n_banks_load4": N_BANKS_LOAD4,
        "n_banks_load8": N_BANKS_LOAD8,
        "n_banks_load16": N_BANKS_LOAD16,
        "compiler_arm": COMPILER_ARM,
        "frozen_compiler_n_answers": COMPILER_N_ANSWERS,
        "development_compiler_n_answers_not_for_final": DEV_COMPILER_N_ANSWERS,
        "frozen_tau": FROZEN_TAU,
        "expected_compiler_sha256": EXPECTED_COMPILER_SHA256,
        "does_not_open_61000": True,
        "does_not_rewrite_d04": True,
        "does_not_rewrite_d04_r01": True,
        "does_not_rewrite_d03": True,
        "does_not_train_compiler": True,
        "does_not_use_n8192": True,
        "does_not_redesign_e": True,
        "does_not_increase_m": True,
        "d04_and_r01_histories_must_not_qualify_r02": True,
        "calibration_never_in_final": True,
        "epsilon_not_from_r01_final_outcomes": True,
        "do_not_enlarge_epsilon_to_random_controls": True,
        "pom_inherited_state_ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
        "expected_e_bytes": EXPECTED_E_BYTES,
        "expected_s_bytes": EXPECTED_S_BYTES,
        "expected_total_bytes": EXPECTED_TOTAL_BYTES,
        "sham_logprob_tolerance": SHAM_LOGPROB_TOLERANCE,
        "no_memory_logit_tolerance": EMBEDDING_INTERFACE_MAX_ABS_LOGIT,
        "abs_delta_denominator_guard": ABS_DELTA_DENOMINATOR_GUARD,
        "r01_effect_reproduce_eps": R01_EFFECT_REPRODUCE_EPS,
        "eps_floor": EPS_FLOOR,
        "gates": {
            "semantic_routing_min": SEMANTIC_ROUTING_MIN,
            "tf_mean_delta_min": TF_MEAN_DELTA_MIN,
            "tf_positive_frac_min": TF_POSITIVE_FRAC_MIN,
            "tf_prefix_tokens": TF_PREFIX_TOKENS,
            "multi_slot_routing_min": MULTI_SLOT_ROUTING_MIN,
            "open_set_null_min": OPEN_SET_NULL_MIN,
            "effect_bearing_coverage_min": EFFECT_BEARING_COVERAGE_MIN,
            "effect_bearing_stratum_min": EFFECT_BEARING_STRATUM_MIN,
            "stratum_positive_frac_min": STRATUM_POSITIVE_FRAC_MIN,
            "specificity_pass_frac": SPECIFICITY_PASS_FRAC,
            "donor_direction_pass_frac": DONOR_DIRECTION_PASS_FRAC,
            "catastrophic_drop_frac": CATASTROPHIC_DROP_FRAC,
        },
        "direct_eopt": {
            "optimizer": DIRECT_EOPT_OPTIMIZER,
            "lr": DIRECT_EOPT_LR,
            "steps": DIRECT_EOPT_STEPS,
            "init": DIRECT_EOPT_INIT,
            "weight_decay": DIRECT_EOPT_WEIGHT_DECAY,
            "grad_clip": DIRECT_EOPT_GRAD_CLIP,
            "optimizes_canonical_e_value_only": True,
            "no_direct_4096_token_optimization": True,
            "no_compiler_optimization": True,
            "no_model_weight_optimization": True,
            "past_history_only": True,
            "no_public_final_trigger": True,
            "no_future_query": True,
            "no_future_gold": True,
        },
        "billing": {
            "user_observed_total_funded_usd": USER_OBSERVED_TOTAL_FUNDED_USD,
            "user_observed_balance_usd": USER_OBSERVED_BALANCE_USD,
            "estimated_cumulative_consumed_usd": ESTIMATED_CUMULATIVE_CONSUMED_USD,
            "estimated_remaining_to_hard_stop_usd": ESTIMATED_REMAINING_TO_HARD_STOP_USD,
            "source": BILLING_SOURCE,
            "note": BILLING_NOTE,
            "not_exact_runpod_billed_total": True,
        },
    }


__all__ = [
    "ABS_DELTA_DENOMINATOR_GUARD",
    "CALIBRATION_IDS",
    "CATASTROPHIC_DROP_FRAC",
    "COMPILER_ARM",
    "COMPILER_N_ANSWERS",
    "D04_EXPOSED_IDS",
    "DEV_COMPILER_N_ANSWERS",
    "DIAGNOSTIC_STRATA",
    "DIRECT_EOPT_GRAD_CLIP",
    "DIRECT_EOPT_INIT",
    "DIRECT_EOPT_LR",
    "DIRECT_EOPT_STEPS",
    "DIRECT_EOPT_WEIGHT_DECAY",
    "DONOR_DIRECTION_FAMILIES",
    "DONOR_DIRECTION_PASS_FRAC",
    "EFFECT_BEARING_COVERAGE_MIN",
    "EFFECT_BEARING_STRATUM_MIN",
    "EMBEDDING_INTERFACE_MAX_ABS_LOGIT",
    "EPS_FLOOR",
    "EXPECTED_COMPILER_SHA256",
    "EXPECTED_E_BYTES",
    "EXPECTED_S_BYTES",
    "EXPECTED_TOTAL_BYTES",
    "FINAL_IDS",
    "FORBIDDEN_COMPILER_N8192_SHA256",
    "FORBIDDEN_RESTORE_FIELDS",
    "FROZEN_TAU",
    "LOADS",
    "MULTI_SLOT_IDS",
    "MULTI_SLOT_ROUTING_MIN",
    "N_BANKS_LOAD16",
    "N_BANKS_LOAD4",
    "N_BANKS_LOAD8",
    "N_CALIBRATION",
    "N_DONOR_DIRECTION_PAIRS",
    "N_FINAL",
    "N_RANDOM_CALIBRATION",
    "N_SHAM_CALIBRATION",
    "OPEN_SET_NULL_MIN",
    "PERCENTILE_Q",
    "POM_INHERITED_STATE_CEILING_BYTES",
    "R01_CANARY_IDS",
    "R01_DONOR_DELTA_E",
    "R01_DONOR_EFFECT",
    "R01_DONOR_FAIL_ID",
    "R01_EFFECT_REPRODUCE_EPS",
    "R01_FINAL_IDS",
    "R01_SHAM_DELTA_E",
    "R01_SHAM_EFFECT",
    "R01_SHAM_FAIL_ID",
    "REVISION_PREFIX",
    "SELECTED_M",
    "SEMANTIC_ROUTING_MIN",
    "SPECIFICITY_PASS_FRAC",
    "STRATUM_POSITIVE_FRAC_MIN",
    "TF_MEAN_DELTA_MIN",
    "TF_POSITIVE_FRAC_MIN",
    "TF_PREFIX_TOKENS",
    "UNMATCHED_IDS",
    "assert_offset_collision_free",
    "donor_direction_pairs",
    "freeze_generator_registration",
    "r02_seed",
    "stratum_relpath",
]
