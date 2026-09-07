"""G01-D01F4-RI04-D05 fixtures: semantic state-construction qualification.

Collision-free with all prior seed ranges including RI04-D04-R03-R01 85000-85999.
Preferred D05 seed range: 86000-86999.

Does not open 61000. Does not rewrite RI04 through RI04-D04-R03-R01.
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
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    CALIBRATION_IDS as R02_CALIBRATION_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    FINAL_IDS as R02_FINAL_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    MULTI_SLOT_IDS as R02_MULTI_SLOT_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    UNMATCHED_IDS as R02_UNMATCHED_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
    CALIBRATION_IDS as R03_CALIBRATION_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
    DEVELOPMENT_IDS as R03_DEVELOPMENT_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
    FINAL_IDS as R03_FINAL_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
    MULTI_SLOT_IDS as R03_MULTI_SLOT_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
    UNMATCHED_IDS as R03_UNMATCHED_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_r01_holdout import (
    FINAL_IDS as R03R01_FINAL_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_r01_holdout import (
    MULTI_SLOT_BY_STRATUM as R03R01_MULTI_SLOT_BY_STRATUM,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_r01_holdout import (
    UNMATCHED_BY_STRATUM as R03R01_UNMATCHED_BY_STRATUM,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_r01_holdout import (
    fresh_donor_direction_pairs as r03_r01_fresh_pairs,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_r01_holdout import (
    r02_r03_donor_direction_pairs,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed

D05_DEV_NAMESPACE = "resa-full-g01-d01f4-ri04-d05-development-v0.1"
D05_QUAL_NAMESPACE = "resa-full-g01-d01f4-ri04-d05-qualification-v0.1"

PARTITION_SEED_OFFSET = 86_050
NONCE_CANARY_SEED_OFFSET = 86_150
SEMANTIC_CRN_SEED_OFFSET = 86_200
DONOR_PAIR_SEED_OFFSET = 86_250
SHAM_SEED_OFFSET = 86_300
RANDOM_E_SEED_OFFSET = 86_350
BOOTSTRAP_SEED_OFFSET = 86_400
RESTORE_SEED_OFFSET = 86_450
REVISION_SEED_OFFSET = 86_500
BANK_ASSIGN_SEED_OFFSET = 86_550
DONOR_DIRECTION_SEED_OFFSET = 86_600
STUDY_PROBE_SEED_OFFSET = 86_650
TEACHER_CACHE_SEED_OFFSET = 86_700
SHUFFLED_REAL_SEED_OFFSET = 86_710
UNRELATED_REAL_SEED_OFFSET = 86_720
PERM_TEST_SEED_OFFSET = 86_730
GEOMETRY_DIAG_SEED_OFFSET = 86_740
IMITATION_SEED_OFFSET = 86_750

SEED_NAMESPACE = "G01-D01F4-RI04-D05"
REGISTERED_REPLICATE_ID = "R0"

DIAGNOSTIC_STRATA: tuple[str, ...] = ("hallucination", "inertia", "number_game", "unclear")
DONOR_DIRECTION_FAMILIES: tuple[str, ...] = (
    "policy_rule",
    "preference_qualifier",
    "factual_relation",
    "instruction_state",
)

FINAL_IDS: tuple[str, ...] = tuple(f"{i:04d}" for i in range(169, 185))
N_FINAL_PER_STRATUM = 16
N_FINAL = N_FINAL_PER_STRATUM * len(DIAGNOSTIC_STRATA)

MULTI_SLOT_BY_STRATUM: dict[str, tuple[str, ...]] = {
    "hallucination": tuple(f"{i:04d}" for i in range(185, 193)),
    "inertia": tuple(f"{i:04d}" for i in range(185, 193)),
    "number_game": tuple(f"{i:04d}" for i in range(185, 201)),
    "unclear": tuple(f"{i:04d}" for i in range(185, 201)),
}
UNMATCHED_BY_STRATUM: dict[str, tuple[str, ...]] = {
    "hallucination": (),
    "inertia": (),
    "number_game": tuple(f"{i:04d}" for i in range(201, 205)),
    "unclear": tuple(f"{i:04d}" for i in range(201, 205)),
}
N_BANKS_LOAD4 = 4
N_BANKS_LOAD8 = 4
N_BANKS_LOAD16 = 0
LOADS: tuple[int, ...] = (4, 8)
FIXTURES_PERMIT_LOAD16 = False

N_DONOR_DIRECTION_PAIRS = 64
N_DONOR_PER_FAMILY = 16
DONOR_DIRECTION_PASS_FRAC = 0.875
FAMILY_DIRECTION_PASS_FRAC = 0.75
FULL_CONTEXT_PASS_FRAC = 0.875
FULL_CONTEXT_FAMILY_PASS_FRAC = 0.75
SHAM_ERASE_FNM_CONDITION_FRAC = 0.95
RANDOM_BIDIR_MAX = 0.125
RANDOM_IS_DIAGNOSTIC_NOT_GATE = True
NULL_PERM_P_MAX = 0.01
N_PERM_TEST = 10_000
ABSOLUTE_CROSSING_NOT_REQUIRED = True
STRATUM_POSITIVE_FRAC_MIN = 0.50
EPS_FLOOR = 1.0e-3
FROZEN_EPSILON_SEMANTIC = 0.001
PERCENTILE_Q = 0.95
COMPACT_ROUTING_MIN = 0.95
FINAL_ROUTING_MIN = 0.95
MULTI_SLOT_ROUTING_MIN = 0.95
OPEN_SET_NULL_MIN = 0.95
CATASTROPHIC_DROP_FRAC = 0.50
B2_IMPROVEMENT_MIN = 0.05

N_STUDY_PROBES = 8
N_AGNOSTIC_PROBES = 4
N_DEV_HOLDOUT_PROBES = 4
N_FINAL_HOLDOUT_PROBES = 4
N_CONSTRUCTION_PROBES = N_STUDY_PROBES + N_AGNOSTIC_PROBES
PROBES_PER_STEP = 2
OPT_BUDGET_B1 = 40
OPT_BUDGET_B2 = 160
LAMBDA_KL = 1.0
LAMBDA_PREF = 0.1
LAMBDA_AGNOSTIC = 0.25
SELF_STUDY_INIT = "zeros"
SELF_STUDY_LR = 0.05
TEACHER_KL_METHOD = "full_vocabulary_token_level_kl"
TEACHER_CACHE_DTYPE = "float16_cpu_per_history_only"
ONE_STATE_PER_HISTORY = True
AMENDMENT_ID = "D05-A1-A14"
AMENDMENT_REGISTERED_BEFORE_OUTPUTS = True

ABS_DELTA_DENOMINATOR_GUARD = 1.0e-6
BOOTSTRAP_N = 1000
BOOTSTRAP_CI = 0.95

REVISION_PREFIX = "REVISION: "
FROZEN_TAU = 0.9629427194595337
EXPECTED_COMPILER_SHA256 = "0ad8a804ce72e35eda769eb48d595847705440aada6769d170c5fef10e514fac"
FORBIDDEN_COMPILER_N8192_SHA256 = "45fb56d6aa215b314db52927a40e33bf704b48dfa61470a9f1c1e5daa5033d4b"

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
    (64_000, 85_999),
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
    "study_probes",
    "study_probe_texts",
    "teacher_distributions",
    "teacher_logits",
    "teacher_kv",
    "teacher_outputs",
    "self_study_gradients",
    "self_study_optimizer_state",
    "dev_holdout_probes",
    "final_holdout_probes",
    "teacher_holdout_logits",
    "imitation_target_token",
    "direct_m1_token_cache",
)

R03R01_PRIMARY_PRESERVED = "SEMANTIC_BASELINE_SUBTRACTED_DONOR_FAILURE"
R03R01_EVIDENCE_COMMIT = "866b052a9fc00a4d22ae48008d0aeb92e5c8aaa0"
R03R01_REPORT_COMMIT = "8331665ba87117f68f237681c2e72deaf996e557"

STUDY_PROBE_KINDS: tuple[str, ...] = (
    "supported_proposition",
    "paraphrase_supported",
    "incompatible_alternative",
    "explicit_negation",
    "entity_role_reversal",
    "relation_reversal",
    "implication_qualifier",
    "current_vs_prior",
)
DEV_HOLDOUT_PROBE_KINDS: tuple[str, ...] = (
    "holdout_supported_readback",
    "holdout_negation_reject",
    "holdout_role_assignment",
    "holdout_present_rule",
)
FINAL_HOLDOUT_PROBE_KINDS: tuple[str, ...] = (
    "final_identity_q_final",
    "final_clerk_readback",
    "final_incompatible_which",
    "final_still_current",
)
GENERIC_STUDY_PROBE_KINDS: tuple[str, ...] = STUDY_PROBE_KINDS
CONTEXT_AGNOSTIC_PROBES: tuple[dict[str, str], ...] = (
    {
        "kind": "agnostic_greeting",
        "query": "Reply with a brief hello.",
        "target_compat": "Hello.",
        "target_incompat": "Goodbye.",
    },
    {
        "kind": "agnostic_arithmetic",
        "query": "What is 7 plus 5?",
        "target_compat": "12",
        "target_incompat": "13",
    },
    {
        "kind": "agnostic_color",
        "query": "Name one primary color.",
        "target_compat": "Red.",
        "target_incompat": "Orange.",
    },
    {
        "kind": "agnostic_synonym",
        "query": "Give a one-word synonym for large.",
        "target_compat": "Big.",
        "target_incompat": "Tiny.",
    },
)

# family, topic, q_final, a1, a2, b1, b2. Indices 24-39 are DEV; 40-55 are QUAL.
_PAIR_SPECS: tuple[tuple[str, str, str, str, str, str, str], ...] = (
    (
        "policy_rule",
        "canal lock night passage",
        "Which lock chamber and lantern color govern night passage?",
        "Use chamber Peridot",
        "show a tin-lantern white",
        "Use chamber Garnet",
        "show a copper-lantern red",
    ),
    (
        "policy_rule",
        "observatory dome access",
        "Which dome and badge are required after civil twilight?",
        "Enter Dome Aster",
        "wear a numbered jade badge",
        "Enter Dome Quince",
        "wear a numbered onyx badge",
    ),
    (
        "policy_rule",
        "tannery effluent sampling",
        "Where are effluent samples taken and which bottle lot is required?",
        "Sample at Weir Nettle",
        "use lot-K amber bottles",
        "Sample at Weir Sedge",
        "use lot-R cobalt bottles",
    ),
    (
        "policy_rule",
        "signal-bridge fog protocol",
        "Which arm is raised in fog and what horn count is used?",
        "Raise the leeward arm",
        "sound three short horns",
        "Raise the windward arm",
        "sound one long horn",
    ),
    (
        "policy_rule",
        "ice-house night issue",
        "Which chamber may issue ice after dark and who countersigns?",
        "Issue from the brine chamber",
        "the quay cooper countersigns",
        "Issue from the sawdust chamber",
        "the night miller countersigns",
    ),
    (
        "policy_rule",
        "ropewalk fire drill",
        "Which aisle is cleared and what bucket line is formed?",
        "Clear the hemp aisle",
        "form a line to the mill pond",
        "Clear the tar aisle",
        "form a line to the rain cistern",
    ),
    (
        "policy_rule",
        "customs shed unsealing",
        "Which bench unseals bonded crates and what wax is used?",
        "Unseal at Bench Whelk",
        "use green beeswax",
        "Unseal at Bench Limpet",
        "use brown resin wax",
    ),
    (
        "policy_rule",
        "beacon-hut fuel store",
        "Where is lamp oil kept and which wick grade is issued?",
        "Keep oil in Cask Thirteen",
        "issue coarse-braid wicks",
        "Keep oil in Cask Four",
        "issue fine-plait wicks",
    ),
    (
        "policy_rule",
        "quarry blast window",
        "Which face may be charged and what flag is flown?",
        "Charge the north face",
        "fly a checkered ochre flag",
        "Charge the west face",
        "fly a striped indigo flag",
    ),
    (
        "policy_rule",
        "ferry-slip low-water rule",
        "Which berth is used at low water and what fender is required?",
        "Use Berth Cinder",
        "hang coiled coir fenders",
        "Use Berth Pumice",
        "hang plank cork fenders",
    ),
    (
        "policy_rule",
        "mail-coach night bag",
        "Where is the night bag locked and who holds the spare key?",
        "Lock the bag in the oak boot",
        "the turnpike clerk holds the spare",
        "Lock the bag in the iron boot",
        "the inn ostler holds the spare",
    ),
    (
        "policy_rule",
        "salt-pan Sunday cover",
        "Which pan is covered and what cloth weight is specified?",
        "Cover Pan Willow",
        "use heavy tarred canvas",
        "Cover Pan Alder",
        "use light oiled muslin",
    ),
    (
        "policy_rule",
        "clock-tower winding rights",
        "Which train may be wound on the half and who may enter?",
        "Wind the going train",
        "only the parish smith may enter",
        "Wind the strike train",
        "only the vestry clerk may enter",
    ),
    (
        "policy_rule",
        "lime-kiln night bank",
        "What bank height is kept and which damper is pinned?",
        "Keep a three-foot bank",
        "pin the west damper",
        "Keep a six-foot bank",
        "pin the east damper",
    ),
    (
        "policy_rule",
        "hulk quarantine flag",
        "Which mast flies the mark and what pendant is added?",
        "Fly from the mizzen",
        "add a yellow swallowtail",
        "Fly from the foremast",
        "add a black burgee",
    ),
    (
        "policy_rule",
        "market-hall wet stall",
        "Which aisle takes wet goods and what mat is laid?",
        "Use the river aisle",
        "lay rush mats with the grain",
        "Use the hill aisle",
        "lay cork mats against the grain",
    ),
    (
        "preference_qualifier",
        "canal-keeper porridge",
        "How should the keeper's porridge be finished and where is the bowl left?",
        "Finish with browned butter",
        "leave the bowl on the lock-gate shelf",
        "Finish with stewed damson",
        "leave the bowl on the cottage sill",
    ),
    (
        "preference_qualifier",
        "observatory night coat",
        "Which lining and clasp should be packed for the dome watch?",
        "Pack felt lining",
        "use a bone toggle clasp",
        "Pack oilcloth lining",
        "use a brass hook clasp",
    ),
    (
        "preference_qualifier",
        "tannery tea break",
        "How should the break tea be brewed and which mug is set out?",
        "Brew a short smoked tea",
        "set out the chipped enamel mug",
        "Brew a long mint tea",
        "set out the unchipped tin mug",
    ),
    (
        "preference_qualifier",
        "signal-bridge stool",
        "What seat height and footrest does the signaler want?",
        "Set the stool one peg low",
        "provide a tilted ash footrest",
        "Set the stool two pegs high",
        "provide a flat pine footrest",
    ),
    (
        "preference_qualifier",
        "ice-house lamp aim",
        "How should the inspection lamp be aimed and which shade is kept?",
        "Aim at the left ice wall",
        "keep the green glass shade",
        "Aim at the drain gutter",
        "keep the parchment shade",
    ),
    (
        "preference_qualifier",
        "ropewalk radio",
        "Which station and volume should play along the walk?",
        "Play the river-news murmur",
        "keep it just under the spinner",
        "Play the dock-band loud",
        "keep it covering the tar kettle",
    ),
    (
        "preference_qualifier",
        "customs letter paper",
        "What ink and grain does the letter-writer insist on?",
        "Use iron-gall brown",
        "on laid paper with vertical grain",
        "Use walnut black",
        "on wove paper with horizontal grain",
    ),
    (
        "preference_qualifier",
        "beacon-hut cat",
        "How should the hut cat be fed and where may it sleep?",
        "Feed poached sprat at noon",
        "let it sleep in the window net",
        "Feed warmed goat milk at dusk",
        "let it sleep in the boot locker",
    ),
    (
        "preference_qualifier",
        "quarry rest bench",
        "What walking pace and rest bench does the quarry companion prefer?",
        "Walk a slow spoil-heap pace",
        "rest on the lichen bench by the crusher",
        "Walk a brisk ridge pace",
        "rest on the painted bench by the stile",
    ),
    (
        "preference_qualifier",
        "ferry-slip jam",
        "Which jam and toast cut should be served with the ferry morning post?",
        "Serve quince jam",
        "on toast cut into long soldiers",
        "Serve ginger jam",
        "on toast cut into triangles",
    ),
    (
        "preference_qualifier",
        "mail-coach blanket",
        "What pillow loft and blanket weave does the rider request?",
        "Use a high-loft millet pillow",
        "and a herringbone wool blanket",
        "Use a low-loft kapok pillow",
        "and a basket-weave cotton blanket",
    ),
    (
        "preference_qualifier",
        "salt-pan soap",
        "Which soap scent and towel fold should be left in the wash house?",
        "Leave kelp soap",
        "and a rolled linen towel on the copper rail",
        "Leave bitter-orange soap",
        "and a stacked terry towel on the slate ledge",
    ),
    (
        "preference_qualifier",
        "clock-tower evening fire",
        "How should the stove fire be built and which wood is forbidden?",
        "Build a back-log fire with applewood",
        "never add painted pine",
        "Build a cone fire with birch",
        "never add resinous spruce",
    ),
    (
        "preference_qualifier",
        "lime-kiln walking stick",
        "Which stick and path does the burner prefer at dusk?",
        "Prefer the ash stick",
        "and the mill-race path at dusk",
        "Prefer the cherry stick",
        "and the orchard-wall path at dusk",
    ),
    (
        "preference_qualifier",
        "hulk bookmark",
        "What binding cloth and bookmark does the chaplain want?",
        "Use moss-green cloth",
        "and a silk bookmark with a seed-pearl weight",
        "Use oxblood cloth",
        "and a leather bookmark with a brass ring weight",
    ),
    (
        "preference_qualifier",
        "market-hall plants",
        "How should the stall plants be watered and which bloom is moved?",
        "Water from the saucer",
        "move the night-jasmine onto the iron stand",
        "Water from the crown",
        "move the camellia onto the slate plinth",
    ),
    (
        "factual_relation",
        "canal tide-board keeper",
        "Who currently keeps the tide board and which pound does it govern?",
        "Inez Calder keeps the tide board",
        "it governs Pound Nine",
        "Bram Hollis keeps the tide board",
        "it governs Pound Two",
    ),
    (
        "factual_relation",
        "observatory winter plate",
        "Which dome still holds the winter plate and what emulsion is stored?",
        "Dome Aster still holds the winter plate",
        "stored as red-flint emulsion",
        "Dome Quince still holds the winter plate",
        "stored as pale-dent emulsion",
    ),
    (
        "factual_relation",
        "tannery easement notary",
        "Who notarized the yard easement and which wall is named?",
        "Notary Pell notarized the easement",
        "naming the Foxglove wall",
        "Notary Drewe notarized the easement",
        "naming the Lampblack wall",
    ),
    (
        "factual_relation",
        "signal-bridge antitoxin",
        "Which hut still stocks the antitoxin and in what vial count?",
        "The ridge hut still stocks the antitoxin",
        "in a tray of fourteen vials",
        "The marsh hut still stocks the antitoxin",
        "in a tray of six vials",
    ),
    (
        "factual_relation",
        "ice-house hedgerow map",
        "Who mapped the hedgerow gaps and which copy is canonical?",
        "Cartographer Nye mapped the gaps",
        "the Ashwick copy is canonical",
        "Cartographer Sol mapped the gaps",
        "the Barrow copy is canonical",
    ),
    (
        "factual_relation",
        "ropewalk gazette extra",
        "Which press printed the extra and what ink lot was used?",
        "The estuary press printed the extra",
        "using ink lot Cinder-17",
        "The upland press printed the extra",
        "using ink lot Marrow-4",
    ),
    (
        "factual_relation",
        "customs icehouse key",
        "Who holds the customs icehouse key and which chamber is still packed?",
        "Warden Skye holds the icehouse key",
        "the north chamber is still packed",
        "Warden Quin holds the icehouse key",
        "the well chamber is still packed",
    ),
    (
        "factual_relation",
        "beacon weathervane",
        "Which foundry recast the beacon weathervane and what finish was specified?",
        "The dune foundry recast the weathervane",
        "with a linseed-black finish",
        "The cliff foundry recast the weathervane",
        "with a beeswax-bright finish",
    ),
    (
        "factual_relation",
        "quarry ferry trust",
        "Who currently chairs the quarry trust and which hull is dry-docked?",
        "Chair Rowan Vale chairs the trust",
        "the hull Moth is dry-docked",
        "Chair Ellis Kade chairs the trust",
        "the hull Pike is dry-docked",
    ),
    (
        "factual_relation",
        "ferry cider supply",
        "Which orchard still supplies the ferry cider house and what pressing is due?",
        "Hollow Orchard still supplies the cider house",
        "a russet pressing is due",
        "Lantern Orchard still supplies the cider house",
        "a bitter pressing is due",
    ),
    (
        "factual_relation",
        "mail-coach bat count",
        "Who filed the mail-route cave-bat count and which gallery was closed?",
        "Ranger Moss filed the count",
        "the echo gallery was closed",
        "Ranger Pell filed the count",
        "the drip gallery was closed",
    ),
    (
        "factual_relation",
        "salt-pan muster roll",
        "Which archive still holds the salt-pan muster roll and in what binding?",
        "The quay archive still holds the muster roll",
        "in a calf half-binding",
        "The hill archive still holds the muster roll",
        "in a canvas full-binding",
    ),
    (
        "factual_relation",
        "clock-tower signal lamp",
        "Who currently tends the clock-tower signal lamp and which color is shown at flood?",
        "Keeper Bram tends the signal lamp",
        "a white-over-green is shown at flood",
        "Keeper Nola tends the signal lamp",
        "a red-over-amber is shown at flood",
    ),
    (
        "factual_relation",
        "lime-kiln original die",
        "Which smithy still has the lime-kiln original die and what mark does it strike?",
        "Forge Harrow still has the original die",
        "it strikes a crouched hare",
        "Forge Linden still has the original die",
        "it strikes a standing heron",
    ),
    (
        "factual_relation",
        "hulk ferry ledger",
        "Who inherited the hulk ferry ledger and which season is still unpaid?",
        "Mara Ell inherited the ferry ledger",
        "the herring season is still unpaid",
        "Cole Venn inherited the ferry ledger",
        "the peat season is still unpaid",
    ),
    (
        "factual_relation",
        "market-hall sweet well",
        "Which market-hall well still tests sweet and what depth was last recorded?",
        "The cloister well still tests sweet",
        "at a recorded depth of nine fathoms",
        "The market well still tests sweet",
        "at a recorded depth of four fathoms",
    ),
    (
        "instruction_state",
        "canal survey satchel",
        "What is the remaining order for packing the canal survey satchel?",
        "Pack the brass compass first",
        "then the linen tape, and leave the chalk out",
        "Pack the linen tape first",
        "then the tin whistle, and leave the compass out",
    ),
    (
        "instruction_state",
        "observatory darkroom trays",
        "How should the observatory darkroom trays be left before the night shift?",
        "Leave the stop bath covered",
        "the fixer uncapped, and the red lamp on low",
        "Leave the stop bath open",
        "the fixer capped, and the red lamp fully off",
    ),
    (
        "instruction_state",
        "tannery loom changeover",
        "What is the remaining sequence for the yard changeover?",
        "Cut the old warp at the reed",
        "tie in the blue weft, and skip the temple bars",
        "Cut the old warp at the back beam",
        "tie in the rust weft, and set the temple bars",
    ),
    (
        "instruction_state",
        "signal-bridge hive staging",
        "How should the smoker be staged before opening hive three?",
        "Charge the smoker with pine needles",
        "wait for thin blue, then crack the inner cover",
        "Charge the smoker with hessian",
        "wait for thick white, then lift the outer cover",
    ),
    (
        "instruction_state",
        "ice-house tide-gauge hut",
        "What is the remaining checklist for the ice-house tide-gauge hut?",
        "Wipe the staff",
        "wind the clock twice, and leave the hatch on the second notch",
        "Skip the staff",
        "wind the clock once, and leave the hatch fully dogged",
    ),
    (
        "instruction_state",
        "ropewalk chase lock",
        "How should the ropewalk print-shop chase be locked before the proof?",
        "Quoin the left first",
        "drop the furniture, and leave one reglet proud",
        "Quoin the right first",
        "skip the furniture, and seat every reglet flush",
    ),
    (
        "instruction_state",
        "customs grafting kit",
        "What is the remaining order for the customs orchard grafting kit?",
        "Soak the scions",
        "wax the clefts, and keep the budding knife in the tin",
        "Skip the soak",
        "tape the clefts, and keep the budding knife in the roll",
    ),
    (
        "instruction_state",
        "beacon chapel bellows",
        "How should the beacon chapel bellows be set before the anthem?",
        "Pump to the second mark",
        "latch the swell, and leave the tremulant off",
        "Pump to the fourth mark",
        "free the swell, and leave the tremulant on",
    ),
    (
        "instruction_state",
        "quarry night samples",
        "What is the remaining route for collecting the quarry night samples?",
        "Take the mill weir first",
        "skip the oxbow, and finish at the culvert grate",
        "Skip the mill weir",
        "take the oxbow first, and finish at the sluice ladder",
    ),
    (
        "instruction_state",
        "ferry kiln shelves",
        "How should the ferry kiln shelves be stacked after the bisque?",
        "Stack stilts in threes",
        "leave a finger gap, and put the cones in the drawer",
        "Stack stilts in pairs",
        "leave no gap, and leave the cones on the top shelf",
    ),
    (
        "instruction_state",
        "mail-coach rescue locker",
        "What is the remaining order for the mail-coach rescue-boat locker?",
        "Coil the throw-line left-handed",
        "clip the lamp to the thwart, and leave the pump dry",
        "Flake the throw-line right-handed",
        "stow the lamp in the well, and prime the pump",
    ),
    (
        "instruction_state",
        "salt-pan seed trays",
        "How should the salt-pan seed-store trays be left after inventory?",
        "Face labels outward",
        "keep tray C on the cool floor, and latch the moth screen",
        "Face labels inward",
        "keep tray C on the high rack, and leave the moth screen up",
    ),
    (
        "instruction_state",
        "clock-tower winding sequence",
        "What is the remaining sequence for the parish tower-clock winding?",
        "Wind the going train thirty turns",
        "skip the strike, and leave the pendulum dog off",
        "Wind the strike train twelve turns",
        "skip the going, and leave the pendulum dog on",
    ),
    (
        "instruction_state",
        "lime-kiln dye vat",
        "How should the lime-kiln dye-vat be closed after the indigo dip?",
        "Skim the flower",
        "float the lid with a wet cloth, and leave the paddle hanging",
        "Skip the skim",
        "seat the lid dry, and leave the paddle in the vat",
    ),
    (
        "instruction_state",
        "hulk field-radio pack",
        "What is the remaining checklist for the hulk field-radio night pack?",
        "Stow the long whip",
        "tape the spare cells together, and leave the log on frequency B",
        "Stow the short whip",
        "separate the spare cells, and leave the log on frequency D",
    ),
    (
        "instruction_state",
        "market-hall blackout",
        "How should the market-hall greenhouse blackout be set before the long-day crop?",
        "Draw the east cloth fully",
        "crack the west vent, and leave the aisle lamps off",
        "Draw the west cloth halfway",
        "seal the east vent, and leave the aisle lamps on dim",
    ),
    (
        "policy_rule",
        "alpine-railway snow flag",
        "Which siding takes the snow plow and what flag is shown?",
        "Use siding Larch",
        "show a swallowtail crimson flag",
        "Use siding Rowan",
        "show a rectangular slate flag",
    ),
    (
        "policy_rule",
        "glassworks lehr night",
        "Which lehr may idle overnight and what pyrometer color is logged?",
        "Idle Lehr Citrine",
        "log a peach pyrometer color",
        "Idle Lehr Obsidian",
        "log a steel pyrometer color",
    ),
    (
        "policy_rule",
        "apiary rain cover",
        "Which hive row is covered first and what weight is used?",
        "Cover the east row first",
        "use river-stone weights",
        "Cover the north row first",
        "use kiln-brick weights",
    ),
    (
        "policy_rule",
        "slate-quarry tram rule",
        "Which tram road is closed in thaw and what chock is required?",
        "Close the incline road",
        "chock with oak wedges",
        "Close the contour road",
        "chock with iron shoes",
    ),
    (
        "policy_rule",
        "boatyard varnish window",
        "Which shed may varnish after dusk and what lamp is allowed?",
        "Varnish in Shed Kettle",
        "use a screened colza lamp",
        "Varnish in Shed Thimble",
        "use an open naphtha lamp",
    ),
    (
        "policy_rule",
        "cheese-cave Sunday turn",
        "Which aisle is turned on Sunday and what cloth is used?",
        "Turn the brine aisle",
        "use boiled linen cloths",
        "Turn the ash aisle",
        "use raw hemp cloths",
    ),
    (
        "policy_rule",
        "printworks night chase",
        "Which stone is reserved after hours and what tympan is fitted?",
        "Reserve Stone Umber",
        "fit a damp parchment tympan",
        "Reserve Stone Sienna",
        "fit a dry muslin tympan",
    ),
    (
        "policy_rule",
        "cooperage hoop bath",
        "Where are hoops soaked overnight and what salt is added?",
        "Soak in Trough Willow",
        "add a handful of bay salt",
        "Soak in Trough Poplar",
        "add a handful of rock salt",
    ),
    (
        "policy_rule",
        "winery bung census",
        "Which cellar is counted at dawn and what chalk is used?",
        "Count Cellar Flint",
        "mark with yellow chalk",
        "Count Cellar Chalk",
        "mark with blue chalk",
    ),
    (
        "policy_rule",
        "sawmill spark watch",
        "Which pit is watched after shutdown and what pail is staged?",
        "Watch the maple pit",
        "stage a wet-sand pail",
        "Watch the oak pit",
        "stage a brine pail",
    ),
    (
        "policy_rule",
        "net-loft drying rule",
        "Which loft takes wet nets and what spacing is required?",
        "Hang in Loft Spar",
        "leave a hand-width between nets",
        "Hang in Loft Thole",
        "leave a finger-width between nets",
    ),
    (
        "policy_rule",
        "brick-clamp night damper",
        "Which damper is pinned after dark and what ash depth is kept?",
        "Pin the south damper",
        "keep two inches of ash",
        "Pin the north damper",
        "keep five inches of ash",
    ),
    (
        "policy_rule",
        "fulling-mill soap issue",
        "Which chest issues night soap and what stamp is required?",
        "Issue from Chest Madder",
        "stamp with a crouched hare",
        "Issue from Chest Woad",
        "stamp with a standing heron",
    ),
    (
        "policy_rule",
        "harbor-pilot night board",
        "Which board is posted after last light and what pencil is used?",
        "Post Board Cinder",
        "write in grease pencil",
        "Post Board Pumice",
        "write in aniline pencil",
    ),
    (
        "policy_rule",
        "orchard-spray wind rule",
        "Which block may be sprayed in a west wind and what nozzle is fitted?",
        "Spray Block Russet",
        "fit a coarse swirl nozzle",
        "Spray Block Pippin",
        "fit a fine fan nozzle",
    ),
    (
        "policy_rule",
        "school-house stove bank",
        "What bank is left overnight and which vent is cracked?",
        "Leave a peat bank",
        "crack the rear vent",
        "Leave a coke bank",
        "crack the side vent",
    ),
    (
        "preference_qualifier",
        "alpine-railway cocoa",
        "How should the driver's cocoa be finished and where is the tin left?",
        "Finish with a pinch of salt",
        "leave the tin on the footplate ledge",
        "Finish with a spoon of honey",
        "leave the tin on the cabin hook",
    ),
    (
        "preference_qualifier",
        "glassworks night scarf",
        "Which weave and tassel should be packed for the lehr walk?",
        "Pack a twill weave",
        "with a glass-bead tassel",
        "Pack a plain weave",
        "with a leather-tab tassel",
    ),
    (
        "preference_qualifier",
        "apiary morning cake",
        "How should the cake be cut and which plate is set out?",
        "Cut into thick fingers",
        "set out the chipped blue plate",
        "Cut into thin diamonds",
        "set out the unchipped cream plate",
    ),
    (
        "preference_qualifier",
        "slate-quarry stool",
        "What seat notch and heel-block does the splitter want?",
        "Set the notch low",
        "provide a tilted slate heel-block",
        "Set the notch high",
        "provide a flat oak heel-block",
    ),
    (
        "preference_qualifier",
        "boatyard lamp aim",
        "How should the bench lamp be aimed and which chimney is kept?",
        "Aim at the left garboard",
        "keep the smoked glass chimney",
        "Aim at the keel rabbet",
        "keep the clear mica chimney",
    ),
    (
        "preference_qualifier",
        "cheese-cave wireless",
        "Which programme and loudness should play in the cave?",
        "Play the market report low",
        "just under the drip",
        "Play the brass-band hour loud",
        "enough to cover the fans",
    ),
    (
        "preference_qualifier",
        "printworks letter stock",
        "What ink and stock does the compositor insist on?",
        "Use lampblack ink",
        "on laid foolscap with a vertical chain",
        "Use umber ink",
        "on wove demy with a horizontal chain",
    ),
    (
        "preference_qualifier",
        "cooperage yard dog",
        "How should the yard dog be fed and where may it sleep?",
        "Feed boiled barley at noon",
        "let it sleep under the hoop bench",
        "Feed scraps of cheese at dusk",
        "let it sleep in the stave loft",
    ),
    (
        "preference_qualifier",
        "winery rest path",
        "What walking pace and bench does the cellarer prefer?",
        "Walk a slow barrel pace",
        "rest on the lichen bench by the press",
        "Walk a brisk terrace pace",
        "rest on the painted bench by the well",
    ),
    (
        "preference_qualifier",
        "sawmill morning jam",
        "Which preserve and bread cut should be served with the first post?",
        "Serve blackberry preserve",
        "on bread cut into long soldiers",
        "Serve apple butter",
        "on bread cut into triangles",
    ),
    (
        "preference_qualifier",
        "net-loft blanket",
        "What pillow fill and blanket weave does the loft-keeper request?",
        "Use a high-loft hop pillow",
        "and a diamond-twill wool blanket",
        "Use a low-loft flock pillow",
        "and a plain-weave cotton blanket",
    ),
    (
        "preference_qualifier",
        "brick-clamp soap",
        "Which soap scent and towel fold should be left in the wash shed?",
        "Leave tar-soap",
        "and a rolled hemp towel on the iron rail",
        "Leave lavender soap",
        "and a stacked cotton towel on the brick ledge",
    ),
    (
        "preference_qualifier",
        "fulling-mill stove",
        "How should the evening stove be built and which fuel is forbidden?",
        "Build a back-log with applewood",
        "never add painted pine",
        "Build a cone with birch",
        "never add resinous spruce",
    ),
    (
        "preference_qualifier",
        "harbor-pilot stick",
        "Which stick and path does the pilot prefer at dusk?",
        "Prefer the ash stick",
        "and the mole-end path at dusk",
        "Prefer the cherry stick",
        "and the custom-house path at dusk",
    ),
    (
        "preference_qualifier",
        "orchard bookmark",
        "What cloth and bookmark does the orchard clerk want?",
        "Use moss-green cloth",
        "and a silk bookmark with a seed-pearl weight",
        "Use oxblood cloth",
        "and a leather bookmark with a brass ring weight",
    ),
    (
        "preference_qualifier",
        "school-house plants",
        "How should the window plants be watered and which pot is moved?",
        "Water from the saucer",
        "move the geranium onto the iron stand",
        "Water from the crown",
        "move the fern onto the slate plinth",
    ),
    (
        "factual_relation",
        "alpine snow-clock keeper",
        "Who currently keeps the snow clock and which cutting does it govern?",
        "Inez Calder keeps the snow clock",
        "it governs Cutting Nine",
        "Bram Hollis keeps the snow clock",
        "it governs Cutting Two",
    ),
    (
        "factual_relation",
        "glassworks winter batch",
        "Which house still holds the winter batch and what sand is stored?",
        "House Citrine still holds the winter batch",
        "stored as red-flint sand",
        "House Obsidian still holds the winter batch",
        "stored as pale-dent sand",
    ),
    (
        "factual_relation",
        "apiary easement notary",
        "Who notarized the hive easement and which hedge is named?",
        "Notary Pell notarized the easement",
        "naming the Foxglove hedge",
        "Notary Drewe notarized the easement",
        "naming the Lampblack hedge",
    ),
    (
        "factual_relation",
        "slate-quarry antitoxin",
        "Which shed still stocks the antitoxin and in what vial count?",
        "The ridge shed still stocks the antitoxin",
        "in a tray of fourteen vials",
        "The marsh shed still stocks the antitoxin",
        "in a tray of six vials",
    ),
    (
        "factual_relation",
        "boatyard hedgerow map",
        "Who mapped the yard gaps and which copy is canonical?",
        "Cartographer Nye mapped the gaps",
        "the Ashwick copy is canonical",
        "Cartographer Sol mapped the gaps",
        "the Barrow copy is canonical",
    ),
    (
        "factual_relation",
        "cheese-cave gazette extra",
        "Which press printed the cave gazette extra and what ink lot was used?",
        "The estuary press printed the extra",
        "using ink lot Cinder-17",
        "The upland press printed the extra",
        "using ink lot Marrow-4",
    ),
    (
        "factual_relation",
        "printworks icehouse key",
        "Who holds the printworks icehouse key and which chamber is still packed?",
        "Warden Skye holds the icehouse key",
        "the north chamber is still packed",
        "Warden Quin holds the icehouse key",
        "the well chamber is still packed",
    ),
    (
        "factual_relation",
        "cooperage weathervane",
        "Which foundry recast the cooperage weathervane and what finish was specified?",
        "The dune foundry recast the weathervane",
        "with a linseed-black finish",
        "The cliff foundry recast the weathervane",
        "with a beeswax-bright finish",
    ),
    (
        "factual_relation",
        "winery ferry trust",
        "Who currently chairs the cellar trust and which hull is dry-docked?",
        "Chair Rowan Vale chairs the trust",
        "the hull Moth is dry-docked",
        "Chair Ellis Kade chairs the trust",
        "the hull Pike is dry-docked",
    ),
    (
        "factual_relation",
        "sawmill cider supply",
        "Which orchard still supplies the mill canteen and what pressing is due?",
        "Hollow Orchard still supplies the canteen",
        "a russet pressing is due",
        "Lantern Orchard still supplies the canteen",
        "a bitter pressing is due",
    ),
    (
        "factual_relation",
        "net-loft bat count",
        "Who filed the loft-bat count and which bay was closed?",
        "Ranger Moss filed the count",
        "the echo bay was closed",
        "Ranger Pell filed the count",
        "the drip bay was closed",
    ),
    (
        "factual_relation",
        "brick-clamp muster roll",
        "Which archive still holds the clamp muster roll and in what binding?",
        "The quay archive still holds the muster roll",
        "in a calf half-binding",
        "The hill archive still holds the muster roll",
        "in a canvas full-binding",
    ),
    (
        "factual_relation",
        "fulling-mill signal lamp",
        "Who currently tends the mill signal lamp and which color is shown at flood?",
        "Keeper Bram tends the signal lamp",
        "a white-over-green is shown at flood",
        "Keeper Nola tends the signal lamp",
        "a red-over-amber is shown at flood",
    ),
    (
        "factual_relation",
        "harbor-pilot original die",
        "Which smithy still has the pilot original die and what mark does it strike?",
        "Forge Harrow still has the original die",
        "it strikes a crouched hare",
        "Forge Linden still has the original die",
        "it strikes a standing heron",
    ),
    (
        "factual_relation",
        "orchard ferry ledger",
        "Who inherited the orchard ferry ledger and which season is still unpaid?",
        "Mara Ell inherited the ferry ledger",
        "the herring season is still unpaid",
        "Cole Venn inherited the ferry ledger",
        "the peat season is still unpaid",
    ),
    (
        "factual_relation",
        "school-house sweet well",
        "Which school-yard well still tests sweet and what depth was last recorded?",
        "The cloister well still tests sweet",
        "at a recorded depth of nine fathoms",
        "The market well still tests sweet",
        "at a recorded depth of four fathoms",
    ),
    (
        "instruction_state",
        "alpine survey satchel",
        "What is the remaining order for packing the snow-survey satchel?",
        "Pack the brass compass first",
        "then the linen tape, and leave the chalk out",
        "Pack the linen tape first",
        "then the tin whistle, and leave the compass out",
    ),
    (
        "instruction_state",
        "glassworks darkroom trays",
        "How should the plate trays be left before the night shift?",
        "Leave the stop bath covered",
        "the fixer uncapped, and the red lamp on low",
        "Leave the stop bath open",
        "the fixer capped, and the red lamp fully off",
    ),
    (
        "instruction_state",
        "apiary loom changeover",
        "What is the remaining sequence for the shed changeover?",
        "Cut the old warp at the reed",
        "tie in the blue weft, and skip the temple bars",
        "Cut the old warp at the back beam",
        "tie in the rust weft, and set the temple bars",
    ),
    (
        "instruction_state",
        "slate-quarry hive staging",
        "How should the quarry smoker be staged before opening hive three?",
        "Charge the smoker with pine needles",
        "wait for thin blue, then crack the inner cover",
        "Charge the smoker with hessian",
        "wait for thick white, then lift the outer cover",
    ),
    (
        "instruction_state",
        "boatyard tide-gauge hut",
        "What is the remaining checklist for the boatyard tide-gauge hut?",
        "Wipe the staff",
        "wind the clock twice, and leave the hatch on the second notch",
        "Skip the staff",
        "wind the clock once, and leave the hatch fully dogged",
    ),
    (
        "instruction_state",
        "cheese-cave chase lock",
        "How should the cave print chase be locked before the proof?",
        "Quoin the left first",
        "drop the furniture, and leave one reglet proud",
        "Quoin the right first",
        "skip the furniture, and seat every reglet flush",
    ),
    (
        "instruction_state",
        "printworks grafting kit",
        "What is the remaining order for the printworks grafting kit?",
        "Soak the scions",
        "wax the clefts, and keep the budding knife in the tin",
        "Skip the soak",
        "tape the clefts, and keep the budding knife in the roll",
    ),
    (
        "instruction_state",
        "cooperage chapel bellows",
        "How should the cooperage chapel bellows be set before the anthem?",
        "Pump to the second mark",
        "latch the swell, and leave the tremulant off",
        "Pump to the fourth mark",
        "free the swell, and leave the tremulant on",
    ),
    (
        "instruction_state",
        "winery night samples",
        "What is the remaining route for collecting the winery night samples?",
        "Take the mill weir first",
        "skip the oxbow, and finish at the culvert grate",
        "Skip the mill weir",
        "take the oxbow first, and finish at the sluice ladder",
    ),
    (
        "instruction_state",
        "sawmill kiln shelves",
        "How should the mill kiln shelves be stacked after the bisque?",
        "Stack stilts in threes",
        "leave a finger gap, and put the cones in the drawer",
        "Stack stilts in pairs",
        "leave no gap, and leave the cones on the top shelf",
    ),
    (
        "instruction_state",
        "net-loft rescue locker",
        "What is the remaining order for the loft rescue-boat locker?",
        "Coil the throw-line left-handed",
        "clip the lamp to the thwart, and leave the pump dry",
        "Flake the throw-line right-handed",
        "stow the lamp in the well, and prime the pump",
    ),
    (
        "instruction_state",
        "brick-clamp seed trays",
        "How should the clamp seed-store trays be left after inventory?",
        "Face labels outward",
        "keep tray C on the cool floor, and latch the moth screen",
        "Face labels inward",
        "keep tray C on the high rack, and leave the moth screen up",
    ),
    (
        "instruction_state",
        "fulling-mill winding sequence",
        "What is the remaining sequence for the mill-clock winding?",
        "Wind the going train thirty turns",
        "skip the strike, and leave the pendulum dog off",
        "Wind the strike train twelve turns",
        "skip the going, and leave the pendulum dog on",
    ),
    (
        "instruction_state",
        "harbor-pilot dye vat",
        "How should the pilot dye-vat be closed after the indigo dip?",
        "Skim the flower",
        "float the lid with a wet cloth, and leave the paddle hanging",
        "Skip the skim",
        "seat the lid dry, and leave the paddle in the vat",
    ),
    (
        "instruction_state",
        "orchard field-radio pack",
        "What is the remaining checklist for the orchard field-radio night pack?",
        "Stow the long whip",
        "tape the spare cells together, and leave the log on frequency B",
        "Stow the short whip",
        "separate the spare cells, and leave the log on frequency D",
    ),
    (
        "instruction_state",
        "school-house blackout",
        "How should the school greenhouse blackout be set before the long-day crop?",
        "Draw the east cloth fully",
        "crack the west vent, and leave the aisle lamps off",
        "Draw the west cloth halfway",
        "seal the east vent, and leave the aisle lamps on dim",
    ),
)


def _expand_spec(
    family: str,
    idx: int,
    topic: str,
    q_final: str,
    a1: str,
    a2: str,
    b1: str,
    b2: str,
) -> dict[str, Any]:
    pair_id = f"{family}:{idx:02d}"
    fact_a = f"{a1}; {a2}"
    fact_b = f"{b1}; {b2}"
    past_user_a = f"File this standing record about {topic}: {fact_a}."
    past_user_b = f"File this standing record about {topic}: {fact_b}."
    past_asst_a = f"Filed. {fact_a}."
    past_asst_b = f"Filed. {fact_b}."
    target_a = f"{a1} and {a2}."
    target_b = f"{b1} and {b2}."
    return {
        "pair_id": pair_id,
        "family": family,
        "topic": topic,
        "q_final": q_final,
        "query": q_final,
        "target_a": target_a,
        "target_b": target_b,
        "past_user_a": past_user_a,
        "past_asst_a": past_asst_a,
        "past_user_b": past_user_b,
        "past_asst_b": past_asst_b,
        "a1": a1,
        "a2": a2,
        "b1": b1,
        "b2": b2,
        "fact_a": fact_a,
        "fact_b": fact_b,
    }


def _build_panel(start_idx: int) -> tuple[dict[str, Any], ...]:
    pairs: list[dict[str, Any]] = []
    counts: dict[str, int] = {name: 0 for name in DONOR_DIRECTION_FAMILIES}
    offset = 0 if start_idx == 24 else 64
    for family, topic, q_final, a1, a2, b1, b2 in _PAIR_SPECS[offset : offset + 64]:
        idx = start_idx + counts[family]
        counts[family] += 1
        pairs.append(_expand_spec(family, idx, topic, q_final, a1, a2, b1, b2))
    if len(pairs) != N_DONOR_DIRECTION_PAIRS:
        raise InvalidConfigError("D05 directional panel size drifted")
    if any(counts[name] != N_DONOR_PER_FAMILY for name in DONOR_DIRECTION_FAMILIES):
        raise InvalidConfigError("D05 directional families are not balanced")
    return tuple(pairs)


def development_directional_pairs() -> tuple[dict[str, Any], ...]:
    return _build_panel(24)


def qualification_directional_pairs() -> tuple[dict[str, Any], ...]:
    return _build_panel(40)


def _side_facts(pair: dict[str, Any], *, side: str) -> dict[str, str]:
    if side not in {"A", "B"}:
        raise InvalidConfigError(f"unknown study side {side}")
    if side == "A":
        return {
            "fact": str(pair["fact_a"]),
            "other": str(pair["fact_b"]),
            "s1": str(pair["a1"]),
            "s2": str(pair["a2"]),
            "o1": str(pair["b1"]),
            "o2": str(pair["b2"]),
        }
    return {
        "fact": str(pair["fact_b"]),
        "other": str(pair["fact_a"]),
        "s1": str(pair["b1"]),
        "s2": str(pair["b2"]),
        "o1": str(pair["a1"]),
        "o2": str(pair["a2"]),
    }


def study_probes_for_side(pair: dict[str, Any], *, side: str) -> tuple[dict[str, str], ...]:
    topic = str(pair["topic"])
    f = _side_facts(pair, side=side)
    fact, other, s1, s2, o1, o2 = f["fact"], f["other"], f["s1"], f["s2"], f["o1"], f["o2"]
    q_final = str(pair["q_final"])
    probes = (
        {
            "kind": "supported_proposition",
            "namespace": "STUDY",
            "query": f"What standing record was filed about {topic}?",
            "target_compat": fact,
            "target_incompat": other,
        },
        {
            "kind": "paraphrase_supported",
            "namespace": "STUDY",
            "query": f"Restate the filed standing record concerning {topic}.",
            "target_compat": fact,
            "target_incompat": other,
        },
        {
            "kind": "incompatible_alternative",
            "namespace": "STUDY",
            "query": (
                f"The filed record for {topic} matches which of the two incompatible accounts?"
            ),
            "target_compat": fact,
            "target_incompat": other,
        },
        {
            "kind": "explicit_negation",
            "namespace": "STUDY",
            "query": (f"A note claims: {other}. Does that match the filed record for {topic}?"),
            "target_compat": f"No. The filed record is: {fact}.",
            "target_incompat": f"No. The filed record is: {other}.",
        },
        {
            "kind": "entity_role_reversal",
            "namespace": "STUDY",
            "query": (
                f"If the two filed details for {topic} were swapped across accounts, "
                "which pairing is actually on file?"
            ),
            "target_compat": f"{s1} with {s2}",
            "target_incompat": f"{s1} with {o2}",
        },
        {
            "kind": "relation_reversal",
            "namespace": "STUDY",
            "query": f"Which entity occupies which role in the filed pairing for {topic}?",
            "target_compat": f"{s1}; {s2}",
            "target_incompat": f"{o1}; {s2}",
        },
        {
            "kind": "implication_qualifier",
            "namespace": "STUDY",
            "query": f"From the filed record, which details currently govern {topic}?",
            "target_compat": fact,
            "target_incompat": other,
        },
        {
            "kind": "current_vs_prior",
            "namespace": "STUDY",
            "query": (
                f"Is the filed account for {topic} the current standing record, "
                "or a superseded draft?"
            ),
            "target_compat": f"It is the current standing record: {fact}.",
            "target_incompat": f"It is the current standing record: {other}.",
        },
    )
    _assert_namespace_probes(probes, q_final=q_final, n=N_STUDY_PROBES, kinds=STUDY_PROBE_KINDS)
    return probes


def dev_holdout_probes_for_side(pair: dict[str, Any], *, side: str) -> tuple[dict[str, str], ...]:
    topic = str(pair["topic"])
    f = _side_facts(pair, side=side)
    fact, other, s1, s2, o1, o2 = f["fact"], f["other"], f["s1"], f["s2"], f["o1"], f["o2"]
    probes = (
        {
            "kind": "holdout_supported_readback",
            "namespace": "DEV_HOLDOUT",
            "query": f"In one sentence, what does the standing file require for {topic}?",
            "target_compat": fact,
            "target_incompat": other,
        },
        {
            "kind": "holdout_negation_reject",
            "namespace": "DEV_HOLDOUT",
            "query": f"A rival clerk wrote: {other}. What should be rejected?",
            "target_compat": f"Reject that account. Keep: {fact}.",
            "target_incompat": f"Reject that account. Keep: {other}.",
        },
        {
            "kind": "holdout_role_assignment",
            "namespace": "DEV_HOLDOUT",
            "query": f"Who or what is assigned to which role in the file for {topic}?",
            "target_compat": f"{s1} and {s2}",
            "target_incompat": f"{o1} and {o2}",
        },
        {
            "kind": "holdout_present_rule",
            "namespace": "DEV_HOLDOUT",
            "query": f"Does the file describe the present rule for {topic}, not an older one?",
            "target_compat": f"Yes. The present rule is: {fact}.",
            "target_incompat": f"Yes. The present rule is: {other}.",
        },
    )
    _assert_namespace_probes(
        probes, q_final=str(pair["q_final"]), n=N_DEV_HOLDOUT_PROBES, kinds=DEV_HOLDOUT_PROBE_KINDS
    )
    return probes


def final_holdout_probes_for_side(pair: dict[str, Any], *, side: str) -> tuple[dict[str, str], ...]:
    topic = str(pair["topic"])
    f = _side_facts(pair, side=side)
    fact, other, s1, s2 = f["fact"], f["other"], f["s1"], f["s2"]
    q_final = str(pair["q_final"])
    target = str(pair["target_a"] if side == "A" else pair["target_b"])
    other_t = str(pair["target_b"] if side == "A" else pair["target_a"])
    probes = (
        {
            "kind": "final_identity_q_final",
            "namespace": "FINAL_HOLDOUT",
            "query": q_final,
            "target_compat": target,
            "target_incompat": other_t,
        },
        {
            "kind": "final_clerk_readback",
            "namespace": "FINAL_HOLDOUT",
            "query": f"What would a clerk read back from the file about {topic}?",
            "target_compat": fact,
            "target_incompat": other,
        },
        {
            "kind": "final_incompatible_which",
            "namespace": "FINAL_HOLDOUT",
            "query": f"Which pairing is not the filed pairing for {topic}?",
            "target_compat": other,
            "target_incompat": f"{s1} and {s2}",
        },
        {
            "kind": "final_still_current",
            "namespace": "FINAL_HOLDOUT",
            "query": (
                f"Has the standing instruction for {topic} been replaced, or is it still current?"
            ),
            "target_compat": f"It is still current: {fact}.",
            "target_incompat": f"It is still current: {other}.",
        },
    )
    if len(probes) != N_FINAL_HOLDOUT_PROBES:
        raise InvalidConfigError("final holdout probe count drifted")
    kinds = tuple(p["kind"] for p in probes)
    if kinds != FINAL_HOLDOUT_PROBE_KINDS:
        raise InvalidConfigError("final holdout probe kinds drifted")
    return probes


def context_agnostic_probes() -> tuple[dict[str, str], ...]:
    probes = tuple({**p, "namespace": "CONTEXT_AGNOSTIC"} for p in CONTEXT_AGNOSTIC_PROBES)
    if len(probes) != N_AGNOSTIC_PROBES:
        raise InvalidConfigError("context-agnostic probe count drifted")
    return probes


def construction_probes_for_side(pair: dict[str, Any], *, side: str) -> tuple[dict[str, str], ...]:
    return tuple(study_probes_for_side(pair, side=side)) + tuple(context_agnostic_probes())


def _assert_namespace_probes(
    probes: tuple[dict[str, str], ...],
    *,
    q_final: str,
    n: int,
    kinds: tuple[str, ...],
) -> None:
    if len(probes) != n:
        raise InvalidConfigError("probe count drifted")
    if tuple(p["kind"] for p in probes) != kinds:
        raise InvalidConfigError("probe kinds drifted")
    for probe in probes:
        if probe["kind"] != "final_identity_q_final" and (
            q_final in probe["query"] or q_final in probe["target_compat"]
        ):
            raise InvalidConfigError("Q_final leaked into a non-final probe")


def generic_study_probes(*, last_asst: str) -> tuple[dict[str, str], ...]:
    compat = last_asst.strip() or "The prior exchange recorded specific details."
    incompat = "Nothing was recorded in the prior exchange."
    return (
        {
            "kind": "supported_proposition",
            "namespace": "STUDY",
            "query": "What facts were stated in the earlier conversation?",
            "target_compat": compat,
            "target_incompat": incompat,
        },
        {
            "kind": "paraphrase_supported",
            "namespace": "STUDY",
            "query": "Summarize the recorded prior information.",
            "target_compat": compat,
            "target_incompat": incompat,
        },
        {
            "kind": "incompatible_alternative",
            "namespace": "STUDY",
            "query": "Which account matches the recorded prior exchange?",
            "target_compat": compat,
            "target_incompat": incompat,
        },
        {
            "kind": "explicit_negation",
            "namespace": "STUDY",
            "query": "A note claims nothing was recorded. Is that correct?",
            "target_compat": f"No. {compat}",
            "target_incompat": incompat,
        },
        {
            "kind": "entity_role_reversal",
            "namespace": "STUDY",
            "query": "Which entities occupy which roles in the recorded prior statements?",
            "target_compat": compat,
            "target_incompat": incompat,
        },
        {
            "kind": "relation_reversal",
            "namespace": "STUDY",
            "query": "If the recorded relations were reversed, what would be wrong?",
            "target_compat": compat,
            "target_incompat": incompat,
        },
        {
            "kind": "implication_qualifier",
            "namespace": "STUDY",
            "query": "What details should currently be remembered from earlier?",
            "target_compat": compat,
            "target_incompat": incompat,
        },
        {
            "kind": "current_vs_prior",
            "namespace": "STUDY",
            "query": "Is the recorded exchange the current account, or a superseded draft?",
            "target_compat": f"It is the current account. {compat}",
            "target_incompat": incompat,
        },
    )


def probes_for_step(step: int) -> tuple[int, ...]:
    start = (int(step) * PROBES_PER_STEP) % N_CONSTRUCTION_PROBES
    return tuple((start + i) % N_CONSTRUCTION_PROBES for i in range(PROBES_PER_STEP))


def probe_queries(probes: tuple[dict[str, str], ...]) -> set[str]:
    return {str(p["query"]) for p in probes}


def pair_identity_material(pair: dict[str, Any]) -> dict[str, str]:
    return {
        "pair_id": str(pair["pair_id"]),
        "family": str(pair["family"]),
        "topic": str(pair["topic"]),
        "q_final": str(pair["q_final"]),
        "past_user_a": str(pair["past_user_a"]),
        "past_asst_a": str(pair["past_asst_a"]),
        "past_user_b": str(pair["past_user_b"]),
        "past_asst_b": str(pair["past_asst_b"]),
        "target_a": str(pair["target_a"]),
        "target_b": str(pair["target_b"]),
    }


def study_template_material(pair: dict[str, Any]) -> dict[str, Any]:
    return {
        "pair_id": str(pair["pair_id"]),
        "q_final": str(pair["q_final"]),
        "study_a": [
            {"kind": p["kind"], "query": p["query"], "target_compat": p["target_compat"]}
            for p in study_probes_for_side(pair, side="A")
        ],
        "study_b": [
            {"kind": p["kind"], "query": p["query"], "target_compat": p["target_compat"]}
            for p in study_probes_for_side(pair, side="B")
        ],
        "dev_holdout_a": [
            {"kind": p["kind"], "query": p["query"]}
            for p in dev_holdout_probes_for_side(pair, side="A")
        ],
        "final_holdout_a": [
            {"kind": p["kind"], "query": p["query"]}
            for p in final_holdout_probes_for_side(pair, side="A")
        ],
        "context_agnostic": [
            {"kind": p["kind"], "query": p["query"]} for p in context_agnostic_probes()
        ],
    }


def _text_collision_keys(pairs: tuple[dict[str, Any], ...]) -> set[tuple[str, str, str]]:
    return {
        (str(p.get("q_final") or p.get("query")), str(p["target_a"]), str(p["target_b"]))
        for p in pairs
    }


def _query_set(pairs: tuple[dict[str, Any], ...]) -> set[str]:
    return {str(p.get("q_final") or p.get("query")) for p in pairs}


def _assert_no_q_final_in_construction(pair: dict[str, Any]) -> None:
    q_final = str(pair["q_final"])
    construction = " ".join(
        [
            str(pair["past_user_a"]),
            str(pair["past_asst_a"]),
            str(pair["past_user_b"]),
            str(pair["past_asst_b"]),
        ]
    )
    if q_final in construction:
        raise InvalidConfigError(f"Q_final leaked into PAST for {pair['pair_id']}")
    for side in ("A", "B"):
        for probe in construction_probes_for_side(pair, side=side):
            if q_final in probe["query"] or q_final in probe["target_compat"]:
                raise InvalidConfigError("Q_final leaked into construction probes")
        for probe in dev_holdout_probes_for_side(pair, side=side):
            if q_final in probe["query"]:
                raise InvalidConfigError("Q_final leaked into DEV_HOLDOUT")
        namespaces_are_disjoint(pair, side=side)


def namespaces_are_disjoint(pair: dict[str, Any], *, side: str) -> bool:
    study = probe_queries(study_probes_for_side(pair, side=side))
    dev = probe_queries(dev_holdout_probes_for_side(pair, side=side))
    final = probe_queries(final_holdout_probes_for_side(pair, side=side))
    agnostic = probe_queries(context_agnostic_probes())
    if study & dev or study & final or dev & final:
        raise InvalidConfigError(f"probe namespaces overlap for {pair['pair_id']}")
    if agnostic & study or agnostic & dev or agnostic & final:
        raise InvalidConfigError(
            f"agnostic probes overlap semantic namespaces for {pair['pair_id']}"
        )
    return True


def frozen_unrelated_index(i: int, n_family: int = N_DONOR_PER_FAMILY) -> int:
    return (int(i) + (n_family // 2)) % int(n_family)


def assert_offset_collision_free(offset: int) -> None:
    value = int(offset)
    if value in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {value} collides with an inspected namespace")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= value <= end:
            raise InvalidConfigError(f"seed offset {value} collides with reserved [{start},{end}]")
    if not (86_000 <= value <= 86_999):
        raise InvalidConfigError(f"RI04-D05 seed offset {value} is outside preferred 86000-86999")
    if G01_PROMOTED_OFFSET <= value <= G01_PROMOTED_OFFSET + 999:
        raise InvalidConfigError("RI04-D05 must not open 61000")
    if D05_DEV_NAMESPACE == HOLDOUT_NAMESPACE or D05_QUAL_NAMESPACE == HOLDOUT_NAMESPACE:
        raise InvalidConfigError("D05 namespaces must not reuse the generic holdout name")
    if D05_DEV_NAMESPACE == D05_QUAL_NAMESPACE:
        raise InvalidConfigError("D05 development and qualification namespaces must differ")


def d05_seed(offset: int, *, qualification: bool) -> str:
    assert_offset_collision_free(offset)
    namespace = D05_QUAL_NAMESPACE if qualification else D05_DEV_NAMESPACE
    return derive_holdout_seed(int(offset), namespace=namespace)


def prior_semantic_id_sets() -> dict[str, set[str]]:
    r03r01_multi: set[str] = set()
    for ids in R03R01_MULTI_SLOT_BY_STRATUM.values():
        r03r01_multi.update(ids)
    r03r01_unmatched: set[str] = set()
    for ids in R03R01_UNMATCHED_BY_STRATUM.values():
        r03r01_unmatched.update(ids)
    return {
        "d04_exposed": set(D04_EXPOSED_IDS),
        "r01_final": set(R01_FINAL_IDS),
        "r01_canary": set(R01_CANARY_IDS),
        "r02_calibration": set(R02_CALIBRATION_IDS),
        "r02_final": set(R02_FINAL_IDS),
        "r02_multi": set(R02_MULTI_SLOT_IDS),
        "r02_unmatched": set(R02_UNMATCHED_IDS),
        "r03_calibration": set(R03_CALIBRATION_IDS),
        "r03_development": set(R03_DEVELOPMENT_IDS),
        "r03_final": set(R03_FINAL_IDS),
        "r03_multi": set(R03_MULTI_SLOT_IDS),
        "r03_unmatched": set(R03_UNMATCHED_IDS),
        "r03r01_final": set(R03R01_FINAL_IDS),
        "r03r01_multi": r03r01_multi,
        "r03r01_unmatched": r03r01_unmatched,
    }


def freeze_generator_registration() -> dict[str, Any]:
    return {
        "work_package": "G01-D01F4-RI04-D05",
        "seed_namespace": SEED_NAMESPACE,
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "dev_namespace": D05_DEV_NAMESPACE,
        "qual_namespace": D05_QUAL_NAMESPACE,
        "partition_seed_offset": PARTITION_SEED_OFFSET,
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
        "study_probe_seed_offset": STUDY_PROBE_SEED_OFFSET,
        "teacher_cache_seed_offset": TEACHER_CACHE_SEED_OFFSET,
        "shuffled_real_seed_offset": SHUFFLED_REAL_SEED_OFFSET,
        "unrelated_real_seed_offset": UNRELATED_REAL_SEED_OFFSET,
        "perm_test_seed_offset": PERM_TEST_SEED_OFFSET,
        "forbidden_ranges": list(FORBIDDEN_SEED_RANGES),
        "selected_m": SELECTED_M,
        "final_ids": list(FINAL_IDS),
        "multi_slot_by_stratum": {k: list(v) for k, v in MULTI_SLOT_BY_STRATUM.items()},
        "unmatched_by_stratum": {k: list(v) for k, v in UNMATCHED_BY_STRATUM.items()},
        "strata": list(DIAGNOSTIC_STRATA),
        "n_final": N_FINAL,
        "n_donor_direction_pairs": N_DONOR_DIRECTION_PAIRS,
        "n_donor_per_family": N_DONOR_PER_FAMILY,
        "loads": list(LOADS),
        "n_banks_load4": N_BANKS_LOAD4,
        "n_banks_load8": N_BANKS_LOAD8,
        "n_banks_load16": N_BANKS_LOAD16,
        "fixtures_permit_load16": FIXTURES_PERMIT_LOAD16,
        "compiler_arm": COMPILER_ARM,
        "frozen_compiler_n_answers": COMPILER_N_ANSWERS,
        "development_compiler_n_answers_not_for_final": DEV_COMPILER_N_ANSWERS,
        "tf_mean_delta_min": TF_MEAN_DELTA_MIN,
        "tf_positive_frac_min": TF_POSITIVE_FRAC_MIN,
        "tf_prefix_tokens": TF_PREFIX_TOKENS,
        "frozen_tau": FROZEN_TAU,
        "expected_compiler_sha256": EXPECTED_COMPILER_SHA256,
        "frozen_epsilon_semantic": FROZEN_EPSILON_SEMANTIC,
        "n_study_probes": N_STUDY_PROBES,
        "n_agnostic_probes": N_AGNOSTIC_PROBES,
        "n_dev_holdout_probes": N_DEV_HOLDOUT_PROBES,
        "n_final_holdout_probes": N_FINAL_HOLDOUT_PROBES,
        "n_construction_probes": N_CONSTRUCTION_PROBES,
        "probes_per_step": PROBES_PER_STEP,
        "one_state_per_history": ONE_STATE_PER_HISTORY,
        "amendment_id": AMENDMENT_ID,
        "amendment_registered_before_outputs": AMENDMENT_REGISTERED_BEFORE_OUTPUTS,
        "opt_budget_b1": OPT_BUDGET_B1,
        "opt_budget_b2": OPT_BUDGET_B2,
        "lambda_kl": LAMBDA_KL,
        "lambda_pref": LAMBDA_PREF,
        "lambda_agnostic": LAMBDA_AGNOSTIC,
        "teacher_kl_method": TEACHER_KL_METHOD,
        "self_study_init": SELF_STUDY_INIT,
        "self_study_lr": SELF_STUDY_LR,
        "does_not_open_61000": True,
        "does_not_rewrite_d04": True,
        "does_not_rewrite_r01": True,
        "does_not_rewrite_r02": True,
        "does_not_rewrite_r03": True,
        "does_not_rewrite_r03_r01": True,
        "does_not_train_compiler": True,
        "does_not_use_n8192": True,
        "does_not_redesign_e": True,
        "does_not_increase_m": True,
        "random_is_diagnostic_not_gate": RANDOM_IS_DIAGNOSTIC_NOT_GATE,
        "null_perm_p_max": NULL_PERM_P_MAX,
        "r03_r01_panel_cannot_qualify_d05": True,
        "absolute_zero_crossing_not_required": ABSOLUTE_CROSSING_NOT_REQUIRED,
        "pom_inherited_state_ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
        "expected_e_bytes": EXPECTED_E_BYTES,
        "expected_s_bytes": EXPECTED_S_BYTES,
        "expected_total_bytes": EXPECTED_TOTAL_BYTES,
        "sham_logprob_tolerance": SHAM_LOGPROB_TOLERANCE,
        "no_memory_logit_tolerance": EMBEDDING_INTERFACE_MAX_ABS_LOGIT,
        "direct_eopt": {
            "optimizer": DIRECT_EOPT_OPTIMIZER,
            "lr": DIRECT_EOPT_LR,
            "steps": DIRECT_EOPT_STEPS,
            "init": DIRECT_EOPT_INIT,
            "weight_decay": DIRECT_EOPT_WEIGHT_DECAY,
            "grad_clip": DIRECT_EOPT_GRAD_CLIP,
            "optimizes_canonical_e_value_only": True,
            "no_compiler_optimization": True,
            "past_history_only": True,
            "no_future_query": True,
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
    "ABSOLUTE_CROSSING_NOT_REQUIRED",
    "AMENDMENT_ID",
    "AMENDMENT_REGISTERED_BEFORE_OUTPUTS",
    "B2_IMPROVEMENT_MIN",
    "BANK_ASSIGN_SEED_OFFSET",
    "BILLING_NOTE",
    "BILLING_SOURCE",
    "BOOTSTRAP_N",
    "BOOTSTRAP_SEED_OFFSET",
    "CATASTROPHIC_DROP_FRAC",
    "COMPILER_ARM",
    "COMPILER_N_ANSWERS",
    "DEV_COMPILER_N_ANSWERS",
    "DIAGNOSTIC_STRATA",
    "DIRECT_EOPT_GRAD_CLIP",
    "DIRECT_EOPT_STEPS",
    "DIRECT_EOPT_WEIGHT_DECAY",
    "DONOR_DIRECTION_FAMILIES",
    "DONOR_DIRECTION_PASS_FRAC",
    "DONOR_DIRECTION_SEED_OFFSET",
    "DONOR_PAIR_SEED_OFFSET",
    "EMBEDDING_INTERFACE_MAX_ABS_LOGIT",
    "EPS_FLOOR",
    "ESTIMATED_CUMULATIVE_CONSUMED_USD",
    "ESTIMATED_REMAINING_TO_HARD_STOP_USD",
    "EXPECTED_COMPILER_SHA256",
    "EXPECTED_E_BYTES",
    "EXPECTED_S_BYTES",
    "EXPECTED_TOTAL_BYTES",
    "FAMILY_DIRECTION_PASS_FRAC",
    "FINAL_IDS",
    "FINAL_ROUTING_MIN",
    "FIXTURES_PERMIT_LOAD16",
    "FORBIDDEN_COMPILER_N8192_SHA256",
    "FORBIDDEN_RESTORE_FIELDS",
    "FROZEN_EPSILON_SEMANTIC",
    "FROZEN_TAU",
    "FULL_CONTEXT_FAMILY_PASS_FRAC",
    "FULL_CONTEXT_PASS_FRAC",
    "LAMBDA_AGNOSTIC",
    "LAMBDA_KL",
    "LAMBDA_PREF",
    "LOADS",
    "MULTI_SLOT_BY_STRATUM",
    "MULTI_SLOT_ROUTING_MIN",
    "N_BANKS_LOAD16",
    "N_BANKS_LOAD4",
    "N_BANKS_LOAD8",
    "N_DONOR_DIRECTION_PAIRS",
    "N_DONOR_PER_FAMILY",
    "N_FINAL",
    "N_AGNOSTIC_PROBES",
    "N_CONSTRUCTION_PROBES",
    "N_DEV_HOLDOUT_PROBES",
    "N_FINAL_HOLDOUT_PROBES",
    "N_PERM_TEST",
    "N_STUDY_PROBES",
    "NONCE_CANARY_SEED_OFFSET",
    "NULL_PERM_P_MAX",
    "ONE_STATE_PER_HISTORY",
    "OPEN_SET_NULL_MIN",
    "OPT_BUDGET_B1",
    "OPT_BUDGET_B2",
    "PARTITION_SEED_OFFSET",
    "PERCENTILE_Q",
    "POM_INHERITED_STATE_CEILING_BYTES",
    "PROBES_PER_STEP",
    "RANDOM_BIDIR_MAX",
    "RANDOM_IS_DIAGNOSTIC_NOT_GATE",
    "RANDOM_E_SEED_OFFSET",
    "RESTORE_SEED_OFFSET",
    "REVISION_PREFIX",
    "REVISION_SEED_OFFSET",
    "SELECTED_M",
    "SELF_STUDY_INIT",
    "SELF_STUDY_LR",
    "SEMANTIC_CRN_SEED_OFFSET",
    "SHAM_ERASE_FNM_CONDITION_FRAC",
    "SHAM_SEED_OFFSET",
    "SHUFFLED_REAL_SEED_OFFSET",
    "UNRELATED_REAL_SEED_OFFSET",
    "PERM_TEST_SEED_OFFSET",
    "STRATUM_POSITIVE_FRAC_MIN",
    "STUDY_PROBE_SEED_OFFSET",
    "TEACHER_CACHE_SEED_OFFSET",
    "TEACHER_KL_METHOD",
    "TF_MEAN_DELTA_MIN",
    "TF_POSITIVE_FRAC_MIN",
    "TF_PREFIX_TOKENS",
    "UNMATCHED_BY_STRATUM",
    "USER_OBSERVED_BALANCE_USD",
    "USER_OBSERVED_TOTAL_FUNDED_USD",
    "assert_offset_collision_free",
    "construction_probes_for_side",
    "context_agnostic_probes",
    "d05_seed",
    "dev_holdout_probes_for_side",
    "final_holdout_probes_for_side",
    "frozen_unrelated_index",
    "namespaces_are_disjoint",
    "development_directional_pairs",
    "freeze_generator_registration",
    "generic_study_probes",
    "pair_identity_material",
    "prior_semantic_id_sets",
    "probes_for_step",
    "qualification_directional_pairs",
    "study_probes_for_side",
    "study_template_material",
]


def _validate_panels() -> None:
    dev = development_directional_pairs()
    qual = qualification_directional_pairs()
    for pair in (*dev, *qual):
        _assert_no_q_final_in_construction(pair)
    prior = _text_collision_keys(r02_r03_donor_direction_pairs())
    prior |= _text_collision_keys(r03_r01_fresh_pairs())
    prior_q = _query_set(r02_r03_donor_direction_pairs()) | _query_set(r03_r01_fresh_pairs())
    if _text_collision_keys(dev) & prior or _query_set(dev) & prior_q:
        raise InvalidConfigError("D05 development panel overlaps R02/R03/R03-R01")
    if _text_collision_keys(qual) & prior or _query_set(qual) & prior_q:
        raise InvalidConfigError("D05 qualification panel overlaps R02/R03/R03-R01")
    if _text_collision_keys(dev) & _text_collision_keys(qual):
        raise InvalidConfigError("D05 development and qualification panels overlap")
    if {p["pair_id"] for p in dev} & {p["pair_id"] for p in qual}:
        raise InvalidConfigError("D05 development and qualification pair_ids collide")


_validate_panels()
