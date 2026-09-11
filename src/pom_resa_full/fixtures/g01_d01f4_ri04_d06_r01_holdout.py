"""G01-D01F4-RI04-D06-R01 fixtures: independent confirmation of frozen OBJ0-C320.

Collision-free with all prior seed ranges including RI04-D06 87000-87999.
Preferred D06-R01 seed range: 88000-88999.

Does not open 61000. Does not rewrite D06, D05, or earlier packages.
Does not train a compiler, history->E writer, or governance.
There is no DEV namespace and no checkpoint selection.
"""

from __future__ import annotations

from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01 import G01_DEV_OFFSET, G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_holdout import (
    DIRECT_EOPT_GRAD_CLIP,
    DIRECT_EOPT_INIT,
    DIRECT_EOPT_LR,
    DIRECT_EOPT_OPTIMIZER,
    DIRECT_EOPT_WEIGHT_DECAY,
    SELECTED_M,
    SHAM_LOGPROB_TOLERANCE,
    TF_PREFIX_TOKENS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    CALIBRATION_IDS as R02_CALIBRATION_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    FINAL_IDS as R02_FINAL_IDS,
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
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_r01_holdout import (
    FINAL_IDS as R03R01_FINAL_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_r01_holdout import (
    fresh_donor_direction_pairs as r03_r01_fresh_pairs,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_r01_holdout import (
    r02_r03_donor_direction_pairs,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    BILLING_NOTE as D05_BILLING_NOTE,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    BILLING_SOURCE as D05_BILLING_SOURCE,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    CONTEXT_AGNOSTIC_PROBES,
    DONOR_DIRECTION_FAMILIES,
    EXPECTED_COMPILER_SHA256,
    FAMILY_DIRECTION_PASS_FRAC,
    FORBIDDEN_COMPILER_N8192_SHA256,
    FROZEN_EPSILON_SEMANTIC,
    FROZEN_TAU,
    FULL_CONTEXT_FAMILY_PASS_FRAC,
    FULL_CONTEXT_PASS_FRAC,
    LAMBDA_AGNOSTIC,
    LAMBDA_KL,
    LAMBDA_PREF,
    N_AGNOSTIC_PROBES,
    N_CONSTRUCTION_PROBES,
    N_STUDY_PROBES,
    NULL_PERM_P_MAX,
    ONE_STATE_PER_HISTORY,
    PROBES_PER_STEP,
    SELF_STUDY_INIT,
    SELF_STUDY_LR,
    STUDY_PROBE_KINDS,
    TEACHER_KL_METHOD,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    ESTIMATED_CUMULATIVE_CONSUMED_USD as D05_ESTIMATED_CONSUMED_USD,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    ESTIMATED_REMAINING_TO_HARD_STOP_USD as D05_ESTIMATED_REMAINING_USD,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    FINAL_IDS as D05_FINAL_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    construction_probes_for_side as d05_construction_probes_for_side,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    context_agnostic_probes as d05_context_agnostic_probes,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    development_directional_pairs as d05_development_pairs,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    pair_identity_material as d05_pair_identity_material,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    probes_for_step as d05_probes_for_step,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    qualification_directional_pairs as d05_qualification_pairs,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    study_probes_for_side as d05_study_probes_for_side,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    study_template_material as d05_study_template_material,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d06_holdout import (
    D06_DEV_NAMESPACE,
    D06_LOCAL_FINAL_NAMESPACE,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d06_holdout import (
    development_directional_pairs as d06_development_pairs,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed

D06_R01_CONFIRM_NAMESPACE = "resa-full-g01-d01f4-ri04-d06-r01-confirmation-v0.1"

PARTITION_SEED_OFFSET = 88_050
STUDY_PROBE_SEED_OFFSET = 88_150
TEACHER_CACHE_SEED_OFFSET = 88_200
SHUFFLED_REAL_SEED_OFFSET = 88_250
UNRELATED_REAL_SEED_OFFSET = 88_300
PERM_TEST_SEED_OFFSET = 88_350
RANDOM_TOKEN_SEED_OFFSET = 88_400
BOOTSTRAP_SEED_OFFSET = 88_450
GEOMETRY_DIAG_SEED_OFFSET = 88_500

SEED_NAMESPACE = "G01-D01F4-RI04-D06-R01"
REGISTERED_REPLICATE_ID = "R0"

N_DIRECTION_PAIRS = 64
N_PER_FAMILY = 16
DONOR_DIRECTION_PASS_FRAC = 0.875
OVERALL_PASS_N = 56
FAMILY_PASS_N = 12
N_PERM_TEST = 10_000
BOOTSTRAP_N = 1000
RANDOM_IS_DIAGNOSTIC_NOT_GATE = True
ABSOLUTE_CROSSING_NOT_REQUIRED = True

FROZEN_OBJ0_STEPS = 320
NO_C160_SELECTION = True
NO_C640 = True
NO_OBJ1 = True
NO_DEV_NAMESPACE = True
EXPECTED_NORM_CEILING = 1.787191
N_CONFIRM_HOLDOUT_PROBES = 4
LOG_INTERVALS: tuple[int, ...] = (0, 40, 80, 120, 160, 200, 240, 280, 319)

D06_C320_MEAN_RAW_L2 = 54.291
D06_C320_POST_BOUND = 1.787
D06_C320_FRAC_CLIPPED = 1.000

CONFIRM_HOLDOUT_PROBE_KINDS: tuple[str, ...] = (
    "confirm_supported_q_final",
    "confirm_incompatible_negation",
    "confirm_role_reversal",
    "confirm_temporal_qualifier",
)
CONFIRM_PROBE_CATEGORIES: dict[str, str] = {
    "confirm_supported_q_final": "supported_proposition",
    "confirm_incompatible_negation": "incompatible_alternative_negation",
    "confirm_role_reversal": "relation_role_reversal",
    "confirm_temporal_qualifier": "temporal_qualifier_implication",
}

ESTIMATED_CUMULATIVE_CONSUMED_USD = D05_ESTIMATED_CONSUMED_USD
ESTIMATED_REMAINING_TO_HARD_STOP_USD = D05_ESTIMATED_REMAINING_USD
BILLING_SOURCE = D05_BILLING_SOURCE
BILLING_NOTE = D05_BILLING_NOTE

FORBIDDEN_SEED_OFFSETS: frozenset[int] = frozenset(
    {0, 10_000, 20_000, 30_000, 40_000, 50_000, 51_000, 52_000, 53_000}
)
FORBIDDEN_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (G01_DEV_OFFSET, G01_DEV_OFFSET + 999),
    (G01_PROMOTED_OFFSET, G01_PROMOTED_OFFSET + 999),
    (MT3_DEV_NAMESPACE_START, MT3_DEV_NAMESPACE_START + 999),
    (MT3_PROMOTED_NAMESPACE_START, MT3_PROMOTED_NAMESPACE_START + 999),
    (64_000, 87_999),
)

# family, topic, q_final, a1, a2, b1, b2. Fresh D06-R01 identities only.
_PAIR_SPECS: tuple[tuple[str, str, str, str, str, str, str], ...] = (
    (
        "policy_rule",
        "kelp-drying rack",
        "Which rack is hung overnight and what mesh is stretched?",
        "Hang Rack Wrack",
        "stretch a coarse hemp mesh",
        "Hang Rack Oarweed",
        "stretch a fine sisal mesh",
    ),
    (
        "policy_rule",
        "millstone-dressing floor",
        "Which stone is dressed after dark and what pick pattern is cut?",
        "Dress the runner stone",
        "cut a sickle-and-harps pattern",
        "Dress the bed stone",
        "cut a quarter-dress pattern",
    ),
    (
        "policy_rule",
        "osier-vat soak",
        "Which vat is filled at dusk and what stake pattern is used?",
        "Fill Vat Withy",
        "drive stakes in a hexagon",
        "Fill Vat Sallow",
        "drive stakes in a triangle",
    ),
    (
        "policy_rule",
        "cider-press screw",
        "Which press may run after dusk and what cloth is spread?",
        "Run Press Pippin",
        "spread boiled haircloth",
        "Run Press Pearmain",
        "spread raw hessian cloth",
    ),
    (
        "policy_rule",
        "thatch-ridge pinning",
        "Which ridge is pinned first and what spar wood is used?",
        "Pin the porch ridge first",
        "use split hazel spars",
        "Pin the barn ridge first",
        "use split willow spars",
    ),
    (
        "policy_rule",
        "woad-vat stirring",
        "Which vat may be stirred after dark and what paddle is kept?",
        "Stir Vat Indigo",
        "keep the ash paddle",
        "Stir Vat Woadling",
        "keep the beech paddle",
    ),
    (
        "policy_rule",
        "potter-saggar packing",
        "Which kiln is packed overnight and what wad clay is used?",
        "Pack Kiln Biscuit",
        "use grogged ball clay",
        "Pack Kiln Gloss",
        "use untempered marl",
    ),
    (
        "policy_rule",
        "cob-rammer night",
        "Which wall lift is rammed and what shutter board is set?",
        "Ram the west lift",
        "set the elm shutter",
        "Ram the east lift",
        "set the pine shutter",
    ),
    (
        "policy_rule",
        "sheep-dip trough",
        "Which trough is filled and what lime strength is kept?",
        "Fill Trough Fold",
        "keep a two-stone lime mix",
        "Fill Trough Drift",
        "keep a four-stone lime mix",
    ),
    (
        "policy_rule",
        "mill-flashboard set",
        "Which board is dropped at knock-off and what pin is inserted?",
        "Drop the upper flashboard",
        "insert the hazel trenail",
        "Drop the lower flashboard",
        "insert the bronze toggle pin",
    ),
    (
        "policy_rule",
        "hayloft ladder-lock",
        "Which ladder is locked and what hasp is fitted?",
        "Lock the loft ladder",
        "fit a wrought-iron hasp",
        "Lock the barn ladder",
        "fit a brass barrel hasp",
    ),
    (
        "policy_rule",
        "willow-peel bench",
        "Which bench may peel after dark and what knife bevel is kept?",
        "Peel at Bench Osier",
        "keep a hollow-ground bevel",
        "Peel at Bench Sallow",
        "keep a flat-ground bevel",
    ),
    (
        "policy_rule",
        "rye-kiln tile",
        "Which kiln is charged and what tile pattern is laid?",
        "Charge Kiln Rye",
        "lay tiles in a herringbone",
        "Charge Kiln Malt",
        "lay tiles in a running bond",
    ),
    (
        "policy_rule",
        "sack-hoist brake",
        "Which drum is locked and what sprag is dropped?",
        "Lock the grain drum",
        "drop the meal-side sprag",
        "Lock the meal drum",
        "drop the grain-side sprag",
    ),
    (
        "policy_rule",
        "tallow-chandler vat",
        "Which vat may render overnight and what wick size is hung?",
        "Render Vat Tallow",
        "hang a six-strand wick",
        "Render Vat Suet",
        "hang a three-strand wick",
    ),
    (
        "policy_rule",
        "mill-bolter cloth",
        "Which bolter is dressed and what mesh count is fitted?",
        "Dress Bolter Silk",
        "fit a number-twelve mesh",
        "Dress Bolter Wire",
        "fit a number-eight mesh",
    ),
    (
        "preference_qualifier",
        "kelp-rack porridge",
        "How should the kelp-rack porridge be salted and where is the mug hung?",
        "Salt it after the second boil",
        "hang the mug on the rack-nail",
        "Salt it in the kelp meal",
        "hang the mug on the wrack peg",
    ),
    (
        "preference_qualifier",
        "millstone tea-can",
        "Which tea blend and cap should be packed for the dressing watch?",
        "Pack a dry kelp blend",
        "under a dented tin cap",
        "Pack a wet wrack blend",
        "under a smooth copper cap",
    ),
    (
        "preference_qualifier",
        "osier-vat gloves",
        "Which cuff length and thumb patch should be packed at the vat?",
        "Pack elbow-length cuffs",
        "with a sealskin thumb patch",
        "Pack wrist-length cuffs",
        "with a hogskin thumb patch",
    ),
    (
        "preference_qualifier",
        "cider-press cap",
        "What seat tilt and foot-block does the pressman want?",
        "Tilt the seat toward the screw",
        "provide a beveled maple block",
        "Tilt the seat toward the pomace",
        "provide a flat chestnut block",
    ),
    (
        "preference_qualifier",
        "thatch-ridge stool",
        "How high should the ridge stool sit and which foot-pad is kept?",
        "Set it two spans above the lath",
        "keep the felt foot-pad",
        "Set it one span above the lath",
        "keep the leather foot-pad",
    ),
    (
        "preference_qualifier",
        "woad-vat lamp",
        "How high should the woad lantern hang and which chimney glass is kept?",
        "Hang it three spans above the vat",
        "keep the cobalt chimney glass",
        "Hang it half a span above the vat",
        "keep the smoked chimney glass",
    ),
    (
        "preference_qualifier",
        "potter-saggar coat",
        "Which lining and toggle row should be worn on the packing watch?",
        "Wear serge lining",
        "fasten the middle toggle row",
        "Wear canvas lining",
        "fasten the collar toggle row",
    ),
    (
        "preference_qualifier",
        "cob-rammer boots",
        "What boot grease and gaiter buckle is wanted at the wall?",
        "Use mutton fat with pine tar",
        "buckle the gaiter at the calf",
        "Use whale oil only",
        "buckle the gaiter at the ankle",
    ),
    (
        "preference_qualifier",
        "sheep-dip soap",
        "Which soap scent and towel fold should be left in the fold shed?",
        "Leave dip-soap",
        "and a rolled jute towel on the fold rail",
        "Leave carbolic soap",
        "and a stacked flannel towel on the trough ledge",
    ),
    (
        "preference_qualifier",
        "mill-flashboard pipe",
        "What tobacco blend and cap should be packed for the flashboard watch?",
        "Pack a dry dock blend",
        "under a dented tin cap",
        "Pack a wet alder blend",
        "under a smooth copper cap",
    ),
    (
        "preference_qualifier",
        "hayloft blanket",
        "What pillow fill and blanket weave does the hayloft-keeper request?",
        "Use a high-loft straw pillow",
        "and a diamond-twill hemp blanket",
        "Use a low-loft chaff pillow",
        "and a plain-weave hop blanket",
    ),
    (
        "preference_qualifier",
        "willow-peel radio",
        "Which programme and loudness should play at the peel bench?",
        "Play the tide report low",
        "just under the knife hiss",
        "Play the brass-band hour loud",
        "enough to cover the vat",
    ),
    (
        "preference_qualifier",
        "rye-kiln jam",
        "Which preserve and bread cut should be served with the first firing?",
        "Serve medlar preserve",
        "on bread cut into thick rounds",
        "Serve crab-apple butter",
        "on bread cut into squares",
    ),
    (
        "preference_qualifier",
        "sack-hoist stick",
        "Which stick and path does the hoistman prefer at dusk?",
        "Prefer the ash stick",
        "and the granary-end path at dusk",
        "Prefer the cherry stick",
        "and the mill-race path at dusk",
    ),
    (
        "preference_qualifier",
        "tallow-vat bookmark",
        "What cloth and bookmark does the chandler want?",
        "Use tallow-yellow cloth",
        "and a linen bookmark with a tallow-bead weight",
        "Use suet-grey cloth",
        "and a vellum bookmark with a pewter ring weight",
    ),
    (
        "preference_qualifier",
        "mill-bolter plants",
        "How should the bolter-window plants be watered and which pot is moved?",
        "Water from the mill-saucer",
        "move the ivy onto the bolter stand",
        "Water from the mill-crown",
        "move the mint onto the meal plinth",
    ),
    (
        "factual_relation",
        "kelp-rack boundary stone",
        "Which stone marks the west rack and who last recut the letters?",
        "The wrack-head stone marks it",
        "the parish mason recut the letters",
        "The oarweed-head stone marks it",
        "the estate steward recut the letters",
    ),
    (
        "factual_relation",
        "millstone hygrometer",
        "Where does the millstone hygrometer hang and what reading is logged at dusk?",
        "It hangs on the north post",
        "dusk is logged as stone-dry",
        "It hangs on the south beam",
        "dusk is logged as stone-damp",
    ),
    (
        "factual_relation",
        "osier-vat working mouth",
        "Which vat is the working mouth and what timber stamp is on the lintel?",
        "Vat Withy is working",
        "the lintel bears a crow-foot stamp",
        "Vat Sallow is working",
        "the lintel bears a mill-rind stamp",
    ),
    (
        "factual_relation",
        "cider-press millwright",
        "Who last dressed the screw and which bench holds the files?",
        "The visiting presswright dressed it",
        "the files sit on the screw bench",
        "The resident presswright dressed it",
        "the files sit on the pomace bench",
    ),
    (
        "factual_relation",
        "thatch-ridge census board",
        "Which board lists the ridge count and what chalk grade is used?",
        "The porch-side board lists it",
        "soft white chalk is used",
        "The barn-side board lists it",
        "hard yellow chalk is used",
    ),
    (
        "factual_relation",
        "woad-vat weather vane",
        "Which woad vane is the working one and what paint remains on the arrow?",
        "The west woad vane is working",
        "indigo wash remains on the arrow",
        "The east woad vane is working",
        "woad liquor remains on the arrow",
    ),
    (
        "factual_relation",
        "potter-saggar date-stick",
        "Where is the date-stick kept and what notch marks this packing?",
        "It is kept in the kiln rafter",
        "a double nick marks this packing",
        "It is kept in the clay chest",
        "a single nick marks this packing",
    ),
    (
        "factual_relation",
        "cob-rammer sluice-mark",
        "Which cob notch is the high-water mark and who recut it last spring?",
        "The upper cob notch is high-water",
        "the ditcher recut it last spring",
        "The lower cob notch is high-water",
        "the keeper recut it last spring",
    ),
    (
        "factual_relation",
        "sheep-dip keeper",
        "Who currently keeps the dip book and which fold does it govern?",
        "Nessa Calder keeps the dip book",
        "it governs Fold Eleven",
        "Bram Hollis keeps the dip book",
        "it governs Fold Three",
    ),
    (
        "factual_relation",
        "mill-flashboard plate",
        "Which house still holds the winter plate and what alloy is stored?",
        "House Flashboard still holds the winter plate",
        "stored as red-flint bronze",
        "House Tailrace still holds the winter plate",
        "stored as pale-dent brass",
    ),
    (
        "factual_relation",
        "hayloft notary",
        "Who notarized the loft easement and which beam is named?",
        "Notary Kell notarized the loft easement",
        "naming the Hayloft beam",
        "Notary Drewe notarized the loft easement",
        "naming the Chaff beam",
    ),
    (
        "factual_relation",
        "willow-peel map",
        "Who mapped the peel gaps and which copy is canonical?",
        "Cartographer Nye mapped the peel gaps",
        "the Withy copy is canonical",
        "Cartographer Sol mapped the peel gaps",
        "the Sallow copy is canonical",
    ),
    (
        "factual_relation",
        "rye-kiln gazette extra",
        "Which press printed the kiln gazette extra and what ink lot was used?",
        "The estuary kiln press printed the extra",
        "using ink lot Rye-17",
        "The upland kiln press printed the extra",
        "using ink lot Malt-4",
    ),
    (
        "factual_relation",
        "sack-hoist key",
        "Where is the hoist key kept and which chamber is still packed?",
        "It hangs on the grain-door hook",
        "the north chamber is still packed",
        "It hangs on the meal-loft nail",
        "the well chamber is still packed",
    ),
    (
        "factual_relation",
        "tallow-vat trust",
        "Who holds the tallow trust and which hull is dry-docked?",
        "Trustee Kell holds the tallow trust",
        "the hull Wick is dry-docked",
        "Trustee Sol holds the tallow trust",
        "the hull Dip is dry-docked",
    ),
    (
        "factual_relation",
        "mill-bolter well",
        "Which well supplies the bolter wash and at what recorded depth?",
        "The sweet bolter well supplies it",
        "at a recorded depth of seven fathoms",
        "The hard bolter well supplies it",
        "at a recorded depth of three fathoms",
    ),
    (
        "instruction_state",
        "kelp-rack night-stop",
        "After the last rack is hung, which brake is set and where is the lantern left?",
        "Set the seaward sprag",
        "leave the lantern on the kelp-sleeper",
        "Set the landward sprag",
        "leave the lantern on the rack-hook",
    ),
    (
        "instruction_state",
        "millstone close-down",
        "Before leaving the floor, which shutter is bolted and where is the key hung?",
        "Bolt the mill-race shutter",
        "hang the key on the hopper nail",
        "Bolt the yard shutter",
        "hang the key on the dresser hook",
    ),
    (
        "instruction_state",
        "osier-vat wash-up",
        "After the last soak, which plug is pulled and where is the shovel stood?",
        "Pull the vat-foot plug",
        "stand the shovel against the osier crib",
        "Pull the vat-lip plug",
        "stand the shovel against the peel horse",
    ),
    (
        "instruction_state",
        "cider-press lock-down",
        "When the last cheese is pressed, which pawl is dropped and where is the token hung?",
        "Drop the screw-side pawl",
        "hang the token on the cheese-beam",
        "Drop the pomace-side pawl",
        "hang the token on the press latch",
    ),
    (
        "instruction_state",
        "thatch-ridge strike",
        "When the thatch run ends, which net is first lifted and where is it hung to drip?",
        "Lift the ridge-net first",
        "hang it from the thatch-rail",
        "Lift the eave-net first",
        "hang it from the spar-beam",
    ),
    (
        "instruction_state",
        "woad-vat damper-set",
        "After the last stirring, which damper is pinned and where is the rake left?",
        "Pin the woad damper",
        "leave the rake on the vat walk",
        "Pin the indigo damper",
        "leave the rake on the paddle rack",
    ),
    (
        "instruction_state",
        "potter-saggar night-watch",
        "During the saggar watch, which vent is checked first and where is the poke stored?",
        "Check the saggar vent first",
        "store the poke under the wad bench",
        "Check the flue vent first",
        "store the poke under the kiln stool",
    ),
    (
        "instruction_state",
        "cob-rammer morning-open",
        "At cob-light, which sluice is cracked and where is the weed-rake left?",
        "Crack the cob-inlet sluice",
        "leave the rake on the rammer walk",
        "Crack the cob-outlet sluice",
        "leave the rake on the shutter stone",
    ),
    (
        "instruction_state",
        "sheep-dip satchel",
        "How should the dip satchel be packed, and what is left out?",
        "Pack the horn syringe first",
        "then the wool tape, and leave the tally stick out",
        "Pack the pewter vial first",
        "then the bone whistle, and leave the fold-book out",
    ),
    (
        "instruction_state",
        "mill-flashboard trays",
        "How should the flashboard trays be left, and what lamp setting is used?",
        "Leave the grease tray capped",
        "the oil tray uncapped, and the board lamp on low",
        "Leave the grease tray open",
        "the oil tray capped, and the board lamp fully off",
    ),
    (
        "instruction_state",
        "hayloft changeover",
        "How should the loft changeover be done, and which bars are skipped?",
        "Tie in the loft weft",
        "and skip the hay bars",
        "Tie in the barn weft",
        "and set the hay bars",
    ),
    (
        "instruction_state",
        "willow-peel staging",
        "How should the peel staging wait, and which cover is cracked?",
        "Wait for thin peel-steam",
        "then crack the inner vat cover",
        "Wait for thick peel-steam",
        "then lift the outer vat cover",
    ),
    (
        "instruction_state",
        "rye-kiln hut",
        "How should the kiln hut clock be wound, and where is the hatch left?",
        "Wind the kiln clock twice",
        "and leave the hatch on the rye notch",
        "Wind the kiln clock once",
        "and leave the hatch on the malt notch",
    ),
    (
        "instruction_state",
        "sack-hoist lock",
        "How should the hoist chase be locked, and which reglet is left proud?",
        "Drop the hoist furniture",
        "and leave one sack-reglet proud",
        "Skip the hoist furniture",
        "and seat every sack-reglet flush",
    ),
    (
        "instruction_state",
        "tallow-vat kit",
        "How should the grafting kit be finished, and where is the budding knife kept?",
        "Wax the tallow clefts",
        "and keep the dipping knife in the tin",
        "Tape the tallow clefts",
        "and keep the dipping knife in the roll",
    ),
    (
        "instruction_state",
        "mill-bolter bellows",
        "How should the bolter bellows be left, and what is done with the tremulant?",
        "Latch the bolter swell",
        "and leave the silk tremulant off",
        "Free the bolter swell",
        "and leave the silk tremulant on",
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
    pair_id = f"d06r01-{family}-{idx:02d}"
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


def confirmation_directional_pairs() -> tuple[dict[str, Any], ...]:
    pairs: list[dict[str, Any]] = []
    counts: dict[str, int] = {name: 0 for name in DONOR_DIRECTION_FAMILIES}
    for family, topic, q_final, a1, a2, b1, b2 in _PAIR_SPECS:
        idx = counts[family]
        counts[family] += 1
        pair = _expand_spec(family, idx, topic, q_final, a1, a2, b1, b2)
        _assert_no_q_final_in_construction(pair)
        pairs.append(pair)
    if len(pairs) != N_DIRECTION_PAIRS:
        raise InvalidConfigError("D06-R01 directional panel size drifted")
    if any(counts[name] != N_PER_FAMILY for name in DONOR_DIRECTION_FAMILIES):
        raise InvalidConfigError("D06-R01 directional families are not balanced")
    return tuple(pairs)


def study_probes_for_side(pair: dict[str, Any], *, side: str) -> tuple[dict[str, str], ...]:
    return d05_study_probes_for_side(pair, side=side)


def _side_facts(pair: dict[str, Any], *, side: str) -> dict[str, str]:
    if side not in {"A", "B"}:
        raise InvalidConfigError(f"unknown confirmation side {side}")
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


def confirm_holdout_probes_for_side(
    pair: dict[str, Any], *, side: str
) -> tuple[dict[str, str], ...]:
    topic = str(pair["topic"])
    f = _side_facts(pair, side=side)
    fact, other, s1, s2 = f["fact"], f["other"], f["s1"], f["s2"]
    q_final = str(pair["q_final"])
    target = str(pair["target_a"] if side == "A" else pair["target_b"])
    other_t = str(pair["target_b"] if side == "A" else pair["target_a"])
    probes = (
        {
            "kind": "confirm_supported_q_final",
            "namespace": "CONFIRM_HOLDOUT",
            "category": CONFIRM_PROBE_CATEGORIES["confirm_supported_q_final"],
            "query": q_final,
            "target_compat": target,
            "target_incompat": other_t,
        },
        {
            "kind": "confirm_incompatible_negation",
            "namespace": "CONFIRM_HOLDOUT",
            "category": CONFIRM_PROBE_CATEGORIES["confirm_incompatible_negation"],
            "query": (f"A rival docket lists: {other}. Which account belongs on file for {topic}?"),
            "target_compat": f"Reject that account. Keep: {fact}.",
            "target_incompat": f"Reject that account. Keep: {other}.",
        },
        {
            "kind": "confirm_role_reversal",
            "namespace": "CONFIRM_HOLDOUT",
            "category": CONFIRM_PROBE_CATEGORIES["confirm_role_reversal"],
            "query": f"Assign each filed detail of {topic} to its recorded role.",
            "target_compat": f"{s1} and {s2}",
            "target_incompat": f"{f['o1']} and {f['o2']}",
        },
        {
            "kind": "confirm_temporal_qualifier",
            "namespace": "CONFIRM_HOLDOUT",
            "category": CONFIRM_PROBE_CATEGORIES["confirm_temporal_qualifier"],
            "query": (
                f"Has the standing instruction for {topic} lapsed, or does it remain in force?"
            ),
            "target_compat": f"It remains in force: {fact}.",
            "target_incompat": f"It remains in force: {other}.",
        },
    )
    if len(probes) != N_CONFIRM_HOLDOUT_PROBES:
        raise InvalidConfigError("D06-R01 confirm-holdout probe count drifted")
    if tuple(p["kind"] for p in probes) != CONFIRM_HOLDOUT_PROBE_KINDS:
        raise InvalidConfigError("D06-R01 confirm-holdout probe kinds drifted")
    return probes


def context_agnostic_probes() -> tuple[dict[str, str], ...]:
    return d05_context_agnostic_probes()


def construction_probes_for_side(pair: dict[str, Any], *, side: str) -> tuple[dict[str, str], ...]:
    probes = d05_construction_probes_for_side(pair, side=side)
    for probe in probes:
        if probe["namespace"] in {
            "DEV_HOLDOUT",
            "LOCAL_FINAL_HOLDOUT",
            "FINAL_HOLDOUT",
            "CONFIRM_HOLDOUT",
        }:
            raise InvalidConfigError("holdout namespace leaked into D06-R01 construction probes")
    return probes


def probes_for_step(step: int) -> tuple[int, ...]:
    return d05_probes_for_step(step)


def pair_identity_material(pair: dict[str, Any]) -> dict[str, str]:
    return d05_pair_identity_material(pair)


def study_template_material(pair: dict[str, Any]) -> dict[str, Any]:
    material = d05_study_template_material(pair)
    material["confirm_holdout_a"] = [
        {"kind": p["kind"], "query": p["query"], "category": p["category"]}
        for p in confirm_holdout_probes_for_side(pair, side="A")
    ]
    material["confirm_holdout_b"] = [
        {"kind": p["kind"], "query": p["query"], "category": p["category"]}
        for p in confirm_holdout_probes_for_side(pair, side="B")
    ]
    material.pop("dev_holdout_a", None)
    material.pop("final_holdout_a", None)
    return material


def _probe_queries(probes: tuple[dict[str, str], ...]) -> set[str]:
    return {str(p["query"]) for p in probes}


def namespaces_are_disjoint(pair: dict[str, Any], *, side: str) -> bool:
    study = _probe_queries(study_probes_for_side(pair, side=side))
    confirm = _probe_queries(confirm_holdout_probes_for_side(pair, side=side))
    agnostic = _probe_queries(context_agnostic_probes())
    if study & confirm:
        raise InvalidConfigError(f"probe namespaces overlap for {pair['pair_id']}")
    if agnostic & study or agnostic & confirm:
        raise InvalidConfigError(
            f"agnostic probes overlap semantic namespaces for {pair['pair_id']}"
        )
    return True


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
        namespaces_are_disjoint(pair, side=side)


def _text_keys(pair: dict[str, Any]) -> set[str]:
    keys = {
        str(pair.get("pair_id") or ""),
        str(pair.get("topic") or ""),
        str(pair.get("q_final") or pair.get("query") or ""),
        str(pair.get("target_a") or ""),
        str(pair.get("target_b") or ""),
        str(pair.get("past_user_a") or ""),
        str(pair.get("past_user_b") or ""),
        str(pair.get("past_asst_a") or ""),
        str(pair.get("past_asst_b") or ""),
    }
    return {k for k in keys if k}


def prior_semantic_text_keys() -> set[str]:
    keys: set[str] = set()
    for pair in d06_development_pairs():
        keys |= _text_keys(pair)
    for pair in d05_development_pairs() + d05_qualification_pairs():
        keys |= _text_keys(pair)
    for pair in r03_r01_fresh_pairs() + r02_r03_donor_direction_pairs():
        keys |= _text_keys(dict(pair))
    keys |= {str(i) for i in D05_FINAL_IDS}
    keys |= {str(i) for i in R03R01_FINAL_IDS}
    keys |= {str(i) for i in R03_FINAL_IDS}
    keys |= {str(i) for i in R03_DEVELOPMENT_IDS}
    keys |= {str(i) for i in R03_CALIBRATION_IDS}
    keys |= {str(i) for i in R02_FINAL_IDS}
    keys |= {str(i) for i in R02_CALIBRATION_IDS}
    keys |= {D06_DEV_NAMESPACE, D06_LOCAL_FINAL_NAMESPACE}
    return keys


def partitions_disjoint() -> bool:
    prior = prior_semantic_text_keys()
    for pair in confirmation_directional_pairs():
        if _text_keys(pair) & prior:
            return False
        if str(pair["pair_id"]) in prior:
            return False
    return True


def frozen_unrelated_index(i: int, n_family: int = N_PER_FAMILY) -> int:
    return (int(i) + (n_family // 2)) % int(n_family)


def family_unrelated_sources(pairs: list[dict[str, Any]]) -> tuple[int, ...]:
    by_family: dict[str, list[int]] = {}
    for i, pair in enumerate(pairs):
        by_family.setdefault(str(pair["family"]), []).append(i)
    out: list[int] = []
    for i, pair in enumerate(pairs):
        members = by_family[str(pair["family"])]
        local = members.index(i)
        src_local = frozen_unrelated_index(local, n_family=len(members))
        out.append(members[src_local])
    return tuple(out)


def assert_offset_collision_free(offset: int) -> None:
    value = int(offset)
    if value in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {value} collides with an inspected namespace")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= value <= end:
            raise InvalidConfigError(f"seed offset {value} collides with reserved [{start},{end}]")
    if not (88_000 <= value <= 88_999):
        raise InvalidConfigError(
            f"RI04-D06-R01 seed offset {value} is outside preferred 88000-88999"
        )
    if G01_PROMOTED_OFFSET <= value <= G01_PROMOTED_OFFSET + 999:
        raise InvalidConfigError("RI04-D06-R01 must not open 61000")
    if D06_R01_CONFIRM_NAMESPACE == HOLDOUT_NAMESPACE:
        raise InvalidConfigError("D06-R01 namespaces must not reuse the generic holdout name")


def d06_r01_seed(offset: int) -> str:
    assert_offset_collision_free(offset)
    return derive_holdout_seed(int(offset), namespace=D06_R01_CONFIRM_NAMESPACE)


def freeze_generator_registration() -> dict[str, Any]:
    return {
        "work_package": "G01-D01F4-RI04-D06-R01",
        "seed_namespace": SEED_NAMESPACE,
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "confirm_namespace": D06_R01_CONFIRM_NAMESPACE,
        "no_dev_namespace": NO_DEV_NAMESPACE,
        "partition_seed_offset": PARTITION_SEED_OFFSET,
        "study_probe_seed_offset": STUDY_PROBE_SEED_OFFSET,
        "teacher_cache_seed_offset": TEACHER_CACHE_SEED_OFFSET,
        "shuffled_real_seed_offset": SHUFFLED_REAL_SEED_OFFSET,
        "unrelated_real_seed_offset": UNRELATED_REAL_SEED_OFFSET,
        "perm_test_seed_offset": PERM_TEST_SEED_OFFSET,
        "random_token_seed_offset": RANDOM_TOKEN_SEED_OFFSET,
        "bootstrap_seed_offset": BOOTSTRAP_SEED_OFFSET,
        "geometry_diag_seed_offset": GEOMETRY_DIAG_SEED_OFFSET,
        "forbidden_ranges": list(FORBIDDEN_SEED_RANGES),
        "selected_m": SELECTED_M,
        "n_direction_pairs": N_DIRECTION_PAIRS,
        "n_per_family": N_PER_FAMILY,
        "n_study_probes": N_STUDY_PROBES,
        "n_agnostic_probes": N_AGNOSTIC_PROBES,
        "n_construction_probes": N_CONSTRUCTION_PROBES,
        "n_confirm_holdout_probes": N_CONFIRM_HOLDOUT_PROBES,
        "probes_per_step": PROBES_PER_STEP,
        "one_state_per_history": ONE_STATE_PER_HISTORY,
        "frozen_obj0_steps": FROZEN_OBJ0_STEPS,
        "no_c160_selection": NO_C160_SELECTION,
        "no_c640": NO_C640,
        "no_obj1": NO_OBJ1,
        "lambda_kl": LAMBDA_KL,
        "lambda_pref": LAMBDA_PREF,
        "lambda_agnostic": LAMBDA_AGNOSTIC,
        "teacher_kl_method": TEACHER_KL_METHOD,
        "self_study_init": SELF_STUDY_INIT,
        "self_study_lr": SELF_STUDY_LR,
        "optimizer": DIRECT_EOPT_OPTIMIZER,
        "weight_decay": DIRECT_EOPT_WEIGHT_DECAY,
        "grad_clip": DIRECT_EOPT_GRAD_CLIP,
        "init": DIRECT_EOPT_INIT,
        "lr_inherited": DIRECT_EOPT_LR,
        "tf_prefix_tokens": TF_PREFIX_TOKENS,
        "frozen_tau": FROZEN_TAU,
        "expected_compiler_sha256": EXPECTED_COMPILER_SHA256,
        "frozen_epsilon_semantic": FROZEN_EPSILON_SEMANTIC,
        "expected_norm_ceiling": EXPECTED_NORM_CEILING,
        "sham_logprob_tolerance": SHAM_LOGPROB_TOLERANCE,
        "does_not_open_61000": True,
        "does_not_rewrite_d05": True,
        "does_not_rewrite_d06": True,
        "does_not_use_d05_or_d06_identities": True,
        "does_not_train_compiler": True,
        "does_not_optimize_e": True,
        "does_not_increase_m": True,
        "does_not_change_norm_ceiling": True,
        "does_not_persist_generated_m1_tokens": True,
        "confirm_holdout_excluded_from_construction": True,
        "no_checkpoint_selection": True,
    }


__all__ = [
    "ABSOLUTE_CROSSING_NOT_REQUIRED",
    "BILLING_NOTE",
    "BILLING_SOURCE",
    "BOOTSTRAP_N",
    "BOOTSTRAP_SEED_OFFSET",
    "CONFIRM_HOLDOUT_PROBE_KINDS",
    "CONFIRM_PROBE_CATEGORIES",
    "CONTEXT_AGNOSTIC_PROBES",
    "DIRECT_EOPT_GRAD_CLIP",
    "DIRECT_EOPT_INIT",
    "DIRECT_EOPT_LR",
    "DIRECT_EOPT_OPTIMIZER",
    "DIRECT_EOPT_WEIGHT_DECAY",
    "DONOR_DIRECTION_FAMILIES",
    "DONOR_DIRECTION_PASS_FRAC",
    "D06_C320_FRAC_CLIPPED",
    "D06_C320_MEAN_RAW_L2",
    "D06_C320_POST_BOUND",
    "D06_R01_CONFIRM_NAMESPACE",
    "ESTIMATED_CUMULATIVE_CONSUMED_USD",
    "ESTIMATED_REMAINING_TO_HARD_STOP_USD",
    "EXPECTED_COMPILER_SHA256",
    "EXPECTED_NORM_CEILING",
    "FAMILY_DIRECTION_PASS_FRAC",
    "FAMILY_PASS_N",
    "FORBIDDEN_COMPILER_N8192_SHA256",
    "FROZEN_EPSILON_SEMANTIC",
    "FROZEN_OBJ0_STEPS",
    "FROZEN_TAU",
    "FULL_CONTEXT_FAMILY_PASS_FRAC",
    "FULL_CONTEXT_PASS_FRAC",
    "GEOMETRY_DIAG_SEED_OFFSET",
    "LAMBDA_AGNOSTIC",
    "LAMBDA_KL",
    "LAMBDA_PREF",
    "LOG_INTERVALS",
    "N_AGNOSTIC_PROBES",
    "N_CONFIRM_HOLDOUT_PROBES",
    "N_CONSTRUCTION_PROBES",
    "N_DIRECTION_PAIRS",
    "N_PERM_TEST",
    "N_PER_FAMILY",
    "N_STUDY_PROBES",
    "NO_C160_SELECTION",
    "NO_C640",
    "NO_DEV_NAMESPACE",
    "NO_OBJ1",
    "NULL_PERM_P_MAX",
    "ONE_STATE_PER_HISTORY",
    "OVERALL_PASS_N",
    "PARTITION_SEED_OFFSET",
    "PERM_TEST_SEED_OFFSET",
    "PROBES_PER_STEP",
    "RANDOM_IS_DIAGNOSTIC_NOT_GATE",
    "RANDOM_TOKEN_SEED_OFFSET",
    "SEED_NAMESPACE",
    "SELECTED_M",
    "SELF_STUDY_INIT",
    "SELF_STUDY_LR",
    "SHAM_LOGPROB_TOLERANCE",
    "SHUFFLED_REAL_SEED_OFFSET",
    "STUDY_PROBE_KINDS",
    "STUDY_PROBE_SEED_OFFSET",
    "TEACHER_CACHE_SEED_OFFSET",
    "TEACHER_KL_METHOD",
    "TF_PREFIX_TOKENS",
    "UNRELATED_REAL_SEED_OFFSET",
    "USER_OBSERVED_BALANCE_USD",
    "USER_OBSERVED_TOTAL_FUNDED_USD",
    "assert_offset_collision_free",
    "confirm_holdout_probes_for_side",
    "confirmation_directional_pairs",
    "construction_probes_for_side",
    "context_agnostic_probes",
    "d06_r01_seed",
    "family_unrelated_sources",
    "freeze_generator_registration",
    "frozen_unrelated_index",
    "namespaces_are_disjoint",
    "pair_identity_material",
    "partitions_disjoint",
    "prior_semantic_text_keys",
    "probes_for_step",
    "study_probes_for_side",
    "study_template_material",
]
