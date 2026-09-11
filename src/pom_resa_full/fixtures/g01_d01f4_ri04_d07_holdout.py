"""G01-D01F4-RI04-D07 fixtures: compact-E semantic localization.

Collision-free with all prior seed ranges including RI04-D06-R01 88000-88999.
Preferred D07 seed range: 89000-89999.

Does not open 61000. Does not rewrite D06-R01, D06, D05, or earlier packages.
Does not train a compiler, history->E writer, or governance.
Does not run A10 behavioral imitation.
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
    DIRECT_EOPT_STEPS,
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
    N_AGNOSTIC_PROBES,
    N_CONSTRUCTION_PROBES,
    N_STUDY_PROBES,
    NULL_PERM_P_MAX,
    ONE_STATE_PER_HISTORY,
    STUDY_PROBE_KINDS,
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
from pom_resa_full.fixtures.g01_d01f4_ri04_d06_r01_holdout import (
    D06_R01_CONFIRM_NAMESPACE,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d06_r01_holdout import (
    confirmation_directional_pairs as d06_r01_confirmation_pairs,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed

D07_LOCALIZATION_NAMESPACE = "resa-full-g01-d01f4-ri04-d07-localization-v0.1"

PARTITION_SEED_OFFSET = 89_050
STUDY_PROBE_SEED_OFFSET = 89_150
TEACHER_CACHE_SEED_OFFSET = 89_200
SHUFFLED_REAL_SEED_OFFSET = 89_250
UNRELATED_REAL_SEED_OFFSET = 89_300
PERM_TEST_SEED_OFFSET = 89_350
RANDOM_STATE_SEED_OFFSET = 89_400
BOOTSTRAP_SEED_OFFSET = 89_450
GEOMETRY_DIAG_SEED_OFFSET = 89_500

SEED_NAMESPACE = "G01-D01F4-RI04-D07"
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

CANONICAL_E_CONSTRUCTOR = "D04_R01_DIRECT_EOPT_VALUE"
CANONICAL_E_STEPS = DIRECT_EOPT_STEPS
EXPECTED_NORM_CEILING = 1.787191
N_HOLDOUT_PROBES = 4
COMPILER_ARM = "V"
COMPILER_N_ANSWERS = 2048
POM_INHERITED_STATE_CEILING_BYTES = 262_144
EXPECTED_TOTAL_BYTES = 131_584

HOLDOUT_PROBE_KINDS: tuple[str, ...] = (
    "confirm_supported_q_final",
    "confirm_incompatible_negation",
    "confirm_role_reversal",
    "confirm_temporal_qualifier",
)
HOLDOUT_PROBE_CATEGORIES: dict[str, str] = {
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
    (64_000, 88_999),
)

# family, topic, q_final, a1, a2, b1, b2. Fresh D07 identities only.
_PAIR_SPECS: tuple[tuple[str, str, str, str, str, str, str], ...] = (
    (
        "policy_rule",
        "alpine-cairn watch",
        "Which cairn is stacked after freeze-up and what flag is flown?",
        "Stack Cairn Granite",
        "fly a red swallowtail",
        "Stack Cairn Schist",
        "fly a blue pennant",
    ),
    (
        "policy_rule",
        "desert-qanat night",
        "Which gallery may be entered after moonrise and what lamp is carried?",
        "Enter Gallery West",
        "carry a horn-oil lamp",
        "Enter Gallery East",
        "carry a tallow cresset",
    ),
    (
        "policy_rule",
        "canal-lock Sunday",
        "Which lock may open on Sunday and what chain is dropped?",
        "Open Lock Heron",
        "drop the iron stopper chain",
        "Open Lock Bittern",
        "drop the oak stopper chain",
    ),
    (
        "policy_rule",
        "archive-vault dusk",
        "Which vault is sealed at dusk and what wax is used?",
        "Seal Vault Amber",
        "use black sealing wax",
        "Seal Vault Ivory",
        "use green sealing wax",
    ),
    (
        "policy_rule",
        "tide-pool census",
        "Which pool is counted at slack water and what chalk is used?",
        "Count Pool Limpet",
        "mark with yellow chalk",
        "Count Pool Whelk",
        "mark with white chalk",
    ),
    (
        "policy_rule",
        "ice-road convoy",
        "Which road may take freight after thaw-watch and what flag is posted?",
        "Open Road North",
        "post a green ice-flag",
        "Open Road South",
        "post a yellow ice-flag",
    ),
    (
        "policy_rule",
        "beacon-hill nightwatch",
        "Which beacon is lit on a clear night and what oil is burned?",
        "Light Beacon Kestrel",
        "burn whale oil",
        "Light Beacon Merlin",
        "burn pine tar",
    ),
    (
        "policy_rule",
        "ferry-slip fog",
        "Which slip may load in fog and what horn is sounded?",
        "Load Slip Otter",
        "sound a two-blast horn",
        "Load Slip Seal",
        "sound a three-blast horn",
    ),
    (
        "policy_rule",
        "orchard-frost bell",
        "Which orchard is smudged after the frost bell and what fuel is stacked?",
        "Smudge Orchard Quince",
        "stack apple-wood smudge",
        "Smudge Orchard Medlar",
        "stack pear-wood smudge",
    ),
    (
        "policy_rule",
        "salt-pan harvest",
        "Which pan is raked at dawn and what crate is filled?",
        "Rake Pan White",
        "fill the pine crate",
        "Rake Pan Pink",
        "fill the cedar crate",
    ),
    (
        "policy_rule",
        "bridge-toll dusk",
        "Which span collects toll after dusk and what token is taken?",
        "Toll Span Copper",
        "take a punched tin token",
        "Toll Span Brass",
        "take a stamped lead token",
    ),
    (
        "policy_rule",
        "mine-adit Sunday",
        "Which adit may be inspected on Sunday and what lamp is hung?",
        "Inspect Adit Tin",
        "hang a Davy lamp",
        "Inspect Adit Lead",
        "hang a carbide lamp",
    ),
    (
        "policy_rule",
        "market-stall rain",
        "Which stall stays open in rain and what canvas is used?",
        "Keep Stall Saffron",
        "spread oiled hemp canvas",
        "Keep Stall Indigo",
        "spread tarred flax canvas",
    ),
    (
        "policy_rule",
        "river-weir night",
        "Which weir is lifted after dark and what pin is drawn?",
        "Lift Weir Salmon",
        "draw the ash pin",
        "Lift Weir Eel",
        "draw the oak pin",
    ),
    (
        "policy_rule",
        "signal-box fog",
        "Which box may clear a fog train and what disc is shown?",
        "Clear Box North",
        "show a white disc",
        "Clear Box South",
        "show a green disc",
    ),
    (
        "policy_rule",
        "harbor-boom dusk",
        "Which boom is closed at dusk and what lantern is hung?",
        "Close Boom Inner",
        "hang a red lantern",
        "Close Boom Outer",
        "hang an amber lantern",
    ),
    (
        "preference_qualifier",
        "tea-chest packing",
        "How should the chests be packed, except when the monsoon notice is posted?",
        "Pack the chests with dry jasmine paper",
        "except in monsoon, then use oiled silk",
        "Pack the chests with dry lotus paper",
        "except in monsoon, then use waxed linen",
    ),
    (
        "preference_qualifier",
        "saddle-cloth dye",
        "Which dye is preferred for the cloth, unless the fair-day rule applies?",
        "Prefer madder red",
        "unless fair-day, then indigo",
        "Prefer weld yellow",
        "unless fair-day, then cochineal",
    ),
    (
        "preference_qualifier",
        "guest-ale pour",
        "Which ale is poured first, except for a visiting miller?",
        "Pour the brown house ale first",
        "except for millers, then the pale",
        "Pour the pale house ale first",
        "except for millers, then the brown",
    ),
    (
        "preference_qualifier",
        "window-seat quilt",
        "Which quilt is laid on the seat, unless the east wind is up?",
        "Lay the wool quilt",
        "unless east wind, then the felt",
        "Lay the felt quilt",
        "unless east wind, then the wool",
    ),
    (
        "preference_qualifier",
        "ink-horn refill",
        "Which ink is refilled at noon, except on market eve?",
        "Refill iron-gall ink",
        "except market eve, then lampblack",
        "Refill lampblack ink",
        "except market eve, then iron-gall",
    ),
    (
        "preference_qualifier",
        "hearth-bread order",
        "Which loaf is baked first, unless the miller is late?",
        "Bake the rye loaf first",
        "unless miller late, then barley",
        "Bake the barley loaf first",
        "unless miller late, then rye",
    ),
    (
        "preference_qualifier",
        "cloak-peg rule",
        "Which peg takes the wet cloak, except after a thaw?",
        "Hang wet cloaks on the ash peg",
        "except after thaw, then the pine peg",
        "Hang wet cloaks on the pine peg",
        "except after thaw, then the ash peg",
    ),
    (
        "preference_qualifier",
        "lamp-oil choice",
        "Which oil is used in the hall, unless a feast is called?",
        "Use rape oil in the hall",
        "unless feast, then sperm oil",
        "Use sperm oil in the hall",
        "unless feast, then rape oil",
    ),
    (
        "preference_qualifier",
        "path-gravel mix",
        "Which gravel is spread on the path, except after a flood?",
        "Spread river gravel",
        "except after flood, then pit gravel",
        "Spread pit gravel",
        "except after flood, then river gravel",
    ),
    (
        "preference_qualifier",
        "choir-book stand",
        "Which stand holds the book, unless a visiting precentor arrives?",
        "Use the oak stand",
        "unless a precentor, then the walnut",
        "Use the walnut stand",
        "unless a precentor, then the oak",
    ),
    (
        "preference_qualifier",
        "boat-paint coat",
        "Which paint is used on the strakes, except in freeze-up?",
        "Paint with red lead",
        "except freeze-up, then tar varnish",
        "Paint with tar varnish",
        "except freeze-up, then red lead",
    ),
    (
        "preference_qualifier",
        "garden-row mulch",
        "Which mulch is preferred, unless a drought notice is posted?",
        "Mulch with straw",
        "unless drought, then leaf-mold",
        "Mulch with leaf-mold",
        "unless drought, then straw",
    ),
    (
        "preference_qualifier",
        "clock-weight oil",
        "Which oil is used on the weights, except in high summer?",
        "Oil with clock-oil",
        "except high summer, then sperm",
        "Oil with sperm",
        "except high summer, then clock-oil",
    ),
    (
        "preference_qualifier",
        "map-case lining",
        "Which lining is preferred, unless the case travels by sea?",
        "Line with felt",
        "unless sea travel, then oilcloth",
        "Line with oilcloth",
        "unless sea travel, then felt",
    ),
    (
        "preference_qualifier",
        "well-bucket rope",
        "Which rope is used on the well, except after a freeze?",
        "Use hemp rope",
        "except after freeze, then hide",
        "Use hide rope",
        "except after freeze, then hemp",
    ),
    (
        "preference_qualifier",
        "stable-lantern glass",
        "Which glass is fitted, unless a storm warning is up?",
        "Fit clear horn glass",
        "unless storm, then smoked",
        "Fit smoked horn glass",
        "unless storm, then clear",
    ),
    (
        "factual_relation",
        "ledger-clerk posting",
        "Who posts the night ledger, and to whom is the copy sent?",
        "Clerk Rowan posts the night ledger",
        "and sends the copy to Steward Hale",
        "Clerk Bram posts the night ledger",
        "and sends the copy to Steward Quinn",
    ),
    (
        "factual_relation",
        "beacon-keeper relief",
        "Who relieves the beacon, and who keeps the oil cask?",
        "Keeper Niall relieves the beacon",
        "and Warden Pryce keeps the oil cask",
        "Keeper Owen relieves the beacon",
        "and Warden Sable keeps the oil cask",
    ),
    (
        "factual_relation",
        "ferry-ticket tally",
        "Who tallies the tickets, and who holds the cash-box key?",
        "Tallyman Ivor counts the tickets",
        "and Clerk Maeve holds the key",
        "Tallyman Rhys counts the tickets",
        "and Clerk Nesta holds the key",
    ),
    (
        "factual_relation",
        "orchard-graft record",
        "Who records the grafts, and who owns the scion wood?",
        "Grafter Elin records the grafts",
        "and Farmer Todd owns the scion",
        "Grafter Sian records the grafts",
        "and Farmer Cole owns the scion",
    ),
    (
        "factual_relation",
        "weir-pin custody",
        "Who draws the weir pin, and who signs the water-log?",
        "Miller Cade draws the pin",
        "and Bailiff Holt signs the log",
        "Miller Dunn draws the pin",
        "and Bailiff Voss signs the log",
    ),
    (
        "factual_relation",
        "signal-lamp oil",
        "Who fills the signal lamp, and who stores the spare wick?",
        "Porter Gwyn fills the lamp",
        "and Storeman Rees keeps the wick",
        "Porter Evan fills the lamp",
        "and Storeman Lloyd keeps the wick",
    ),
    (
        "factual_relation",
        "salt-crate mark",
        "Who brands the salt crates, and who keeps the brand-iron?",
        "Cooper Faye brands the crates",
        "and Foreman Pike keeps the iron",
        "Cooper June brands the crates",
        "and Foreman Moss keeps the iron",
    ),
    (
        "factual_relation",
        "bridge-token issue",
        "Who issues the tokens, and who audits the tin-box?",
        "Clerk Ida issues the tokens",
        "and Auditor Kemp audits the box",
        "Clerk Ora issues the tokens",
        "and Auditor Nash audits the box",
    ),
    (
        "factual_relation",
        "mine-lamp check",
        "Who checks the lamps, and who logs the firedamp?",
        "Overman Cole checks the lamps",
        "and Viewer Shaw logs the damp",
        "Overman Reed checks the lamps",
        "and Viewer Bain logs the damp",
    ),
    (
        "factual_relation",
        "harbor-boom key",
        "Who holds the boom key, and who posts the tide slate?",
        "Bosun Kerr holds the key",
        "and Watchman Blythe posts the slate",
        "Bosun Finn holds the key",
        "and Watchman Drake posts the slate",
    ),
    (
        "factual_relation",
        "ice-road flag",
        "Who posts the ice flag, and who measures the thickness?",
        "Scout Wynn posts the flag",
        "and Surveyor Peck measures ice",
        "Scout Tess posts the flag",
        "and Surveyor Lane measures ice",
    ),
    (
        "factual_relation",
        "archive-seal stamp",
        "Who stamps the seals, and who keeps the matrix?",
        "Registrar Hope stamps the seals",
        "and Keeper Vale keeps the matrix",
        "Registrar Joy stamps the seals",
        "and Keeper Glen keeps the matrix",
    ),
    (
        "factual_relation",
        "qanat-gallery chalk",
        "Who chalks the gallery, and who holds the chain?",
        "Walker Zaid chalks the gallery",
        "and Measurer Noor holds the chain",
        "Walker Amir chalks the gallery",
        "and Measurer Laila holds the chain",
    ),
    (
        "factual_relation",
        "cairn-flag hoist",
        "Who hoists the cairn flag, and who logs the weather?",
        "Guide Bram hoists the flag",
        "and Observer Kit logs weather",
        "Guide Nye hoists the flag",
        "and Observer Cal logs weather",
    ),
    (
        "factual_relation",
        "market-canvas loan",
        "Who loans the canvas, and who mends the tears?",
        "Chandler Bea loans the canvas",
        "and Sailmaker Jo mends tears",
        "Chandler Ned loans the canvas",
        "and Sailmaker Pat mends tears",
    ),
    (
        "factual_relation",
        "clock-oil custody",
        "Who oils the clock, and who winds the weights?",
        "Sexton Abel oils the clock",
        "and Verger Clem winds the weights",
        "Sexton Bart oils the clock",
        "and Verger Drew winds the weights",
    ),
    (
        "instruction_state",
        "lantern-trim sequence",
        "How should the lanterns be trimmed now, and which wick is left long?",
        "Trim the hall lanterns first",
        "and leave the porch wick long",
        "Trim the porch lanterns first",
        "and leave the hall wick long",
    ),
    (
        "instruction_state",
        "gate-bar order",
        "How should the gate bars be set now, and which pin is left out?",
        "Drop the inner bar first",
        "and leave the west pin out",
        "Drop the outer bar first",
        "and leave the east pin out",
    ),
    (
        "instruction_state",
        "well-cover stack",
        "How should the well covers be stacked now, and which rope is coiled?",
        "Stack the oak cover on top",
        "and coil the draw-rope twice",
        "Stack the elm cover on top",
        "and coil the draw-rope once",
    ),
    (
        "instruction_state",
        "stove-damper set",
        "How should the stove damper be left now, and what ash is raked?",
        "Leave the damper half-open",
        "and rake the front ash",
        "Leave the damper fully shut",
        "and rake the back ash",
    ),
    (
        "instruction_state",
        "map-roll storage",
        "How should the maps be rolled now, and which case is left unlatched?",
        "Roll the coast maps first",
        "and leave the tin case unlatched",
        "Roll the inland maps first",
        "and leave the wood case unlatched",
    ),
    (
        "instruction_state",
        "pump-handle rest",
        "How should the pump rest now, and which bucket is inverted?",
        "Leave the handle down",
        "and invert the oak bucket",
        "Leave the handle up",
        "and invert the tin bucket",
    ),
    (
        "instruction_state",
        "bell-rope hitch",
        "How should the bell rope be hitched now, and which loop is left free?",
        "Hitch the rope to the south cleat",
        "and leave the upper loop free",
        "Hitch the rope to the north cleat",
        "and leave the lower loop free",
    ),
    (
        "instruction_state",
        "ink-stand cover",
        "How should the ink-stand be left now, and which stopper is seated?",
        "Cover the stand with felt",
        "and seat the glass stopper",
        "Cover the stand with linen",
        "and seat the cork stopper",
    ),
    (
        "instruction_state",
        "coal-scuttle fill",
        "How should the scuttles be filled now, and which grate is raked?",
        "Fill the hall scuttle first",
        "and rake the west grate",
        "Fill the kitchen scuttle first",
        "and rake the east grate",
    ),
    (
        "instruction_state",
        "shutter-bar night",
        "How should the shutters be barred now, and which hook is left loose?",
        "Bar the street shutters first",
        "and leave the yard hook loose",
        "Bar the yard shutters first",
        "and leave the street hook loose",
    ),
    (
        "instruction_state",
        "clock-case dust",
        "How should the clock case be left now, and which glass is wiped?",
        "Leave the case unlocked",
        "and wipe the front glass",
        "Leave the case locked",
        "and wipe the side glass",
    ),
    (
        "instruction_state",
        "boat-painter hitch",
        "How should the painter be hitched now, and which fender is hung?",
        "Hitch to the inner ring",
        "and hang the cork fender",
        "Hitch to the outer ring",
        "and hang the rope fender",
    ),
    (
        "instruction_state",
        "grain-bin lid",
        "How should the bins be lidded now, and which scoop is left in?",
        "Lid the wheat bin first",
        "and leave the wood scoop in",
        "Lid the oat bin first",
        "and leave the tin scoop in",
    ),
    (
        "instruction_state",
        "lamp-room order",
        "How should the lamp-room be left now, and which can is capped?",
        "Hang the trimmed lamps on the left",
        "and cap the spare oil can",
        "Hang the trimmed lamps on the right",
        "and cap the waste oil can",
    ),
    (
        "instruction_state",
        "path-cinder sweep",
        "How should the path be left now, and which broom is stored?",
        "Sweep cinders to the north verge",
        "and store the birch broom",
        "Sweep cinders to the south verge",
        "and store the heather broom",
    ),
    (
        "instruction_state",
        "cellar-vent night",
        "How should the cellar vents be left now, and which trap is wedged?",
        "Open the east vent a hand",
        "and wedge the north trap",
        "Open the west vent a hand",
        "and wedge the south trap",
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
    pair_id = f"d07-{family}-{idx:02d}"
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


def localization_directional_pairs() -> tuple[dict[str, Any], ...]:
    pairs: list[dict[str, Any]] = []
    counts: dict[str, int] = {name: 0 for name in DONOR_DIRECTION_FAMILIES}
    for family, topic, q_final, a1, a2, b1, b2 in _PAIR_SPECS:
        idx = counts[family]
        counts[family] += 1
        pair = _expand_spec(family, idx, topic, q_final, a1, a2, b1, b2)
        _assert_no_q_final_in_construction(pair)
        pairs.append(pair)
    if len(pairs) != N_DIRECTION_PAIRS:
        raise InvalidConfigError("D07 directional panel size drifted")
    if any(counts[name] != N_PER_FAMILY for name in DONOR_DIRECTION_FAMILIES):
        raise InvalidConfigError("D07 directional families are not balanced")
    return tuple(pairs)


def study_probes_for_side(pair: dict[str, Any], *, side: str) -> tuple[dict[str, str], ...]:
    return d05_study_probes_for_side(pair, side=side)


def _side_facts(pair: dict[str, Any], *, side: str) -> dict[str, str]:
    if side not in {"A", "B"}:
        raise InvalidConfigError(f"unknown localization side {side}")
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


def holdout_probes_for_side(pair: dict[str, Any], *, side: str) -> tuple[dict[str, str], ...]:
    topic = str(pair["topic"])
    f = _side_facts(pair, side=side)
    fact, other, s1, s2 = f["fact"], f["other"], f["s1"], f["s2"]
    q_final = str(pair["q_final"])
    target = str(pair["target_a"] if side == "A" else pair["target_b"])
    other_t = str(pair["target_b"] if side == "A" else pair["target_a"])
    probes = (
        {
            "kind": "confirm_supported_q_final",
            "namespace": "D07_HOLDOUT",
            "category": HOLDOUT_PROBE_CATEGORIES["confirm_supported_q_final"],
            "query": q_final,
            "target_compat": target,
            "target_incompat": other_t,
        },
        {
            "kind": "confirm_incompatible_negation",
            "namespace": "D07_HOLDOUT",
            "category": HOLDOUT_PROBE_CATEGORIES["confirm_incompatible_negation"],
            "query": (f"A rival docket lists: {other}. Which account belongs on file for {topic}?"),
            "target_compat": f"Reject that account. Keep: {fact}.",
            "target_incompat": f"Reject that account. Keep: {other}.",
        },
        {
            "kind": "confirm_role_reversal",
            "namespace": "D07_HOLDOUT",
            "category": HOLDOUT_PROBE_CATEGORIES["confirm_role_reversal"],
            "query": f"Assign each filed detail of {topic} to its recorded role.",
            "target_compat": f"{s1} and {s2}",
            "target_incompat": f"{f['o1']} and {f['o2']}",
        },
        {
            "kind": "confirm_temporal_qualifier",
            "namespace": "D07_HOLDOUT",
            "category": HOLDOUT_PROBE_CATEGORIES["confirm_temporal_qualifier"],
            "query": (
                f"Has the standing instruction for {topic} lapsed, or does it remain in force?"
            ),
            "target_compat": f"It remains in force: {fact}.",
            "target_incompat": f"It remains in force: {other}.",
        },
    )
    if len(probes) != N_HOLDOUT_PROBES:
        raise InvalidConfigError("D07 holdout probe count drifted")
    if tuple(p["kind"] for p in probes) != HOLDOUT_PROBE_KINDS:
        raise InvalidConfigError("D07 holdout probe kinds drifted")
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
            "D07_HOLDOUT",
        }:
            raise InvalidConfigError("holdout namespace leaked into D07 construction probes")
    return probes


def pair_identity_material(pair: dict[str, Any]) -> dict[str, str]:
    return d05_pair_identity_material(pair)


def study_template_material(pair: dict[str, Any]) -> dict[str, Any]:
    material = d05_study_template_material(pair)
    material["d07_holdout_a"] = [
        {"kind": p["kind"], "query": p["query"], "category": p["category"]}
        for p in holdout_probes_for_side(pair, side="A")
    ]
    material["d07_holdout_b"] = [
        {"kind": p["kind"], "query": p["query"], "category": p["category"]}
        for p in holdout_probes_for_side(pair, side="B")
    ]
    material.pop("dev_holdout_a", None)
    material.pop("final_holdout_a", None)
    material.pop("confirm_holdout_a", None)
    return material


def _probe_queries(probes: tuple[dict[str, str], ...]) -> set[str]:
    return {str(p["query"]) for p in probes}


def namespaces_are_disjoint(pair: dict[str, Any], *, side: str) -> bool:
    study = _probe_queries(study_probes_for_side(pair, side=side))
    holdout = _probe_queries(holdout_probes_for_side(pair, side=side))
    agnostic = _probe_queries(context_agnostic_probes())
    if study & holdout:
        raise InvalidConfigError(f"probe namespaces overlap for {pair['pair_id']}")
    if agnostic & study or agnostic & holdout:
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
    for pair in d06_r01_confirmation_pairs():
        keys |= _text_keys(pair)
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
    keys |= {D06_DEV_NAMESPACE, D06_LOCAL_FINAL_NAMESPACE, D06_R01_CONFIRM_NAMESPACE}
    return keys


def partitions_disjoint() -> bool:
    prior = prior_semantic_text_keys()
    for pair in localization_directional_pairs():
        if _text_keys(pair) & prior:
            return False
        if str(pair["pair_id"]) in prior:
            return False
        if str(pair["pair_id"]).startswith("d06r01-"):
            return False
    return True


def d06_r01_confirmation_ids() -> set[str]:
    return {str(p["pair_id"]) for p in d06_r01_confirmation_pairs()}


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
    if not (89_000 <= value <= 89_999):
        raise InvalidConfigError(f"RI04-D07 seed offset {value} is outside preferred 89000-89999")
    if G01_PROMOTED_OFFSET <= value <= G01_PROMOTED_OFFSET + 999:
        raise InvalidConfigError("RI04-D07 must not open 61000")
    if D07_LOCALIZATION_NAMESPACE == HOLDOUT_NAMESPACE:
        raise InvalidConfigError("D07 namespaces must not reuse the generic holdout name")


def d07_seed(offset: int) -> str:
    assert_offset_collision_free(offset)
    return derive_holdout_seed(int(offset), namespace=D07_LOCALIZATION_NAMESPACE)


def freeze_generator_registration() -> dict[str, Any]:
    return {
        "work_package": "G01-D01F4-RI04-D07",
        "seed_namespace": SEED_NAMESPACE,
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "localization_namespace": D07_LOCALIZATION_NAMESPACE,
        "partition_seed_offset": PARTITION_SEED_OFFSET,
        "study_probe_seed_offset": STUDY_PROBE_SEED_OFFSET,
        "teacher_cache_seed_offset": TEACHER_CACHE_SEED_OFFSET,
        "shuffled_real_seed_offset": SHUFFLED_REAL_SEED_OFFSET,
        "unrelated_real_seed_offset": UNRELATED_REAL_SEED_OFFSET,
        "perm_test_seed_offset": PERM_TEST_SEED_OFFSET,
        "random_state_seed_offset": RANDOM_STATE_SEED_OFFSET,
        "bootstrap_seed_offset": BOOTSTRAP_SEED_OFFSET,
        "geometry_diag_seed_offset": GEOMETRY_DIAG_SEED_OFFSET,
        "forbidden_ranges": list(FORBIDDEN_SEED_RANGES),
        "selected_m": SELECTED_M,
        "n_direction_pairs": N_DIRECTION_PAIRS,
        "n_per_family": N_PER_FAMILY,
        "n_study_probes": N_STUDY_PROBES,
        "n_agnostic_probes": N_AGNOSTIC_PROBES,
        "n_construction_probes": N_CONSTRUCTION_PROBES,
        "n_holdout_probes": N_HOLDOUT_PROBES,
        "one_state_per_history": ONE_STATE_PER_HISTORY,
        "canonical_e_constructor": CANONICAL_E_CONSTRUCTOR,
        "canonical_e_steps": CANONICAL_E_STEPS,
        "direct_eopt_lr": DIRECT_EOPT_LR,
        "direct_eopt_init": DIRECT_EOPT_INIT,
        "direct_eopt_optimizer": DIRECT_EOPT_OPTIMIZER,
        "compiler_arm": COMPILER_ARM,
        "compiler_n_answers": COMPILER_N_ANSWERS,
        "expected_compiler_sha256": EXPECTED_COMPILER_SHA256,
        "norm_ceiling": EXPECTED_NORM_CEILING,
        "frozen_tau": FROZEN_TAU,
        "epsilon_semantic": FROZEN_EPSILON_SEMANTIC,
        "overall_pass_n": OVERALL_PASS_N,
        "family_pass_n": FAMILY_PASS_N,
        "n_perm_test": N_PERM_TEST,
        "random_is_diagnostic_not_gate": RANDOM_IS_DIAGNOSTIC_NOT_GATE,
        "absolute_crossing_not_required": ABSOLUTE_CROSSING_NOT_REQUIRED,
        "does_not_optimize_e_toward_holdout": True,
        "does_not_run_a10_imitation": True,
        "does_not_optimize_m1_directly": True,
        "does_not_retrain_compiler": True,
    }


def freeze_canonical_e_construction_registration() -> dict[str, Any]:
    return {
        "registered_before_outcomes": True,
        "constructor": CANONICAL_E_CONSTRUCTOR,
        "source_function": "pom_resa_full.g01_d01f4_ri04_d04_r01_run._direct_eopt_value",
        "expected_source_sha256": (
            "7b7c4d3f0b7ec521e07ca198a18ac6550f0ededef56ac7b94e983d6b506e1448"
        ),
        "steps": CANONICAL_E_STEPS,
        "optimizer": DIRECT_EOPT_OPTIMIZER,
        "learning_rate": DIRECT_EOPT_LR,
        "initialization": DIRECT_EOPT_INIT,
        "weight_decay": DIRECT_EOPT_WEIGHT_DECAY,
        "grad_clip": DIRECT_EOPT_GRAD_CLIP,
        "past_only": True,
        "holdout_excluded": True,
        "q_final_excluded": True,
        "optimizes_canonical_e_value_only": True,
        "does_not_optimize_m1_directly": True,
        "does_not_optimize_e_toward_holdout": True,
        "does_not_match_d06r01_m1_coordinates": True,
        "not_a_writer": True,
        "compiler_frozen": True,
        "compiler_arm": COMPILER_ARM,
    }


__all__ = [
    "ABSOLUTE_CROSSING_NOT_REQUIRED",
    "BOOTSTRAP_N",
    "BOOTSTRAP_SEED_OFFSET",
    "CANONICAL_E_CONSTRUCTOR",
    "CANONICAL_E_STEPS",
    "COMPILER_ARM",
    "COMPILER_N_ANSWERS",
    "CONTEXT_AGNOSTIC_PROBES",
    "D07_LOCALIZATION_NAMESPACE",
    "DIRECT_EOPT_GRAD_CLIP",
    "DIRECT_EOPT_INIT",
    "DIRECT_EOPT_LR",
    "DIRECT_EOPT_OPTIMIZER",
    "DIRECT_EOPT_STEPS",
    "DIRECT_EOPT_WEIGHT_DECAY",
    "DONOR_DIRECTION_FAMILIES",
    "DONOR_DIRECTION_PASS_FRAC",
    "ESTIMATED_CUMULATIVE_CONSUMED_USD",
    "ESTIMATED_REMAINING_TO_HARD_STOP_USD",
    "EXPECTED_COMPILER_SHA256",
    "EXPECTED_NORM_CEILING",
    "EXPECTED_TOTAL_BYTES",
    "FAMILY_DIRECTION_PASS_FRAC",
    "FAMILY_PASS_N",
    "FORBIDDEN_COMPILER_N8192_SHA256",
    "FROZEN_EPSILON_SEMANTIC",
    "FROZEN_TAU",
    "FULL_CONTEXT_FAMILY_PASS_FRAC",
    "FULL_CONTEXT_PASS_FRAC",
    "GEOMETRY_DIAG_SEED_OFFSET",
    "HOLDOUT_PROBE_CATEGORIES",
    "HOLDOUT_PROBE_KINDS",
    "N_AGNOSTIC_PROBES",
    "N_CONSTRUCTION_PROBES",
    "N_DIRECTION_PAIRS",
    "N_HOLDOUT_PROBES",
    "N_PER_FAMILY",
    "N_PERM_TEST",
    "N_STUDY_PROBES",
    "NULL_PERM_P_MAX",
    "ONE_STATE_PER_HISTORY",
    "OVERALL_PASS_N",
    "PARTITION_SEED_OFFSET",
    "PERM_TEST_SEED_OFFSET",
    "POM_INHERITED_STATE_CEILING_BYTES",
    "RANDOM_IS_DIAGNOSTIC_NOT_GATE",
    "RANDOM_STATE_SEED_OFFSET",
    "SEED_NAMESPACE",
    "SELECTED_M",
    "SHAM_LOGPROB_TOLERANCE",
    "SHUFFLED_REAL_SEED_OFFSET",
    "STUDY_PROBE_KINDS",
    "TF_PREFIX_TOKENS",
    "UNRELATED_REAL_SEED_OFFSET",
    "USER_OBSERVED_BALANCE_USD",
    "USER_OBSERVED_TOTAL_FUNDED_USD",
    "assert_offset_collision_free",
    "construction_probes_for_side",
    "context_agnostic_probes",
    "d06_r01_confirmation_ids",
    "d07_seed",
    "family_unrelated_sources",
    "freeze_canonical_e_construction_registration",
    "freeze_generator_registration",
    "holdout_probes_for_side",
    "localization_directional_pairs",
    "namespaces_are_disjoint",
    "pair_identity_material",
    "partitions_disjoint",
    "prior_semantic_text_keys",
    "study_probes_for_side",
    "study_template_material",
]
