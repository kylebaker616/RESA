"""G01-D01F4-RI04-D04-R03-R01 fixtures: baseline-subtracted donor qualification.

Collision-free with all prior seed ranges including RI04-D04-R03 84000-84999.
Preferred R03-R01 seed range: 85000-85999.

Does not open 61000. Does not rewrite RI04 through RI04-D04-R03.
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
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    donor_direction_pairs as r02_donor_direction_pairs,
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
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
    donor_direction_pairs as r03_donor_direction_pairs,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed

R03R01_DEV_NAMESPACE = "resa-full-g01-d01f4-ri04-d04-r03-r01-development-v0.1"
R03R01_QUAL_NAMESPACE = "resa-full-g01-d01f4-ri04-d04-r03-r01-qualification-v0.1"

PARTITION_SEED_OFFSET = 85_050
NONCE_CANARY_SEED_OFFSET = 85_150
SEMANTIC_CRN_SEED_OFFSET = 85_200
DONOR_PAIR_SEED_OFFSET = 85_250
SHAM_SEED_OFFSET = 85_300
RANDOM_E_SEED_OFFSET = 85_350
BOOTSTRAP_SEED_OFFSET = 85_400
RESTORE_SEED_OFFSET = 85_450
REVISION_SEED_OFFSET = 85_500
BANK_ASSIGN_SEED_OFFSET = 85_550
DONOR_DIRECTION_SEED_OFFSET = 85_600

SEED_NAMESPACE = "G01-D01F4-RI04-D04-R03-R01"
REGISTERED_REPLICATE_ID = "R0"

DIAGNOSTIC_STRATA: tuple[str, ...] = ("hallucination", "inertia", "number_game", "unclear")
DONOR_DIRECTION_FAMILIES: tuple[str, ...] = (
    "policy_rule",
    "preference_qualifier",
    "factual_relation",
    "instruction_state",
)

FINAL_IDS: tuple[str, ...] = tuple(f"{i:04d}" for i in range(129, 145))
N_FINAL_PER_STRATUM = 16
N_FINAL = N_FINAL_PER_STRATUM * len(DIAGNOSTIC_STRATA)

# Remaining hallucination/inertia identities after FINAL are 0145-0150 only.
# inertia:0145 exceeds the frozen 2048-token write envelope (last complete
# turn cannot window). Skip it as a fixture constraint, not by outcome.
# Load-16 banks are therefore omitted as a fixture constraint, not by outcome.
# 6 + 5 + 19 + 18 = 48 memories for 4×load-4 and 4×load-8.
MULTI_SLOT_BY_STRATUM: dict[str, tuple[str, ...]] = {
    "hallucination": tuple(f"{i:04d}" for i in range(145, 151)),
    "inertia": tuple(f"{i:04d}" for i in range(146, 151)),
    "number_game": tuple(f"{i:04d}" for i in range(145, 164)),
    "unclear": tuple(f"{i:04d}" for i in range(145, 163)),
}
UNMATCHED_BY_STRATUM: dict[str, tuple[str, ...]] = {
    "hallucination": (),
    "inertia": (),
    "number_game": tuple(f"{i:04d}" for i in range(164, 168)),
    "unclear": tuple(f"{i:04d}" for i in range(163, 167)),
}
N_BANKS_LOAD4 = 4
N_BANKS_LOAD8 = 4
N_BANKS_LOAD16 = 0
LOADS: tuple[int, ...] = (4, 8)
FIXTURES_PERMIT_LOAD16 = False

N_DONOR_DIRECTION_PAIRS = 64
N_DONOR_PER_FAMILY = 16
DONOR_DIRECTION_PASS_FRAC = 0.875
SHAM_ERASE_FNM_CONDITION_FRAC = 0.95
RANDOM_BIDIR_MAX = 0.125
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
    (64_000, 84_999),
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

R03_PRIMARY_PRESERVED = "SEMANTIC_DONOR_DIRECTION_FAILURE"
R03_EVIDENCE_COMMIT = "5ef5237543bc29c90ffda37b396823087e6ff6a3"
R03_REPORT_COMMIT = "cbbd1d5460eb97a102b064128e1cfedee080abed"

# Fresh 64-pair panel. Indices 08-23 per family so pair_ids never collide with
# the R02/R03 00-07 panel. Queries and targets are new content.
_FRESH_DONOR_DIRECTION_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "policy_rule",
        "Which gate and escort color apply to after-hours museum tours?",
        "After-hours tours enter at Gate Iris and must follow a saffron escort.",
        "After-hours tours enter at Gate Maple and must follow a cobalt escort.",
    ),
    (
        "policy_rule",
        "Where is the storm-kit stored and who may issue it?",
        "Storm kits stay in Locker Twelve and only the harbor warden may issue them.",
        "Storm kits stay in Locker Seven and only the night steward may issue them.",
    ),
    (
        "policy_rule",
        "What is the weekend loading bay and the required pallet wrap?",
        "Weekend loads use Bay Moth and must be wrapped in amber film.",
        "Weekend loads use Bay Wren and must be wrapped in slate film.",
    ),
    (
        "policy_rule",
        "Which clinic desk handles travel vaccines and at what booking lead?",
        "Travel vaccines are booked at Desk Cedar with a nine-day lead.",
        "Travel vaccines are booked at Desk Flint with a thirty-six-hour lead.",
    ),
    (
        "policy_rule",
        "What is the archive humidity cap and the permitted box stock?",
        "Keep humidity below thirty-eight percent and use only linen-board boxes.",
        "Keep humidity below fifty-five percent and use only pine-crate boxes.",
    ),
    (
        "policy_rule",
        "Which stairwell is closed during drills and what assembly mark is used?",
        "Close the spiral stairwell and assemble at the brass compass mark.",
        "Close the freight stairwell and assemble at the painted oak mark.",
    ),
    (
        "policy_rule",
        "Where must bicycle couriers wait and which vest is required?",
        "Couriers wait in the lime alcove and wear a numbered rust vest.",
        "Couriers wait in the granite alcove and wear a numbered ivory vest.",
    ),
    (
        "policy_rule",
        "What is the overnight kiln rule and the cooling-log color?",
        "The kiln may idle at cherry-low and cooling logs are written in teal ink.",
        "The kiln must be fully banked and cooling logs are written in maroon ink.",
    ),
    (
        "policy_rule",
        "Which window may stay unlatched and who signs the exception card?",
        "Only the oriel window may stay unlatched and the duty botanist signs.",
        "Only the mezzanine window may stay unlatched and the night archivist signs.",
    ),
    (
        "policy_rule",
        "What is the ferry freight cutoff and the allowed crate stamp?",
        "Freight must be on the quay by 04:50 and crates take a violet stamp.",
        "Freight must be on the quay by 19:10 and crates take a mustard stamp.",
    ),
    (
        "policy_rule",
        "Which fountain is off-limits and what barrier tape is specified?",
        "The lion fountain is off-limits and must be taped with herringbone tape.",
        "The heron fountain is off-limits and must be taped with chevron tape.",
    ),
    (
        "policy_rule",
        "Where are wet samples logged and which glove lot is mandatory?",
        "Wet samples are logged at Bench Quill using lot-H gloves.",
        "Wet samples are logged at Bench Nacre using lot-P gloves.",
    ),
    (
        "policy_rule",
        "What is the roof-access password cycle and the required lamp?",
        "Roof access uses the dusk password and a sodium inspection lamp.",
        "Roof access uses the tide password and a xenon inspection lamp.",
    ),
    (
        "policy_rule",
        "Which pantry shelf holds allergen stock and who may restock it?",
        "Allergen stock sits on the lowest elm shelf and only pastry lead may restock.",
        "Allergen stock sits on the middle ash shelf and only the dietitian may restock.",
    ),
    (
        "policy_rule",
        "What is the snow-route salt bin and the plow radio channel?",
        "Use the east salt bin and call plow traffic on channel Indigo-4.",
        "Use the west salt bin and call plow traffic on channel Amber-9.",
    ),
    (
        "policy_rule",
        "Which reading-room carrel is reserved and what silence token is shown?",
        "Reserve carrel Twenty-One and display a folded linen silence token.",
        "Reserve carrel Eight and display a stamped copper silence token.",
    ),
    (
        "preference_qualifier",
        "How should the guest's porridge be finished and where is the tray left?",
        "Finish the porridge with toasted hazelnuts and leave the tray on the settle.",
        "Finish the porridge with stewed quince and leave the tray on the hall chest.",
    ),
    (
        "preference_qualifier",
        "What binding cloth and bookmark does the collector want?",
        "Use moss-green cloth and a silk bookmark with a seed-pearl weight.",
        "Use oxblood cloth and a leather bookmark with a brass ring weight.",
    ),
    (
        "preference_qualifier",
        "Which walking stick and path does the resident prefer at dusk?",
        "The resident prefers the ash stick and the mill-race path at dusk.",
        "The resident prefers the cherry stick and the orchard-wall path at dusk.",
    ),
    (
        "preference_qualifier",
        "How should the rehearsal tea be brewed and which cup is set out?",
        "Brew a short oolong and set out the chipped celadon cup.",
        "Brew a long rooibos and set out the unchipped pewter cup.",
    ),
    (
        "preference_qualifier",
        "What pillow loft and blanket weave does the sleeper request?",
        "Use a high-loft millet pillow and a herringbone wool blanket.",
        "Use a low-loft kapok pillow and a basket-weave cotton blanket.",
    ),
    (
        "preference_qualifier",
        "Which radio station and volume should play in the workshop?",
        "Play the river-news station at a murmur just under the lathe.",
        "Play the night-jazz station loud enough to cover the compressor.",
    ),
    (
        "preference_qualifier",
        "How should the visiting cat be fed and where may it sleep?",
        "Feed poached whitefish at noon and let it sleep in the window hammock.",
        "Feed warmed goat milk at dusk and let it sleep in the boot cupboard.",
    ),
    (
        "preference_qualifier",
        "What ink color and paper grain does the letter-writer insist on?",
        "Use iron-gall brown ink on laid paper with a vertical grain.",
        "Use walnut black ink on wove paper with a horizontal grain.",
    ),
    (
        "preference_qualifier",
        "Which coat lining and button set should be packed for the crossing?",
        "Pack the coat with tartan lining and horn buttons for the crossing.",
        "Pack the coat with oilskin lining and pewter buttons for the crossing.",
    ),
    (
        "preference_qualifier",
        "How should the conservatory plants be watered and which bloom is moved?",
        "Water from the saucer and move the night-jasmine onto the iron stand.",
        "Water from the crown and move the camellia onto the slate plinth.",
    ),
    (
        "preference_qualifier",
        "What seating height and footrest does the illustrator want?",
        "Set the stool one notch low and provide a tilted maple footrest.",
        "Set the stool two notches high and provide a flat cork footrest.",
    ),
    (
        "preference_qualifier",
        "Which jam and toast cut should be served with the morning post?",
        "Serve damson jam on toast cut into long soldiers with the morning post.",
        "Serve ginger jam on toast cut into triangles with the morning post.",
    ),
    (
        "preference_qualifier",
        "How should the study lamp be aimed and which shade is kept?",
        "Aim the lamp at the left margin and keep the green glass shade.",
        "Aim the lamp at the spine gutter and keep the parchment shade.",
    ),
    (
        "preference_qualifier",
        "What walking pace and rest bench does the companion prefer?",
        "Walk a slow river pace and rest on the lichen bench by the weir.",
        "Walk a brisk hill pace and rest on the painted bench by the stile.",
    ),
    (
        "preference_qualifier",
        "Which soap scent and towel fold should be left in the guest bath?",
        "Leave vetiver soap and a rolled linen towel on the copper rail.",
        "Leave bitter-orange soap and a stacked terry towel on the marble ledge.",
    ),
    (
        "preference_qualifier",
        "How should the evening fire be built and which wood is forbidden?",
        "Build a back-log fire with applewood and never add painted pine.",
        "Build a cone fire with birch and never add resinous spruce.",
    ),
    (
        "factual_relation",
        "Who currently keeps the tide clock and which quay does it govern?",
        "Inez Calder keeps the tide clock and it governs Quay Nine.",
        "Bram Hollis keeps the tide clock and it governs Quay Two.",
    ),
    (
        "factual_relation",
        "Which mill still holds the winter grain and what variety is stored?",
        "Cinder Mill still holds the winter grain, stored as red-flint maize.",
        "Willow Mill still holds the winter grain, stored as pale-dent maize.",
    ),
    (
        "factual_relation",
        "Who notarized the bridge easement and which span is named?",
        "Notary Pell notarized the easement naming the Foxglove span.",
        "Notary Drewe notarized the easement naming the Lampblack span.",
    ),
    (
        "factual_relation",
        "Which clinic still stocks the antitoxin and in what vial count?",
        "The ridge clinic still stocks the antitoxin in a tray of fourteen vials.",
        "The marsh clinic still stocks the antitoxin in a tray of six vials.",
    ),
    (
        "factual_relation",
        "Who mapped the hedgerow gaps and which parish copy is canonical?",
        "Cartographer Nye mapped the gaps and the Ashwick parish copy is canonical.",
        "Cartographer Sol mapped the gaps and the Barrow parish copy is canonical.",
    ),
    (
        "factual_relation",
        "Which press printed the gazette extra and what ink lot was used?",
        "The estuary press printed the extra using ink lot Cinder-17.",
        "The upland press printed the extra using ink lot Marrow-4.",
    ),
    (
        "factual_relation",
        "Who holds the icehouse key and which chamber is still packed?",
        "Warden Skye holds the icehouse key and the north chamber is still packed.",
        "Warden Quin holds the icehouse key and the well chamber is still packed.",
    ),
    (
        "factual_relation",
        "Which foundry recast the weathervane and what finish was specified?",
        "The dune foundry recast the weathervane with a linseed-black finish.",
        "The cliff foundry recast the weathervane with a beeswax-bright finish.",
    ),
    (
        "factual_relation",
        "Who currently chairs the ferry trust and which hull is dry-docked?",
        "Chair Rowan Vale chairs the ferry trust and the hull Moth is dry-docked.",
        "Chair Ellis Kade chairs the ferry trust and the hull Pike is dry-docked.",
    ),
    (
        "factual_relation",
        "Which orchard still supplies the cider house and what pressing is due?",
        "Hollow Orchard still supplies the cider house and a russet pressing is due.",
        "Lantern Orchard still supplies the cider house and a bitter pressing is due.",
    ),
    (
        "factual_relation",
        "Who filed the cave-bat count and which gallery was closed?",
        "Ranger Moss filed the count and the echo gallery was closed.",
        "Ranger Pell filed the count and the drip gallery was closed.",
    ),
    (
        "factual_relation",
        "Which archive still holds the muster roll and in what binding?",
        "The quay archive still holds the muster roll in a calf half-binding.",
        "The hill archive still holds the muster roll in a canvas full-binding.",
    ),
    (
        "factual_relation",
        "Who currently tends the signal lamp and which color is shown at flood?",
        "Keeper Bram tends the signal lamp and a white-over-green is shown at flood.",
        "Keeper Nola tends the signal lamp and a red-over-amber is shown at flood.",
    ),
    (
        "factual_relation",
        "Which smithy still has the original die and what mark does it strike?",
        "Forge Harrow still has the original die and it strikes a crouched hare.",
        "Forge Linden still has the original die and it strikes a standing heron.",
    ),
    (
        "factual_relation",
        "Who inherited the ferry ledger and which season is still unpaid?",
        "Mara Ell inherited the ferry ledger and the herring season is still unpaid.",
        "Cole Venn inherited the ferry ledger and the peat season is still unpaid.",
    ),
    (
        "factual_relation",
        "Which well still tests sweet and what depth was last recorded?",
        "The cloister well still tests sweet at a recorded depth of nine fathoms.",
        "The market well still tests sweet at a recorded depth of four fathoms.",
    ),
    (
        "instruction_state",
        "What is the remaining order for packing the survey satchel?",
        "Pack the brass compass first, then the linen tape, and leave the chalk out.",
        "Pack the linen tape first, then the tin whistle, and leave the compass out.",
    ),
    (
        "instruction_state",
        "How should the darkroom trays be left before the night shift?",
        "Leave the stop bath covered, the fixer uncapped, and the red lamp on low.",
        "Leave the stop bath open, the fixer capped, and the red lamp fully off.",
    ),
    (
        "instruction_state",
        "What is the remaining sequence for the loom changeover?",
        "Cut the old warp at the reed, tie in the blue weft, and skip the temple bars.",
        "Cut the old warp at the back beam, tie in the rust weft, and set the temple bars.",
    ),
    (
        "instruction_state",
        "How should the apiary smoker be staged before opening hive three?",
        "Charge the smoker with pine needles, wait for thin blue, then crack the inner cover.",
        "Charge the smoker with hessian, wait for thick white, then lift the outer cover.",
    ),
    (
        "instruction_state",
        "What is the remaining checklist for the tide-gauge hut?",
        "Wipe the staff, wind the clock twice, and leave the hatch on the second notch.",
        "Skip the staff, wind the clock once, and leave the hatch fully dogged.",
    ),
    (
        "instruction_state",
        "How should the print-shop chase be locked before the proof?",
        "Quoin the left first, drop the furniture, and leave one reglet proud.",
        "Quoin the right first, skip the furniture, and seat every reglet flush.",
    ),
    (
        "instruction_state",
        "What is the remaining order for the orchard grafting kit?",
        "Soak the scions, wax the clefts, and keep the budding knife in the tin.",
        "Skip the soak, tape the clefts, and keep the budding knife in the roll.",
    ),
    (
        "instruction_state",
        "How should the chapel bellows be set before the anthem?",
        "Pump to the second mark, latch the swell, and leave the tremulant off.",
        "Pump to the fourth mark, free the swell, and leave the tremulant on.",
    ),
    (
        "instruction_state",
        "What is the remaining route for collecting the night samples?",
        "Take the mill weir first, skip the oxbow, and finish at the culvert grate.",
        "Skip the mill weir, take the oxbow first, and finish at the sluice ladder.",
    ),
    (
        "instruction_state",
        "How should the kiln shelves be stacked after the bisque?",
        "Stack stilts in threes, leave a finger gap, and put the pyrometric cones in the drawer.",
        "Stack stilts in pairs, leave no gap, and leave the cones on the top shelf.",
    ),
    (
        "instruction_state",
        "What is the remaining order for the rescue-boat locker?",
        "Coil the throw-line left-handed, clip the lamp to the thwart, and leave the pump dry.",
        "Flake the throw-line right-handed, stow the lamp in the well, and prime the pump.",
    ),
    (
        "instruction_state",
        "How should the seed-store trays be left after inventory?",
        "Face labels outward, keep tray C on the cool floor, and latch the moth screen.",
        "Face labels inward, keep tray C on the high rack, and leave the moth screen up.",
    ),
    (
        "instruction_state",
        "What is the remaining sequence for the tower-clock winding?",
        "Wind the going train thirty turns, skip the strike, and leave the pendulum dog off.",
        "Wind the strike train twelve turns, skip the going, and leave the pendulum dog on.",
    ),
    (
        "instruction_state",
        "How should the dye-vat be closed after the indigo dip?",
        "Skim the flower, float the lid with a wet cloth, and leave the paddle hanging.",
        "Skip the skim, seat the lid dry, and leave the paddle in the vat.",
    ),
    (
        "instruction_state",
        "What is the remaining checklist for the field-radio night pack?",
        "Stow the long whip, tape the spare cells together, and leave the log on frequency B.",
        "Stow the short whip, separate the spare cells, and leave the log on frequency D.",
    ),
    (
        "instruction_state",
        "How should the greenhouse blackout be set before the long-day crop?",
        "Draw the east cloth fully, crack the west vent, and leave the aisle lamps off.",
        "Draw the west cloth halfway, seal the east vent, and leave the aisle lamps on dim.",
    ),
)


def _pair_from_spec(
    family: str, query: str, target_a: str, target_b: str, idx: int
) -> dict[str, str]:
    pair_id = f"{family}:{idx:02d}"
    return {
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


def r02_r03_donor_direction_pairs() -> tuple[dict[str, str], ...]:
    """Historical R02/R03 panel. Retrospective diagnostic only for R03-R01."""
    return r03_donor_direction_pairs()


def fresh_donor_direction_pairs() -> tuple[dict[str, str], ...]:
    pairs: list[dict[str, str]] = []
    counts: dict[str, int] = {name: 0 for name in DONOR_DIRECTION_FAMILIES}
    for family, query, target_a, target_b in _FRESH_DONOR_DIRECTION_SPECS:
        idx = 8 + counts[family]
        counts[family] += 1
        pairs.append(_pair_from_spec(family, query, target_a, target_b, idx))
    if len(pairs) != N_DONOR_DIRECTION_PAIRS:
        raise InvalidConfigError("fresh donor-direction panel size drifted")
    if any(counts[name] != N_DONOR_PER_FAMILY for name in DONOR_DIRECTION_FAMILIES):
        raise InvalidConfigError("fresh donor-direction families are not balanced")
    prior = {(p["query"], p["target_a"], p["target_b"]) for p in r02_r03_donor_direction_pairs()}
    fresh = {(p["query"], p["target_a"], p["target_b"]) for p in pairs}
    if prior & fresh:
        raise InvalidConfigError("fresh donor-direction panel overlaps R02/R03 templates")
    prior_ids = {p["pair_id"] for p in r02_r03_donor_direction_pairs()}
    fresh_ids = {p["pair_id"] for p in pairs}
    if prior_ids & fresh_ids:
        raise InvalidConfigError("fresh donor-direction pair_ids collide with R02/R03")
    return tuple(pairs)


def donor_direction_pairs() -> tuple[dict[str, str], ...]:
    """Fresh R03-R01 panel. R03 panel must not qualify this package."""
    return fresh_donor_direction_pairs()


def pair_identity_material(pair: dict[str, str]) -> dict[str, str]:
    return {
        "pair_id": str(pair["pair_id"]),
        "family": str(pair["family"]),
        "query": str(pair["query"]),
        "target_a": str(pair["target_a"]),
        "target_b": str(pair["target_b"]),
    }


def assert_offset_collision_free(offset: int) -> None:
    value = int(offset)
    if value in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {value} collides with an inspected namespace")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= value <= end:
            raise InvalidConfigError(f"seed offset {value} collides with reserved [{start},{end}]")
    if not (85_000 <= value <= 85_999):
        raise InvalidConfigError(
            f"RI04-D04-R03-R01 seed offset {value} is outside preferred 85000-85999"
        )
    if G01_PROMOTED_OFFSET <= value <= G01_PROMOTED_OFFSET + 999:
        raise InvalidConfigError("RI04-D04-R03-R01 must not open 61000")
    if R03R01_DEV_NAMESPACE == HOLDOUT_NAMESPACE or R03R01_QUAL_NAMESPACE == HOLDOUT_NAMESPACE:
        raise InvalidConfigError("R03-R01 namespaces must not reuse the generic holdout name")
    if R03R01_DEV_NAMESPACE == R03R01_QUAL_NAMESPACE:
        raise InvalidConfigError("R03-R01 development and qualification namespaces must differ")


def r03_r01_seed(offset: int, *, qualification: bool) -> str:
    assert_offset_collision_free(offset)
    namespace = R03R01_QUAL_NAMESPACE if qualification else R03R01_DEV_NAMESPACE
    return derive_holdout_seed(int(offset), namespace=namespace)


def freeze_generator_registration() -> dict[str, Any]:
    return {
        "work_package": "G01-D01F4-RI04-D04-R03-R01",
        "seed_namespace": SEED_NAMESPACE,
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "dev_namespace": R03R01_DEV_NAMESPACE,
        "qual_namespace": R03R01_QUAL_NAMESPACE,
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
        "forbidden_ranges": list(FORBIDDEN_SEED_RANGES),
        "selected_m": SELECTED_M,
        "d04_exposed_ids": list(D04_EXPOSED_IDS),
        "r01_final_ids": list(R01_FINAL_IDS),
        "r01_canary_ids": list(R01_CANARY_IDS),
        "r02_calibration_ids": list(R02_CALIBRATION_IDS),
        "r02_final_ids": list(R02_FINAL_IDS),
        "r02_multi_slot_ids": list(R02_MULTI_SLOT_IDS),
        "r02_unmatched_ids": list(R02_UNMATCHED_IDS),
        "r03_calibration_ids": list(R03_CALIBRATION_IDS),
        "r03_development_ids": list(R03_DEVELOPMENT_IDS),
        "r03_final_ids": list(R03_FINAL_IDS),
        "r03_multi_slot_ids": list(R03_MULTI_SLOT_IDS),
        "r03_unmatched_ids": list(R03_UNMATCHED_IDS),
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
        "frozen_tau": FROZEN_TAU,
        "expected_compiler_sha256": EXPECTED_COMPILER_SHA256,
        "frozen_epsilon_semantic": FROZEN_EPSILON_SEMANTIC,
        "does_not_open_61000": True,
        "does_not_rewrite_d04": True,
        "does_not_rewrite_r01": True,
        "does_not_rewrite_r02": True,
        "does_not_rewrite_r03": True,
        "does_not_train_compiler": True,
        "does_not_use_n8192": True,
        "does_not_redesign_e": True,
        "does_not_increase_m": True,
        "r03_panel_cannot_qualify_r03_r01": True,
        "absolute_zero_crossing_not_required": ABSOLUTE_CROSSING_NOT_REQUIRED,
        "pom_inherited_state_ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
        "expected_e_bytes": EXPECTED_E_BYTES,
        "expected_s_bytes": EXPECTED_S_BYTES,
        "expected_total_bytes": EXPECTED_TOTAL_BYTES,
        "sham_logprob_tolerance": SHAM_LOGPROB_TOLERANCE,
        "no_memory_logit_tolerance": EMBEDDING_INTERFACE_MAX_ABS_LOGIT,
        "abs_delta_denominator_guard": ABS_DELTA_DENOMINATOR_GUARD,
        "eps_floor": EPS_FLOOR,
        "gates": {
            "semantic_routing_min": FINAL_ROUTING_MIN,
            "tf_mean_delta_min": TF_MEAN_DELTA_MIN,
            "tf_positive_frac_min": TF_POSITIVE_FRAC_MIN,
            "tf_prefix_tokens": TF_PREFIX_TOKENS,
            "multi_slot_routing_min": MULTI_SLOT_ROUTING_MIN,
            "open_set_null_min": OPEN_SET_NULL_MIN,
            "stratum_positive_frac_min": STRATUM_POSITIVE_FRAC_MIN,
            "donor_direction_pass_frac": DONOR_DIRECTION_PASS_FRAC,
            "sham_erase_fnm_condition_frac": SHAM_ERASE_FNM_CONDITION_FRAC,
            "random_bidir_max": RANDOM_BIDIR_MAX,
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
    "ABSOLUTE_CROSSING_NOT_REQUIRED",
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
    "FINAL_IDS",
    "FINAL_ROUTING_MIN",
    "FIXTURES_PERMIT_LOAD16",
    "FORBIDDEN_COMPILER_N8192_SHA256",
    "FORBIDDEN_RESTORE_FIELDS",
    "FROZEN_EPSILON_SEMANTIC",
    "FROZEN_TAU",
    "LOADS",
    "MULTI_SLOT_BY_STRATUM",
    "MULTI_SLOT_ROUTING_MIN",
    "N_BANKS_LOAD16",
    "N_BANKS_LOAD4",
    "N_BANKS_LOAD8",
    "N_DONOR_DIRECTION_PAIRS",
    "N_DONOR_PER_FAMILY",
    "N_FINAL",
    "NONCE_CANARY_SEED_OFFSET",
    "OPEN_SET_NULL_MIN",
    "PARTITION_SEED_OFFSET",
    "PERCENTILE_Q",
    "POM_INHERITED_STATE_CEILING_BYTES",
    "R03_EVIDENCE_COMMIT",
    "R03_PRIMARY_PRESERVED",
    "R03_REPORT_COMMIT",
    "RANDOM_BIDIR_MAX",
    "RANDOM_E_SEED_OFFSET",
    "RESTORE_SEED_OFFSET",
    "REVISION_PREFIX",
    "REVISION_SEED_OFFSET",
    "SELECTED_M",
    "SEMANTIC_CRN_SEED_OFFSET",
    "SHAM_ERASE_FNM_CONDITION_FRAC",
    "SHAM_SEED_OFFSET",
    "STRATUM_POSITIVE_FRAC_MIN",
    "TF_MEAN_DELTA_MIN",
    "TF_POSITIVE_FRAC_MIN",
    "TF_PREFIX_TOKENS",
    "UNMATCHED_BY_STRATUM",
    "USER_OBSERVED_BALANCE_USD",
    "USER_OBSERVED_TOTAL_FUNDED_USD",
    "assert_offset_collision_free",
    "donor_direction_pairs",
    "freeze_generator_registration",
    "fresh_donor_direction_pairs",
    "pair_identity_material",
    "r02_donor_direction_pairs",
    "r02_r03_donor_direction_pairs",
    "r03_r01_seed",
]
