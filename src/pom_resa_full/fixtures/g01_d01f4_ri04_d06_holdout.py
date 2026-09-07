"""G01-D01F4-RI04-D06 fixtures: direct M=1 construction localization.

Collision-free with all prior seed ranges including RI04-D05 86000-86999.
Preferred D06 seed range: 87000-87999.

Does not open 61000. Does not rewrite D05 or earlier packages.
Does not train a compiler, history->E writer, or governance.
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
    DEV_HOLDOUT_PROBE_KINDS,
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
    N_DEV_HOLDOUT_PROBES,
    N_FINAL_HOLDOUT_PROBES,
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
    dev_holdout_probes_for_side as d05_dev_holdout_probes_for_side,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    development_directional_pairs as d05_development_pairs,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    final_holdout_probes_for_side as d05_final_holdout_probes_for_side,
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
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed

D06_DEV_NAMESPACE = "resa-full-g01-d01f4-ri04-d06-development-v0.1"
D06_LOCAL_FINAL_NAMESPACE = "resa-full-g01-d01f4-ri04-d06-local-final-v0.1"

PARTITION_SEED_OFFSET = 87_050
STUDY_PROBE_SEED_OFFSET = 87_150
TEACHER_CACHE_SEED_OFFSET = 87_200
SHUFFLED_REAL_SEED_OFFSET = 87_250
UNRELATED_REAL_SEED_OFFSET = 87_300
PERM_TEST_SEED_OFFSET = 87_350
RANDOM_TOKEN_SEED_OFFSET = 87_400
BOOTSTRAP_SEED_OFFSET = 87_450
GEOMETRY_DIAG_SEED_OFFSET = 87_500

SEED_NAMESPACE = "G01-D01F4-RI04-D06"
REGISTERED_REPLICATE_ID = "R0"

N_DIRECTION_PAIRS = 32
N_PER_FAMILY = 8
DONOR_DIRECTION_PASS_FRAC = 0.875
N_PERM_TEST = 10_000
BOOTSTRAP_N = 1000
RANDOM_IS_DIAGNOSTIC_NOT_GATE = True
ABSOLUTE_CROSSING_NOT_REQUIRED = True

OBJ0_C1_STEPS = 160
OBJ0_C2_STEPS = 320
OBJ0_C3_STEPS = 640
OBJ1_STEPS = 320
MAX_OBJ0_STEPS = 640
C3_DEV_IMPROVEMENT_MIN = 0.03125
C3_STUDY_KL_RELATIVE_DROP_MIN = 0.10
STUDY_PREF_AGREE_MIN = 0.95
LAMBDA_DELTA = 1.0
EXPECTED_NORM_CEILING = 1.787191
N_LOCAL_FINAL_HOLDOUT_PROBES = N_FINAL_HOLDOUT_PROBES

LOCAL_FINAL_PROBE_KINDS: tuple[str, ...] = (
    "final_identity_q_final",
    "final_clerk_readback",
    "final_incompatible_which",
    "final_still_current",
)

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
    (64_000, 86_999),
)

# family, topic, q_final, a1, a2, b1, b2. Fresh D06 identities only.
_PAIR_SPECS: tuple[tuple[str, str, str, str, str, str, str], ...] = (
    (
        "policy_rule",
        "peat-bog tramway",
        "Which bog face may be cut overnight and what tram gauge is laid?",
        "Cut the west hag",
        "lay a two-foot wooden tram",
        "Cut the east hag",
        "lay a thirty-inch iron tram",
    ),
    (
        "policy_rule",
        "saffron loft drying",
        "Which rack is used for overnight stigmas and what mesh is hung?",
        "Use the north horsehair rack",
        "hang a coarse linen mesh",
        "Use the south willow rack",
        "hang a fine silk mesh",
    ),
    (
        "policy_rule",
        "tin-stream buddle",
        "Which buddle may run after dark and what riffle spacing is kept?",
        "Run Buddle Cinder",
        "keep riffles two thumbs apart",
        "Run Buddle Spar",
        "keep riffles one palm apart",
    ),
    (
        "policy_rule",
        "slate-incline brake",
        "Which drum is locked at knock-off and what pin is inserted?",
        "Lock the lower drum",
        "insert the oak fid pin",
        "Lock the upper drum",
        "insert the iron cotter pin",
    ),
    (
        "policy_rule",
        "eel-weir night set",
        "Which basket is lowered and what moon-phase is allowed?",
        "Lower the osier throat-basket",
        "only on a waxing moon",
        "Lower the willow side-basket",
        "only on a waning moon",
    ),
    (
        "policy_rule",
        "hop-oast kiln floor",
        "Which kiln may be charged and what hair-cloth is spread?",
        "Charge Kiln Bramble",
        "spread the old horsehair cloth",
        "Charge Kiln Sloe",
        "spread the new goat-hair cloth",
    ),
    (
        "policy_rule",
        "charcoal-clamp vent",
        "Which vent is left open and what turf thickness is packed?",
        "Leave the lee vent open",
        "pack a hand-span of turf",
        "Leave the weather vent open",
        "pack two fingers of turf",
    ),
    (
        "policy_rule",
        "flax-retting pond",
        "Which pond is filled and what stake pattern is used?",
        "Fill Pond Nettle",
        "drive stakes in a diamond",
        "Fill Pond Dock",
        "drive stakes in a square",
    ),
    (
        "preference_qualifier",
        "peat-cutter breakfast",
        "How should the kettle porridge be salted and where is the mug hung?",
        "Salt it after the first boil",
        "hang the mug on the tram-nail",
        "Salt it in the dry meal",
        "hang the mug on the hut peg",
    ),
    (
        "preference_qualifier",
        "saffron-picker gloves",
        "Which cuff length and thumb patch should be packed?",
        "Pack short cuffs",
        "with a doeskin thumb patch",
        "Pack long cuffs",
        "with a calfskin thumb patch",
    ),
    (
        "preference_qualifier",
        "tin-streamer's pipe",
        "What tobacco blend and cap should be packed for the buddle watch?",
        "Pack a dry sloe blend",
        "under a dented pewter cap",
        "Pack a wet willow blend",
        "under a smooth brass cap",
    ),
    (
        "preference_qualifier",
        "slate-splitter stool",
        "What seat tilt and foot-block does the splitter want?",
        "Tilt the seat toward the riving",
        "provide a beveled ash block",
        "Tilt the seat toward the waste",
        "provide a flat elm block",
    ),
    (
        "preference_qualifier",
        "eel-catcher's lamp",
        "How high should the lantern hang and which chimney glass is kept?",
        "Hang it two spans above the board",
        "keep the green chimney glass",
        "Hang it one span above the board",
        "keep the clear chimney glass",
    ),
    (
        "preference_qualifier",
        "hop-picker ale",
        "Which barrel tap and cheese rind should be set out at crib-time?",
        "Tap the small oak firkin",
        "set out a dry-rind truckle",
        "Tap the large pine keg",
        "set out a washed-rind round",
    ),
    (
        "preference_qualifier",
        "charcoal-burner's coat",
        "Which lining and toggle row should be worn on the night watch?",
        "Wear felt lining",
        "fasten the upper toggle row",
        "Wear oilskin lining",
        "fasten the lower toggle row",
    ),
    (
        "preference_qualifier",
        "flax-retting boots",
        "What boot grease and gaiter buckle is wanted at the pond?",
        "Use tallow with birch tar",
        "buckle the gaiter on the outside",
        "Use neat's-foot only",
        "buckle the gaiter on the inside",
    ),
    (
        "factual_relation",
        "peat-bog boundary stone",
        "Which stone marks the west cut and who last recut the letters?",
        "The fox-head stone marks it",
        "the parish mason recut the letters",
        "The hare-head stone marks it",
        "the estate steward recut the letters",
    ),
    (
        "factual_relation",
        "saffron loft hygrometer",
        "Where does the hygrometer hang and what reading is logged at dusk?",
        "It hangs on the north post",
        "dusk is logged as hair-dry",
        "It hangs on the south beam",
        "dusk is logged as hair-damp",
    ),
    (
        "factual_relation",
        "tin-stream adit mouth",
        "Which adit is the working mouth and what timber stamp is on the lintel?",
        "Adit Wheal-Fen is working",
        "the lintel bears a crow-foot stamp",
        "Adit Wheal-Moor is working",
        "the lintel bears a mill-rind stamp",
    ),
    (
        "factual_relation",
        "slate-quarry millwright",
        "Who last dressed the saw and which bench holds the files?",
        "The visiting millwright dressed it",
        "the files sit on the window bench",
        "The resident millwright dressed it",
        "the files sit on the door bench",
    ),
    (
        "factual_relation",
        "eel-weir census board",
        "Which board lists the night count and what chalk grade is used?",
        "The river-side board lists it",
        "soft white chalk is used",
        "The bank-side board lists it",
        "hard yellow chalk is used",
    ),
    (
        "factual_relation",
        "hop-oast weather vane",
        "Which vane is the working one and what paint remains on the arrow?",
        "The west gable vane is working",
        "red lead remains on the arrow",
        "The east gable vane is working",
        "black tar remains on the arrow",
    ),
    (
        "factual_relation",
        "charcoal clamp date-stick",
        "Where is the date-stick kept and what notch marks this burn?",
        "It is kept in the hut rafter",
        "a double nick marks this burn",
        "It is kept in the turf chest",
        "a single nick marks this burn",
    ),
    (
        "factual_relation",
        "flax pond sluice-mark",
        "Which notch is the high-water mark and who recut it last spring?",
        "The upper willow notch is high-water",
        "the ditcher recut it last spring",
        "The lower alder notch is high-water",
        "the keeper recut it last spring",
    ),
    (
        "instruction_state",
        "peat tram night-stop",
        "After the last bog skip, which brake is set and where is the lantern left?",
        "Set the downhill sprag",
        "leave the lantern on the bog-sleeper",
        "Set the uphill sprag",
        "leave the lantern on the hut-hook",
    ),
    (
        "instruction_state",
        "saffron loft close-down",
        "Before leaving the loft, which shutter is bolted and where is the key hung?",
        "Bolt the river shutter",
        "hang the key on the stair nail",
        "Bolt the orchard shutter",
        "hang the key on the press hook",
    ),
    (
        "instruction_state",
        "tin-stream wash-up",
        "After the last buddle run, which plug is pulled and where is the shovel stood?",
        "Pull the lower launder plug",
        "stand the shovel against the kibble",
        "Pull the upper launder plug",
        "stand the shovel against the huddle",
    ),
    (
        "instruction_state",
        "slate-incline lock-down",
        "When the last slab is down, which pawl is dropped and where is the token hung?",
        "Drop the valley pawl",
        "hang the token on the brake post",
        "Drop the ridge pawl",
        "hang the token on the cabin latch",
    ),
    (
        "instruction_state",
        "eel-weir strike-nets",
        "When the run ends, which net is first lifted and where is it hung to drip?",
        "Lift the throat net first",
        "hang it from the weir-rail",
        "Lift the wing net first",
        "hang it from the hut-beam",
    ),
    (
        "instruction_state",
        "hop-oast damper-set",
        "After the last charging, which damper is pinned and where is the rake left?",
        "Pin the ash damper",
        "leave the rake on the cooling floor",
        "Pin the elm damper",
        "leave the rake on the charging loft",
    ),
    (
        "instruction_state",
        "charcoal-clamp night-watch",
        "During the night watch, which vent is checked first and where is the poke stored?",
        "Check the lee vent first",
        "store the poke under the turf seat",
        "Check the weather vent first",
        "store the poke under the hut bench",
    ),
    (
        "instruction_state",
        "flax-pond morning-open",
        "At first light, which sluice is cracked and where is the weed-rake left?",
        "Crack the inlet sluice",
        "leave the rake on the plank walk",
        "Crack the outlet sluice",
        "leave the rake on the bank stone",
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
    pair_id = f"d06-{family}-{idx:02d}"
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


def development_directional_pairs() -> tuple[dict[str, Any], ...]:
    pairs: list[dict[str, Any]] = []
    counts: dict[str, int] = {name: 0 for name in DONOR_DIRECTION_FAMILIES}
    for family, topic, q_final, a1, a2, b1, b2 in _PAIR_SPECS:
        idx = counts[family]
        counts[family] += 1
        pair = _expand_spec(family, idx, topic, q_final, a1, a2, b1, b2)
        _assert_no_q_final_in_construction(pair)
        pairs.append(pair)
    if len(pairs) != N_DIRECTION_PAIRS:
        raise InvalidConfigError("D06 directional panel size drifted")
    if any(counts[name] != N_PER_FAMILY for name in DONOR_DIRECTION_FAMILIES):
        raise InvalidConfigError("D06 directional families are not balanced")
    return tuple(pairs)


def study_probes_for_side(pair: dict[str, Any], *, side: str) -> tuple[dict[str, str], ...]:
    return d05_study_probes_for_side(pair, side=side)


def dev_holdout_probes_for_side(pair: dict[str, Any], *, side: str) -> tuple[dict[str, str], ...]:
    return d05_dev_holdout_probes_for_side(pair, side=side)


def local_final_probes_for_side(pair: dict[str, Any], *, side: str) -> tuple[dict[str, str], ...]:
    probes = tuple(
        {**p, "namespace": "LOCAL_FINAL_HOLDOUT"}
        for p in d05_final_holdout_probes_for_side(pair, side=side)
    )
    if len(probes) != N_LOCAL_FINAL_HOLDOUT_PROBES:
        raise InvalidConfigError("D06 local-final probe count drifted")
    if tuple(p["kind"] for p in probes) != LOCAL_FINAL_PROBE_KINDS:
        raise InvalidConfigError("D06 local-final probe kinds drifted")
    return probes


def context_agnostic_probes() -> tuple[dict[str, str], ...]:
    return d05_context_agnostic_probes()


def construction_probes_for_side(pair: dict[str, Any], *, side: str) -> tuple[dict[str, str], ...]:
    probes = d05_construction_probes_for_side(pair, side=side)
    for probe in probes:
        if probe["namespace"] in {"DEV_HOLDOUT", "LOCAL_FINAL_HOLDOUT", "FINAL_HOLDOUT"}:
            raise InvalidConfigError("holdout namespace leaked into D06 construction probes")
    return probes


def probes_for_step(step: int) -> tuple[int, ...]:
    return d05_probes_for_step(step)


def pair_identity_material(pair: dict[str, Any]) -> dict[str, str]:
    return d05_pair_identity_material(pair)


def study_template_material(pair: dict[str, Any]) -> dict[str, Any]:
    material = d05_study_template_material(pair)
    material["local_final_a"] = [
        {"kind": p["kind"], "query": p["query"]}
        for p in local_final_probes_for_side(pair, side="A")
    ]
    material["local_final_b"] = [
        {"kind": p["kind"], "query": p["query"]}
        for p in local_final_probes_for_side(pair, side="B")
    ]
    return material


def _probe_queries(probes: tuple[dict[str, str], ...]) -> set[str]:
    return {str(p["query"]) for p in probes}


def namespaces_are_disjoint(pair: dict[str, Any], *, side: str) -> bool:
    study = _probe_queries(study_probes_for_side(pair, side=side))
    dev = _probe_queries(dev_holdout_probes_for_side(pair, side=side))
    local_final = _probe_queries(local_final_probes_for_side(pair, side=side))
    agnostic = _probe_queries(context_agnostic_probes())
    if study & dev or study & local_final or dev & local_final:
        raise InvalidConfigError(f"probe namespaces overlap for {pair['pair_id']}")
    if agnostic & study or agnostic & dev or agnostic & local_final:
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
        for probe in dev_holdout_probes_for_side(pair, side=side):
            if q_final in probe["query"]:
                raise InvalidConfigError("Q_final leaked into DEV_HOLDOUT")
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
    return keys


def partitions_disjoint() -> bool:
    prior = prior_semantic_text_keys()
    for pair in development_directional_pairs():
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
    if not (87_000 <= value <= 87_999):
        raise InvalidConfigError(f"RI04-D06 seed offset {value} is outside preferred 87000-87999")
    if G01_PROMOTED_OFFSET <= value <= G01_PROMOTED_OFFSET + 999:
        raise InvalidConfigError("RI04-D06 must not open 61000")
    if D06_DEV_NAMESPACE == HOLDOUT_NAMESPACE or D06_LOCAL_FINAL_NAMESPACE == HOLDOUT_NAMESPACE:
        raise InvalidConfigError("D06 namespaces must not reuse the generic holdout name")
    if D06_DEV_NAMESPACE == D06_LOCAL_FINAL_NAMESPACE:
        raise InvalidConfigError("D06 development and local-final namespaces must differ")


def d06_seed(offset: int, *, local_final: bool) -> str:
    assert_offset_collision_free(offset)
    namespace = D06_LOCAL_FINAL_NAMESPACE if local_final else D06_DEV_NAMESPACE
    return derive_holdout_seed(int(offset), namespace=namespace)


def freeze_generator_registration() -> dict[str, Any]:
    return {
        "work_package": "G01-D01F4-RI04-D06",
        "seed_namespace": SEED_NAMESPACE,
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "dev_namespace": D06_DEV_NAMESPACE,
        "local_final_namespace": D06_LOCAL_FINAL_NAMESPACE,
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
        "n_dev_holdout_probes": N_DEV_HOLDOUT_PROBES,
        "n_local_final_holdout_probes": N_LOCAL_FINAL_HOLDOUT_PROBES,
        "probes_per_step": PROBES_PER_STEP,
        "one_state_per_history": ONE_STATE_PER_HISTORY,
        "obj0_c1_steps": OBJ0_C1_STEPS,
        "obj0_c2_steps": OBJ0_C2_STEPS,
        "obj0_c3_steps": OBJ0_C3_STEPS,
        "obj1_steps": OBJ1_STEPS,
        "max_obj0_steps": MAX_OBJ0_STEPS,
        "lambda_kl": LAMBDA_KL,
        "lambda_pref": LAMBDA_PREF,
        "lambda_agnostic": LAMBDA_AGNOSTIC,
        "lambda_delta": LAMBDA_DELTA,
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
        "does_not_open_61000": True,
        "does_not_rewrite_d05": True,
        "does_not_use_d05_development_identities": True,
        "does_not_open_d05_final_holdout": True,
        "does_not_train_compiler": True,
        "does_not_optimize_e": True,
        "does_not_increase_m": True,
        "does_not_change_norm_ceiling": True,
        "does_not_persist_generated_m1_tokens": True,
        "local_final_is_localization_check_only": True,
    }


__all__ = [
    "ABSOLUTE_CROSSING_NOT_REQUIRED",
    "BILLING_NOTE",
    "BILLING_SOURCE",
    "BOOTSTRAP_N",
    "BOOTSTRAP_SEED_OFFSET",
    "CONTEXT_AGNOSTIC_PROBES",
    "C3_DEV_IMPROVEMENT_MIN",
    "C3_STUDY_KL_RELATIVE_DROP_MIN",
    "DEV_HOLDOUT_PROBE_KINDS",
    "DIRECT_EOPT_GRAD_CLIP",
    "DIRECT_EOPT_INIT",
    "DIRECT_EOPT_LR",
    "DIRECT_EOPT_OPTIMIZER",
    "DIRECT_EOPT_WEIGHT_DECAY",
    "DONOR_DIRECTION_FAMILIES",
    "DONOR_DIRECTION_PASS_FRAC",
    "D06_DEV_NAMESPACE",
    "D06_LOCAL_FINAL_NAMESPACE",
    "ESTIMATED_CUMULATIVE_CONSUMED_USD",
    "ESTIMATED_REMAINING_TO_HARD_STOP_USD",
    "EXPECTED_COMPILER_SHA256",
    "EXPECTED_NORM_CEILING",
    "FAMILY_DIRECTION_PASS_FRAC",
    "FORBIDDEN_COMPILER_N8192_SHA256",
    "FROZEN_EPSILON_SEMANTIC",
    "FROZEN_TAU",
    "FULL_CONTEXT_FAMILY_PASS_FRAC",
    "FULL_CONTEXT_PASS_FRAC",
    "GEOMETRY_DIAG_SEED_OFFSET",
    "LAMBDA_AGNOSTIC",
    "LAMBDA_DELTA",
    "LAMBDA_KL",
    "LAMBDA_PREF",
    "LOCAL_FINAL_PROBE_KINDS",
    "MAX_OBJ0_STEPS",
    "N_AGNOSTIC_PROBES",
    "N_CONSTRUCTION_PROBES",
    "N_DEV_HOLDOUT_PROBES",
    "N_DIRECTION_PAIRS",
    "N_LOCAL_FINAL_HOLDOUT_PROBES",
    "N_PERM_TEST",
    "N_PER_FAMILY",
    "N_STUDY_PROBES",
    "NULL_PERM_P_MAX",
    "OBJ0_C1_STEPS",
    "OBJ0_C2_STEPS",
    "OBJ0_C3_STEPS",
    "OBJ1_STEPS",
    "ONE_STATE_PER_HISTORY",
    "PARTITION_SEED_OFFSET",
    "PERM_TEST_SEED_OFFSET",
    "PROBES_PER_STEP",
    "RANDOM_IS_DIAGNOSTIC_NOT_GATE",
    "RANDOM_TOKEN_SEED_OFFSET",
    "SEED_NAMESPACE",
    "SELECTED_M",
    "SELF_STUDY_INIT",
    "SELF_STUDY_LR",
    "SHUFFLED_REAL_SEED_OFFSET",
    "STUDY_PREF_AGREE_MIN",
    "STUDY_PROBE_KINDS",
    "STUDY_PROBE_SEED_OFFSET",
    "TEACHER_CACHE_SEED_OFFSET",
    "TEACHER_KL_METHOD",
    "TF_PREFIX_TOKENS",
    "UNRELATED_REAL_SEED_OFFSET",
    "USER_OBSERVED_BALANCE_USD",
    "USER_OBSERVED_TOTAL_FUNDED_USD",
    "assert_offset_collision_free",
    "construction_probes_for_side",
    "context_agnostic_probes",
    "d06_seed",
    "dev_holdout_probes_for_side",
    "development_directional_pairs",
    "family_unrelated_sources",
    "freeze_generator_registration",
    "frozen_unrelated_index",
    "local_final_probes_for_side",
    "namespaces_are_disjoint",
    "pair_identity_material",
    "partitions_disjoint",
    "prior_semantic_text_keys",
    "probes_for_step",
    "study_probes_for_side",
    "study_template_material",
]
