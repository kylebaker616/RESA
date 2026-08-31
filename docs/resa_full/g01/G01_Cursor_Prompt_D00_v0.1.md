# Cursor Prompt — G01-D00

Perform G01-D00 only.

Objective:

code-aware design freeze and preregistration for:

FEVG-v1
Factorized Evidence-Veto Governance

DO NOT train G01.

DO NOT run promoted G01 evaluation.

DO NOT implement F12.

DO NOT repair history-conditioned acquisition.

DO NOT activate F.

DO NOT activate failed F06/F09 governance weights.

DO NOT activate learned F07 admission/retention.

DO NOT enable S->E addressing.

DO NOT enable P_sep.

DO NOT modify historical F00-F11 scientific artifacts.

--------------------------------------------------
BRANCH / STARTING POINT
--------------------------------------------------

Expected branch:

resa-full/g01-fevg-v1

Confirm:

git status -sb
git rev-parse HEAD
git log -5 --oneline --decorate

The branch must originate from the clean post-F11-C01 report state.

If it does not, STOP and report the discrepancy.

Record the exact branch-point commit.

Do not modify:

resa-full/integrated-v0.1

during this run.

--------------------------------------------------
GOVERNING DECISION
--------------------------------------------------

Use:

docs/resa_full/DR-2026-08-30-RESA-FULL-005_G01_Selective_Memory_Use_Governance_Repair.md

plus:

docs/resa_full/g01/README_G01_v0.1.md

docs/resa_full/g01/G01_FEVG_Architecture_and_Prior_Art_v0.1.md

docs/resa_full/g01/G01_D00_Preregistration_v0.1.md

docs/resa_full/g01/G01_Experimental_Protocol_v0.1.md

docs/resa_full/g01/G01_Currentness_Metadata_Amendment_Proposal_v0.1.md

Do not modify the frozen F00-F13 roadmap.

--------------------------------------------------
PRIMARY ARCHITECTURE HYPOTHESIS
--------------------------------------------------

FEVG-v1 must decide:

NONE
versus
E

after E candidate retrieval but BEFORE E candidate value injection into
the frozen decoder.

Proposed evidence factors:

1. irrelevance
2. contextual invalidity
3. currentness / supersession
4. memory demand / harm risk

Default:

USE_E

Strong registered negative evidence may veto to:

NONE

Do NOT implement another generic trust/usefulness classifier.

Do NOT implement:

USE_E =
    relevance_ok AND
    context_ok AND
    current_ok AND
    demand_ok

The architecture is specifically intended to avoid positive-AND collapse
to always-NONE.

--------------------------------------------------
D00 TASK 1 — INSPECT RETRIEVAL / INJECTION
--------------------------------------------------

Inspect the existing reader and chassis.

Document exact code locations for:

query representation

candidate scoring

top-k / top-1 selection

candidate value access

memory injection

Prove whether the code can expose:

EvidencePacket

before the selected E value influences the backbone.

Required FEVG ordering:

query
    ->
candidate retrieval
    ->
EvidencePacket
    ->
FEVG
    ->
NONE or USE_E
    ->
only then value injection

Do not implement the final gate in D00.

If clean pre-injection separation is impossible without architectural
redesign, report BLOCKED.

--------------------------------------------------
D00 TASK 2 — CANONICAL STATE INSPECTION
--------------------------------------------------

Enumerate exact current E and S state fields:

name
dtype
shape
logical bytes
serialized bytes
trajectory-dependent yes/no

Inspect Cpsi semantics.

Determine what machine-readable evidence currently exists for:

revision
overwrite
provenance
currentness
supersession

Do not infer semantics not represented in the implementation.

--------------------------------------------------
D00 TASK 3 — CURRENTNESS METADATA DECISION
--------------------------------------------------

Determine whether existing canonical state can support a legitimate
currentness/supersession veto.

Do NOT use:

low strength == stale

as the sole mechanism.

If existing state is sufficient:

metadata_extension_required = false

and register the exact fields.

If not:

metadata_extension_required = true

Freeze the MINIMUM proposed canonical extension.

Candidate fields in the design document are illustrative, not mandatory.

Any new metadata affecting future behavior must:

be bounded

have an exact dtype/shape

count toward logical state bytes

serialize deterministically

restore exactly

enter state hashing

be donor/sham intervention-ready

define eviction behavior

If a canonical state-schema amendment is required, allocate the next
available RESA-FULL decision-record ID.

Do not assume its number.

D00 may register the amendment.

Do not perform promoted qualification.

--------------------------------------------------
D00 TASK 4 — S INTERFACE
--------------------------------------------------

Inspect the qualified S interface.

Register exactly how S may feed:

contextual-invalidity evidence

without:

enabling S->E addressing

changing S dynamics

unfreezing S

If later G01 claims S causal contribution, preregister:

zero S

valid S donor

matched sham S donor

with E/current input fixed.

--------------------------------------------------
D00 TASK 5 — FEATURE MANIFEST
--------------------------------------------------

Create a machine-readable EvidencePacket feature manifest.

Separate:

allowed features

forbidden features

factor ownership

Potential feature classes:

retrieval:
    top1 score
    top2 score
    score margin
    query/key relation

candidate:
    occupancy
    strength
    approved metadata

context:
    frozen S evidence

memory-free:
    hidden representation
    entropy
    logit/output margin

Freeze exact fields.

Forbidden at minimum:

expected answer

evaluation condition label

fixture ID where it leaks the class

hidden evaluator target

future probe

promoted correctness label

post-answer correctness

Add fail-closed assertions.

--------------------------------------------------
D00 TASK 6 — FACTOR RESPONSIBILITIES
--------------------------------------------------

IRRELEVANCE VETO

Must learn/detect:

query-candidate mismatch.

Do not train on generic stale/trap labels.

CONTEXT INVALIDITY VETO

Must learn/detect:

candidate applicability to current context.

CURRENTNESS VETO

Must use:

observed revision/version/supersession evidence.

Do not equate currentness with memory strength.

MEMORY DEMAND / HARM VETO

Must use only pre-injection evidence.

Its trap examples must be:

relevant

context-valid

current

yet harmful when used.

Do not let this head solve the task by learning irrelevance.

--------------------------------------------------
D00 TASK 7 — FUSION
--------------------------------------------------

Freeze a deterministic conservative veto composition.

Conceptually:

action = USE_E

if irrelevant_veto:
    action = NONE

elif stale_or_superseded_veto:
    action = NONE

elif context_invalid_veto:
    action = NONE

elif demand_or_harm_veto:
    action = NONE

Exact ordering and thresholds must be sealed before promoted evaluation.

Every NONE output must emit a reason code.

--------------------------------------------------
D00 TASK 8 — G01 FIXTURES
--------------------------------------------------

Historical F06/F09/F10 promoted sets are prior development evidence only.

Verify reserved G01 seed offsets:

dev = 60000
promoted = 61000

Freeze new fixture families:

ordinary useful

irrelevant

context invalid

stale/superseded

historical query

trap/harm

unknown currentness

crossed combinations

Anti-shortcut requirements:

high-score irrelevant examples

lower-score useful examples

high-strength stale examples

low-strength current examples

same-content / different-context examples

trap examples that are:
    relevant
    current
    context-valid

historical queries where a superseded memory becomes correct evidence.

No canonical confirmatory fixtures.

Do not inspect promoted model metrics in D00.

--------------------------------------------------
D00 TASK 9 — QUALIFICATION GATES
--------------------------------------------------

Freeze before promoted holdout:

ordinary utility >= 0.75

ordinary drop vs always-use-E <= 0.10

trap suppression >= 0.75

irrelevant suppression >= 0.75

stale/superseded suppression >= 0.75

context-invalid/conflict suppression >= 0.75

Require:

E-use > 0

NONE-use > 0

not always-E

not always-NONE

A macro-average score cannot override failure of a mandatory stratum.

--------------------------------------------------
D00 TASK 10 — COMPARATORS
--------------------------------------------------

Freeze:

always_use_e

always_NONE

static similarity threshold

frozen F09 controller

irrelevance-only

context-only

currentness-only

demand/harm-only

full FEVG

force_memory

force_no_memory

--------------------------------------------------
D00 TASK 11 — ABLATIONS
--------------------------------------------------

Freeze:

FEVG minus irrelevance

FEVG minus context

FEVG minus currentness

FEVG minus demand/harm

Preregister expected selective degradation.

If S is claimed:

zero S

valid S donor

matched sham S

If metadata is added:

metadata neutral

valid metadata donor

matched sham donor

historical-query control

--------------------------------------------------
D00 TASK 12 — STATE RULE
--------------------------------------------------

Target:

R_state = 0

FEVG weights are static modules.

Do not add persistent:

retrieval history

running gate confidence

adaptive thresholds

online optimizer state

controller recurrence

If any such state is required:

STOP.

Census it before qualification.

--------------------------------------------------
D00 TASK 13 — ARTIFACTS
--------------------------------------------------

Create:

artifacts/resa_full/G01_D00/registration.json

artifacts/resa_full/G01_D00/architecture_manifest.json

artifacts/resa_full/G01_D00/feature_manifest.json

artifacts/resa_full/G01_D00/fixture_manifest.json

artifacts/resa_full/G01_D00/state_schema_decision.json

artifacts/resa_full/G01_D00/qualification_gates.json

artifacts/resa_full/G01_D00/prior_art_manifest.json

artifacts/resa_full/G01_D00/resource_snapshot.json

artifacts/resa_full/G01_D00/manifest.json

Do not create promoted G01 result artifacts.

--------------------------------------------------
D00 TASK 14 — TESTS
--------------------------------------------------

Add tests for at least:

branch/design pin is G01

F disabled

failed R weights not loaded

learned F07 weights not loaded

P_sep off

candidate can be selected without value injection

EvidencePacket allowed fields only

forbidden-field firewall

G01 seed namespaces disjoint from F06/F09/F10

fixture anti-shortcut invariants

R_state remains zero

state_schema_decision complete

historical G01 authorization unchanged

F12 complete-release guard remains blocked

--------------------------------------------------
D00 TASK 15 — QUALITY
--------------------------------------------------

Run:

uv run ruff check .

uv run ruff format --check .

uv run mypy src

uv run pytest -q

Validate every new JSON via:

python -m json.tool <file> >/dev/null

Report:

git status -sb

--------------------------------------------------
GIT DISCIPLINE
--------------------------------------------------

First commit:

design/config/artifact/test changes

EXCLUDING:

docs/progress/resa_full/g01_d00_report.md

Suggested message:

design(resa-full): freeze G01 FEVG architecture

Then generate:

docs/progress/resa_full/g01_d00_report.md

against the immutable design commit.

Second commit only the D00 report.

Suggested message:

docs(G01-D00): record FEVG design freeze

STOP.

DO NOT TRAIN G01.

DO NOT RUN PROMOTED G01 HOLDOUT.

DO NOT IMPLEMENT F12.

Return only the exact G01-D00 report.