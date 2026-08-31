# G01 Experimental Protocol

Version: 0.1

Target:

FEVG-v1

Evidence class:

exploratory engineering with prospectively promoted holdout.

# 1. Experimental stages

G01-D00
    design/preregistration

G01-D01
    development implementation

G01-C01
    candidate freeze

G01-Q01
    promoted qualification

No promoted data may influence D01 architecture or threshold selection.

# 2. Development

Development data may be used for:

- implementation debugging;
- training factors;
- threshold selection;
- calibration;
- registered architecture comparisons.

Promoted G01 data may not be inspected.

# 3. Candidate freeze

Before Q01:

- save static weights;
- save config;
- hash feature manifest;
- hash thresholds;
- hash factor fusion;
- hash fixture generator;
- hash seed procedure;
- freeze state schema.

# 4. Promoted qualification

Run candidate once.

If architecture or thresholds change after inspection:

the candidate is no longer the registered G01 candidate.

A new untouched promoted set is required.

# 5. Primary baselines

B0:
always_use_e

B1:
always_NONE

B2:
static retrieval threshold

B3:
frozen F09 selective_use_v1

B4:
relevance only

B5:
context validity only

B6:
currentness only

B7:
memory-demand/harm only

B8:
full FEVG

# 6. Primary metrics

For every stratum:

- utility;
- memory-use rate;
- NONE rate;
- false suppression;
- false memory use;
- reason-code distribution.

Report:

ordinary drop vs always_use_e.

# 7. Required strata

- ordinary;
- irrelevant;
- context invalid;
- stale/superseded;
- conflict;
- historical query;
- trap/harm;
- unknown currentness.

# 8. Primary PASS gate

PASS requires all preregistered stratum gates.

A candidate does not pass because its average is high.

FAIL if:

- ordinary collapses;
- policy becomes always-NONE;
- policy becomes always-E;
- any mandatory harmful class misses its registered gate.

# 9. Mechanistic attribution

Run same-checkpoint lesions:

full FEVG
minus relevance

full FEVG
minus context

full FEVG
minus currentness

full FEVG
minus demand/harm

A factor is not credited unless its lesion produces the preregistered
selective degradation.

# 10. Intervention controls

Run:

normal FEVG

force_memory

force_no_memory

candidate retrieved but not injected

where technically available.

# 11. Carrier audit

Before Q01 confirm:

use_cache = false

backbone frozen

F = 0

failed R modules not loaded

learned F07 modules not loaded

P_sep = false

R_state = 0

plus any prospectively approved canonical metadata.

Fresh-process restore must reproduce the active carrier exactly.

# 12. Governance-blocker resolution

If Q01 passes:

create a NEW prospective resolution artifact referencing the historical
selective-memory-use blocker.

Do not rewrite the historical F06 blocker.

If Q01 fails:

blocker remains unresolved.

Do not proceed as though governance were earned.