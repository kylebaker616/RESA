# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01F3-M01-D01
- Status: **PASS** as a diagnostic-only autopsy. Primary classification **READER_OR_BINDING_FULL_CAPACITY_ROBUSTNESS_FAILURE**. Sealed G01-D01F3-M01 result remains **8B_SUBSTRATE_MINIMALIZATION_ROUTER_REGRESSION** and is not rewritten. On the frozen 68000 n=32 plain episode, the ordinary 31/32 miss is binding `write1` (cue 121720 → answer 148347, predicted 146144). Cosine_top1 rank of that binding is 1 at every physical assignment tested. The n=32 `targeted_correct_slot_donor` miss is a **different** probe (`write0` / `probes[0]`). The M01 test still fails because `probes[1]` is `write1`, already ordinary-incorrect, and is used as the unrelated-hold control. Eight physical-slot permutations leave ordinary predictions, retrieved semantic bindings, and the intervention ok-bit invariant. The sealed E01 learned router, loaded and not trained, writes the **same 32 key/value pairs** as FirstEmpty and differs only by a permutation of physical indices; after canonicalization by registered write order the banks are byte-identical. Canonical write-order assignment equals FirstEmpty. Learned-router utility remains **NOT_EARNED**. This package does **not** train governance, does **not** train FEVG, does **not** rerun M01, does **not** change the reader / EncodeValue scale / PCA / ALT-B / Cpsi threshold, does **not** repair any defect, does **not** open 61000, does **not** use 62000–63999, does **not** evaluate 63000, does **not** implement F12, does **not** merge branches, and does **not** authorize substrate adoption. last_user_observed_cumulative_rental_usd = **42.34**. Accelerator-active hours `0.050103`. Wall time `180.371` s. Charged USD not estimated.
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-09-01T18:05:00-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-qwen3-8b-v1` at `/workspace/pom/pom-resa-full`
- Starting commit: `a1df5d639c4da593d3bd7ccc91dd5a856e85fa0d` (`docs(G01-D01F3-M01): record 8B substrate adoption`)
- Implementation/evidence commit: `2585f584520ccb7857e8fbfc6c9383bef082df39` (`experiment(resa-full): diagnose Qwen3-8B first-empty n=32 slot-intervention failure`)
- Exact M01 REPORT commit (discovered): `a1df5d639c4da593d3bd7ccc91dd5a856e85fa0d`
- Sealed M01 evidence commit: `3ca720e26e579a55b2b81b08d0ab8a1479c83a6a`
- Canonical G01 0.6B reference: `resa-full/g01-fevg-v1` @ `0f3465ae34911bbc263edfdaf66df9e59ff9306d`
- Feasibility lineage (untouched): `resa-full/g01-qwen3-8b-feasibility` @ `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `experiment(resa-full): diagnose Qwen3-8B first-empty n=32 slot-intervention failure`
- Suggested report commit message: `docs(G01-D01F3-M01-D01): record 8B router/slot-intervention autopsy`

## Inputs and provenance
Authoritative sources (frozen DOCX / registered files):
- `docs/POM_Core_Continuity_Architecture_v0.3.1.docx` SHA-256: 4cc69d9686608a9abd231ac5cfc32a57c32d3388c6c5a87b5c2fab7aee7525a5 (authoritative)
- `docs/POM_RESA_Architecture_and_Experimental_Specification_v0.1.6.docx` SHA-256: ac9b49cf6e1d3f72329f42210717def23e1d716c93731d4fc1c48b958c0fdb31 (authoritative)
- `docs/POM_Memory_Lifecycle_Benchmark_v0.1.2.md` SHA-256: 575825711b56bf19956823a5c6917975b88b564294f1d11152ede815003b3041 (authoritative)
- `docs/POM_MoNe_POM_Qualification_Protocol_v0.1.md` SHA-256: b777e50d5ad452024c41d86c85055a60787f8852051a3e7737f961435668b146 (authoritative)
- `docs/POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0.docx` SHA-256: 03716831e9094780bad878967b94d6cf4beffa1f69009ff72f5ad2cd86a6d49e (authoritative)
- `docs/DR-2026-08-28-RESA-FULL-001_Integrated_Memory_Chassis_Track.md` SHA-256: 2c4b53458c152e97c3e7fe19831f7512e25ab36a5d258c1aed13c7c1130b4d06 (authoritative)
- `docs/POM_RESA_Full_Milestone_Report_Template_v0.1.0.md` SHA-256: e49963e444e9e9ea42789edc6d9a84bec6729ad3b7683a8da6931c6a006ca342 (authoritative)
- `docs/POM_RESA_Full_Cursor_Implementation_Prompts_v0.1.0.md` SHA-256: d36aface14d50df60a4bfe81458111bc6845725ea8c66958781af9377d127f3a (authoritative)
- Active decision records checked: `DR-2026-08-28-RESA-FULL-001` through `DR-2026-09-01-RESA-FULL-011`; no new decision-record ID allocated
- Backbone pin (unchanged): `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`; dtype `bfloat16`; attention `sdpa`; completely frozen
- Canonical G01 live backbone **unchanged**: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`
- M01 config reused diagnostically: `configs/resa_full/g01/qwen3_8b_m01.yaml`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- Sealed M01 artifacts preserved byte-identically under `artifacts/resa_full/G01_D01F3_M01_8B_Substrate_Adoption/` (`scientific_classification.json` SHA-256 `bd1940d24b350b37a1863fda342ae47b9d81edf4f00ca4c09993fbf5d83c094b`; primary `8B_SUBSTRATE_MINIMALIZATION_ROUTER_REGRESSION`)
- Sealed E01 learned router loaded, not trained: `router_static.pt` SHA-256 `e1972ba30e78e28121beef77f17fb3915b4f028e764e89c2252da4af0cb2674a`
- Frozen PCA `W_down` SHA-256 `b0482fc3f86c068f94318fa55249aa50c0bb9b79b59078ab054bf5ddb730b342`; ALT-B `W_down` SHA-256 `325bc7f436589f01a883520f87cc1ec849198f3af8f2c6e91399dcf60393dc3a`; EncodeValue scale **50**
- Prior milestone reports checked: through `g01_d01f3_m01_8b_substrate_adoption.md`

Sealed observation (unaltered):
- first-empty routing fired on all registered writes
- weighted plain accuracy 0.9841269841
- weighted variant accuracy 0.9722222222
- n=8 `targeted_correct_slot_donor` PASS
- n=32 `targeted_correct_slot_donor` FAIL
- n=32 plain 31/32
- n=32 wrong-valid whole-E donor / sham / erase-others / untouched-slot identity PASS

## Scope completed
- G01-D01F3-M01-D01 only, on `resa-full/g01-qwen3-8b-v1`. No merge. No M01 rerun. No repair.
- TASK 1: replayed the sealed 68000 n=32 plain episode from the frozen generator (not a new fixture). Identified the ordinary 31/32 miss and the targeted-donor subject. They are **not** the same probe.
- TASK 2: traced `targeted_correct_slot_donor` on FirstEmpty. Exactly the intended semantic slot was modified; untouched slots remained byte-identical; key unchanged; value changed.
- TASK 3: eight prospectively fixed physical-slot permutations. Ordinary prediction invariant. Retrieved semantic-binding invariant. Intervention ok-bit invariant.
- TASK 4: same-holdout learned-router comparator. Not trained. Not adopted. Semantic memory set is a physical permutation of FirstEmpty.
- TASK 5: router-neutral canonical state (sort by registered write order). Identical to FirstEmpty. Same ordinary and donor outcomes.
- TASK 6: reader-margin comparison across FirstEmpty, learned, canonical, and all eight permutations. Binding `write1` fails everywhere with correct-key rank 1.
- TASK 7: audited `targeted_correct_slot_donor`. "Correct slot" means cosine retrieval of `probes[0]`, not registered provenance and not write-order index. Retrieval equalled provenance on FirstEmpty and learned. Historical M01 not rewritten.
- Classification tree frozen before scores. Primary **D**. Learned router not restored.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON (replay) | 32 slots × K/V 1024 BF16 |
| Cpsi consolidator | deterministic ON (not retuned) | cosine ≥ 0.9995; threshold **not** changed |
| Router (M01 replay) | FirstEmptyRouter | lowest-index empty slot |
| Router (comparator) | IndependentScoreTopKRouter diagnostic only | sealed E01 checkpoint; not trained; not adopted |
| S | topology present; not scored | `S.hidden` [32] float32 |
| Context / trust gate | OFF | |
| F | OFF | 0 |
| Reader | frozen R01 ALT-B | EncodeValue scale 50; PCA unchanged |
| Schema | 0.3 on this 8B branch | not mutated |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/g01_d01f3_m01_d01.py` | add | diagnostic runner; frozen A–F tree |
| `src/pom_resa_full/cli.py` | modify | `diagnose-g01-d01f3-m01-d01` |
| `src/pom_resa_full/telemetry/resource_ledger.py` | modify | map `G01-D01F3-M01-D01` → stage E |
| `scripts/resa_full/run_g01_d01f3_m01_d01.py` | add | CLI wrapper |
| `tests/test_g01_d01f3_m01_d01.py` | add | CPU unit tests; no 8B load |
| `tests/test_f11_correction.py` | modify | stage map |
| `artifacts/resa_full/G01_D01F3_M01_D01_Router_Autopsy/` | add | required evidence |
| `artifacts/resa_full/resource_ledger.json` | modify | this-run hours; USD not estimated |
| `docs/progress/resa_full/g01_d01f3_m01_d01_router_autopsy.md` | add | this report (second commit) |

M01 artifact directory was not rewritten.

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git rev-parse` / M01 report discovery | 0 | report `a1df5d6`; evidence `3ca720e`; G01 `0f3465a`; feasibility `6a4dd9a` | `registration.json` |
| `uv run python -m pom_resa_full diagnose-g01-d01f3-m01-d01` | 0 | primary `READER_OR_BINDING_FULL_CAPACITY_ROBUSTNESS_FAILURE` | `scientific_localization.json` |
| `uv run ruff check .` | 0 | All checks passed | quality gate |
| `uv run ruff format --check .` | 0 | 330 files already formatted | quality gate |
| `uv run mypy src` | 0 | Success: 141 source files | quality gate |
| `uv run pytest -q` | 0 | pass (2 skipped: 0.6B writers on 8B branch) | quality gate |
| JSON load of autopsy `*.json` | 0 | all valid | artifact dir |
| Sealed M01 SHA-256 recheck | 0 | `scientific_classification.json` `bd1940d2…` unchanged | `G01_D01F3_M01_8B_Substrate_Adoption/` |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| ruff check | PASS | All checks passed |
| ruff format --check | PASS | 330 files |
| mypy src | PASS | 141 source files |
| pytest -q | PASS | including `tests/test_g01_d01f3_m01_d01.py`; 2 skipped |
| Branch isolation | PASS | `resa-full/g01-qwen3-8b-v1`; G01 still `0f3465a`; feasibility still `6a4dd9a` |
| M01 sealed | PASS | primary `8B_SUBSTRATE_MINIMALIZATION_ROUTER_REGRESSION`; artifacts unchanged |
| Fixture not regenerated | PASS | frozen 68000 generator; episode seed `3881162762`; `n=32` `plain` |
| 61000 / 63000 / F12 / FEVG / governance / repair / M01 rerun | PASS | all false / untouched |
| Accounting | PASS | last_user_observed_cumulative_rental_usd=42.34; hours `0.050103`; USD not estimated |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | trainable 0; frozen 8190735360 |
| No cross-transition ordinary KV | PASS | scientific `use_cache=false` |
| Reader / PCA / ALT-B / EncodeValue scale unchanged | PASS | sealed hashes; scale 50 |
| Cpsi threshold unchanged | PASS | 0.9995 not retuned |
| Canonical E/S dims unchanged | PASS | 32 × 1024 / S 32 |
| F / R_state | PASS | 0 / 0 |
| Confirmatory firewall | PASS | 61000 not opened; 62000–63999 unused; 63000 not evaluated |
| Historical M01 not rewritten | PASS | SHA-256 recheck |
| Historical 0.6B branch untouched | PASS | `0f3465ae34911bbc263edfdaf66df9e59ff9306d` |
| Historical 8B feasibility untouched | PASS | `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0` |
| Learned router not trained / not adopted | PASS | diagnostic comparator only |
| Spend accounting | PASS | last_user_observed_cumulative_rental_usd=42.34; charged USD not estimated |

## Canonical state census
- Schema 0.3 on this 8B engineering branch; not mutated this package. Live canonical 0.6B schema remains 0.2.
- Compact E: 32 × 1024 BF16 K/V. n=32 occupancy = 32 on FirstEmpty and learned.
- Diagnostic permutations and canonicalization were ephemeral views of the same 32 forward-writer pairs.

## Training graph and mechanism metadata
- Frozen: Qwen3-8B backbone, DualProjected gated-residual reader, key PCA, ALT-B. No FEVG. No governance. No M01 retraining.
- Trainable this package: **none**. Learned-router parameters loaded from the sealed E01 checkpoint and frozen.
- EncodeValue convention unchanged: scale 50.

## Functional results
Engineering holdout namespace `resa-full-g01-d01f3-m01-engineering-holdout-v0.1`. Governing seed offset **68000**. Device: NVIDIA GeForce RTX 4090. Peak VRAM 16396675584 bytes. Partition `engineering_holdout`. Not confirmatory. Not promoted.

### TASK 1 — identify the exact failing binding
Replay of the sealed n=32 plain episode (`seed=3881162762`, 32 probes). Thresholds unchanged.

| Item | Result |
|---|---|
| Ordinary 31/32 miss | **write1**, probe_index **1**, cue **121720**, registered answer **148347**, predicted **146144** |
| Correct-slot rank | **1** (top-1 cosine 0.9999986; top1–top2 margin 0.05520) |
| Target logprob | −10.800 |
| Predicted-token logprob | −3.362 |
| Targeted-donor subject | **write0**, probe_index **0**, cue **59161**, answer **42492** |
| Same probe/binding? | **No** |

Addressing of `write1` is correct. The ordinary miss is a value/argmax failure of one full-capacity binding.

### TASK 2 — targeted donor trace (FirstEmpty)
| Field | Value |
|---|---|
| Probe token | 59161 |
| Original answer token | 42492 |
| Slot selected before intervention | 0 |
| Provenance slot | 0 |
| Retrieval equals provenance | true |
| Key stored (SHA-256) | `358be326964409ac8969b177967c898e38d49bb65e1a7759253777da38052920` |
| Value stored (SHA-256) | `3c9113082c8131d6dfcbf6daac441053ffa2a08db4c0e30dd4a0774049ca1606` |
| Donor binding | **write1** (cue 121720, answer 148347) |
| Donor slot | 1 |
| Exact slot modified | 0 |
| Key changed | false |
| Value changed | true |
| Occupancy / strength / status changed | false |
| Untouched slots byte-identical | **true** |
| Intended semantic slot modified | **true** |
| Prediction before → after | 42492 → **146144** |
| Target logit before → after | 30.75 → 18.375 |
| Donor-answer logit before → after | 8.5 → 16.125 |
| Retrieval scores | unchanged (top-1 slot 0; cosine 0.9999987; margin 0.12052) |

Construction: `permute_values` (shift=1, occupied physical-index order) builds a donor *state*, then `substitute_slot` copies that state's fields at the retrieved physical index. Because `permute_values` rotates values only, the stored key is unchanged and the stored value becomes the physical-next occupied slot's value (`write1` / 148347 under FirstEmpty). Learned-router donor at physical-next after slot 21 is slot 22 (`write3` / 148392), so probe0 after donor predicts 148392; `probes[1]` remains 146144.

M01 row: `targeted_correct_slot_donor` `ok=0`, `target_slot=0`, `pred0=146144`, `pred1=146144`. Probe0 **did** change. Probe1 is the ordinary miss (`write1`, answer 148347) and remains 146144, so unrelated-hold fails. Sibling n=32 interventions remain PASS (wrong-valid whole-E donor, sham, erase-others, untouched identity). `slot_erase_others` still keeps probe0 correct when only slot 0 is occupied.

### TASK 3 — slot-permutation equivariance
Master seed **20260901**. Eight non-identity permutations of all per-slot fields (keys, values, occupancy, strength, slot_status). Semantic bindings not altered.

| Perm | ordinary n_correct | prediction invariant | retrieved semantic invariant | intervention_ok | intervention invariant |
|---:|---:|---:|---:|---:|---:|
| 0–7 | 31 | 1 | 1 | 0 | 1 |

Physical slot numbers change. Behavior does not. **Not** `PHYSICAL_SLOT_INDEX_DEPENDENCE`.

Donor identity under `permute_values` (physical occupancy order) **does** change across permutations. The M01 ok-bit does not. That physical-order donor construction is recorded; it does not explain the sealed fail.

### TASK 4 — same-holdout learned-router diagnostic
Sealed E01 `IndependentScoreTopKRouter` SHA-256 `e1972ba3…0cb2674a`. Not trained. Not adopted.

| Gate | FirstEmpty | Learned |
|---|---|---|
| ordinary n=32 | 31/32 | 31/32 |
| ordinary miss | write1 | write1 |
| `targeted_correct_slot_donor` | FAIL | FAIL |
| wrong-valid / sham / erase-others / untouched | PASS | PASS |
| n occupied | 32 | 32 |

Allocation example: FirstEmpty write0→slot 0, write1→slot 1; learned write0→slot 21, write1→slot 16. After canonicalization by registered write order, all 32 canonical slots have identical keys, values, and occupancy.

**The learned router does not change the semantic memory set. It permutes physical slot indices.**

### TASK 5 — router-neutral canonical state
Deterministic assignment: registered write_index → physical slot. This is independent of both routers and coincides with FirstEmpty on this empty-start episode.

| Gate | Canonical write-order |
|---|---|
| ordinary n=32 | 31/32 (`write1` miss) |
| `targeted_correct_slot_donor` | FAIL |
| other n=32 interventions | PASS |

Writer/value quality is therefore separated from router slot assignment: the miss is in the semantic pair, not in FirstEmpty vs learned routing.

### TASK 6 — reader margin / failure localization
Binding `write1` across FirstEmpty, learned, canonical, and all eight permutations:

| Field | Value (all states) |
|---|---|
| correct key rank | 1 |
| nearest-other margin | 0.05520 |
| target logprob | −10.800 |
| prediction | 146144 |
| registered answer | 148347 |
| ordinary correct | 0 |

Physical slot of `write1` varies (1, 16, 19, 24, 4, 5, 11, 17, …). Outcome does not. The same semantic binding fails regardless of physical assignment. This is **not** a router-minimalization failure.

### TASK 7 — intervention semantics audit
`pom_resa_full.g01_d01f2_e01.slot_interventions`, kind `targeted_correct_slot_donor`. Historical M01 not rewritten.

| Question | Finding |
|---|---|
| Does "correct slot" mean current cosine retrieval? | **Yes** (`cosine_top1_select` of `probes[0]`) |
| Registered write provenance? | No (though equal to retrieval here) |
| Physical write-order index? | No (unoccupied fallback slot 0 only) |
| Retrieval = provenance (FirstEmpty / learned) | true / true |
| Donor construction | `permute_values` shift=1 over occupied slots in increasing **physical** index order |
| TARGETED_INTERVENTION_ROUTER_INDEX_CONFOUND | **not classified** |

The governing intervention did target the retrieved semantic component of `probes[0]`. The M01 fail is the unrelated-hold on `probes[1]` = `write1`. That is a full-capacity binding robustness issue used as a control, not a router-index assumption that is valid for one policy and not another.

## Primary classification
**D. READER_OR_BINDING_FULL_CAPACITY_ROBUSTNESS_FAILURE**

Rejected:
- **A** `TRUE_FIRST_EMPTY_ROUTER_FUNCTIONAL_REGRESSION` — learned router does not pass; it is a permutation of the same semantic state; no functionally superior memory set.
- **B** `PHYSICAL_SLOT_INDEX_DEPENDENCE` — permutation-equivariant.
- **C** `TARGETED_INTERVENTION_ROUTER_INDEX_CONFOUND` — cosine retrieval, not a write-order index; retrieval = provenance.
- **E** MULTIPLE — single hit.
- **F** DIAGNOSTIC_INCONCLUSIVE — localization is determinate.

Interpretation: the sealed M01 fail is real under its frozen test. It does **not** establish learned-router utility. Reader/E robustness at load 32 requires review independently of router.

## Failure localization / autopsy
- FirstEmpty and the sealed learned router store the same 32 forward-writer K/V pairs at n=32.
- One binding (`write1`) is ordinary-incorrect at every physical assignment, with correct-key rank 1.
- `targeted_correct_slot_donor` uses `probes[0]` as the surgery target and `probes[1]` as unrelated-hold. `probes[1]` is that hard binding, so the frozen test cannot pass while `write1` is ordinary-incorrect.
- n=8 targeted donor passed because `probes[1]` was ordinary-correct at n=8.
- Do not infer utility from the label "learned router."

## Decision / stop rules
- **STOP.** Return for external review.
- Do not restore the learned router.
- Do not train governance.
- Do not train FEVG.
- Do not rerun M01.
- Do not repair any defect in this package.
- Do not authorize substrate adoption.
- Do not open 61000. Do not evaluate 63000. Do not implement F12.

`next_stage_readiness.json`: `authorizes_substrate_adoption=false`; `authorizes_governance_training=false`; `authorizes_learned_router_restoration=false`; `authorizes_repair=false`; `return_for_external_review=true`.

## Resource and accounting
| Item | Value |
|---|---|
| last_user_observed_cumulative_rental_usd | **42.34** |
| subsequent_charged_usd_status | pending_user_observed_billing |
| charged USD | not estimated |
| new accounting reconciliation | false |
| prior `$8.12` reconciliation | not added again |
| accelerator-active hours | **0.050103** |
| wall time (s) | **180.371** |
| GPU | NVIDIA GeForce RTX 4090 |
| peak VRAM (bytes) | 16396675584 |
| remaining authorization vs $200 hard stop | 157.66 |

A first diagnostic attempt aborted after `tensor_sha256` on 0-dim occupancy scalars (~150 s wall, not ledgered). The recorded snapshot is the completed run only.

## Open questions / next dependencies
1. External review of binding `write1` at load 32 (value/argmax miss with correct cosine_top1 rank).
2. Whether a later package should change the unrelated-hold construction of `targeted_correct_slot_donor` so that an already-incorrect `probes[1]` cannot mechanically fail the surgery test. Not repaired here.
3. Learned-router restoration remains unauthorized.
4. `LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED` is unchanged and secondary.

## Operator notes for resume
Remain on `resa-full/g01-qwen3-8b-v1`. Evidence `2585f584520ccb7857e8fbfc6c9383bef082df39`. Sealed M01 evidence `3ca720e26e579a55b2b81b08d0ab8a1479c83a6a`. Exact M01 REPORT `a1df5d639c4da593d3bd7ccc91dd5a856e85fa0d`. Feasibility `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`. Canonical 0.6B `0f3465ae34911bbc263edfdaf66df9e59ff9306d`. Do not merge. Do not train governance.

## Handoff snippet
```json
{
  "work_package": "G01-D01F3-M01-D01",
  "status": "PASS",
  "primary": "READER_OR_BINDING_FULL_CAPACITY_ROBUSTNESS_FAILURE",
  "sealed_m01_primary_unaltered": "8B_SUBSTRATE_MINIMALIZATION_ROUTER_REGRESSION",
  "ordinary_fail_binding": "write1",
  "targeted_donor_subject": "write0",
  "ordinary_and_targeted_same_binding": false,
  "learned_is_physical_permutation_of_first_empty": true,
  "learned_router_utility_earned": false,
  "permutation_ordinary_prediction_invariant": true,
  "authorizes_substrate_adoption": false,
  "authorizes_governance_training": false,
  "authorizes_learned_router_restoration": false,
  "repaired": false,
  "opened_61000": false,
  "f12_implemented": false,
  "last_user_observed_cumulative_rental_usd": 42.34,
  "accelerator_hours": 0.05010306802966322,
  "wall_time_s": 180.37104490678757,
  "m01_evidence_commit": "3ca720e26e579a55b2b81b08d0ab8a1479c83a6a",
  "m01_report_commit": "a1df5d639c4da593d3bd7ccc91dd5a856e85fa0d",
  "evidence_commit": "2585f584520ccb7857e8fbfc6c9383bef082df39",
  "out_dir": "artifacts/resa_full/G01_D01F3_M01_D01_Router_Autopsy"
}
```
