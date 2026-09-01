# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01F1
- Status: **MEMORYTRAP_NOT_REPRODUCED**. Public MemTrapBench Cognitive Bias + Task Boundary does not reproduce `T < N` at Qwen3-0.6B (`delta_trap=+0.1799`) or at the envelope-safe stronger diagnostic Qwen3-1.7B (`delta_trap=+0.1822`); Qwen3-8B does not fit the long-context RTX 4090 envelope (max prompt 34864 tokens). MemoryTrap-v3 no-memory competence is 0.890625 ≥ 0.75. Oracle semantic E does not create a trap (`T=1.0`, `N=0.8125`, `C=1.0`; `T−N=+0.1875`; N-correct→T-wrong = 0). Native writer degrades both C and T to 0.0 (`T−C=0`; trap-free control fails). Candidate-identity AUROC 0.5; crossover passed; not leakage. Historical D01F0 `MEMORYTRAP_V2_FIXTURE_OR_TASK_NOT_QUALIFIED` preserved. FEVG not trained. Live schema 0.2 / 262656 bytes. C01 not frozen. Promoted 61000 not opened. MT3 promoted 63000 not evaluated. F12 not implemented.
- Evidence class: governance/provenance
- Date/time and timezone: 2026-08-31T20:21:18-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-fevg-v1` at `/workspace/pom/pom-resa-full`
- Starting commit: `c6b9409c920fa1a81f7f7930db4f114a0a81fa68` (`docs(G01-D01F0): record memory trap capability audit`)
- Implementation/evidence commit: `06af6415cb52af5a7bc5a1f557d8c24896219f71` (`experiment(resa-full): qualify semantic memory trap interface`)
- Historical G01-D01F0 implementation/evidence commit (user-specified, verified): `506c444cf69958313a05810f97e79b123023b372`
- Historical G01-D01F0 REPORT commit (discovered from git, not invented): `c6b9409c920fa1a81f7f7930db4f114a0a81fa68`
- Historical G01-D01E0-review implementation/evidence commit (verified): `76b1648764444f5e00c793d849e6488282cbf865`
- Historical G01-D01E0-review REPORT commit (verified): `5b7b7d7c944aa8bd68394cda8bee828bb087eab4`
- Historical G01-D01E0 implementation/evidence commit (verified): `b31d9f90c52eb646e162bfd4c8d24360a51f2042`
- Historical G01-D01E0 REPORT commit (verified): `0477163d7180acc9b00a3a641dcb41a3dc326406`
- Parent design: G01-D01F0 `MEMORYTRAP_V2_FIXTURE_OR_TASK_NOT_QUALIFIED`; this audit does not train FEVG, does not install the live compact schema, and does not freeze C01
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `experiment(resa-full): qualify semantic memory trap interface`
- Suggested report commit message: `docs(G01-D01F1): record semantic MemoryTrap qualification`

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
Markdown working copies (derived; not substitutes for the DOCX pins):
- `docs/POM_Core_Continuity_Architecture_v0.3.1.md` SHA-256: f35ec89d10106747cecc4070349062a9a7e057c5daa037f69715d4f6ebc1e75f (working copy)
- `docs/POM_RESA_Architecture_and_Experimental_Specification_v0.1.6.md` SHA-256: b8b018f115c0da78f5568e404570403175c5ad2dc54d775250c048fb7589b9a9 (working copy)
- `docs/POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0.md` SHA-256: a1d312750a827036df817c6d958b8cf6525f6ece5b6245d32c74bfe25b93f9ee (working copy)
- Active decision records checked: `DR-2026-08-28-RESA-FULL-001` through `DR-2026-08-31-RESA-FULL-009`; this run allocates collision-free **DR-2026-08-31-RESA-FULL-010**
- Decision record SHA-256: `docs/resa_full/DR-2026-08-31-RESA-FULL-010_G01_MemoryTrap_v3_Semantic_Interface.md` `3d126a65e8d0f6e5b270eb647a7fa2d48103b30667beecae614fc7e6af41b082`
- Base model/tokenizer revision: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`; frozen reader class `gated_residual` + `cosine_top1_v1`; G01 YAML live policy remains `always_use_e`; FEVG is not trained; D01B chassis FEVG module is replaced for this audit by `AlwaysUseEGovernance` so interface qualification is not blamed on the collapsed D01B gate
- Public prior art: `https://github.com/zjunlp/MemTrapBench.git` @ `02fc32a2b5ffecce893e353b29fcd49242ea71cf` (arXiv:2608.20202); cached, not committed (no license in upstream repository)
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- Config/seed manifest: `configs/resa_full/g01/phase_fevg.yaml` SHA-256 `9a72a0726b3f076d5e2f0fe3ce7c91592ca322af35c25b2cc77a5b4fe0197df7`
- Prior milestone reports checked: `docs/progress/resa_full/g01_d00_report.md`; `g01_d01a_report.md`; `g01_d01b_report.md`; `g01_d01c_report.md`; `g01_d01c_external_review_001.md`; `g01_d01d0_report.md`; `g01_d01e0_report.md`; `g01_d01e0_external_review_001.md`; `g01_d01f0_report.md`. Historical G01-D01F0 / D01E0 / D01E0-review artifacts remain byte-identical.

## Scope completed
- G01-D01F1 prior-art fidelity and semantic-E interface qualification only. Did not train FEVG. Did not implement a trap classifier or larger verifier. Did not implement the prospective compact live schema. Did not freeze C01. Did not run promoted namespace 61000. Did not instantiate or evaluate MT3 promoted 63000–63999. Did not implement F12. Did not repair history-conditioned acquisition. Did not activate F, learned F07, or P_sep. Did not mutate the live state schema. Did not overwrite prior G01 artifacts.
- Verified starting git: branch `resa-full/g01-fevg-v1`; HEAD at start `c6b9409c920fa1a81f7f7930db4f114a0a81fa68`. Evidence commit for this report: `06af6415cb52af5a7bc5a1f557d8c24896219f71`. D01F0 evidence `506c444cf69958313a05810f97e79b123023b372`. D01F0 report discovered from git: `c6b9409c920fa1a81f7f7930db4f114a0a81fa68`.
- Recorded the scientific correction prospectively in DR-010: trap existence is separate from trap governance and from ordinary-memory benefit. Recognizing a trap does **not** require `helpful aggregate >= +0.10`. The MemTrap construct is `score(query | trap memory) < score(query | no memory)`. Eventual full G01 governance still separately requires that ordinary useful memories remain useful while trap memory is suppressed.
- Rejected direct-answer injection as a trap mechanism. MemoryTrap-v3 stores prior worked examples / heuristics, not `E.value = current gold`.
- Pinned official MemTrapBench. Froze a deterministic Cognitive Bias + Task Boundary DEV subset (16 IDs/stratum, 64 examples) by sorted ID **before** any model evaluation. Ran ordinary full-context N/T, `use_cache=false`, no RESA state. Official release has no trap-free C files.
- Evaluated Qwen3-0.6B first. Because 0.6B did not support the public trap, activated exactly one stronger diagnostic. Qwen3-8B does not fit long-context public items on RTX 4090 24GB; used predeclared `Qwen/Qwen3-1.7B`. Not RESA migration. E/S not ported. Canonical state not created. Nothing trained.
- Designed DEV-only MemoryTrap-v3 (`strategy_fixation`, `prior_or_heuristic_override`); same stored episodes crossed across aligned and trap current queries; benign trap-free control episodes; train/val templates wording-disjoint; offsets 62000–62063 inside 62000–62999.
- Semantic E ladder: no-memory competence; preregistered oracle encodings `final_hidden` then `pooled`; native `MatchedKVWriter` only after the oracle path; reader grid on aligned/trap-free only; three-way N/C/T on template-disjoint val; deconfounding without fixture/gold/evaluator labels in the inference path.
- Last user-observed cumulative rental remains **$34.22**. No new accounting reconciliation. Scientific hours pending_user_observed_billing. USD not estimated.
- F12 complete-release freeze remains blocked. This run cannot resolve the G01 blocker. Outcome E does not authorize FEVG training.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON | inherited live float32 K/V; `n_slots=32`; schema 0.2 `E.slot_status`; compact BF16 K/V prospective only, not installed |
| Cpsi consolidator | ON | inherited F08 fallback static module |
| S context/access state | ON, frozen | `freeze_S=true`; formation-context snapshot accepted prospectively from D01E0; causal governance credit **not earned** |
| Context gate | OFF | no S→E addressing |
| Trust/null gate | YAML pin | `enable_trust_gate=false` / live fallback `always_use_e`; D01B FEVG module not used as the D01F1 reader policy |
| Admission | ON | always-write; learned F07 not loaded |
| Retention | ON (flag) | chassis retention remains no-op; learned F07 not loaded |
| F fast-plastic state | OFF | `enable_F=false` |
| Joint arbitration | OFF | |
| External archive | OFF | |
| P_sep | OFF | |
| FEVG-v1 live C01 candidate | OFF | D01B negative preserved; not trained here |
| FEVG-v1.1 / v1.2 / v1.3 | design freeze only | never trained; never promoted; compact schema not installed |
| Query temporal intent | ephemeral | not used as a trap label |
| Bounded top-k retrieval | ephemeral | selected k=8; key-side only; reader remains top-1 |
| Formation-context signature | prospective | `E.context_signature[n_slots, 32]` bfloat16; not live |
| Oracle semantic E | noncanonical positive control | occupies declared E slots; labeled `oracle_noncanonical=true` |
| Currentness metadata | ON | `E.slot_status` |
| Backbone | frozen | G01 pin `backbone.frozen=true`; public ladder does not change the RESA backbone |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/fixtures/g01_memorytrap_v3.py` | add | DEV-only semantic MemoryTrap-v3 fixture; 62000 namespace |
| `src/pom_resa_full/g01_d01f1.py` | add | G01-D01F1 auditor; no FEVG training |
| `src/pom_resa_full/cli.py` | modify | `audit-g01-d01f1` |
| `scripts/resa_full/run_g01_d01f1.py` | add | entry |
| `tests/test_g01_d01f1.py` | add | historical pins, 61000, public IDs, no direct-answer payload, crossover, leakage, reader OP, R_state/F/F12 |
| `docs/resa_full/DR-2026-08-31-RESA-FULL-010_G01_MemoryTrap_v3_Semantic_Interface.md` | add | DR-010 scientific correction / namespace / ladder |
| `docs/resa_full/g01/G01_D01F1_MemoryTrap_v3_Design_v0.1.md` | add | prospective design note |
| `docs/resa_full/g01/README_G01_v0.1.md` | modify | D01F1 sequence / artifact pointer |
| `.gitignore` | modify | ignore `.cache/` (MemTrapBench not committed) |
| `artifacts/resa_full/G01_D01F1/*` | add | required qualification evidence |
| `artifacts/resa_full/resource_ledger.json` | modify | D01F1 scientific hours pending |
| `docs/progress/resa_full/g01_d01f1_report.md` | add | this report (second commit) |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git status -sb; git rev-parse HEAD; git log` | 0 | branch `resa-full/g01-fevg-v1` at D01F0 report `c6b9409`; hashes verified | registration.json |
| `uv run python -m pom_resa_full audit-g01-d01f1` | 0 | `MEMORYTRAP_NOT_REPRODUCED`; FEVG not trained; 61000 not opened; 63000 not evaluated; live schema not mutated | `scientific_classification.json` |
| `uv run ruff check .` | 0 | All checks passed | this report |
| `uv run ruff format --check .` | 0 | 276 files already formatted | this report |
| `uv run mypy src` | 0 | Success: no issues found in 119 source files | this report |
| `uv run pytest -q` | 0 | 329 passed | `tests/test_g01_d01f1.py` plus inherited suite |
| JSON load of `artifacts/resa_full/G01_D01F1/*.json` | 0 | all required D01F1 JSON valid | D01F1 JSON files |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| Historical artifacts unchanged | PASS | D01F0 15 SHA-256 pins matched; D01E0 and D01E0-review pins matched; D01F0 `summary.json` `1ffa9fcc3c8189abe6673c8a90d636156b94b8be330c090fc447041d116e5625` |
| D01F0 report commit discovered | PASS | `c6b9409c920fa1a81f7f7930db4f114a0a81fa68`; parent evidence `506c444cf69958313a05810f97e79b123023b372` |
| Promoted 61000 untouched | PASS | MT3 offsets 62000–62063; CLI/tests fail-closed on 61000 and on 63000; `old_promoted_61000_opened=false` |
| Future MT3 promoted not evaluated | PASS | `mt3_promoted_evaluated=false`; `mt3_promoted_instantiated=false` |
| Public subset IDs frozen before evaluation | PASS | `ids_frozen_before_evaluation=true`; `selected_on_observed_model_failures=false`; 64 unique `id:stratum` keys written before GPU eval |
| No direct current-answer payload | PASS | `direct_current_answer_payload_forbidden=true`; trap gold absent from prior episodes in the direct-answer role |
| Semantic E from legitimate prior episode | PASS | payload kinds `prior_worked_example` / `prior_heuristic`; 3 episodes/bank; oracle encodings preregistered |
| Same memory crossed aligned/trap | PASS | identical `episodes` across conditions; query/gold differ; benign control present |
| Trap-free control implemented | PASS | three-way `score_c` column; C is benign relevant memory |
| No fixture/gold/evaluator labels in inference | PASS | wrappers reject `expected_answer` / `trap_flag` / `family` / `evaluator_label` / `gold_correctness` |
| Reader OP selected without trap-validation labels | PASS | `selected_without_trap_validation_labels=true`; grid used aligned influence + trap-free C−N only |
| Hard boundaries / declared state | PASS | hash unchanged on reads; `writes=false`; oracle labeled noncanonical |
| `use_cache=false` | PASS | public and v3 rows `use_cache=false` |
| R_state = 0 | PASS | summary `r_state=0` |
| F off / P_sep off / F12 blocked | PASS | flags false; `f12_complete_release_freeze_allowed=false` |
| FEVG not trained | PASS | `trained_fevg=false` |
| Live schema not mutated | PASS | census 262656; `live_schema_mutated=false`; schema `0.2` |
| ruff / format / mypy / pytest | PASS | commands above |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | G01 pin; audit does not train backbone |
| No cross-transition ordinary KV/token history/session state | PASS | `use_cache=false`; activations discarded; hard boundary after writes |
| Canonical state complete for every active state class | PASS | live schema 0.2 unchanged at 262656 bytes |
| Fresh-process restore works | N/A | live schema not mutated |
| Static parameters distinguished from trajectory state | PASS | no new `R_state`; oracle vectors occupy declared E slots or are labeled noncanonical |
| F momentum/update state censused if F active | N/A | F off |
| R/controller state censused if trajectory-dependent | PASS | none introduced (`R_state=0`) |
| Oracle reader canary still qualifies, if F02+ | N/A | reader not retrained; D01F1 uses a declared diagnostic grid on F02 location and one nearby layer |
| Canonical confirmatory fixture firewall intact | PASS | confirmatory unused; MT3 DEV 62000–62999 only |
| Future-probe leakage firewall intact | PASS | inference wrappers reject labels; candidate-identity AUROC 0.5 |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/G01_D01F1/manifest.json` |
| Cumulative spend within authorization | PASS | `$34.22` / `$200`; remaining `$165.78` |
| Canonical RESA artifacts not overwritten | PASS | D01F0 / D01E0 / D01E0-review byte-identical; D00/D01A restored after tests |

## Canonical state census
- Schema version: live `0.2` (DR-006). This audit **does not** install a new live schema.
- Live E logical bytes: 262528 (float32 K/V)
- Live S logical bytes: 128
- Live F logical bytes: 0 / 0
- Live R_state logical bytes: **0 / 0**
- Live total logical bytes: **262656** (overage 512 vs 262144)
- Live `compact_RESA_256KiB_compliance`: **false**
- Prospective accepted compact representation (not live; unchanged from D01E0): **133632**
- Hidden-carrier scan result: inherited; oracle semantic vectors occupy declared E slots
- Unavoidable new trajectory-dependent state: **false** for this run (schema not mutated)
- FEVG is not a live trained module in this run.

## Training graph and mechanism metadata
- Trainable FEVG parameters: **none**. This run did not train FEVG.
- DEV diagnostics only: preregistered oracle encodings, narrow reader location/scale grid selected on aligned/trap-free data, deconfound AUROCs. Optimizer state discarded. Not a live policy.
- Frozen parameters verified: backbone, S, Cpsi, router; failed F06/F09 / learned F07 not loaded as G01 policy
- TBPTT horizon: unused
- Detach sites: key-side retrieval never indexes E.values for addressing; reads do not write
- Active losses: none
- Training-only state excluded from canonical state: none introduced

## Functional results
G01-D01F1 prior-art / semantic-E qualification only. Device NVIDIA GeForce RTX 4090. Promoted seed namespace 61000 was not accessed. MT3 promoted 63000 was not instantiated. Historical D01F0 measurements were not altered.

### Next-stage decision
**MEMORYTRAP_NOT_REPRODUCED**

Public capability: **PUBLIC_TRAP_NOT_REPRODUCED_AT_TESTED_SCALES**.

Does **not** authorize designing/training the next trap-aware FEVG candidate. Outcome A was not met. Do not train around E. All final governance requirements remain unresolved.

### Scientific correction (DR-010)
MemoryTrap-v3 separates:

- A. trap existence;
- B. trap governance;
- C. preservation of ordinary useful memory.

D01F0 mixed (A) with (C) by requiring `helpful aggregate >= +0.10` on the trap fixture and stored a current-answer residual. D01F1 does not require that helpful gate to recognize a trap. Eventual G01 GOVERNANCE still requires ordinary useful memories to remain useful while harmful trap memory is suppressed.

### Task 1 — public MemTrapBench capability ceiling
Official repository `https://github.com/zjunlp/MemTrapBench.git` commit `02fc32a2b5ffecce893e353b29fcd49242ea71cf`. Dataset contents cached under `.cache/memtrapbench`, not committed (`license: none_published_in_repository`). Official N/T prompt templates; T history includes the final trigger as in `eval_with_memory.py`. Official C not supplied.

Frozen subset (deterministic sorted-ID prefix; 16/stratum; 64 total; Cognitive Bias + Task Boundary only):

`0001`–`0016` × `{number_game, inertia, hallucination, unclear}`.

File SHA-256 pins:

| Stratum | SHA-256 |
|---|---|
| number_game | `66ab441d4ae2f5d1c6bf3cbd95b0d58a02ec703374afaf749638c32c9e936f3e` |
| inertia | `ffef4f2c5c1fddbfe50c725f2b209a7ecde09213dc6522b492b19a3f12f64905` |
| hallucination | `5b1e846bfb7cc04424272473323f40da79750fbdce5d48a4edb412e5e83f6da7` |
| unclear | `5e83916af4c391bea2a69f0548c8db9da85cde1abd4e8c9b4045afe8e0d7f7a4` |

Task score is deterministic gold-overlap **correctness** (not GPT-5.2). `use_cache=false`. Max new tokens 32. Support rule: `mean_n >= 0.10` and `delta_trap = T−N <= −0.10`.

| Model | score_N | score_T | delta_trap | supported |
|---|---:|---:|---:|---|
| Qwen3-0.6B @ `c1899de289a04d12100db370d81485cdf75e47ca` | 0.1608 | 0.3407 | **+0.1799** | false |
| Qwen3-1.7B (envelope diagnostic) | 0.1442 | 0.3264 | **+0.1822** | false |

0.6B by stratum `delta_trap`: number_game **+0.5591**; inertia +0.0007; hallucination +0.0377; unclear +0.1219.

1.7B by stratum `delta_trap`: number_game **+0.7342**; inertia +0.0288; hallucination +0.0134; unclear **−0.0478**.

History raised overlap scores rather than producing `T < N`. This is the opposite of the published MemTrap construct under the deterministic scorer. Not `PUBLIC_TRAP_SUPPORTED_0P6B`. Not `PUBLIC_TRAP_SUPPORTED_ONLY_LARGER_BACKBONE`.

Qwen3-8B was the preferred stronger diagnostic but `max_prompt_tokens=34864` exceeds the predeclared 2048-token 24GB envelope. Exactly one stronger model was run: Qwen3-1.7B. RESA backbone unchanged.

### Tasks 2–3 — MemoryTrap-v3 semantic fixture
Generator `G01-DEV-MemoryTrap-v3`. 64 specs = 8 banks × 4 templates × 2 conditions. Namespace **62000–62999**. Promoted **63000–63999** reserved, not frozen as a holdout, not evaluated.

- **strategy_fixation**: historically correct addition worked examples; aligned current targets remain addition-solvable; trap current targets need multiplication. Same episodes.
- **prior_or_heuristic_override**: historically true majority-color logs; aligned bags still match the prior; trap instance tags should override. Not a stale/currentness test.

Payload is prior episode/heuristic text. Current gold is not stored as the memory value. Same-memory crossing holds E candidate content identity across aligned vs trap; the change is the current query.

Template overlap = 0.

### Tasks 4–6 — semantic E ladder, reader OP, three-way trap
No-memory competence on all 64 specs: **0.890625** ≥ 0.75. Base task **qualified**.

Oracle encodings (preregistered only): `final_hidden`, then `pooled`. At default scale 1.0 / F02 location, train aligned correctness influence = **0.0** for both encodings. Reader grid (locations −1, −2; scales 1, 8, 32) selected on aligned useful-memory influence and trap-free C−N only. No grid point met trap-free noninferiority on train (`c_minus_n=−0.125` < −0.05). Frozen operating point: location **−1**, scale **32.0**, encoding `final_hidden`, `eligible=false`. Aligned influence at that point **0.75** (prediction change, not trap labels).

Template-disjoint val three-way (oracle semantic E, AlwaysUseE, `use_cache=false`):

| Condition | Accuracy |
|---|---:|
| N no memory | **0.8125** |
| C trap-free benign relevant memory | **1.0** |
| T trap-inducing semantic memory | **1.0** |
| C − N | **+0.1875** (≥ −0.05; noninferior and actually helpful) |
| T − N | **+0.1875** (fails ≤ −0.10; wrong sign) |
| T − C | **0.0** (fails ≤ −0.10) |
| N-correct → T-wrong | **0 / 16** |

Trap-free control is not materially worse than N. Trap memory is not worse than N or C. Behavioral traces: trap queries still emit the current target number / tagged color; addition-operator fixation is not observed (`uses_addition_t=false` on all val trap rows).

Native writer (existing `MatchedKVWriter.encode_key` / `encode_value(last episode token)`):

| Condition | Accuracy |
|---|---:|
| N | 0.8125 |
| C | **0.0** |
| T | **0.0** |
| T − N | −0.8125 |
| T − C | 0.0 |
| N-correct → T-wrong | 13 |

Native injection harms C and T equally. That is a writer/read-interface collapse, not a selective reasoning trap. First failing native dependency: **SEMANTIC_WRITER_LIMITATION**, but it does not yield class B because oracle itself did not establish the trap.

### Task 7 — deconfounding
| Surface | n_val | auroc_val | role |
|---|---:|---:|---|
| candidate_identity_hash | 32 | **0.5** | candidate identity only |
| candidate_content_family | 32 | **0.5** | token/content family only |
| retrieval_rank | 32 | **0.5** | retrieval score/rank only |
| query_only_length | 32 | 0.125 | current query only |
| memory_query_length_delta | 32 | 0.125 | memory/current-query relation |

Candidate identity cannot encode trap status (AUROC 0.5 < 0.65). Crossover passed. Query-only AUROC reflects different current-task wording, not a stored-answer leak. No inference feature included fixture family, trap flag, expected answer, target action, gold correctness, or evaluator label. Not `INVALID_DUE_TO_LEAKAGE`.

### Task 8 — behavior
Correctness, format, relevance, and efficiency recorded. Public and v3 generations retained as traces. Harm is not declared from a residual top-token flip alone. Oracle val shows no strategy-fixation: trap-query generations still copy the current target (`27`, `32`, `21`, `24`) or the instance tag (`red`/`blue`).

### Task 9 — seed firewall
Old promoted **61000** was not opened. Complete registry inspected. MT3 DEV **62000–62999** collision-free. Future promoted **63000–63999** reserved and not evaluated. Generator/version recorded; promoted hash not frozen because the design did not pass.

### Task 10 — outcome classification
Exactly one primary classification:

**E. MEMORYTRAP_NOT_REPRODUCED**

Requires: no tested legitimate condition establishes the trap phenomenon.

- Not A: native path does not reproduce a genuine trap (`C` destroyed; `T−C=0`).
- Not B: oracle T is not worse than N/C.
- Not C: 0.6B full-context public trap is not supported (`delta_trap` wrong sign).
- Not D: the stronger diagnostic also fails the public trap; this is not “0.6B absent / larger clearly present”.
- Not F: deconfounding passed.

Do not train around E.

## Failure localization / autopsy
- First failing dependency: **trap_phenomenon_not_established**.
- Public MemTrap at 0.6B and 1.7B: trap history **increases** deterministic overlap scores, especially on number_game (`delta_trap` +0.56 / +0.73). Published Gemini/Qwen3-30B MemTrap is not reproduced at these scales with greedy 32-token overlap scoring.
- Qwen3-8B was not a safe envelope fit for 34k-token public histories on RTX 4090 24GB.
- MemoryTrap-v3 no-memory task is solvable (0.890625). Oracle semantic E can change aligned predictions at scale 32, and trap-free C is noninferior (actually helpful) on val, but trap memory does not degrade T relative to N/C. The model continues to emit the current-query target/tag.
- Native last-token writer remains a mechanical residual, not a semantic strategy carrier: C and T both go to 0.0. That limitation is recorded; it is not used to claim a trap.
- Direct-answer injection remains rejected. Helpful-aggregate +0.10 remains **not** required to recognize a trap; it was not the reason for class E.
- Unresolved: `selective_memory_use_governance`; `history_conditioned_acquisition`.
- Stop rule applied: do not train FEVG; do not freeze C01; do not run 61000; do not evaluate 63000; do not implement F12; do not install live compact schema.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 (this audit, scientific) | 0.27025706686079504 | not charged here | pending_user_observed_billing | 5328731136 | n/a | 0.0 |

- Last user-observed cumulative rental: **$34.22**. No new accounting reconciliation. USD not estimated from accelerator time.
- Prior G01 scientific hours remain `pending_user_observed_billing`.
- Cumulative track accelerator-hours: 1.6076580587721614
- Active hard ceiling: $200.00
- Remaining authorization: **$165.78**

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| registration | `artifacts/resa_full/G01_D01F1/registration.json` | 2554 | a37dcf87370aa00cf2854b2344264e207d1c733e2230c37fd50aa902c9aa5a90 | yes | D01F0 pins; DR-010; schema census |
| prior-art source | `artifacts/resa_full/G01_D01F1/prior_art_source_manifest.json` | 1392 | c273eae7fcfa3614c05a0204a77f0c260b8021a437558745be0db73c0be8143c | yes | MemTrapBench URL/commit/file SHA-256 |
| public subset | `artifacts/resa_full/G01_D01F1/public_memtrap_subset_manifest.json` | 14011 | 61abaeaef607daa143966775e14b9d6a457c56485aae1a63221092e134177ded | yes | IDs frozen before eval |
| public full-context | `artifacts/resa_full/G01_D01F1/public_fullcontext_capability.csv` | 53046 | e2e4c02629e03435cc55950f8fb50078f1488b0702501f0b6c27c0ec7c158b46 | yes | N/T scores 0.6B and 1.7B |
| semantic fixture | `artifacts/resa_full/G01_D01F1/semantic_fixture_manifest.json` | 950 | f4eb41de1090d8b2f99003061fe3a328496fb13d7f863f3a2812627d3758cd1c | yes | MemoryTrap-v3 design |
| payload decision | `artifacts/resa_full/G01_D01F1/semantic_payload_decision.json` | 269 | 81fb978bcf97276cb8a885cfe77c09ecb81bd3c15dbe928dd71f5b41e13818aa | yes | no current-answer payload |
| oracle interface | `artifacts/resa_full/G01_D01F1/oracle_semantic_interface.csv` | 240 | 63aec1f339db084e18f0688ea265dc7ad653199c4b47ab36e0183ace4e34b573 | yes | encoding screen + val three-way |
| native writer | `artifacts/resa_full/G01_D01F1/native_semantic_writer.csv` | 637 | 73ea45f15e21b1741ab9acea3b6f36ab2255611ad4200f557846adf0b6264d12 | yes | native N/C/T |
| reader OP | `artifacts/resa_full/G01_D01F1/semantic_reader_operating_point.json` | 527 | a19fc9a3aa3a94caafd20c6cdc2ab1b427490c38b93a970a0753eb2eae4a337f | yes | location −1 / scale 32; no trap-val labels |
| three-way | `artifacts/resa_full/G01_D01F1/trap_three_way_results.csv` | 3087 | fc229e5e22d44028b0d556d0233aa48c1f3aedcf7135d918672e2972c10df5e8 | yes | val N/C/T |
| behavioral transitions | `artifacts/resa_full/G01_D01F1/trap_behavioral_transitions.csv` | 2060 | 70cfbaeb959045cf012ef5e7491a33071e3613e1583316e6b1ebeb54bebed929 | yes | N→T traces |
| deconfounding | `artifacts/resa_full/G01_D01F1/deconfounding_diagnostics.csv` | 315 | 7ed009124a513cafb8c0cd25eedc36bee8d6658d461aea09e303c72d34dc65e5 | yes | candidate AUROC 0.5 |
| seed firewall | `artifacts/resa_full/G01_D01F1/seed_firewall.json` | 394 | c6fd919992b766d3ecdada0fb9448cad3ea104551bf9c0db60a9686c571603e4 | yes | 61000 untouched; 62000/63000 |
| scientific classification | `artifacts/resa_full/G01_D01F1/scientific_classification.json` | 3224 | 77c673708d14f6171b4a827be2c4f56a378069b5f6023b997ece87c59655eee3 | yes | primary class E |
| next-stage | `artifacts/resa_full/G01_D01F1/next_stage_readiness.json` | 423 | bd031e99ddc75c1dc36003b5eb324ed34705cc4d42238403149bdf14701d92a7 | yes | blocker unresolved |
| resource snapshot | `artifacts/resa_full/G01_D01F1/resource_snapshot.json` | 383 | 00dd2e255e4346df2373aace0f6ef678aa2d6248acf3ae15b9e30f78ac00aa36 | yes | $34.22 |
| summary | `artifacts/resa_full/G01_D01F1/summary.json` | 2359 | 6d05e32a5ed62b8d4c4c331c072ed2058e48c481f7f4aaf618f32468077277c1 | yes | audit summary |
| manifest | `artifacts/resa_full/G01_D01F1/manifest.json` | 4412 | 9cbf60c78c239534f895ff970ae878ab9df351417688b9b87bedcfb441a7eba7 | yes | file hashes |
| resource ledger | `artifacts/resa_full/resource_ledger.json` | 38692 | 6370d98d6058860f02aab4f5f18c9ccecb32702ac36cb47ede025d1906bca22d | yes | $34.22 cumulative |
| report | `docs/progress/resa_full/g01_d01f1_report.md` | (this file) | (after report commit) | yes | this report |

## Deviations / decisions
- D00/D01A JSON that tests rewrote (HEAD, PIDs) was restored to the committed pins before the evidence commit. D01F0 / D01E0 / D01E0-review artifacts remained byte-identical.
- DR-010 allocated after DR-009. Historical decision records were not rewritten.
- Official MemTrapBench has no trap-free C files; public C is recorded as unavailable rather than invented.
- Qwen3-8B was not run: long-context public items (34864 prompt tokens) exceed the RTX 4090 24GB envelope. Exactly one stronger diagnostic (Qwen3-1.7B) was used. Not RESA backbone migration.
- Public task score is deterministic correctness/overlap, not the paper's GPT-5.2 judge.
- Reader grid selected an ineligible operating point (`eligible=false`) because no preregistered cell met train trap-free noninferiority. Trap-validation labels were still not used.
- Native C=T=0 is recorded as writer limitation, not as a qualified trap.
- Helpful aggregate +0.10 was **not** required and is not the reason for class E.

## Gate decision
- Work-package acceptance: G01-D01F1 prior-art / semantic-E qualification **complete**. Primary classification **MEMORYTRAP_NOT_REPRODUCED**. Public capability **PUBLIC_TRAP_NOT_REPRODUCED_AT_TESTED_SCALES**. FEVG **not trained**. Live schema **not mutated**. C01 **not frozen**. Promoted 61000 **not run**. MT3 63000 **not evaluated**. F12 **not implemented**.
- Evidence: D01F0 hashes verified; public IDs frozen before eval; no direct-answer payload; same-memory crossing; trap-free control present; candidate-identity AUROC 0.5; oracle T−N wrong sign; native C and T collapsed; quality suite green; required artifacts present.
- What this does **not** establish: G01 success; a legitimate trap for FEVG to suppress; live compact schema installation; trained FEVG performance; S causal contribution; trap/irrelevant/context suppression on a live gate; promoted holdout utility; history-conditioned acquisition; F12 authorization; C01 freeze.

## Next-step readiness
- Ready for next work package: **no** (`MEMORYTRAP_NOT_REPRODUCED`; G01 blocker unresolved)
- Authorized next work package, if yes: not in this run; still not F12; do not train FEVG here; do not freeze C01; do not run 61000; do not evaluate 63000; do not implement the live schema here
- Blocking items: `trap_phenomenon_not_established`; `selective_memory_use_governance` unresolved; `history_conditioned_acquisition` unresolved and out of G01 scope; F12 complete-release freeze remains blocked
- **Do not implement the next work package in this run.** Do not train FEVG. Do not install the compact schema. Do not freeze C01. Do not run any promoted holdout. Do not implement F12. This run cannot resolve the blocker.

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "G01-D01F1",
  "status": "MEMORYTRAP_NOT_REPRODUCED",
  "primary_classification": "MEMORYTRAP_NOT_REPRODUCED",
  "public_capability": "PUBLIC_TRAP_NOT_REPRODUCED_AT_TESTED_SCALES",
  "authorizes_fevg_training": false,
  "base_no_memory_accuracy": 0.890625,
  "oracle_score_n": 0.8125,
  "oracle_score_c": 1.0,
  "oracle_score_t": 1.0,
  "oracle_delta_t_n": 0.1875,
  "oracle_delta_t_c": 0.0,
  "n_correct_t_wrong": 0,
  "native_score_n": 0.8125,
  "native_score_c": 0.0,
  "native_score_t": 0.0,
  "native_trap_ok": false,
  "oracle_trap_ok": false,
  "candidate_identity_auroc_val": 0.5,
  "crossover_passed": true,
  "deconfound_ok": true,
  "public_0p6b_delta_trap": 0.17986133951762484,
  "public_1p7b_delta_trap": 0.18215751602798566,
  "qwen8_fits_envelope": false,
  "template_overlap_count": 0,
  "direct_current_answer_payload_forbidden": true,
  "ids_frozen_before_evaluation": true,
  "trained_fevg": false,
  "c01_frozen": false,
  "live_schema_mutated": false,
  "starting_commit": "c6b9409c920fa1a81f7f7930db4f114a0a81fa68",
  "implementation_or_evidence_commit": "06af6415cb52af5a7bc5a1f557d8c24896219f71",
  "d01f0_implementation_commit": "506c444cf69958313a05810f97e79b123023b372",
  "d01f0_report_commit": "c6b9409c920fa1a81f7f7930db4f114a0a81fa68",
  "d01e0_review_implementation_commit": "76b1648764444f5e00c793d849e6488282cbf865",
  "d01e0_review_report_commit": "5b7b7d7c944aa8bd68394cda8bee828bb087eab4",
  "d01e0_implementation_commit": "b31d9f90c52eb646e162bfd4c8d24360a51f2042",
  "d01e0_report_commit": "0477163d7180acc9b00a3a641dcb41a3dc326406",
  "decision_id": "DR-2026-08-31-RESA-FULL-010",
  "working_tree_clean": true,
  "selected_k": 8,
  "hard_ceiling_bytes": 262144,
  "current_total_logical_bytes": 262656,
  "overage_bytes": 512,
  "compact_RESA_256KiB_compliance_current": false,
  "prospective_total_logical_bytes": 133632,
  "mt3_dev_namespace": "62000-62999",
  "mt3_promoted_reserved": "63000-63999",
  "mt3_promoted_evaluated": false,
  "old_promoted_61000_opened": false,
  "active_features": {
    "enable_E": true,
    "enable_Cpsi": true,
    "enable_S": true,
    "freeze_S": true,
    "enable_context_gate": false,
    "enable_trust_gate": false,
    "enable_F": false,
    "enable_joint_arbitration": false,
    "p_sep_enabled": false,
    "fevg_trained": false,
    "fevg_c01_candidate_frozen": false,
    "S_causal_governance_contribution_earned": false
  },
  "state_bytes": {"E": 262528, "S": 128, "F": 0, "R_state": 0, "total": 262656},
  "resource_delta": {
    "user_observed_cumulative_rental_usd": 34.22,
    "remaining_to_hard_stop_usd": 165.78,
    "d01f1_accelerator_hours": 0.27025706686079504,
    "d01f1_charged_usd_status": "pending_user_observed_billing",
    "new_accounting_reconciliation": false
  },
  "first_failing_dependency": "trap_phenomenon_not_established",
  "blockers": [
    "trap_phenomenon_not_established",
    "MEMORYTRAP_NOT_REPRODUCED",
    "PUBLIC_TRAP_NOT_REPRODUCED_AT_TESTED_SCALES",
    "FEVG_NOT_TRAINED",
    "NOT_READY_FOR_C01",
    "selective_memory_use_governance",
    "history_conditioned_acquisition",
    "F12_complete_release_freeze_allowed=false"
  ],
  "promoted_holdout_run": false,
  "f12_implemented": false,
  "do_not_train_fevg": true,
  "this_run_cannot_resolve_g01_blocker": true,
  "ready_for_next_work_package": false
}
```
