# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01F3-M01
- Status: **FAIL**. Primary classification **8B_SUBSTRATE_MINIMALIZATION_ROUTER_REGRESSION**. This is an exploratory RESA-Full / G01 engineering adoption package on branch `resa-full/g01-qwen3-8b-v1`, created from the exact clean S01 REPORT commit. It does **not** train governance. It does **not** train FEVG. It does **not** convert this branch into canonical confirmatory POM evidence. Entry gates: G01-D01F2-R01 `8B_READER_SELECTIVE_PASS_ALT_B`; G01-D01F2-E01 `8B_E_WRITER_PORTABILITY_PASS`; G01-D01F2-C01 `8B_CPSI_REVISION_PORTABILITY_PASS`; G01-D01F2-S01 `8B_S_CONTEXT_ACCESS_PORTABILITY_PASS`. S01 evidence commit `5f5c6ed6b451ec2d9c5055669c4ad100b55c498f`. Exact S01 REPORT commit discovered: `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`. Decision record allocated collision-free: `DR-2026-09-01-RESA-FULL-011`. Backbone pin frozen: `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`, dtype `bfloat16`, attention `sdpa`, completely frozen; model parameter fingerprint `52646e400a41c71f9f52aecffaf7741eaa84a620f829039a00d807ef81bcdf7d` unchanged. Tokenizer revision same as model; transformers `5.16.1`; torch `2.13.0+cu130`; CUDA `13.0`; chat-template fingerprint `1415a407f4a10d92949d42515b2ad2a73f5f47f2cb4ac2138f30f6a174734fbc`. Reader frozen: PCA 4096→1024 `W_down` `b0482fc3…b730b342`; ALT-B last-layer MLP down_proj SVD rank 1024 `W_down` `325bc7f4…093dc3a`; gated_residual after final RMSNorm directly before lm_head; gate = 1; EncodeValue scale = 50. Compact IntegratedMemoryState schema **0.3** installed on this 8B engineering branch only (canonical 0.6B live schema remains 0.2): E keys/values `[32,1024]` BF16; occupancy/strength `[32]` float32; slot_status `[32]` int32; S.hidden `[32]` float32; F absent; R_state absent; no `E.context_signature`. Compact logical bytes **131584** ≤ 262144, recomputed from actual tensors. Hidden-carrier scan `PASS_declared_only`. Native 4096-d trajectory memory absent. Historical learned-router artifact preserved unused (`e1972ba3…0cb2674a`). Historical learned Cpsi artifact preserved unused (`a2018bc5…259defec`). Learned-router utility = **NOT_EARNED**. Learned Cpsi parameter utility = **NOT_EARNED**. Prospective active path: `FirstEmptyRouter` + `DeterministicThresholdConsolidator` (match threshold 0.9995, not retuned). New integration holdout **68000–68999** (`resa-full-g01-d01f3-m01-engineering-holdout-v0.1`); 61000 not opened; 62000–63999 unused. On that holdout, first-empty routing fired on every registered E write (`first_empty_routing=1`). E plain weighted accuracy **0.984** ≥ 0.75. E variant weighted accuracy **0.972** ≥ 0.75. Ladder 1/2/4/8/16/32 present. n=32 plain = 31/32 = 0.96875. Hard fail: n=32 `targeted_correct_slot_donor` `ok=0` (n=8 targeted donor `ok=1`). That sets `intervention_ok=False` → `router_ok=False` → class **B**. Per STOP: Cpsi, F02 reader SELECTIVE_PASS, S readout/donor, always-use canary, and integrated `{E,S}` restore were **not** executed. The learned router was **not** silently restored. Cpsi 0.9995 was **not** retuned. `LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED` carried forward (secondary; not a primary class). `governance_training_authorized = false`. Canonical `resa-full/g01-fevg-v1` remains `0f3465ae34911bbc263edfdaf66df9e59ff9306d`. Feasibility lineage `resa-full/g01-qwen3-8b-feasibility` remains `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`. last_user_observed_cumulative_rental_usd = **42.34**. subsequent_charged_usd_status = **pending_user_observed_billing**. Accelerator-active hours `0.151393`. Failed-run compute hours `0.151393`. Charged USD not estimated. Prior `$8.12` reconciliation not added again. After B: **STOP** and return for review. Do not restore the learned router and call the package PASS. Do not train governance.
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-09-01T17:10:00-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-qwen3-8b-v1` at `/workspace/pom/pom-resa-full`
- Starting commit: `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0` (`docs(G01-D01F2-S01): record 8B S qualification`)
- Implementation/evidence commit: `3ca720e26e579a55b2b81b08d0ab8a1479c83a6a` (`experiment(resa-full): adopt minimal Qwen3-8B G01 substrate`)
- Exact S01 REPORT commit (discovered): `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`
- S01 evidence commit: `5f5c6ed6b451ec2d9c5055669c4ad100b55c498f`
- C01 evidence commit: `999d99c495366d49bda96d391e70f7b5995b5d29`
- C01 report commit: `a90ad5360a88237c9ea4b2499cd5c04c3a8e559f`
- E01 evidence commit: `e56fb375dabcc73e628c05bec3f10e634d9db9f1`
- E01 report commit: `ae03b5636af3f48291b9b108d15ae8f979f3a3ac`
- R01 evidence commit: `8f446a3f3e9739f9e0f70b7b18bfe1298b16ac90`
- R01 report commit: `0232772ae1147b0b34c0e63a9af70d31fcae82eb`
- Historical D01F2 evidence commit: `edd1cb6719e91a9ac437afc1ebbe9822c3e66090`
- Historical D01F2 report commit: `d54774ef51f9dc18c3aaf9ff33942d72351b71d7`
- Historical D01F2-D01 evidence commit: `5d0311d32e8482ceee369294347e919325048144`
- Historical D01F2-D01 report commit: `40694f7b3b383541dbd0fea5ed9cb95648097cb4`
- Canonical G01 0.6B reference: `resa-full/g01-fevg-v1` @ `0f3465ae34911bbc263edfdaf66df9e59ff9306d`
- Feasibility lineage (untouched): `resa-full/g01-qwen3-8b-feasibility` @ `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `experiment(resa-full): adopt minimal Qwen3-8B G01 substrate`
- Suggested report commit message: `docs(G01-D01F3-M01): record 8B substrate adoption`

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
- Active decision records checked: `DR-2026-08-28-RESA-FULL-001` through `DR-2026-08-31-RESA-FULL-010`; **011 was collision-free** and allocated as `DR-2026-09-01-RESA-FULL-011`
- New decision record: `docs/resa_full/DR-2026-09-01-RESA-FULL-011_Qwen3_8B_G01_Substrate_Adoption.md` SHA-256 `5986f811758b4363998abd039e16f15c351de8dadd102fbc629a329650c224ac`
- Feasibility pin (unchanged): `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`; dtype `bfloat16`; attention `sdpa`; completely frozen
- Canonical G01 live backbone **unchanged**: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`
- M01 config: `configs/resa_full/g01/qwen3_8b_m01.yaml` SHA-256 `040b422ecea4a621b48ec1045180e9fcbae12714b2427a65be0289596bb12c6f`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- Sealed D01F2 artifacts preserved byte-identically under `artifacts/resa_full/G01_D01F2_8B_Feasibility/` (`scientific_classification.json` SHA-256 `f259e3c909ef10cd0def82b830264cdbc3e30b8450f7ccac6ba25efee38f28da`)
- Sealed D01F2-D01 artifacts preserved byte-identically under `artifacts/resa_full/G01_D01F2_D01_8B_Reader_Autopsy/` (`scientific_localization.json` SHA-256 `81ca42272e438fc6cf0c9db0d44d107bd2cb022bbffcff7c428e396f398da9ca`)
- Sealed D01F2-R01 artifacts preserved byte-identically under `artifacts/resa_full/G01_D01F2_R01_8B_Projection_Repair/` (`scientific_classification.json` SHA-256 `c45d4bdc5e8a2b65480b3c9c42f29c15097a26e6cf09a812319beb77269b2c1e`; PCA npy `ed0347f2b12a06cb276ca430f31ed98e610fdc24657efa730c2a8e254f246f14`; ALT-B npy `d329c9b6cdd6689770eed3ba86b0048cb974b706a024a4b1fcf67412c432b3c4`)
- Sealed D01F2-E01 artifacts preserved byte-identically under `artifacts/resa_full/G01_D01F2_E01_8B_E_Writer/` (`scientific_classification.json` SHA-256 `48cbaa4ecb5da477fca55bd96b410ed71b48ff3453ef59b58e0ec94db9c425fb`; `router_static.pt` SHA-256 `e1972ba30e78e28121beef77f17fb3915b4f028e764e89c2252da4af0cb2674a`)
- Sealed D01F2-C01 artifacts preserved byte-identically under `artifacts/resa_full/G01_D01F2_C01_8B_Cpsi/` (`scientific_classification.json` SHA-256 `d5a18ce8cc4b23afe759857280513a846183c9fa04b0f3ff57c94121bea96581`; Cpsi `cpsi_static.pt` SHA-256 `a2018bc51d8ade132b37511be89125d2d9c9c8a5347e7596a9a7c3d9259defec`)
- Sealed D01F2-S01 artifacts preserved byte-identically under `artifacts/resa_full/G01_D01F2_S01_8B_S/` (`scientific_classification.json` SHA-256 `e6c506332cdf4eff8b84ea83d5601e509adb139d5fd83f89ec64c1b87b33b8ea`; `s_static.safetensors` SHA-256 `aa4522120343086e5c35e92629082c55f5f880d4cd7ae84085fc02ebc5039e15`)
- Prior milestone reports checked: through `g01_d01f2_s01_8b_s.md`

Entry gate G01-D01F2-S01 PASS, primary `8B_S_CONTEXT_ACCESS_PORTABILITY_PASS`, evidence `5f5c6ed6b451ec2d9c5055669c4ad100b55c498f`. Exact S01 REPORT commit discovered as the unique `docs(G01-D01F2-S01): record 8B S qualification` child of that evidence: `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`. Branch `resa-full/g01-qwen3-8b-v1` was created from that exact REPORT commit. Feasibility branch was not rewritten.

Frozen 8B substrate pins (not retrained):
- Backbone: `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`, frozen
- Reader: G01-D01F2-R01 `8B_READER_SELECTIVE_PASS_ALT_B`
- Key path: frozen PCA 4096→1024, `W_down` SHA-256 `b0482fc3f86c068f94318fa55249aa50c0bb9b79b59078ab054bf5ddb730b342`, address `cosine_top1_v1`
- Value path: frozen ALT-B 1024→4096, `W_down` SHA-256 `325bc7f436589f01a883520f87cc1ec849198f3af8f2c6e91399dcf60393dc3a`
- EncodeValue scale: 50
- Injection: gated_residual after final RMSNorm, directly before lm_head, fixed gate = 1
- Historical writer/router artifact (preserved, **not** the active M01 path): E01 `IndependentScoreTopKRouter` Linear(1024,32) checkpoint SHA-256 `e1972ba30e78e28121beef77f17fb3915b4f028e764e89c2252da4af0cb2674a`
- Historical Cpsi artifact (preserved, **not** the active M01 path): C01 `cpsi_static.pt` SHA-256 `a2018bc51d8ade132b37511be89125d2d9c9c8a5347e7596a9a7c3d9259defec`
- S static checkpoint SHA-256 `aa4522120343086e5c35e92629082c55f5f880d4cd7ae84085fc02ebc5039e15` (not re-executed; STOP after router regression)
- Learned Cpsi parameter utility = **NOT EARNED**
- Learned-router utility = **NOT EARNED**
- Prospective selected router: `FirstEmptyRouter` (top_k=1, lowest-index empty slot)
- Prospective selected Cpsi: `DeterministicThresholdConsolidator` (cosine ≥ 0.9995 overwrite one matched slot, else first-empty raw commit)

`LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED` is **not** claimed solved by adopting the substrate. It remains a documented limitation for a later semantic MemoryTrap/governance bridge. Remote public MemTrap remains `Qwen3-8B public MemTrap SUPPORTED`. Remote full-context MemoryTrap and local compact-E memory influence are not automatically the same mechanism.

## Scope completed
- G01-D01F3-M01 only, on isolated branch `resa-full/g01-qwen3-8b-v1` created from S01 REPORT `6a4dd9ab`. Feasibility lineage preserved. Historical 0.6B branch untouched. No merge. No FEVG. No S→E gate. No F. No P_sep. No F12. No 61000. No 62000–63999. No 63000. No MemoryTrap training. No governance training.
- TASK 1: Exact 8B backbone freeze recorded (revision, dtype, sdpa, tokenizer revision, transformers, torch, CUDA, model fingerprint, chat-template fingerprint). Backbone remains completely frozen.
- TASK 2: Exact R01 reader freeze recorded. No reader search. No scale search. No new projection.
- TASK 3: E routing minimalized to `FirstEmptyRouter`. Historical learned-router code and `router_static.pt` preserved and not reinterpreted. New 68000 holdout: first-empty routing itself reproduced; one-shot ladder and interference largely held; **n=32 targeted slot-donor intervention failed**. STOP. Class B. Learned router not restored.
- TASK 4: Deterministic Cpsi implemented (threshold 0.9995, not tuned). Historical `cpsi_static.pt` preserved. **Not executed** after TASK 3 STOP.
- TASK 5: S contract preserved in schema 0.3 (`S.hidden` `[32]` float32 / 128 bytes). Context gate OFF. Trust gate OFF. S qualification canary **not executed** after TASK 3 STOP. `S_GEOMETRY_WARNING` remains a carried historical S01 field, not re-measured here.
- TASK 6: Compact schema **0.3** created on this 8B G01 engineering branch (collision-free). Fail-closed on dtype/shape drift. No `E.context_signature`. No additional persistent governance field. Logical 131584 ≤ 262144.
- TASK 7: New integration holdout allocated **68000–68999** after inspecting the seed registry. Generator, ranges, distributions, token eligibility, and pass thresholds frozen before execution.
- TASK 8: Integrated capability regression started on the minimal substrate. Halted at E router/intervention gate. Reader / Cpsi / S rungs not scored.
- TASK 9: Integrated fresh-process `{E,S}` restore **not run**.
- TASK 10: Always-use failure canary **not run** (development 68200 reserved; CSV empty). The S01 one-slot unrelated-cue retrieval observation remains a documented motivating canary, not a governance PASS/FAIL result, and is not claimed as MemoryTrap reproduction.
- TASK 11: Serving-semantics status carried forward: `LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED`. `governance_training_authorized = false`.
- TASK 12: Substrate freeze manifest written as the attempted engineering pin. It is **not** an authorized G01 base because primary is B.
- Primary **B**. Classification tree A–F frozen before scores. No class invented after seeing results. Serving-semantics uncertainty is a secondary field.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON | 32 slots × K/V **1024** BF16 at persistence boundary |
| Cpsi consolidator | deterministic ON (not executed after STOP) | cosine ≥ 0.9995 overwrite else first-empty raw commit; threshold **not retuned** |
| Router | FirstEmptyRouter | top_k=1 lowest-index empty slot; learned router unused |
| S | ON (not executed after STOP) | GDN2 vector; `S.hidden` `[32]` float32 / 128 bytes |
| Context / trust gate | OFF | R = trivial always-use-E; W_q / gate scale frozen zeros |
| Admission | always-write | |
| Retention | no-op | |
| F | OFF | 0 |
| Joint arbitration | OFF | |
| P_sep | OFF | |
| External archive | OFF | |
| Learned F07 | OFF | |
| Schema | **0.3** on this 8B branch | canonical 0.6B live schema remains 0.2; `E.context_signature` not installed |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/g01_d01f3_m01.py` | add | M01 qualification runner + restore worker (restore not invoked after STOP) |
| `src/pom_resa_full/fixtures/g01_d01f3_m01_holdout.py` | add | 68000-band integration holdout / development fixtures |
| `src/pom_resa_full/config.py` | modify | `load_g01_d01f3_m01_config`; M01 dispatch before F05 |
| `src/pom_resa_full/cli.py` | modify | `qualify-g01-d01f3-m01` and restore worker |
| `src/pom_resa_full/chassis.py` | modify | FirstEmptyRouter + deterministic Cpsi wiring |
| `src/pom_resa_full/memory/consolidator.py` | modify | `DeterministicThresholdConsolidator` |
| `src/pom_resa_full/memory/__init__.py` | modify | export deterministic consolidator |
| `src/pom_resa_full/state/schema.py` | modify | IntegratedMemoryState schema 0.3 + `empty_adopted_8b_state` / `validate_g01_8b_schema` |
| `src/pom_resa_full/state/serializer.py` | modify | serialize/validate schema 0.3 |
| `src/pom_resa_full/g01_d01f2.py` and D01/R01/E01/C01/S01 lineage helpers | modify | allow `resa-full/g01-qwen3-8b-v1` as 8B lineage |
| `src/pom_resa_full/telemetry/resource_ledger.py` | modify | map G01-D01F3-M01 |
| `configs/resa_full/g01/qwen3_8b_m01.yaml` | add | frozen M01 config |
| `scripts/resa_full/run_g01_d01f3_m01.py` | add | thin wrapper |
| `tests/test_g01_d01f3_m01.py` | add | provenance / schema / classification unit tests |
| `tests/test_g01_d00.py`, `test_g01_d01a.py`, `test_g01_d01b.py`, `test_g01_d01f2.py`, `test_f11_correction.py` | modify | skip 0.6B writers on v1; stage map |
| `artifacts/resa_full/G01_D01F3_M01_8B_Substrate_Adoption/` | add | evidence artifacts |
| `artifacts/resa_full/resource_ledger.json` | modify | M01 resource delta |
| `docs/resa_full/DR-2026-09-01-RESA-FULL-011_Qwen3_8B_G01_Substrate_Adoption.md` | add | prospective decision record (PASS-conditional) |
| `docs/progress/resa_full/g01_d01f3_m01_8b_substrate_adoption.md` | add | this report (report-only commit) |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `uv run ruff check .` | 0 | All checks passed | quality gate |
| `uv run ruff format --check .` | 0 | 326 files already formatted | quality gate |
| `uv run mypy src` | 0 | Success: 140 source files | quality gate |
| `uv run pytest -q` | 0 | pass (2 skipped: 0.6B writers on 8B branch) | quality gate |
| `HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0 uv run python -m pom_resa_full qualify-g01-d01f3-m01` | 0 | primary `8B_SUBSTRATE_MINIMALIZATION_ROUTER_REGRESSION` | `artifacts/resa_full/G01_D01F3_M01_8B_Substrate_Adoption/` |
| JSON validation of M01 `*.json` | 0 | all valid | artifact dir |
| Sealed D01F2 / D01F2-D01 / R01 / E01 / C01 / S01 SHA recheck | 0 | unchanged | scientific_classification / localization / npy / pt / safetensors |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| ruff check | PASS | All checks passed |
| ruff format --check | PASS | 326 files |
| mypy src | PASS | 140 source files |
| pytest -q | PASS | including `tests/test_g01_d01f3_m01.py`; 2 skipped |
| JSON artifacts | PASS | all M01 `*.json` parse |
| Sealed D01F2 SHA | PASS | `f259e3c9…` |
| Sealed D01F2-D01 SHA | PASS | `81ca4227…` |
| Sealed R01 SHA | PASS | `c45d4bdc…`; PCA `ed0347f2…`; ALT-B `d329c9b6…` |
| Sealed E01 SHA | PASS | `48cbaa4e…`; router `e1972ba3…` |
| Sealed C01 SHA | PASS | `d5a18ce8…`; Cpsi `a2018bc5…` |
| Sealed S01 SHA | PASS | `e6c50633…`; s_static `aa452212…` |
| Qualification CLI | FAIL (class B) | exit 0; STOP after router intervention |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | pinned 8B; scientific `use_cache=false`; backbone hash `52646e40…` unchanged |
| No cross-transition ordinary KV | PASS | no restore executed; chassis scientific path `use_cache=false` |
| Canonical E dims | PASS | 32 × 1024 BF16; native 4096-d not serialized as E |
| Canonical S dims | PASS | `S.hidden` `[32]` float32 / 128 bytes; not enlarged |
| Compact schema 0.3 | PASS | fail-closed; 131584 ≤ 262144; no F / R_state / `E.context_signature` |
| F / R_state | PASS | 0 / 0 |
| Context gate OFF | PASS | no S-conditioned E retrieval claimed or enabled |
| Confirmatory firewall | PASS | 61000 not opened; 62000-63999 unused; 63000 not evaluated |
| Fresh M01 namespaces | PASS | governing 68000; Cpsi 68100; canary 68200; geometry 68300; intervention 68400; S restore history 68500 |
| Prior qualification fixtures not governing | PASS | R01 64000 / E01 65000 / C01 66000 / S01 67000 not used as M01 governing E evidence |
| Provenance not a hidden carrier | PASS | hidden-carrier scan `PASS_declared_only`; native 4096 absent |
| Historical learned artifacts immutable | PASS | router `e1972ba3…`; Cpsi `a2018bc5…`; not used as active path |
| Deterministic first-empty reproduces E | FAIL | n=32 `targeted_correct_slot_donor` `ok=0` |
| Deterministic 0.9995 Cpsi reproduces revision | N/A | not executed after STOP |
| F02 reader SELECTIVE_PASS | N/A | not executed after STOP |
| S readout/donor qualification | N/A | not executed after STOP |
| Integrated `{E,S}` restore | N/A | not executed after STOP |
| Spend accounting | PASS | last_user_observed_cumulative_rental_usd=42.34; charged USD not estimated |
| D01F2 / D01 / R01 / E01 / C01 / S01 artifacts immutable | PASS | SHA-256 recheck |
| Historical 0.6B branch untouched | PASS | `0f3465ae34911bbc263edfdaf66df9e59ff9306d` |
| Historical 8B feasibility untouched | PASS | `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0` |
| Learned router not silently restored | PASS | STOP rule honored |

## Canonical state census
- Schema **0.3** is the 8B G01 engineering schema on this branch. Live canonical 0.6B schema remains 0.2. Feasibility branch was not rewritten.
- Compact E: `E.keys` [32,1024] BF16 65536; `E.values` [32,1024] BF16 65536; occupancy float32 128; strength float32 128; slot_status int32 128. **E logical 131456**.
- `S.hidden` [32] float32 **128** logical bytes.
- F=0. R_state=0. No `E.context_signature`.
- **Total logical 131584** (recomputed from actual tensors). Hard ceiling 262144. Remaining under ceiling: 130560.
- Empty adopted-state hash recorded in `state_census.json`: `73a15a7f5b61a8565938e6247ee987ba7d700f750c2abbe4655f8ed59e77d94a`. This is the empty schema census, **not** a qualifying restore state (restore not run).
- Hidden-carrier scan: `PASS_declared_only`. Undeclared tensors: none. No native 4096.

## Training graph and mechanism metadata
- Frozen: Qwen3-8B backbone, DualProjected gated-residual reader, key PCA, ALT-B, S static GDN2/readout (loaded, not scored after STOP). No FEVG. No S→E gate. No F. No governance.
- Trainable this package: **none**. `trainable_parameter_count = 0`.
- Active router: `FirstEmptyRouter` (no parameters). Historical `IndependentScoreTopKRouter` checkpoint preserved unused.
- Active Cpsi: `DeterministicThresholdConsolidator` (no parameters; match_min_cosine = 0.9995). Historical three-scalar Cpsi checkpoint preserved unused.
- No optimizer. No dataloader state. No MemoryTrap protocol execution.
- Teacher-information firewall: no hidden context label, provenance telemetry, or native 4096-d memory vector as trajectory state.

## Functional results
Engineering holdout namespace `resa-full-g01-d01f3-m01-engineering-holdout-v0.1`. Governing seed offset **68000**. Variant/Cpsi 68100. Development always-use canary 68200. Geometry 68300. Intervention 68400. S restore-history contexts 68500. Device: NVIDIA GeForce RTX 4090. Dtype: backbone BF16; E K/V BF16; S float32. Partition `engineering_holdout`. Not confirmatory. Not promoted. Not 61000 / 62000-63999 / 63000 / R01 64000 / E01 65000 / C01 66000 / S01 67000 as governing M01 evidence.

### TASK 3 — deterministic first-empty E regression (executed)
First-empty routing fired on every registered E write (`first_empty_routing=1`). Weighted means use episode `n`.

| Gate | Value | Frozen min | Result |
|---|---:|---:|---|
| plain weighted accuracy | **0.984127** | 0.75 | held |
| variant weighted accuracy | **0.972222** | 0.75 | held |
| ladder 1/2/4/8/16/32 present | yes | required | held |
| n=32 plain | 0.96875 (31/32) | (ladder presence) | held |
| first-empty routing identity | 1 on all rows | required | held |
| n=8 `targeted_correct_slot_donor` | ok=1 | required | held |
| n=32 `targeted_correct_slot_donor` | **ok=0** | required | **FAIL** |
| n=8 / n=32 `wrong_valid_whole_e_donor` | ok=1 (accuracy 0 as required for n≥2) | required | held |
| n=8 / n=32 `untouched_slot_identity` | ok=1 | required | held |
| n=8 / n=32 `slot_erase_others` | ok=1 | required | held |
| n=32 `sham_substitution` | ok=1 (accuracy 0.96875 = baseline) | required | held |

Plain ladder (accuracy): n=1 1.000; n=2 1.000; n=4 1.000; n=8 1.000; n=16 1.000; n=32 0.96875.

Interference variants did not by themselves fail the weighted 0.75 floor. Notable cells: n=2 distractor 0.50 (n=2); n=8 distractor 0.875; n=8 partial_cue 0.875; n=16 distractor 0.9375; n=16 similar_key 0.9375; n=32 distractor 0.96875; n=32 similar_key 0.96875.

`router_ok = False` solely because `intervention_ok` failed on n=32 targeted correct-slot donor substitution. Classification **B**. Learned router not restored.

### TASK 4 — deterministic Cpsi (not executed)
`deterministic_cpsi_regression.csv` is empty (0 bytes). `cpsi_ok = null`. Threshold 0.9995 was not tuned.

### TASK 8 — remaining rungs (not executed)
| Rung | Status |
|---|---|
| F02 reader SELECTIVE_PASS | not_run |
| Cpsi revision / conflict / locality | not_run |
| S readout ≥ 0.875 / donor ≥ 0.875 / sham ≤ 0.625 / empty-E | not_run |

`s_regression.json` = `{"ran": false}`. `restore_replay.json` = `{"ran": false}`. `always_use_failure_canary.csv` empty.

### TASK 9 — complete hard-boundary restore (not executed)
No qualifying serialized `{E,S}` restore was performed. No worker process was launched.

### TASK 10 — always-use failure canary (not executed)
Not optimized. Not claimed as MemoryTrap reproduction. The S01 observation that a one-slot E bank retrieves its only slot even for an unrelated cue remains a motivating canary only.

### TASK 11 — serving semantics
Status: **LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED**. Secondary field. Does not block raw-logit memory-substrate *engineering*, but this package did not PASS, so it also does not authorize the substrate as the G01 governance base. `governance_training_authorized = false`.

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| 8B model pin frozen | PASS | TASK 1 |
| Compact schema ≤ 256 KiB | PASS | 131584; schema 0.3 |
| F02 reader SELECTIVE_PASS preserved | N/A | STOP |
| E one-shot ladder (accuracy floor) | held, but package FAIL | 0.984 / 0.972; intervention fail |
| Deterministic first-empty reproduces E | FAIL | n=32 targeted slot donor |
| Deterministic 0.9995 Cpsi reproduces revision | N/A | STOP |
| S readout/donor qualification | N/A | STOP |
| Integrated fresh-process `{E,S}` restore | N/A | STOP |
| Hidden carrier | PASS | `PASS_declared_only` |
| Native 4096-d trajectory memory | PASS | absent |
| Backbone unchanged | PASS | `52646e40…` |
| Historical 0.6B branch untouched | PASS | `0f3465ae…` |
| Historical 8B feasibility untouched | PASS | `6a4dd9ab…` |
| Learned-router utility | NOT EARNED | E01 pin; not restored |
| Learned Cpsi parameter utility | NOT EARNED | C01 pin; not used |
| S-conditioned E addressing | N/A | context gate OFF |
| Governance / NULL choice | N/A | not trained |
| MemoryTrap suppression | N/A | not trained; not claimed |
| History-conditioned acquisition | N/A | not in scope |

## Failure localization / autopsy
- Deterministic `FirstEmptyRouter` **did** select the lowest-index empty slot on every registered E write on holdout 68000.
- One-shot load 1/2/4/8/16/32 and the registered interference variants met the 0.75 weighted floors.
- Slot surgery at n=8 passed, including `targeted_correct_slot_donor`.
- Slot surgery at n=32 failed `targeted_correct_slot_donor` (`ok=0`). Sibling n=32 interventions (wrong-valid whole-E donor, sham, erase-others, untouched-slot identity) passed. n=32 plain retrieval was 31/32.
- The failing test substitutes the cosine-selected slot for probe 0 with a permuted-value donor and requires the probe-0 prediction to change while an unrelated occupied slot holds. That locality/surgery requirement did not hold on the full 32-slot bank under first-empty routing on this new holdout.
- This is **not** reinterpreted as a PASS of first-empty because E01 historically tied the learned router and the first-empty comparator on a different fixture. The M01 rule is: if deterministic routing fails to reproduce earned E behavior on the **new** integration holdout, classify B and return for review.
- The learned `IndependentScoreTopKRouter` was **not** restored. The 0.9995 Cpsi threshold was **not** tuned. Later rungs were **not** run to hunt a PASS.
- Classes C–F were not entered. Class A was not entered. No other class was invented after scores.
- Primary: **8B_SUBSTRATE_MINIMALIZATION_ROUTER_REGRESSION**

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Failed-run spend |
|---|---:|---:|---:|---:|---:|
| local / NVIDIA GeForce RTX 4090 | 0.151393 | not estimated | pending_user_observed_billing | 16397330944 | 0.151393 |

- Wall time: 545.014 s
- last_user_observed_cumulative_rental_usd = **42.34**
- subsequent_charged_usd_status = **pending_user_observed_billing**
- Do **not** read this as “cumulative rental remains $42.34” as though later GPU work was free.
- Hard ceiling: $200.00. Remaining authorization vs last observed rental: $157.66 (authorization remainder; not a statement that no later charges exist)
- OpenRouter: not used
- Charged USD: **not estimated**
- Prior `$8.12` reconciliation: already recorded; **not added again**
- new_accounting_reconciliation: false
- Peak VRAM ≈ 15.27 GiB (`16397330944` bytes)

## Artifact manifest
| Artifact | Bytes | SHA-256 | Git tracked? |
|---|---:|---|---|
| registration.json | 6642 | 1b017a23fbe1aa80adeab0411796927938a3d356bf46b05a1482050a9736c2e1 | yes |
| decision_record_pin.json | 452 | 279d78533bfeff01376a70f3de48fe681e266baf1f54eb0ede03460fe19af6b6 | yes |
| backbone_manifest.json | 2124 | 861f26d79eea39e6ae0d187802821eeab65a3a0248be021d6aa95bf150f4105a | yes |
| reader_manifest.json | 996 | 77087474196df1637131c43787862612eb03d196cdd4f9527c21ceea8a04b000 | yes |
| minimal_router_regression.csv | 1457 | 80cab7488443b277a1436ceec8eab65243daa34f355b2b3ddaa82620b7c1c948 | yes |
| deterministic_cpsi_regression.csv | 0 | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 | yes (empty; STOP) |
| integration_holdout_manifest.json | 3042 | 752c548be89322ec13dd6c61ff8a98de1fe4fa2c3b67f46fedd226b4e4643ee7 | yes |
| integrated_capability_regression.json | 396 | c67bd76118c611512a808b2fc14976f578d1f68bb1c4cad5d6b4b5075f04692f | yes |
| s_regression.json | 19 | 82ef1293456dd738df5b85ddf3dba448954c8dbe178dbec032a8b04a45dddecf | yes (`{"ran": false}`) |
| compact_schema_manifest.json | 644 | 67215e8aaea5345056867573ed6f43325884c5cea8f69d13c1c2093fb497b58a | yes |
| state_census.json | 1819 | ccf290a9b5f063c04a40f78d993f46a31beccc1bd03e8fb06def7119e6e2fa73 | yes |
| restore_replay.json | 19 | 82ef1293456dd738df5b85ddf3dba448954c8dbe178dbec032a8b04a45dddecf | yes (`{"ran": false}`) |
| hidden_carrier_audit.json | 302 | a306398805dc12aebb87b11ed42f1b619511fbb72e3dda545f28623d33ef720d | yes |
| always_use_failure_canary.csv | 0 | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 | yes (empty; STOP) |
| serving_semantics_status.json | 1250 | 1cd4d4fac7eba402d52b9916e524882a98ef312837221217e6bf4a02a19420c1 | yes |
| substrate_freeze_manifest.json | 3455 | b64684fa5091f966ac3e5380a5e1921388737053cab7d23c10f0c01085def2dc | yes (attempted pin; not authorized) |
| resource_snapshot.json | 585 | 970ed8bc49237410575321ebf502556548449c2af44163bd9fd0f422be927b4e | yes |
| scientific_classification.json | 1630 | bd1940d24b350b37a1863fda342ae47b9d81edf4f00ca4c09993fbf5d83c094b | yes |
| next_stage_readiness.json | 774 | b4efbe6fc0c1d77abd76a9d4bfb626e5ae66e577bb34961f379b33854a5dccb9 | yes |
| summary.json | 588 | b77d976e5da80e459a14d03ca7b88b94fcc94be2c356e5fe05427484d1e69f72 | yes |
| manifest.json | 5596 | eef0c6dfd506041583f7bb0b0aa7faab824c9f56a38226b6bea56e2c0f0c2895 | yes |
| .gitignore | 46 | d4319144afa79d535fe04558c7fc437f813005222889fb2f61b91ec5e78df7d4 | yes |

## Deviations / decisions
- Schema 0.3 is installed on `resa-full/g01-qwen3-8b-v1` only. Canonical 0.6B schema remains 0.2. Feasibility branch not rewritten. `E.context_signature` not installed.
- Historical E01 showed learned IndependentScoreTopKRouter and deterministic first-empty **tied** on the E01 fixture. That historical tie is **not** reinterpreted as M01 PASS. M01 requires first-empty to reproduce earned E behavior, including targeted slot surgery, on the **new** 68000 holdout. It did not.
- STOP after class B: Cpsi, reader, S, restore, and always-use canary were not run. Empty CSVs are evidence of the STOP, not missing files.
- Learned router was not restored. Cpsi 0.9995 was not tuned.
- Decision-record ID: `DR-2026-09-01-RESA-FULL-011` (collision-free). The record is prospective and PASS-conditional. Because M01 is class B, clause 3 (“the G01 governance repair may move … to this Qwen3-8B engineering substrate”) is **not** authorized by this package.
- RESA v0.1.6 document not amended.
- Serving semantics remain unresolved and are not a primary class.

## Gate decision
- Work-package acceptance: **FAIL**
- Primary: **8B_SUBSTRATE_MINIMALIZATION_ROUTER_REGRESSION**
- The qualified 8B capabilities were **not** consolidated into an authorized minimal G01 substrate. Deterministic first-empty routing failed the n=32 targeted slot-donor intervention on the new integration holdout.
- What this does **not** mean / does **not** authorize:
  - Silent restoration of the learned router
  - Retuning of the 0.9995 Cpsi threshold
  - Governance / FEVG training
  - MemoryTrap training or MemoryTrap reproduction claims
  - 61000 / 63000 / F12
  - Canonical POM confirmation
  - History-conditioned-acquisition claims
  - F / learned F07 / P_sep
  - S→E context gating
  - Adoption of this branch as the prospective G01 8B governance-engineering base

After B, **STOP** and return for review.

## Next-step readiness
- Ready for next work package: **no**
- `authorizes_prospective_g01_8b_governance_package`: false
- `governance_training_authorized`: false
- Authorized next work package in this run: none
- External review should consider the n=32 full-bank targeted-slot-donor failure under `FirstEmptyRouter` on holdout 68000 before any further minimalization or learned-router decision. This run does not make that decision.
- Blocking items remaining for canonical G01:
  1. `8B_SUBSTRATE_MINIMALIZATION_ROUTER_REGRESSION` (this package)
  2. `CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP` on live 0.6B G01
  3. `LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED`
- **DO NOT TRAIN GOVERNANCE. DO NOT TRAIN FEVG. DO NOT OPEN PROMOTED DATA. DO NOT IMPLEMENT F12. DO NOT SILENTLY RESTORE THE LEARNED ROUTER AND CALL THIS PACKAGE PASS.**

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "G01-D01F3-M01",
  "status": "FAIL",
  "primary": "8B_SUBSTRATE_MINIMALIZATION_ROUTER_REGRESSION",
  "starting_commit": "6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0",
  "implementation_or_evidence_commit": "3ca720e26e579a55b2b81b08d0ab8a1479c83a6a",
  "s01_evidence_commit": "5f5c6ed6b451ec2d9c5055669c4ad100b55c498f",
  "s01_report_commit": "6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0",
  "s01_primary": "8B_S_CONTEXT_ACCESS_PORTABILITY_PASS",
  "c01_evidence_commit": "999d99c495366d49bda96d391e70f7b5995b5d29",
  "c01_report_commit": "a90ad5360a88237c9ea4b2499cd5c04c3a8e559f",
  "c01_primary": "8B_CPSI_REVISION_PORTABILITY_PASS",
  "e01_evidence_commit": "e56fb375dabcc73e628c05bec3f10e634d9db9f1",
  "e01_report_commit": "ae03b5636af3f48291b9b108d15ae8f979f3a3ac",
  "e01_primary": "8B_E_WRITER_PORTABILITY_PASS",
  "r01_evidence_commit": "8f446a3f3e9739f9e0f70b7b18bfe1298b16ac90",
  "r01_report_commit": "0232772ae1147b0b34c0e63a9af70d31fcae82eb",
  "r01_primary": "8B_READER_SELECTIVE_PASS_ALT_B",
  "d01f2_evidence_commit": "edd1cb6719e91a9ac437afc1ebbe9822c3e66090",
  "d01f2_report_commit": "d54774ef51f9dc18c3aaf9ff33942d72351b71d7",
  "d01f2_d01_evidence_commit": "5d0311d32e8482ceee369294347e919325048144",
  "d01f2_d01_report_commit": "40694f7b3b383541dbd0fea5ed9cb95648097cb4",
  "adoption_branch": "resa-full/g01-qwen3-8b-v1",
  "feasibility_branch": "resa-full/g01-qwen3-8b-feasibility",
  "feasibility_head": "6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0",
  "canonical_g01_head": "0f3465ae34911bbc263edfdaf66df9e59ff9306d",
  "decision_record_id": "DR-2026-09-01-RESA-FULL-011",
  "working_tree_clean": true,
  "holdout_namespace": "resa-full-g01-d01f3-m01-engineering-holdout-v0.1",
  "governing_seed_offset": 68000,
  "schema_version": "0.3",
  "compact_state_bytes": 131584,
  "hard_ceiling_bytes": 262144,
  "native_4096_present": false,
  "hidden_carrier_scan": "PASS_declared_only",
  "e_plain_accuracy": 0.9841269841269841,
  "e_variant_accuracy": 0.9722222222222222,
  "router_ok": false,
  "n32_targeted_correct_slot_donor_ok": 0,
  "n8_targeted_correct_slot_donor_ok": 1,
  "first_empty_routing_on_all_e_rows": true,
  "cpsi_ran": false,
  "reader_canary": "not_run",
  "s_ran": false,
  "restore_ok": null,
  "learned_cpsi_parameter_utility": "NOT_EARNED",
  "learned_router_utility": "NOT_EARNED",
  "learned_router_silently_restored": false,
  "cpsi_threshold_retuned": false,
  "serving_semantics": "LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED",
  "serving_semantics_is_secondary": true,
  "governance_training_authorized": false,
  "authorizes_prospective_g01_8b_governance_package": false,
  "authorizes_governance_fevg_training": false,
  "authorizes_s_to_e_context_gate": false,
  "authorizes_backbone_migration": false,
  "authorizes_f12": false,
  "authorizes_61000": false,
  "authorizes_63000": false,
  "trained_fevg": false,
  "trained_governance": false,
  "migrated": false,
  "opened_61000": false,
  "f12_implemented": false,
  "enable_S": true,
  "enable_E": true,
  "enable_Cpsi": true,
  "enable_F": false,
  "enable_context_gate": false,
  "p_sep": false,
  "selected_router": "FirstEmptyRouter",
  "selected_cpsi": "DeterministicThresholdConsolidator",
  "match_min_cosine": 0.9995,
  "sealed_encode_value_scale": 50.0,
  "value_path": "ALT-B_svd_last_mlp_down_proj_tied",
  "key_path": "pca_unembed_tied_cosine_top1_v1",
  "historical_router_checkpoint_sha256": "e1972ba30e78e28121beef77f17fb3915b4f028e764e89c2252da4af0cb2674a",
  "historical_cpsi_checkpoint_sha256": "a2018bc51d8ade132b37511be89125d2d9c9c8a5347e7596a9a7c3d9259defec",
  "s_static_sha256": "aa4522120343086e5c35e92629082c55f5f880d4cd7ae84085fc02ebc5039e15",
  "alt_b_w_down_sha256": "325bc7f436589f01a883520f87cc1ec849198f3af8f2c6e91399dcf60393dc3a",
  "pca_w_down_sha256": "b0482fc3f86c068f94318fa55249aa50c0bb9b79b59078ab054bf5ddb730b342",
  "backbone_hash": "52646e400a41c71f9f52aecffaf7741eaa84a620f829039a00d807ef81bcdf7d",
  "tokenizer_revision": "b968826d9c46dd6066d109eabc6255188de91218",
  "transformers_version": "5.16.1",
  "torch_version": "2.13.0+cu130",
  "cuda_version": "13.0",
  "chat_template_fingerprint": "1415a407f4a10d92949d42515b2ad2a73f5f47f2cb4ac2138f30f6a174734fbc",
  "resource_delta": {
    "accelerator_hours": 0.1513926862573458,
    "wall_time_s": 545.0136705264449,
    "failed_run_compute_hours": 0.1513926862573458,
    "charged_usd_status": "pending_user_observed_billing",
    "charged_usd_not_estimated": true,
    "last_user_observed_cumulative_rental_usd": 42.34,
    "subsequent_charged_usd_status": "pending_user_observed_billing",
    "prior_8_12_reconciliation_already_recorded": true,
    "remaining_to_hard_stop_usd": 157.66,
    "peak_vram_bytes": 16397330944,
    "gpu_name": "NVIDIA GeForce RTX 4090"
  },
  "ready_for_next_work_package": false,
  "train_governance_in_this_run": false,
  "return_for_review": true
}
```
