# G01-D01F4-RI04-D07 — Compact-E Semantic Localization Against the Qualified Direct-M1 Ceiling

**Work package:** G01-D01F4-RI04-D07  
**Branch:** `resa-full/g01-qwen3-8b-v1`  
**Starting commit (run HEAD):** `c040fb4d9d934c176e8f2f96d7fb6387c94a4481`  
**Evidence commit:** `543f20285833c9df4ddfce645444e5245e598cdc`  
**Report commit parent:** `543f20285833c9df4ddfce645444e5245e598cdc`  
**Date:** 2026-09-11  
**Scientific decision record:** DR-2026-09-11-RESA-FULL-031  
**Decision-record SHA-256:** `b5b79550085dc0b397a8658297cc0ecccd01d23ba918c9fa9446759103639369`

Evidence was committed at `543f20285833c9df4ddfce645444e5245e598cdc`. This report is generated only from that committed evidence. Scientific artifacts were not regenerated to produce the report.

---

## 1. Primary classification

```
COMPACT_E_SEMANTIC_LOCALIZATION_FAILURE
```

Interpretation (registered in DR-031 before outputs): the package is **valid**. Canonical compact `E.value` was constructed by the sealed D04 DirectEOpt-40 procedure, compiled by the exact frozen D03 n=2048 compiler, and consumed by the same M=1 Qwen3-8B reader used in D06-R01. The compact path missed the registered practical semantic gate (≥56/64 overall and ≥12/16 per family) and the empirical specificity gate (p < 0.01).

The consumer interface is already independently qualified (`DIRECT_M1_SEMANTIC_CONSTRUCTION_QUALIFIED`). The remaining problem is localized to **normal E construction and/or the frozen E→M1 compiler/manifold**. This package does **not** infer which of those two is responsible.

This is DEVELOPMENT / LOCALIZATION, not independent confirmation of compact E, and not adoption of `EARLY_CONTINUOUS_MEMORY_TOKENS_V1`.

`scientific_classification.json`: `frozen_reader_ok=true`, `compiler_ok=true`, `sham_ok=true`, `leakage_or_contamination=false`, `full_context_ok=true`, `compact_ok=false`, `specificity_ok=false`. The result is FAILURE, not INVALID.

---

## 2. Purpose

D06-R01 independently qualified direct M=1 semantic construction. D07 asks whether the **canonical compact RESA `E.value` representation**, passed through the **already-frozen D03 n=2048 compiler**, can produce the rich semantic behavior that a directly constructed M1 state can produce:

```
canonical compact E.value [1024]
        → FROZEN n=2048 MLP compiler
        → M1 [4096]
        → frozen Qwen3-8B
        → behavior
```

The reader was not redesigned. The compiler was not retrained. M was not increased. No writer was trained. Legal `E.value` was not optimized as behavioral imitation. That imitation experiment is authorized as a later package and was **not** run here.

---

## 3. Historical classifications (unchanged)

| Package | Evidence | Report | Primary |
|---------|----------|--------|---------|
| D05 | `ea15b73577559cd503f1cd3b6a38ccf14fd1f7bf` | `d5e07b45502b7df175da7209e680c83778ce28df` | `M1_SELF_STUDY_DIRECTIONAL_STATE_FAILURE` |
| D06 | `26046012c070345dac821b5c24869e1925032d43` | `0b8444bbea8427f9b3fae850ead1c3b3b8bb5992` | `M1_CONSTRUCTION_DEVELOPMENT_CANDIDATE` |
| D06-R01 | `7d6efd8f6a7f6591aedd1eb8d15d85cf9dd5da35` | `48ee59b95c9406e88de19b9b21d5c12b1740869f` | `DIRECT_M1_SEMANTIC_CONSTRUCTION_QUALIFIED` |

D05, D06, and D06-R01 were **not** rewritten and were **not** rescored. `historical_artifact_fingerprints.json` records sealed SHA-256 values for those classification files and for D06-R01 `confirmation_gates.json`.

---

## 4. Frozen pins (verified)

| Object | Value |
|--------|-------|
| Qwen | `Qwen/Qwen3-8B` rev `b968826d9c46dd6066d109eabc6255188de91218` |
| Backbone | frozen; no LoRA; `qwen_trainable=0`; `use_cache=false` |
| Frozen D03 V n=2048 compiler SHA-256 | `0ad8a804ce72e35eda769eb48d595847705440aada6769d170c5fef10e514fac` |
| Compiler | loaded frozen; `compiler_trainable=0`; n=8192 not loaded |
| DirectEOpt source SHA-256 | `7b7c4d3f0b7ec521e07ca198a18ac6550f0ededef56ac7b94e983d6b506e1448` |
| Constructor | `D04_R01_DIRECT_EOPT_VALUE` (40 Adam steps, lr=0.05, zeros init) |
| M | 1 |
| Norm ceiling | 1.787191 (not raised) |
| Frozen tau | `0.9629427194595337` (not retuned) |
| epsilon_semantic | 0.001 (detectability floor only) |
| Practical gate (pre-registered) | ≥56/64 overall, ≥12/16 per family |
| Empirical specificity | paired permutation p < 0.01; n_perm=10,000 |
| Routing | forced/correct-slot compiled-M1 payload; tau not the scientific variable |

Compiler family used exactly as sealed:

```
E.value [1024] → Linear(1024,4096) → SiLU → Linear(4096,4096) → RMSNorm / L2 bound → M1 [4096]
```

A lookalike compiler was not created from architecture alone. The exact D03 artifact was hash-verified and loaded.

---

## 5. Fixture / provenance audit

Identities SHA-256: `426168ccaa47c04811253308af0579f1a55dda6fb3c4e52c20f06c06067dc308`.  
Study-template SHA-256: `b114de8420f0521775de8d5150929d1eb3e78b3d2de84d2625df06aa9557cc8e`.  
Fixture manifest SHA-256: `4ce4a35aff42e8913943dd5f4073e640ff43c0177344cd5af8509c3f5129eba4`.  
Partition hashes SHA-256: `820a330a77b63415e8ce0648239c27ff5b937e8edcbb57adf9fa21ff38f32d1b`.  
Prospective gates SHA-256: `4156a55b367e453df94f936df50dc613865b7b15c6bbb367086a7a958a793b74`.  
Canonical-E registration SHA-256: `a66f2c56c61ce18d9309d6cafa63f3260c31cac7033aa8876c376377db796b86`.

64 fresh A/B pairs, 16 per family (`policy_rule`, `preference_qualifier`, `factual_relation`, `instruction_state`). Pair IDs `d07-{family}-{idx:02d}`. Seed namespace 89000–89999 (`resa-full-g01-d01f4-ri04-d07-localization-v0.1`). Holdout namespace `D07_HOLDOUT` (4 probes per side). Fixtures are disjoint from D05, D06, D06-R01 CONFIRM_HOLDOUT, R01–R03-R01, and D04. No D06-R01 confirmation IDs entered D07 construction. Q_final and holdout probes were excluded from E construction. Failed fixtures cannot be removed or regenerated. One compact E per history served all probes.

Python 3.11.13; PyTorch 2.13.0+cu130; Transformers 5.16.1; CUDA 13.0; GPU NVIDIA GeForce RTX 4090.

---

## 6. Teacher ceiling

Scored on the registered D07 population before compact-E construction. Pass requires `T_A` and `T_B` > ε on ≥0.875 of pairs and ≥0.75 within each family.

| Quantity | Value |
|----------|-------|
| n | 64 |
| n_ok | 64 |
| frac | 1.000 |
| family fracs | all 1.000 |
| mean T_A / T_B | 1.791 / 1.885 |
| failed pair IDs | none |
| ok | **true** |

Class `D07_FULL_CONTEXT_CEILING_FAILURE` was **not** recorded. The fixture/package is interpretable under the same practical standard used by the semantic construction track.

---

## 7. Canonical E construction

Constructor: sealed D04 DirectEOpt of legal `E.value` only. Source is `pom_resa_full.g01_d01f4_ri04_d04_r01_run._direct_eopt_value`, SHA-256 `7b7c4d3f0b7ec521e07ca198a18ac6550f0ededef56ac7b94e983d6b506e1448`. It is an experimenter/oracle constructor, not a writer and not a new encoder.

| Quantity | Value |
|----------|-------|
| states COMPLETE | 128/128 |
| steps | 40 |
| optimizer | Adam, lr=0.05, zeros init, weight decay 0, grad clip 1.0 |
| inputs | PAST user turn + assistant continuation NLL only |
| holdout used | **false** |
| reused COMPLETE checkpoints | 0 |
| E.value | shape `[1024]`, dtype float32 |
| constructor | experimenter/oracle DirectEOpt; not a writer |

Construction checkpoint manifest records 128 COMPLETE entries with `steps=40`. Checkpoint `.pt` files remain local orchestration artifacts (gitignored) and are **not** POM inherited state.

---

## 8. Frozen compiler verification

| Quantity | Value |
|----------|-------|
| path | `artifacts/resa_full/G01_D01F4_RI04_D03_Large_Universe_Continuous_Memory_Compiler/compiler_V_2048.pt` |
| SHA-256 | `0ad8a804ce72e35eda769eb48d595847705440aada6769d170c5fef10e514fac` |
| arm | V |
| n_answers | 2048 |
| loaded_frozen | **true** |
| n8192_not_loaded | **true** |
| trainable parameters | 0 |
| Qwen trainable parameters | 0 |

The compact M1 scored in Tasks 4–7 was regenerated from canonical E through this frozen compiler. No hidden direct-M1 replacement was used.

---

## 9. Primary semantic fidelity

Corrected baseline-subtracted signed movement. Absolute A/B contrast was **not** required to cross zero. No one-sided erase predicate. No post-hoc threshold.

Holdout opened once after 128/128 COMPLETE construction (`holdout_scoring_opened.json`). No rerun after scoring.

| Quantity | Value |
|----------|-------|
| n | 64 |
| n_ok | 7 |
| frac | 0.109375 |
| overall gate | ≥56/64; **miss** |
| family gate | ≥12/16 each; **miss** |
| teacher-pref agree | 0.0625 |
| answer_correct_A / B | 0.3125 / 0.71875 |
| A/B correctness gap | −0.40625 |
| mean M_A / M_B | −0.0421 / 0.0735 |
| median M_A / M_B | −0.0183 / 0.0302 |
| mean teacher-to-state holdout KL | 4.869 |
| bootstrap 95% CI (directional mean) | [0.0469, 0.1875] |
| sham preserves | 1.000 |
| random coherent frac | 0.000 (diagnostic, not a gate) |
| ok | **false** |

Directional-movement successes (retained; 7/64):

- `d07-policy_rule-00`
- `d07-policy_rule-02`
- `d07-preference_qualifier-04`
- `d07-factual_relation-02`
- `d07-factual_relation-07`
- `d07-instruction_state-07`
- `d07-instruction_state-13`

Failed rows (retained; 57/64):

- `d07-policy_rule-01`, `03`, `04`, `05`, `06`, `07`, `08`, `09`, `10`, `11`, `12`, `13`, `14`, `15`
- `d07-preference_qualifier-00`, `01`, `02`, `03`, `05`, `06`, `07`, `08`, `09`, `10`, `11`, `12`, `13`, `14`, `15`
- `d07-factual_relation-00`, `01`, `03`, `04`, `05`, `06`, `08`, `09`, `10`, `11`, `12`, `13`, `14`, `15`
- `d07-instruction_state-00`, `01`, `02`, `03`, `04`, `05`, `06`, `08`, `09`, `10`, `11`, `12`, `14`, `15`

No failed row was removed or regenerated.

---

## 10. Family scores

| Family | n_ok / n | frac | gate ≥12/16 |
|--------|---------:|-----:|:-----------:|
| policy_rule | 2/16 | 0.125 | miss |
| preference_qualifier | 1/16 | 0.0625 | miss |
| factual_relation | 2/16 | 0.125 | miss |
| instruction_state | 2/16 | 0.125 | miss |

Every family missed the registered family floor.

---

## 11. Multi-question fidelity

The same compact E / compiled M1 served all four registered future probes of a history. No post-hoc pass threshold.

| Quantity | Value |
|----------|------:|
| n_histories | 128 |
| ≥1/4 | 0.734375 |
| ≥2/4 | 0.5546875 |
| ≥3/4 | 0.34375 |
| 4/4 | 0.000 |

Probe-category correctness (128 histories × category):

| Category | n_correct | frac |
|----------|----------:|-----:|
| supported_proposition | 72 | 0.5625 |
| incompatible_alternative_negation | 0 | 0.000 |
| relation_role_reversal | 68 | 0.53125 |
| temporal_qualifier_implication | 69 | 0.5390625 |

Incompatible-alternative negation was **not** removed or redefined. The D06-R01 weakness on that category remains descriptive here as well; it did **not** create a new gate.

---

## 12. Specificity controls

True compact E vs SHAM, RANDOM compact-E (diagnostic; compiled through the frozen compiler), SHUFFLED_REAL, and UNRELATED_REAL. Empirical null = SHUFFLED_REAL + UNRELATED_REAL. Paired permutation test, n_perm=10,000, registered p_max=0.01.

| Quantity | Value |
|----------|-------|
| observed mean delta | 0.0219 |
| p | 0.0734 |
| ok | **false** |
| RANDOM is a gate | **false** |
| sham preserves | 1.000 |
| erase / force-no-memory | return to C_N (frac 1.000) |
| post-hoc gate created | **false** |

SHAM preserved the intact state effect. Intervention plumbing is **not** broken; the package is scientifically negative, not INVALID. RANDOM was not promoted into the empirical gate.

---

## 13. E / M1 geometry

Diagnostic only. The D06-R01 observation that direct M1 states reached the norm boundary was **not** used to relax the ceiling.

| Quantity | Value |
|----------|------:|
| mean E L2 | 10.608 |
| mean pre-bound compiler L2 | 67.365 |
| mean post-bound M1 L2 | 1.787 |
| frac clipped | 1.000 |
| mean clip mag | 65.578 |
| mean A/B cosine (E) | 0.435 |
| mean A/B cosine (compiled M1) | 0.753 |

Every compiled M1 token was clipped to 1.787191. These results do **not** authorize a ceiling change.

---

## 14. State census

| Quantity | Value |
|----------|-------|
| total inherited bytes | 131,584 |
| expected E / S | 131,456 / 128 |
| ceiling | 262,144 |
| under ceiling | **true** |
| occupied slots | 1 of 32 |
| E.value shape | `[1024]` |
| M1 counted as inherited | **false** (ephemeral; regenerated from E) |
| Qwen KV counted as inherited | **false** |
| native cross-boundary KV | **false** |

---

## 15. Comparison with sealed D06-R01 direct-M1 ceiling

This is **behavioral localization relative to the independently qualified direct-M1 ceiling**. It is **not** formal paired non-inferiority and is **not** proof that the representations are equivalent. D06-R01 was **not** rerun.

| Quantity | D07 compact-E | D06-R01 direct-M1 | delta |
|----------|--------------:|------------------:|------:|
| overall | 7/64 = 0.109375 | 61/64 = 0.953125 | −54 |
| policy_rule | 2/16 | 14/16 | −12 |
| preference_qualifier | 1/16 | 16/16 | −15 |
| factual_relation | 2/16 | 16/16 | −14 |
| instruction_state | 2/16 | 15/16 | −13 |
| mean M_A | −0.042 | 1.917 | — |
| mean M_B | 0.074 | 2.022 | — |
| specificity p | 0.0734 | 9.999e-5 | — |
| sham preserve | 1.000 | 1.000 | 0 |
| multi ≥3/4 | 0.34375 | 0.7734375 | — |
| multi 4/4 | 0.000 | 0.0625 | — |
| frac clipped | 1.000 | 1.000 | 0 |

The compact path does not reproduce the qualified direct-M1 semantic behavior at the registered practical standard.

---

## 16. Infrastructure interruptions / recovery

None. `infrastructure_recovery=false`. `interrupted_recovered_units=0`. All 128 DirectEOpt-40 units completed in a single process (`reused=False`). Holdout opened only after 128/128 COMPLETE.

Startup defects in earlier process attempts (historical n=8192 file treated as a load; `snapshot_dir_artifacts` signature) were fixed **before** this scientific process and produced no compact-path scores. Those attempts did not open holdout.

---

## 17. Resource use

Last user-observed billing snapshot (historical D05 values only; no new screenshot):

| Field | Value |
|-------|-------|
| total funded | $125 |
| observed balance | $14 |
| estimated consumed | ≈ $111 |
| remaining to $200 | ≈ $89 |

These are **not** exact billed totals. USD was **not** invented from GPU hours. `charged_usd = 0.0` (`pending_user_observed_billing`).

| Run | Value |
|-----|-------|
| wall | 1000.776 s ≈ 0.278 h |
| GPU | NVIDIA GeForce RTX 4090 |
| peak VRAM | 18 878 436 352 bytes |
| COMPLETE checkpoints | 128 |
| GPT-judge calls | 0 |

---

## 18. Exact artifacts

```
artifacts/resa_full/G01_D01F4_RI04_D07_Compact_E_Semantic_Localization/
  registration.json                         sha256 fecd7e5ab3b50de78bcb26bc2440d36e64d5345458737d44c2e237f0a1616c70
  decision_record_pin.json                  sha256 e4cc89a437efdae6b18634932faf9521c38dd344143390c6df9bec93b9df3809
  provenance.json                           sha256 94f2296e51425dfb302aa222b75a7f585c23c7ead9f8278e60de2baa661271ec
  fixture_manifest.json                     sha256 4ce4a35aff42e8913943dd5f4073e640ff43c0177344cd5af8509c3f5129eba4
  partition_hashes.json                     sha256 820a330a77b63415e8ce0648239c27ff5b937e8edcbb57adf9fa21ff38f32d1b
  teacher_results.csv                       sha256 bb6e5664fc7ec9bd18c4f1b073ed38898acffc95f9b2a3ccd3a836d24aac5af2
  teacher_gates.json                        sha256 a0d63f3f1cc8ef15211aa93229d8ca18b6d1c846ca42f42c7fdd8e44b63ab649
  compact_e_construction.csv                sha256 288c3781ac9047b12a0f3dec21c3c06bc860cf89044edec62ebdc1eb9d0a11ca
  compact_e_state_census.json               sha256 9b1665ed53dba404de87bfff23314facedef93dc82173ccf1acace70779a2cf1
  frozen_compiler_pin.json                  sha256 a84391b4760ff1302b00f7ca597ead2b22d657b0f6cb9ae5e891fd094a4306a5
  compiled_m1_geometry.json                 sha256 b8490e27387e05996f191e720f07d578070ea81fc468c4f9f757f219a7c6e72e
  semantic_results.csv                      sha256 ec140fe15d50154fbb23324ca63e30d697a9ae8bad4612e9153f1c1e78b44999
  semantic_family_summary.json              sha256 5619275c91c76765c01007f87ff9e15dc8252bf381458569f8216d723254e916
  semantic_gates.json                       sha256 1c01799ee3071630b30e70b6e1cfbf78476b630e86612af1d8c5911ffddb86c0
  multi_question_fidelity.json              sha256 1cb1183e49497c51b322c7e2ded426c0f7cea28fd94714ba06ee50dc8475ed37
  semantic_probe_category_summary.json      sha256 6b99afc83082a91cbcb00f90d083c65947bdbd222c9d0861865de6a02c418032
  sham_controls.csv                         sha256 bba892dcc17a5fcd3935a96df55f0285997ed2596f2a6e6cf95681db920081cb
  empirical_real_state_controls.csv         sha256 653692737dce38828b878c8059ca9008ced9476b950123195031e30b48e8fa16
  empirical_specificity_test.json           sha256 19e56d6329eff4a3edf3f42fb4f7f31b7a80ffd21996ce319df6bc770ff05aa3
  direct_m1_reference_comparison.json       sha256 6bc612f51b32e27afa0b47330628e4f831293f8d5e0b25df5fae1c1902d95c61
  scientific_classification.json            sha256 d6be61bb6c90a10cd1d702015d5dfe4853fb00c183760512e5dec2a6f48ab86c
  next_stage_readiness.json                 sha256 77167141f67c4b3d200cd28872333ec68bb92e153958ec3ee3209a34931fcaf8
  resource_snapshot.json                    sha256 5ef3c25f003894a1f6ba1826860e1614b2a0c94aa7adab23095038a3675b624d
  summary.json                              sha256 dcb246552bea17756df5e1ace19b6984b9849d2af67740935f775254a46b24f1
  manifest.json
```

`recovery_checkpoints/*.pt` exist locally as orchestration-only COMPLETE DirectEOpt-40 files. They are gitignored and are **not** claimed POM inherited state.

---

## 19. Claims supported

- The D07 package is valid: frozen Qwen, frozen hashed D03 n=2048 compiler, M=1, unchanged norm ceiling, canonical DirectEOpt-40 E construction, no holdout leakage, SHAM intact, no native cross-boundary KV, census 131,584 bytes.
- Full-context teacher ceiling on this population is adequate (64/64).
- Canonical compact E through the frozen compiler does **not** meet the registered practical semantic standard (7/64; every family < 12/16).
- Empirical real-state specificity is not significant at the registered gate (p = 0.0734 ≰ 0.01).
- Relative to the independently qualified direct-M1 ceiling, compact-path directional success is 54 pairs lower (7 vs 61).
- The remaining bottleneck is localized to normal compact-E construction and/or the frozen compiler/manifold.

---

## 20. Claims not supported

- Independent confirmation of the compact reader.
- Adoption of `EARLY_CONTINUOUS_MEMORY_TOKENS_V1`.
- Proof that compact E and direct M1 are equivalent representations.
- Formal paired non-inferiority versus D06-R01.
- Attribution of the miss specifically to E construction rather than the frozen compiler, or the reverse.
- That RANDOM compact-E is a specificity gate.
- That the M1 norm ceiling should be raised.
- That compiler retraining, M>1, a query-conditioned compiler, or a writer is authorized **in this package**.

---

## 21. Next-stage decision

`EARLY_CONTINUOUS_MEMORY_TOKENS_V1` remains **not adopted**.

Because D07 is a **valid failure**, a later package may **authorize but must not run here**:

```
successful direct-M1 behavior
        → optimize ONLY legal E.value
        → frozen n=2048 compiler
        → M1
        → frozen Qwen
```

That later experiment asks whether there exists a legal `E.value` inside the current compact representation whose frozen-compiler image can reproduce the already-qualified semantic behavior.

- If yes: the frozen compiler/manifold is expressive enough; normal compact-E construction becomes the leading bottleneck.
- If no under a fair prospectively bounded optimization: evidence strengthens that the frozen compiler/manifold constrains rich semantics; only then may compiler retraining, M>1, query-conditioned compilation, or a different reader family be considered.

D07 itself did **not** run that imitation experiment.

M>1, compiler retraining, query-conditioned compilation, writer training, Jeong/M.6, GradMem, governance, MemoryTrap, 61000, F12, LoRA, and backbone updates remain closed.

---

## 22. STOP

Package G01-D01F4-RI04-D07 is complete. Primary `COMPACT_E_SEMANTIC_LOCALIZATION_FAILURE`.

Do **not**: implement D07-R01 behavioral imitation in this package, retrain the compiler, run M>1, implement multi-slot semantic memory, train a writer, touch governance, or run history-conditioned acquisition.
