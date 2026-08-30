# P-F05 external-review correction 001

Status: applied  
Date/time and timezone: 2026-08-29T20:58:58-05:00 (America/Chicago, CDT)  
Track: `resa-full/integrated-v0.1`  
Evidence class: governance/provenance (F05 scientific PASS unchanged)  
Work package: F05-C01 (post-F05 handoff correction; not P-F06)

This record does **not** overwrite sealed F05 scientific artifacts or conclusions.
It does **not** train R/governance, retrain S, change the qualified F05 S
architecture/φ/curriculum/thresholds/reader/E/Cpsi/router, rerun the full F05
experiment, or implement P-F06.

## Original F05 commits (unchanged)

These remain the valid historical F05 implementation and report. They were not
rewritten, amended, squashed, or replaced.

- Implementation/evidence: `ff9b24facbc9cfe8cf54740263da210c6d0ae112`
  (`feat(resa-full): add qualified context state`)
- Milestone report: `5eec5deaf6f8eab58beddacb9058593a03632b8d`
  (`docs(P-F05): record milestone report`)

The committed F05 milestone report at `docs/progress/resa_full/p_f05_report.md`
was not modified (SHA-256
`7e32fe752f1f446fd842d87a20cb6905e379702b96988ea247859ee3bbf031ad`).

## Correction implementation commit

- `784c669a1764b8c3a9f4fee36e014fc32f1ee973`
  (`fix(resa-full): seal qualified S carrier handoff`)

Starting commit for this correction: `5eec5deaf6f8eab58beddacb9058593a03632b8d`.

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

## Discovery

External review of the F05 handoff found one formal qualification gap, plus a
separate billing update:

1. The F05 report recorded `Fresh-process restore works: N/A` and `S serialized
   bytes: 0`. SQualification requires proof that the qualified S trajectory
   state itself can be serialized across a hard process boundary and retain its
   causal function. `F05_S_qualified_v1` stored static GDN2 weights only.
   Canonical `S.hidden` was never snapshotted.
2. User-observed RunPod spend through the F05 review point is **$5.79**
   cumulative (previously reconciled through F04 review at **$3.48**). The
   delta is **+$2.31**. Per-experiment billing was not invented.

F05 scientific PASS metrics are unchanged and were not recomputed:

- deployed S readout = 1.0
- valid S donor substitution = 1.0
- E hash unchanged under donor swap
- sham = 0.444
- empty-E readout = 1.0
- F03 regression = 1.0 at loads 1/4/8
- promoted φ = frozen input embeddings
- `enable_context_gate` remains false

## Exact semantic correction

### 1. Historical evidence preserved

Copied the committed pre-correction ledger to
`artifacts/resa_full/F05_external_review_correction_001/resource_ledger_pre_correction.json`
(SHA-256 `7dae0535f616e7ad7cb985f00f16ed4122b2f60f5d349619cd694fd2e7e576e2`,
11627 bytes). That hash matches the F05-committed ledger.

Unchanged (hashes verified after this correction):

| Artifact | SHA-256 |
|---|---|
| `artifacts/resa_full/F05/s_geometry.json` | `223171bfa02c482ef3ffe0f13cd5a77c1549528c6b9c2995a2841c69ea7e4c69` |
| `artifacts/resa_full/F05/s_readout.csv` | `636bda9064dda42be29931c1c29c683c462bd27328ac7b3956f08b4fc1322dd0` |
| `artifacts/resa_full/F05/s_donor_swap.csv` | `1cf756d8c11e6c27327b8edc41502ad63e7143a9daff46809e0b05a2904bb10d` |
| `artifacts/resa_full/F05/training_curves.json` | `0b4bd918c854ee0d153bfb0e155bde3ed2926c8c75861ea228fbb1a039ee19ac` |
| `artifacts/resa_full/F05/summary.json` | `43ef8b5d80fabc2583209631264b052760841bb37515451718606324d03b6743` |
| `artifacts/resa_full/F05/manifest.json` | `65180fc93030ce52e8f8a78781d5f654f3f2327335846bc6237399ea65f717db` |
| `artifacts/resa_full/F05/candidate_01_last_hidden_phi/summary.json` | `801253d83856a318ae9e624d5e8da788043522e4f5f304a7247d4de4d53952fb` |
| `configs/resa_full/phase_s.yaml` | `2eb2ce286ba58f7eff9014c5db017e0d589b3a9f77a9effb4e45e99ffe38485d` |
| `docs/progress/resa_full/p_f05_report.md` | `7e32fe752f1f446fd842d87a20cb6905e379702b96988ea247859ee3bbf031ad` |
| `artifacts/resa_full/checkpoints/F05_S_off_v1/metadata.json` | `bad0e52c5656c776cd93bb885ff7dd241d3c85e76f6ec091448b51a275ef3407` |
| `artifacts/resa_full/checkpoints/F05_S_off_v1/canonical_state/state.json` | `e914846960245e44cdb5e4ea6142aa9b1543e53e528db8ae1a4b433e221bb9d6` |
| `artifacts/resa_full/checkpoints/F05_S_off_v1/canonical_state/tensors.safetensors` | `d9252813ce6d8b0a875a378f3524d94c7b6a1a5591dc4f79312b19b70cca8296` |

F00–F04 evidence files were not modified. F05 PASS is unchanged. Scientific
CSVs were not regenerated.

### 2. Qualified-S persistence audit

Inspected `F05/s_gdn2.safetensors`, `F05_S_qualified_v1/`, `F05_S_off_v1/`,
and `F04_E_Cpsi_v1/`. Classification:

| Item | Class | Role |
|---|---|---|
| `S.hidden` | A | canonical trajectory state |
| E keys/values/occupancy/strength | A | canonical trajectory state (inherited F04/F03 reference) |
| GDN2 `delta.*` | B | static trained parameter |
| deployed S readout `rho`/`cls` | B | static trained parameter |
| `W_q` + `context_gate_scale` | B | frozen zeros; runtime identity only |
| F03 rematerialized router | B | static trained parameter |
| F04 Cpsi | B | static trained parameter |
| Qwen3-0.6B | C | frozen model parameter |
| `phase_s.yaml` / reader yaml | D | static configuration |
| S optimizer | E | not persisted |
| F05 CSVs/summary | F | research metadata |

Canonical S is **`S.hidden` only**: dim 32, float32, 128 logical bytes. GatedDeltaNet2
has no convolution/SSM buffer (`named_buffers() == []`). `ALLOWED_S_TENSORS =
("hidden",)`. The historical F05 census was complete; this correction adds
serialization, not a missing trajectory tensor.

### 3. `F05_E_Cpsi_S_v1` handoff checkpoint

Created `artifacts/resa_full/checkpoints/F05_E_Cpsi_S_v1/` with trajectory
state separate from static modules.

Canonical trajectory state:

- E = exact F04_E_Cpsi_v1 / F03_E_only_v1 reference tensors (content hashes
  unchanged). **Not** a claim that an F05 evaluation episode ended in this E.
- S = registered qualified `S_A` formed by the already trained F05 GDN2 with
  `torch.no_grad()` from holdout plain schema A (seed `1579243489`, history
  `[11000, 12003]`, probe `13000`). φ = frozen `decoder.embed`.

Static modules:

- `sparse_router.safetensors` SHA-256 `b4b3a7021e08c0be06cf0393315b6d36aa865c8b436d07d704e6a0c1b236f1e2`
- `cpsi.safetensors` SHA-256 `00a2330d2ecebb31126d0009fb96a8864deddaa68a3aacc7fed35ace4fb086ea`
- `s_gdn2.safetensors` SHA-256 `a73b1409dedcef42abb32ba457edd6290f63109ccf30b5b2a8fe5e7235812d07`
- `s_readout.safetensors` SHA-256 `38fe3f705cf2cb197bcb0d3cca087964a78b72cd4524844b835377aba9913456`
- `s_query_bias.safetensors` SHA-256 `a8f1031f611de484b8c8fc1f82d7a773e3fa58ca116cd2ee2802aa867f731614` (zeros)

Census after compose: E 262400 + S 128 = **262528** logical bytes;
**264402** serialized bytes (JSON 1498 + safetensors 262904). S logical 128 /
serialized 128.

Canonical hashes:

- combined E+S_A state: `3cd9df4fe558998871468283b486303bf5d26e2f2f5ae72b694e4b720ff80224`
- `S_A.hidden`: `a81ac3dceea874ac2413ddab9a1ae05d241949f11924af7aae51b1fa342e3adc`
- `S_B.hidden`: `f48bacc45647b899d0bf08f120ebe08d7b7e017b419e0146d8b2cdf70428907c`
- E tensor content hashes match F04 `state.json`

`enable_context_gate = false`. `s_may_condition_e` = permission only.

Recorded hashes:

| Item | SHA-256 |
|---|---|
| canonical E tensors file (`F04` reference / `F05_E_Cpsi_S_v1`) | `d9252813ce6d8b0a875a378f3524d94c7b6a1a5591dc4f79312b19b70cca8296` |
| `E.keys` | `a42c7154712f6cd0cffcec594c64b98b3443a23741ea6fe3673ff6f46b884a24` |
| `E.occupancy` | `68e30a33781e1e1b40b4303bd53cfbda2d441d632f613262b9817c1738844d25` |
| `E.strength` | `0698c8d67826faaa8a145130552f7512c5e0431421b8d9be8bf1d77fa3d8c2ce` |
| `E.values` | `ebe82595a760e18b2c87bfa4a04e990cb841262f7c3323afc7bb18cc59e0b166` |
| canonical `S_A.hidden` | `a81ac3dceea874ac2413ddab9a1ae05d241949f11924af7aae51b1fa342e3adc` |
| canonical `S_B.hidden` | `f48bacc45647b899d0bf08f120ebe08d7b7e017b419e0146d8b2cdf70428907c` |
| combined E+S_A state | `3cd9df4fe558998871468283b486303bf5d26e2f2f5ae72b694e4b720ff80224` |
| router static module | `b4b3a7021e08c0be06cf0393315b6d36aa865c8b436d07d704e6a0c1b236f1e2` |
| Cpsi static module | `00a2330d2ecebb31126d0009fb96a8864deddaa68a3aacc7fed35ace4fb086ea` |
| GDN2 static module | `a73b1409dedcef42abb32ba457edd6290f63109ccf30b5b2a8fe5e7235812d07` |
| deployed S readout | `38fe3f705cf2cb197bcb0d3cca087964a78b72cd4524844b835377aba9913456` |
| `configs/resa_full/phase_s.yaml` | `2eb2ce286ba58f7eff9014c5db017e0d589b3a9f77a9effb4e45e99ffe38485d` |
| `configs/resa_full/phase_c.yaml` | `f97fb92710e6d424611d396269ac7b2e7fd0b22bcc2d65f95ed708f45892903c` |
| `configs/resa_full/phase_e.yaml` | `56995ef4647ddc306a9a1986898e0ed5c60b457da19cb80c69987df3d9935a81` |
| frozen F02-R01 reader config | `5d267fd6042e4e070f4cc7511acf026b770540dae42608420dca4ad052379fb3` |
| F04 checkpoint manifest | `8ab92f677cef50b04b739d232558a5fda2d042a34c0a1669424b80bdcf54c501` |
| F05 implementation commit | `ff9b24facbc9cfe8cf54740263da210c6d0ae112` |
| historical F05 report commit | `5eec5deaf6f8eab58beddacb9058593a03632b8d` |

Base model `Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca`. Reader `gated_residual` + `cosine_top1_v1`. S φ = frozen input embeddings / `decoder.embed`. Query-bias `s_query_bias.safetensors` SHA-256 `a8f1031f611de484b8c8fc1f82d7a773e3fa58ca116cd2ee2802aa867f731614` (frozen zeros; runtime identity only).

### 4. Hard fresh-process S restore

Parent PID `82280` formed `S_A`/`S_B` with frozen F05 modules, serialized them,
then destroyed the originating chassis/decoder.

Fresh worker PID `82534` received only pinned Qwen, static reader/E/router/Cpsi,
split GDN2/readout/query-bias, explicit probe token `13000`, canonical E, and
canonical `S_A`. No prior token history, KV cache, Python objects, or optimizer
state.

Verified:

- exact `S.hidden` tensor equality after restore (`s_tensor_equal: true`)
- canonical S hash equality (`a81ac3dc…`)
- combined state hash equality (`3cd9df4f…`)
- E tensor content-hash equality
- hidden-carrier scan `[]`
- `use_cache=False`
- deployed readout after restore equals the parent readout for A:
  predicted **0**, logits `(3.870485305786133, -4.378185272216797)` — bit-identical
  to sealed `s_readout.csv` row seed `1579243489`

A second CPU-only fresh process (PID `82774`) rehashed serialized `S_A` without
loading Qwen and matched `a81ac3dc…`.

### 5. Fresh-process donor causal test

Holding E, probe token `13000`, and all static modules fixed, the worker swapped
restored `S_A` for serialized `S_B` (seed `3128766371`, history `[11100, 12108]`).

| Quantity | Value |
|---|---|
| source S hash | `a81ac3dceea874ac2413ddab9a1ae05d241949f11924af7aae51b1fa342e3adc` |
| donor S hash | `f48bacc45647b899d0bf08f120ebe08d7b7e017b419e0146d8b2cdf70428907c` |
| E hash before | `bfe1ad52e868eef8c3adcabad3d74a847aedb076db465ebde863b45d813b9ffa` |
| E hash after | `bfe1ad52e868eef8c3adcabad3d74a847aedb076db465ebde863b45d813b9ffa` |
| readout before | predicted **0** |
| readout after valid S_B | predicted **1**, logits `(-3.730954885482788, 3.629833459854126)` |
| sham_vs_A seed 7 | predicted 0 (control; same logits as sealed F05 sham row) |
| sham_vs_B seed 11 | predicted 1 (control; same logits as sealed F05 sham row) |
| parent PID | 82280 |
| child PID | 82534 |

Valid donor substitution follows donor S after fresh-process restore. E is
unchanged. This is restore-equivalence verification, not a rerun of the 16-example
F05 battery.

### 6. Claim-scope correction

The historical F05 report labels `Contextual retrieval: PASS`. That label is
**too broad**. Supported after this correction:

- S is a compact recurrent/context state (`S.hidden`, 128 bytes)
- deployed S readout discriminates held-out schema/context
- valid S donor substitution causes the registered contextual endpoint to follow
  donor S while E and current input remain fixed
- that effect survives fresh-process serialization/restore
- S can be formed independently of occupied E

**Not yet established:**

- S-conditioned E addressing, allocation, or retrieval
- learned context-gate utility
- general semantic world-state representation
- high-dimensional rich context representation
- contextual episodic retrieval by Qwen through E

`enable_context_gate = false`. `s_may_condition_e` is permission only. F05 did
not implement S→E retrieval routing.

Correct capability label: **contextual state discrimination + donor-sensitive
causal use**, not context-conditioned episodic retrieval.

### 7. Geometry interpretation

Preserved from sealed `s_geometry.json`: `S_GEOMETRY_WARNING` true; effective
rank **1.020**. This is not a fail. The two-schema task admits an approximately
bipolar one-dimensional solution. This does **not** demonstrate that 128 bytes
will suffice for rich/naturalistic contextual state. S was not enlarged.

### 8. F05 S-off checkpoint

`artifacts/resa_full/checkpoints/F05_S_off_v1/` is unchanged and remains the
S-off comparator for later ablation. Canonical E tensors SHA-256 still
`d9252813ce6d8b0a875a378f3524d94c7b6a1a5591dc4f79312b19b70cca8296`.

### 9. RunPod resource accounting

Added one `accounting_reconciliation` entry (`accelerator_hours=0`,
`charged_usd=2.31`, `entry_kind=accounting_reconciliation`) recording
user-observed RunPod spend through F05 review = **$5.79** cumulative
(prior $3.48 + $2.31). That $2.31 may include F05 candidate 01, F05 candidate
02, tests, model/environment use, idle allocation, prior handoff verification,
and review/setup time. It is **not** apportioned across individual experiments.

Scientific accelerator-active hours already recorded were preserved through
the reconciliation (0.215763 h). The subsequent restore-verification scientific
entry added 0.018213 h with `charged_usd=0` and
`charged_usd_status=pending_user_observed_billing`. Cumulative rental remains
**$5.79**.

Stage C cumulative rental review ceiling **$100** remains authorized
(`stage_c_authorized=true`, `review_ceiling_usd=100.0`,
`remaining_to_review_usd=94.21`). `$200` hard stop unchanged
(`remaining_to_hard_stop_usd=194.21`). `review_authorized` remains false.

## Tests

Added:

- `test_canonical_s_roundtrip`
- `test_canonical_s_is_hidden_only` (complete S census; `S.hidden` only)
- `test_static_gdn2_readout_not_in_canonical_state`
- `test_fresh_process_s_hash_equality`
- restore worker `hidden_carriers: []` (no hidden S runtime carrier required)
- `test_e_hash_unchanged_under_restored_s_donor`
- `test_context_gate_remains_disabled`
- `test_historical_f05_artifacts_unchanged`
- `test_f05_reconciliation_adds_zero_hours_and_usd_5_79` — +$2.31 adds zero
  accelerator hours; cumulative $5.79; Stage C $100 readable;
  `review_authorized` stays false; $200 hard stop still enforced
- `test_phase_s_yaml_hash_still_sealed`
- `test_f05_s_off_checkpoint_unchanged`

## Commands executed

| Command | Exit code | Result |
|---|---:|---|
| `uv run ruff check .` | 0 | All checks passed |
| `uv run ruff format --check .` | 0 | 158 files already formatted |
| `uv run mypy src` | 0 | Success: 84 source files |
| `uv run pytest -q` | 0 | 163 passed |
| `python -m json.tool artifacts/resa_full/resource_ledger.json >/dev/null` | 0 | valid JSON |
| `uv run python -m pom_resa_full correct-f05-handoff` | 0 | `status=APPLIED`; restore_ok true |

## Gate decision

- F05 work-package acceptance: **PASS (unchanged)**
- This correction: **applied**
- Fresh-process S serialize/restore: **PASS**
- Fresh-process donor-sensitive causal use: **PASS**
- Ready for P-F06: yes, using `artifacts/resa_full/checkpoints/F05_E_Cpsi_S_v1/`
  with Cpsi ON, S qualified and serializable, context gate OFF, Stage C $100
  envelope authorized, and $200 hard stop intact
- **Do not implement P-F06 in this run.**

## Paste-ready verification JSON
```json
{
  "work_package": "F05-C01",
  "status": "APPLIED",
  "f05_pass_unchanged": true,
  "historical_f05_implementation_commit": "ff9b24facbc9cfe8cf54740263da210c6d0ae112",
  "historical_f05_report_commit": "5eec5deaf6f8eab58beddacb9058593a03632b8d",
  "correction_implementation_commit": "784c669a1764b8c3a9f4fee36e014fc32f1ee973",
  "canonical_s": "S.hidden",
  "s_dim": 32,
  "s_logical_bytes": 128,
  "serialized_bytes": 264402,
  "restore_ok": true,
  "s_tensor_equal": true,
  "donor_follows_s": true,
  "e_hash_unchanged_under_donor": true,
  "enable_context_gate": false,
  "s_may_condition_e": "permission_only",
  "capability_label": "contextual state discrimination + donor-sensitive causal use",
  "cumulative_rental_usd": 5.79,
  "reconciliation_delta_usd": 2.31,
  "stage_c_authorized": true,
  "review_authorized": false,
  "review_ceiling_usd": 100.0,
  "remaining_to_review_usd": 94.21,
  "hard_stop_usd": 200.0,
  "remaining_to_hard_stop_usd": 194.21,
  "checkpoint": "F05_E_Cpsi_S_v1",
  "canonical_e_is_f04_reference_not_f05_episode_terminal_state": true,
  "s_off_checkpoint_unchanged": true,
  "do_not_implement": "P-F06"
}
```
