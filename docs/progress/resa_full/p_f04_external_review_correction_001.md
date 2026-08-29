# P-F04 external-review correction 001

Status: applied  
Date/time and timezone: 2026-08-29T17:47:50-05:00 (America/Chicago, CDT)  
Track: `resa-full/integrated-v0.1`  
Evidence class: governance/provenance (F04 scientific PASS unchanged)  
Work package: F04-C01 (post-F04 handoff correction; not P-F05)

This record does **not** overwrite sealed F04 scientific artifacts or conclusions.
It does **not** train S, change the F04 architecture/reader/E writer/router/Cpsi
objective/curriculum/thresholds/held-out results/promoted candidate, rerun the
F04 scientific experiment, or implement P-F05.

## Original F04 commits (unchanged)

These remain the valid historical F04 implementation and report. They were not
rewritten, amended, squashed, or replaced.

- Implementation/evidence: `71d39b4bb856ddaac35987d582adc7cd435f1b95`
  (`feat(resa-full): add boundary consolidation`)
- Milestone report: `6643694f3c281b81e6445245afd38237b7a9153e`
  (`docs(P-F04): record milestone report`)

The committed F04 milestone report at `docs/progress/resa_full/p_f04_report.md`
was not modified (SHA-256
`f81d555223db1704d7a77c6f38654b02019c7d1faa50cd380e276a33b4369418`).

## Correction implementation commit

- `8b926b735dfc70a128f7a62e4724b4a8f4931987`
  (`fix(resa-full): seal F04 handoff and Stage C authorization`)

Starting commit for this correction: `6643694f3c281b81e6445245afd38237b7a9153e`.

## Discovery

External review of the F04 handoff found three release-safety issues:

1. The F04 milestone report printed Markdown **working-copy** hashes under
   governing-document labels that historically denoted the frozen **DOCX**
   sources. The DOCX files did not change. `docs/resa_full/source_hashes.json`
   remained valid. This was a reporting-label bug, not governing-source mutation.
2. User-observed RunPod spend through the F04 review point is **$3.48**
   cumulative (previously reconciled through F03 review at **$1.27**). The
   delta is **+$2.21**. Per-experiment billing was not invented.
3. F04 never serialized a restore snapshot (`serialized_bytes=0` in the F04
   summary). Later phases need a registered E + Cpsi handoff checkpoint with
   canonical trajectory state separate from static modules.

## Exact semantic correction

### 1. Historical evidence preserved

Copied the committed pre-correction ledger to
`artifacts/resa_full/F04_external_review_correction_001/resource_ledger_pre_correction.json`
(SHA-256 `1f1c842a9947ece698bf124fea9eb5beaf1a2c682742cd87d2206473b32d44a8`,
7895 bytes). That hash matches the F04-committed ledger.

Unchanged (hashes verified after this correction):

| Artifact | SHA-256 |
|---|---|
| `artifacts/resa_full/F04/revision_results.csv` | `b33f93499e29fafb5509603b79b34be2028e7e28d364e0b5c8272a93d648e6cb` |
| `artifacts/resa_full/F04/cpsi_lesion.csv` | `b9a051247a84f6c3d3949b8c905a1b3e9c9c3cd4dc9f50af8f0fe1fddecacf1f` |
| `artifacts/resa_full/F04/raw_commit_baseline.csv` | `b9a051247a84f6c3d3949b8c905a1b3e9c9c3cd4dc9f50af8f0fe1fddecacf1f` |
| `artifacts/resa_full/F04/training_curves.json` | `8cb6f2fbb8ca8f7c9116b7c4aca7a9ef288373fd2a02dac62ab8952548a08926` |
| `artifacts/resa_full/F04/cpsi_weights.json` | `a80ef0ab0b597500d58ee84abf61140c2b34f53bd4b4f3163523e2b25f6559a4` |
| `artifacts/resa_full/F04/provenance.json` | `04d0b2217cc8ce33f9663569534a7b96706e7d45e64067fd1ecef3c4ab0421bb` |
| `artifacts/resa_full/F04/summary.json` | `630f275802d041c292b069d6e26ac315f89350bf8664176392e7a67d51c3af89` |
| `artifacts/resa_full/F04/manifest.json` | `ed6708a5b0026b94503029133917e11e518fd1ee7797889d7bcc817b96ad5669` |
| `configs/resa_full/phase_c.yaml` | `f97fb92710e6d424611d396269ac7b2e7fd0b22bcc2d65f95ed708f45892903c` |

F00–F03 evidence files were not modified. F04 PASS is unchanged. Scientific
CSVs were not regenerated.

### 2. Authoritative source vs working-copy reporting

Governing DOCX files **did not change**. Authoritative hashes remain:

| Authoritative file | SHA-256 |
|---|---|
| `docs/POM_Core_Continuity_Architecture_v0.3.1.docx` | `4cc69d9686608a9abd231ac5cfc32a57c32d3388c6c5a87b5c2fab7aee7525a5` |
| `docs/POM_RESA_Architecture_and_Experimental_Specification_v0.1.6.docx` | `ac9b49cf6e1d3f72329f42210717def23e1d716c93731d4fc1c48b958c0fdb31` |
| `docs/POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0.docx` | `03716831e9094780bad878967b94d6cf4beffa1f69009ff72f5ad2cd86a6d49e` |

The three different hashes in the historical F04 report were Markdown working
copies:

| Working copy | SHA-256 |
|---|---|
| `docs/POM_Core_Continuity_Architecture_v0.3.1.md` | `f35ec89d10106747cecc4070349062a9a7e057c5daa037f69715d4f6ebc1e75f` |
| `docs/POM_RESA_Architecture_and_Experimental_Specification_v0.1.6.md` | `b8b018f115c0da78f5568e404570403175c5ad2dc54d775250c048fb7589b9a9` |
| `docs/POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0.md` | `a1d312750a827036df817c6d958b8cf6525f6ece5b6245d32c74bfe25b93f9ee` |

`docs/resa_full/source_hashes.json` remains valid (SHA-256
`f5818316e1b68b84176d5817607f053bc184698197702788eeffa1a479d42d8e`;
`all_authoritative_match: true`). Neither DOCX nor Markdown sources were
edited. This did not affect F04 scientific execution or `phase_c.yaml`.

Code now distinguishes `role=authoritative` from `role=working_copy`.
`format_milestone_source_hash_block()` always emits DOCX pins under `.docx`
paths. `validate_report_source_labels()` fail-closes if a working-copy hash is
printed under an authoritative DOCX/stem label. The historical F04 report
fails that validator, as expected; it is left unmodified.

### 3. RunPod resource accounting and Stage C authorization

Added one `accounting_reconciliation` entry (`accelerator_hours=0`,
`charged_usd=2.21`, `entry_kind=accounting_reconciliation`) recording
user-observed RunPod spend through F04 review = **$3.48** cumulative
(prior $1.27 + $2.21). That $2.21 may include F03 checkpoint
rematerialization, F04 candidate 01, F04 candidate 02, tests,
model/environment use, idle allocation, and review/setup time. It is **not**
apportioned across individual experiments.

Scientific accelerator-active hours already recorded were preserved through
the reconciliation (0.191157 h before the handoff-verification entry).

Stage C cumulative rental review ceiling **$100** is recorded on the ledger
as `stage_c_authorized=true`, `review_ceiling_usd=100.0`,
`stage_c_ceiling_usd=100.0`. `review_authorized` remains **false**, so spend
past $100 still fail-closes. The **$200** hard stop remains enforced
(`hard_stop_authorized=false`). F05–F07 may consume this Stage C envelope
prospectively after P-F05 itself is separately authorized.

After reconciliation (before handoff-verification hours):

- Cumulative rental USD: **$3.48**
- Remaining to Stage C $100 review ceiling: **$96.52**
- Remaining to $200 hard stop: **$196.52**
- Stage B remaining (arithmetic): **$56.52** of $60

A handoff/restore verification run was then recorded as a scientific entry
with `charged_usd=0.0` and `charged_usd_status=pending_user_observed_billing`.
Its measured wall/accelerator time is 39.749172 s / 0.011041 h. Additional
charged USD after the $3.48 review point is **pending** final user-observed
RunPod billing and was not estimated from accelerator-active seconds.

Live totals after handoff verification:

- Cumulative rental USD: **$3.48**
- Remaining to Stage C review ceiling: **$96.52**
- Remaining to $200 hard stop: **$196.52**
- Cumulative accelerator-active hours: **0.202198**
- Current provider/GPU: RunPod / NVIDIA GeForce RTX 4090 @ $0.74/h quoted

### 4. F04_E_Cpsi_v1 checkpoint

Created `artifacts/resa_full/checkpoints/F04_E_Cpsi_v1/` with static sidecar
state separate from canonical trajectory state.

- `canonical_state/`: exact copy of `F03_E_only_v1` canonical E (`state.json` +
  `tensors.safetensors`). Canonical state hash
  `c0671e9628bc28060f27e0639f26ba297a3658b99583877112dc9a32201598f8`.
  Logical E 262400 bytes; serialized (JSON+safetensors) 263743 bytes.
  This is the registered F03 canonical E **reference** state, **not** a claim
  that an F04 evaluation episode ended in this state. F04 never serialized a
  restore snapshot.
- `static_modules/sparse_router.safetensors`: inherited F03_E_only_v1
  rematerialized router, SHA-256
  `b4b3a7021e08c0be06cf0393315b6d36aa865c8b436d07d704e6a0c1b236f1e2`.
  Exact original F03 router identity was not recoverable.
- `static_modules/cpsi.safetensors`: promoted F04 candidate 02 parameters
  (`match_scale=10000.05859375`, `match_bias=-9994.94140625`,
  `residual_scale=0.0`), SHA-256
  `00a2330d2ecebb31126d0009fb96a8864deddaa68a3aacc7fed35ace4fb086ea`.
  Registered matching threshold `match_min_cosine=0.9995`.

Component roles:

| Component | Role |
|---|---|
| canonical E | canonical trajectory state |
| sparse router | static trained parameter |
| Cpsi | static trained parameter |
| Qwen3-0.6B backbone | frozen model parameter |
| reader `gated_residual` + `cosine_top1_v1` | static configuration (0 parameters) |
| `phase_c.yaml` / `phase_e.yaml` / F02-R01 reader YAML | static configuration |
| F04 `provenance.json` | research metadata |

Config SHAs recorded in checkpoint metadata: `phase_c.yaml`
`f97fb927…`; `phase_e.yaml` `56995ef…`; F02-R01 reader `5d267fd…`;
F03 checkpoint manifest `191671ce…`. Originating F04 commits `71d39b4…` /
`6643694…`.

Safetensors remain outside ordinary Git. Tracked: checkpoint
`metadata.json` / `manifest.json` / `canonical_state/state.json`.

### 5. Fresh-process handoff test

A new process loaded only: pinned frozen Qwen, frozen reader configuration,
F03 router static checkpoint, F04 Cpsi static checkpoint, explicit current
input, canonical serialized E reference state, and static configuration.
No prior token history, ordinary KV cache, hidden session state, optimizer
state, or prior process objects were provided.

| Check | Result |
|---|---|
| Canonical E hash | match `c0671e9628bc28060f27e0639f26ba297a3658b99583877112dc9a32201598f8` |
| Router SHA | match `b4b3a7021e08c0be…` |
| Cpsi SHA / parameters | match `00a2330d2ecebb31…` / promoted candidate 02 |
| Reader identity | `gated_residual` + `cosine_top1_v1`; 0 parameters |
| Ordinary KV cache | disabled (`use_cache=False`) |
| Hidden token/KV/session carriers | none (`[]`) |
| F03 basic binding | 1.0 at loads 1/4/8 (fresh empty bank after hash check) |
| Cpsi revision smoke | n=1 `revision` accuracy 1.0, `n_revisions=1` |
| Parent / worker pids | 58750 / 58839 |

This is a handoff/restore verification only. It is **not** a new F04
scientific evaluation. The full revision battery was not rerun.

### 6. Narrowed Cpsi claim

**Supported** (already established by sealed F04 evidence; unchanged here):

- the promoted boundary mechanism improves the registered F04 revision/update
  task over Fixed Raw Commit (1.0 vs 0.75; lift 0.25);
- same-checkpoint Cpsi → Fixed Raw Commit lesion removes the improvement
  (drop 0.25);
- the mechanism preserves F03 basic binding (1.0 at 1/4/8 in F04 and again
  in this handoff smoke);
- the promoted behavior is near-identical-key match-and-overwrite
  (`match_min_cosine=0.9995`).

**Not established:**

- general semantic consolidation;
- abstraction;
- summarization;
- broad learned memory reorganization;
- that the three learned scalar parameters outperform an equivalently fixed
  deterministic threshold policy;
- that Cpsi solves the previously failed KeyGeometry-v1 problem.

F04 PASS does **not** require proving learned-parameter superiority over a
deterministic threshold comparator. No new comparator experiment was added.
Cpsi remains enabled; it already passed the governing F04 gate.

## Tests

Added/extended:

- `test_historical_f04_artifacts_unchanged`
- `test_authoritative_docx_hashes_differ_from_working_copies`
- `test_milestone_hash_block_does_not_label_working_copy_as_docx`
- `test_cpsi_safetensors_roundtrip`
- `test_f04_reconciliation_and_stage_c_authorization` — +$2.21 does not add
  accelerator hours; cumulative $3.48; Stage C $100 readable;
  `review_authorized` stays false; $200 hard stop still enforced
- `test_source_hashes_json_still_valid`

## Commands executed

| Command | Exit code | Result |
|---|---:|---|
| `uv run ruff check .` | 0 | All checks passed |
| `uv run ruff format --check .` | 0 | 148 files already formatted |
| `uv run mypy src` | 0 | Success: 81 source files |
| `uv run pytest -q` | 0 | 139 passed |
| `python -m json.tool artifacts/resa_full/resource_ledger.json >/dev/null` | 0 | valid JSON |
| `git status -sb` | 0 | F04 scientific artifacts not modified |
| `uv run python -m pom_resa_full correct-f04-handoff` | 0 | `status=APPLIED` |

## Gate decision

- F04 work-package acceptance: **PASS (unchanged)**
- This correction: **applied**
- Ready for P-F05: yes, using `artifacts/resa_full/checkpoints/F04_E_Cpsi_v1/`
  with Cpsi ON, Stage C $100 envelope authorized, and $200 hard stop intact
- **Do not implement P-F05 in this run.**

## Paste-ready verification JSON
```json
{
  "work_package": "F04-C01",
  "status": "APPLIED",
  "f04_pass_unchanged": true,
  "historical_f04_implementation_commit": "71d39b4bb856ddaac35987d582adc7cd435f1b95",
  "historical_f04_report_commit": "6643694f3c281b81e6445245afd38237b7a9153e",
  "correction_implementation_commit": "8b926b735dfc70a128f7a62e4724b4a8f4931987",
  "authoritative_docx_unchanged": true,
  "source_hashes_json_valid": true,
  "historical_f04_labels_were_working_copies": true,
  "cumulative_rental_usd": 3.48,
  "reconciliation_delta_usd": 2.21,
  "stage_c_authorized": true,
  "review_authorized": false,
  "review_ceiling_usd": 100.0,
  "remaining_to_review_usd": 96.52,
  "hard_stop_usd": 200.0,
  "remaining_to_hard_stop_usd": 196.52,
  "checkpoint": "F04_E_Cpsi_v1",
  "canonical_e_is_f03_reference_not_f04_episode_terminal_state": true,
  "cpsi_active": true,
  "do_not_implement": "P-F05"
}
```
