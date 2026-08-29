# P-F03 external-review correction 001

Status: applied  
Date/time and timezone: 2026-08-29T14:48:09-05:00 (America/Chicago, CDT)  
Track: `resa-full/integrated-v0.1`  
Evidence class: governance/provenance (F03 scientific PASS unchanged)  
Work package: F03-C01 (post-F03 handoff correction; not P-F04)

This record does **not** overwrite sealed F03 scientific artifacts or conclusions.
It does **not** train Cpsi, change the F03 architecture/reader/writer/router
objective/curriculum/thresholds/held-out results, or implement P-F04.

## Original F03 commits (unchanged)

These remain the valid historical F03 implementation and report. They were not
rewritten, amended, squashed, or replaced.

- Implementation/evidence: `8ad06267b95fcae199f306a363de14475e9e782f`
  (`feat(resa-full): train sparse episodic memory`)
- Milestone report: `67555b5c5e8493d29372248be582035c5a1d3c61`
  (`docs(P-F03): record milestone report`)

The committed F03 milestone report at `docs/progress/resa_full/p_f03_report.md`
was not modified.

## Correction implementation commit

- `f0131ef4a80d1682789c1508e8aa579382d03562`
  (`fix(resa-full): correct F03 handoff and RunPod accounting`)

Starting commit for this correction: `67555b5c5e8493d29372248be582035c5a1d3c61`.

## Discovery

External review of the F03 handoff found three release-safety issues:

1. The F03 CUDA runs were on a **rented RunPod RTX 4090**, not a local unmetered
   GPU. The ledger recorded `provider=local`, `quoted_usd_per_hour=0`,
   `charged_usd=0`. User-observed RunPod spend through the F03 review point is
   **$1.27**. Quoted GPU rate at deployment: **$0.74/hour**.
2. F04 entry requires a saved E-only checkpoint with sidecar modules stored
   separately from canonical trajectory state. The F03 restore snapshot was not
   audited for what it actually persists.
3. F03 reported 32/32 slot coverage as router-collapse PASS. Routing was masked
   to empty slots, and the matched first-empty GMem comparator also achieved
   accuracy 1.0, so 32/32 does not establish learned-router utility.

## Exact semantic correction

### 1. Historical evidence preserved

Copied the committed pre-correction ledger to
`artifacts/resa_full/F03_external_review_correction_001/resource_ledger_pre_correction.json`
(SHA-256 `9ee9e5604914ca22a6119bb910847aaa1fb2f86088106cdb4fb758336f80a856`,
3986 bytes). That hash matches the F03-committed ledger.

Unchanged (hashes verified after this correction):

| Artifact | SHA-256 |
|---|---|
| `artifacts/resa_full/F03/training_curves.json` | `e8709160370c36bb2b74c5fb547dce99686babafca7bc54cd5f07c0b4af7fa3e` |
| `artifacts/resa_full/F03/heldout_binding.csv` | `ff3dbcad5a01f06ecd04c45cdd38f8cb28c40d5798a9f8564d7abbbb3df76fdf` |
| `artifacts/resa_full/F03/interference_per_write.csv` | `927c353f0151a7a35a0de8891fdb724071d52a74ef283853c2b717a8552a30d2` |
| `artifacts/resa_full/F03/comparator_summary.md` | `2ff8faba50a0bbe6bbc1d64c4baa05331c1d18a18c0e5519f9c3090843cba868` |
| `artifacts/resa_full/F03/key_geometry.json` | `a17a0cac63662606302d2b956ecad3c3d6c9c65d64267d147e3a080359a4556b` |
| `artifacts/resa_full/F03/summary.json` | `9d44db2f8bc03e3e5a441cf5c42479f32f0f228d293fbb08cff403d3aa8a1804` |
| `configs/resa_full/phase_e.yaml` | `56995ef4647ddc306a9a1986898e0ed5c60b457da19cb80c69987df3d9935a81` |

F00–F02 evidence files were not modified. F03 PASS is unchanged.

### 2. RunPod resource accounting

Corrected the two F03 scientific CUDA entries:

- `provider`: RunPod
- `gpu_name`: NVIDIA GeForce RTX 4090
- `quoted_usd_per_hour`: 0.74
- `charged_usd`: 0.0 (still not invented per run)
- `charged_usd_status`: `not_apportioned`
- accelerator-active hours **preserved**: 0.0372052710583537 h and 0.031321097451210436 h

Added one `accounting_reconciliation` entry (`accelerator_hours=0`) recording
user-observed RunPod spend through F03 review = **$1.27**. That charge covers
Pod allocation through the review point and may include environment setup, model
download, tests, idle allocation, the initial F03 run, and the PASS F03 run. It
is **not** apportioned across individual experiments and is **not** exclusively
F03 kernel/training cost.

After correction (before rematerialization hours): cumulative rental $0.00 +
$1.27 = **$1.27**. Stage B ceiling $60 remains binding (remaining $58.73).

An authorized checkpoint rematerialization run was then recorded as a scientific
entry with `charged_usd=0.0` and `charged_usd_status=pending_user_observed_billing`.
Its measured wall/accelerator time is 45.870305 s / 0.012742 h. Additional
charged USD after the $1.27 review point is **pending** final user-observed
RunPod billing and was not estimated from accelerator-active seconds.

Live totals after rematerialization:

- Cumulative rental USD: **$1.27**
- Stage B remaining: **$58.73** of $60
- Remaining to $200 hard stop: **$198.73**
- Cumulative accelerator-active hours: **0.105623**
- Current provider/GPU: RunPod / NVIDIA GeForce RTX 4090 @ $0.74/h quoted

Schema extension: `SpendEntry.entry_kind` (`scientific` |
`accounting_reconciliation`) and `charged_usd_status`. Accounting entries are
required to use `accelerator_hours=0` so they cannot inflate scientific hours.

Future CUDA RunPod scientific entries cannot silently default to
`provider=local` / `quoted_usd_per_hour=0` when
`configs/resa_full/resource_provider.yaml` declares a rented provider.
`scientific_spend_entry` fail-closes that combination. F03 `train-e` now uses
that helper.

### 3. Snapshot audit

Inspected every file under `artifacts/resa_full/F03/snapshot/` and
`artifacts/resa_full/F03/worker/`.

| File | Bytes | SHA-256 |
|---|---:|---|
| `snapshot/input_ids.pt` | 1591 | `4a338d6810e87c5838147bcab7e6ebd1c11c3db57831ccc14bca04c1c7ac7a41` |
| `snapshot/logits.pt` | 305378 | `3f587f83d1fb6a69cc88f229b0eaa0a2602a6ce77e518eae4f7e883a59125ee4` |
| `snapshot/state.json` | 1039 | `e914846960245e44cdb5e4ea6142aa9b1543e53e528db8ae1a4b433e221bb9d6` |
| `snapshot/tensors.safetensors` | 262704 | `d9252813ce6d8b0a875a378f3524d94c7b6a1a5591dc4f79312b19b70cca8296` |
| `worker/logits.pt` | 305378 | `3f587f83d1fb6a69cc88f229b0eaa0a2602a6ce77e518eae4f7e883a59125ee4` |
| `worker/worker_result.json` | 855 | `11211c824a7d22ea4f01be0d3cc95ca7636dbfee28c5dd5bec24fc344b523d50` |

`tensors.safetensors` keys: `E.keys`, `E.values`, `E.occupancy`, `E.strength`
(32×1024 float32 K/V; occupancy 32/32). No router, scorer, optimizer, or RNG
keys.

Recoverable from the original PASS snapshot:

| Item | Recoverable? |
|---|---|
| A. canonical E trajectory state | yes |
| B. sparse-router trainable weights | **no** |
| C. reader configuration | **no** (lives in YAML, not the dump) |
| D. writer configuration | **no** (matched K/V rule; not weight state) |
| E. Qwen model/revision identity | **no** (not inside tensors; pin is in config) |
| F. optimizer state | **no** |
| G. RNG state | **no** |

The original PASS snapshot was therefore **incomplete as an F04 handoff
checkpoint**. Exact original router identity cannot be established.

### 4. F03_E_only_v1 checkpoint

Created `artifacts/resa_full/checkpoints/F03_E_only_v1/` with static sidecar
state separate from canonical trajectory state.

- `canonical_state/`: exact copy of original PASS E (`state.json` +
  `tensors.safetensors`). Canonical state hash
  `c0671e9628bc28060f27e0639f26ba297a3658b99583877112dc9a32201598f8`
  matches the F03 PASS restore hash. Logical E 262400 bytes; safetensors
  262704 bytes.
- `static_modules/sparse_router.safetensors`: rematerialized
  `IndependentScoreTopKRouter` `Linear(1024, 32)` (32800 parameters), SHA-256
  `b4b3a7021e08c0be06cf0393315b6d36aa865c8b436d07d704e6a0c1b236f1e2`
  (131344 bytes; gitignored).
- `metadata.json`: Qwen/Qwen3-0.6B @ `c1899de289a04d12100db370d81485cdf75e47ca`;
  frozen reader `gated_residual` + `cosine_top1_v1`; reader parameter count 0;
  `phase_e.yaml` SHA `56995ef…`; F02-R01 reader config SHA `5d267fd…`;
  originating commits `8ad0626…` / `67555b5…`.

Provenance:

- Canonical E: **exact from the original PASS snapshot**.
- Sparse-router weights: **later deterministic rematerialization** (seed 0,
  committed `phase_e.yaml` unchanged). Not proven byte-identical to the original
  PASS router because no historical router weights exist.

Safetensors remain outside ordinary Git (`*.safetensors` gitignore). Tracked
manifest: `artifacts/resa_full/checkpoints/F03_E_only_v1/manifest.json` and
`artifacts/resa_full/F03_external_review_correction_001/checkpoint_manifest.json`.

### 5–6. Router rematerialization (required)

Because B was not recoverable, exactly one authorized rematerialization ran:

- `phase_e.yaml` unchanged (SHA above)
- training seed 0
- frozen Qwen pin unchanged
- frozen F02-R01 reader unchanged
- no threshold/curriculum/data changes
- no confirmatory data
- no architecture tuning
- DirectEOpt not run

This is **not** a new F03 qualification and does not replace original F03
evidence.

Small basic-binding regression (fresh empty bank, rematerialized router, loads
1/4/8 plain): accuracy **1.0 / 1.0 / 1.0**. Historical held-out sparse-E was
1.0 at every load 1–32. Original router byte-identity: **cannot be established**.

### 7. Narrowed router claim

**SUPPORTED**

- E one-shot state-only memory passed through load 32 under F03 (historical
  held-out sparse-E 1.0 vs no-state/erased/random 0.0).
- The sparse router populated the available bank without violating
  untouched-slot constraints (32/32 occupancy; Fixed Raw Commit).

**NOT SUPPORTED**

- that learned routing improved retrieval accuracy;
- that the learned router outperformed deterministic first-empty allocation;
- that 32/32 coverage demonstrates useful learned routing.

Reason: routing was masked to empty slots, and the matched GMem-like first-empty
comparator also achieved accuracy 1.0 at every tested load. Treat 32/32 as
occupancy/bank-utilization evidence, not learned-router utility.

F03 PASS is unchanged: router superiority was not an F03 PASS requirement. The
governing gate remains reproducible one-shot E memory and selective intervention.

### 8. Checkpoint restore test

Fresh process (`pid` 34974 ≠ parent 34670) received only the pinned Qwen model,
static sidecar router checkpoint, canonical serialized E, and static
`phase_e.yaml`.

| Check | Result |
|---|---|
| Canonical state hash match | PASS (`c0671e9628bc…`) |
| Hidden token/KV/session carriers | none (`[]`) |
| Reader identity | `gated_residual` + `cosine_top1_v1`; 0 parameters |
| Router file SHA vs manifest | match `b4b3a7021e08c0be…` |
| Ordinary KV cache | disabled (`use_cache=False`) |
| Basic binding retrieval | 1.0 at loads 1/4/8 (rematerialized router) |

This is a checkpoint-handoff verification, not a new scientific experiment.

## Tests

Added/extended:

- `test_rented_provider_forbids_silent_local_zero` — RunPod config cannot be
  recorded as `provider=local` / `quoted_usd_per_hour=0`.
- `test_accounting_reconciliation_does_not_add_accelerator_hours` — $1.27-style
  accounting raises rental without changing accelerator-active hours; nonzero
  hours on an accounting entry fail closed; Stage B remaining updates.
- `test_f03_snapshot_does_not_contain_router_weights`
- `test_phase_e_and_f02_r01_configs_unchanged`
- `test_independent_router_state_dict_roundtrip`
- `test_historical_f03_summary_not_rewritten`

## Commands executed

| Command | Exit code | Result |
|---|---:|---|
| `uv run ruff check .` | 0 | All checks passed |
| `uv run ruff format --check .` | 0 | 139 files already formatted |
| `uv run mypy src` | 0 | Success: 78 source files |
| `uv run pytest -q` | 0 | 118 passed |
| `python -m json.tool artifacts/resa_full/resource_ledger.json >/dev/null` | 0 | valid JSON |
| `uv run python -m pom_resa_full correct-f03-handoff` | 0 | `status=APPLIED` |

## Gate decision

- F03 work-package acceptance: **PASS (unchanged)**
- This correction: **applied**
- Ready for P-F04: yes, using `artifacts/resa_full/checkpoints/F03_E_only_v1/`
  with the narrowed router claim and mixed E/router provenance recorded
- **Do not implement P-F04 in this run.**

## Artifact manifest

| Artifact | Bytes | SHA-256 | Git tracked? |
|---|---:|---|---|
| Pre-correction ledger | 3986 | `9ee9e5604914ca22a6119bb910847aaa1fb2f86088106cdb4fb758336f80a856` | yes |
| Snapshot audit | 2709 | `9cbede6ba50e1cfd7d69282522fdad978269f66bed050b09f69ff0cc073f09eb` | yes |
| Checkpoint metadata | 2829 | `e1d1a5bc10c8c4c0f00be6d292f8ecfc95ef59dbad07e8ce5910fdb8ebbeac8c` | yes |
| Checkpoint manifest | 1648 | `191671ceeb980984d321feed99845ed18ad0966758383a844a092135118134ae` | yes |
| Canonical E `state.json` | 1039 | `e914846960245e44cdb5e4ea6142aa9b1543e53e528db8ae1a4b433e221bb9d6` | yes |
| Canonical E tensors | 262704 | `d9252813ce6d8b0a875a378f3524d94c7b6a1a5591dc4f79312b19b70cca8296` | no |
| Sparse router weights | 131344 | `b4b3a7021e08c0be06cf0393315b6d36aa865c8b436d07d704e6a0c1b236f1e2` | no |
| Basic-binding regression | 537 | `d89e2aea2f67cb3d702ea24375d973888bf2aee3e1987d592821eae302dfd08b` | yes |
| Correction summary | 3283 | `95727e677432ade4bca66ed013e91c1d74b2fe989fe3b9c3927ed12c321942f4` | yes |
| Quality gates | 101 | `1eb74d9588731275b0f09ee59f97516ffc8e68e817eaa4f0bef9eb99195098e3` | yes |
| Command log | 776 | `125b9af8a7ffa4f3d422631a1fe423247cbaae76cc7d6db37bcb2c67d8fdf5d0` | yes |
| Live ledger | 6323 | `2c4eb4e8bcbffa1a6148db6145a7b44940b2c51de377a1d303a07092eeb30e8d` | yes |
| Resource provider pin | 570 | `5f0accdc4d7904d800f4d08fa36200b4078cc268e16903a3cc116c80a90e933b` | yes |

## Paste-ready verification JSON

```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "F03-C01",
  "status": "APPLIED",
  "f03_status_unchanged": "PASS",
  "starting_commit": "67555b5c5e8493d29372248be582035c5a1d3c61",
  "implementation_or_evidence_commit": "f0131ef4a80d1682789c1508e8aa579382d03562",
  "historical_f03_implementation_commit": "8ad06267b95fcae199f306a363de14475e9e782f",
  "historical_f03_report_commit": "67555b5c5e8493d29372248be582035c5a1d3c61",
  "working_tree_clean": true,
  "resource_delta": {
    "accelerator_hours_f03_scientific_preserved": 0.068526,
    "accelerator_hours_rematerialization": 0.012742,
    "rental_usd_observed_through_f03_review": 1.27,
    "rental_usd_rematerialization": "pending_user_observed_billing"
  },
  "cumulative_rental_usd": 1.27,
  "remaining_stage_b_usd": 58.73,
  "provider": "RunPod",
  "gpu_name": "NVIDIA GeForce RTX 4090",
  "quoted_usd_per_hour": 0.74,
  "canonical_e_exact_from_pass_snapshot": true,
  "original_router_identity_established": false,
  "router_claim": "occupancy_only_not_learned_utility",
  "checkpoint": "artifacts/resa_full/checkpoints/F03_E_only_v1",
  "deviations": [
    "RunPod rental accounting reconstructed from user-observed $1.27 Pod spend",
    "router weights rematerialized; not proven identical to original PASS router"
  ],
  "blockers": [],
  "ready_for_next_work_package": true,
  "do_not_implement": "P-F04"
}
```
