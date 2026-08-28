# RESA-Full Integrated Track Baseline

Version 0.1.0 · 28 August 2026  
Track: `resa-full/integrated-v0.1`  
Classification: exploratory engineering (does not replace canonical RESA R00–R15)

This document freezes the F00 bootstrap contract: track isolation, governing-source provenance, default backbone candidates, the frozen-backbone rule, the no-KV scientific-path boundary, and the $100 / $200 rental gates.

## Track separation

- Canonical RESA remains a separate evidence-generating ladder (R00–R15) under RESA v0.1.6. This repository/worktree must not overwrite canonical RESA code, configs, or results.
- RESA-Full / Integrated Memory Chassis (IMC) is authorized by `DR-2026-08-28-RESA-FULL-001`. All full-system metrics produced here are exploratory engineering evidence until a later architecture freeze and new preregistration.
- Artifact namespaces are distinct: `artifacts/resa_full`, `docs/progress/resa_full`, `docs/evidence/resa_full`.
- Confirmatory POM fixtures remain sealed. Architecture tuning uses `data/resa_full/dev` only. Engineering holdout seeds are regenerated and are not confirmatory evidence.
- No consciousness, sentience, identity, or welfare claim is licensed by functional memory performance.
- Slow plastic `A_t` is out of scope for v1. Explicit cold archive is a stub only and is disabled for POM latent-state tests.

## Governing sources (authoritative SHA-256)

Hashes below are of the files now stored under `docs/` and match the 2026-08-28 governing bundle `SHA256SUMS.txt`.

| Source | Path | SHA-256 |
|---|---|---|
| POM Core Continuity Architecture v0.3.1 | `docs/POM_Core_Continuity_Architecture_v0.3.1.docx` | `4cc69d9686608a9abd231ac5cfc32a57c32d3388c6c5a87b5c2fab7aee7525a5` |
| RESA Architecture and Experimental Specification v0.1.6 | `docs/POM_RESA_Architecture_and_Experimental_Specification_v0.1.6.docx` | `ac9b49cf6e1d3f72329f42210717def23e1d716c93731d4fc1c48b958c0fdb31` |
| Memory Lifecycle Benchmark v0.1.2 | `docs/POM_Memory_Lifecycle_Benchmark_v0.1.2.md` | `575825711b56bf19956823a5c6917975b88b564294f1d11152ede815003b3041` |
| MoNe POM Qualification Protocol v0.1 | `docs/POM_MoNe_POM_Qualification_Protocol_v0.1.md` | `b777e50d5ad452024c41d86c85055a60787f8852051a3e7737f961435668b146` |
| RESA-Full Integrated Memory Engineering Roadmap v0.1.0 | `docs/POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0.docx` | `03716831e9094780bad878967b94d6cf4beffa1f69009ff72f5ad2cd86a6d49e` |
| DR-2026-08-28-RESA-FULL-001 | `docs/DR-2026-08-28-RESA-FULL-001_Integrated_Memory_Chassis_Track.md` | `2c4b53458c152e97c3e7fe19831f7512e25ab36a5d258c1aed13c7c1130b4d06` |
| Milestone report template v0.1.0 | `docs/POM_RESA_Full_Milestone_Report_Template_v0.1.0.md` | `e49963e444e9e9ea42789edc6d9a84bec6729ad3b7683a8da6931c6a006ca342` |
| Cursor implementation prompt playbook v0.1.0 | `docs/POM_RESA_Full_Cursor_Implementation_Prompts_v0.1.0.md` | `d36aface14d50df60a4bfe81458111bc6845725ea8c66958781af9377d127f3a` |

Markdown working copies of the `.docx` sources exist beside the binaries. Their hashes differ from the binaries and are recorded in `docs/resa_full/source_hashes.json`. They are not substitutes for the authoritative hashes above.

No prior RESA-Full milestone report exists (F00 is the first work package).

## Base-model candidates

| Role | Identifier | License | Status |
|---|---|---|---|
| Default v1 development backbone | `Qwen/Qwen3-0.6B` | Apache-2.0 | Authorized for F00–F12 |
| Pinned revision (local HF snapshot) | `c1899de289a04d12100db370d81485cdf75e47ca` | Apache-2.0 | Frozen for F00 resource baseline |
| Optional scale / second family | `Qwen/Qwen3-1.7B` (or later declared family) | — | **Not authorized** until F13 + explicit decision record |

Default scientific dtype for the F00 sidecar benchmark is `float16` on Apple MPS / CUDA and `float32` on CPU.

## Frozen-backbone rule

- Backbone decoder parameters remain frozen in v1. Sidecar / memory-interface parameters may be trainable.
- Freeze guards must detect any backbone parameter with `requires_grad=True` and any backbone parameter that accumulates a gradient during a sidecar step.
- A negative test that intentionally unfreezes one parameter must be rejected by the guard.
- No full-backbone continual learning is authorized on this track.

## No-KV / scientific-path boundary

- Scientific and hard-reset paths call the decoder with `use_cache=False`.
- Ordinary prior tokens, KV cache, generated history, Python/session objects, and hidden labels do not cross accepted boundaries.
- Persistent state is typed and explicit. If an active variable changes future outputs or future memory updates, it must be serialized/censused or proven to reset (implemented in F01+; F00 only installs the KV-cache prohibition).
- Canonical confirmatory fixtures are inaccessible to ordinary `resa-full` / full-track / `dev` commands.

## Budget gates

Cumulative **rental** spend (failed runs count):

| Gate | USD | Meaning |
|---|---:|---|
| Stage A (F00–F02) | 25 | Fail closed without authorization |
| Stage B (F03–F04) | 60 | Fail closed without authorization |
| Soft review | 100 | Mandatory review; not an automatic stop if continuation to $200 is already authorized |
| Stage D (F08–F09) | 150 | Fail closed without authorization |
| Hard stop (F10–F12) | 200 | No spend beyond $200 without a new explicit decision record |
| F13 | — | Separate authorization; not part of the initial $200 ceiling |

Local workstation compute is metered at **$0.00 / hour** charged. GPU-hour ceilings are recalibrated from the measured provider rate in F00 (`configs/resa_full/resource_baseline.yaml` and `pom_resa_full.telemetry.resource_ledger`).

## Environment recreation

From a clean shell at the repository root:

```bash
uv sync --frozen
bash scripts/resa_full/recreate_env.sh
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -q
```

Lockfiles: `uv.lock` (canonical resolver lock) and `environment/resa_full.lock` (exported pinned requirements). Doctor output: `environment/resa_full_doctor.json`.
