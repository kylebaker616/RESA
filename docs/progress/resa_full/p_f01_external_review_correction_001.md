# P-F01 external-review correction 001

Status: applied  
Date/time and timezone: 2026-08-29T09:55:00-05:00 (America/Chicago, CDT)  
Track: `resa-full/integrated-v0.1`  
Evidence class: governance/provenance (no experimental memory result)

## Discovery

External review of F01 found that config validation treated

`force_no_memory=true` together with `enable_joint_arbitration=true`

as an illegal combination. Roadmap v0.1.0 §4.1 defines `force_no_memory` as a
**causal baseline**, not as an architecture switch. Later causal evaluation
must be able to keep the complete configured chassis, including joint
arbitration, while forcing memory contribution to NONE.

## Original F01 commits (unchanged)

These remain the valid historical F01 implementation and report. They were not
rewritten, amended, squashed, or replaced.

- Implementation/evidence: `cd37685d08921af4400938bed88b63c50f57eee8`
  (`feat(resa-full): scaffold integrated memory chassis`)
- Milestone report: `dcc82b31e6b8a2483ae893f5e3ce1580730f1e42`
  (`docs(P-F01): record milestone report`)

The committed F01 milestone report at `docs/progress/resa_full/p_f01_report.md`
was not modified.

## Correction implementation commit

- `9fa4bdb49d5cc8fc7402c69e3aa206f0bc52c336`
  (`fix(resa-full): preserve force-no-memory causal override`)

## Exact semantic correction

Removed the validation rule that raised `InvalidConfigError` when
`force_no_memory` and `enable_joint_arbitration` were both true.

Architectural consistency still requires `enable_joint_arbitration` to have
`enable_E` and `enable_F`. That requirement is independent of the causal
override. F01 still refuses unimplemented capability enables
(`ModuleNotActivatedError`) so that a live chassis cannot silently no-op a
turned-on E/F/joint module.

Documented and implemented precedence:

1. `force_no_memory=true` forces the memory-use result to **NONE** with zero
   trust and zero injection strength at the memory-governance boundary.
2. It does **not** require disabling E, S, F, or joint-arbitration
   configuration.
3. It does **not** by itself change write/update semantics. Explicit
   `freeze_E_writes` / `freeze_S` / `freeze_F` remain the write/update
   freezes.
4. While `force_no_memory=true`, no memory-derived tensor may be injected
   into the decoder (`injected=False`, source `NONE`). Fast-plastic read
   output is not supplied as a decoder input.

No-op F01 governance already selected NONE; the override is now an explicit
boundary operation (`apply_force_no_memory_override`) rather than an ignored
flag. Learned arbitration, F02 reader injection, and later-stage behavior
were not implemented.

## Tests

Added/extended:

- `test_force_no_memory_plus_joint_arbitration_accepted_when_e_and_f_valid`
  — `validate_flag_consistency` accepts E+F+joint+`force_no_memory`.
- `test_joint_without_e_and_f_still_rejected_with_force_no_memory`
  — joint without E and F still fails closed.
- `test_force_no_memory_produces_none_read_result`
  — governance and chassis step report NONE / zero injection / not injected.
- `test_toggling_force_no_memory_does_not_mutate_canonical_memory_classes`
  — E/S/F/R tensor bytes are unchanged by the override.
- Existing illegal-combination tests remain (Cpsi-without-E, S-without-E,
  unimplemented `enable_E`, etc.).

Quality gates after the correction (exit 0):

- `uv run ruff check .`
- `uv run ruff format --check .`
- `uv run mypy src`
- `uv run pytest -q` (68 passed, including prior F00/F01 tests)

## Scientific rationale

A causal baseline must hold the rest of the system fixed, including a
configured joint-arbitration policy, and change only whether memory is
allowed to contribute to the decoder. Treating `force_no_memory` as mutually
exclusive with `enable_joint_arbitration` would make later force-no-memory
and force-memory ablations incomparable: the “no memory” arm would have
silently dismantled the controller rather than overriding its output.
Write-path freezes remain separate flags so a read suppression cannot be
misread as a write freeze.

## Scope bound

No P-F02 work was performed. No reader qualification, no oracle payload, no
trained memory, and no experimental memory performance result were produced.
This note is a release-safe configuration/interface correction only.
