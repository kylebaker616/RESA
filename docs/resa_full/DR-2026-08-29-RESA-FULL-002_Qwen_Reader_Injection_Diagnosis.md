---
title: Qwen3-0.6B F02 reader injection diagnosis (D01)
id: DR-2026-08-29-RESA-FULL-002
version: 0.1
date: 2026-08-29
project: POM - Persistence of Mind
status: accepted for development-only autopsy
---

# Decision

Authorize a **bounded development-only diagnostic** named **F02-D01** to autopsy
the valid Qwen3-0.6B F02 `INJECTION_FAILURE`.

This decision does **not**:

- alter, overwrite, or reinterpret the sealed F02 Qwen FAIL;
- freeze a new reader, scale, dtype, or payload rule;
- authorize P-F03, episodic writer training, or activation of S, F, Cpsi,
  learned governance, admission, or retention;
- inspect canonical confirmatory fixtures or engineering-holdout results;
- activate `P_sep`;
- convert any diagnostic observation into SELECTIVE_PASS.

Roadmap v0.1.0 §10: if oracle memory cannot change output, the first diagnostic
is the F02 single-memory canary; interpretation is a reader/interface/backbone
problem. **Do not train writers.** F02 stop rule: if no reader passes, stop the
integrated track at the interface failure and localize the first failing
dependency.

# Preserved F02 Qwen FAIL (not reopened)

| Item | Value |
|---|---|
| Evidence commit | `da12c5dfe772964e864ba14898a551b2637cb640` |
| Qualification report | `docs/progress/resa_full/p_f02_external_review_qwen_qualification_001.md` |
| Artifacts | `artifacts/resa_full/F02_qwen06b/` (do not overwrite) |
| Status | FAIL; all three interfaces `INJECTION_FAILURE` |
| Sealed `value_scale` | 50.0 |
| Device / dtype | MPS / float16 |
| Model | `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` |

Tiny-GPT2 F02 SELECTIVE_PASS remains historical engineering-canary evidence only
(`904fc9174f92835929477383d6410a52ca736495`).

# Authorized scope

Development partition only. Oracle fixture
`data/resa_full/dev/oracle_bindings.json`. Command role `dev`.

Allowed measurements:

1. Injection-path map for `gated_residual`, `cross_attention`, `kv_prefix`.
2. Direct output-space algebra canary on one O1 target: `lm_head(h)`,
   `lm_head(h+V)`, `lm_head(h-V)` with no extra transformer block.
3. O1-only scale-response on the sealed grid below.
4. Precision diagnostic at MPS float16, CPU float32, and MPS float32 if
   supported without fallback. CPU fallback is forbidden when MPS is requested.
5. Tokenizer/fixture audit of cue IDs 8–15 and answer IDs 24–31, plus
   construction (not qualification use) of printable nonce strings.
6. Geometry interpretation of the existing KeyGeometry FAIL. `P_sep` stays off.
7. Invariant re-checks listed in the D01 prompt.

# Sealed O1 scale grid (written before execution; not adaptive)

Exact finite logarithmic-range grid including the frozen F02 scale 50 and
substantially smaller magnitudes. **No values may be inserted after viewing
results.**

```
0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0
```

O1 only (not O2). Interface for the scale sweep: `gated_residual` (direct
last-hidden residual; matches the algebra canary). Scale 50 repeats the sealed
F02 setting as a diagnostic replicate and does not replace the FAIL record.

This grid cannot become the frozen F02 configuration without a later reviewed
qualification step.

# Printable nonce strings (constructed, not used for qualification)

These strings will be encoded only to record token lengths. They are not O1/O2
cues and are not a replacement fixture.

```
resa-d01-nonce-00
resa-d01-nonce-01
resa-d01-nonce-02
resa-d01-nonce-03
resa-d01-nonce-04
resa-d01-nonce-05
resa-d01-nonce-06
resa-d01-nonce-07
```

# Static injection-path map (code inspection; shapes confirmed at runtime)

Qwen3ForCausalLM @ transformers 5.16.1:

```
input_ids [1, T] long
  -> embed_tokens [1, T, 1024]
  -> 28 decoder layers
  -> RMSNorm (model.norm)                    # FINAL NORM
  -> last_hidden_state h [1, T, 1024]        # FrozenDecoder.forward tap
  -> lm_head (tied to embed_tokens, no bias) # decode_logits
  -> logits [1, T, 151936]
```

`gated_residual` / `cross_attention`: query = `h[:, -1, :]` **after** final
RMSNorm. Memory value is added in that post-norm residual space. No further
transformer block or RMSNorm occurs. `lm_head` is applied to the injected
hidden.

`kv_prefix`: occupied V rows are prepended as `inputs_embeds` **before** all
28 layers and the final RMSNorm, then the transformer is re-run. Prefix
positions are dropped before `lm_head`.

# Resource

Local workstation, $0/h. Stage A remaining $25. No rental GPU. Diagnostic
artifacts only under `artifacts/resa_full/F02_diag_qwen_injection_001/`.

# Evidence boundary

D01 is exploratory engineering autopsy. Conclusions may be one or more of
`PAYLOAD_DIRECTION_FAILURE`, `INJECTION_LOCATION/NORM_FAILURE`,
`SCALE_SATURATION`, `PRECISION_FAILURE`, `FIXTURE/TOKENIZER_WARNING`,
`MULTIPLE`, `UNRESOLVED`. They do not change F02 status or authorize F03.
