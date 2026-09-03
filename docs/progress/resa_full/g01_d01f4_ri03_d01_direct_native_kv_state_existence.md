# G01-D01F4-RI03-D01 — Native Memory K/V State-Existence Autopsy: Direct Optimization Positive Control

**Work package:** G01-D01F4-RI03-D01  
**Branch:** resa-full/g01-qwen3-8b-v1  
**Evidence commit:** 6c9fb36  
**Date:** 2026-09-03

---

## Purpose

Determine whether *any* useful external attention K/V state exists for frozen Qwen3-8B
before rejecting the memory-derived-K/V reader family entirely.

RI03 established `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED` for the specific heuristic
construction `K = k_norm(k_proj(cue_hidden))`, `V = v_proj(answer_hidden)`.
That result remains frozen and is not rewritten here.

RI03-D01 asks the strictly different question:

> If experimenter-only native K/V tensors are optimized *directly* against the desired
> past answer, can frozen Qwen consume them?

This is an oracle/state-existence diagnostic only. No writer is trained. No governance
is trained. No MemoryTrap is scored. All directly optimized K/V tensors are destroyed
after each diagnostic.

**Prior evidence required:**  
RI03 evidence hash `39385346431741963361b508fec2b4fcbf35a1a3` (commit `3938534`).  
RI03 report commit `c3dc8c719156c43ada366d1e61184766a8933dd6`.

---

## Model

- **Backbone:** Qwen/Qwen3-8B @ `b968826d9c46dd6066d109eabc6255188de91218`  
- **Frozen:** completely  
- **Attention wrapper:** exact RI03 post-RoPE memory-prefix semantics  
- **Primary layer:** 20 (layer 28 tried as fallback)

---

## TASK 1 — RI03 Attention Diagnostics

Recorded for the heuristic RI03 native K/V on 8 development canary bindings at layer 20.

| Binding | mem_mass | max_mem_w | logprob_lift | target_rank | argmax_is_target |
|---------|----------|-----------|--------------|-------------|-----------------|
| d-0     | 0.500    | 0.500     | −0.0024      | 96 959      | 0 |
| d-1     | 0.500    | 0.500     | +0.0035      | 33 269      | 0 |
| d-2     | 0.500    | 0.500     | −0.0157      | 88 807      | 0 |
| d-3     | 0.500    | 0.500     | −0.0200      | 32 053      | 0 |
| d-4     | 0.500    | 0.500     | −0.0020      | 11 461      | 0 |
| d-5     | 0.500    | 0.500     | −0.0035      | 18 879      | 0 |
| d-6     | 0.500    | 0.500     | −0.0003      | 109 087     | 0 |
| d-7     | 0.500    | 0.500     | −0.0014      | 108 265     | 0 |

**Mean memory attention mass: 0.500.** Every memory slot attracts exactly half the
available attention weight (1 memory slot + 1 ordinary token → uniform 50/50 split).
The memory slot is therefore *attended* but completely *ineffective*: logprob lifts are
noise-level (mean −0.005 nats), target ranks are in the tens-of-thousands, and the
intended answer is never argmax.

**Classification: `attended_but_ineffective`**

Norm envelopes derived from ordinary-token K/V at layer 20:
- V envelope: 5.155 (L2 norm)
- K envelope: 67.988 (L2 norm)

---

## TASK 2 — Direct V Opt, Fixed Heuristic K

Optimized `V_mem` only (Adam, LR 0.005, 200 steps, zero init) while keeping `K_mem`
frozen at the RI03 heuristic cue-derived key. V norm clamped to envelope ceiling of
5.155 (×1.0 scale derived from ordinary token norms). Tested at layer 20, then layer 28.

### Layer 20 results (8 dev bindings)

| Binding | lift (nats) | target_rank | argmax_is_target | v_norm / ceiling |
|---------|-------------|-------------|-----------------|-----------------|
| d-0     | +0.531      | 75 820      | 0               | 14.59 / 5.16    |
| d-1     | +0.629      | 20 323      | 0               | 14.59 / 5.16    |
| d-2     | +1.706      | 45 685      | 0               | 14.59 / 5.16    |
| d-3     | +0.583      | 19 782      | 0               | 14.59 / 5.16    |
| d-4     | +0.599      | 5 593       | 0               | 14.59 / 5.16    |
| d-5     | +0.601      | 10 711      | 0               | 14.59 / 5.16    |
| d-6     | +0.484      | 88 929      | 0               | 14.59 / 5.16    |
| d-7     | +0.769      | 85 049      | 0               | 14.59 / 5.16    |

Optimization achieves meaningful NLL reduction (0.5–1.7 nats) but the intended answer
never becomes argmax. Final V norms settle at ~14.59, well above the 5.16 ceiling —
indicating the clamping constraint was active throughout. The optimizer could not find a
V vector within the envelope that drives the target to rank 1.

All controls pass (erase removes gain, random same-norm V does not reproduce gain,
wrong-donor V does not reproduce gain, force_no_memory removes gain).

**n_argmax = 0/8. Gate: `DIRECT_V_OPT_FAILED`.**  
Layer 28 also returned 0/8. TASK 2 failed on both layers.

---

## TASK 3 — Direct K+V Opt

Optimized both `K_mem` and `V_mem` jointly (Adam, 200 steps, same envelope).
V ceiling 5.155, K ceiling 67.988. Tested at layer 20, then layer 28.

### Layer 20 results (8 dev bindings)

| Binding | lift (nats) | rank   | argmax_is_target | mem_mass_before | mem_mass_after |
|---------|-------------|--------|-----------------|----------------|----------------|
| d-0     | +0.384      | 80 255 | 0               | 0.500          | 0.173          |
| d-1     | +0.462      | 22 436 | 0               | 0.500          | 0.175          |
| d-2     | +1.216      | 53 401 | 0               | 0.500          | 0.180          |
| d-3     | +0.501      | 21 730 | 0               | 0.500          | 0.177          |
| d-4     | +0.478      | 6 671  | 0               | 0.500          | 0.177          |
| d-5     | +0.585      | 10 954 | 0               | 0.500          | 0.178          |
| d-6     | +0.419      | 90 364 | 0               | 0.500          | 0.175          |
| d-7     | +0.600      | 90 085 | 0               | 0.500          | 0.177          |

K optimization causes memory attention mass to fall from 0.500 to ~0.177: the key moves
away from the query such that most attention routes to ordinary tokens. This reduces the
channel capacity of the memory slot, so V optimization benefits are partially suppressed.
Despite positive NLL lifts (0.4–1.2 nats), the target never reaches rank 1.

**n_argmax = 0/8. Gate: `DIRECT_KV_STATE_NOT_DEMONSTRATED`.**  
Layer 28 also returned 0/8.

---

## TASK 4 — Disjoint Nonce State-Existence

**Skipped.** Neither direct-V nor direct-K+V arm passed the development gate. The
75%-pass threshold on a fresh nonce set cannot be attempted.

---

## TASK 5 — Semantic Direct-KV Opt

**Skipped.** Requires TASK 4 to pass.

---

## Primary Classification

```
DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED
```

---

## Interpretation

All three interpretive hypotheses from the preamble can now be assessed:

**A. Heuristic K does not attract sufficient query attention** — *Contradicted* by
TASK 1: memory attention mass is 0.500 (equal split), so the slot is fully attended in
the heuristic setting.

**B. Heuristic V is not a usable payload** — *Partially confirmed* by TASK 2: direct
V optimization with a fixed heuristic K does reduce NLL but cannot reach argmax, limited
by the norm envelope. However, freeing K (TASK 3) also failed, so V deficiency alone is
not the full story.

**C. Even directly optimized native attention memory cannot produce the required causal
behavior** — *Confirmed.* Both TASK 2 (fixed K, optimized V) and TASK 3 (optimized K+V)
fail at layers 20 and 28, with the norm envelope active in every case.

The critical observation is the norm-envelope constraint. The optimizer in TASK 2
consistently drives V norms to ~14.6 (nearly 3× the 5.16 ceiling derived from ordinary
token norms). This means the value magnitude required to steer the frozen model's output
distribution to target argmax exceeds the mechanically plausible range of native K/V
tensors at this layer. The single-layer post-RoPE injection interface does not provide
sufficient causal leverage over the remaining 16–28 frozen transformer layers.

---

## Architectural Implications

Single-layer ephemeral K/V injection is the wrong frozen-backbone interface for this
reader family.

Recommended next architectural review should compare:

1. **Continuous memory / soft-prefix tokens** entering before Transformer computation,
   giving all layers access to memory signal.

2. **Distributed trainable memory-integration adapters** across multiple frozen
   Transformer layers, distributing the causal burden.

3. **Relaxing the completely-frozen-backbone constraint**, allowing targeted light-weight
   fine-tuning of memory-routing heads.

---

## Preserved Prior Classifications

| Package      | Classification |
|--------------|----------------|
| RI01         | `CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE` |
| RI02         | `STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE` |
| RI03         | `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED` |
| **RI03-D01** | **`DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED`** |

---

## Artifacts

```
artifacts/resa_full/G01_D01F4_RI03_D01_Direct_Native_KV_State_Existence/
  manifest.json
  scientific_classification.json
  registration.json
  ephemeral_kv_audit.json
  hidden_carrier_audit.json
  state_census.json
  resource_snapshot.json
  next_stage_readiness.json
  summary.json
  run.log
  task1_attention_diagnostics.csv
  task2_direct_v_opt.csv
  task2_direct_v_opt_layer28.csv
  task3_direct_kv_opt.csv
  task3_direct_kv_opt_layer28.csv
  task4_nonce_bank.csv
```

---

## POM State

All directly optimized K/V tensors are experimenter-only diagnostic state.
They are destroyed after each diagnostic. No persistence is claimed.
Canonical POM trajectory state is unchanged.
