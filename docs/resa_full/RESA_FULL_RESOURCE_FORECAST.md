# RESA-Full Stage B resource forecast

Binding forecast is the Qwen3-0.6B F02-R01 repaired reader
(selected addresser `cosine_top1_v1`). Historical F02 Qwen FAIL
throughput remains autopsy-only. Tiny-GPT2 F02 remains canary-only.
Evidence class: exploratory engineering.
Dollar ceilings still bind rental spend.
Local workstation charged rate is $0/h.

## Measured inputs

- F02-R01 repaired reader throughput (mps float16): `22.3631` examples/s.
- F02-R01 Qwen tokens/s: `22.36` over `8` timed probes.
- F02-R01 Qwen wall time: `40.605066` s.
- F02-R01 Qwen accelerator time: `40.605066` s.
- F02-R01 Qwen peak allocation: `1168.64` MiB.
- F00 Qwen3-0.6B MPS float16 sidecar: `16.2423` examples/s.
- F00 tokens/s: `1039.51`.
- Historical F02 Qwen FAIL reader throughput: `23.6074` examples/s (not binding).
- Historical tiny-GPT2 F02 CPU reader throughput: `1514.8049` examples/s (not binding).
- Quoted / charged rental rate: `$0.00 / hour` (local).
- Writer-training throughput remains estimated until the first F03 training
  microbenchmark. Stage B hours below use the F00 sidecar-gradient rate as a
  conservative proxy. Learned-writer throughput is not measured in F02-R01.

## Stage B authorization

- Cumulative rental ceiling: `$60.00`
- Binding accelerator-hour ceiling at $0/h: `60.0` h.
- Provisional 60 h; dollar ceiling does not bind hours at $0/h.
- Planned F03–F04 examples (conservative development): `80000`
- Estimated 0.6B-class wall time at F00 sidecar throughput: `1.368171` h
- Estimated rental USD: `$0.00`

## Acceptance

Stage B is accepted on the Qwen3-0.6B F02-R01 repaired reader path.
Stage A residual is unused by this local qualification.
Stage B ceilings remain $60 cumulative rental and 60 accelerator-hours.
If a rental GPU is attached, recompute hours as
`ceiling_usd / quoted_usd_per_hour` and keep min(that, 60 h).

This forecast does not execute F03, train E, or activate P_sep.
It does not change the pinned Qwen3-0.6B revision.
