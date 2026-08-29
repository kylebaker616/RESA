# RESA-Full Stage B resource forecast

Accepted F02 forecast for Stage B (F03–F04).
Evidence class: exploratory engineering.
Dollar ceilings still bind rental spend.
Local workstation charged rate is $0/h.

## Measured inputs

- F02 reader-path throughput (tiny GPT-2 CPU): `1514.8049` examples/s.
- F02 tokens/s: `1514.80` over `8` timed probes.
- F00 Qwen3-0.6B MPS float16: `16.2423` examples/s.
- F00 tokens/s: `1039.51`.
- Quoted / charged rental rate: `$0.00 / hour` (local).

## Stage B authorization

- Cumulative rental ceiling: `$60.00`
- Binding accelerator-hour ceiling at $0/h: `60.0` h.
- Provisional 60 h; dollar ceiling does not bind hours at $0/h.
- Planned F03–F04 examples (conservative development): `80000`
- Estimated 0.6B-class wall time at F00 throughput: `1.368171` h
- Estimated rental USD: `$0.00`

## Acceptance

Stage B is accepted. Stage A residual is unused by this local F02 run.
Stage B ceilings remain $60 cumulative rental and 60 accelerator-hours.
If a rental GPU is attached, recompute hours as
`ceiling_usd / quoted_usd_per_hour` and keep min(that, 60 h).

This forecast does not authorize F05–F13 spend, rental GPUs,
or backbone changes.
