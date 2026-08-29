# RESA-Full Stage B resource forecast

Binding forecast is the Qwen3-0.6B F02 reader qualification
(external-review correction). The tiny-GPT2 F02 forecast remains
historical engineering-canary evidence only.
Evidence class: exploratory engineering.
Dollar ceilings still bind rental spend.
Local workstation charged rate is $0/h.

## Measured inputs

- F02 Qwen3-0.6B reader-path throughput (mps float16): `23.6074` examples/s.
- F02 Qwen tokens/s: `23.61` over `8` timed probes.
- F02 Qwen wall time: `46.824627` s.
- F02 Qwen accelerator time: `46.824627` s.
- F02 Qwen peak allocation: `8.62` MiB.
- F00 Qwen3-0.6B MPS float16 sidecar: `16.2423` examples/s.
- F00 tokens/s: `1039.51`.
- Historical tiny-GPT2 F02 CPU reader throughput: `1514.8049` examples/s (not binding).
- Quoted / charged rental rate: `$0.00 / hour` (local).
- Writer-training throughput is an estimate until F03's first training microbenchmark.
  Stage B hours below use the F00 sidecar-gradient rate as a conservative proxy.

## Stage B authorization

- Cumulative rental ceiling: `$60.00`
- Binding accelerator-hour ceiling at $0/h: `60.0` h.
- Provisional 60 h; dollar ceiling does not bind hours at $0/h.
- Planned F03–F04 examples (conservative development): `80000`
- Estimated 0.6B-class wall time at F00 sidecar throughput: `1.368171` h
- Estimated rental USD: `$0.00`

## Acceptance

Stage B is **not** accepted from this run: Qwen reader qualification
did not SELECTIVE_PASS. Measured throughput is recorded for autopsy only.
Do not train the episodic writer until a Qwen SELECTIVE_PASS exists.
