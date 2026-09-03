#!/usr/bin/env python3
"""G01-D01F4-RI03-D02-R01 functional real-prefill K/V memory qualification."""

from __future__ import annotations

from pom_resa_full.g01_d01f4_ri03_d02_r01_run import run_g01_d01f4_ri03_d02_r01

if __name__ == "__main__":
    result = run_g01_d01f4_ri03_d02_r01()
    print(f"Primary: {result['primary']}")
    raise SystemExit(0)
