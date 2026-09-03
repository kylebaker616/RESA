#!/usr/bin/env python3
"""G01-D01F4-RI03-D01 Direct Native K/V State-Existence Autopsy."""

from __future__ import annotations

from pom_resa_full.g01_d01f4_ri03_d01_run import run_g01_d01f4_ri03_d01

if __name__ == "__main__":
    result = run_g01_d01f4_ri03_d01()
    print(f"Primary: {result['primary']}")
    raise SystemExit(0)
