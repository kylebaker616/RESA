#!/usr/bin/env python3
"""G01-D01F4-RI04-D04 binding-conditional composed reader qualification."""

from __future__ import annotations

from pom_resa_full.g01_d01f4_ri04_d04_run import run_g01_d01f4_ri04_d04

if __name__ == "__main__":
    result = run_g01_d01f4_ri04_d04()
    print(f"Primary: {result['primary']}")
    raise SystemExit(0)
