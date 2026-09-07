#!/usr/bin/env python3
"""G01-D01F4-RI04-D06 direct M=1 semantic construction localization."""

from __future__ import annotations

from pom_resa_full.g01_d01f4_ri04_d06_run import run_g01_d01f4_ri04_d06

if __name__ == "__main__":
    result = run_g01_d01f4_ri04_d06()
    print(f"Primary: {result['primary']}")
    raise SystemExit(0)
