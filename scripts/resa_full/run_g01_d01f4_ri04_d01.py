#!/usr/bin/env python3
"""G01-D01F4-RI04-D01 continuous memory token compiler autopsy."""

from __future__ import annotations

from pom_resa_full.g01_d01f4_ri04_d01_run import run_g01_d01f4_ri04_d01

if __name__ == "__main__":
    result = run_g01_d01f4_ri04_d01()
    print(f"Primary: {result['primary']}")
    raise SystemExit(0)
