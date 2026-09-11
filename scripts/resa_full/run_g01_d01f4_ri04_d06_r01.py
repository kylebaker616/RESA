#!/usr/bin/env python3
"""G01-D01F4-RI04-D06-R01 independent confirmation of frozen OBJ0-C320."""

from __future__ import annotations

import argparse

from pom_resa_full.g01_d01f4_ri04_d06_r01_run import run_g01_d01f4_ri04_d06_r01

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--infrastructure-recovery",
        action="store_true",
        help="Orchestration-only resume after infrastructure loss",
    )
    args = parser.parse_args()
    result = run_g01_d01f4_ri04_d06_r01(infrastructure_recovery=bool(args.infrastructure_recovery))
    print(f"Primary: {result['primary']}")
    raise SystemExit(0)
