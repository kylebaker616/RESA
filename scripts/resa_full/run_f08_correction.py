#!/usr/bin/env python3
"""F08 external-review F-off fallback. Does not rerun F08 or implement P-F09."""

from __future__ import annotations

from pom_resa_full.f08_correction import main

if __name__ == "__main__":
    raise SystemExit(main())
