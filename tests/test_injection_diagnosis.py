from __future__ import annotations

import re

import pytest

from pom_resa_full.eval.injection_diagnosis import (
    PRINTABLE_NONCE_STRINGS,
    SEALED_VALUE_SCALE_GRID,
    classify_decoded_token,
)
from pom_resa_full.f02_diag_d01 import run_d01
from pom_resa_full.paths import artifacts_dir, repo_root


def test_sealed_scale_grid_matches_decision_record() -> None:
    text = (
        repo_root()
        / "docs"
        / "resa_full"
        / "DR-2026-08-29-RESA-FULL-002_Qwen_Reader_Injection_Diagnosis.md"
    ).read_text(encoding="utf-8")
    match = re.search(r"```\n([0-9., ]+)\n```", text)
    assert match is not None
    recorded = tuple(float(x.strip()) for x in match.group(1).split(",") if x.strip())
    assert recorded == SEALED_VALUE_SCALE_GRID
    assert 50.0 in SEALED_VALUE_SCALE_GRID
    assert min(SEALED_VALUE_SCALE_GRID) <= 0.01


def test_printable_nonces_match_decision_record() -> None:
    text = (
        repo_root()
        / "docs"
        / "resa_full"
        / "DR-2026-08-29-RESA-FULL-002_Qwen_Reader_Injection_Diagnosis.md"
    ).read_text(encoding="utf-8")
    for nonce in PRINTABLE_NONCE_STRINGS:
        assert nonce in text
    assert len(PRINTABLE_NONCE_STRINGS) == 8


def test_d01_refuses_to_overwrite_qwen_fail_artifacts() -> None:
    cfg = repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b.yaml"
    with pytest.raises(RuntimeError, match="must not overwrite"):
        run_d01(config_path=cfg, out_dir=artifacts_dir() / "F02_qwen06b")


def test_token_classifier_labels() -> None:
    special = {0, 1}
    assert "special" in classify_decoded_token(0, "<s>", special)
    assert "empty" in classify_decoded_token(3, "", set())
    assert "whitespace" in classify_decoded_token(4, " ", set())
    assert "byte-like" in classify_decoded_token(5, "<0x0A>", set())
    assert "ordinary" in classify_decoded_token(24, "hello", set())
