"""Hash governing source documents into a machine-readable inventory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pom_resa_full.paths import repo_root
from pom_resa_full.telemetry.artifact_manifest import file_record, write_json

# Authoritative SHA-256 values from the 2026-08-28 governing bundle (SHA256SUMS.txt).
EXPECTED_SOURCE_SHA256 = {
    "docs/POM_Core_Continuity_Architecture_v0.3.1.docx": (
        "4cc69d9686608a9abd231ac5cfc32a57c32d3388c6c5a87b5c2fab7aee7525a5"
    ),
    "docs/POM_RESA_Architecture_and_Experimental_Specification_v0.1.6.docx": (
        "ac9b49cf6e1d3f72329f42210717def23e1d716c93731d4fc1c48b958c0fdb31"
    ),
    "docs/POM_Memory_Lifecycle_Benchmark_v0.1.2.md": (
        "575825711b56bf19956823a5c6917975b88b564294f1d11152ede815003b3041"
    ),
    "docs/POM_MoNe_POM_Qualification_Protocol_v0.1.md": (
        "b777e50d5ad452024c41d86c85055a60787f8852051a3e7737f961435668b146"
    ),
    "docs/POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0.docx": (
        "03716831e9094780bad878967b94d6cf4beffa1f69009ff72f5ad2cd86a6d49e"
    ),
    "docs/DR-2026-08-28-RESA-FULL-001_Integrated_Memory_Chassis_Track.md": (
        "2c4b53458c152e97c3e7fe19831f7512e25ab36a5d258c1aed13c7c1130b4d06"
    ),
    "docs/POM_RESA_Full_Milestone_Report_Template_v0.1.0.md": (
        "e49963e444e9e9ea42789edc6d9a84bec6729ad3b7683a8da6931c6a006ca342"
    ),
    "docs/POM_RESA_Full_Cursor_Implementation_Prompts_v0.1.0.md": (
        "d36aface14d50df60a4bfe81458111bc6845725ea8c66958781af9377d127f3a"
    ),
}

WORKING_COPIES = [
    "docs/POM_Core_Continuity_Architecture_v0.3.1.md",
    "docs/POM_RESA_Architecture_and_Experimental_Specification_v0.1.6.md",
    "docs/POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0.md",
]

# Markdown working-copy hashes. These are NOT substitutes for the DOCX pins above.
EXPECTED_WORKING_COPY_SHA256 = {
    "docs/POM_Core_Continuity_Architecture_v0.3.1.md": (
        "f35ec89d10106747cecc4070349062a9a7e057c5daa037f69715d4f6ebc1e75f"
    ),
    "docs/POM_RESA_Architecture_and_Experimental_Specification_v0.1.6.md": (
        "b8b018f115c0da78f5568e404570403175c5ad2dc54d775250c048fb7589b9a9"
    ),
    "docs/POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0.md": (
        "a1d312750a827036df817c6d958b8cf6525f6ece5b6245d32c74bfe25b93f9ee"
    ),
}

ROLE_AUTHORITATIVE = "authoritative"
ROLE_WORKING_COPY = "working_copy"

# Stem -> authoritative path for the three DOCX sources that have Markdown copies.
DOCX_WORKING_PAIRS: tuple[tuple[str, str], ...] = (
    (
        "docs/POM_Core_Continuity_Architecture_v0.3.1.docx",
        "docs/POM_Core_Continuity_Architecture_v0.3.1.md",
    ),
    (
        "docs/POM_RESA_Architecture_and_Experimental_Specification_v0.1.6.docx",
        "docs/POM_RESA_Architecture_and_Experimental_Specification_v0.1.6.md",
    ),
    (
        "docs/POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0.docx",
        "docs/POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0.md",
    ),
)


def inventory_sources(root: Path | None = None) -> dict[str, Any]:
    repo = root or repo_root()
    authoritative: list[dict[str, Any]] = []
    mismatches: list[str] = []
    missing: list[str] = []
    for rel, expected in EXPECTED_SOURCE_SHA256.items():
        path = repo / rel
        if not path.is_file():
            missing.append(rel)
            authoritative.append(
                {
                    "path": rel,
                    "present": False,
                    "expected_sha256": expected,
                    "role": ROLE_AUTHORITATIVE,
                }
            )
            continue
        record = file_record(path, git_tracked=True)
        record["path"] = rel
        record["present"] = True
        record["expected_sha256"] = expected
        record["matches_expected"] = record["sha256"] == expected
        record["role"] = ROLE_AUTHORITATIVE
        if not record["matches_expected"]:
            mismatches.append(rel)
        authoritative.append(record)
    working: list[dict[str, Any]] = []
    for rel in WORKING_COPIES:
        path = repo / rel
        if path.is_file():
            record = file_record(path, git_tracked=True)
            record["path"] = rel
            record["role"] = ROLE_WORKING_COPY
            expected_working = EXPECTED_WORKING_COPY_SHA256.get(rel)
            if expected_working is not None:
                record["expected_sha256"] = expected_working
                record["matches_expected"] = record["sha256"] == expected_working
            working.append(record)
    return {
        "authoritative": authoritative,
        "working_copies": working,
        "missing": missing,
        "mismatches": mismatches,
        "all_authoritative_present": not missing,
        "all_authoritative_match": not missing and not mismatches,
    }


def write_source_inventory(path: Path | None = None) -> Path:
    repo = repo_root()
    destination = path or (repo / "docs" / "resa_full" / "source_hashes.json")
    write_json(destination, inventory_sources(repo))
    return destination


def format_milestone_source_hash_block() -> str:
    """Milestone-report lines that cannot confuse DOCX pins with Markdown copies."""
    lines = ["Authoritative sources (frozen DOCX / registered files):"]
    for rel, expected in EXPECTED_SOURCE_SHA256.items():
        lines.append(f"- `{rel}` SHA-256: {expected} (authoritative)")
    lines.append("Markdown working copies (derived; not substitutes for the DOCX pins):")
    for rel, expected in EXPECTED_WORKING_COPY_SHA256.items():
        lines.append(f"- `{rel}` SHA-256: {expected} (working copy)")
    return "\n".join(lines) + "\n"


class SourceLabelError(ValueError):
    """A report labeled a working-copy hash as an authoritative source."""


def validate_report_source_labels(text: str) -> None:
    """Fail closed if a working-copy hash is printed under an authoritative DOCX label.

    Historical F04 labeled Markdown hashes with the spec stem and no ``.md`` /
    ``working copy`` marker. Future reports must not repeat that.
    """
    for docx_rel, md_rel in DOCX_WORKING_PAIRS:
        stem = Path(docx_rel).stem
        md_hash = EXPECTED_WORKING_COPY_SHA256[md_rel]
        docx_hash = EXPECTED_SOURCE_SHA256[docx_rel]
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if md_hash not in line:
                continue
            labeled_docx = ".docx" in line.lower() or (
                stem in line and ".md" not in line and "working copy" not in line.lower()
            )
            if labeled_docx:
                raise SourceLabelError(
                    f"working-copy hash {md_hash} printed under authoritative label "
                    f"for {stem}; expected {docx_hash} from {docx_rel}"
                )
