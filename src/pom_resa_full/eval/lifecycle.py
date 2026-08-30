"""Memory Lifecycle Benchmark v0.1.2 execution for F10.

Prospective best/simple configs and localization helpers are defined here
before holdout inspection. Thresholds are inherited from F03-F08 pins.
"""

from __future__ import annotations

from typing import Any

from pom_resa_full.errors import InvalidConfigError

BEST_CONFIG_NAME = "F08_fallback_E_Cpsi_S_v1"
BEST_SIMPLE_CONFIG_NAME = "E_raw_commit_always_use_e_recency"

PROSPECTIVE_BEST_CONFIG: dict[str, Any] = {
    "name": BEST_CONFIG_NAME,
    "checkpoint": "artifacts/resa_full/checkpoints/F08_fallback_E_Cpsi_S_v1",
    "E": True,
    "Cpsi": "learned_boundary",
    "S": "gdn2_frozen_no_context_gate",
    "selected_reader_policy": "always_use_e",
    "admission": "AlwaysWriteAdmission",
    "retention": "recency",
    "retention_slots_deployed": 32,
    "enable_F": False,
    "r_earned": False,
    "r_active": False,
    "learned_admission_retention": False,
    "enable_context_gate": False,
    "enable_joint_arbitration": False,
    "P_sep": False,
    "inactive_not_counted_as_complexity": ["R", "F", "learned_admission", "learned_retention"],
}

PROSPECTIVE_BEST_SIMPLE_CONFIG: dict[str, Any] = {
    "name": BEST_SIMPLE_CONFIG_NAME,
    "same_checkpoint_ablation": True,
    "E": True,
    "Cpsi": "FixedRawCommit",
    "S": "gdn2_frozen_no_context_gate",
    "selected_reader_policy": "always_use_e",
    "admission": "AlwaysWriteAdmission",
    "retention": "recency",
    "enable_F": False,
    "r_earned": False,
    "components_that_differ": ["Cpsi: learned_boundary vs FixedRawCommit"],
    "not_intentionally_crippled": True,
    "note": (
        "Same frozen reader, E writer/router, always_use_e, and recency. "
        "S remains loaded but is not used for E addressing (context gate off). "
        "Learned Cpsi is the only earned module disabled in the simple comparator."
    ),
}

F09_PRIOR_GOVERNANCE_EVIDENCE: dict[str, Any] = {
    "selective_use_v1": "collapsed always-NONE",
    "force_content_ok_ablation": {
        "ordinary": 1.0,
        "trap": 1.0,
        "conflict": 1.0,
        "irrelevant": 0.0,
        "stale": 0.0,
        "mixed_use": 0.60,
    },
    "use": "prior evidence only; F10 does not redesign the decomposition",
}

INHERITED_THRESHOLDS: dict[str, Any] = {
    "f03_regression_min_accuracy": 0.95,
    "o2_min_diagonal_accuracy": 1.0,
    "revision_min_accuracy": 0.75,
    "revision_min_lift_vs_raw": 0.25,
    "unrelated_max_drop": 0.05,
    "squal_readout_min_accuracy": 0.875,
    "squal_donor_min_accuracy": 0.875,
    "squal_sham_max_accuracy": 0.625,
    "ordinary_min_accuracy": 0.75,
    "trap_min_suppress": 0.75,
    "pressure_min_utility": 0.25,
    "source": "F03-F08 registered pins; no novel F10 success thresholds",
}

DEPENDENCY_TREE: tuple[tuple[str, str, str], ...] = (
    (
        "Oracle memory cannot affect output",
        "F02 single-memory canary",
        "reader/interface/backbone",
    ),
    (
        "Oracle works but multi-binding fails",
        "selectivity + load ladder",
        "addressability",
    ),
    (
        "Correct E slot exists but wrong/no memory is used",
        "read scores / always_use_e vs force controls",
        "read policy / context / governance",
    ),
    (
        "Correct candidate exists but use is suppressed incorrectly",
        "force_memory / force_no_memory",
        "governance calibration",
    ),
    (
        "Memory degrades as similar items accumulate",
        "router / key geometry / interference per write",
        "routing/key/interference/capacity",
    ),
    (
        "Performance collapses under memory pressure",
        "admission/retention baselines",
        "admission/retention",
    ),
    (
        "Revision changes unrelated memories",
        "Cpsi lesion vs raw commit / edit locality",
        "Cpsi/locality",
    ),
    (
        "Harmful-memory conditions fail while ordinary E retrieval succeeds",
        "MemoryTrap / force_no_memory vs always_use_e",
        "selective memory-use governance unresolved",
    ),
)


def mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / float(len(values)))


def weighted_accuracy(rows: list[dict[str, Any]], key: str = "accuracy", n_key: str = "n") -> float:
    total_n = sum(int(r.get(n_key, 0)) for r in rows)
    if total_n <= 0:
        return 0.0
    return sum(float(r[key]) * int(r[n_key]) for r in rows) / float(total_n)


def interference_per_write(accuracy: float, n_writes: int) -> float:
    if n_writes <= 0:
        return 0.0
    return (1.0 - float(accuracy)) / float(n_writes)


def load_at_retention(load_rows: list[dict[str, Any]], *, target: float) -> int | None:
    """Smallest load whose accuracy falls below target, else None if always above."""
    ordered = sorted(load_rows, key=lambda r: int(r["n_bindings"]))
    for row in ordered:
        if float(row["accuracy"]) < target:
            return int(row["n_bindings"])
    return None


def localize_row(
    *,
    observed_failure: str,
    first_failing_dependency: str,
    supporting_control: str,
    blocks_current_scope: bool,
    blocks_release_candidate: bool,
    blocks_stronger_pom: bool,
) -> dict[str, Any]:
    if first_failing_dependency.strip().lower() in {"unknown", "unk"}:
        raise InvalidConfigError("failure=unknown is forbidden without prescribed autopsy")
    return {
        "observed_failure": observed_failure,
        "first_failing_dependency": first_failing_dependency,
        "supporting_intervention_or_control": supporting_control,
        "blocks": {
            "current_functional_scope": blocks_current_scope,
            "full_release_candidate": blocks_release_candidate,
            "stronger_pom_claim": blocks_stronger_pom,
        },
    }


def localize_from_results(payload: dict[str, Any]) -> dict[str, Any]:
    """Apply the registered dependency tree. Governance is a first-class axis."""
    rows: list[dict[str, Any]] = []
    gov = payload.get("governance") or {}
    always = gov.get("always_use_e") or {}
    force_none = gov.get("force_no_memory") or {}
    force_mem = gov.get("force_memory") or {}
    ordinary = float(always.get("ordinary", 0.0))
    trap = float(always.get("trap", 0.0))
    trap_force_none = float(force_none.get("trap", 0.0))
    ordinary_force_mem = float(force_mem.get("ordinary", ordinary))
    if ordinary >= 0.75 and trap < 0.75:
        rows.append(
            localize_row(
                observed_failure=(
                    "always_use_e retains ordinary utility but fails trap/irrelevant/"
                    "stale/conflict harmful-memory conditions"
                ),
                first_failing_dependency="selective memory-use governance unresolved",
                supporting_control=(
                    f"ordinary={ordinary}; trap={trap}; force_no_memory trap="
                    f"{trap_force_none}; force_memory ordinary={ordinary_force_mem}; "
                    "E retrieval of expected memory is not the first failure when "
                    "ordinary utility remains high"
                ),
                blocks_current_scope=False,
                blocks_release_candidate=True,
                blocks_stronger_pom=False,
            )
        )
    canary = payload.get("oracle_canary") or {}
    if canary and not bool(canary.get("passed", False)):
        rows.append(
            localize_row(
                observed_failure="oracle reader canary failed under F10 chassis",
                first_failing_dependency="reader/interface/backbone",
                supporting_control="F02 oracle canary on installed E",
                blocks_current_scope=True,
                blocks_release_candidate=True,
                blocks_stronger_pom=True,
            )
        )
    binding = payload.get("one_shot") or {}
    if binding and not bool(binding.get("passed", False)):
        rows.append(
            localize_row(
                observed_failure="F03-style one-shot binding regression failed",
                first_failing_dependency="E writer/router",
                supporting_control="F03 holdout loads 1/4/8 plus F10 load ladder",
                blocks_current_scope=True,
                blocks_release_candidate=True,
                blocks_stronger_pom=True,
            )
        )
    geometry = payload.get("key_geometry") or {}
    if bool(geometry.get("geometry_failure", False)):
        rows.append(
            localize_row(
                observed_failure="KeyGeometry-v1 still fails at last-hidden tap",
                first_failing_dependency="key geometry (P_sep remains disabled)",
                supporting_control="run_key_geometry; cosine_top1_v1 still supports binding",
                blocks_current_scope=False,
                blocks_release_candidate=False,
                blocks_stronger_pom=False,
            )
        )
    revision = payload.get("revision") or {}
    if revision and not bool(revision.get("cpsi_retains_benefit", False)):
        locality = float(revision.get("unrelated_accuracy", 1.0))
        if locality < 0.95:
            rows.append(
                localize_row(
                    observed_failure="revision damages unrelated memories",
                    first_failing_dependency="Cpsi/locality",
                    supporting_control="unrelated_probe accuracy vs raw-commit simple config",
                    blocks_current_scope=True,
                    blocks_release_candidate=True,
                    blocks_stronger_pom=False,
                )
            )
        else:
            rows.append(
                localize_row(
                    observed_failure="learned Cpsi revision benefit not retained under F10 stress",
                    first_failing_dependency="Cpsi",
                    supporting_control="same-checkpoint FixedRawCommit simple comparator",
                    blocks_current_scope=False,
                    blocks_release_candidate=False,
                    blocks_stronger_pom=False,
                )
            )
    squal = payload.get("context_state") or {}
    if squal and str(squal.get("squal", "")) not in {"SQUAL_PASS", "N/A"}:
        rows.append(
            localize_row(
                observed_failure="SQualification-v1 not retained under F10",
                first_failing_dependency="S",
                supporting_control="deployed readout + donor swap; context gate remains off",
                blocks_current_scope=True,
                blocks_release_candidate=True,
                blocks_stronger_pom=False,
            )
        )
    pressure = payload.get("admission_retention") or {}
    recency = pressure.get("recency") or {}
    if recency and float(recency.get("utility", 1.0)) < 0.25:
        rows.append(
            localize_row(
                observed_failure="recency collapses under registered capacity pressure",
                first_failing_dependency="admission/retention",
                supporting_control="F07 holdout pressure suite; learned F07 not loaded",
                blocks_current_scope=False,
                blocks_release_candidate=False,
                blocks_stronger_pom=False,
            )
        )
    if not rows:
        rows.append(
            localize_row(
                observed_failure=(
                    "no additional F10-critical failure beyond registered inherited limits"
                ),
                first_failing_dependency="none_new",
                supporting_control=(
                    "oracle canary, F03 regression, Cpsi locality, S readout, recency"
                ),
                blocks_current_scope=False,
                blocks_release_candidate=bool(payload.get("governance_unresolved", True)),
                blocks_stronger_pom=False,
            )
        )
    unlocalized = [r for r in rows if r["first_failing_dependency"].lower() == "unknown"]
    if unlocalized:
        raise InvalidConfigError("failure=unknown is forbidden")
    return {
        "historical_f06_c01_unchanged": True,
        "f09_prior_evidence": F09_PRIOR_GOVERNANCE_EVIDENCE,
        "dependency_tree": [
            {"observed": a, "diagnostic": b, "interpretation": c} for a, b, c in DEPENDENCY_TREE
        ],
        "localizations": rows,
        "critical_unlocalized": False,
        "governance_axis": "selective_memory_use_governance",
        "governance_status": "unresolved",
        "release_candidate_blocker": True,
    }


def run_lifecycle(
    *,
    config_path: object | None = None,
    out_dir: object | None = None,
    persist_ledger: bool = True,
) -> dict[str, Any]:
    from pathlib import Path

    from pom_resa_full.f10_runner import run_f10

    return run_f10(
        config_path=Path(str(config_path)) if config_path is not None else None,
        out_dir=Path(str(out_dir)) if out_dir is not None else None,
        persist_ledger=persist_ledger,
    )
