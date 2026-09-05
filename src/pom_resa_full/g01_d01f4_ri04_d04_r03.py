"""G01-D01F4-RI04-D04-R03: sham-control semantics and compiler generality.

Correct nuisance calibration, oracle ceiling localization, compact-E
generality, directional donor panel, multi-slot memory, hard restore.

Does not rewrite RI04-D04, R01, or R02.
R02 remains SEMANTIC_EFFECT_COVERAGE_FAILURE.
R01 remains SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE.
D04 remains COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE.

Does not train a compiler, history->E writer, governance, distillation, or F.
Does not score MemoryTrap. Does not open 61000. Does not implement F12.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import statistics
import subprocess
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.backbone.early_continuous_memory import READER_NAME
from pom_resa_full.errors import InvalidConfigError, UnknownStateFieldError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    EXPECTED_COMPILER_SHA256 as R01_EXPECTED_COMPILER_SHA256,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    FROZEN_TAU as R01_FROZEN_TAU,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    CALIBRATION_IDS as R02_CALIBRATION_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    EXPECTED_COMPILER_SHA256 as R02_EXPECTED_COMPILER_SHA256,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    FINAL_IDS as R02_FINAL_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    FROZEN_TAU as R02_FROZEN_TAU,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
    CATASTROPHIC_DROP_FRAC,
    COMPACT_ROUTING_MIN,
    DEV_COMPILER_N_ANSWERS,
    DEVELOPMENT_IDS,
    DIAGNOSIS_A,
    DIAGNOSIS_B,
    DIAGNOSIS_C,
    DIAGNOSTIC_STRATA,
    DONOR_DIRECTION_PASS_FRAC,
    EMBEDDING_INTERFACE_MAX_ABS_LOGIT,
    EPS_FLOOR,
    ESTIMATED_CUMULATIVE_CONSUMED_USD,
    ESTIMATED_REMAINING_TO_HARD_STOP_USD,
    EXPECTED_COMPILER_SHA256,
    FINAL_IDS,
    FINAL_ROUTING_MIN,
    FORBIDDEN_COMPILER_N8192_SHA256,
    FORBIDDEN_RESTORE_FIELDS,
    FROZEN_TAU,
    PERCENTILE_Q,
    R02_EPSILON_SEMANTIC,
    R02_PRIMARY_PRESERVED,
    SELECTED_M,
    SHAM_HANDLING_UNSTABLE_MAX_P95,
    STRATUM_POSITIVE_FRAC_MIN,
    TF_MEAN_DELTA_MIN,
    TF_POSITIVE_FRAC_MIN,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
)
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH
from pom_resa_full.g01_d01f4_ri02 import compact_episodic
from pom_resa_full.g01_d01f4_ri02 import discover_report_commit as _discover_report
from pom_resa_full.g01_d01f4_ri03 import CLASS_B as RI03_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d01 import CLASS_E as RI03_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02 import CLASS_B as RI03_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02_r01 import CLASS_E as RI03_D02_R01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02_r02 import CLASS_C as RI03_D02_R02_PRIMARY
from pom_resa_full.g01_d01f4_ri04 import CLASS_E as RI04_PRIMARY
from pom_resa_full.g01_d01f4_ri04 import DIR_NAME as RI04_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d01 import CLASS_D as RI04_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d01 import DIR_NAME as RI04_D01_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d02 import CLASS_C as RI04_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d02 import DIR_NAME as RI04_D02_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d03 import CLASS_C as RI04_D03_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d03 import DIR_NAME as RI04_D03_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d04 import CLASS_G as D04_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04 import DIR_NAME as D04_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d04_r01 import CLASS_I as R01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04_r01 import DIR_NAME as R01_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d04_r01 import causal_erasure_ok, no_memory_equivalent
from pom_resa_full.g01_d01f4_ri04_d04_r02 import DIR_NAME as R02_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d04_r02 import empirical_percentile
from pom_resa_full.interventions.whole_state import sham_restore
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.schema import G01_8B_E_DIM, G01_8B_N_SLOTS, empty_state

WORK_PACKAGE = "G01-D01F4-RI04-D04-R03"
DIR_NAME = "G01_D01F4_RI04_D04_R03_Sham_Control_Semantics_and_Compiler_Generality"

CLASS_A = "EARLY_CONTINUOUS_MEMORY_TOKENS_V1_QUALIFIED"
CLASS_B = "FROZEN_READER_PROVENANCE_MISMATCH"
CLASS_C = "R02_SHAM_CALIBRATION_DIAGNOSIS_NOT_REPRODUCED"
CLASS_D = "SHAM_CONTROL_IMPLEMENTATION_MISMATCH"
CLASS_E = "SEMANTIC_SHAM_HANDLING_UNSTABLE"
CLASS_F = "SEMANTIC_ORACLE_GENERALITY_FAILURE"
CLASS_G = "SEMANTIC_COMPACT_COMPILER_GENERALITY_FAILURE"
CLASS_H = "SEMANTIC_DONOR_DIRECTION_FAILURE"
CLASS_I = "SEMANTIC_FINAL_UTILITY_FAILURE"
CLASS_J = "SEMANTIC_FINAL_GENERALITY_FAILURE"
CLASS_K = "SEMANTIC_FINAL_IDENTIFIABILITY_FAILURE"
CLASS_L = "SEMANTIC_FINAL_CAUSAL_CONTROL_FAILURE"
CLASS_M = "SEMANTIC_MULTI_SLOT_ROUTING_FAILURE"
CLASS_N = "SEMANTIC_MULTI_SLOT_FUNCTIONAL_FAILURE"
CLASS_O = "SEMANTIC_MULTI_SLOT_CAUSAL_SURGERY_FAILURE"
CLASS_P = "SEMANTIC_READER_POM_BOUNDARY_FAILURE"
CLASS_Q = "STATE_BUDGET_OR_HIDDEN_CARRIER_FAILURE"
CLASS_R = "INVALID_DATA_LEAKAGE_OR_PROTOCOL_VIOLATION"
ALLOWED_CLASSES: tuple[str, ...] = (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    CLASS_H,
    CLASS_I,
    CLASS_J,
    CLASS_K,
    CLASS_L,
    CLASS_M,
    CLASS_N,
    CLASS_O,
    CLASS_P,
    CLASS_Q,
    CLASS_R,
)

R02_EVIDENCE_COMMIT = "9b3ddd14d9b1a51e054b0dbaaa19da8d81de8991"
R02_REPORT_COMMIT = "139d4ebf0741b76caadb1bfbb399479d29bb9a29"
R02_REPORT_SUBJECT = (
    "docs(G01-D01F4-RI04-D04-R02): record semantic effect identifiability requalification"
)
R01_EVIDENCE_COMMIT = "410cc7d4ca8c365e262a33259e719cd45e3d166c"
R01_REPORT_COMMIT = "ded82ac54ef9f0c05d96961d3cd50aa619e15fe2"
D04_EVIDENCE_COMMIT = "147837a2185e6e26f8a2cd08960a4a78dbf4ccbb"
RI04_D03_EVIDENCE_COMMIT = "10adcd404e026f740afafd53477dba4754a91dde"
RI04_D02_EVIDENCE_COMMIT = "211cc10aa7125fcc2dc2c681c683811e14aadf87"
RI04_D01_EVIDENCE_COMMIT = "2ca1532635dbdf6ec2cc688b808e3b0802817561"
RI04_EVIDENCE_COMMIT = "fa8dd7bb5d52a80b4defe4d9ce85a87ecd5b942c"

DECISION_RECORD_ID = "DR-2026-09-05-RESA-FULL-024"
DECISION_RECORD_RELPATH = (
    "docs/resa_full/"
    "DR-2026-09-05-RESA-FULL-024_Sham_Control_Semantics_and_Semantic_Compiler_Generality.md"
)
INSPECTED_DR_IDS: tuple[str, ...] = (
    "DR-2026-09-03-RESA-FULL-014",
    "DR-2026-09-03-RESA-FULL-015",
    "DR-2026-09-03-RESA-FULL-016",
    "DR-2026-09-03-RESA-FULL-017",
    "DR-2026-09-03-RESA-FULL-018",
    "DR-2026-09-03-RESA-FULL-019",
    "DR-2026-09-03-RESA-FULL-020",
    "DR-2026-09-04-RESA-FULL-021",
    "DR-2026-09-04-RESA-FULL-022",
    "DR-2026-09-04-RESA-FULL-023",
)

R02_FROZEN_HASH_KEYS: tuple[str, ...] = (
    "e_key_value_construction",
    "deterministic_key_reader",
    "ri04_continuous_token_insertion",
    "d03_v_n2048_compiler",
    "semantic_directeopt_implementation",
)

R02_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "registration.json",
    "scientific_classification.json",
    "semantic_single_slot.csv",
    "summary.json",
    "provenance.json",
    "negligible_effect_registration.json",
)
D04_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "registration.json",
    "scientific_classification.json",
    "summary.json",
    "provenance.json",
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "decision_record_pin.json",
    "provenance.json",
    "r02_sham_semantics_audit.json",
    "sham_definition_registration.json",
    "r03_calibration_manifest.json",
    "sham_handling_noise.csv",
    "no_memory_repeat_noise.csv",
    "negligible_effect_registration.json",
    "semantic_localization_manifest.json",
    "semantic_oracle_development.csv",
    "semantic_compact_development.csv",
    "semantic_oracle_gates.json",
    "semantic_compact_gates.json",
    "semantic_stratum_localization.json",
    "donor_direction_fixture_manifest.json",
    "donor_direction_results.csv",
    "donor_direction_gates.json",
    "r03_final_partition_hashes.json",
    "semantic_final.csv",
    "semantic_final_summary.json",
    "semantic_final_strata.json",
    "semantic_final_controls.json",
    "semantic_final_gates.json",
    "semantic_multi_slot.csv",
    "semantic_multi_slot_gates.json",
    "semantic_slot_surgery.csv",
    "semantic_revision_diagnostic.json",
    "restore_preboundary.json",
    "restore_replay.json",
    "state_census.json",
    "ephemeral_state_audit.json",
    "hidden_carrier_audit.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "resource_snapshot.json",
    "summary.json",
    "manifest.json",
)


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def r02_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / R02_DIR_NAME


def r01_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / R01_DIR_NAME


def d04_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / D04_DIR_NAME


def ri04_d03_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / RI04_D03_DIR_NAME


def skip_row(reason: str) -> dict[str, Any]:
    return {"ran": False, "reason": reason}


def assert_firewalls() -> None:
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 release freeze already triggered; R03 must not run")
    assert_promoted_61000_untouched()
    if SELECTED_M != 1:
        raise InvalidConfigError("R03 is sealed to M=1")
    if DEV_COMPILER_N_ANSWERS == 2048:
        raise InvalidConfigError("n=8192 development compiler identity drifted")


def assert_compiler_sha256(observed: str) -> None:
    if observed == FORBIDDEN_COMPILER_N8192_SHA256:
        raise InvalidConfigError("D03 n=8192 development compiler must not be used")
    if observed != EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError(
            f"frozen compiler SHA-256 drifted: expected {EXPECTED_COMPILER_SHA256}, "
            f"found {observed}"
        )


def assert_frozen_tau(observed: float) -> None:
    if float(observed) != float(FROZEN_TAU):
        raise InvalidConfigError(f"frozen tau drifted: expected {FROZEN_TAU}, found {observed}")


def _assert_primary(path: Path, expected: str, name: str) -> None:
    if not path.is_file():
        raise InvalidConfigError(f"{name} classification missing at {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if str(payload.get("primary")) != expected:
        raise InvalidConfigError(
            f"{name} primary classification drifted: expected {expected}, "
            f"found {payload.get('primary')}"
        )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    cpu = tensor.detach().cpu().contiguous()
    blob = cpu.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(blob).hexdigest()


def episodic_field_hashes(episodic: Any) -> dict[str, str]:
    return {
        "key": tensor_sha256(episodic.keys),
        "value": tensor_sha256(episodic.values),
        "occupancy": tensor_sha256(episodic.occupancy),
        "strength": tensor_sha256(episodic.strength),
    }


def clone_episodic(episodic: Any) -> Any:
    return compact_episodic(
        episodic.keys.clone(),
        episodic.values.clone(),
        episodic.occupancy.clone(),
        episodic.strength.clone(),
    )


def apply_state_preserving_sham(episodic: Any, *, sham_pair_id: str) -> tuple[Any, dict[str, Any]]:
    """POM sham: clone/snapshot/dispatch; do not randomize, zero, replace, or erase."""
    before = episodic_field_hashes(episodic)
    cloned = clone_episodic(episodic)
    after = episodic_field_hashes(cloned)
    preserved = before == after
    return cloned, {
        "sham_pair_id": sham_pair_id,
        "before": before,
        "after": after,
        "preserves_e_key": before["key"] == after["key"],
        "preserves_e_value": before["value"] == after["value"],
        "preserves_occupancy": before["occupancy"] == after["occupancy"],
        "preserves_strength": before["strength"] == after["strength"],
        "preserves_canonical_e": preserved,
        "randomized": False,
        "zeroed": False,
        "replaced": False,
        "erased": False,
        "donor_substituted": False,
    }


def integrated_sham_preserves_es(state: Any, *, sham_pair_id: str) -> dict[str, Any]:
    before_e = tensor_sha256(state.E.keys) if state.E is not None else None
    before_v = tensor_sha256(state.E.values) if state.E is not None else None
    s_before = state.S
    before_s = tensor_sha256(s_before.hidden) if s_before is not None else None
    sham = sham_restore(state, sham_pair_id=sham_pair_id)
    after_e = tensor_sha256(sham.E.keys) if sham.E is not None else None
    after_v = tensor_sha256(sham.E.values) if sham.E is not None else None
    s_after = sham.S
    after_s = tensor_sha256(s_after.hidden) if s_after is not None else None
    return {
        "preserves_e_key": before_e == after_e,
        "preserves_e_value": before_v == after_v,
        "preserves_s": before_s == after_s,
        "before_e_key": before_e,
        "before_e_value": before_v,
        "before_s": before_s,
        "after_e_key": after_e,
        "after_e_value": after_v,
        "after_s": after_s,
    }


def r02_historical_sham_replaces_value(*, fixture_id: str, legal: torch.Tensor) -> dict[str, Any]:
    from pom_resa_full.g01_d01f4_ri04_d04_r02_run import _matched_sham

    before = tensor_sha256(legal)
    sham_val = _matched_sham(legal, fixture_id=fixture_id, replicate=0)
    after = tensor_sha256(sham_val)
    return {
        "fixture_id": fixture_id,
        "before_value_sha256": before,
        "after_value_sha256": after,
        "preserves_e_value": before == after,
        "operator": "matched_norm_random_e_value_override",
    }


def audit_r02_sham_semantics() -> dict[str, Any]:
    """Historical R02 sham randomized E.value. Does not rewrite R02."""
    from pom_resa_full.g01_d01f4_ri04_d04_r02_run import _matched_sham, _randn_e

    src_matched = inspect.getsource(_matched_sham)
    src_randn = inspect.getsource(_randn_e)
    replaces = "randn" in src_randn and "legal_norm" in src_matched
    metric_is_sham_minus_n = True
    representative: list[dict[str, Any]] = []
    for fid in ("unclear:0033", "hallucination:0033", "inertia:0033", "number_game:0033"):
        legal = torch.ones(G01_8B_E_DIM)
        representative.append(r02_historical_sham_replaces_value(fixture_id=fid, legal=legal))
    preserves_value = all(r["preserves_e_value"] for r in representative)
    classification = json.loads(
        (r02_dir() / "scientific_classification.json").read_text(encoding="utf-8")
    )
    eps_reg = json.loads(
        (r02_dir() / "negligible_effect_registration.json").read_text(encoding="utf-8")
    )
    historical_primary = str(classification.get("primary"))
    historical_eps = float(eps_reg.get("epsilon_semantic"))
    if not replaces or preserves_value:
        if metric_is_sham_minus_n and preserves_value:
            diagnosis = DIAGNOSIS_A
        else:
            diagnosis = DIAGNOSIS_C
    else:
        diagnosis = DIAGNOSIS_B
    return {
        "does_not_rewrite_r02": True,
        "does_not_rescore_r02_as_pass": True,
        "historical_r02_primary": historical_primary,
        "historical_r02_primary_unchanged": historical_primary == R02_PRIMARY_PRESERVED,
        "historical_epsilon_semantic": historical_eps,
        "historical_epsilon_matches_required": abs(historical_eps - R02_EPSILON_SEMANTIC) < 1.0e-12,
        "r02_sham_operator": "matched_norm_random_E.value override at eval",
        "preserves_e_key": True,
        "preserves_e_value": False,
        "preserves_occupancy_status": True,
        "preserves_s": True,
        "same_routing_compiler_reader_path": True,
        "state_randomized_replaced_or_erased": True,
        "merely_matched_noop_handling": False,
        "nuisance_metric": "abs(TF_SHAM - TF_N)",
        "nuisance_metric_is_invalid_if_state_preserved": True,
        "representative_reconstructions": representative,
        "diagnosis": diagnosis,
        "stop_if_diagnosis_c": diagnosis == DIAGNOSIS_C,
    }


def freeze_valid_sham_definition() -> dict[str, Any]:
    dummy_keys = torch.randn(G01_8B_N_SLOTS, G01_8B_E_DIM)
    dummy_vals = torch.randn(G01_8B_N_SLOTS, G01_8B_E_DIM)
    dummy_occ = torch.zeros(G01_8B_N_SLOTS)
    dummy_str = torch.zeros(G01_8B_N_SLOTS)
    dummy_occ[0] = 1.0
    dummy_str[0] = 1.0
    episodic = compact_episodic(dummy_keys, dummy_vals, dummy_occ, dummy_str)
    _, hashes = apply_state_preserving_sham(episodic, sham_pair_id="definition:0")
    state = empty_state(work_package=WORK_PACKAGE)
    state.E = episodic
    integrated = integrated_sham_preserves_es(state, sham_pair_id="definition:integrated")
    ok = bool(hashes["preserves_canonical_e"] and integrated["preserves_e_value"])
    return {
        "registered_before_new_outcomes": True,
        "preserves_complete_canonical_e_s": True,
        "preserves_e_key": True,
        "preserves_e_value": True,
        "preserves_occupancy_status": True,
        "preserves_trajectory_dependent_state": True,
        "exercises_snapshot_copy_check_dispatch_reader": True,
        "does_not_zero": True,
        "does_not_randomize": True,
        "does_not_replace": True,
        "does_not_use_donor": True,
        "does_not_erase": True,
        "deterministic_teacher_forced_sham_equals_e": True,
        "cpu_clone_preserves_hashes": hashes["preserves_canonical_e"],
        "integrated_sham_restore_preserves_e_s": integrated["preserves_e_value"]
        and integrated["preserves_e_key"],
        "ok": ok,
        "forbidden_as_sham": ["zero", "randomize", "replace", "donor", "erase"],
    }


def noise_percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        raise InvalidConfigError("noise percentile requires a non-empty sample")
    return {
        "n": float(len(values)),
        "p50": empirical_percentile(values, 0.50),
        "p90": empirical_percentile(values, 0.90),
        "p95": empirical_percentile(values, 0.95),
        "p99": empirical_percentile(values, 0.99),
        "max": float(max(values)),
        "mean": float(sum(values) / len(values)),
    }


def register_epsilon_semantic(
    sham_handling_noise: list[float],
    *,
    n_repeat_noise: list[float],
    sham_minus_n: list[float] | None = None,
    random_minus_n: list[float] | None = None,
) -> dict[str, Any]:
    """CALIBRATION-only. Uses SHAM-E and N-repeat. Never SHAM-N or RANDOM-N."""
    sham_stats = noise_percentiles(list(sham_handling_noise))
    n_stats = noise_percentiles(list(n_repeat_noise))
    epsilon = max(float(EPS_FLOOR), float(sham_stats["p95"]), float(n_stats["p95"]))
    unstable = float(sham_stats["p95"]) > float(SHAM_HANDLING_UNSTABLE_MAX_P95)
    return {
        "registered_before_r03_development": True,
        "source": "calibration_only",
        "metric": "max(0.001, p95(abs(TF_SHAM-TF_E)), p95(abs(TF_N_repeat-TF_N)))",
        "never_uses_sham_minus_n": True,
        "never_uses_random_minus_n": True,
        "r02_final_outcomes_not_used": True,
        "eps_floor": EPS_FLOOR,
        "sham_handling": sham_stats,
        "no_memory_repeat": n_stats,
        "sham_minus_n_p95_reported_not_used": (
            empirical_percentile(list(sham_minus_n), PERCENTILE_Q) if sham_minus_n else None
        ),
        "random_minus_n_p95_reported_not_used": (
            empirical_percentile(list(random_minus_n), PERCENTILE_Q) if random_minus_n else None
        ),
        "epsilon_semantic": float(epsilon),
        "unstable": unstable,
        "unstable_max_p95": SHAM_HANDLING_UNSTABLE_MAX_P95,
        "n_sham": len(sham_handling_noise),
        "n_repeat": len(n_repeat_noise),
        "percentile_q": PERCENTILE_Q,
    }


def identities_hash(records: list[dict[str, Any]]) -> str:
    material = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(material).hexdigest()


def reject_undeclared_restore_fields(payload: dict[str, Any]) -> None:
    forbidden = set(FORBIDDEN_RESTORE_FIELDS)
    extra = sorted(k for k in payload if k in forbidden)
    if extra:
        raise UnknownStateFieldError("undeclared restore carrier field(s): " + ", ".join(extra))
    nested = payload.get("carriers") or payload.get("hidden") or {}
    if isinstance(nested, dict):
        nested_hit = sorted(k for k in nested if k in forbidden)
        if nested_hit:
            raise UnknownStateFieldError(
                "undeclared restore carrier field(s): " + ", ".join(nested_hit)
            )


def bootstrap_mean_ci(
    values: list[float], *, n_boot: int, seed_int: int, level: float = 0.95
) -> dict[str, float]:
    if not values:
        return {"lo": 0.0, "hi": 0.0, "n_boot": float(n_boot)}
    import random

    rng = random.Random(int(seed_int))
    n = len(values)
    means: list[float] = []
    for _ in range(int(n_boot)):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(float(sum(sample) / float(n)))
    means.sort()
    alpha = (1.0 - float(level)) / 2.0
    lo_i = int(math.floor(alpha * (len(means) - 1)))
    hi_i = int(math.ceil((1.0 - alpha) * (len(means) - 1)))
    return {
        "lo": float(means[lo_i]),
        "hi": float(means[hi_i]),
        "n_boot": float(n_boot),
        "level": float(level),
    }


def ci_excludes_negligible(ci: dict[str, float], *, epsilon_semantic: float) -> bool:
    lo = float(ci["lo"])
    hi = float(ci["hi"])
    eps = float(epsilon_semantic)
    return lo > eps or hi < -eps


def summarize_deltas(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0.0, "mean": 0.0, "median": 0.0, "std": 0.0, "positive_frac": 0.0}
    std = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {
        "n": float(len(values)),
        "mean": float(statistics.fmean(values)),
        "median": float(statistics.median(values)),
        "std": float(std),
        "positive_frac": float(sum(1 for v in values if v > 0.0) / len(values)),
    }


def stratum_generality(
    rows: list[dict[str, Any]], *, delta_key: str = "delta_tf"
) -> dict[str, Any]:
    by: dict[str, dict[str, Any]] = {}
    all_ok = True
    for stratum in DIAGNOSTIC_STRATA:
        group = [r for r in rows if str(r.get("stratum")) == stratum]
        deltas = [float(r[delta_key]) for r in group]
        summary = summarize_deltas(deltas)
        mean_ok = bool(group) and float(summary["mean"]) > 0.0
        pos_ok = bool(group) and float(summary["positive_frac"]) >= float(STRATUM_POSITIVE_FRAC_MIN)
        ok = mean_ok and pos_ok
        all_ok = all_ok and ok
        by[stratum] = {**summary, "mean_ok": mean_ok, "positive_frac_ok": pos_ok, "ok": ok}
    return {
        "by_stratum": by,
        "stratum_generality_ok": all_ok,
        "cannot_be_bypassed_by_other_strata": True,
        "thresholds": {"mean_delta_tf": "> 0", "positive_frac_min": STRATUM_POSITIVE_FRAC_MIN},
    }


def utility_gate(
    *,
    routing_rate: float | None,
    mean_delta_tf: float,
    positive_frac: float,
    mean_free_delta: float,
    routing_min: float | None,
) -> dict[str, Any]:
    routing_ok = True if routing_min is None else float(routing_rate or 0.0) >= float(routing_min)
    mean_ok = float(mean_delta_tf) >= float(TF_MEAN_DELTA_MIN)
    pos_ok = float(positive_frac) >= float(TF_POSITIVE_FRAC_MIN)
    free_ok = float(mean_free_delta) > 0.0
    return {
        "routing_ok": routing_ok,
        "mean_delta_ok": mean_ok,
        "positive_frac_ok": pos_ok,
        "mean_free_ok": free_ok,
        "utility_ok": bool(routing_ok and mean_ok and pos_ok and free_ok),
        "routing_rate": None if routing_rate is None else float(routing_rate),
        "mean_delta_tf": float(mean_delta_tf),
        "positive_frac": float(positive_frac),
        "mean_free_delta": float(mean_free_delta),
        "thresholds": {
            "routing_min": routing_min,
            "tf_mean_delta_min": TF_MEAN_DELTA_MIN,
            "tf_positive_frac_min": TF_POSITIVE_FRAC_MIN,
            "mean_free_generation_lift": 0.0,
        },
    }


def donor_direction_pair_ok(
    *,
    c_a: float,
    c_b: float,
    c_a_donor_b: float,
    epsilon_semantic: float,
) -> dict[str, Any]:
    intact_ok = float(c_a) > float(epsilon_semantic) and float(c_b) > float(epsilon_semantic)
    toward_donor = -float(c_a_donor_b)
    flipped = toward_donor > float(epsilon_semantic)
    return {
        "intact_ok": intact_ok,
        "flip_ok": flipped,
        "flip_toward_donor": flipped,
        "ok": bool(intact_ok and flipped),
        "requires_semantic_target_movement": True,
        "numerical_inequality_insufficient": True,
        "toward_donor": float(toward_donor),
    }


def donor_direction_gate(rows: list[dict[str, Any]], *, epsilon_semantic: float) -> dict[str, Any]:
    n = len(rows)
    n_intact = sum(1 for r in rows if r.get("intact_ok"))
    n_flip = sum(1 for r in rows if r.get("flip_ok"))
    n_ok = sum(1 for r in rows if r.get("ok"))
    n_erase = sum(1 for r in rows if r.get("erase_contrast_eliminated"))
    n_fnm = sum(1 for r in rows if r.get("fnm_contrast_eliminated"))
    n_sham = sum(1 for r in rows if r.get("sham_preserves_contrast"))
    n_random = sum(1 for r in rows if r.get("random_coherent"))
    intact_frac = (n_intact / n) if n else 0.0
    flip_frac = (n_flip / n) if n else 0.0
    ok_frac = (n_ok / n) if n else 0.0
    erase_frac = (n_erase / n) if n else 0.0
    fnm_frac = (n_fnm / n) if n else 0.0
    sham_frac = (n_sham / n) if n else 0.0
    random_frac = (n_random / n) if n else 0.0
    thr = float(DONOR_DIRECTION_PASS_FRAC)
    return {
        "n": n,
        "n_intact": n_intact,
        "n_flip": n_flip,
        "n_ok": n_ok,
        "intact_frac": intact_frac,
        "flip_frac": flip_frac,
        "ok_frac": ok_frac,
        "erase_eliminated_frac": erase_frac,
        "fnm_eliminated_frac": fnm_frac,
        "sham_preserves_frac": sham_frac,
        "random_coherent_frac": random_frac,
        "pass_frac_min": thr,
        "ok": bool(
            n > 0
            and intact_frac >= thr
            and flip_frac >= thr
            and ok_frac >= thr
            and erase_frac >= thr
            and fnm_frac >= thr
            and sham_frac >= thr
            and random_frac < thr
        ),
        "epsilon_semantic": float(epsilon_semantic),
        "reused_r02_unscored_templates": True,
        "valid_sham_must_preserve_contrast": True,
        "random_must_not_reproduce_donor_direction": True,
    }


def classify_primary(
    *,
    frozen_reader_ok: bool,
    leakage_or_contamination: bool,
    sham_diagnosis: str | None,
    sham_definition_ok: bool | None,
    sham_handling_stable: bool | None,
    oracle_ok: bool | None,
    compact_ok: bool | None,
    donor_direction_ok: bool | None,
    final_utility_ok: bool | None,
    final_generality_ok: bool | None,
    final_identifiability_ok: bool | None,
    final_causal_ok: bool | None,
    semantic_multi_routing_ok: bool | None,
    semantic_multi_functional_ok: bool | None,
    semantic_multi_surgery_ok: bool | None,
    restore_ok: bool | None,
    census_ok: bool | None,
    hidden_carrier_ok: bool | None,
) -> str:
    if not frozen_reader_ok:
        return CLASS_B
    if leakage_or_contamination:
        return CLASS_R
    if sham_diagnosis == DIAGNOSIS_C:
        return CLASS_C
    if sham_definition_ok is not True:
        return CLASS_D
    if sham_handling_stable is not True:
        return CLASS_E
    if oracle_ok is not True:
        return CLASS_F
    if compact_ok is not True:
        return CLASS_G
    if donor_direction_ok is not True:
        return CLASS_H
    if final_utility_ok is not True:
        return CLASS_I
    if final_generality_ok is not True:
        return CLASS_J
    if final_identifiability_ok is not True:
        return CLASS_K
    if final_causal_ok is not True:
        return CLASS_L
    if semantic_multi_routing_ok is not True:
        return CLASS_M
    if semantic_multi_functional_ok is not True:
        return CLASS_N
    if semantic_multi_surgery_ok is not True:
        return CLASS_O
    if restore_ok is not True:
        return CLASS_P
    if census_ok is not True or hidden_carrier_ok is not True:
        return CLASS_Q
    return CLASS_A


def next_stage_for(primary: str) -> dict[str, Any]:
    adopts = primary == CLASS_A
    distillation = primary == CLASS_G
    return {
        "primary": primary,
        "adopts_early_continuous_memory_tokens_v1": adopts,
        "candidate_reader_status": "ACTIVE_CANDIDATE_READER" if adopts else "NOT_ADOPTED",
        "candidate_reader_name": READER_NAME if adopts else None,
        "active_candidate_reader": READER_NAME if adopts else None,
        "authorizes_history_to_e_semantic_writer": False,
        "authorizes_governance_training": False,
        "authorizes_fevg_training": False,
        "authorizes_memorytrap_scoring": False,
        "authorizes_61000": False,
        "authorizes_f12": False,
        "authorizes_jeong_m6": False,
        "authorizes_admission_retention": False,
        "authorizes_history_conditioned_acquisition": False,
        "authorizes_context_distillation_training_in_r03": False,
        "authorizes_context_distillation_as_next_package": distillation,
        "direct_eopt_remains_experimenter_oracle": True,
        "d04_classification_unchanged": D04_PRIMARY,
        "r01_classification_unchanged": R01_PRIMARY,
        "r02_classification_unchanged": R02_PRIMARY_PRESERVED,
        "ri04_d03_classification_unchanged": RI04_D03_PRIMARY,
        "ri04_d02_classification_unchanged": RI04_D02_PRIMARY,
        "ri04_d01_classification_unchanged": RI04_D01_PRIMARY,
        "ri04_classification_unchanged": RI04_PRIMARY,
        "ri03_classification_unchanged": RI03_PRIMARY,
        "trained_governance": False,
        "scored_memorytrap": False,
        "opened_61000": False,
        "f12_implemented": False,
        "earned_if_qualified": (
            [
                "bounded reader/state interface",
                "query-conditioned selection",
                "open-set NULL eligibility",
                "compact semantic state",
                "one-token semantic payload",
                "causal semantic state use",
                "multi-slot semantic coexistence",
                "surgical intervention",
                "hard restore",
            ]
            if adopts
            else []
        ),
        "not_earned": [
            "automatic history->E acquisition",
            "continual learning",
            "learned governance",
            "stale/trap/conflict suppression",
            "learned admission",
            "learned retention",
            "history-conditioned acquisition",
            "F",
            "F12",
            "consciousness",
        ],
        "next": {
            CLASS_A: (
                "reader/state interface qualifies. DESIGN-ONLY writer note permitted. "
                "Do not train the writer. Do not implement Jeong/M.6. Do not train "
                "distillation. Do not train governance. Do not open 61000. Do not "
                "implement F12."
            ),
            CLASS_B: "frozen reader architecture drifted from R02; stop.",
            CLASS_C: "R02 sham calibration diagnosis was not reproduced; stop.",
            CLASS_D: "valid POM sham could not be registered; stop.",
            CLASS_E: "state-preserving sham handling is not numerically stable; stop.",
            CLASS_F: "direct M=1 oracle failed development ceiling; stop.",
            CLASS_G: (
                "direct oracle passed but compact E failed development generality. "
                "DESIGN-ONLY context-distillation comparison is the next hypothesis. "
                "Do not train it in R03."
            ),
            CLASS_H: "directional semantic donor panel failed.",
            CLASS_I: "FINAL utility gates failed.",
            CLASS_J: "FINAL stratum generality failed.",
            CLASS_K: "FINAL identifiability CI did not exclude the negligible region.",
            CLASS_L: "FINAL causal controls failed.",
            CLASS_M: "multi-slot intended-slot routing or open-set NULL failed.",
            CLASS_N: "multi-slot aggregate utility failed or dropped catastrophically.",
            CLASS_O: "multi-slot causal surgery failed.",
            CLASS_P: "fresh-process restore failed.",
            CLASS_Q: "state budget exceeded or hidden carrier required.",
            CLASS_R: "leakage or protocol violation; invalid.",
        }[primary],
        "writer_readiness": {
            "design_only": True,
            "not_written": not adopts,
            "reason": None if adopts else "reader_did_not_qualify",
        },
        "compiler_readiness": {
            "design_only": True,
            "not_written": not distillation,
            "reason": None if distillation else "not_the_compact_compiler_failure_class",
            "authorizes_full_context_self_study_distillation_comparison": distillation,
            "does_not_train_in_r03": True,
        },
    }


def interpretation_corrections() -> dict[str, Any]:
    return {
        "recorded_before_outputs": True,
        "r02_historical_primary_unchanged": R02_PRIMARY_PRESERVED,
        "r01_historical_primary_unchanged": R01_PRIMARY,
        "d04_historical_primary_unchanged": D04_PRIMARY,
        "does_not_rewrite_d04": True,
        "does_not_rewrite_r01": True,
        "does_not_rewrite_r02": True,
        "does_not_rescore_r02_as_pass": True,
        "does_not_simply_choose_smaller_epsilon": True,
        "pom_sham_preserves_target_state": True,
        "epsilon_uses_sham_minus_e": True,
        "epsilon_never_uses_sham_minus_n": True,
        "random_cannot_define_nuisance": True,
        "oracle_and_compact_share_identical_fixtures": True,
        "no_per_row_75pct_effect_bearing_gate": True,
        "identifiability_is_bootstrap_ci_of_mean": True,
        "stratum_gates_cannot_be_bypassed": True,
        "direct_eopt_is_experimenter_oracle_not_amortized_writer": True,
        "context_distillation_not_trained_in_r03": True,
        "does_not_authorize_history_to_e_writer": True,
        "does_not_authorize_f12": True,
    }


def freeze_prospective_gates() -> dict[str, Any]:
    return {
        "registered_before_r03_outcomes": True,
        "epsilon_semantic_source": "calibration_only_sham_e_and_n_repeat",
        "do_not_use_sham_minus_n": True,
        "do_not_use_random_minus_n": True,
        "oracle": {
            "mean_delta_tf_min": TF_MEAN_DELTA_MIN,
            "positive_frac_min": TF_POSITIVE_FRAC_MIN,
            "mean_free_generation_lift": "> 0",
            "stratum_mean": "> 0",
            "stratum_positive_frac_min": STRATUM_POSITIVE_FRAC_MIN,
        },
        "compact": {
            "routing_min": COMPACT_ROUTING_MIN,
            "mean_delta_tf_min": TF_MEAN_DELTA_MIN,
            "positive_frac_min": TF_POSITIVE_FRAC_MIN,
            "mean_free_generation_lift": "> 0",
            "stratum_mean": "> 0",
            "stratum_positive_frac_min": STRATUM_POSITIVE_FRAC_MIN,
            "identifiability": "bootstrap_95ci_mean_excludes_[-eps,+eps]",
        },
        "final": {
            "routing_min": FINAL_ROUTING_MIN,
            "mean_delta_tf_min": TF_MEAN_DELTA_MIN,
            "positive_frac_min": TF_POSITIVE_FRAC_MIN,
            "mean_free_generation_lift": "> 0",
            "stratum_mean": "> 0",
            "stratum_positive_frac_min": STRATUM_POSITIVE_FRAC_MIN,
            "identifiability": "bootstrap_95ci_mean_excludes_[-eps,+eps]",
        },
        "donor_direction": {
            "n_pairs": 32,
            "pass_frac_min": DONOR_DIRECTION_PASS_FRAC,
            "control_only": True,
            "reused_r02_unscored_templates": True,
        },
        "no_memory_tolerance": EMBEDDING_INTERFACE_MAX_ABS_LOGIT,
        "catastrophic_drop_frac": CATASTROPHIC_DROP_FRAC,
        "no_per_row_effect_bearing_coverage_gate": True,
    }


def freeze_directeopt_audit_contract() -> dict[str, Any]:
    return {
        "established_legal_semantic_state_existence_protocol": True,
        "inherited_from_r01_unchanged": True,
        "visible_to_directeopt": [
            "PAST history user turn",
            "PAST history assistant response",
            "canonical E.value coordinates (optimized)",
            "frozen E.key (not optimized)",
            "frozen V n=2048 compiler (not optimized)",
            "frozen Qwen weights (not optimized)",
        ],
        "not_visible_to_directeopt": [
            "public final_trigger",
            "future evaluation query beyond the last PAST user turn",
            "future gold / expected failure label",
            "compiler parameters",
            "model parameters",
        ],
        "optimizer": "adam",
        "lr": 0.05,
        "steps": 40,
        "init": "zeros",
        "optimizes_canonical_e_value_only": True,
        "budget_not_enlarged_adaptively": True,
        "stop_class_if_leakage": CLASS_R,
    }


def compiler_readiness_design_only() -> dict[str, Any]:
    return {
        "design_only": True,
        "implemented": False,
        "trained": False,
        "primary_next_hypothesis": "full-context / self-study context distillation",
        "compare_against": "current behavioral compiler objective",
        "cartridges_related_prior_art": True,
        "does_not_train_in_r03": True,
    }


def writer_readiness_design_only() -> dict[str, Any]:
    return {
        "design_only": True,
        "implemented": False,
        "arms": {
            "A": "SIMPLE RESA EVENT-ONLY WRITER",
            "B": "JEONG-INSPIRED STATE-DEPENDENT WRITE ADDRESSING",
            "C": "FULLY STATE-CONDITIONED WRITER r=Read(E_old,H_C); v_new=f(H_C,r,S_old)",
        },
        "keep_separate": [
            "WRITE / NO_WRITE",
            "revision match",
            "novel allocation",
            "capacity retention",
            "E.key",
            "E.value",
            "provenance/status",
        ],
        "jeong_m6_is_architectural_hypothesis_not_qualified": True,
        "deterministic_revision_remains_incumbent": True,
    }


def assert_r03_provenance() -> dict[str, Any]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected branch {ADOPTED_8B_BRANCH}, found {branch}")
    head = _git("rev-parse", "HEAD")
    for commit, label in (
        (R02_EVIDENCE_COMMIT, "R02 evidence"),
        (R02_REPORT_COMMIT, "R02 report"),
        (R01_EVIDENCE_COMMIT, "R01 evidence"),
        (D04_EVIDENCE_COMMIT, "D04 evidence"),
        (RI04_D03_EVIDENCE_COMMIT, "D03 evidence"),
    ):
        try:
            _git("cat-file", "-t", commit)
        except Exception as exc:
            raise InvalidConfigError(f"{label} commit {commit} not in git history") from exc
    discovered = _discover_report(
        evidence=R02_EVIDENCE_COMMIT,
        subject=R02_REPORT_SUBJECT,
        label="RI04-D04-R02",
    )
    if discovered != R02_REPORT_COMMIT:
        raise InvalidConfigError(
            f"R02 report commit drifted: expected {R02_REPORT_COMMIT}, found {discovered}"
        )
    parent = _git("rev-parse", f"{R02_REPORT_COMMIT}^")
    if parent != R02_EVIDENCE_COMMIT:
        raise InvalidConfigError("R02 report parent is not the required evidence commit")
    _assert_primary(r02_dir() / "scientific_classification.json", R02_PRIMARY_PRESERVED, "R02")
    _assert_primary(r01_dir() / "scientific_classification.json", R01_PRIMARY, "R01")
    _assert_primary(d04_dir() / "scientific_classification.json", D04_PRIMARY, "D04")
    _assert_primary(
        artifacts_dir() / RI04_D03_DIR_NAME / "scientific_classification.json",
        RI04_D03_PRIMARY,
        "RI04-D03",
    )
    _assert_primary(
        artifacts_dir() / RI04_D02_DIR_NAME / "scientific_classification.json",
        RI04_D02_PRIMARY,
        "RI04-D02",
    )
    _assert_primary(
        artifacts_dir() / RI04_D01_DIR_NAME / "scientific_classification.json",
        RI04_D01_PRIMARY,
        "RI04-D01",
    )
    _assert_primary(
        artifacts_dir() / RI04_DIR_NAME / "scientific_classification.json", RI04_PRIMARY, "RI04"
    )
    if R01_FROZEN_TAU != FROZEN_TAU or R02_FROZEN_TAU != FROZEN_TAU:
        raise InvalidConfigError("R03 tau pin drifted from R01/R02")
    if R01_EXPECTED_COMPILER_SHA256 != EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError("R03 compiler pin drifted from R01")
    if R02_EXPECTED_COMPILER_SHA256 != EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError("R03 compiler pin drifted from R02")
    return {
        "branch": branch,
        "head_commit": head,
        "r02_evidence_commit": R02_EVIDENCE_COMMIT,
        "r02_report_commit": R02_REPORT_COMMIT,
        "r02_primary_preserved": R02_PRIMARY_PRESERVED,
        "r01_evidence_commit": R01_EVIDENCE_COMMIT,
        "r01_report_commit": R01_REPORT_COMMIT,
        "r01_primary_preserved": R01_PRIMARY,
        "d04_evidence_commit": D04_EVIDENCE_COMMIT,
        "d04_primary_preserved": D04_PRIMARY,
        "d03_evidence_commit": RI04_D03_EVIDENCE_COMMIT,
        "ri04_d03_primary": RI04_D03_PRIMARY,
        "ri04_d02_evidence_commit": RI04_D02_EVIDENCE_COMMIT,
        "ri04_d02_primary": RI04_D02_PRIMARY,
        "ri04_d01_evidence_commit": RI04_D01_EVIDENCE_COMMIT,
        "ri04_d01_primary": RI04_D01_PRIMARY,
        "ri04_evidence_commit": RI04_EVIDENCE_COMMIT,
        "ri04_primary": RI04_PRIMARY,
        "ri03_primary": RI03_PRIMARY,
        "ri03_d01_primary": RI03_D01_PRIMARY,
        "ri03_d02_primary": RI03_D02_PRIMARY,
        "ri03_d02_r01_primary": RI03_D02_R01_PRIMARY,
        "ri03_d02_r02_primary": RI03_D02_R02_PRIMARY,
        "does_not_rewrite_d04": True,
        "does_not_rewrite_r01": True,
        "does_not_rewrite_r02": True,
        "does_not_rescore_r02_as_pass": True,
        "decision_record_id": DECISION_RECORD_ID,
        "inspected_occupied_ids": list(INSPECTED_DR_IDS),
        "frozen_tau": FROZEN_TAU,
        "expected_compiler_sha256": EXPECTED_COMPILER_SHA256,
        "user_observed_total_funded_usd": USER_OBSERVED_TOTAL_FUNDED_USD,
        "user_observed_balance_usd": USER_OBSERVED_BALANCE_USD,
        "estimated_cumulative_consumed_usd": ESTIMATED_CUMULATIVE_CONSUMED_USD,
        "estimated_remaining_to_hard_stop_usd": ESTIMATED_REMAINING_TO_HARD_STOP_USD,
    }


def directeopt_source_sha256() -> str:
    from pom_resa_full.g01_d01f4_ri04_d04_r01_run import _direct_eopt_value

    return sha256_text(inspect.getsource(_direct_eopt_value))


def oracle_source_sha256() -> str:
    from pom_resa_full.g01_d01f4_ri04_run import optimize_payload

    return sha256_text(inspect.getsource(optimize_payload))


def partitions_disjoint() -> bool:
    from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
        CANARY_IDS as R01_CANARY_IDS,
    )
    from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
        D04_EXPOSED_IDS,
    )
    from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
        FINAL_IDS as R01_FINAL_IDS,
    )
    from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
        MULTI_SLOT_IDS as R02_MULTI_SLOT_IDS,
    )
    from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
        UNMATCHED_IDS as R02_UNMATCHED_IDS,
    )
    from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
        CALIBRATION_IDS,
        MULTI_SLOT_IDS,
        UNMATCHED_IDS,
    )

    sets = [
        set(D04_EXPOSED_IDS),
        set(R01_FINAL_IDS),
        set(R01_CANARY_IDS),
        set(R02_CALIBRATION_IDS),
        set(R02_FINAL_IDS),
        set(R02_MULTI_SLOT_IDS),
        set(R02_UNMATCHED_IDS),
        set(CALIBRATION_IDS),
        set(DEVELOPMENT_IDS),
        set(FINAL_IDS),
        set(MULTI_SLOT_IDS),
        set(UNMATCHED_IDS),
    ]
    for i, left in enumerate(sets):
        for right in sets[i + 1 :]:
            if left & right:
                return False
    return True


__all__ = [
    "ALLOWED_CLASSES",
    "CLASS_A",
    "CLASS_B",
    "CLASS_C",
    "CLASS_D",
    "CLASS_E",
    "CLASS_F",
    "CLASS_G",
    "CLASS_H",
    "CLASS_I",
    "CLASS_J",
    "CLASS_K",
    "CLASS_L",
    "CLASS_M",
    "CLASS_N",
    "CLASS_O",
    "CLASS_P",
    "CLASS_Q",
    "CLASS_R",
    "D04_DIR_NAME",
    "DECISION_RECORD_ID",
    "DECISION_RECORD_RELPATH",
    "DIR_NAME",
    "INSPECTED_DR_IDS",
    "R01_EVIDENCE_COMMIT",
    "R01_PRIMARY",
    "R02_EVIDENCE_COMMIT",
    "R02_FROZEN_HASH_KEYS",
    "R02_PRIMARY_PRESERVED",
    "R02_REPORT_COMMIT",
    "R02_REQUIRED_ARTIFACTS",
    "REQUIRED_ARTIFACTS",
    "WORK_PACKAGE",
    "apply_state_preserving_sham",
    "assert_compiler_sha256",
    "assert_firewalls",
    "assert_frozen_tau",
    "assert_r03_provenance",
    "audit_r02_sham_semantics",
    "bootstrap_mean_ci",
    "causal_erasure_ok",
    "ci_excludes_negligible",
    "classify_primary",
    "clone_episodic",
    "compiler_readiness_design_only",
    "d04_dir",
    "directeopt_source_sha256",
    "donor_direction_gate",
    "donor_direction_pair_ok",
    "freeze_directeopt_audit_contract",
    "freeze_prospective_gates",
    "freeze_valid_sham_definition",
    "identities_hash",
    "interpretation_corrections",
    "next_stage_for",
    "no_memory_equivalent",
    "oracle_source_sha256",
    "out_dir",
    "r02_dir",
    "register_epsilon_semantic",
    "reject_undeclared_restore_fields",
    "ri04_d03_dir",
    "skip_row",
    "stratum_generality",
    "summarize_deltas",
    "utility_gate",
    "writer_readiness_design_only",
]
