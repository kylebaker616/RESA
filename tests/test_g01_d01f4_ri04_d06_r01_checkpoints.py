"""Infrastructure-only tests for crash-safe D06-R01 C320 checkpoints.

Uses non-scientific fixture IDs. Does not open CONFIRM_HOLDOUT.
Does not load the 8B model.
"""

from __future__ import annotations

import inspect
import json
import shutil
from pathlib import Path

import pytest
import torch

from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_HIDDEN
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01_d01f4_ri04_d06_r01_holdout import (
    EXPECTED_NORM_CEILING,
    FAMILY_PASS_N,
    FROZEN_OBJ0_STEPS,
    OVERALL_PASS_N,
    SEED_NAMESPACE,
    SELECTED_M,
    confirmation_directional_pairs,
    d06_r01_seed,
)
from pom_resa_full.g01_d01f4_ri04_d05 import CLASS_D as D05_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d06 import CLASS_A as D06_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d06_r01 import (
    CHECKPOINT_AMENDMENT_DECISION_RECORD_ID,
    D05_EVIDENCE_COMMIT,
    D05_PRIMARY_PRESERVED,
    D06_EVIDENCE_COMMIT,
    D06_PRIMARY_PRESERVED,
    D06_REPORT_COMMIT,
    DECISION_RECORD_ID,
    INTERRUPTED_FILE_SHA256,
    PARTIAL_CONFIRMATION_EXPOSURE,
    RECOVERY_DECISION_RECORD_ID,
    audit_d06_r01_partial_construction,
    classify_d06_r01_interruption,
    freeze_obj0_c320_registration,
    out_dir,
    prepare_d06_r01_infrastructure_recovery,
)
from pom_resa_full.g01_d01f4_ri04_d06_r01_checkpoints import (
    CHECKPOINT_INTEGRITY_FAILURE,
    CHECKPOINT_PROTOCOL_ID,
    CONFIRMATION_BARRIER_FAILURE,
    N_EXPECTED_STATES,
    ConstructionCheckpointStore,
    assert_not_pom_inherited_state,
    construction_seed,
    expected_state_keys,
    protocol_fingerprint,
    resume_or_construct,
    search_reusable_prior_checkpoints,
    tensor_sha256,
)

INFRA_KEYS: list[tuple[str, str]] = [
    ("infra-test-alpha", "A"),
    ("infra-test-alpha", "B"),
]


def _tensor(pair_id: str, side: str, *, scale: float = 1.0) -> torch.Tensor:
    seed = construction_seed(pair_id, side)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return scale * torch.randn(1, QWEN3_8B_HIDDEN, generator=generator)


def _store(tmp_path: Path) -> ConstructionCheckpointStore:
    return ConstructionCheckpointStore(
        tmp_path, fingerprint=protocol_fingerprint(), keys=INFRA_KEYS
    )


def _copy_pins(dest: Path) -> None:
    src = out_dir()
    dest.mkdir(parents=True, exist_ok=True)
    for name in INTERRUPTED_FILE_SHA256:
        shutil.copy2(src / name, dest / name)


def _payload(path: Path) -> dict[str, object]:
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    assert isinstance(loaded, dict)
    return loaded


def test_partial_state_checkpoints_are_never_reused(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pair_id, side = INFRA_KEYS[0]
    digest = store.save_complete(pair_id=pair_id, side=side, tensor=_tensor(pair_id, side))
    assert digest
    payload = _payload(store.checkpoint_path(pair_id, side))
    payload["steps_completed"] = 160
    with pytest.raises(InvalidConfigError, match=CHECKPOINT_INTEGRITY_FAILURE):
        store.validate_payload(payload, pair_id=pair_id, side=side)


def test_only_steps_320_qualify(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pair_id, side = INFRA_KEYS[0]
    store.save_complete(pair_id=pair_id, side=side, tensor=_tensor(pair_id, side))
    payload = _payload(store.checkpoint_path(pair_id, side))
    assert payload["steps_completed"] == FROZEN_OBJ0_STEPS == 320
    payload["steps_completed"] = 640
    with pytest.raises(InvalidConfigError, match=CHECKPOINT_INTEGRITY_FAILURE):
        store.validate_payload(payload, pair_id=pair_id, side=side)


def test_wrong_fixture_hash_is_rejected(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pair_id, side = INFRA_KEYS[0]
    store.save_complete(pair_id=pair_id, side=side, tensor=_tensor(pair_id, side))
    payload = _payload(store.checkpoint_path(pair_id, side))
    protocol = payload["protocol"]
    assert isinstance(protocol, dict)
    protocol["fixture_manifest_sha256"] = "0" * 64
    with pytest.raises(InvalidConfigError, match=CHECKPOINT_INTEGRITY_FAILURE):
        store.validate_payload(payload, pair_id=pair_id, side=side)


def test_wrong_partition_hash_is_rejected(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pair_id, side = INFRA_KEYS[0]
    store.save_complete(pair_id=pair_id, side=side, tensor=_tensor(pair_id, side))
    payload = _payload(store.checkpoint_path(pair_id, side))
    protocol = payload["protocol"]
    assert isinstance(protocol, dict)
    protocol["partition_sha256"] = "0" * 64
    with pytest.raises(InvalidConfigError, match=CHECKPOINT_INTEGRITY_FAILURE):
        store.validate_payload(payload, pair_id=pair_id, side=side)


def test_wrong_state_id_or_side_is_rejected(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pair_id, side = INFRA_KEYS[0]
    store.save_complete(pair_id=pair_id, side=side, tensor=_tensor(pair_id, side))
    payload = _payload(store.checkpoint_path(pair_id, side))
    with pytest.raises(InvalidConfigError, match=CHECKPOINT_INTEGRITY_FAILURE):
        store.validate_payload(payload, pair_id="infra-test-other", side=side)
    with pytest.raises(InvalidConfigError, match=CHECKPOINT_INTEGRITY_FAILURE):
        store.validate_payload(payload, pair_id=pair_id, side="B")


def test_wrong_m_or_norm_ceiling_is_rejected(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pair_id, side = INFRA_KEYS[0]
    store.save_complete(pair_id=pair_id, side=side, tensor=_tensor(pair_id, side))
    payload = _payload(store.checkpoint_path(pair_id, side))
    payload["m"] = 2
    with pytest.raises(InvalidConfigError, match=CHECKPOINT_INTEGRITY_FAILURE):
        store.validate_payload(payload, pair_id=pair_id, side=side)
    payload["m"] = SELECTED_M
    payload["norm_ceiling"] = 2.0
    with pytest.raises(InvalidConfigError, match=CHECKPOINT_INTEGRITY_FAILURE):
        store.validate_payload(payload, pair_id=pair_id, side=side)


def test_corrupted_checkpoint_sha_is_rejected(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pair_id, side = INFRA_KEYS[0]
    store.save_complete(pair_id=pair_id, side=side, tensor=_tensor(pair_id, side))
    path = store.checkpoint_path(pair_id, side)
    data = bytearray(path.read_bytes())
    data[-3] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(InvalidConfigError, match=CHECKPOINT_INTEGRITY_FAILURE):
        store.try_load(pair_id, side)


def test_temporary_incomplete_files_are_ignored(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pair_id, side = INFRA_KEYS[0]
    tmp = store.checkpoint_path(pair_id, side).with_name(f"{pair_id}__{side}.pt.123.tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(b"incomplete")
    removed = store.startup_cleanup()
    assert any(name.endswith(".tmp") for name in removed)
    assert store.try_load(pair_id, side) is None
    assert tmp.is_file() is False


def test_already_complete_states_are_not_optimized_again(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pair_id, side = INFRA_KEYS[0]
    calls = {"n": 0}

    def construct() -> tuple[torch.Tensor, dict[str, float]]:
        calls["n"] += 1
        return _tensor(pair_id, side), {"last_loss": 1.0}

    first = resume_or_construct(store, pair_id=pair_id, side=side, construct=construct)
    second = resume_or_construct(store, pair_id=pair_id, side=side, construct=construct)
    assert calls["n"] == 1
    assert first.reused is False
    assert second.reused is True
    assert torch.equal(first.tensor, second.tensor)


def test_incomplete_states_restart_from_zero(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pair_id, side = INFRA_KEYS[0]
    constructed: list[torch.Tensor] = []

    def construct() -> tuple[torch.Tensor, dict[str, float]]:
        tensor = torch.zeros(1, QWEN3_8B_HIDDEN)
        constructed.append(tensor)
        return tensor, {"last_loss": 0.0}

    loaded = resume_or_construct(store, pair_id=pair_id, side=side, construct=construct)
    assert loaded.reused is False
    assert torch.equal(constructed[0], torch.zeros(1, QWEN3_8B_HIDDEN))
    assert torch.equal(loaded.tensor, torch.zeros(1, QWEN3_8B_HIDDEN))


def test_restart_does_not_regenerate_fixtures() -> None:
    from pom_resa_full.g01_d01f4_ri04_d06_r01_run import run_g01_d01f4_ri04_d06_r01

    src = inspect.getsource(run_g01_d01f4_ri04_d06_r01)
    assert "load the exact frozen fixture manifest" in src
    assert "failed_fixtures_cannot_be_removed" in src
    live = out_dir() / "confirmation_fixture_manifest.json"
    assert live.is_file()
    digest = live.read_bytes()
    assert digest
    rec = freeze_obj0_c320_registration()
    assert rec["no_construction_tuning"] is True


def test_restart_does_not_change_seeds() -> None:
    first = [construction_seed(pair_id, side) for pair_id, side in expected_state_keys()]
    second = [construction_seed(pair_id, side) for pair_id, side in reversed(expected_state_keys())]
    second_restored = list(reversed(second))
    assert first == second_restored
    assert protocol_fingerprint()["seed_namespace"] == SEED_NAMESPACE
    d06_r01_seed(88_000)


def test_confirmation_cannot_open_before_128_complete(tmp_path: Path) -> None:
    empty = ConstructionCheckpointStore(tmp_path)
    with pytest.raises(InvalidConfigError, match=CONFIRMATION_BARRIER_FAILURE):
        empty.assert_confirmation_barrier()
    _copy_pins(tmp_path)
    store = _store(tmp_path)
    pair_id, side = INFRA_KEYS[0]
    store.save_complete(pair_id=pair_id, side=side, tensor=_tensor(pair_id, side))
    with pytest.raises(InvalidConfigError, match=CONFIRMATION_BARRIER_FAILURE):
        store.assert_confirmation_barrier()
    other_id, other_side = INFRA_KEYS[1]
    store.save_complete(pair_id=other_id, side=other_side, tensor=_tensor(other_id, other_side))
    frozen = store.assert_confirmation_barrier()
    assert frozen["n_expected"] == 2
    from pom_resa_full.g01_d01f4_ri04_d06_r01_run import run_g01_d01f4_ri04_d06_r01

    src = inspect.getsource(run_g01_d01f4_ri04_d06_r01)
    assert "assert_confirmation_barrier" in src
    assert "CONFIRM_HOLDOUT_BARRIER_128_INCOMPLETE" in src


def test_checkpoint_metadata_cannot_contain_confirmation_results(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pair_id, side = INFRA_KEYS[0]
    with pytest.raises(InvalidConfigError, match=CHECKPOINT_INTEGRITY_FAILURE):
        store.save_complete(
            pair_id=pair_id,
            side=side,
            tensor=_tensor(pair_id, side),
            diagnostics={"answer_correct": True},
        )
    digest = store.save_complete(
        pair_id=pair_id,
        side=side,
        tensor=_tensor(pair_id, side),
        diagnostics={"last_loss": 0.1},
    )
    payload = _payload(store.checkpoint_path(pair_id, side))
    dumped = json.dumps({k: v for k, v in payload.items() if k != "tensor"}, default=str)
    assert "CONFIRM_HOLDOUT" not in dumped
    assert "answer_correct" not in dumped
    assert digest


def test_checkpoint_reuse_is_independent_of_behavioral_quality(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pair_id, side = INFRA_KEYS[0]
    weak = _tensor(pair_id, side, scale=0.01)
    resume_or_construct(
        store,
        pair_id=pair_id,
        side=side,
        construct=lambda: (weak, {"last_loss": 99.0}),
    )
    calls = {"n": 0}

    def better() -> tuple[torch.Tensor, dict[str, float]]:
        calls["n"] += 1
        return _tensor(pair_id, side, scale=10.0), {"last_loss": 0.0}

    loaded = resume_or_construct(store, pair_id=pair_id, side=side, construct=better)
    assert calls["n"] == 0
    assert torch.equal(loaded.tensor, weak)
    from pom_resa_full.g01_d01f4_ri04_d06_r01_run import run_g01_d01f4_ri04_d06_r01

    src = inspect.getsource(run_g01_d01f4_ri04_d06_r01)
    assert "selected_checkpoint" not in src


def test_scientific_gates_remain_unchanged() -> None:
    rec = freeze_obj0_c320_registration()
    assert rec["steps"] == 320
    assert rec["m"] == 1
    assert rec["norm_ceiling"] == EXPECTED_NORM_CEILING == 1.787191
    assert rec["no_c160_selection"] is True
    assert rec["no_obj1"] is True
    assert OVERALL_PASS_N == 56
    assert FAMILY_PASS_N == 12
    assert DECISION_RECORD_ID == "DR-2026-09-07-RESA-FULL-028"
    assert RECOVERY_DECISION_RECORD_ID == "DR-2026-09-08-RESA-FULL-029"
    assert CHECKPOINT_AMENDMENT_DECISION_RECORD_ID == "DR-2026-09-09-RESA-FULL-030"


def test_historical_d05_d06_evidence_remains_immutable() -> None:
    assert D05_EVIDENCE_COMMIT == "ea15b73577559cd503f1cd3b6a38ccf14fd1f7bf"
    assert D06_EVIDENCE_COMMIT == "26046012c070345dac821b5c24869e1925032d43"
    assert D06_REPORT_COMMIT == "0b8444bbea8427f9b3fae850ead1c3b3b8bb5992"
    assert D05_PRIMARY_PRESERVED == D05_PRIMARY == "M1_SELF_STUDY_DIRECTIONAL_STATE_FAILURE"
    assert D06_PRIMARY_PRESERVED == D06_PRIMARY == "M1_CONSTRUCTION_DEVELOPMENT_CANDIDATE"


def test_uninterrupted_and_restart_yield_same_tensors(tmp_path: Path) -> None:
    a_id, a_side = INFRA_KEYS[0]
    b_id, b_side = INFRA_KEYS[1]
    first_dir = tmp_path / "run1"
    second_dir = tmp_path / "run2"
    store_a = ConstructionCheckpointStore(
        first_dir, fingerprint=protocol_fingerprint(), keys=INFRA_KEYS
    )
    t_a = _tensor(a_id, a_side)
    t_b = _tensor(b_id, b_side)
    resume_or_construct(
        store_a, pair_id=a_id, side=a_side, construct=lambda: (t_a, {"last_loss": 0.0})
    )
    resume_or_construct(
        store_a, pair_id=b_id, side=b_side, construct=lambda: (t_b, {"last_loss": 0.0})
    )
    shutil.copytree(first_dir / "recovery_checkpoints", second_dir / "recovery_checkpoints")
    shutil.copy2(
        first_dir / "construction_checkpoint_manifest.json",
        second_dir / "construction_checkpoint_manifest.json",
    )
    store_b = ConstructionCheckpointStore(
        second_dir, fingerprint=protocol_fingerprint(), keys=INFRA_KEYS
    )
    loaded_a = store_b.try_load(a_id, a_side)
    loaded_b = store_b.try_load(b_id, b_side)
    assert loaded_a is not None and loaded_b is not None
    assert torch.equal(loaded_a.tensor, t_a)
    assert torch.equal(loaded_b.tensor, t_b)
    assert tensor_sha256(loaded_a.tensor) == tensor_sha256(t_a)


def test_checkpoint_bytes_stable_if_later_histories_run(tmp_path: Path) -> None:
    store = _store(tmp_path)
    a_id, a_side = INFRA_KEYS[0]
    b_id, b_side = INFRA_KEYS[1]
    store.save_complete(pair_id=a_id, side=a_side, tensor=_tensor(a_id, a_side))
    before = store.checkpoint_path(a_id, a_side).read_bytes()
    store.save_complete(pair_id=b_id, side=b_side, tensor=_tensor(b_id, b_side))
    after = store.checkpoint_path(a_id, a_side).read_bytes()
    assert before == after


def test_restart_order_cannot_alter_ids_seeds_fixtures_or_steps() -> None:
    keys = expected_state_keys()
    assert len(keys) == N_EXPECTED_STATES == 128
    assert keys == [
        (str(pair["pair_id"]), side)
        for pair in confirmation_directional_pairs()
        for side in ("A", "B")
    ]
    fp = protocol_fingerprint()
    assert fp["steps"] == 320
    assert (
        fp["fixture_manifest_sha256"]
        == INTERRUPTED_FILE_SHA256["confirmation_fixture_manifest.json"]
    )
    assert construction_seed(keys[0][0], keys[0][1]) != construction_seed(keys[1][0], keys[1][1])


def test_prepare_does_not_delete_recovery_checkpoints(tmp_path: Path) -> None:
    src = out_dir()
    dest = tmp_path / "art"
    dest.mkdir()
    for name in (
        "registration.json",
        "confirmation_fixture_manifest.json",
        "confirmation_partition_hashes.json",
        "frozen_obj0_c320_registration.json",
        "full_context_confirmation.csv",
        "full_context_confirmation_gates.json",
        "interrupted_run.log",
        "run.log",
        "provenance.json",
    ):
        src_path = src / name
        if src_path.is_file():
            shutil.copy2(src_path, dest / name)
    store = ConstructionCheckpointStore(dest, fingerprint=protocol_fingerprint(), keys=INFRA_KEYS)
    pair_id, side = INFRA_KEYS[0]
    store.save_complete(pair_id=pair_id, side=side, tensor=_tensor(pair_id, side))
    ckpt = store.checkpoint_path(pair_id, side)
    assert ckpt.is_file()
    audit = audit_d06_r01_partial_construction(dest)
    assert str(ckpt.relative_to(dest)) not in audit["durable_partial_states"]
    prepare_d06_r01_infrastructure_recovery(dest)
    assert ckpt.is_file()


def test_live_volume_has_no_reusable_prior_checkpoints() -> None:
    found = search_reusable_prior_checkpoints(out_dir())
    assert found["reusable_prior_checkpoints"] == 0
    assert found["do_not_infer_tensors_from_logs"] is True
    classification = classify_d06_r01_interruption(out_dir())
    assert classification["confirm_holdout_opened"] is False
    assert classification["confirmation_exposure"] is False
    for name in (
        "confirmation_scoring_opened.json",
        "confirmation_results.csv",
        "confirmation_gates.json",
        "scientific_classification.json",
    ):
        assert (out_dir() / name).is_file() is False


def test_checkpoints_are_not_pom_inherited_state(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pair_id, side = INFRA_KEYS[0]
    store.save_complete(pair_id=pair_id, side=side, tensor=_tensor(pair_id, side))
    payload = _payload(store.checkpoint_path(pair_id, side))
    assert_not_pom_inherited_state(payload)
    fp = protocol_fingerprint()
    assert fp["not_pom_inherited_state"] is True
    assert fp["not_resa_persistent_state_budget"] is True
    assert fp["experimental_orchestration_artifact_only"] is True
    assert CHECKPOINT_PROTOCOL_ID == "d06r01-c320-complete-v1"


def test_exposure_still_stops_recovery(tmp_path: Path) -> None:
    src = out_dir()
    dest = tmp_path / "art"
    dest.mkdir()
    for name in (
        "registration.json",
        "confirmation_fixture_manifest.json",
        "confirmation_partition_hashes.json",
        "frozen_obj0_c320_registration.json",
        "full_context_confirmation.csv",
        "full_context_confirmation_gates.json",
        "interrupted_run.log",
        "run.log",
        "provenance.json",
    ):
        src_path = src / name
        if src_path.is_file():
            shutil.copy2(src_path, dest / name)
    (dest / "confirmation_results.csv").write_text("pair_id,ok\n", encoding="utf-8")
    with pytest.raises(InvalidConfigError, match=PARTIAL_CONFIRMATION_EXPOSURE):
        classify_d06_r01_interruption(dest)
