from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import pytest
import torch

from pom_resa_full.errors import CanonicalStateError, UnknownStateFieldError
from pom_resa_full.state.census import census_state, logical_bytes
from pom_resa_full.state.fixtures import make_state
from pom_resa_full.state.hashing import domain_hash, hash_state
from pom_resa_full.state.schema import (
    EpisodicState,
    IntegratedMemoryState,
    empty_state,
    states_equal,
)
from pom_resa_full.state.serializer import TENSORS_NAME, load_state, save_state


def test_empty_state_round_trip(tmp_path: Path) -> None:
    state = empty_state(metadata={"work_package": "F01"})
    save_state(state, tmp_path)
    restored = load_state(tmp_path)
    assert states_equal(state, restored)
    assert hash_state(state) == hash_state(restored)
    assert not (tmp_path / TENSORS_NAME).exists()


def test_all_optional_state_combinations_round_trip(tmp_path: Path) -> None:
    hashes: set[str] = set()
    for e, s, f, r in product([False, True], repeat=4):
        state = make_state(with_e=e, with_s=s, with_f=f, with_r=r, seed=3)
        dest = tmp_path / f"{int(e)}{int(s)}{int(f)}{int(r)}"
        save_state(state, dest)
        restored = load_state(dest)
        assert states_equal(state, restored)
        digest = hash_state(restored)
        assert digest == hash_state(state)
        hashes.add(digest)
        census = census_state(state, snapshot_dir=dest)
        expected = sum(logical_bytes(t) for t in state.tensor_map().values())
        assert census.total_logical_bytes == expected
    assert len(hashes) == 16


def test_round_trip_is_byte_identical_for_populated_e(tmp_path: Path) -> None:
    state = make_state(with_e=True, seed=9)
    save_state(state, tmp_path)
    restored = load_state(tmp_path)
    assert state.E is not None and restored.E is not None
    assert torch.equal(state.E.keys, restored.E.keys)
    assert torch.equal(state.E.values, restored.E.values)


def test_unknown_json_field_rejected(tmp_path: Path) -> None:
    state = empty_state()
    save_state(state, tmp_path)
    payload = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    payload["extra_secret"] = "nope"
    (tmp_path / "state.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(UnknownStateFieldError, match="unknown state.json"):
        load_state(tmp_path)


def test_unknown_tensor_field_rejected(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    state = make_state(with_e=True, seed=1)
    save_state(state, tmp_path)
    tensors = dict(state.tensor_map())
    tensors["E.secret"] = torch.zeros(1)
    save_file(tensors, str(tmp_path / TENSORS_NAME))
    with pytest.raises(UnknownStateFieldError, match="undeclared safetensors"):
        load_state(tmp_path)


def test_unknown_metadata_key_rejected() -> None:
    with pytest.raises(UnknownStateFieldError, match="unknown metadata"):
        IntegratedMemoryState(metadata={"hidden_label": "leak"})


def test_nan_rejected() -> None:
    keys = torch.zeros(2, 4)
    keys[0, 0] = float("nan")
    with pytest.raises(CanonicalStateError, match="NaN"):
        EpisodicState(
            keys=keys,
            values=torch.zeros(2, 8),
            occupancy=torch.zeros(2),
            strength=torch.zeros(2),
        )


def test_domain_separated_hashes_differ_for_same_bytes() -> None:
    payload = b"abc"
    assert domain_hash("E", payload) != domain_hash("S", payload)


def test_lineage_parent_changes_hash() -> None:
    a = empty_state()
    b = a.with_parent(hash_state(a), increment=True)
    assert hash_state(a) != hash_state(b)
    assert b.lineage_parent_hash == hash_state(a)
