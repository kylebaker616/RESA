from __future__ import annotations

import pytest
import torch

from pom_resa_full.errors import HiddenCarrierError
from pom_resa_full.state.sanitation import (
    Workspace,
    WriteProposal,
    sanitize_namespace,
    scan_object_hidden_carriers,
)
from pom_resa_full.state.schema import empty_state


def test_sanitation_destroys_w_p_kv_and_token_history() -> None:
    state = empty_state()
    namespace = {
        "W": Workspace(
            input_ids=torch.tensor([[1, 2, 3]]),
            token_history=[1, 2, 3],
            past_key_values=("kv",),
        ),
        "P": WriteProposal(candidate_keys=torch.zeros(2, 4)),
        "token_history": [9, 9],
        "past_key_values": ("hidden-kv",),
        "canonical_state": state,
        "decoder": "static",
    }
    report = sanitize_namespace(namespace, canonical_state=state, fail_closed=True)
    assert namespace["W"] is None
    assert namespace["P"] is None
    assert namespace["token_history"] is None
    assert namespace["past_key_values"] is None
    assert namespace["canonical_state"] is state
    assert report.ok
    assert "W" in report.destroyed
    assert "canonical_state" in report.preserved


def test_undeclared_session_tensor_fails_closed() -> None:
    namespace = {"secret_carry": torch.ones(3), "canonical_state": empty_state()}
    with pytest.raises(HiddenCarrierError, match="secret_carry"):
        sanitize_namespace(namespace, fail_closed=True)


def test_scan_ignores_null_workspace_attr() -> None:
    class Holder:
        def __init__(self) -> None:
            self.workspace = None
            self.state = empty_state()

    found = scan_object_hidden_carriers(Holder(), declared={"state"})
    assert found == []
