"""F09 staged unfreezing: controller -> S-gov read projection -> limited joint.

Backbone, E router, Cpsi, GDN2 operator, query-bias, F, and F07 learned
admission/retention remain frozen. enable_context_gate stays false.
"""

from __future__ import annotations

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.memory.governance import SelectiveUseGovernance

STAGE_CONTROLLER_ONLY = "controller_only"
STAGE_SIDECAR = "sidecar_projections"
STAGE_JOINT = "limited_joint"
STAGES: tuple[str, ...] = (STAGE_CONTROLLER_ONLY, STAGE_SIDECAR, STAGE_JOINT)


def apply_stage(governance: SelectiveUseGovernance, stage: str) -> dict[str, bool]:
    """Freeze/unfreeze F09 modules for the named stage. Returns trainable flags."""
    if stage not in STAGES:
        raise InvalidConfigError(f"unknown F09 stage {stage!r}")
    if stage == STAGE_CONTROLLER_ONLY:
        governance.unfreeze_heads()
        governance.freeze_sidecar()
    elif stage == STAGE_SIDECAR:
        governance.freeze_heads()
        governance.unfreeze_sidecar()
    else:
        governance.unfreeze_heads()
        governance.unfreeze_sidecar()
    return {
        "heads_trainable": any(p.requires_grad for p in governance.head_parameter_list()),
        "sidecar_trainable": any(p.requires_grad for p in governance.sidecar_parameter_list()),
        "backbone_frozen": True,
        "context_gate_off": True,
        "f_frozen": True,
    }
