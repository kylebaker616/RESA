"""Stage controller is not authorized until later work packages."""

from pom_resa_full.errors import InvalidConfigError


def build_stage_controller(*_args: object, **_kwargs: object) -> None:
    raise InvalidConfigError("stage controller is not authorized in F01")
