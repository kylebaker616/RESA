"""Acquisition-v1 is F11."""

from pom_resa_full.errors import InvalidConfigError


def run_acquisition(*_args: object, **_kwargs: object) -> None:
    raise InvalidConfigError("acquisition evaluation is F11")
