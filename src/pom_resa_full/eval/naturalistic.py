"""Naturalistic evaluation is F12."""

from pom_resa_full.errors import InvalidConfigError


def run_naturalistic(*_args: object, **_kwargs: object) -> None:
    raise InvalidConfigError("naturalistic evaluation is F12")
