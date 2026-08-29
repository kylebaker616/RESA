"""TBPTT is not authorized until memory training (F03+)."""

from pom_resa_full.errors import InvalidConfigError


def build_tbptt(*_args: object, **_kwargs: object) -> None:
    raise InvalidConfigError("TBPTT is not authorized until F03")
