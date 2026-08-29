"""Training curriculum is not authorized until F03."""

from pom_resa_full.errors import InvalidConfigError


def build_curriculum(*_args: object, **_kwargs: object) -> None:
    raise InvalidConfigError("curriculum is not authorized until F03")
