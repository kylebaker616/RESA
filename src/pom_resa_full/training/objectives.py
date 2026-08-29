"""Training objectives are not authorized until F03."""

from pom_resa_full.errors import InvalidConfigError


def build_objectives(*_args: object, **_kwargs: object) -> None:
    raise InvalidConfigError("training objectives are not authorized until F03")
