"""Memory Lifecycle Benchmark execution is F10."""

from pom_resa_full.errors import InvalidConfigError


def run_lifecycle(*_args: object, **_kwargs: object) -> None:
    raise InvalidConfigError("lifecycle evaluation is F10")
