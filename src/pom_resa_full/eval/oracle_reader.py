"""Oracle reader qualification is F02."""

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.memory.contracts import VARIANT_UNIMPLEMENTED


class OracleReader:
    name = "oracle_reader"
    variant = VARIANT_UNIMPLEMENTED

    def qualify(self) -> None:
        raise InvalidConfigError("oracle reader qualification is F02")
