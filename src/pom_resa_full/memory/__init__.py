"""Memory subsystem package: explicit no-op variants until later work packages."""

from pom_resa_full.memory.admission import NoOpAdmission
from pom_resa_full.memory.consolidator import NoOpConsolidator
from pom_resa_full.memory.context_state import NoOpContextState
from pom_resa_full.memory.episodic_bank import NoOpEpisodicBank
from pom_resa_full.memory.fast_plastic import NoOpFastPlastic
from pom_resa_full.memory.governance import NoOpMemoryGovernance
from pom_resa_full.memory.metadata import NoOpMetadataStore
from pom_resa_full.memory.retention import NoOpRetention
from pom_resa_full.memory.sparse_router import NoOpSparseRouter

__all__ = [
    "NoOpAdmission",
    "NoOpConsolidator",
    "NoOpContextState",
    "NoOpEpisodicBank",
    "NoOpFastPlastic",
    "NoOpMemoryGovernance",
    "NoOpMetadataStore",
    "NoOpRetention",
    "NoOpSparseRouter",
]
