"""Memory subsystem package: explicit no-op variants until later work packages."""

from pom_resa_full.memory.admission import AlwaysWriteAdmission, LearnedAdmission, NoOpAdmission
from pom_resa_full.memory.consolidator import (
    DeterministicThresholdConsolidator,
    FixedRawCommit,
    LearnedBoundaryConsolidator,
    NoOpConsolidator,
)
from pom_resa_full.memory.context_state import GDN2ContextState, NoOpContextState
from pom_resa_full.memory.episodic_bank import NoOpEpisodicBank, SparseEpisodicBank
from pom_resa_full.memory.fast_plastic import MoNeDeltaFastPlastic, NoOpFastPlastic
from pom_resa_full.memory.governance import (
    AlwaysUseEGovernance,
    NoOpMemoryGovernance,
    SelectiveUseGovernance,
    StatelessTrustGovernance,
)
from pom_resa_full.memory.kv_writer import MatchedKVWriter, NoOpKVWriter
from pom_resa_full.memory.metadata import NoOpMetadataStore
from pom_resa_full.memory.provenance import ResearchProvenanceStore
from pom_resa_full.memory.retention import FIFORetention, LearnedRetention, NoOpRetention
from pom_resa_full.memory.sparse_router import (
    FirstEmptyRouter,
    IndependentScoreTopKRouter,
    NoOpSparseRouter,
)

__all__ = [
    "AlwaysUseEGovernance",
    "AlwaysWriteAdmission",
    "DeterministicThresholdConsolidator",
    "FIFORetention",
    "FirstEmptyRouter",
    "FixedRawCommit",
    "GDN2ContextState",
    "IndependentScoreTopKRouter",
    "LearnedAdmission",
    "LearnedBoundaryConsolidator",
    "LearnedRetention",
    "MatchedKVWriter",
    "MoNeDeltaFastPlastic",
    "NoOpAdmission",
    "NoOpConsolidator",
    "NoOpContextState",
    "NoOpEpisodicBank",
    "NoOpFastPlastic",
    "NoOpKVWriter",
    "NoOpMemoryGovernance",
    "NoOpMetadataStore",
    "NoOpRetention",
    "NoOpSparseRouter",
    "ResearchProvenanceStore",
    "SelectiveUseGovernance",
    "SparseEpisodicBank",
    "StatelessTrustGovernance",
]
