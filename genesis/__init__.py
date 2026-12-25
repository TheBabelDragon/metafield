"""
MetaField Genesis — Artificial heredity and neural population engine.

v0.2 adds scalable vectorized evaluation, multi-population ecosystems,
checkpointing, a versioned observation API, and the Genesis Observatory.
"""

from .genome import Genome, NodeGene, ConnectionGene, TraitGene, InnovationTracker
from .organism import Organism
from .population import Population
from .breeding import BreedingEngine
from .selection import SelectionEngine
from .fitness import FitnessVector, FitnessEvaluator, MultiObjectiveFitness
from .speciation import Species, SpeciationEngine
from .config import GenesisConfig
from .provenance import InheritanceReport, GeneProvenance
from .vectorized import VectorizedFitnessEvaluator, BatchedPhenotype
from .checkpoint import CheckpointStore, CheckpointMeta, CheckpointRestoreError
from .ecosystem import Ecosystem, EcosystemConfig, EnvironmentRegime, IslandPopulation
from .observation import ObservationAPI

__all__ = [
    "Genome",
    "NodeGene",
    "ConnectionGene",
    "TraitGene",
    "InnovationTracker",
    "Organism",
    "Population",
    "BreedingEngine",
    "SelectionEngine",
    "FitnessVector",
    "FitnessEvaluator",
    "MultiObjectiveFitness",
    "Species",
    "SpeciationEngine",
    "GenesisConfig",
    "InheritanceReport",
    "GeneProvenance",
    "VectorizedFitnessEvaluator",
    "BatchedPhenotype",
    "CheckpointStore",
    "CheckpointMeta",
    "CheckpointRestoreError",
    "Ecosystem",
    "EcosystemConfig",
    "EnvironmentRegime",
    "IslandPopulation",
    "ObservationAPI",
]

__version__ = "0.2.0"
