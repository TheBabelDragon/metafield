"""
MetaField Genesis v0.1 — Artificial heredity and neural population engine.

Breeding-first evolution of neural organisms inside MetaField's simulated field.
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
]

__version__ = "0.1.0"
