"""Multi-population evolutionary ecosystems with migration, regimes, and events."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import uuid

from .config import GenesisConfig
from .genome import InnovationTracker
from .organism import Organism
from .population import Population, GenerationReport
from .checkpoint import CheckpointStore
from .vectorized import VectorizedFitnessEvaluator, resolve_device


@dataclass
class EnvironmentRegime:
    name: str = "default"
    fitness_weights: Dict[str, float] = field(default_factory=lambda: {
        "prediction": 1.0, "adaptation": 0.8, "stability": 0.6,
        "efficiency": 0.4, "novelty": 0.5, "generalization": 0.7, "robustness": 0.5,
    })
    perturbation_scale: float = 0.1
    catastrophe_probability: float = 0.0
    catastrophe_mortality: float = 0.3
    resource_level: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "fitness_weights": dict(self.fitness_weights),
            "perturbation_scale": self.perturbation_scale,
            "catastrophe_probability": self.catastrophe_probability,
            "catastrophe_mortality": self.catastrophe_mortality,
            "resource_level": self.resource_level,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EnvironmentRegime":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class MigrationEvent:
    generation: int
    source_pop: str
    target_pop: str
    migrant_ids: List[str]
    count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "generation": self.generation,
            "source_pop": self.source_pop,
            "target_pop": self.target_pop,
            "migrant_ids": self.migrant_ids,
            "count": self.count,
        }


@dataclass
class EcosystemConfig:
    experiment_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    population_configs: List[Dict[str, Any]] = field(default_factory=list)
    migration_rate: float = 0.02
    migration_interval: int = 5
    inter_population_breeding: bool = False
    inter_breed_rate: float = 0.01
    device: str = "auto"
    checkpoint_dir: str = "checkpoints/genesis"
    checkpoint_interval: int = 10
    retention: str = "full"
    scale: str = "development"

    SCALE_SIZES = {
        "development": 1_000,
        "workstation": 10_000,
        "heavy": 100_000,
        "distributed": 1_000_000,
    }

    def default_pop_size(self) -> int:
        return self.SCALE_SIZES.get(self.scale, 1_000)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "population_configs": list(self.population_configs),
            "migration_rate": self.migration_rate,
            "migration_interval": self.migration_interval,
            "inter_population_breeding": self.inter_population_breeding,
            "inter_breed_rate": self.inter_breed_rate,
            "device": self.device,
            "checkpoint_dir": self.checkpoint_dir,
            "checkpoint_interval": self.checkpoint_interval,
            "retention": self.retention,
            "scale": self.scale,
        }


class IslandPopulation:
    def __init__(self, name: str, config: GenesisConfig, regime: Optional[EnvironmentRegime] = None,
                 shared_innov: Optional[InnovationTracker] = None, device: str = "auto"):
        self.name = name
        self.config = config
        self.regime = regime or EnvironmentRegime(name=name)
        self.config.fitness_weights = dict(self.regime.fitness_weights)
        self.config.perturbation_scale = self.regime.perturbation_scale
        self.pop = Population(self.config)
        if shared_innov is not None:
            self.pop.innov = shared_innov
            self.pop.breeding.innov = shared_innov
        self.device = device
        self.vectorized = VectorizedFitnessEvaluator(self.config, device=device)
        self.use_vectorized = True
        self.extinct = False
        self.event_log: List[Dict[str, Any]] = []

    def initialize(self, specializations: Optional[List[str]] = None) -> None:
        self.pop.initialize(specializations=specializations)
        if self.use_vectorized:
            self.vectorized.evaluate_population(self.pop.organisms, self.pop.generation)

    def step(self) -> GenerationReport:
        if self.extinct or not self.pop.organisms:
            self.extinct = True
            return GenerationReport(
                generation=self.pop.generation, population_size=0, best_fitness=0.0,
                mean_fitness=0.0, median_fitness=0.0, species_count=0, genetic_diversity=0.0,
                successful_reproductions=0, mutation_events=0, trait_frequencies={},
                lineage_survival=0.0, best_organism_id="",
            )
        if self.pop.rng.random() < self.regime.catastrophe_probability:
            self._apply_catastrophe()
