"""Multi-population evolutionary ecosystems with migration, regimes, and events."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import uuid

from .config import GenesisConfig
from .genome import InnovationTracker
from .organism import Organism
from .population import Population, GenerationReport
from .checkpoint import CheckpointStore, capture_rng_bundle, restore_rng_bundle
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
