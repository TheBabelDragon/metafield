"""Configuration for MetaField Genesis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class GenesisConfig:
    """All tunable parameters for Genesis experiments."""

    # Population
    population_size: int = 100
    generations: int = 10

    # Network structure (initial / bounds)
    input_size: int = 8
    output_size: int = 4
    initial_hidden: int = 4
    max_nodes: int = 64
    max_connections: int = 256

    # Breeding / mutation
    compatibility_threshold: float = 3.0
    c1: float = 1.0          # excess coefficient
    c2: float = 1.0          # disjoint coefficient
    c3: float = 0.4          # weight difference coefficient
    mutation_rate_weight: float = 0.8
    mutation_rate_add_node: float = 0.03
    mutation_rate_add_conn: float = 0.05
    mutation_rate_toggle: float = 0.01
    mutation_rate_activation: float = 0.02
    mutation_rate_trait: float = 0.05
    weight_mutation_power: float = 0.5
    weight_replace_rate: float = 0.1
    interspecies_mating_rate: float = 0.001

    # Selection
    elite_fraction: float = 0.1
    tournament_size: int = 3
    survival_threshold: float = 0.2   # fraction that reproduce within species
    fitness_sharing: bool = True
    inbreeding_penalty: float = 0.3
    max_shared_ancestry: int = 2      # generations of shared ancestors before penalty

    # Speciation
    species_stagnation_gens: int = 15
    min_species_size: int = 2

    # Fitness weights (multi-objective → scalar for ranking when needed)
    fitness_weights: Dict[str, float] = field(default_factory=lambda: {
        "prediction": 1.0,
        "adaptation": 0.8,
        "stability": 0.6,
        "efficiency": 0.4,
        "novelty": 0.5,
        "generalization": 0.7,
        "robustness": 0.5,
    })

    # Reproducibility
    seed: int = 42
    deterministic: bool = True

    # Evaluation
    eval_episodes: int = 5
    eval_horizon: int = 20
    perturbation_scale: float = 0.1

    # Scaling / vectorized evaluation (Genesis massive)
    device: str = "auto"           # auto | cpu | cuda
    eval_shard_size: int = 512
    use_vectorized_eval: bool = True
    checkpoint_dir: str = "checkpoints/genesis"
    checkpoint_interval: int = 0   # 0 = disabled at Population level

    def to_dict(self) -> Dict[str, Any]:
        return {
            k: (v if not isinstance(v, dict) else dict(v))
            for k, v in self.__dict__.items()
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GenesisConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
