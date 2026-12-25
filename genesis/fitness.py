"""
Multi-objective fitness for MetaField Genesis.

Fitness is evaluated against a simulated field environment that does
not mutate shared live state. All evaluations use explicit seeds.
Specialization is reported via traits; it does not inject task-score bonuses.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Tuple
import math
import random

import torch

from .organism import Organism
from .config import GenesisConfig


@dataclass
class FitnessVector:
    """Multi-objective fitness; never collapsed without explicit weights."""
    prediction: float = 0.0
    adaptation: float = 0.0
    stability: float = 0.0
    efficiency: float = 0.0
    novelty: float = 0.0
    generalization: float = 0.0
    robustness: float = 0.0

    def scalar(self, weights: Optional[Dict[str, float]] = None) -> float:
        w = weights or {
            "prediction": 1.0, "adaptation": 0.8, "stability": 0.6,
            "efficiency": 0.4, "novelty": 0.5, "generalization": 0.7,
            "robustness": 0.5,
        }
        total = 0.0
        weight_sum = 0.0
        for k, v in asdict(self).items():
            wk = w.get(k, 0.0)
            total += wk * v
            weight_sum += abs(wk)
        return total / max(weight_sum, 1e-8)

    def dominates(self, other: "FitnessVector") -> bool:
        self_d = asdict(self)
        other_d = asdict(other)
        ge = all(self_d[k] >= other_d[k] for k in self_d)
        gt = any(self_d[k] > other_d[k] for k in self_d)
        return ge and gt

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FitnessVector":
        return cls(**{k: float(v) for k, v in d.items() if k in cls.__dataclass_fields__})


class FieldEnvironment:
    """Deterministic simulated field for organism evaluation.

    Each episode/organism uses an independently seeded Python RNG and
    torch.Generator. No global torch RNG state is read or written.
    """

    def __init__(self, input_size: int = 8, output_size: int = 4, seed: int = 0):
        self.input_size = input_size
        self.output_size = output_size
        self.base_seed = int(seed)
        self.rng = random.Random(seed)
        self.torch_gen = torch.Generator(device="cpu")
        self.torch_gen.manual_seed(seed)

    def _bind_seed(self, seed: int) -> None:
        """Rebind both RNGs to an explicit seed (independent stream)."""
        self.rng = random.Random(int(seed) & 0x7FFFFFFF)
        self.torch_gen = torch.Generator(device="cpu")
        self.torch_gen.manual_seed(int(seed) & 0x7FFFFFFF)

    def reset(self, seed: Optional[int] = None) -> torch.Tensor:
        if seed is not None:
            self._bind_seed(seed)
        t = torch.linspace(0, 2 * math.pi, self.input_size)
        phase = self.rng.uniform(0, 2 * math.pi)
        noise = torch.randn(self.input_size, generator=self.torch_gen)
        obs = torch.sin(t + phase) + 0.1 * noise
        return obs

    def step(self, obs: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, float]:
        shift = 1
        next_obs = torch.roll(obs, shifts=shift) * 0.9
        if action.numel() >= 1:
            influence = action.mean() * 0.15
            noise = torch.randn(next_obs.shape, generator=self.torch_gen)
            next_obs = next_obs + influence + 0.05 * noise
        target = torch.roll(obs, shifts=shift) * 0.9
        return next_obs, target

    def episode(
        self,
        organism: Organism,
        horizon: int = 20,
        seed: int = 0,
        perturb: float = 0.0,
    ) -> Dict[str, float]:
        obs = self.reset(seed)
        if perturb > 0:
            obs = obs + perturb * torch.randn(obs.shape, generator=self.torch_gen)

        net = organism.phenotype
        net.eval()
        pred_errors = []
        energies = []

        with torch.no_grad():
            for t in range(horizon):
                action = net(obs)
                next_obs, target = self.step(obs, action)
                pred = action[: min(action.numel(), target.numel())]
                tgt = target[: pred.numel()]
                err = torch.mean((pred - tgt) ** 2).item()
                pred_errors.append(err)
                energies.append(torch.norm(action).item())
                obs = next_obs

        mean_err = sum(pred_errors) / max(len(pred_errors), 1)
        mean_energy = sum(energies) / max(len(energies), 1)
        stability = 1.0 / (1.0 + torch.std(torch.tensor(pred_errors)).item())
        return {
            "mean_pred_error": mean_err,
            "mean_energy": mean_energy,
            "stability": stability,
            "final_obs_norm": torch.norm(obs).item(),
        }


class FitnessEvaluator:
    """Evaluates organisms against isolated field environments."""

    def __init__(self, config: GenesisConfig):
        self.config = config
        self.env = FieldEnvironment(
            input_size=config.input_size,
            output_size=config.output_size,
            seed=config.seed,
        )

    def evaluate(self, organism: Organism, generation: int = 0) -> FitnessVector:
        cfg = self.config
        # Independent stream per organism × generation; episodes are further offset.
        base_seed = (int(organism.seed) ^ (generation * 10007) ^ (cfg.seed * 9176)) % (2**31)

        pred_scores = []
        adapt_scores = []
        stab_scores = []
        eff_scores = []
        rob_scores = []

        for ep in range(cfg.eval_episodes):
            seed = (int(organism.seed) ^ (generation * 10007) ^ (ep * 17) ^ (cfg.seed * 9176)) % (2**31)
            stats = self.env.episode(
                organism,
                horizon=cfg.eval_horizon,
                seed=seed,
                perturb=0.0,
            )
            pred_scores.append(1.0 / (1.0 + stats["mean_pred_error"]))
            stab_scores.append(stats["stability"])
            eff_scores.append(1.0 / (1.0 + stats["mean_energy"]))

            rob_stats = self.env.episode(
                organism,
                horizon=cfg.eval_horizon,
                seed=seed,
                perturb=cfg.perturbation_scale,
            )
            rob_scores.append(1.0 / (1.0 + rob_stats["mean_pred_error"]))
            adapt_scores.append(stats["stability"] * pred_scores[-1])

        novelty = 0.5
        if "exploration" in organism.genome.traits:
            novelty = 0.3 + 0.7 * organism.genome.traits["exploration"].value

        gen_score = sum(pred_scores) / len(pred_scores)

        fv = FitnessVector(
            prediction=sum(pred_scores) / len(pred_scores),
            adaptation=sum(adapt_scores) / len(adapt_scores),
            stability=sum(stab_scores) / len(stab_scores),
            efficiency=sum(eff_scores) / len(eff_scores),
            novelty=novelty,
            generalization=gen_score,
            robustness=sum(rob_scores) / len(rob_scores),
        )
        organism.fitness = fv
        organism.adjusted_fitness = fv.scalar(cfg.fitness_weights)
        return fv


class MultiObjectiveFitness:
    """Utilities for Pareto ranking and non-dominated sorting."""

    @staticmethod
    def non_dominated_sort(organisms: List[Organism]) -> List[List[Organism]]:
        fronts: List[List[Organism]] = []
        remaining = list(organisms)
        while remaining:
            front = []
            for i, o in enumerate(remaining):
                dominated = False
                for j, other in enumerate(remaining):
                    if i == j:
                        continue
                    if other.fitness and o.fitness and other.fitness.dominates(o.fitness):
                        dominated = True
                        break
                if not dominated:
                    front.append(o)
            if not front:
                fronts.append(remaining)
                break
            fronts.append(front)
            remaining = [o for o in remaining if o not in front]
        return fronts
