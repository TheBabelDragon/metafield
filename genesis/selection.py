"""SelectionEngine — tournament, fitness-proportionate, elite preservation."""

from __future__ import annotations

from typing import List, Optional
import random

from .organism import Organism
from .config import GenesisConfig


class SelectionEngine:
    def __init__(self, config: GenesisConfig, rng: Optional[random.Random] = None):
        self.config = config
        self.rng = rng or random.Random(config.seed)

    def tournament(self, candidates: List[Organism], k: Optional[int] = None) -> Organism:
        k = k or self.config.tournament_size
        k = min(k, len(candidates))
        contenders = self.rng.sample(candidates, k)
        return max(contenders, key=lambda o: o.adjusted_fitness)

    def fitness_proportionate(self, candidates: List[Organism]) -> Organism:
        total = sum(max(0.0, o.adjusted_fitness) for o in candidates)
        if total <= 0:
            return self.rng.choice(candidates)
        r = self.rng.uniform(0, total)
        acc = 0.0
        for o in candidates:
            acc += max(0.0, o.adjusted_fitness)
            if acc >= r:
                return o
        return candidates[-1]

    def select_parents(
        self,
        candidates: List[Organism],
        n_pairs: int,
        prefer_compatible: bool = True,
        breeding_engine=None,
    ) -> List[tuple]:
        """Return list of (parent1, parent2) pairs."""
        pairs = []
        elites = self.elites(candidates)
        pool = candidates if not elites else candidates  # full pool for diversity
        for _ in range(n_pairs):
            p1 = self.tournament(pool)
            # try to find a compatible mate
            p2 = self.tournament(pool)
            if prefer_compatible and breeding_engine is not None:
                for _try in range(5):
                    candidate = self.tournament(pool)
                    if candidate.id != p1.id and breeding_engine.are_compatible(p1, candidate):
                        # apply inbreeding penalty probabilistically
                        if breeding_engine.inbreeding_coefficient(p1, candidate) > 0.4:
                            if self.rng.random() < self.config.inbreeding_penalty:
                                continue
                        p2 = candidate
                        break
            if p1.id == p2.id:
                # force different
                others = [o for o in pool if o.id != p1.id]
                if others:
                    p2 = self.rng.choice(others)
            pairs.append((p1, p2))
        return pairs

    def elites(self, organisms: List[Organism], fraction: Optional[float] = None) -> List[Organism]:
        frac = fraction if fraction is not None else self.config.elite_fraction
        n = max(1, int(len(organisms) * frac))
        ranked = sorted(organisms, key=lambda o: o.adjusted_fitness, reverse=True)
        return ranked[:n]
