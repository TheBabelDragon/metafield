"""Speciation — genetic distance based species maintenance."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Optional
import random

from .organism import Organism
from .breeding import BreedingEngine
from .config import GenesisConfig


@dataclass
class Species:
    species_id: int
    members: List[Organism] = field(default_factory=list)
    representative: Optional[Organism] = None
    best_fitness: float = 0.0
    generations_since_improvement: int = 0
    created_generation: int = 0

    def update_representative(self) -> None:
        if self.members:
            self.representative = max(self.members, key=lambda o: o.adjusted_fitness)
            self.best_fitness = max(self.best_fitness, self.representative.adjusted_fitness)

    def mean_fitness(self) -> float:
        if not self.members:
            return 0.0
        return sum(o.adjusted_fitness for o in self.members) / len(self.members)


class SpeciationEngine:
    def __init__(self, config: GenesisConfig, breeding: BreedingEngine, rng: Optional[random.Random] = None):
        self.config = config
        self.breeding = breeding
        self.rng = rng or random.Random(config.seed)
        self.species: Dict[int, Species] = {}
        self._next_id = 0

    def _new_species(self, founder: Organism, generation: int) -> Species:
        sid = self._next_id
        self._next_id += 1
        sp = Species(species_id=sid, members=[founder], representative=founder,
                     created_generation=generation)
        founder.species_id = sid
        founder.genome.species_id = sid
        self.species[sid] = sp
        return sp

    def speciate(self, organisms: List[Organism], generation: int) -> List[Species]:
        """Assign every organism to a species; create new species as needed."""
        for sp in self.species.values():
            sp.members = []

        for org in organisms:
            placed = False
            for sp in self.species.values():
                if sp.representative is None:
                    continue
                dist = self.breeding.compatibility_distance(org.genome, sp.representative.genome)
                if dist < self.config.compatibility_threshold:
                    sp.members.append(org)
                    org.species_id = sp.species_id
                    org.genome.species_id = sp.species_id
                    placed = True
                    break
            if not placed:
                self._new_species(org, generation)

        empty = [sid for sid, sp in self.species.items() if not sp.members]
        for sid in empty:
            del self.species[sid]

        for sp in self.species.values():
            old_best = sp.best_fitness
            sp.update_representative()
            if sp.best_fitness > old_best + 1e-6:
                sp.generations_since_improvement = 0
            else:
                sp.generations_since_improvement += 1

        return list(self.species.values())

    def apply_fitness_sharing(self, organisms: List[Organism]) -> None:
        """
        Adjust fitness by species size from *raw* scalar fitness.
        Always recomputes from FitnessVector.scalar to avoid compounding
        divisions across generations.
        """
        if not self.config.fitness_sharing:
            for org in organisms:
                if org.fitness is not None:
                    org.adjusted_fitness = org.fitness.scalar(self.config.fitness_weights)
            return
        for org in organisms:
            raw = org.fitness.scalar(self.config.fitness_weights) if org.fitness is not None else org.adjusted_fitness
            if org.species_id is not None and org.species_id in self.species:
                size = max(1, len(self.species[org.species_id].members))
                org.adjusted_fitness = raw / size
            else:
                org.adjusted_fitness = raw

    def cull_stagnant(self) -> None:
        stagnant = [
            sid for sid, sp in self.species.items()
            if sp.generations_since_improvement >= self.config.species_stagnation_gens
            and len(self.species) > 1
        ]
        for sid in stagnant:
            del self.species[sid]
