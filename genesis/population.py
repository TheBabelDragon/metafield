"""Population management, generational loop, statistics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import random
import statistics

from .genome import Genome, InnovationTracker
from .organism import Organism
from .breeding import BreedingEngine
from .selection import SelectionEngine
from .speciation import SpeciationEngine
from .fitness import FitnessEvaluator
from .config import GenesisConfig


@dataclass
class GenerationReport:
    generation: int
    population_size: int
    best_fitness: float
    mean_fitness: float
    median_fitness: float
    species_count: int
    genetic_diversity: float
    successful_reproductions: int
    mutation_events: int
    trait_frequencies: Dict[str, float]
    lineage_survival: float
    best_organism_id: str
    hybrid_count: int = 0
    cross_specialization_matings: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "generation": self.generation, "population_size": self.population_size,
            "best_fitness": self.best_fitness, "mean_fitness": self.mean_fitness,
            "median_fitness": self.median_fitness, "species_count": self.species_count,
            "genetic_diversity": self.genetic_diversity,
            "successful_reproductions": self.successful_reproductions,
            "mutation_events": self.mutation_events, "trait_frequencies": self.trait_frequencies,
            "lineage_survival": self.lineage_survival, "best_organism_id": self.best_organism_id,
            "hybrid_count": self.hybrid_count,
            "cross_specialization_matings": self.cross_specialization_matings,
        }


class Population:
    def __init__(self, config: Optional[GenesisConfig] = None):
        self.config = config or GenesisConfig()
        self.rng = random.Random(self.config.seed)
        self.innov = InnovationTracker()
        self.breeding = BreedingEngine(self.config, self.innov, self.rng)
        self.selection = SelectionEngine(self.config, self.rng)
        self.speciation = SpeciationEngine(self.config, self.breeding, self.rng)
        self.evaluator = FitnessEvaluator(self.config)
        self.organisms: List[Organism] = []
        self.generation: int = 0
        self.history: List[GenerationReport] = []
        self._id_set: set = set()
        self._vec_eval = None

    def _register(self, org: Organism) -> None:
        """Register organism into this population.

        Atomic: on any failure the population is left unchanged (no half-inserted
        id in ``_id_set`` without a matching organism entry, and vice versa).
        """
        if org.id in self._id_set:
            raise ValueError(f"Duplicate organism id: {org.id}")
        # Stage offline, then commit with rollback so a mid-assign failure
        # cannot leave a ghost id or an unindexed organism.
        prev_ids = self._id_set
        prev_orgs = self.organisms
        new_ids = set(prev_ids)
        new_ids.add(org.id)
        new_orgs = list(prev_orgs)
        new_orgs.append(org)
        try:
            self.organisms = new_orgs
            self._id_set = new_ids
        except Exception:
            self.organisms = prev_orgs
            self._id_set = prev_ids
            raise

    def initialize(self, specializations: Optional[List[str]] = None) -> None:
        self.organisms.clear()
        self._id_set.clear()
        n = self.config.population_size
        specs = specializations or ["predictor", "adapter"]
        half = n // 2
        for i in range(n):
            if i < half:
                spec = specs[0]
            elif i < 2 * half and len(specs) > 1:
                spec = specs[1]
            else:
                spec = self.rng.choice(specs)
            g = Genome.create_minimal(
                self.config.input_size, self.config.output_size,
                self.innov, self.rng, specialization=spec)
            self.breeding.mutate(g)
            from .organism import make_organism_id
            org = Organism(
                genome=g,
                organism_id=make_organism_id(self.rng),
                generation=0,
                seed=self.rng.randint(0, 2**31 - 1),
            )
            self._register(org)
        self.generation = 0
        self._evaluate_all()
        self.speciation.speciate(self.organisms, 0)
        self.speciation.apply_fitness_sharing(self.organisms)
        self.history.append(self._report(0, 0, 0))

    def _evaluate_all(self) -> None:
        """Evaluate every organism.

        When ``config.use_vectorized_eval`` is True and the population is large
        enough, vectorized evaluation is used. Failures propagate to the caller;
        sequential evaluation is *never* used as an automatic fallback after a
        vectorized failure. Sequential evaluation runs only when vectorized
        eval is explicitly disabled (or the population is tiny).
        """
        use_vec = bool(getattr(self.config, "use_vectorized_eval", False)) and len(self.organisms) > 4
        if use_vec:
            from .vectorized import VectorizedFitnessEvaluator
            if self._vec_eval is None:
                self._vec_eval = VectorizedFitnessEvaluator(
                    self.config, device=getattr(self.config, "device", "auto"))
            # Do not catch: vectorized failures must surface.
            self._vec_eval.evaluate_population(self.organisms, self.generation)
            # Hard-fail non-finite fitness (no silent clamp / sequential substitution).
            for i, org in enumerate(self.organisms):
                fv = org.fitness
                if fv is None:
                    raise ValueError(f"vectorized evaluation left organism {org.id} without fitness")
                components = (
                    fv.prediction, fv.adaptation, fv.stability, fv.efficiency,
                    fv.novelty, fv.generalization, fv.robustness,
                )
                if any(c != c or c in (float("inf"), float("-inf")) for c in components):
                    raise ValueError(
                        f"vectorized evaluation produced non-finite fitness for "
                        f"organism index {i} (id={org.id})"
                    )
            return
        for org in self.organisms:
            self.evaluator.evaluate(org, self.generation)

    def step(self) -> GenerationReport:
        cfg = self.config
        elites = self.selection.elites(self.organisms)
        n_offspring = cfg.population_size - len(elites)
        pairs = self.selection.select_parents(
            self.organisms, n_offspring, prefer_compatible=True, breeding_engine=self.breeding)
        new_orgs: List[Organism] = []
        mutation_count = hybrid_count = cross_spec_count = 0
        for e in elites:
            child = e.clone(new_id=True, rng=self.rng)
            child.generation = self.generation + 1
            child.parent_ids = (e.id,)
            child.ancestry.parent_ids = (e.id,)
            child.ancestry.generation = self.generation + 1
            child.ancestry.inheritance_notes = {"elite": "true"}
            new_orgs.append(child)
        for p1, p2 in pairs:
            child = self.breeding.reproduce(p1, p2, self.generation + 1)
            mutation_count += len(child.ancestry.mutation_events)
            notes = child.ancestry.inheritance_notes
            if notes.get("cross_spec_mating") == "true":
                cross_spec_count += 1
            if notes.get("mixed_inheritance") == "true":
                hybrid_count += 1
            new_orgs.append(child)
        self.organisms = []
        self._id_set.clear()
        for o in new_orgs:
            self._register(o)
        self.generation += 1
        self._evaluate_all()
        self.speciation.speciate(self.organisms, self.generation)
        self.speciation.apply_fitness_sharing(self.organisms)
        self.speciation.cull_stagnant()
        report = self._report(mutation_count, len(pairs), hybrid_count, cross_spec_count)
        self.history.append(report)
        return report

    def _report(self, mutation_count: int, reproductions: int, hybrid_count: int,
                cross_spec_count: int = 0) -> GenerationReport:
        fits = [o.adjusted_fitness for o in self.organisms]
        best = max(self.organisms, key=lambda o: o.adjusted_fitness)
        hashes = {o.genome.structural_hash() for o in self.organisms}
        diversity = len(hashes) / max(len(self.organisms), 1)
        trait_freq: Dict[str, float] = {}
        for name in ("prediction_bias", "exploration", "energy_efficiency"):
            vals = [o.genome.traits[name].value for o in self.organisms if name in o.genome.traits]
            trait_freq[name] = sum(vals) / max(len(vals), 1) if vals else 0.0
        specs = [o.genome.traits.get("specialization") for o in self.organisms]
        for allele in ("predictor", "adapter", "general"):
            count = sum(1 for s in specs if s and s.allele == allele)
            trait_freq[f"spec_{allele}"] = count / max(len(self.organisms), 1)
        with_parents = sum(1 for o in self.organisms if o.parent_ids)
        lineage_survival = with_parents / max(len(self.organisms), 1)
        return GenerationReport(
            generation=self.generation, population_size=len(self.organisms),
            best_fitness=max(fits) if fits else 0.0,
            mean_fitness=statistics.mean(fits) if fits else 0.0,
            median_fitness=statistics.median(fits) if fits else 0.0,
            species_count=len(self.speciation.species), genetic_diversity=diversity,
            successful_reproductions=reproductions, mutation_events=mutation_count,
            trait_frequencies=trait_freq, lineage_survival=lineage_survival,
            best_organism_id=best.id, hybrid_count=hybrid_count,
            cross_specialization_matings=cross_spec_count)

    def run(self, generations: Optional[int] = None) -> List[GenerationReport]:
        gens = generations if generations is not None else self.config.generations
        if not self.organisms:
            self.initialize()
        return [self.step() for _ in range(gens)]

    def find_hybrids(self) -> List[Organism]:
        return [o for o in self.organisms if o.ancestry.inheritance_notes.get("hybrid")]

    def summary(self) -> str:
        lines = [f"Population gen={self.generation} size={len(self.organisms)}"]
        for r in self.history[-5:]:
            lines.append(
                f"  gen {r.generation}: best={r.best_fitness:.4f} mean={r.mean_fitness:.4f} "
                f"spp={r.species_count} div={r.genetic_diversity:.3f} hybrids={r.hybrid_count}")
        return "\n".join(lines)
