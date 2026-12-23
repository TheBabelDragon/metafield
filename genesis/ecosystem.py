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
        report = self.pop.step()
        if self.use_vectorized and self.pop.organisms:
            self.vectorized.evaluate_population(self.pop.organisms, self.pop.generation)
            fits = [o.adjusted_fitness for o in self.pop.organisms]
            if fits:
                report.best_fitness = max(fits)
                report.mean_fitness = sum(fits) / len(fits)
                report.median_fitness = sorted(fits)[len(fits) // 2]
                best = max(self.pop.organisms, key=lambda o: o.adjusted_fitness)
                report.best_organism_id = best.id
        return report

    def _apply_catastrophe(self) -> None:
        n = len(self.pop.organisms)
        kill = max(1, int(n * self.regime.catastrophe_mortality))
        ranked = sorted(self.pop.organisms, key=lambda o: o.adjusted_fitness)
        victims = ranked[:kill]
        victim_ids = {o.id for o in victims}
        self.pop.organisms = [o for o in self.pop.organisms if o.id not in victim_ids]
        self.pop._id_set = {o.id for o in self.pop.organisms}
        self.event_log.append({"type": "catastrophe", "generation": self.pop.generation, "killed": kill, "remaining": len(self.pop.organisms)})
        if len(self.pop.organisms) < 2:
            self.extinct = True

    def receive_migrants(self, migrants: List[Organism]) -> None:
        """Accept migrants up to restoring capacity toward original population size."""
        capacity = self.config.population_size
        for m in migrants:
            if len(self.pop.organisms) >= capacity:
                break
            clone = m.clone(new_id=True)
            clone.ancestry.inheritance_notes["migrant"] = "true"
            clone.ancestry.inheritance_notes["origin"] = m.id
            if clone.id not in self.pop._id_set:
                self.pop._register(clone)

    def export_migrants(self, count: int) -> List[Organism]:
        """Select and remove migrants from this island (population conserved on export)."""
        if count <= 0 or len(self.pop.organisms) < 2:
            return []
        ranked = sorted(self.pop.organisms, key=lambda o: o.adjusted_fitness, reverse=True)
        elite_n = max(1, len(ranked) // 10)
        pool = ranked[elite_n:] if len(ranked) > elite_n + 1 else ranked[1:]
        k = min(count, len(pool), max(0, len(self.pop.organisms) - 2))
        if k <= 0:
            return []
        chosen = self.pop.rng.sample(pool, k)
        chosen_ids = {c.id for c in chosen}
        self.pop.organisms = [o for o in self.pop.organisms if o.id not in chosen_ids]
        self.pop._id_set = {o.id for o in self.pop.organisms}
        return [c.clone(new_id=False) for c in chosen]

    def snapshot(self) -> Dict[str, Any]:
        fits = [o.adjusted_fitness for o in self.pop.organisms]
        return {
            "name": self.name, "generation": self.pop.generation, "size": len(self.pop.organisms),
            "extinct": self.extinct, "best_fitness": max(fits) if fits else 0.0,
            "mean_fitness": sum(fits) / len(fits) if fits else 0.0,
            "species_count": len(self.pop.speciation.species), "regime": self.regime.to_dict(),
            "events": list(self.event_log[-20:]),
        }


class Ecosystem:
    def __init__(self, eco_config: Optional[EcosystemConfig] = None):
        self.eco_config = eco_config or EcosystemConfig()
        self.islands: Dict[str, IslandPopulation] = {}
        self.shared_innov = InnovationTracker()
        self.generation = 0
        self.migration_log: List[MigrationEvent] = []
        self.checkpoint_store = CheckpointStore(self.eco_config.checkpoint_dir)
        self.device = resolve_device(self.eco_config.device)
        self._branch_id: Optional[str] = None

    def add_island(self, name: str, pop_size: Optional[int] = None,
                   regime: Optional[EnvironmentRegime] = None, seed: Optional[int] = None) -> IslandPopulation:
        cfg = GenesisConfig(
            population_size=pop_size or self.eco_config.default_pop_size(),
            seed=seed if seed is not None else (hash(self.eco_config.experiment_id) % 100000 + len(self.islands)),
        )
        if cfg.population_size >= 10_000:
            cfg.eval_episodes, cfg.eval_horizon = 2, 10
        elif cfg.population_size >= 1_000:
            cfg.eval_episodes, cfg.eval_horizon = 3, 12
        island = IslandPopulation(name=name, config=cfg, regime=regime,
                                  shared_innov=self.shared_innov, device=str(self.device))
        self.islands[name] = island
        return island

    def initialize_default(self, n_islands: int = 2, pop_size: Optional[int] = None,
                           specializations: Optional[List[str]] = None) -> None:
        regimes = [
            EnvironmentRegime(name="stable", fitness_weights={
                "prediction": 1.2, "adaptation": 0.5, "stability": 1.0, "efficiency": 0.6,
                "novelty": 0.3, "generalization": 0.8, "robustness": 0.7},
                perturbation_scale=0.05),
            EnvironmentRegime(name="volatile", fitness_weights={
                "prediction": 0.6, "adaptation": 1.2, "stability": 0.4, "efficiency": 0.3,
                "novelty": 1.0, "generalization": 0.5, "robustness": 1.0},
                perturbation_scale=0.25, catastrophe_probability=0.05, catastrophe_mortality=0.2),
            EnvironmentRegime(name="scarce", fitness_weights={
                "prediction": 0.8, "adaptation": 0.7, "stability": 0.7, "efficiency": 1.5,
                "novelty": 0.4, "generalization": 0.6, "robustness": 0.6},
                perturbation_scale=0.1, resource_level=0.5),
        ]
        for i in range(n_islands):
            r = regimes[i % len(regimes)]
            island = self.add_island(f"island_{i}", pop_size=pop_size, regime=r, seed=42 + i * 17)
            island.initialize(specializations=specializations or ["predictor", "adapter"])
        self.generation = 0

    def step(self) -> Dict[str, Any]:
        reports = {}
        for name, island in self.islands.items():
            reports[name] = island.step().to_dict() if not island.extinct else island.snapshot()
        self.generation += 1
        if self.eco_config.migration_rate > 0 and self.generation % max(1, self.eco_config.migration_interval) == 0:
            self._migrate()
        if self.eco_config.checkpoint_interval > 0 and self.generation % self.eco_config.checkpoint_interval == 0:
            self.checkpoint()
        return {"generation": self.generation, "islands": reports,
                "migrations": [m.to_dict() for m in self.migration_log[-5:]]}

    def _migrate(self) -> None:
        """Exchange migrants between islands while conserving global population count.

        Stage 1: collect exports from all alive islands (removes from sources).
        Stage 2: deliver to targets (adds / replaces only to restore capacity).
        Unaccepted migrants are always returned to the source (ignore capacity).
        """
        alive = [i for i in self.islands.values() if not i.extinct and len(i.pop.organisms) > 4]
        if len(alive) < 2:
            return
        pending: list[tuple] = []
        for src in alive:
            n_mig = max(1, int(len(src.pop.organisms) * self.eco_config.migration_rate))
            targets = [i for i in alive if i.name != src.name]
            if not targets:
                continue
            tgt = src.pop.rng.choice(targets)
            migrants = src.export_migrants(n_mig)
            if not migrants:
                continue
            pending.append((src, tgt, migrants))
        for src, tgt, migrants in pending:
            before = len(tgt.pop.organisms)
            tgt.receive_migrants(migrants)
            accepted = len(tgt.pop.organisms) - before
            if accepted < len(migrants):
                leftover = migrants[accepted:]
                # Always return unaccepted to source (ignore capacity) to conserve population
                for m in leftover:
                    if m.id not in src.pop._id_set:
                        src.pop._register(m.clone(new_id=False))
                accepted_migrants = migrants[:accepted]
            else:
                accepted_migrants = migrants
            if accepted_migrants:
                self.migration_log.append(MigrationEvent(
                    generation=self.generation, source_pop=src.name, target_pop=tgt.name,
                    migrant_ids=[m.id for m in accepted_migrants], count=len(accepted_migrants)))

    def run(self, generations: int) -> List[Dict[str, Any]]:
        return [self.step() for _ in range(generations)]

    def checkpoint(self, notes: str = "") -> List[str]:
        paths = []
        for name, island in self.islands.items():
            if island.extinct:
                continue
            exp_id = f"{self.eco_config.experiment_id}/{name}"
            from .checkpoint import capture_rng_bundle
            st = island.pop.rng.getstate()
            rng_state = [st[0], list(st[1]), st[2]]
            import torch
            torch_state = torch.get_rng_state().tolist()
            bundle = capture_rng_bundle(island.pop)
            regime_state = island.regime.to_dict()
            path = self.checkpoint_store.save(
                experiment_id=exp_id, generation=island.pop.generation,
                organisms=island.pop.organisms, innov=island.pop.innov,
                config=island.config, history=[r.to_dict() for r in island.pop.history[-50:]],
                notes=notes, retention=self.eco_config.retention,
                rng_state=rng_state, torch_rng_state=torch_state,
                ecosystem_state={
                    "generation": self.generation,
                    "island": name,
                    "regime": regime_state,
                    "extinct": island.extinct,
                    "event_log": list(island.event_log[-20:]),
                },
                migration_history=[m.to_dict() for m in self.migration_log[-50:]],
                rng_bundle=bundle,
            )
            paths.append(str(path))
        return paths

    def restore_island(self, name: str, experiment_id: Optional[str] = None) -> bool:
        exp = experiment_id or f"{self.eco_config.experiment_id}/{name}"
        data = self.checkpoint_store.load_latest(exp)
        if data is None:
            return False
        if name not in self.islands:
            self.add_island(name, pop_size=len(data.get("organisms", [])))
        island = self.islands[name]
        self.checkpoint_store.restore_into_population(data, island.pop)
        island.extinct = len(island.pop.organisms) < 2
        if data.get("migration_history"):
            if not self.migration_log:
                for md in data["migration_history"]:
                    self.migration_log.append(MigrationEvent(
                        generation=md["generation"], source_pop=md["source_pop"],
                        target_pop=md["target_pop"], migrant_ids=md["migrant_ids"],
                        count=md["count"],
                    ))
        return True

    def branch(self, label: str) -> "Ecosystem":
        child_cfg = EcosystemConfig(**{**self.eco_config.to_dict(),
                                       "experiment_id": f"{self.eco_config.experiment_id}_branch_{label}"})
        child = Ecosystem(child_cfg)
        child.shared_innov.load_state_dict(self.shared_innov.state_dict())
        child.generation = self.generation
        child._branch_id = label
        for name, island in self.islands.items():
            new_island = child.add_island(name, pop_size=len(island.pop.organisms),
                                         regime=EnvironmentRegime.from_dict(island.regime.to_dict()),
                                         seed=island.config.seed)
            new_island.pop.organisms = [o.clone(new_id=False) for o in island.pop.organisms]
            new_island.pop._id_set = {o.id for o in new_island.pop.organisms}
            new_island.pop.generation = island.pop.generation
            new_island.pop.innov = child.shared_innov
            new_island.pop.breeding.innov = child.shared_innov
            new_island.extinct = island.extinct
        return child

    def snapshot(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.eco_config.experiment_id, "generation": self.generation,
            "scale": self.eco_config.scale, "device": str(self.device), "branch_id": self._branch_id,
            "islands": {n: i.snapshot() for n, i in self.islands.items()},
            "migration_count": len(self.migration_log),
            "recent_migrations": [m.to_dict() for m in self.migration_log[-10:]],
        }

    def total_organisms(self) -> int:
        return sum(len(i.pop.organisms) for i in self.islands.values() if not i.extinct)
