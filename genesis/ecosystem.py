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

    @classmethod
    def from_dict(cls, d):
        return cls(generation=int(d["generation"]), source_pop=str(d["source_pop"]),
                   target_pop=str(d["target_pop"]), migrant_ids=list(d.get("migrant_ids", [])),
                   count=int(d.get("count", len(d.get("migrant_ids", [])))))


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

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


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
        self.use_vectorized = bool(getattr(config, "use_vectorized_eval", True))
        self.extinct = False
        self.event_log: List[Dict[str, Any]] = []

    def initialize(self, specializations: Optional[List[str]] = None) -> None:
        self.pop.config.use_vectorized_eval = bool(self.use_vectorized)
        self.pop.config.device = getattr(self.config, "device", "auto")
        self.pop.initialize(specializations=specializations)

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
        self.pop.config.use_vectorized_eval = bool(self.use_vectorized)
        self.pop.config.device = getattr(self.config, "device", "auto")
        report = self.pop.step()
        return report

    def _apply_catastrophe(self) -> None:
        mort = self.regime.catastrophe_mortality
        survivors = [o for o in self.pop.organisms if self.pop.rng.random() > mort]
        if not survivors:
            survivors = self.pop.organisms[: max(1, len(self.pop.organisms) // 10)]
        self.pop.organisms = survivors
        self.pop._id_set = {o.id for o in survivors}
        self.event_log.append({
            "type": "catastrophe", "generation": self.pop.generation,
            "survivors": len(survivors),
        })

    def export_migrants(self, n: int) -> List[Organism]:
        if n <= 0 or not self.pop.organisms:
            return []
        ranked = sorted(self.pop.organisms, key=lambda o: o.adjusted_fitness, reverse=True)
        n = min(n, max(1, len(ranked) // 5))
        chosen = ranked[:n]
        migrants = [o.clone(new_id=False) for o in chosen]
        keep_ids = {o.id for o in chosen}
        self.pop.organisms = [o for o in self.pop.organisms if o.id not in keep_ids]
        self.pop._id_set = {o.id for o in self.pop.organisms}
        return migrants

    def receive_migrants(self, migrants: List[Organism]) -> List[Organism]:
        rejected = []
        for m in migrants:
            if m.id in self.pop._id_set:
                rejected.append(m)
                continue
            try:
                self.pop._register(m)
            except Exception:
                rejected.append(m)
                raise
        return rejected

    def snapshot(self) -> Dict[str, Any]:
        fits = [o.adjusted_fitness for o in self.pop.organisms] if self.pop.organisms else [0.0]
        return {
            "name": self.name,
            "population_size": len(self.pop.organisms),
            "generation": self.pop.generation,
            "best_fitness": max(fits),
            "mean_fitness": sum(fits) / max(len(fits), 1),
            "extinct": self.extinct,
            "regime": self.regime.to_dict(),
            "events": list(self.event_log[-20:]),
        }

    def to_state_dict(self):
        from .checkpoint_rng import capture_population_rng, capture_rng_bundle
        return {
            "name": self.name,
            "regime": self.regime.to_dict(),
            "config": self.config.to_dict(),
            "generation": self.pop.generation,
            "extinct": self.extinct,
            "event_log": list(self.event_log),
            "organisms": [o.to_dict() for o in self.pop.organisms],
            "population_rng": capture_population_rng(self.pop),
            "rng_bundle": capture_rng_bundle(population=self.pop),
            "use_vectorized": self.use_vectorized,
            "device": self.device,
        }


class Ecosystem:
    def __init__(self, eco_config: Optional[EcosystemConfig] = None):
        self.eco_config = eco_config or EcosystemConfig()
        self.device = resolve_device(self.eco_config.device)
        self.shared_innov = InnovationTracker()
        self.islands: Dict[str, IslandPopulation] = {}
        self.migration_log: List[MigrationEvent] = []
        self.generation = 0
        self.history: List[Dict[str, Any]] = []
        self.checkpoint_store = CheckpointStore(self.eco_config.checkpoint_dir)
        self._branch_id: Optional[str] = None
        self._unrecovered_migrants: List[Dict[str, Any]] = []

    def add_island(self, name: str, pop_size: Optional[int] = None,
                   regime: Optional[EnvironmentRegime] = None, seed: int = 42) -> IslandPopulation:
        size = pop_size if pop_size is not None else self.eco_config.default_pop_size()
        cfg = GenesisConfig(
            population_size=size,
            seed=seed,
            device=self.eco_config.device,
            use_vectorized_eval=True,
        )
        island = IslandPopulation(
            name=name, config=cfg, regime=regime,
            shared_innov=self.shared_innov, device=self.eco_config.device,
        )
        self.islands[name] = island
        return island

    def _return_migrants_to_source(
        self,
        src: "IslandPopulation",
        migrants: List[Organism],
        *,
        destination: str | None = None,
    ) -> List[str]:
        """Return migrants to source population.

        Prefers ``_register``. On register failure, attempts atomic force-insert.
        Never silently drops migrants. If both register and force-insert fail, the
        migrant is retained on ``self._unrecovered_migrants`` with full context
        (source, destination, generation, organism) for explicit retry.

        Returns a list of diagnostic messages (empty on clean recovery).
        """
        notes: List[str] = []
        if not hasattr(self, "_unrecovered_migrants"):
            self._unrecovered_migrants = []
        for m in migrants:
            if m.id in src.pop._id_set:
                continue
            reg_exc: Exception | None = None
            try:
                src.pop._register(m)
                continue
            except Exception as exc:
                reg_exc = exc
            if m.id in src.pop._id_set:
                notes.append(
                    f"migrant {m.id} appeared on {src.name} during failed register: {reg_exc}"
                )
                continue
            try:
                prev_orgs = src.pop.organisms
                prev_ids = src.pop._id_set
                try:
                    src.pop.organisms = list(prev_orgs) + [m]
                    src.pop._id_set = set(prev_ids) | {m.id}
                except Exception:
                    src.pop.organisms = prev_orgs
                    src.pop._id_set = prev_ids
                    raise
                notes.append(
                    f"force-inserted migrant {m.id} into {src.name} after "
                    f"register failure: {type(reg_exc).__name__}: {reg_exc}"
                )
            except Exception as force_exc:
                self._unrecovered_migrants.append({
                    "migrant_id": m.id,
                    "source": src.name,
                    "destination": destination,
                    "generation": self.generation,
                    "organism": m,
                    "register_error": repr(reg_exc),
                    "force_insert_error": repr(force_exc),
                })
                notes.append(
                    f"UNRECOVERED migrant {m.id} for {src.name}"
                    f"(dest={destination}, gen={self.generation}): "
                    f"register={type(reg_exc).__name__}: {reg_exc}; "
                    f"force_insert={type(force_exc).__name__}: {force_exc}"
                )
        return notes

    def retry_unrecovered_migrants(self) -> List[str]:
        """Attempt to return retained unrecovered migrants to their source islands.

        Removes successfully recovered entries from ``_unrecovered_migrants``.
        Returns diagnostic notes for any remaining failures. Does not invent new
        RNG draws or alter migration ordering of subsequent transfers.
        """
        if not getattr(self, "_unrecovered_migrants", None):
            return []
        remaining: List[Dict[str, Any]] = []
        notes: List[str] = []
        for entry in list(self._unrecovered_migrants):
            src_name = entry.get("source")
            m = entry.get("organism")
            if src_name not in self.islands or m is None:
                notes.append(f"cannot retry migrant {entry.get('migrant_id')}: missing source/organism")
                remaining.append(entry)
                continue
            src = self.islands[src_name]
            if m.id in src.pop._id_set:
                continue
            try:
                src.pop._register(m)
                continue
            except Exception as reg_exc:
                try:
                    prev_orgs = src.pop.organisms
                    prev_ids = src.pop._id_set
                    try:
                        src.pop.organisms = list(prev_orgs) + [m]
                        src.pop._id_set = set(prev_ids) | {m.id}
                    except Exception:
                        src.pop.organisms = prev_orgs
                        src.pop._id_set = prev_ids
                        raise
                    notes.append(
                        f"retry force-inserted {m.id} into {src_name} after "
                        f"register failure: {reg_exc}"
                    )
                    continue
                except Exception as force_exc:
                    entry = dict(entry)
                    entry["register_error"] = repr(reg_exc)
                    entry["force_insert_error"] = repr(force_exc)
                    remaining.append(entry)
                    notes.append(
                        f"UNRECOVERED after retry {m.id} for {src_name}: "
                        f"register={reg_exc}; force_insert={force_exc}"
                    )
        self._unrecovered_migrants = remaining
        return notes

    def _migrate(self) -> None:
        """Migrate organisms between islands with staged, recoverable transfers."""
        names = [n for n, i in self.islands.items() if not i.extinct and i.pop.organisms]
        if len(names) < 2:
            return
        rate = self.eco_config.migration_rate
        staged: List[tuple] = []
        for src_name in names:
            src = self.islands[src_name]
            n_mig = max(1, int(len(src.pop.organisms) * rate))
            targets = [n for n in names if n != src_name]
            if not targets:
                continue
            tgt_name = src.pop.rng.choice(targets)
            migrants = src.export_migrants(n_mig)
            if migrants:
                staged.append((src_name, tgt_name, migrants))

        # Keep every group in recoverable state until its processing is fully complete.
        # Do not drop a group from recoverable lists before transfers + recovery finish.
        pending = list(staged)
        active: tuple | None = None  # (src_name, tgt_name, remaining_in_flight)
        try:
            while pending:
                src_name, tgt_name, migrants = pending[0]
                src = self.islands[src_name]
                tgt = self.islands[tgt_name]
                accepted_ids: List[str] = []
                in_flight: List = list(migrants)
                active = (src_name, tgt_name, in_flight)
                hard_error: Exception | None = None
                while in_flight:
                    m = in_flight[0]
                    if m.id in tgt.pop._id_set:
                        try:
                            if m.id not in src.pop._id_set:
                                src.pop._register(m)
                        except Exception as exc:
                            hard_error = exc
                            break
                        in_flight.pop(0)
                        continue
                    try:
                        tgt.pop._register(m)
                    except Exception as exc:
                        if m.id in tgt.pop._id_set or any(o.id == m.id for o in tgt.pop.organisms):
                            tgt.pop.organisms = [o for o in tgt.pop.organisms if o.id != m.id]
                            tgt.pop._id_set.discard(m.id)
                        hard_error = exc
                        break
                    in_flight.pop(0)
                    accepted_ids.append(m.id)
                if accepted_ids:
                    self.migration_log.append(MigrationEvent(
                        generation=self.generation,
                        source_pop=src_name,
                        target_pop=tgt_name,
                        migrant_ids=list(accepted_ids),
                        count=len(accepted_ids),
                    ))
                recovery_notes = self._return_migrants_to_source(
                    src, in_flight, destination=tgt_name
                )
                # Group fully handled (accepted + recovered/unrecovered accounted).
                pending.pop(0)
                active = None
                unrecovered = [n for n in recovery_notes if n.startswith("UNRECOVERED")]
                if unrecovered:
                    detail = "; ".join(recovery_notes)
                    if hard_error is not None:
                        raise RuntimeError(
                            f"migration failed ({hard_error}); incomplete recovery: {detail}"
                        ) from hard_error
                    raise RuntimeError(f"migration incomplete recovery: {detail}")
                if hard_error is not None:
                    if recovery_notes:
                        raise RuntimeError(
                            f"migration failed ({hard_error}); source recovery notes: "
                            + "; ".join(recovery_notes)
                        ) from hard_error
                    raise hard_error
                if recovery_notes:
                    raise RuntimeError(
                        "migration source recovery required force-insert: "
                        + "; ".join(recovery_notes)
                    )
        except Exception as outer_exc:
            outer_notes: List[str] = []
            # Recover the active in-progress group (not yet removed from pending) first.
            if active is not None:
                a_src, a_tgt, a_flight = active
                if a_src in self.islands and a_flight:
                    outer_notes.extend(
                        self._return_migrants_to_source(
                            self.islands[a_src], list(a_flight), destination=a_tgt
                        )
                    )
            for src_name, _tgt_name, migrants in pending:
                # Skip the active group if it is still head of pending (already handled above).
                if active is not None and src_name == active[0] and _tgt_name == active[1]:
                    # Remaining organisms for this group are in active[2], not the original list.
                    continue
                src = self.islands[src_name]
                outer_notes.extend(
                    self._return_migrants_to_source(src, migrants, destination=_tgt_name)
                )
            if outer_notes:
                raise RuntimeError(
                    f"migration failed ({outer_exc}); pending-group recovery notes: "
                    + "; ".join(outer_notes)
                ) from outer_exc
            raise

    def step(self) -> Dict[str, Any]:
        reports = {}
        for name, island in self.islands.items():
            if not island.extinct:
                reports[name] = island.step().to_dict()
        self.generation += 1
        for island in self.islands.values():
            if island.pop.generation < self.generation:
                island.pop.generation = self.generation
        if (self.eco_config.migration_interval > 0 and
                self.generation % self.eco_config.migration_interval == 0):
            self._migrate()
        if (self.eco_config.checkpoint_interval > 0 and
                self.generation % self.eco_config.checkpoint_interval == 0):
            self.checkpoint()
        snap = self.snapshot()
        self.history.append(snap)
        return snap

    def run(self, generations: int) -> List[Dict[str, Any]]:
        return [self.step() for _ in range(generations)]

    def checkpoint(self, notes: str = ""):
        """Persist per-island and full-ecosystem checkpoints.

        Returns a dict with ``island_paths`` (per non-extinct island) and
        ``ecosystem_path`` (full ecosystem file) for observatory/clients.
        """
        island_paths = {}
        for name, island in self.islands.items():
            if island.extinct:
                continue
            rng_bundle = capture_rng_bundle(population=island.pop)
            path = self.checkpoint_store.save(
                experiment_id=f"{self.eco_config.experiment_id}_{name}",
                generation=self.generation,
                organisms=island.pop.organisms,
                innov=self.shared_innov,
                config=island.config,
                history=[r for r in self.history[-5:]],
                notes=notes,
                retention=self.eco_config.retention,
                ecosystem_state=self.snapshot(),
                migration_history=[m.to_dict() for m in self.migration_log[-50:]],
                rng_bundle=rng_bundle,
            )
            island_paths[name] = str(path)
        from .ecosystem_persist import save_ecosystem as _save
        eco_path = _save(self, notes=notes)
        return {"island_paths": island_paths, "ecosystem_path": str(eco_path)}

    def save_ecosystem(self, notes: str = ""):
        from .ecosystem_persist import save_ecosystem as _save
        return _save(self, notes=notes)

    @classmethod
    def load_ecosystem(cls, path):
        from .ecosystem_persist import load_ecosystem as _load
        return _load(path)

    def branch(self, label: str) -> "Ecosystem":
        child_cfg = EcosystemConfig(**{
            **self.eco_config.to_dict(),
            "experiment_id": f"{self.eco_config.experiment_id}_branch_{label}",
        })
        child = Ecosystem(child_cfg)
        child.shared_innov = InnovationTracker()
        child.shared_innov.load_state_dict(self.shared_innov.state_dict())
        child.generation = self.generation
        child._branch_id = label
        child.migration_log = [MigrationEvent(**m.to_dict()) for m in self.migration_log]
        for name, island in self.islands.items():
            new_island = child.add_island(
                name, pop_size=island.config.population_size,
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
