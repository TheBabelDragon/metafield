"""Versioned observation layer independent of the simulation engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from collections import deque
import time
import statistics

from ..ecosystem import Ecosystem
from ..organism import Organism
from ..population import Population

API_VERSION = "1.0.0"


@dataclass
class ObservationEvent:
    event_type: str
    timestamp: float
    generation: int
    payload: Dict[str, Any]
    population: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "api_version": API_VERSION, "event_type": self.event_type,
            "timestamp": self.timestamp, "generation": self.generation,
            "population": self.population, "payload": self.payload,
        }


class SnapshotBuilder:
    @staticmethod
    def population_snapshot(pop: Population, name: str = "default", max_organisms: int = 50) -> Dict[str, Any]:
        orgs = pop.organisms
        fits = [o.adjusted_fitness for o in orgs]
        hashes = {o.genome.structural_hash() for o in orgs}
        species_sizes: Dict[int, int] = {}
        for o in orgs:
            sid = o.species_id if o.species_id is not None else -1
            species_sizes[sid] = species_sizes.get(sid, 0) + 1
        ranked = sorted(orgs, key=lambda o: o.adjusted_fitness, reverse=True)
        top = ranked[:max_organisms]
        trait_means: Dict[str, float] = {}
        for name_t in ("prediction_bias", "exploration", "energy_efficiency"):
            vals = [o.genome.traits[name_t].value for o in orgs if name_t in o.genome.traits]
            trait_means[name_t] = sum(vals) / len(vals) if vals else 0.0
        fitness_hist = SnapshotBuilder._histogram(fits, bins=20)
        return {
            "name": name, "generation": pop.generation, "size": len(orgs),
            "best_fitness": max(fits) if fits else 0.0,
            "mean_fitness": statistics.mean(fits) if fits else 0.0,
            "median_fitness": statistics.median(fits) if fits else 0.0,
            "std_fitness": statistics.stdev(fits) if len(fits) > 1 else 0.0,
            "genetic_diversity": len(hashes) / max(len(orgs), 1),
            "species_count": len(pop.speciation.species),
            "species_sizes": species_sizes, "trait_means": trait_means,
            "fitness_histogram": fitness_hist,
            "top_organisms": [SnapshotBuilder.organism_brief(o) for o in top],
            "node_count_mean": sum(len(o.genome.nodes) for o in orgs) / max(len(orgs), 1),
            "conn_count_mean": sum(len(o.genome.connections) for o in orgs) / max(len(orgs), 1),
        }

    @staticmethod
    def organism_brief(o: Organism) -> Dict[str, Any]:
        return {
            "id": o.id, "generation": o.generation, "parent_ids": list(o.parent_ids),
            "species_id": o.species_id, "adjusted_fitness": o.adjusted_fitness,
            "fitness": None if o.fitness is None else o.fitness.to_dict(),
            "nodes": len(o.genome.nodes), "connections": len(o.genome.enabled_connections()),
            "structural_hash": o.genome.structural_hash(),
            "traits": {k: {"value": v.value, "allele": v.allele} for k, v in o.genome.traits.items()},
            "mutations": list(o.ancestry.mutation_events[:10]),
            "hybrid": o.ancestry.inheritance_notes.get("hybrid") == "true",
            "migrant": o.ancestry.inheritance_notes.get("migrant") == "true",
        }

    @staticmethod
    def organism_detail(o: Organism) -> Dict[str, Any]:
        brief = SnapshotBuilder.organism_brief(o)
        brief["genome"] = o.genome.to_dict()
        brief["ancestry"] = {
            "parent_ids": list(o.ancestry.parent_ids), "generation": o.ancestry.generation,
            "crossover_innovations": o.ancestry.crossover_innovations[:50],
            "mutation_events": o.ancestry.mutation_events,
            "inheritance_notes": dict(o.ancestry.inheritance_notes),
            "gene_provenance": o.ancestry.gene_provenance[:100],
        }
        return brief

    @staticmethod
    def lineage(o: Organism, pedigree: Optional[Dict[str, Organism]] = None, depth: int = 4) -> Dict[str, Any]:
        nodes = [{"id": o.id, "generation": o.generation, "fitness": o.adjusted_fitness}]
        edges = []

        def walk(org: Organism, d: int) -> None:
            if d <= 0:
                return
            for pid in org.parent_ids:
                edges.append({"source": pid, "target": org.id})
                nodes.append({"id": pid, "generation": org.generation - 1})
                if pedigree and pid in pedigree:
                    walk(pedigree[pid], d - 1)

        walk(o, depth)
        return {"nodes": nodes, "edges": edges, "root": o.id}

    @staticmethod
    def _histogram(values: List[float], bins: int = 20) -> Dict[str, Any]:
        if not values:
            return {"bins": [], "counts": [], "min": 0, "max": 0}
        lo, hi = min(values), max(values)
        if hi <= lo:
            return {"bins": [lo], "counts": [len(values)], "min": lo, "max": hi}
        width = (hi - lo) / bins
        counts = [0] * bins
        edges = [lo + i * width for i in range(bins + 1)]
        for v in values:
            idx = min(int((v - lo) / width), bins - 1)
            counts[idx] += 1
        return {"bins": edges, "counts": counts, "min": lo, "max": hi}


class ObservationAPI:
    def __init__(self, max_events: int = 10_000):
        self.version = API_VERSION
        self._events: deque = deque(maxlen=max_events)
        self._snapshots: Dict[str, Dict[str, Any]] = {}
        self._ecosystem_ref: Optional[Ecosystem] = None
        self._organism_index: Dict[str, Organism] = {}

    def attach(self, ecosystem: Ecosystem) -> None:
        self._ecosystem_ref = ecosystem
        self.refresh()

    def emit(self, event_type: str, generation: int, payload: Dict[str, Any], population: Optional[str] = None) -> None:
        self._events.append(ObservationEvent(
            event_type=event_type, timestamp=time.time(), generation=generation,
            payload=payload, population=population))

    def refresh(self) -> Dict[str, Any]:
        eco = self._ecosystem_ref
        if eco is None:
            return {}
        self._organism_index.clear()
        island_snaps = {}
        for name, island in eco.islands.items():
            snap = SnapshotBuilder.population_snapshot(island.pop, name=name)
            snap["regime"] = island.regime.to_dict()
            snap["extinct"] = island.extinct
            island_snaps[name] = snap
            self._snapshots[name] = snap
            for o in island.pop.organisms:
                self._organism_index[o.id] = o
            self.emit("population_snapshot", eco.generation,
                      {"size": snap["size"], "best": snap["best_fitness"]}, population=name)
        overview = {
            "api_version": self.version, "experiment_id": eco.eco_config.experiment_id,
            "generation": eco.generation, "scale": eco.eco_config.scale,
            "total_organisms": eco.total_organisms(), "island_count": len(eco.islands),
            "islands": island_snaps, "migrations": [m.to_dict() for m in eco.migration_log[-20:]],
            "device": str(eco.device),
        }
        self._snapshots["__overview__"] = overview
        self.emit("ecosystem_snapshot", eco.generation, {
            "total_organisms": overview["total_organisms"], "island_count": overview["island_count"]})
        return overview

    def get_overview(self) -> Dict[str, Any]:
        return self._snapshots.get("__overview__", self.refresh())

    def get_population(self, name: str) -> Optional[Dict[str, Any]]:
        return self._snapshots.get(name)

    def get_organism(self, organism_id: str, detail: bool = False) -> Optional[Dict[str, Any]]:
        org = self._organism_index.get(organism_id)
        if org is None and self._ecosystem_ref:
            for island in self._ecosystem_ref.islands.values():
                for o in island.pop.organisms:
                    if o.id == organism_id:
                        org = o
                        break
        if org is None:
            return None
        return SnapshotBuilder.organism_detail(org) if detail else SnapshotBuilder.organism_brief(org)

    def get_lineage(self, organism_id: str, depth: int = 4) -> Optional[Dict[str, Any]]:
        org = self._organism_index.get(organism_id)
        if org is None:
            return None
        return SnapshotBuilder.lineage(org, pedigree=self._organism_index, depth=depth)

    def get_events(self, since_generation: Optional[int] = None, event_type: Optional[str] = None,
                   limit: int = 100) -> List[Dict[str, Any]]:
        out = []
        for ev in reversed(self._events):
            if since_generation is not None and ev.generation < since_generation:
                continue
            if event_type is not None and ev.event_type != event_type:
                continue
            out.append(ev.to_dict())
            if len(out) >= limit:
                break
        return list(reversed(out))

    def get_diversity_metrics(self, population: Optional[str] = None) -> Dict[str, Any]:
        snaps = [self._snapshots[population]] if population and population in self._snapshots else \
            [v for k, v in self._snapshots.items() if k != "__overview__"]
        if not snaps:
            return {}
        return {"populations": [{
            "name": s["name"], "diversity": s["genetic_diversity"],
            "species_count": s["species_count"], "fitness_std": s["std_fitness"], "size": s["size"],
        } for s in snaps]}

    def get_fitness_landscape(self, population: str, bins: int = 20) -> Optional[Dict[str, Any]]:
        snap = self._snapshots.get(population)
        if not snap:
            return None
        return {"population": population, "histogram": snap["fitness_histogram"],
                "best": snap["best_fitness"], "mean": snap["mean_fitness"],
                "trait_means": snap["trait_means"]}

    def telemetry(self) -> Dict[str, Any]:
        overview = self.get_overview()
        return {
            "api_version": self.version, "generation": overview.get("generation", 0),
            "total_organisms": overview.get("total_organisms", 0), "event_count": len(self._events),
            "islands": {n: {"size": s.get("size", 0), "best": s.get("best_fitness", 0)}
                        for n, s in overview.get("islands", {}).items()},
        }
