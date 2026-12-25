"""Organism: genotype + phenotype + identity + ancestry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
import uuid
import random

from .genome import Genome, InnovationTracker


def make_organism_id(rng: Optional[random.Random] = None) -> str:
    """
    Stable identity for organisms.

    When an experiment RNG is supplied, the ID is fully deterministic so
    checkpoint → resume produces identical lineages. Without an RNG, falls
    back to uuid4 for ad-hoc construction.
    """
    if rng is not None:
        # 128-bit hex, uuid-shaped for readability
        return (
            f"{rng.getrandbits(32):08x}-"
            f"{rng.getrandbits(16):04x}-"
            f"{rng.getrandbits(16):04x}-"
            f"{rng.getrandbits(16):04x}-"
            f"{rng.getrandbits(48):012x}"
        )
    return str(uuid.uuid4())


@dataclass
class AncestryRecord:
    parent_ids: Tuple[str, ...]
    generation: int
    crossover_innovations: List[int] = field(default_factory=list)
    mutation_events: List[str] = field(default_factory=list)
    inheritance_notes: Dict[str, str] = field(default_factory=dict)
    gene_provenance: List[Dict[str, Any]] = field(default_factory=list)


class Organism:
    """A living neural organism with stable identity, genome, fitness, and ancestry."""

    def __init__(
        self,
        genome: Genome,
        organism_id: Optional[str] = None,
        generation: int = 0,
        parent_ids: Optional[Tuple[str, ...]] = None,
        seed: Optional[int] = None,
        ancestry: Optional[AncestryRecord] = None,
    ):
        self.id = organism_id or make_organism_id()
        self.genome = genome
        self.generation = generation
        self.parent_ids: Tuple[str, ...] = parent_ids or ()
        self.seed = seed if seed is not None else random.randint(0, 2**31 - 1)
        self.ancestry = ancestry or AncestryRecord(
            parent_ids=self.parent_ids,
            generation=generation,
        )
        self.fitness: Optional[Any] = None
        self.adjusted_fitness: float = 0.0
        self.species_id: Optional[int] = None
        self._phenotype = None
        self.alive: bool = True
        self.inheritance_report = None

    @property
    def phenotype(self):
        if self._phenotype is None:
            self._phenotype = self.genome.express_network()
        return self._phenotype

    def invalidate_phenotype(self) -> None:
        self._phenotype = None

    def clone(self, new_id: bool = True, rng: Optional[random.Random] = None) -> "Organism":
        g = self.genome.copy()
        return Organism(
            genome=g,
            organism_id=make_organism_id(rng) if new_id else self.id,
            generation=self.generation,
            parent_ids=self.parent_ids,
            seed=self.seed,
            ancestry=AncestryRecord(
                parent_ids=self.parent_ids,
                generation=self.generation,
                crossover_innovations=list(self.ancestry.crossover_innovations),
                mutation_events=list(self.ancestry.mutation_events),
                inheritance_notes=dict(self.ancestry.inheritance_notes),
                gene_provenance=list(self.ancestry.gene_provenance),
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "generation": self.generation,
            "parent_ids": list(self.parent_ids),
            "seed": self.seed,
            "genome": self.genome.to_dict(),
            "species_id": self.species_id,
            "adjusted_fitness": self.adjusted_fitness,
            "ancestry": {
                "parent_ids": list(self.ancestry.parent_ids),
                "generation": self.ancestry.generation,
                "crossover_innovations": self.ancestry.crossover_innovations,
                "mutation_events": self.ancestry.mutation_events,
                "inheritance_notes": self.ancestry.inheritance_notes,
                "gene_provenance": list(self.ancestry.gene_provenance),
            },
            "fitness": None if self.fitness is None else self.fitness.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Organism":
        from .fitness import FitnessVector
        org = cls(
            genome=Genome.from_dict(d["genome"]),
            organism_id=d["id"],
            generation=d["generation"],
            parent_ids=tuple(d.get("parent_ids", [])),
            seed=d.get("seed"),
        )
        org.species_id = d.get("species_id")
        org.adjusted_fitness = d.get("adjusted_fitness", 0.0)
        if d.get("ancestry"):
            a = d["ancestry"]
            org.ancestry = AncestryRecord(
                parent_ids=tuple(a.get("parent_ids", [])),
                generation=a.get("generation", 0),
                crossover_innovations=list(a.get("crossover_innovations", [])),
                mutation_events=list(a.get("mutation_events", [])),
                inheritance_notes=dict(a.get("inheritance_notes", {})),
                gene_provenance=list(a.get("gene_provenance", [])),
            )
        if d.get("fitness"):
            org.fitness = FitnessVector.from_dict(d["fitness"])
        return org

    def shared_ancestry_depth(
        self,
        other: "Organism",
        pedigree: Optional[Dict[str, "Organism"]] = None,
        max_depth: int = 2,
    ) -> int:
        """Bounded pedigree overlap depth."""
        if self.id == other.id:
            return 0
        s1 = set(self.parent_ids or ())
        s2 = set(other.parent_ids or ())
        if s1 and s2 and (s1 & s2):
            return 1
        if max_depth < 2:
            return 0
        if not pedigree:
            gp1 = set(getattr(self, "_grandparent_ids", ()) or ())
            gp2 = set(getattr(other, "_grandparent_ids", ()) or ())
            if hasattr(self, "pedigree") and self.pedigree:
                gp1 |= set(self.pedigree.get(1, []))
            if hasattr(other, "pedigree") and other.pedigree:
                gp2 |= set(other.pedigree.get(1, []))
            if gp1 & s2 or gp2 & s1 or (gp1 and gp2 and gp1 & gp2):
                return 2
            return 0

        def ancestors(org_id: str, depth: int, seen: set) -> set:
            if depth <= 0 or org_id in seen:
                return set()
            seen = seen | {org_id}
            org = pedigree.get(org_id)
            if org is None:
                return set()
            parents = set(org.parent_ids or ())
            if depth == 1:
                return parents
            result = set(parents)
            for p in parents:
                result |= ancestors(p, depth - 1, seen)
            return result

        for d in range(1, max_depth + 1):
            a1 = ancestors(self.id, d, set())
            a2 = ancestors(other.id, d, set())
            if a1 & a2:
                return d
            if a1 & set(other.parent_ids or ()) or a2 & set(self.parent_ids or ()):
                return d
        return 0

    def record_pedigree(self, parent_organisms: list) -> None:
        self.pedigree = {0: list(self.parent_ids)}
        gps = []
        for p in parent_organisms:
            gps.extend(list(p.parent_ids))
        self.pedigree[1] = gps
        self._grandparent_ids = tuple(gps)

    def __repr__(self) -> str:
        fit = f"{self.adjusted_fitness:.3f}" if self.fitness else "None"
        return f"Organism(id={self.id[:8]}… gen={self.generation} fit={fit} spp={self.species_id})"
