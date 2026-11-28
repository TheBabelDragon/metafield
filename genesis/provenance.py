"""Genetic provenance records for auditable inheritance."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any
from enum import Enum


class GeneKind(str, Enum):
    NODE = "node"
    CONNECTION = "connection"
    TRAIT = "trait"


class GeneRole(str, Enum):
    MATCHING = "matching"
    DISJOINT = "disjoint"
    EXCESS = "excess"
    MUTATION = "mutation"


@dataclass
class GeneProvenance:
    """Origin record for one genetic element in an offspring genome."""
    kind: GeneKind
    innovation: int
    name: Optional[str] = None
    parent_id: Optional[str] = None
    role: GeneRole = GeneRole.MATCHING
    mutated_after_inheritance: bool = False
    value_snapshot: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        d["role"] = self.role.value
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GeneProvenance":
        return cls(
            kind=GeneKind(d["kind"]),
            innovation=int(d["innovation"]),
            name=d.get("name"),
            parent_id=d.get("parent_id"),
            role=GeneRole(d.get("role", "matching")),
            mutated_after_inheritance=bool(d.get("mutated_after_inheritance", False)),
            value_snapshot=d.get("value_snapshot"),
        )


@dataclass
class InheritanceReport:
    """Full provenance for one offspring relative to its two parents."""
    parent_a_id: str
    parent_b_id: str
    genes: List[GeneProvenance] = field(default_factory=list)
    matching_count: int = 0
    disjoint_count: int = 0
    excess_count: int = 0
    from_parent_a: int = 0
    from_parent_b: int = 0
    mutation_only: int = 0
    cross_specialization_mating: bool = False
    mixed_trait_inheritance: bool = False
    expressed_hybrid: bool = False

    def record(self, gp: GeneProvenance) -> None:
        self.genes.append(gp)
        if gp.role == GeneRole.MATCHING:
            self.matching_count += 1
        elif gp.role == GeneRole.DISJOINT:
            self.disjoint_count += 1
        elif gp.role == GeneRole.EXCESS:
            self.excess_count += 1
        if gp.parent_id == self.parent_a_id:
            self.from_parent_a += 1
        elif gp.parent_id == self.parent_b_id:
            self.from_parent_b += 1
        elif gp.role == GeneRole.MUTATION:
            self.mutation_only += 1

    def contributes_from_both_parents(self) -> bool:
        return self.from_parent_a > 0 and self.from_parent_b > 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "parent_a_id": self.parent_a_id,
            "parent_b_id": self.parent_b_id,
            "genes": [g.to_dict() for g in self.genes],
            "matching_count": self.matching_count,
            "disjoint_count": self.disjoint_count,
            "excess_count": self.excess_count,
            "from_parent_a": self.from_parent_a,
            "from_parent_b": self.from_parent_b,
            "mutation_only": self.mutation_only,
            "cross_specialization_mating": self.cross_specialization_mating,
            "mixed_trait_inheritance": self.mixed_trait_inheritance,
            "expressed_hybrid": self.expressed_hybrid,
            "contributes_from_both_parents": self.contributes_from_both_parents(),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "InheritanceReport":
        report = cls(
            parent_a_id=d["parent_a_id"],
            parent_b_id=d["parent_b_id"],
            matching_count=d.get("matching_count", 0),
            disjoint_count=d.get("disjoint_count", 0),
            excess_count=d.get("excess_count", 0),
            from_parent_a=d.get("from_parent_a", 0),
            from_parent_b=d.get("from_parent_b", 0),
            mutation_only=d.get("mutation_only", 0),
            cross_specialization_mating=d.get("cross_specialization_mating", False),
            mixed_trait_inheritance=d.get("mixed_trait_inheritance", False),
            expressed_hybrid=d.get("expressed_hybrid", False),
        )
        report.genes = [GeneProvenance.from_dict(g) for g in d.get("genes", [])]
        return report
