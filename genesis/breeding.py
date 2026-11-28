"""
BreedingEngine — real genetic recombination, not mutation-only cloning.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Dict, Any
import random
import copy

from .genome import (
    Genome, NodeGene, ConnectionGene, TraitGene, InnovationTracker,
    NodeType, Activation, TraitMode,
)
from .organism import Organism, AncestryRecord
from .config import GenesisConfig


class BreedingEngine:
    """
    Selects parents, performs crossover of matching / disjoint / excess genes,
    applies structural and parametric mutation, and produces unique offspring
    with full parentage metadata.
    """

    def __init__(self, config: GenesisConfig, innov: InnovationTracker, rng: Optional[random.Random] = None):
        self.config = config
        self.innov = innov
        self.rng = rng or random.Random(config.seed)

    def compatibility_distance(self, g1: Genome, g2: Genome) -> float:
        """NEAT-style compatibility distance."""
        innov1 = set(g1.connections.keys())
        innov2 = set(g2.connections.keys())
        matching = innov1 & innov2
        all_innov = innov1 | innov2
        if not all_innov:
            return 0.0

        max1 = max(innov1) if innov1 else 0
        max2 = max(innov2) if innov2 else 0
        excess = 0
        disjoint = 0
        weight_diff = 0.0
        n_match = 0

        for i in matching:
            n_match += 1
            weight_diff += abs(g1.connections[i].weight - g2.connections[i].weight)
        for i in innov1 - innov2:
            if i > max2:
                excess += 1
            else:
                disjoint += 1
        for i in innov2 - innov1:
            if i > max1:
                excess += 1
            else:
                disjoint += 1

        N = max(len(g1.connections), len(g2.connections), 1)
        avg_w = weight_diff / max(n_match, 1)
        c = self.config
        return (c.c1 * excess + c.c2 * disjoint) / N + c.c3 * avg_w

    def are_compatible(self, o1: Organism, o2: Organism) -> bool:
        return self.compatibility_distance(o1.genome, o2.genome) < self.config.compatibility_threshold

    def crossover(self, parent1: Organism, parent2: Organism) -> Genome:
        """Produce offspring genome by aligning genes on innovation numbers."""
        g1, g2 = parent1.genome, parent2.genome
        f1 = parent1.adjusted_fitness
        f2 = parent2.adjusted_fitness
        if f1 >= f2:
            primary, secondary = g1, g2
        else:
            primary, secondary = g2, g1

        child = Genome()
        child.generation = max(g1.generation, g2.generation) + 1

        all_node_ids = set(g1.nodes.keys()) | set(g2.nodes.keys())
        for nid in all_node_ids:
            if nid in primary.nodes:
                child.nodes[nid] = primary.nodes[nid].copy()
            else:
                child.nodes[nid] = secondary.nodes[nid].copy()

        innov1 = set(g1.connections.keys())
        innov2 = set(g2.connections.keys())
        matching = innov1 & innov2
        for i in matching:
            if self.rng.random() < 0.5:
                src = g1.connections[i]
            else:
                src = g2.connections[i]
            gene = src.copy()
            if (not g1.connections[i].enabled or not g2.connections[i].enabled):
                if self.rng.random() < 0.75:
                    gene.enabled = False
            child.connections[i] = gene

        for i in set(primary.connections.keys()) - matching:
            child.connections[i] = primary.connections[i].copy()

        child.traits = self._inherit_traits(g1, g2, primary)
        return child

    def _inherit_traits(self, g1: Genome, g2: Genome, primary: Genome) -> Dict[str, TraitGene]:
        names = set(g1.traits.keys()) | set(g2.traits.keys())
        out: Dict[str, TraitGene] = {}
        for name in names:
            t1 = g1.traits.get(name)
            t2 = g2.traits.get(name)
            if t1 is None:
                out[name] = t2.copy()
                continue
            if t2 is None:
                out[name] = t1.copy()
                continue

            if t1.mode == TraitMode.DOMINANT or t2.mode == TraitMode.DOMINANT:
                if t1.mode == TraitMode.DOMINANT and t1.value >= t2.value:
                    chosen = t1
                elif t2.mode == TraitMode.DOMINANT and t2.value >= t1.value:
                    chosen = t2
                else:
                    chosen = t1 if self.rng.random() < 0.5 else t2
                out[name] = chosen.copy()
            elif t1.mode == TraitMode.RECESSIVE and t2.mode == TraitMode.RECESSIVE:
                out[name] = TraitGene(
                    name=name,
                    value=(t1.value + t2.value) / 2.0,
                    mode=TraitMode.RECESSIVE,
                    allele=t1.allele if self.rng.random() < 0.5 else t2.allele,
                )
            else:
                alpha = self.rng.uniform(0.3, 0.7)
                val = alpha * t1.value + (1 - alpha) * t2.value
                val += self.rng.gauss(0, 0.05)
                val = max(0.0, min(1.0, val))
                out[name] = TraitGene(
                    name=name,
                    value=val,
                    mode=TraitMode.QUANTITATIVE,
                    allele=t1.allele if alpha > 0.5 else t2.allele,
                )
        return out

    def mutate(self, genome: Genome) -> List[str]:
        events: List[str] = []
        cfg = self.config
        g = genome

        for c in g.connections.values():
            if self.rng.random() < cfg.mutation_rate_weight:
                if self.rng.random() < cfg.weight_replace_rate:
                    c.weight = self.rng.gauss(0.0, 1.0)
                    events.append(f"weight_replace:{c.innovation}")
                else:
                    c.weight += self.rng.gauss(0.0, cfg.weight_mutation_power)
                    events.append(f"weight_perturb:{c.innovation}")

        for c in list(g.connections.values()):
            if self.rng.random() < cfg.mutation_rate_toggle:
                c.enabled = not c.enabled
                events.append(f"toggle:{c.innovation}")

        if self.rng.random() < cfg.mutation_rate_add_conn and len(g.connections) < cfg.max_connections:
            nodes = list(g.nodes.keys())
            if len(nodes) >= 2:
                for _ in range(20):
                    a, b = self.rng.sample(nodes, 2)
                    if g.nodes[a].node_type == NodeType.OUTPUT:
                        continue
                    if g.nodes[b].node_type == NodeType.INPUT or g.nodes[b].node_type == NodeType.BIAS:
                        continue
                    exists = any(
                        c.in_node == a and c.out_node == b for c in g.connections.values()
                    )
                    if not exists:
                        innov_id = self.innov.get_connection_innovation(a, b)
                        w = self.rng.gauss(0.0, 0.5)
                        g.connections[innov_id] = ConnectionGene(
                            innovation=innov_id, in_node=a, out_node=b, weight=w
                        )
                        events.append(f"add_conn:{a}->{b}")
                        break

        if self.rng.random() < cfg.mutation_rate_add_node and len(g.nodes) < cfg.max_nodes:
            enabled = [c for c in g.connections.values() if c.enabled]
            if enabled:
                c = self.rng.choice(enabled)
                c.enabled = False
                new_id = g.next_node_id()
                node_innov = self.innov.get_node_innovation(c.innovation)
                new_node = NodeGene(
                    innovation=node_innov,
                    node_id=new_id,
                    node_type=NodeType.HIDDEN,
                    activation=self.rng.choice(list(Activation)),
                )
                g.nodes[new_id] = new_node
                i1 = self.innov.get_connection_innovation(c.in_node, new_id)
                g.connections[i1] = ConnectionGene(
                    innovation=i1, in_node=c.in_node, out_node=new_id, weight=1.0
                )
                i2 = self.innov.get_connection_innovation(new_id, c.out_node)
                g.connections[i2] = ConnectionGene(
                    innovation=i2, in_node=new_id, out_node=c.out_node, weight=c.weight
                )
                events.append(f"add_node:{new_id}_split_{c.innovation}")

        for n in g.nodes.values():
            if n.node_type == NodeType.HIDDEN and self.rng.random() < cfg.mutation_rate_activation:
                n.activation = self.rng.choice(list(Activation))
                events.append(f"activation:{n.node_id}")

        for t in g.traits.values():
            if self.rng.random() < cfg.mutation_rate_trait:
                t.value = max(0.0, min(1.0, t.value + self.rng.gauss(0, 0.1)))
                events.append(f"trait:{t.name}")

        return events

    def reproduce(
        self,
        parent1: Organism,
        parent2: Organism,
        generation: int,
    ) -> Organism:
        """Full breeding: crossover + mutation → unique offspring."""
        child_genome = self.crossover(parent1, parent2)
        events = self.mutate(child_genome)
        child_genome.generation = generation

        matching = set(parent1.genome.connections.keys()) & set(parent2.genome.connections.keys())
        ancestry = AncestryRecord(
            parent_ids=(parent1.id, parent2.id),
            generation=generation,
            crossover_innovations=sorted(matching),
            mutation_events=events,
            inheritance_notes={
                "primary_parent": parent1.id if parent1.adjusted_fitness >= parent2.adjusted_fitness else parent2.id,
                "compatibility": f"{self.compatibility_distance(parent1.genome, parent2.genome):.3f}",
            },
        )
        child = Organism(
            genome=child_genome,
            generation=generation,
            parent_ids=(parent1.id, parent2.id),
            seed=self.rng.randint(0, 2**31 - 1),
            ancestry=ancestry,
        )
        return child

    def inbreeding_coefficient(self, o1: Organism, o2: Organism) -> float:
        depth = o1.shared_ancestry_depth(o2)
        if depth >= self.config.max_shared_ancestry:
            return 1.0
        if depth == 1:
            return 0.5
        return 0.0
