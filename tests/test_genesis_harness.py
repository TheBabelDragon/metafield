"""
Independent Genesis verification harness.

Asserts observable genetic behavior: real two-parent inheritance with
provenance, structural identity, executable DAG phenotypes, speciation,
selection, deterministic evolution, and population lifecycle.
"""

from __future__ import annotations

import random
from typing import Dict

import pytest
import torch

from genesis import (
    GenesisConfig,
    Genome,
    InnovationTracker,
    Organism,
    Population,
    BreedingEngine,
    SelectionEngine,
    FitnessVector,
    FitnessEvaluator,
)
from genesis.genome import (
    NodeType,
    TraitMode,
    Activation,
    NodeGene,
    ConnectionGene,
    TraitGene,
)
from genesis.organism import AncestryRecord


@pytest.fixture
def cfg():
    return GenesisConfig(
        population_size=24,
        generations=3,
        seed=7,
        input_size=4,
        output_size=2,
        eval_episodes=2,
        eval_horizon=6,
        mutation_rate_add_node=0.08,
        mutation_rate_add_conn=0.12,
    )


@pytest.fixture
def innov():
    return InnovationTracker()


def test_genome_create_serialize_hash(cfg, innov):
    rng = random.Random(0)
    g = Genome.create_minimal(cfg.input_size, cfg.output_size, innov, rng, "predictor")
    assert g.structural_hash()
    assert g.parametric_hash()
    g2 = Genome.from_json(g.to_json())
    assert g.structural_hash() == g2.structural_hash()
    assert g.parametric_hash() == g2.parametric_hash()
    assert len(g.nodes) == len(g2.nodes)
    assert len(g.connections) == len(g2.connections)


def test_innovation_stability_across_mutations(cfg, innov):
    rng = random.Random(1)
    eng = BreedingEngine(cfg, innov, rng)
    g = Genome.create_minimal(4, 2, innov, rng)
    a = innov.get_connection_innovation(0, 1)
    b = innov.get_connection_innovation(0, 1)
    assert a == b
    for _ in range(30):
        eng.mutate(g)
    assert innov.get_connection_innovation(0, 1) == a


def test_matching_genes_can_come_from_either_parent(cfg, innov):
    rng = random.Random(11)
    eng = BreedingEngine(cfg, innov, rng)
    g1 = Genome.create_minimal(4, 2, innov, rng, "predictor")
    g2 = Genome.create_minimal(4, 2, innov, rng, "adapter")
    matching = set(g1.connections) & set(g2.connections)
    assert matching, "expected shared innovations on minimal genomes"
    for i in matching:
        g1.connections[i].weight = 0.111
        g2.connections[i].weight = 0.999
    o1, o2 = Organism(g1), Organism(g2)
    o1.adjusted_fitness = o2.adjusted_fitness = 1.0
    from_p1 = from_p2 = 0
    for trial in range(40):
        child = eng.crossover(o1, o2)
        for i in matching:
            if i not in child.connections:
                continue
            w = child.connections[i].weight
            if abs(w - 0.111) < 1e-9:
                from_p1 += 1
            elif abs(w - 0.999) < 1e-9:
                from_p2 += 1
    assert from_p1 > 0 and from_p2 > 0, "matching genes must be drawable from both parents"


def test_provenance_agrees_with_child_genome(cfg, innov):
    rng = random.Random(13)
    eng = BreedingEngine(cfg, innov, rng)
    g1 = Genome.create_minimal(4, 2, innov, rng, "predictor")
    g2 = Genome.create_minimal(4, 2, innov, rng, "adapter")
    for i, c in g1.connections.items():
        c.weight = 0.25
    for i, c in g2.connections.items():
        c.weight = 0.75
    o1, o2 = Organism(g1, organism_id="A"), Organism(g2, organism_id="B")
    o1.adjusted_fitness = 1.2
    o2.adjusted_fitness = 0.8
    child = eng.reproduce(o1, o2, 1)
    prov = child.ancestry.gene_provenance
    assert prov, "reproduce must record gene provenance"
    for entry in prov:
        innov_id = entry["innovation"]
        assert innov_id in child.genome.connections
        origin = entry["parent_of_origin"]
        assert origin in (o1.id, o2.id)
        if entry["kind"] == "matching":
            if not entry.get("mutated_after"):
                expected = g1.connections[innov_id].weight if origin == o1.id else g2.connections[innov_id].weight
                assert abs(child.genome.connections[innov_id].weight - expected) < 1e-9


def test_disjoint_excess_from_fitter_parent(cfg, innov):
    rng = random.Random(17)
    eng = BreedingEngine(cfg, innov, rng)
    g1 = Genome.create_minimal(4, 2, innov, rng, "predictor")
    g2 = Genome.create_minimal(4, 2, innov, rng, "adapter")
    eng.mutate(g1)
    eng.mutate(g1)
    o1, o2 = Organism(g1, organism_id="fit"), Organism(g2, organism_id="weak")
    o1.adjusted_fitness = 2.0
    o2.adjusted_fitness = 0.1
    child_g = eng.crossover(o1, o2)
    only1 = set(g1.connections) - set(g2.connections)
    for i in only1:
        if i in child_g.connections:
            assert abs(child_g.connections[i].weight - g1.connections[i].weight) < 1e-9


def test_deterministic_reproduce_identical_seeds(cfg):
    def once(seed: int):
        rng = random.Random(seed)
        innov = InnovationTracker()
        eng = BreedingEngine(cfg, innov, rng)
        g1 = Genome.create_minimal(4, 2, innov, rng, "predictor")
        g2 = Genome.create_minimal(4, 2, innov, rng, "adapter")
        o1, o2 = Organism(g1), Organism(g2)
        o1.adjusted_fitness = 1.0
        o2.adjusted_fitness = 0.9
        return eng.reproduce(o1, o2, 1).genome.parametric_hash()

    assert once(99) == once(99)
    assert once(99) != once(100)


def test_phenotype_is_dag_and_executable(cfg, innov):
    rng = random.Random(21)
    eng = BreedingEngine(cfg, innov, rng)
    g = Genome.create_minimal(cfg.input_size, cfg.output_size, innov, rng)
    for _ in range(40):
        eng.mutate(g)
    assert not g.has_cycle()
    order = g.topological_order()
    assert len(order) == len(g.nodes)
    net = g.express_network()
    y = net(torch.randn(cfg.input_size))
    assert y.shape == (cfg.output_size,)
    assert torch.isfinite(y).all()


def test_cycle_rejected_on_add_and_repaired(cfg, innov):
    rng = random.Random(23)
    g = Genome.create_minimal(3, 1, innov, rng)
    n1 = g.next_node_id()
    g.nodes[n1] = NodeGene(innovation=innov.next(), node_id=n1, node_type=NodeType.HIDDEN)
    n2 = g.next_node_id()
    g.nodes[n2] = NodeGene(innovation=innov.next(), node_id=n2, node_type=NodeType.HIDDEN)
    i1 = innov.next()
    i2 = innov.next()
    g.connections[i1] = ConnectionGene(innovation=i1, in_node=n1, out_node=n2, weight=0.5)
    g.connections[i2] = ConnectionGene(innovation=i2, in_node=n2, out_node=n1, weight=0.5)
    assert g.has_cycle()
    events = g.validate_and_repair_topology(feed_forward=True)
    assert any("disable_cycle" in e for e in events)
    assert not g.has_cycle()


def test_dangling_connection_dropped(cfg, innov):
    rng = random.Random(29)
    g = Genome.create_minimal(3, 1, innov, rng)
    bad = innov.next()
    g.connections[bad] = ConnectionGene(innovation=bad, in_node=9999, out_node=0, weight=1.0)
    events = g.validate_and_repair_topology()
    assert bad not in g.connections
    assert any("drop_dangling" in e for e in events)


def test_dominant_trait_preference(cfg, innov):
    rng = random.Random(31)
    eng = BreedingEngine(cfg, innov, rng)
    g1 = Genome.create_minimal(4, 2, innov, rng, "predictor")
    g2 = Genome.create_minimal(4, 2, innov, rng, "adapter")
    g1.traits["prediction_bias"].mode = TraitMode.DOMINANT
    g1.traits["prediction_bias"].value = 0.95
    g2.traits["prediction_bias"].mode = TraitMode.QUANTITATIVE
    g2.traits["prediction_bias"].value = 0.1
    o1, o2 = Organism(g1), Organism(g2)
    o1.adjusted_fitness = o2.adjusted_fitness = 1.0
    wins = 0
    for _ in range(20):
        child = eng.crossover(o1, o2)
        if abs(child.traits["prediction_bias"].value - 0.95) < 1e-9:
            wins += 1
    assert wins >= 10, "dominant higher value should usually win"


def test_fitness_sharing_not_compounded(cfg):
    pop = Population(cfg)
    pop.initialize(["predictor", "adapter"])
    for o in pop.organisms:
        assert o.fitness is not None
    pop.speciation.apply_fitness_sharing(pop.organisms)
    adjusted_once = {o.id: o.adjusted_fitness for o in pop.organisms}
    pop.speciation.apply_fitness_sharing(pop.organisms)
    for o in pop.organisms:
        assert abs(o.adjusted_fitness - adjusted_once[o.id]) < 1e-9


def test_no_specialization_fitness_bonus(cfg, innov):
    rng = random.Random(37)
    g = Genome.create_minimal(4, 2, innov, rng, "predictor")
    o1 = Organism(g.copy(), seed=1)
    o2 = Organism(g.copy(), seed=1)
    o2.genome.traits["specialization"].allele = "adapter"
    ev = FitnessEvaluator(cfg)
    f1 = ev.evaluate(o1, 0)
    f2 = ev.evaluate(o2, 0)
    assert abs(f1.prediction - f2.prediction) < 1e-6
    assert abs(f1.stability - f2.stability) < 1e-6


def test_elites_preserved(cfg):
    pop = Population(cfg)
    pop.initialize(["predictor", "adapter"])
    best_ids = {
        o.id for o in sorted(pop.organisms, key=lambda x: x.adjusted_fitness, reverse=True)[: max(1, int(cfg.population_size * cfg.elite_fraction))]
    }
    pop.step()
    elite_children = [o for o in pop.organisms if o.parent_ids and o.parent_ids[0] in best_ids and len(o.parent_ids) == 1]
    assert len(elite_children) >= 1


def test_population_size_unique_ids_deterministic(cfg):
    cfg.seed = 42
    pop = Population(cfg)
    pop.initialize()
    assert len(pop.organisms) == cfg.population_size
    assert len({o.id for o in pop.organisms}) == cfg.population_size
    h1 = [o.genome.structural_hash() for o in pop.organisms]
    pop2 = Population(cfg)
    pop2.initialize()
    h2 = [o.genome.structural_hash() for o in pop2.organisms]
    assert h1 == h2
    pop.step()
    assert len(pop.organisms) == cfg.population_size
    assert len({o.id for o in pop.organisms}) == cfg.population_size


def test_mixed_inheritance_tracked_separately_from_cross_spec(cfg):
    cfg.population_size = 30
    cfg.generations = 2
    pop = Population(cfg)
    pop.initialize(["predictor", "adapter"])
    r = pop.step()
    assert hasattr(r, "cross_specialization_matings")
    mixed = sum(1 for o in pop.organisms if o.ancestry.inheritance_notes.get("mixed_inheritance") == "true")
    assert mixed == r.hybrid_count


def test_pedigree_shared_parent_and_grandparent(cfg, innov):
    g = Genome.create_minimal(3, 1, innov, random.Random(0))
    root = Organism(g, organism_id="root")
    p1 = Organism(g.copy(), organism_id="p1", parent_ids=("root", "x"))
    p2 = Organism(g.copy(), organism_id="p2", parent_ids=("root", "y"))
    c1 = Organism(g.copy(), organism_id="c1", parent_ids=("p1", "a"))
    c2 = Organism(g.copy(), organism_id="c2", parent_ids=("p2", "b"))
    pedigree = {o.id: o for o in (root, p1, p2, c1, c2)}
    assert p1.shared_ancestry_depth(p2) == 1
    assert c1.shared_ancestry_depth(c2, pedigree=pedigree, max_depth=3) >= 2
    assert c1.shared_ancestry_depth(Organism(g.copy(), organism_id="z"), pedigree=pedigree) == 0


def test_multi_generation_run_reports(cfg):
    cfg.population_size = 16
    cfg.generations = 3
    pop = Population(cfg)
    reports = pop.run(cfg.generations)
    assert len(reports) == cfg.generations
    for r in reports:
        assert r.population_size == cfg.population_size
        assert r.species_count >= 1
        assert 0.0 <= r.genetic_diversity <= 1.0
        assert r.best_fitness >= 0.0
