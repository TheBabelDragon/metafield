"""Focused tests for MetaField Genesis v0.1."""

from __future__ import annotations

import random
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
from genesis.genome import NodeType, TraitMode, Activation


@pytest.fixture
def cfg():
    return GenesisConfig(
        population_size=20,
        generations=3,
        seed=123,
        input_size=4,
        output_size=2,
        eval_episodes=2,
        eval_horizon=8,
        mutation_rate_add_node=0.1,
        mutation_rate_add_conn=0.15,
    )


@pytest.fixture
def innov():
    return InnovationTracker()


def test_package_import():
    import genesis
    assert hasattr(genesis, "Genome")
    assert hasattr(genesis, "Organism")
    assert hasattr(genesis, "Population")
    assert hasattr(genesis, "BreedingEngine")
    assert hasattr(genesis, "SelectionEngine")
    assert hasattr(genesis, "SpeciationEngine")
    assert hasattr(genesis, "FitnessVector")
    assert hasattr(genesis, "GenesisConfig")


def test_genome_serialization_roundtrip(cfg, innov):
    rng = random.Random(0)
    g = Genome.create_minimal(cfg.input_size, cfg.output_size, innov, rng, "predictor")
    data = g.to_dict()
    g2 = Genome.from_dict(data)
    assert g.structural_hash() == g2.structural_hash()
    assert g.parametric_hash() == g2.parametric_hash()
    assert g.to_json() == g2.to_json()


def test_stable_innovation_ids(innov):
    a = innov.get_connection_innovation(0, 1)
    b = innov.get_connection_innovation(0, 1)
    assert a == b
    c = innov.get_connection_innovation(1, 2)
    assert c != a
    n1 = innov.get_node_innovation(a)
    n2 = innov.get_node_innovation(a)
    assert n1 == n2


def test_compatibility_and_crossover(cfg, innov):
    rng = random.Random(1)
    eng = BreedingEngine(cfg, innov, rng)
    g1 = Genome.create_minimal(cfg.input_size, cfg.output_size, innov, rng, "predictor")
    g2 = Genome.create_minimal(cfg.input_size, cfg.output_size, innov, rng, "adapter")
    eng.mutate(g1)
    eng.mutate(g2)
    o1 = Organism(g1, generation=0)
    o2 = Organism(g2, generation=0)
    o1.adjusted_fitness = 1.0
    o2.adjusted_fitness = 0.8
    dist = eng.compatibility_distance(g1, g2)
    assert dist >= 0.0
    child_g = eng.crossover(o1, o2)
    assert len(child_g.nodes) >= min(len(g1.nodes), len(g2.nodes))
    matching = set(g1.connections) & set(g2.connections)
    for i in matching:
        assert i in child_g.connections


def test_contribution_from_both_parents(cfg, innov):
    """Fail if offspring receives no genetic material from one parent when both have matching genes."""
    rng = random.Random(42)
    eng = BreedingEngine(cfg, innov, rng)
    g1 = Genome.create_minimal(4, 2, innov, rng, "predictor")
    g2 = Genome.create_minimal(4, 2, innov, rng, "adapter")
    o1 = Organism(g1)
    o2 = Organism(g2)
    o1.adjusted_fitness = 1.0
    o2.adjusted_fitness = 1.0
    child = eng.reproduce(o1, o2, 1)
    matching = set(g1.connections.keys()) & set(g2.connections.keys())
    assert len(matching) > 0, "Parents must share matching genes for this test"
    assert len(child.ancestry.crossover_innovations) > 0, "Offspring must record crossover innovations from both parents"
    for innov_id in child.ancestry.crossover_innovations:
        assert innov_id in child.genome.connections
    assert child.parent_ids == (o1.id, o2.id)


def test_dominant_recessive_inheritance(cfg, innov):
    rng = random.Random(2)
    eng = BreedingEngine(cfg, innov, rng)
    g1 = Genome.create_minimal(4, 2, innov, rng, "predictor")
    g2 = Genome.create_minimal(4, 2, innov, rng, "adapter")
    o1 = Organism(g1)
    o2 = Organism(g2)
    o1.adjusted_fitness = 1.0
    o2.adjusted_fitness = 1.0
    child = eng.crossover(o1, o2)
    assert "specialization" in child.traits
    assert "prediction_bias" in child.traits


def test_mutation_structural_and_param(cfg, innov):
    rng = random.Random(3)
    eng = BreedingEngine(cfg, innov, rng)
    g = Genome.create_minimal(4, 2, innov, rng)
    n_before = len(g.nodes)
    c_before = len(g.connections)
    events = []
    for _ in range(50):
        events.extend(eng.mutate(g))
    assert len(events) > 0
    assert len(g.nodes) >= n_before or len(g.connections) >= c_before


def test_unique_offspring_ids(cfg):
    pop = Population(cfg)
    pop.initialize(["predictor", "adapter"])
    ids = {o.id for o in pop.organisms}
    assert len(ids) == len(pop.organisms)
    pop.step()
    ids2 = {o.id for o in pop.organisms}
    assert len(ids2) == len(pop.organisms)
    assert ids.isdisjoint(ids2)


def test_parentage_and_ancestry(cfg):
    pop = Population(cfg)
    pop.initialize(["predictor", "adapter"])
    pop.step()
    for o in pop.organisms:
        if o.parent_ids:
            assert len(o.parent_ids) >= 1
            assert o.ancestry.generation == o.generation
            assert o.ancestry.parent_ids == o.parent_ids


def test_deterministic_reproduction(cfg, innov):
    rng1 = random.Random(99)
    rng2 = random.Random(99)
    eng1 = BreedingEngine(cfg, InnovationTracker(), rng1)
    eng2 = BreedingEngine(cfg, InnovationTracker(), rng2)
    g1a = Genome.create_minimal(4, 2, eng1.innov, rng1, "predictor")
    g1b = Genome.create_minimal(4, 2, eng1.innov, rng1, "adapter")
    g2a = Genome.create_minimal(4, 2, eng2.innov, rng2, "predictor")
    g2b = Genome.create_minimal(4, 2, eng2.innov, rng2, "adapter")
    o1a, o1b = Organism(g1a), Organism(g1b)
    o2a, o2b = Organism(g2a), Organism(g2b)
    o1a.adjusted_fitness = o2a.adjusted_fitness = 1.0
    o1b.adjusted_fitness = o2b.adjusted_fitness = 0.9
    c1 = eng1.reproduce(o1a, o1b, 1)
    c2 = eng2.reproduce(o2a, o2b, 1)
    assert c1.genome.structural_hash() == c2.genome.structural_hash()


def test_population_size_and_generations(cfg):
    pop = Population(cfg)
    pop.initialize()
    assert len(pop.organisms) == cfg.population_size
    for _ in range(cfg.generations):
        pop.step()
        assert len(pop.organisms) == cfg.population_size
    assert pop.generation == cfg.generations


def test_fitness_multiobjective(cfg):
    pop = Population(cfg)
    pop.initialize(["predictor", "adapter"])
    for o in pop.organisms:
        assert o.fitness is not None
        assert isinstance(o.fitness, FitnessVector)
        assert o.adjusted_fitness >= 0.0
        d = o.fitness.to_dict()
        assert "prediction" in d and "robustness" in d


def test_species_assignment(cfg):
    pop = Population(cfg)
    pop.initialize(["predictor", "adapter"])
    for o in pop.organisms[::3]:
        pop.breeding.mutate(o.genome)
    pop.speciation.speciate(pop.organisms, 0)
    assert len(pop.speciation.species) >= 1
    assigned = [o for o in pop.organisms if o.species_id is not None]
    assert len(assigned) == len(pop.organisms)


def test_inbreeding_detection(cfg, innov):
    eng = BreedingEngine(cfg, innov)
    g = Genome.create_minimal(4, 2, innov, random.Random(0))
    o1 = Organism(g, organism_id="p1")
    o2 = Organism(g.copy(), organism_id="c1", parent_ids=("p1", "p2"))
    o3 = Organism(g.copy(), organism_id="c2", parent_ids=("p1", "p3"))
    assert o2.shared_ancestry_depth(o3) == 1
    assert eng.inbreeding_coefficient(o2, o3) > 0


def test_phenotype_forward(cfg, innov):
    rng = random.Random(5)
    g = Genome.create_minimal(cfg.input_size, cfg.output_size, innov, rng)
    net = g.express_network()
    x = torch.randn(cfg.input_size)
    y = net(x)
    assert y.shape == (cfg.output_size,)
    x2 = torch.randn(3, cfg.input_size)
    y2 = net(x2)
    assert y2.shape == (3, cfg.output_size)


def test_diversity_preserved(cfg):
    pop = Population(cfg)
    pop.initialize(["predictor", "adapter"])
    pop.run(cfg.generations)
    r_final = pop.history[-1]
    assert r_final.genetic_diversity > 0.05
    assert r_final.best_fitness >= 0.0


def test_hybrid_offspring_exists(cfg):
    cfg.population_size = 30
    cfg.generations = 4
    pop = Population(cfg)
    pop.initialize(["predictor", "adapter"])
    pop.run(cfg.generations)
    total_hybrids = sum(r.hybrid_count for r in pop.history)
    assert total_hybrids > 0, "Expected at least one hybrid from cross-specialization breeding"
