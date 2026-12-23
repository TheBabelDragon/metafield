"""Correctness and regression tests for Genesis massive / vectorized paths.

Covers:
- vectorized failure propagation (no silent sequential fallback)
- sequential-only when explicitly configured
- sequential vs vectorized equivalence
- checkpoint RNG restore failures
- migration population conservation
- recurrent phenotype path
- island single-eval report consistency
- ecosystem save/load roundtrip
"""

from __future__ import annotations

import random
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from genesis import (
    GenesisConfig,
    Population,
    Ecosystem,
    EcosystemConfig,
    EnvironmentRegime,
    VectorizedFitnessEvaluator,
    CheckpointStore,
    ObservationAPI,
    Genome,
    InnovationTracker,
    Organism,
)
from genesis.fitness import FitnessEvaluator, FieldEnvironment
from genesis.checkpoint import CheckpointRestoreError, capture_rng_bundle, restore_rng_bundle
from genesis.genome import NodeType, Activation, ConnectionGene, NodeGene


def test_vectorized_failure_propagates_from_population():
    cfg = GenesisConfig(
        population_size=12, eval_episodes=1, eval_horizon=3, seed=123,
        use_vectorized_eval=True,
    )
    pop = Population(cfg)

    class BoomEvaluator:
        def evaluate_population(self, organisms, generation=0, sequential_fallback=False):
            raise RuntimeError("intentional vectorized evaluation failure")

    with patch("genesis.vectorized.VectorizedFitnessEvaluator", return_value=BoomEvaluator()):
        pop._vec_eval = None
        with pytest.raises(RuntimeError, match="intentional vectorized evaluation failure"):
            pop.initialize()


def test_vectorized_failure_propagates_on_step():
    cfg = GenesisConfig(
        population_size=12, eval_episodes=1, eval_horizon=3, seed=55,
        use_vectorized_eval=False,
    )
    pop = Population(cfg)
    pop.initialize()
    pop.config.use_vectorized_eval = True
    pop._vec_eval = None

    class BoomEvaluator:
        def evaluate_population(self, organisms, generation=0, sequential_fallback=False):
            raise ValueError("vectorized step boom")

    with patch("genesis.vectorized.VectorizedFitnessEvaluator", return_value=BoomEvaluator()):
        with pytest.raises(ValueError, match="vectorized step boom"):
            pop.step()


def test_sequential_only_when_explicitly_configured():
    cfg = GenesisConfig(
        population_size=16, eval_episodes=1, eval_horizon=3, seed=7,
        use_vectorized_eval=False,
    )
    pop = Population(cfg)
    pop.initialize()
    assert all(o.fitness is not None for o in pop.organisms)
    pop.step()
    assert all(o.fitness is not None for o in pop.organisms)


def test_vectorized_eval_runs_and_sets_fitness():
    cfg = GenesisConfig(
        population_size=16, eval_episodes=2, eval_horizon=5, seed=7,
        use_vectorized_eval=True,
    )
    pop = Population(cfg)
    pop.initialize()
    assert len(pop.organisms) == 16
    for o in pop.organisms:
        assert o.fitness is not None
        assert o.adjusted_fitness >= 0.0


def test_sequential_vectorized_equivalence_identical_trajectories():
    cfg = GenesisConfig(
        population_size=8, eval_episodes=2, eval_horizon=6, seed=42,
        input_size=4, output_size=2,
    )
    innov = InnovationTracker()
    rng = random.Random(0)
    organisms = []
    for i in range(8):
        g = Genome.create_minimal(cfg.input_size, cfg.output_size, innov, rng, "predictor")
        organisms.append(Organism(genome=g, seed=1000 + i, generation=0))

    seq = FitnessEvaluator(cfg)
    seq_fvs = [seq.evaluate(o.clone(new_id=False), generation=0) for o in organisms]

    clones = [o.clone(new_id=False) for o in organisms]
    vec = VectorizedFitnessEvaluator(cfg, device="cpu")
    vec_fvs = vec.evaluate_population(clones, generation=0, sequential_fallback=False)

    assert len(seq_fvs) == len(vec_fvs)
    for s, v in zip(seq_fvs, vec_fvs):
        assert abs(s.prediction - v.prediction) < 1e-4
        assert abs(s.stability - v.stability) < 1e-4
        assert abs(s.efficiency - v.efficiency) < 1e-4
        assert abs(s.robustness - v.robustness) < 1e-4


def test_evaluation_does_not_consume_global_torch_rng():
    cfg = GenesisConfig(population_size=6, eval_episodes=2, eval_horizon=4, seed=11)
    torch.manual_seed(999)
    before = torch.get_rng_state().clone()
    pop = Population(cfg)
    pop.config.use_vectorized_eval = False
    pop.initialize()
    after = torch.get_rng_state()
    assert torch.equal(before, after)


def test_checkpoint_restore_fails_on_corrupt_rng_bundle(tmp_path):
    cfg = GenesisConfig(population_size=6, eval_episodes=1, eval_horizon=3, seed=3)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    store = CheckpointStore(tmp_path)
    path = store.save(
        "exp_rng", pop.generation, pop.organisms, pop.innov, cfg,
        retention="full", rng_bundle=capture_rng_bundle(population=pop),
    )
    data = store.load(path)
    bad = dict(data)
    bad["rng_bundle"] = {"python_random": None}
    with pytest.raises(CheckpointRestoreError):
        restore_rng_bundle(bad["rng_bundle"], population=pop)
    with pytest.raises(CheckpointRestoreError):
        restore_rng_bundle({}, population=pop)
    with pytest.raises(CheckpointRestoreError):
        restore_rng_bundle(None, population=pop)


def test_checkpoint_resume_basic(tmp_path):
    cfg = GenesisConfig(population_size=10, eval_episodes=1, eval_horizon=4, seed=3)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    pop.step()
    store = CheckpointStore(tmp_path)
    path = store.save(
        "exp1", pop.generation, pop.organisms, pop.innov, cfg,
        retention="full", rng_bundle=capture_rng_bundle(population=pop),
    )
    assert path.exists()
    data = store.load(path)
    organisms, innov, cfg2, meta, rng_state = store.restore_population(data)
    assert len(organisms) == 10
    assert meta.generation == pop.generation
    assert innov._next == pop.innov._next


def test_migration_identity_lineage_conservation():
    eco_cfg = EcosystemConfig(
        experiment_id="mig_test", migration_rate=0.1, migration_interval=1,
        checkpoint_interval=0, scale="development",
    )
    eco = Ecosystem(eco_cfg)
    for i, regime_name in enumerate(["stable", "volatile"]):
        regime = EnvironmentRegime(name=regime_name, catastrophe_probability=0.0)
        island = eco.add_island(f"island_{i}", pop_size=20, regime=regime, seed=10 + i)
        island.config.eval_episodes = 1
        island.config.eval_horizon = 4
        island.config.use_vectorized_eval = False
        island.use_vectorized = False
        island.initialize()
    total_before = eco.total_organisms()
    assert total_before == 40
    eco.run(3)
    total_after = eco.total_organisms()
    assert total_after == total_before, "migration must conserve total organisms"
    assert len(eco.migration_log) >= 1


def test_population_size_conserved_across_generations():
    cfg = GenesisConfig(population_size=18, generations=3, eval_episodes=1, eval_horizon=3, seed=9)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    for _ in range(3):
        pop.step()
        assert len(pop.organisms) == 18
        assert len({o.id for o in pop.organisms}) == 18


def test_recurrent_genome_explicit_not_silent_sorted_pass():
    from genesis.vectorized import BatchedPhenotype
    innov = InnovationTracker()
    rng = random.Random(0)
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
    bp = BatchedPhenotype([g], torch.device("cpu"), 3, 1)
    assert bp.is_recurrent[0] is True
    assert bp.recurrent_steps[0] >= 2


def test_feedforward_genome_not_marked_recurrent():
    from genesis.vectorized import BatchedPhenotype
    innov = InnovationTracker()
    rng = random.Random(1)
    g = Genome.create_minimal(4, 2, innov, rng)
    assert not g.has_cycle()
    bp = BatchedPhenotype([g], torch.device("cpu"), 4, 2)
    assert bp.is_recurrent[0] is False
    assert bp.recurrent_steps[0] == 1


def test_determinism_same_seed_sequential():
    def run(seed):
        cfg = GenesisConfig(
            population_size=12, generations=2, eval_episodes=2, eval_horizon=6, seed=seed
        )
        cfg.use_vectorized_eval = False
        pop = Population(cfg)
        pop.initialize()
        reports = pop.run(2)
        return [r.best_fitness for r in reports], [o.genome.structural_hash() for o in pop.organisms]
    a, ha = run(99)
    b, hb = run(99)
    assert a == b
    assert ha == hb


def test_observatory_endpoints_match_simulation_state():
    eco_cfg = EcosystemConfig(experiment_id="obs_test", checkpoint_interval=0)
    eco = Ecosystem(eco_cfg)
    island = eco.add_island("a", pop_size=12, seed=5)
    island.config.eval_episodes = 1
    island.config.eval_horizon = 4
    island.config.use_vectorized_eval = False
    island.use_vectorized = False
    island.initialize()
    api = ObservationAPI()
    api.attach(eco)
    overview = api.get_overview()
    assert overview["total_organisms"] == 12
    assert "a" in overview["islands"]
    pop_snap = api.get_population("a")
    assert pop_snap["size"] == 12
    oid = pop_snap["top_organisms"][0]["id"]
    assert api.get_organism(oid) is not None


def test_no_broad_exception_handler_in_population_source():
    import genesis.population as pop_mod
    import inspect
    src = inspect.getsource(pop_mod.Population._evaluate_all)
    assert "except Exception" not in src


def test_island_single_evaluation_report_matches_fitness():
    eco = Ecosystem(EcosystemConfig(experiment_id="island_eval", checkpoint_interval=0))
    island = eco.add_island("a", pop_size=12, seed=3)
    island.config.eval_episodes = 1
    island.config.eval_horizon = 3
    island.use_vectorized = True
    island.config.use_vectorized_eval = True
    island.initialize()
    report = island.step()
    fits = [o.adjusted_fitness for o in island.pop.organisms]
    assert abs(report.best_fitness - max(fits)) < 1e-9
    assert abs(report.mean_fitness - (sum(fits) / len(fits))) < 1e-9


def test_ecosystem_save_load_roundtrip(tmp_path):
    eco_cfg = EcosystemConfig(
        experiment_id="eco_rt", checkpoint_interval=0, checkpoint_dir=str(tmp_path),
        migration_rate=0.1, migration_interval=1,
    )
    eco = Ecosystem(eco_cfg)
    for i, name in enumerate(["a", "b"]):
        island = eco.add_island(name, pop_size=8, seed=10 + i,
                                regime=EnvironmentRegime(name=name, catastrophe_probability=0.0))
        island.config.eval_episodes = 1
        island.config.eval_horizon = 3
        island.use_vectorized = False
        island.config.use_vectorized_eval = False
        island.initialize()
    eco.run(2)
    path = eco.save_ecosystem(notes="mid")
    restored = Ecosystem.load_ecosystem(path)
    assert restored.generation == eco.generation
    assert restored.total_organisms() == eco.total_organisms()
    assert restored.shared_innov._next == eco.shared_innov._next
    assert len(restored.migration_log) == len(eco.migration_log)
    for n in eco.islands:
        assert len(restored.islands[n].pop.organisms) == len(eco.islands[n].pop.organisms)


def test_checkpoint_validate_before_mutate(tmp_path):
    cfg = GenesisConfig(population_size=8, eval_episodes=1, eval_horizon=3, seed=1)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    original_ids = [o.id for o in pop.organisms]
    store = CheckpointStore(tmp_path)
    path = store.save("val", pop.generation, pop.organisms, pop.innov, cfg,
                      retention="full", rng_bundle=capture_rng_bundle(population=pop))
    data = store.load(path)
    data["organisms"] = []
    with pytest.raises(CheckpointRestoreError):
        store.restore_into_population(data, pop)
    assert [o.id for o in pop.organisms] == original_ids


def test_vectorized_actually_runs_on_init_and_step():
    cfg = GenesisConfig(population_size=16, eval_episodes=1, eval_horizon=3, seed=7,
                        use_vectorized_eval=True)
    pop = Population(cfg)
    pop.initialize()
    assert pop._vec_eval is not None
    assert type(pop._vec_eval).__name__ == "VectorizedFitnessEvaluator"
    pop.step()
    assert all(o.fitness is not None for o in pop.organisms)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_rng_bundle_capture_restore():
    torch.cuda.manual_seed(7)
    before = torch.cuda.get_rng_state()
    bundle = capture_rng_bundle()
    assert bundle["torch_cuda"] is not None
    _ = torch.randn(4, device="cuda")
    restore_rng_bundle(bundle)
    assert torch.equal(before, torch.cuda.get_rng_state())
