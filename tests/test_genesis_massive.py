"""Tests for scalable Genesis: vectorized eval, ecosystem, checkpoint, observation."""

from __future__ import annotations

from genesis import (
    GenesisConfig, Population, Ecosystem, EcosystemConfig, EnvironmentRegime,
    VectorizedFitnessEvaluator, CheckpointStore, ObservationAPI,
)


def test_vectorized_eval_runs():
    cfg = GenesisConfig(population_size=16, eval_episodes=2, eval_horizon=5, seed=7)
    pop = Population(cfg)
    pop.initialize()
    vec = VectorizedFitnessEvaluator(cfg, device="cpu")
    fvs = vec.evaluate_population(pop.organisms, generation=0)
    assert len(fvs) == len(pop.organisms)
    for o in pop.organisms:
        assert o.fitness is not None
        assert o.adjusted_fitness >= 0.0


def test_vectorized_benchmark_records_throughput():
    cfg = GenesisConfig(population_size=20, eval_episodes=1, eval_horizon=4, seed=1)
    pop = Population(cfg)
    pop.initialize()
    vec = VectorizedFitnessEvaluator(cfg, device="cpu")
    bench = vec.benchmark(pop.organisms)
    assert bench.population_size == 20
    assert bench.wall_seconds > 0
    assert bench.organisms_per_second > 0
    assert "peak_memory_mb" in bench.to_dict()


def test_determinism_same_seed():
    def run(seed):
        cfg = GenesisConfig(population_size=12, generations=2, eval_episodes=2, eval_horizon=6, seed=seed)
        cfg.use_vectorized_eval = False
        pop = Population(cfg)
        pop.initialize()
        reports = pop.run(2)
        return [r.best_fitness for r in reports], [o.genome.structural_hash() for o in pop.organisms]

    a, ha = run(99)
    b, hb = run(99)
    assert a == b
    assert ha == hb


def test_ecosystem_multi_island_migration():
    eco_cfg = EcosystemConfig(experiment_id="test_eco", migration_rate=0.1,
                              migration_interval=1, checkpoint_interval=0, scale="development")
    eco = Ecosystem(eco_cfg)
    for i, regime_name in enumerate(["stable", "volatile"]):
        regime = EnvironmentRegime(name=regime_name, catastrophe_probability=0.0)
        island = eco.add_island(f"island_{i}", pop_size=20, regime=regime, seed=10 + i)
        island.config.eval_episodes = 1
        island.config.eval_horizon = 4
        island.initialize()
    assert eco.total_organisms() == 40
    hist = eco.run(3)
    assert len(hist) == 3
    assert eco.generation == 3
    assert len(eco.migration_log) >= 1
    snap = eco.snapshot()
    assert "islands" in snap


def test_checkpoint_resume(tmp_path):
    cfg = GenesisConfig(population_size=10, eval_episodes=1, eval_horizon=4, seed=3)
    pop = Population(cfg)
    pop.initialize()
    pop.step()
    store = CheckpointStore(tmp_path)
    path = store.save("exp1", pop.generation, pop.organisms, pop.innov, cfg, retention="full")
    assert path.exists()
    data = store.load(path)
    organisms, innov, cfg2, meta, rng_state = store.restore_population(data)
    assert len(organisms) == 10
    assert meta.generation == pop.generation
    assert innov._next == pop.innov._next


def test_observation_api():
    eco_cfg = EcosystemConfig(experiment_id="obs_test", checkpoint_interval=0)
    eco = Ecosystem(eco_cfg)
    island = eco.add_island("a", pop_size=12, seed=5)
    island.config.eval_episodes = 1
    island.config.eval_horizon = 4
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
    detail = api.get_organism(oid, detail=True)
    assert "genome" in detail
    assert api.get_lineage(oid) is not None
    assert isinstance(api.get_events(limit=5), list)
    assert api.telemetry()["total_organisms"] == 12


def test_ecosystem_branch():
    eco = Ecosystem(EcosystemConfig(experiment_id="branch_src", checkpoint_interval=0))
    island = eco.add_island("main", pop_size=8, seed=2)
    island.config.eval_episodes = 1
    island.config.eval_horizon = 3
    island.initialize()
    eco.run(1)
    child = eco.branch("alt")
    assert child.eco_config.experiment_id.endswith("branch_alt")
    assert child.total_organisms() == eco.total_organisms()
    child.run(1)
    assert child.generation == eco.generation + 1


def test_existing_demo_still_works():
    cfg = GenesisConfig(population_size=20, generations=2, eval_episodes=2, eval_horizon=6, seed=42)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize(specializations=["predictor", "adapter"])
    reports = pop.run(2)
    assert len(reports) == 2
    assert pop.find_hybrids is not None
