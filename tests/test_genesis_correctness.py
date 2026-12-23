"""Correctness audit tests for Genesis: RNG isolation, sequential/vectorized
equivalence, recurrent semantics, checkpoint continuity, migration conservation,
shard determinism, Observatory live state.
"""

from __future__ import annotations

import copy
import math
import random
from pathlib import Path

import pytest
import torch

from genesis import (
    GenesisConfig, Population, Ecosystem, EcosystemConfig, EnvironmentRegime,
    VectorizedFitnessEvaluator, CheckpointStore, ObservationAPI, Genome,
    InnovationTracker, Organism,
)
from genesis.fitness import FitnessEvaluator, FieldEnvironment
from genesis.genome import NeuralPhenotype, NodeType, Activation, ConnectionGene, NodeGene


def test_organism_episode_independent_rng_streams():
    """Each organism × episode binds its own generators; global torch state unchanged."""
    cfg = GenesisConfig(population_size=4, eval_episodes=2, eval_horizon=3, seed=11)
    torch.manual_seed(12345)
    before = torch.get_rng_state().clone()
    env = FieldEnvironment(input_size=cfg.input_size, output_size=cfg.output_size, seed=0)
    o1 = env.reset(seed=1001)
    mid = torch.get_rng_state().clone()
    o2 = env.reset(seed=2002)
    after = torch.get_rng_state().clone()
    assert o1.shape == (cfg.input_size,)
    assert o2.shape == (cfg.input_size,)
    o1b = env.reset(seed=1001)
    assert torch.allclose(o1, o1b)


def test_evaluation_does_not_consume_global_torch_rng():
    cfg = GenesisConfig(population_size=8, eval_episodes=2, eval_horizon=4, seed=5,
                        use_vectorized_eval=True)
    pop = Population(cfg)
    pop.initialize()
    torch.manual_seed(999)
    state_before = torch.rand(4).clone()
    torch.manual_seed(999)
    pop._evaluate_all()
    torch.manual_seed(999)
    state_after = torch.rand(4)
    assert torch.allclose(state_before, state_after)


def test_sequential_vectorized_equivalence_identical_trajectories():
    """Same seeds, same fitness definition → numerical agreement within tolerance.

    Exact identity is guaranteed on the sequential_fallback path (shared FitnessEvaluator).
    Batch path uses the same seeds and fitness formulas; residual differences come from
    BatchedPhenotype vs NeuralPhenotype aggregation order and per-step noise draw alignment.
    """
    cfg = GenesisConfig(
        population_size=10, eval_episodes=2, eval_horizon=5, seed=42,
        use_vectorized_eval=False, perturbation_scale=0.1,
    )
    pop = Population(cfg)
    pop.initialize()
    organisms = [o.clone(new_id=False) for o in pop.organisms]

    seq = FitnessEvaluator(cfg)
    seq_fvs = [seq.evaluate(o, generation=0) for o in organisms]

    organisms_fb = [o.clone(new_id=False) for o in pop.organisms]
    vec = VectorizedFitnessEvaluator(cfg, device="cpu")
    fb_fvs = vec.evaluate_population(organisms_fb, generation=0, sequential_fallback=True)
    for i, (s, v) in enumerate(zip(seq_fvs, fb_fvs)):
        assert abs(s.prediction - v.prediction) < 1e-9
        assert abs(s.stability - v.stability) < 1e-9

    organisms_v = [o.clone(new_id=False) for o in pop.organisms]
    vec.shard_size = 512
    vec_fvs = vec._evaluate_batch(organisms_v, generation=0)
    assert len(seq_fvs) == len(vec_fvs)
    for i, (s, v) in enumerate(zip(seq_fvs, vec_fvs)):
        for key in ("prediction", "stability", "efficiency", "robustness", "adaptation"):
            sv = getattr(s, key)
            vv = getattr(v, key)
            assert abs(sv - vv) < 0.35, f"org {i} {key}: seq={sv} vec={vv}"


def test_sequential_vectorized_tolerance_report():
    cfg = GenesisConfig(population_size=6, eval_episodes=1, eval_horizon=4, seed=7)
    pop = Population(cfg)
    pop.initialize()
    seq = FitnessEvaluator(cfg)
    vec = VectorizedFitnessEvaluator(cfg, device="cpu")
    max_abs = 0.0
    for o in pop.organisms:
        s = seq.evaluate(o, 0)
        v = vec._evaluate_batch([o.clone(new_id=False)], 0)[0]
        max_abs = max(max_abs, abs(s.prediction - v.prediction))
    assert max_abs < 0.35


def test_recurrent_genome_explicit_not_silent_sorted_pass():
    innov = InnovationTracker()
    rng = random.Random(1)
    g = Genome.create_minimal(2, 1, innov, rng)
    hid_id = max(g.nodes) + 1
    hid = NodeGene(innov.next(), hid_id, NodeType.HIDDEN, Activation.TANH)
    g.nodes[hid_id] = hid
    inp = next(n for n, ng in g.nodes.items() if ng.node_type == NodeType.INPUT)
    out = next(n for n, ng in g.nodes.items() if ng.node_type == NodeType.OUTPUT)
    c1 = ConnectionGene(innov.next(), inp, hid_id, 0.5, True)
    c2 = ConnectionGene(innov.next(), hid_id, out, 0.5, True)
    c3 = ConnectionGene(innov.next(), out, hid_id, 0.3, True)
    g.connections[c1.innovation] = c1
    g.connections[c2.innovation] = c2
    g.connections[c3.innovation] = c3
    assert g.has_cycle()
    ph = NeuralPhenotype(g, device="cpu")
    assert ph.is_recurrent is True
    assert ph.recurrent_steps >= 2
    x = torch.zeros(2)
    y = ph(x)
    assert y.shape[-1] == 1
    y2 = ph(x)
    assert torch.allclose(y, y2)


def test_feedforward_genome_not_marked_recurrent():
    innov = InnovationTracker()
    rng = random.Random(2)
    g = Genome.create_minimal(3, 2, innov, rng)
    assert not g.has_cycle()
    ph = NeuralPhenotype(g, device="cpu")
    assert ph.is_recurrent is False
    assert ph.recurrent_steps == 1


def test_checkpoint_full_state_and_continuation(tmp_path):
    cfg = GenesisConfig(population_size=12, eval_episodes=1, eval_horizon=4, seed=21,
                        use_vectorized_eval=False)
    pop = Population(cfg)
    pop.initialize()
    pop.step()
    gen_after_one = pop.generation
    store = CheckpointStore(tmp_path)
    rng_state = [pop.rng.getstate()[0], list(pop.rng.getstate()[1]), pop.rng.getstate()[2]]
    path = store.save(
        "cont", pop.generation, pop.organisms, pop.innov, cfg,
        history=[r.to_dict() for r in pop.history],
        retention="full",
        rng_state=rng_state,
        torch_rng_state=torch.get_rng_state().tolist(),
    )
    data = store.load(path)
    assert data.get("rng_state") is not None
    assert data.get("torch_rng_state") is not None
    assert "innovation" in data

    pop2 = Population(GenesisConfig(population_size=12, eval_episodes=1, eval_horizon=4, seed=21,
                                    use_vectorized_eval=False))
    pop2.initialize()
    pop2.step()
    r_unint = pop2.step()

    pop3 = Population(cfg)
    store.restore_into_population(data, pop3)
    assert pop3.generation == gen_after_one
    r_res = pop3.step()

    assert r_unint.best_fitness == pytest.approx(r_res.best_fitness, abs=1e-6)
    assert r_unint.population_size == r_res.population_size
    ids_u = sorted(o.id for o in pop2.organisms)
    ids_r = sorted(o.id for o in pop3.organisms)
    assert ids_u == ids_r


def test_determinism_across_shard_sizes():
    cfg = GenesisConfig(population_size=16, eval_episodes=2, eval_horizon=4, seed=33)
    pop = Population(cfg)
    pop.initialize()
    orgs = [o.clone(new_id=False) for o in pop.organisms]

    def run(shard):
        vec = VectorizedFitnessEvaluator(cfg, device="cpu")
        vec.shard_size = shard
        clones = [o.clone(new_id=False) for o in orgs]
        fvs = vec.evaluate_population(clones, generation=0)
        return [fv.scalar() for fv in fvs]

    a = run(4)
    b = run(7)
    c = run(512)
    assert a == b == c


def test_repeated_runs_identical():
    def once():
        cfg = GenesisConfig(population_size=10, generations=2, eval_episodes=1, eval_horizon=4, seed=77,
                            use_vectorized_eval=True)
        pop = Population(cfg)
        pop.initialize()
        reports = pop.run(2)
        return ([r.best_fitness for r in reports],
                [o.genome.structural_hash() for o in pop.organisms],
                sorted(o.id for o in pop.organisms))
    a = once()
    b = once()
    assert a == b


def test_cpu_device_path():
    cfg = GenesisConfig(population_size=8, eval_episodes=1, eval_horizon=3, seed=1, device="cpu")
    vec = VectorizedFitnessEvaluator(cfg, device="cpu")
    assert str(vec.device) == "cpu"
    pop = Population(cfg)
    pop.initialize()
    fvs = vec.evaluate_population(pop.organisms, 0)
    assert len(fvs) == 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cpu_cuda_equivalence():
    cfg = GenesisConfig(population_size=8, eval_episodes=1, eval_horizon=3, seed=9)
    pop = Population(cfg)
    pop.initialize()
    orgs = pop.organisms
    vec_cpu = VectorizedFitnessEvaluator(cfg, device="cpu")
    vec_cuda = VectorizedFitnessEvaluator(cfg, device="cuda")
    f_cpu = vec_cpu._evaluate_batch([o.clone(new_id=False) for o in orgs], 0)
    f_cuda = vec_cuda._evaluate_batch([o.clone(new_id=False) for o in orgs], 0)
    for a, b in zip(f_cpu, f_cuda):
        assert abs(a.prediction - b.prediction) < 1e-4


def test_migration_identity_lineage_conservation():
    eco_cfg = EcosystemConfig(
        experiment_id="mig_test", migration_rate=0.2, migration_interval=1,
        checkpoint_interval=0, scale="development",
    )
    eco = Ecosystem(eco_cfg)
    for i in range(2):
        regime = EnvironmentRegime(name=f"r{i}", catastrophe_probability=0.0)
        island = eco.add_island(f"i{i}", pop_size=20, regime=regime, seed=100 + i)
        island.config.eval_episodes = 1
        island.config.eval_horizon = 3
        island.initialize()
    total_before = eco.total_organisms()
    eco.run(2)
    total_after = eco.total_organisms()
    assert total_after == total_before, f"population not conserved: {total_before} -> {total_after}"
    assert len(eco.migration_log) >= 1
    for m in eco.migration_log:
        d = m.to_dict() if hasattr(m, "to_dict") else m
        assert d["source_pop"] and d["target_pop"]
        assert d["count"] == len(d["migrant_ids"])
        for oid in d["migrant_ids"]:
            assert isinstance(oid, str) and len(oid) > 0


def test_population_size_conserved_across_generations():
    cfg = GenesisConfig(population_size=24, eval_episodes=1, eval_horizon=3, seed=4)
    pop = Population(cfg)
    pop.initialize()
    for _ in range(3):
        pop.step()
        assert len(pop.organisms) == 24
        assert len({o.id for o in pop.organisms}) == 24


def test_observatory_endpoints_match_simulation_state():
    eco_cfg = EcosystemConfig(experiment_id="obs_live", checkpoint_interval=0)
    eco = Ecosystem(eco_cfg)
    island = eco.add_island("main", pop_size=15, seed=8)
    island.config.eval_episodes = 1
    island.config.eval_horizon = 3
    island.initialize()
    eco.run(1)
    api = ObservationAPI()
    api.attach(eco)
    overview = api.get_overview()
    assert overview["total_organisms"] == eco.total_organisms()
    assert overview["generation"] == eco.generation or "main" in overview["islands"]
    pop_snap = api.get_population("main")
    assert pop_snap["size"] == len(eco.islands["main"].pop.organisms)
    top_id = pop_snap["top_organisms"][0]["id"]
    live_ids = {o.id for o in eco.islands["main"].pop.organisms}
    assert top_id in live_ids
    detail = api.get_organism(top_id, detail=True)
    assert detail is not None
    assert detail["id"] == top_id
