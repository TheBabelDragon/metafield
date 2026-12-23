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
    assert torch.equal(before, mid)
    assert torch.equal(mid, after)
    assert o1.shape == (cfg.input_size,)
    assert o2.shape == (cfg.input_size,)
    o1b = env.reset(seed=1001)
    assert torch.allclose(o1, o1b)


def test_evaluation_does_not_consume_global_torch_rng():
    """Evaluation must not advance the global torch RNG (CPU)."""
    cfg = GenesisConfig(population_size=8, eval_episodes=2, eval_horizon=4, seed=5,
                        use_vectorized_eval=True)
    pop = Population(cfg)
    pop.initialize()

    torch.manual_seed(999)
    global_before = torch.get_rng_state().clone()
    torch.manual_seed(999)
    ref = torch.rand(8)

    torch.manual_seed(999)
    from genesis.fitness import FitnessEvaluator
    seq = FitnessEvaluator(cfg)
    for o in pop.organisms:
        seq.evaluate(o, generation=0)
    after_seq = torch.get_rng_state().clone()
    assert torch.equal(global_before, after_seq), "sequential eval mutated global torch RNG"

    torch.manual_seed(999)
    vec = VectorizedFitnessEvaluator(cfg, device="cpu")
    vec.shard_size = 3
    clones = [o.clone(new_id=False) for o in pop.organisms]
    vec.evaluate_population(clones, generation=0, sequential_fallback=False)
    after_batch = torch.get_rng_state().clone()
    assert torch.equal(global_before, after_batch), "batch eval mutated global torch RNG"

    torch.manual_seed(999)
    after_draw = torch.rand(8)
    assert torch.allclose(ref, after_draw)


def test_sequential_vectorized_equivalence_identical_trajectories():
    """Same seeds, same fitness definition → numerical agreement within tolerance.

    Exact identity is guaranteed on the sequential_fallback path (shared FitnessEvaluator).
    Batch path uses the same seeds and fitness formulas; residual differences come from
    BatchedPhenotype vs NeuralPhenotype aggregation order.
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
            assert abs(sv - vv) <= 1e-4, f"org {i} {key}: seq={sv} vec={vv}"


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
    assert max_abs <= 1e-4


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
    from genesis.checkpoint import capture_rng_bundle
    path = store.save(
        "cont", pop.generation, pop.organisms, pop.innov, cfg,
        history=[r.to_dict() for r in pop.history],
        retention="full",
        rng_state=rng_state,
        torch_rng_state=torch.get_rng_state().tolist(),
        rng_bundle=capture_rng_bundle(pop),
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
        fvs = vec.evaluate_population(clones, generation=0, sequential_fallback=False)
        return [(round(fv.prediction, 10), round(fv.stability, 10)) for fv in fvs]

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
    all_ids = []
    for n, isl in eco.islands.items():
        ids = [o.id for o in isl.pop.organisms]
        assert len(ids) == len(set(ids)), f"duplicate IDs in {n}"
        all_ids.extend(ids)
    assert len(all_ids) == len(set(all_ids)), "duplicate IDs across islands"
    for m in eco.migration_log:
        d = m.to_dict() if hasattr(m, "to_dict") else m
        assert d["source_pop"] and d["target_pop"]
        assert d["count"] == len(d["migrant_ids"])
        for oid in d["migrant_ids"]:
            assert isinstance(oid, str) and len(oid) > 0
        tgt = eco.islands[d["target_pop"]]
        assert any(
            o.ancestry.inheritance_notes.get("migrant") == "true"
            for o in tgt.pop.organisms
        ) or d["count"] == 0


def test_population_size_conserved_across_generations():
    cfg = GenesisConfig(population_size=24, eval_episodes=1, eval_horizon=3, seed=4)
    pop = Population(cfg)
    pop.initialize()
    for _ in range(3):
        pop.step()
        assert len(pop.organisms) == 24
        assert len({o.id for o in pop.organisms}) == 24


def test_observatory_endpoints_match_simulation_state():
    eco_cfg = EcosystemConfig(
        experiment_id="obs_live", checkpoint_interval=0,
        migration_rate=0.15, migration_interval=1,
    )
    eco = Ecosystem(eco_cfg)
    for i in range(2):
        island = eco.add_island(f"isl{i}", pop_size=12, seed=8 + i)
        island.config.eval_episodes = 1
        island.config.eval_horizon = 3
        island.initialize()
    eco.run(3)
    api = ObservationAPI()
    api.attach(eco)
    overview = api.get_overview()
    assert overview["total_organisms"] == eco.total_organisms()
    assert overview["generation"] == eco.generation
    assert set(overview["islands"].keys()) == set(eco.islands.keys())
    for name, isl in eco.islands.items():
        pop_snap = api.get_population(name)
        assert pop_snap is not None
        assert pop_snap["size"] == len(isl.pop.organisms)
        live_ids = {o.id for o in isl.pop.organisms}
        for top in pop_snap.get("top_organisms", []):
            assert top["id"] in live_ids
        if pop_snap.get("top_organisms"):
            top_id = pop_snap["top_organisms"][0]["id"]
            detail = api.get_organism(top_id, detail=True)
            assert detail is not None
            assert detail["id"] == top_id
    assert "migrations" in overview
    tel = api.telemetry()
    assert tel["total_organisms"] == eco.total_organisms()
    eco.run(1)
    api.refresh()
    assert api.get_overview()["generation"] == eco.generation


def test_batched_recurrent_matches_sequential_phenotype():
    """BatchedPhenotype multi-step relaxation agrees with NeuralPhenotype."""
    innov = InnovationTracker()
    rng = random.Random(5)
    g = Genome.create_minimal(2, 1, innov, rng)
    hid_id = max(g.nodes) + 1
    hid = NodeGene(innov.next(), hid_id, NodeType.HIDDEN, Activation.TANH)
    g.nodes[hid_id] = hid
    inp = next(n for n, ng in g.nodes.items() if ng.node_type == NodeType.INPUT)
    out = next(n for n, ng in g.nodes.items() if ng.node_type == NodeType.OUTPUT)
    for c in [
        ConnectionGene(innov.next(), inp, hid_id, 0.5, True),
        ConnectionGene(innov.next(), hid_id, out, 0.5, True),
        ConnectionGene(innov.next(), out, hid_id, 0.3, True),
    ]:
        g.connections[c.innovation] = c
    assert g.has_cycle()
    ph = NeuralPhenotype(g, device="cpu")
    assert ph.is_recurrent
    from genesis.vectorized import BatchedPhenotype
    bp = BatchedPhenotype([g], device=torch.device("cpu"), input_size=2, output_size=1)
    assert bp.is_recurrent[0] is True
    assert bp.recurrent_steps[0] == ph.recurrent_steps
    x = torch.tensor([[0.3, -0.2]])
    y_seq = ph(x.squeeze(0))
    y_batch = bp.forward_batch(x)
    assert abs(float(y_seq.item()) - float(y_batch[0, 0].item())) < 1e-5


def test_checkpoint_resume_multi_generation_identity(tmp_path):
    """Uninterrupted vs checkpoint-resumed match IDs, hashes, fitness over several gens."""
    from genesis.checkpoint import capture_rng_bundle
    cfg = GenesisConfig(population_size=10, eval_episodes=1, eval_horizon=3, seed=99,
                        use_vectorized_eval=False)
    u = Population(cfg)
    u.initialize()
    u.step()
    store = CheckpointStore(tmp_path)
    st = u.rng.getstate()
    path = store.save(
        "multi", u.generation, u.organisms, u.innov, cfg,
        history=[r.to_dict() for r in u.history],
        retention="full",
        rng_state=[st[0], list(st[1]), st[2]],
        torch_rng_state=torch.get_rng_state().tolist(),
        rng_bundle=capture_rng_bundle(u),
    )
    for _ in range(3):
        u.step()
    u_ids = sorted(o.id for o in u.organisms)
    u_hashes = sorted(o.genome.structural_hash() for o in u.organisms)
    u_fits = sorted((o.id, round(o.adjusted_fitness, 8)) for o in u.organisms)
    data = store.load(path)
    r = Population(cfg)
    store.restore_into_population(data, r)
    for _ in range(3):
        r.step()
    assert r.generation == u.generation
    assert sorted(o.id for o in r.organisms) == u_ids
    assert sorted(o.genome.structural_hash() for o in r.organisms) == u_hashes
    assert sorted((o.id, round(o.adjusted_fitness, 8)) for o in r.organisms) == u_fits


def test_rng_independence_across_organisms_episodes_shards():
    """Different seeds differ; same seed matches; shard size does not change results."""
    from genesis.vectorized import _org_episode_seed
    cfg = GenesisConfig(population_size=6, eval_episodes=2, eval_horizon=3, seed=3)
    env = FieldEnvironment(input_size=cfg.input_size, output_size=cfg.output_size, seed=0)
    a = env.reset(seed=100)
    b = env.reset(seed=200)
    assert not torch.allclose(a, b)
    assert torch.allclose(a, env.reset(seed=100))
    assert _org_episode_seed(42, 0, 0, 3) != _org_episode_seed(42, 0, 1, 3)
    pop = Population(cfg)
    pop.initialize()
    orgs = [o.clone(new_id=False) for o in pop.organisms]
    vec = VectorizedFitnessEvaluator(cfg, device="cpu")
    def fmap(shard):
        vec.shard_size = shard
        clones = [o.clone(new_id=False) for o in orgs]
        fvs = vec.evaluate_population(clones, generation=0, sequential_fallback=False)
        return {clones[i].id: (round(fvs[i].prediction, 8), round(fvs[i].stability, 8))
                for i in range(len(clones))}
    assert fmap(4) == fmap(2) == fmap(7)
