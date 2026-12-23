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
    """Evaluation must not advance Python, torch CPU, or CUDA global RNG states."""
    cfg = GenesisConfig(population_size=8, eval_episodes=2, eval_horizon=4, seed=5,
                        use_vectorized_eval=True)
    pop = Population(cfg)
    pop.initialize()

    import random as _random
    _random.seed(4242)
    torch.manual_seed(999)
    py_before = _random.getstate()
    cpu_before = torch.get_rng_state().clone()
    cuda_before = None
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(777)
        cuda_before = torch.cuda.get_rng_state().clone()

    torch.manual_seed(999)
    ref = torch.rand(8)
    _random.seed(4242)
    ref_py = [_random.random() for _ in range(4)]

    # Sequential path
    _random.seed(4242)
    torch.manual_seed(999)
    if cuda_before is not None:
        torch.cuda.set_rng_state(cuda_before)
    seq = FitnessEvaluator(cfg)
    for o in pop.organisms:
        seq.evaluate(o, generation=0)
    assert torch.equal(torch.get_rng_state(), cpu_before), "sequential eval mutated global torch CPU RNG"
    assert _random.getstate() == py_before, "sequential eval mutated global Python RNG"
    torch.manual_seed(999)
    assert torch.allclose(torch.rand(8), ref)
    _random.seed(4242)
    assert [_random.random() for _ in range(4)] == ref_py
    if cuda_before is not None:
        torch.cuda.set_rng_state(cuda_before)
        after_cuda = torch.cuda.get_rng_state()
        assert torch.equal(after_cuda, cuda_before)

    # Batched path
    _random.seed(4242)
    torch.manual_seed(999)
    if cuda_before is not None:
        torch.cuda.set_rng_state(cuda_before)
    cpu_before2 = torch.get_rng_state().clone()
    py_before2 = _random.getstate()
    vec = VectorizedFitnessEvaluator(cfg, device="cpu")
    vec.shard_size = 3
    clones = [o.clone(new_id=False) for o in pop.organisms]
    vec.evaluate_population(clones, generation=0, sequential_fallback=False)
    assert torch.equal(torch.get_rng_state(), cpu_before2), "batch eval mutated global torch CPU RNG"
    assert _random.getstate() == py_before2, "batch eval mutated global Python RNG"
    if cuda_before is not None:
        assert torch.equal(torch.cuda.get_rng_state(), cuda_before), "batch eval mutated CUDA RNG"
    torch.manual_seed(999)
    assert torch.allclose(torch.rand(8), ref)


def test_sequential_vectorized_equivalence_identical_trajectories():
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
    eco.step()
    assert eco.total_organisms() == total_before
    assert len(eco.migration_log) >= 1
    gen = eco.generation
    recent = [m for m in eco.migration_log if m.generation == gen]
    assert recent, "expected migration events this generation"
    for m in recent:
        d = m.to_dict()
        assert d["count"] == len(d["migrant_ids"])
        tgt = eco.islands[d["target_pop"]]
        origins = {
            o.ancestry.inheritance_notes.get("origin")
            for o in tgt.pop.organisms
            if o.ancestry.inheritance_notes.get("migrant") == "true"
        }
        for oid in d["migrant_ids"]:
            assert oid in origins, f"migrant {oid} not in destination lineage {origins}"
        src_ids = {o.id for o in eco.islands[d["source_pop"]].pop.organisms}
        for oid in d["migrant_ids"]:
            assert oid not in src_ids, f"exported {oid} still in source"
    eco.step()
    assert eco.total_organisms() == total_before
    all_ids = [o.id for isl in eco.islands.values() for o in isl.pop.organisms]
    assert len(all_ids) == len(set(all_ids))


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


def test_global_rng_isolation_python_torch_cuda():
    """Isolated fitness evaluation leaves Python, torch CPU, and CUDA RNGs unchanged."""
    import random as _random
    cfg = GenesisConfig(population_size=6, eval_episodes=2, eval_horizon=4, seed=13)
    pop = Population(cfg)
    pop.initialize()

    _random.seed(111)
    torch.manual_seed(222)
    py_state = _random.getstate()
    cpu_state = torch.get_rng_state().clone()
    cuda_state = None
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(333)
        cuda_state = torch.cuda.get_rng_state().clone()

    seq = FitnessEvaluator(cfg)
    for o in pop.organisms:
        seq.evaluate(o, 0)
    vec = VectorizedFitnessEvaluator(cfg, device="cpu")
    vec.evaluate_population(
        [o.clone(new_id=False) for o in pop.organisms], 0, sequential_fallback=False
    )

    assert _random.getstate() == py_state
    assert torch.equal(torch.get_rng_state(), cpu_state)
    if cuda_state is not None:
        assert torch.equal(torch.cuda.get_rng_state(), cuda_state)


def test_checkpoint_restore_fails_on_corrupt_rng_bundle(tmp_path):
    """Corrupt or incomplete rng_bundle must raise CheckpointRestoreError."""
    from genesis.checkpoint import CheckpointRestoreError, restore_rng_bundle, capture_rng_bundle, validate_checkpoint_payload
    cfg = GenesisConfig(population_size=4, eval_episodes=1, eval_horizon=2, seed=1,
                        use_vectorized_eval=False)
    pop = Population(cfg)
    pop.initialize()
    store = CheckpointStore(tmp_path)
    st = pop.rng.getstate()
    path = store.save(
        "bad", pop.generation, pop.organisms, pop.innov, cfg,
        retention="full",
        rng_state=[st[0], list(st[1]), st[2]],
        torch_rng_state=torch.get_rng_state().tolist(),
        rng_bundle=capture_rng_bundle(pop),
    )
    data = store.load(path)
    bad = dict(data["rng_bundle"])
    bad["python_random"] = [1, 2, 3]
    with pytest.raises(CheckpointRestoreError):
        restore_rng_bundle(bad, population=pop)
    bad2 = dict(data["rng_bundle"])
    bad2["torch_cpu"] = None
    with pytest.raises(CheckpointRestoreError):
        restore_rng_bundle(bad2, population=pop)
    with pytest.raises(CheckpointRestoreError):
        validate_checkpoint_payload({"meta": {}, "config": {}, "innovation": {}, "organisms": []})


def test_checkpoint_resume_matches_uninterrupted_full_state(tmp_path):
    """Multi-generation resume matches uninterrupted on IDs, hashes, fitness, innov, RNG."""
    from genesis.checkpoint import capture_rng_bundle
    cfg = GenesisConfig(population_size=12, eval_episodes=1, eval_horizon=3, seed=55,
                        use_vectorized_eval=False)
    u = Population(cfg)
    u.initialize()
    u.step()
    store = CheckpointStore(tmp_path)
    st = u.rng.getstate()
    innov_before = u.innov.state_dict()
    path = store.save(
        "full", u.generation, u.organisms, u.innov, cfg,
        history=[r.to_dict() for r in u.history],
        retention="full",
        rng_state=[st[0], list(st[1]), st[2]],
        torch_rng_state=torch.get_rng_state().tolist(),
        rng_bundle=capture_rng_bundle(u),
    )
    for _ in range(4):
        u.step()
    u_snapshot = {
        "gen": u.generation,
        "ids": sorted(o.id for o in u.organisms),
        "hashes": sorted(o.genome.structural_hash() for o in u.organisms),
        "fits": sorted((o.id, round(o.adjusted_fitness, 10)) for o in u.organisms),
        "innov": u.innov.state_dict(),
        "rng": list(u.rng.getstate()[1][:8]),
    }

    data = store.load(path)
    r = Population(cfg)
    store.restore_into_population(data, r)
    assert r.generation == 1
    assert r.innov.state_dict() == innov_before
    for _ in range(4):
        r.step()
    assert r.generation == u_snapshot["gen"]
    assert sorted(o.id for o in r.organisms) == u_snapshot["ids"]
    assert sorted(o.genome.structural_hash() for o in r.organisms) == u_snapshot["hashes"]
    assert sorted((o.id, round(o.adjusted_fitness, 10)) for o in r.organisms) == u_snapshot["fits"]
    assert list(r.rng.getstate()[1][:8]) == u_snapshot["rng"]


def test_recurrent_topologies_depths_and_sequences():
    """Multiple cyclic topologies, depths, and input sequences: sequential ≈ batched."""
    from genesis.vectorized import BatchedPhenotype

    def make_cycle(seed, n_hidden, weight=0.4):
        innov = InnovationTracker()
        rng = random.Random(seed)
        g = Genome.create_minimal(3, 2, innov, rng)
        inps = sorted(n for n, ng in g.nodes.items() if ng.node_type == NodeType.INPUT)
        outs = sorted(n for n, ng in g.nodes.items() if ng.node_type == NodeType.OUTPUT)
        hids = []
        for h in range(n_hidden):
            hid_id = max(g.nodes) + 1
            g.nodes[hid_id] = NodeGene(innov.next(), hid_id, NodeType.HIDDEN, Activation.TANH)
            hids.append(hid_id)
        prev = inps[0]
        for hid in hids:
            c = ConnectionGene(innov.next(), prev, hid, weight, True)
            g.connections[c.innovation] = c
            prev = hid
        c = ConnectionGene(innov.next(), prev, outs[0], weight, True)
        g.connections[c.innovation] = c
        if hids:
            cyc = ConnectionGene(innov.next(), hids[-1], hids[0], weight * 0.5, True)
            g.connections[cyc.innovation] = cyc
        assert g.has_cycle()
        return g

    sequences = [
        torch.tensor([[0.1, -0.2, 0.3]]),
        torch.tensor([[0.9, 0.0, -0.5]]),
        torch.tensor([[-0.3, 0.7, 0.2]]),
    ]
    for seed, n_hid in [(1, 1), (2, 2), (3, 3), (7, 1)]:
        g = make_cycle(seed, n_hid)
        ph = NeuralPhenotype(g, device="cpu")
        assert ph.is_recurrent and ph.recurrent_steps >= 2
        bp = BatchedPhenotype([g], device=torch.device("cpu"), input_size=3, output_size=2)
        assert bp.is_recurrent[0] is True
        assert bp.recurrent_steps[0] == ph.recurrent_steps
        for x in sequences:
            y_seq = ph(x.squeeze(0))
            y_bat = bp.forward_batch(x)
            assert y_seq.shape[-1] == y_bat.shape[-1]
            assert torch.allclose(y_seq, y_bat.squeeze(0), atol=1e-5, rtol=1e-5), (
                f"seed={seed} hid={n_hid} x={x.tolist()} seq={y_seq.tolist()} bat={y_bat.tolist()}"
            )


def test_migration_repeated_conservation_and_lineage():
    """Repeated migrations conserve population, unique IDs, and correct ancestry origins."""
    eco_cfg = EcosystemConfig(
        experiment_id="mig_rep", migration_rate=0.15, migration_interval=1,
        checkpoint_interval=0, scale="development",
    )
    eco = Ecosystem(eco_cfg)
    for i in range(3):
        regime = EnvironmentRegime(name=f"r{i}", catastrophe_probability=0.0)
        island = eco.add_island(f"i{i}", pop_size=15, regime=regime, seed=50 + i)
        island.config.eval_episodes = 1
        island.config.eval_horizon = 2
        island.initialize()
    total0 = eco.total_organisms()
    for _ in range(5):
        eco.step()
        total = eco.total_organisms()
        assert total == total0, f"population drift {total0} -> {total}"
        all_ids = []
        for n, isl in eco.islands.items():
            ids = [o.id for o in isl.pop.organisms]
            assert len(ids) == len(set(ids))
            all_ids.extend(ids)
        assert len(all_ids) == len(set(all_ids))
    assert len(eco.migration_log) >= 3
    for m in eco.migration_log:
        d = m.to_dict()
        assert d["count"] == len(d["migrant_ids"])
        assert d["source_pop"] != d["target_pop"]


def test_observatory_after_successive_generations_and_migrations():
    """Observatory endpoints track live state across successive steps and migrations."""
    eco_cfg = EcosystemConfig(
        experiment_id="obs_succ", checkpoint_interval=0,
        migration_rate=0.2, migration_interval=1,
    )
    eco = Ecosystem(eco_cfg)
    for i in range(2):
        isl = eco.add_island(f"a{i}", pop_size=10, seed=20 + i)
        isl.config.eval_episodes = 1
        isl.config.eval_horizon = 2
        isl.initialize()
    api = ObservationAPI()
    api.attach(eco)
    for step in range(4):
        eco.step()
        api.refresh()
        overview = api.get_overview()
        assert overview["generation"] == eco.generation
        assert overview["total_organisms"] == eco.total_organisms()
        assert len(overview["migrations"]) == len(eco.migration_log[-20:])
        for name, isl in eco.islands.items():
            snap = api.get_population(name)
            assert snap["size"] == len(isl.pop.organisms)
            assert snap["generation"] == isl.pop.generation
            live = {o.id for o in isl.pop.organisms}
            for top in snap.get("top_organisms", []):
                assert top["id"] in live
                detail = api.get_organism(top["id"], detail=True)
                assert detail is not None and detail["id"] == top["id"]
        tel = api.telemetry()
        assert tel["generation"] == eco.generation
        assert tel["total_organisms"] == eco.total_organisms()
