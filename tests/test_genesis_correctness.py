"""Correctness and regression tests for Genesis massive / vectorized paths."""

from __future__ import annotations

import random
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from genesis import (
    GenesisConfig, Population, Ecosystem, EcosystemConfig, EnvironmentRegime,
    VectorizedFitnessEvaluator, CheckpointStore, ObservationAPI, Genome,
    InnovationTracker, Organism,
)
from genesis.fitness import FitnessEvaluator
from genesis.checkpoint import CheckpointRestoreError, capture_rng_bundle, restore_rng_bundle
from genesis.checkpoint_rng import (
    capture_global_rng, capture_population_rng, restore_global_rng, restore_population_rng,
)
from genesis.genome import NodeType, Activation, ConnectionGene, NodeGene, NeuralPhenotype
from genesis.vectorized import BatchedPhenotype


def test_vectorized_failure_propagates_from_population():
    cfg = GenesisConfig(population_size=12, eval_episodes=1, eval_horizon=3, seed=123, use_vectorized_eval=True)
    pop = Population(cfg)
    class BoomEvaluator:
        def evaluate_population(self, organisms, generation=0, sequential_fallback=False):
            raise RuntimeError("intentional vectorized evaluation failure")
    with patch("genesis.vectorized.VectorizedFitnessEvaluator", return_value=BoomEvaluator()):
        pop._vec_eval = None
        with pytest.raises(RuntimeError, match="intentional vectorized evaluation failure"):
            pop.initialize()


def test_vectorized_failure_propagates_on_step():
    cfg = GenesisConfig(population_size=12, eval_episodes=1, eval_horizon=3, seed=55, use_vectorized_eval=False)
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
    cfg = GenesisConfig(population_size=16, eval_episodes=1, eval_horizon=3, seed=7, use_vectorized_eval=False)
    pop = Population(cfg)
    pop.initialize()
    assert pop._vec_eval is None
    assert all(o.fitness is not None for o in pop.organisms)


def test_vectorized_actually_runs_on_init_and_step():
    cfg = GenesisConfig(population_size=16, eval_episodes=1, eval_horizon=3, seed=7, use_vectorized_eval=True)
    pop = Population(cfg)
    pop.initialize()
    assert pop._vec_eval is not None
    assert type(pop._vec_eval).__name__ == "VectorizedFitnessEvaluator"
    pop.step()
    assert all(o.fitness is not None for o in pop.organisms)


def test_no_broad_exception_handler_in_population_source():
    import genesis.population as pop_mod, inspect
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


def test_sequential_vectorized_equivalence_identical_trajectories():
    cfg = GenesisConfig(population_size=8, eval_episodes=2, eval_horizon=6, seed=42, input_size=4, output_size=2)
    innov = InnovationTracker()
    rng = random.Random(0)
    organisms = [Organism(genome=Genome.create_minimal(cfg.input_size, cfg.output_size, innov, rng, "predictor"), seed=1000+i, generation=0) for i in range(8)]
    seq = FitnessEvaluator(cfg)
    seq_fvs = [seq.evaluate(o.clone(new_id=False), generation=0) for o in organisms]
    clones = [o.clone(new_id=False) for o in organisms]
    vec = VectorizedFitnessEvaluator(cfg, device="cpu")
    vec_fvs = vec.evaluate_population(clones, generation=0, sequential_fallback=False)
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
    assert torch.equal(before, torch.get_rng_state())


def test_checkpoint_restore_fails_on_corrupt_rng_bundle(tmp_path):
    cfg = GenesisConfig(population_size=6, eval_episodes=1, eval_horizon=3, seed=3)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    with pytest.raises(CheckpointRestoreError):
        restore_rng_bundle({"python_random": None}, population=pop)
    with pytest.raises(CheckpointRestoreError):
        restore_rng_bundle({}, population=pop)
    with pytest.raises(CheckpointRestoreError):
        restore_rng_bundle(None, population=pop)


def test_checkpoint_validate_before_mutate(tmp_path):
    cfg = GenesisConfig(population_size=8, eval_episodes=1, eval_horizon=3, seed=1)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    original_ids = [o.id for o in pop.organisms]
    original_gen = pop.generation
    store = CheckpointStore(tmp_path)
    path = store.save("val", pop.generation, pop.organisms, pop.innov, cfg, retention="full", rng_bundle=capture_rng_bundle(population=pop))
    data = store.load(path)
    data["organisms"] = []
    with pytest.raises(CheckpointRestoreError):
        store.restore_into_population(data, pop)
    assert [o.id for o in pop.organisms] == original_ids
    assert pop.generation == original_gen


def test_checkpoint_rollback_on_bad_rng_after_stage(tmp_path):
    cfg = GenesisConfig(population_size=8, eval_episodes=1, eval_horizon=3, seed=2)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    original_ids = [o.id for o in pop.organisms]
    original_gen = pop.generation
    original_rng = pop.rng.getstate()
    store = CheckpointStore(tmp_path)
    path = store.save("rb", pop.generation, pop.organisms, pop.innov, cfg, retention="full", rng_bundle=capture_rng_bundle(population=pop))
    data = store.load(path)
    data["rng_bundle"] = dict(data["rng_bundle"])
    data["rng_bundle"]["torch_cpu"] = [1, 2, 3]
    with pytest.raises(CheckpointRestoreError):
        store.restore_into_population(data, pop)
    assert [o.id for o in pop.organisms] == original_ids
    assert pop.generation == original_gen
    assert pop.rng.getstate() == original_rng


def test_checkpoint_resume_basic(tmp_path):
    cfg = GenesisConfig(population_size=10, eval_episodes=1, eval_horizon=4, seed=3)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    pop.step()
    store = CheckpointStore(tmp_path)
    path = store.save("exp1", pop.generation, pop.organisms, pop.innov, cfg, retention="full", rng_bundle=capture_rng_bundle(population=pop))
    data = store.load(path)
    organisms, innov, cfg2, meta, rng_state = store.restore_population(data)
    assert len(organisms) == 10
    assert meta.generation == pop.generation
    assert innov._next == pop.innov._next


def test_ecosystem_global_rng_restored_once(tmp_path):
    def build(seed_base=5):
        eco = Ecosystem(EcosystemConfig(experiment_id="rng_once", checkpoint_dir=str(tmp_path / "ck"), checkpoint_interval=0, migration_interval=0))
        for i, name in enumerate(["zulu", "alpha", "mike"]):
            isl = eco.add_island(name, pop_size=6, seed=seed_base + i)
            isl.config.eval_episodes = 1
            isl.config.eval_horizon = 2
            isl.use_vectorized = False
            isl.config.use_vectorized_eval = False
            isl.initialize()
        return eco
    a = build()
    a.run(1)
    path = a.save_ecosystem()
    r1 = Ecosystem.load_ecosystem(path)
    g1 = capture_global_rng()
    r2 = Ecosystem.load_ecosystem(path)
    g2 = capture_global_rng()
    assert g1["python_random"] == g2["python_random"]
    assert g1["torch_cpu"] == g2["torch_cpu"]
    for n in r1.islands:
        assert r1.islands[n].pop.rng.getstate() == r2.islands[n].pop.rng.getstate()


def test_ecosystem_save_load_roundtrip(tmp_path):
    eco_cfg = EcosystemConfig(experiment_id="eco_rt", checkpoint_interval=0, checkpoint_dir=str(tmp_path), migration_rate=0.1, migration_interval=1)
    eco = Ecosystem(eco_cfg)
    for i, name in enumerate(["a", "b"]):
        island = eco.add_island(name, pop_size=8, seed=10 + i, regime=EnvironmentRegime(name=name, catastrophe_probability=0.0))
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


def _eco_fingerprint(eco):
    islands = {}
    for name in sorted(eco.islands.keys()):
        isl = eco.islands[name]
        orgs = sorted(isl.pop.organisms, key=lambda o: o.id)
        islands[name] = {
            "generation": isl.pop.generation,
            "ids": [o.id for o in orgs],
            "hashes": [o.genome.structural_hash() for o in orgs],
            "fitness": [None if o.fitness is None else round(o.adjusted_fitness, 8) for o in orgs],
            "parents": [list(o.parent_ids) for o in orgs],
            "pop_rng": list(isl.pop.rng.getstate()[1][:16]),
        }
    return {
        "generation": eco.generation,
        "innov_next": eco.shared_innov._next,
        "migration": [m.to_dict() for m in eco.migration_log],
        "islands": islands,
        "global_py_prefix": list(random.getstate()[1][:8]),
        "global_torch_sum": int(torch.get_rng_state().sum().item()),
    }


def test_ecosystem_continuation_equivalence(tmp_path):
    N, K = 4, 2
    def build():
        eco = Ecosystem(EcosystemConfig(experiment_id="cont", checkpoint_dir=str(tmp_path / "ck"), checkpoint_interval=0, migration_rate=0.15, migration_interval=1))
        for i, name in enumerate(["alpha", "beta"]):
            isl = eco.add_island(name, pop_size=10, seed=20 + i, regime=EnvironmentRegime(name=name, catastrophe_probability=0.0))
            isl.config.eval_episodes = 1
            isl.config.eval_horizon = 3
            isl.use_vectorized = False
            isl.config.use_vectorized_eval = False
            isl.initialize()
        return eco
    ref = build()
    ref.run(N)
    ref_fp = _eco_fingerprint(ref)
    a = build()
    a.run(K)
    path = a.save_ecosystem()
    restored = Ecosystem.load_ecosystem(path)
    restored.run(N - K)
    cont_fp = _eco_fingerprint(restored)
    assert cont_fp["generation"] == ref_fp["generation"]
    assert cont_fp["innov_next"] == ref_fp["innov_next"]
    assert cont_fp["migration"] == ref_fp["migration"]
    for name in ref_fp["islands"]:
        r, c = ref_fp["islands"][name], cont_fp["islands"][name]
        assert c["ids"] == r["ids"]
        assert c["hashes"] == r["hashes"]
        assert c["fitness"] == r["fitness"]
        assert c["parents"] == r["parents"]
        assert c["pop_rng"] == r["pop_rng"]
    assert cont_fp["global_py_prefix"] == ref_fp["global_py_prefix"]
    assert cont_fp["global_torch_sum"] == ref_fp["global_torch_sum"]


def test_migration_identity_lineage_conservation():
    eco = Ecosystem(EcosystemConfig(experiment_id="mig_test", migration_rate=0.15, migration_interval=1, checkpoint_interval=0))
    for i, regime_name in enumerate(["stable", "volatile"]):
        island = eco.add_island(f"island_{i}", pop_size=20, regime=EnvironmentRegime(name=regime_name, catastrophe_probability=0.0), seed=10 + i)
        island.config.eval_episodes = 1
        island.config.eval_horizon = 4
        island.config.use_vectorized_eval = False
        island.use_vectorized = False
        island.initialize()
    total_before = eco.total_organisms()
    for isl in eco.islands.values():
        isl.step()
    eco.generation = 1
    id_to_genome = {}
    id_to_parents = {}
    id_to_gen = {}
    for isl in eco.islands.values():
        for o in isl.pop.organisms:
            id_to_genome[o.id] = o.genome.structural_hash()
            id_to_parents[o.id] = o.parent_ids
            id_to_gen[o.id] = o.generation
    eco._migrate()
    assert eco.total_organisms() == total_before
    assert len(eco.migration_log) >= 1
    for ev in eco.migration_log:
        dest = eco.islands[ev.target_pop]
        dest_ids = {o.id for o in dest.pop.organisms}
        for mid in ev.migrant_ids:
            assert mid in id_to_genome and mid in dest_ids
            found = next(o for o in dest.pop.organisms if o.id == mid)
            assert found.genome.structural_hash() == id_to_genome[mid]
            assert found.parent_ids == id_to_parents[mid]
            assert found.generation == id_to_gen[mid]


def test_migration_duplicate_id_rejection_returns_to_source():
    eco = Ecosystem(EcosystemConfig(experiment_id="dup", checkpoint_interval=0, migration_interval=0))
    a = eco.add_island("a", pop_size=8, seed=1)
    b = eco.add_island("b", pop_size=8, seed=2)
    for isl in (a, b):
        isl.config.eval_episodes = 1
        isl.config.eval_horizon = 2
        isl.use_vectorized = False
        isl.config.use_vectorized_eval = False
        isl.initialize()
    migrants = a.export_migrants(1)
    m = migrants[0]
    twin = m.clone(new_id=False)
    b.pop._register(twin)
    rejected = b.receive_migrants(migrants)
    assert len(rejected) == 1 and rejected[0].id == m.id
    assert sum(1 for o in b.pop.organisms if o.id == m.id) == 1
    assert a.receive_migrants(rejected) == []
    assert m.id in a.pop._id_set
    assert len(a.pop.organisms) == 8


def test_population_size_conserved_across_generations():
    cfg = GenesisConfig(population_size=18, generations=3, eval_episodes=1, eval_horizon=3, seed=9)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    for _ in range(3):
        pop.step()
        assert len(pop.organisms) == 18
        assert len({o.id for o in pop.organisms}) == 18


def _make_cyclic_genome(innov, rng, input_size=3, output_size=1):
    g = Genome.create_minimal(input_size, output_size, innov, rng)
    n1 = g.next_node_id()
    g.nodes[n1] = NodeGene(innovation=innov.next(), node_id=n1, node_type=NodeType.HIDDEN, activation=Activation.TANH)
    n2 = g.next_node_id()
    g.nodes[n2] = NodeGene(innovation=innov.next(), node_id=n2, node_type=NodeType.HIDDEN, activation=Activation.TANH)
    i1, i2 = innov.next(), innov.next()
    g.connections[i1] = ConnectionGene(innovation=i1, in_node=n1, out_node=n2, weight=0.4)
    g.connections[i2] = ConnectionGene(innovation=i2, in_node=n2, out_node=n1, weight=-0.3)
    for nid in sorted(nid for nid, ng in g.nodes.items() if ng.node_type == NodeType.INPUT):
        ii = innov.next()
        g.connections[ii] = ConnectionGene(innovation=ii, in_node=nid, out_node=n1, weight=0.5)
    for oid in sorted(nid for nid, ng in g.nodes.items() if ng.node_type == NodeType.OUTPUT):
        ii = innov.next()
        g.connections[ii] = ConnectionGene(innovation=ii, in_node=n2, out_node=oid, weight=0.6)
    assert g.has_cycle()
    return g


def test_recurrent_genome_explicit_not_silent_sorted_pass():
    innov = InnovationTracker()
    g = _make_cyclic_genome(innov, random.Random(0))
    bp = BatchedPhenotype([g], torch.device("cpu"), 3, 1)
    assert bp.is_recurrent[0] is True and bp.recurrent_steps[0] >= 2
    assert NeuralPhenotype(g).is_recurrent is True


def test_feedforward_genome_not_marked_recurrent():
    innov = InnovationTracker()
    g = Genome.create_minimal(4, 2, innov, random.Random(1))
    bp = BatchedPhenotype([g], torch.device("cpu"), 4, 2)
    assert bp.is_recurrent[0] is False and bp.recurrent_steps[0] == 1


def test_recurrent_temporal_sequence_sequential_vs_vectorized():
    innov = InnovationTracker()
    g = _make_cyclic_genome(innov, random.Random(42))
    net = NeuralPhenotype(g)
    bp = BatchedPhenotype([g], torch.device("cpu"), 3, 1)
    torch.manual_seed(0)
    seq = [torch.randn(3) for _ in range(5)]
    seq_outs = [net(x).detach() for x in seq]
    vec_outs = bp.forward_batch(torch.stack(seq).unsqueeze(0)).squeeze(0)
    for t in range(len(seq)):
        assert (seq_outs[t] - vec_outs[t]).abs().max().item() < 1e-4


def test_recurrent_mixed_batch_with_feedforward():
    innov = InnovationTracker()
    rng = random.Random(7)
    bp = BatchedPhenotype([_make_cyclic_genome(innov, rng), Genome.create_minimal(3, 1, innov, rng)], torch.device("cpu"), 3, 1)
    assert bp.is_recurrent[0] is True and bp.is_recurrent[1] is False
    y = bp.forward_batch(torch.randn(2, 3))
    assert y.shape == (2, 1) and torch.isfinite(y).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_rng_bundle_capture_restore():
    torch.cuda.manual_seed(7)
    before = torch.cuda.get_rng_state()
    bundle = capture_global_rng()
    assert bundle["torch_cuda"] is not None
    _ = torch.randn(4, device="cuda")
    restore_global_rng(bundle)
    assert torch.equal(before, torch.cuda.get_rng_state())


def test_cpu_rng_isolation_documented():
    cfg = GenesisConfig(population_size=6, eval_episodes=1, eval_horizon=3, seed=2)
    torch.manual_seed(42)
    before = torch.get_rng_state().clone()
    pop = Population(cfg)
    pop.config.use_vectorized_eval = False
    pop.initialize()
    assert torch.equal(torch.get_rng_state(), before)


def test_determinism_same_seed_sequential():
    def run(seed):
        cfg = GenesisConfig(population_size=12, generations=2, eval_episodes=2, eval_horizon=6, seed=seed)
        cfg.use_vectorized_eval = False
        pop = Population(cfg)
        pop.initialize()
        reports = pop.run(2)
        return [r.best_fitness for r in reports], [o.genome.structural_hash() for o in pop.organisms]
    a, ha = run(99)
    b, hb = run(99)
    assert a == b and ha == hb


def test_observatory_endpoints_match_simulation_state():
    eco = Ecosystem(EcosystemConfig(experiment_id="obs_test", checkpoint_interval=0))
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
    pop_snap = api.get_population("a")
    assert pop_snap["size"] == 12
    assert api.get_organism(pop_snap["top_organisms"][0]["id"]) is not None
