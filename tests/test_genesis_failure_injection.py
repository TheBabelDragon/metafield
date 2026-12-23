"""Failure-injection tests for vectorized evaluation and checkpoint rollback."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from genesis import GenesisConfig, Population, CheckpointStore
from genesis.checkpoint import CheckpointRestoreError, capture_rng_bundle
from genesis.fitness import FitnessVector
from genesis.vectorized import VectorizedFitnessEvaluator


def test_vectorized_nonfinite_fitness_raises(monkeypatch):
    """Malformed / non-finite vectorized outputs must raise, not clamp."""
    cfg = GenesisConfig(
        population_size=8, eval_episodes=1, eval_horizon=2, seed=1,
        use_vectorized_eval=True,
    )
    pop = Population(cfg)
    pop.config.use_vectorized_eval = False
    pop.initialize()
    pop.config.use_vectorized_eval = True

    real_eval = VectorizedFitnessEvaluator(cfg, device="cpu")
    real_batch = real_eval._evaluate_batch

    def bad_batch(organisms, generation):
        fvs = real_batch(organisms, generation)
        f = fvs[0]
        return [
            FitnessVector(
                prediction=float("nan"), adaptation=f.adaptation, stability=f.stability,
                efficiency=f.efficiency, novelty=f.novelty, generalization=f.generalization,
                robustness=f.robustness,
            )
        ] + fvs[1:]

    monkeypatch.setattr(
        VectorizedFitnessEvaluator, "_evaluate_batch",
        lambda self, orgs, gen: bad_batch(orgs, gen),
    )
    pop._vec_eval = None
    with pytest.raises(ValueError, match="non-finite"):
        pop._evaluate_all()


def test_checkpoint_rollback_preserves_innovation_and_metadata(tmp_path):
    cfg = GenesisConfig(population_size=8, eval_episodes=1, eval_horizon=3, seed=4)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    innov_next = pop.innov._next
    orig_ids = [o.id for o in pop.organisms]
    orig_gen = pop.generation
    orig_config_seed = pop.config.seed

    store = CheckpointStore(tmp_path)
    path = store.save(
        "inv", pop.generation, pop.organisms, pop.innov, cfg,
        retention="full", rng_bundle=capture_rng_bundle(population=pop),
    )
    data = store.load(path)
    data = dict(data)
    data["rng_bundle"] = dict(data["rng_bundle"])
    data["rng_bundle"]["torch_cpu"] = [0, 1, 2]

    with pytest.raises(CheckpointRestoreError):
        store.restore_into_population(data, pop)

    assert pop.innov._next == innov_next
    assert [o.id for o in pop.organisms] == orig_ids
    assert pop.generation == orig_gen
    assert pop.config.seed == orig_config_seed


def test_vectorized_failure_no_partial_fitness_assignment():
    """Vectorized failure must not leave partial fitness via sequential fallback."""
    cfg = GenesisConfig(
        population_size=12, eval_episodes=1, eval_horizon=3, seed=9,
        use_vectorized_eval=True,
    )
    pop = Population(cfg)
    pop.config.use_vectorized_eval = False
    pop.initialize()
    for o in pop.organisms:
        o.fitness = None
        o.adjusted_fitness = 0.0
    pop.config.use_vectorized_eval = True
    pop._vec_eval = None

    class BoomEvaluator:
        def evaluate_population(self, organisms, generation=0, sequential_fallback=False):
            raise RuntimeError("batch explode")

    with patch("genesis.vectorized.VectorizedFitnessEvaluator", return_value=BoomEvaluator()):
        with pytest.raises(RuntimeError, match="batch explode"):
            pop._evaluate_all()
    assert all(o.fitness is None for o in pop.organisms)
