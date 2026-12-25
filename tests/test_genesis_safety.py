"""Regression: migration group recovery, global RNG rollback, silent-failure bans."""

from __future__ import annotations

import random
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from genesis import (
    GenesisConfig, Population, Ecosystem, EcosystemConfig, EnvironmentRegime,
    CheckpointStore,
)
from genesis.checkpoint import CheckpointRestoreError, capture_rng_bundle
from genesis.checkpoint_rng import restore_global_rng


def _build_eco(tmp_path, names=("alpha", "beta"), pop_size=16, seed=90, migration_rate=0.3):
    eco = Ecosystem(EcosystemConfig(
        experiment_id="safe",
        checkpoint_dir=str(Path(tmp_path) / "ck"),
        checkpoint_interval=0,
        migration_rate=migration_rate,
        migration_interval=1,
    ))
    for i, name in enumerate(names):
        isl = eco.add_island(
            name, pop_size=pop_size, seed=seed + i,
            regime=EnvironmentRegime(name=name, catastrophe_probability=0.0),
        )
        isl.config.eval_episodes = 1
        isl.config.eval_horizon = 2
        isl.use_vectorized = False
        isl.config.use_vectorized_eval = False
        isl.initialize()
    return eco


def test_duplicate_recovery_throw_does_not_strand_migrant(tmp_path):
    eco = _build_eco(tmp_path, pop_size=14)
    for isl in eco.islands.values():
        isl.step()
    eco.generation = 1

    src, tgt = eco.islands["alpha"], eco.islands["beta"]
    migrants = src.export_migrants(1)
    m = migrants[0]
    twin = m.clone(new_id=False)
    tgt.pop._register(twin)
    after_twin = eco.total_organisms()

    real_src = src.pop._register
    calls = {"n": 0}

    def src_fail_once(org):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("dup return blocked")
        return real_src(org)

    in_flight = [m]
    hard_error = None
    with patch.object(src.pop, "_register", side_effect=src_fail_once):
        while in_flight:
            mm = in_flight[0]
            if mm.id in tgt.pop._id_set:
                try:
                    if mm.id not in src.pop._id_set:
                        src.pop._register(mm)
                except Exception as exc:
                    hard_error = exc
                    break
                in_flight.pop(0)
                continue
            break

    assert hard_error is not None
    assert in_flight and in_flight[0].id == m.id
    eco._return_migrants_to_source(src, in_flight)
    assert m.id in src.pop._id_set
    assert eco.total_organisms() == after_twin + 1
    for isl in eco.islands.values():
        assert isl.pop._id_set == {o.id for o in isl.pop.organisms}


def test_multi_group_early_hard_failure_recovers_pending(tmp_path):
    eco = _build_eco(tmp_path, names=("alpha", "beta", "gamma"), pop_size=18, migration_rate=0.25)
    for isl in eco.islands.values():
        isl.step()
    eco.generation = 1
    total = eco.total_organisms()

    originals = {n: i.pop._register for n, i in eco.islands.items()}
    fired = {"n": 0}

    def make_boom(name):
        real = originals[name]
        def boom(org):
            fired["n"] += 1
            if fired["n"] == 1:
                real(org)
                raise RuntimeError("early group fail")
            return real(org)
        return boom

    for n, i in eco.islands.items():
        i.pop._register = make_boom(n)

    with pytest.raises(RuntimeError, match="early group fail"):
        eco._migrate()

    for n, i in eco.islands.items():
        i.pop._register = originals[n]

    assert eco.total_organisms() == total
    all_ids = [o.id for isl in eco.islands.values() for o in isl.pop.organisms]
    assert len(all_ids) == len(set(all_ids))


def test_python_global_rng_restored_on_failed_restore(tmp_path):
    cfg = GenesisConfig(population_size=6, eval_episodes=1, eval_horizon=2, seed=5)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    random.seed(12345)
    before = random.getstate()
    store = CheckpointStore(tmp_path)
    path = store.save(
        "py", pop.generation, pop.organisms, pop.innov, cfg,
        retention="full", rng_bundle=capture_rng_bundle(population=pop),
    )
    data = store.load(path)
    data = dict(data)
    data["rng_bundle"] = dict(data["rng_bundle"])
    data["rng_bundle"]["torch_cpu"] = [1, 2, 3]
    with pytest.raises(CheckpointRestoreError):
        store.restore_into_population(data, pop)
    assert random.getstate() == before


def test_torch_rollback_failure_is_reported(tmp_path):
    cfg = GenesisConfig(population_size=6, eval_episodes=1, eval_horizon=2, seed=6)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    store = CheckpointStore(tmp_path)
    path = store.save(
        "tr", pop.generation, pop.organisms, pop.innov, cfg,
        retention="full", rng_bundle=capture_rng_bundle(population=pop),
    )
    data = store.load(path)
    data = dict(data)
    data["rng_bundle"] = dict(data["rng_bundle"])
    data["rng_bundle"]["torch_cpu"] = [1, 2, 3]

    real_set = torch.set_rng_state
    calls = {"n": 0}

    def flaky_set(state):
        calls["n"] += 1
        if calls["n"] > 2:
            raise RuntimeError("torch rollback boom")
        return real_set(state)

    with patch.object(torch, "set_rng_state", side_effect=flaky_set):
        with pytest.raises(CheckpointRestoreError) as ei:
            store.restore_into_population(data, pop)
    msg = str(ei.value).lower()
    assert "rollback" in msg or "torch" in msg


def test_absent_vs_none_checkpoint_history_attr(tmp_path):
    cfg = GenesisConfig(population_size=6, eval_episodes=1, eval_horizon=2, seed=7)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    if hasattr(pop, "_checkpoint_history"):
        delattr(pop, "_checkpoint_history")

    store = CheckpointStore(tmp_path)
    path = store.save(
        "hist", pop.generation, pop.organisms, pop.innov, cfg,
        retention="full", rng_bundle=capture_rng_bundle(population=pop),
    )
    data = store.load(path)
    data = dict(data)
    data["rng_bundle"] = dict(data["rng_bundle"])
    data["rng_bundle"]["torch_cpu"] = [1, 2, 3]
    with pytest.raises(CheckpointRestoreError):
        store.restore_into_population(data, pop)
    hist = getattr(pop, "_checkpoint_history", None)
    assert hist is None or hist == []


def test_rng_bundle_rollback_reports_errors():
    bad = {
        "scope": "global",
        "python_random": list(range(624)),
        "python_random_version": 3,
        "python_random_gauss": None,
        "torch_cpu": list(range(100)),
    }
    before = random.getstate()
    before_t = torch.get_rng_state().clone()
    with pytest.raises(CheckpointRestoreError) as ei:
        restore_global_rng(bad)
    assert "failed to restore" in str(ei.value).lower() or "rollback" in str(ei.value).lower()
    try:
        assert random.getstate() == before
        assert torch.equal(torch.get_rng_state(), before_t)
    except AssertionError:
        assert "rollback" in str(ei.value).lower()


def test_successful_restore_full_continuation(tmp_path):
    cfg = GenesisConfig(population_size=10, eval_episodes=1, eval_horizon=2, seed=11)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    pop.step()
    store = CheckpointStore(tmp_path)
    path = store.save(
        "ok", pop.generation, pop.organisms, pop.innov, cfg,
        retention="full", rng_bundle=capture_rng_bundle(population=pop),
    )
    data = store.load(path)
    pop.step()
    meta = store.restore_into_population(data, pop)
    assert meta.generation == data["meta"]["generation"]
    assert len(pop.organisms) == 10
    pop.step()
    assert len(pop.organisms) == 10
