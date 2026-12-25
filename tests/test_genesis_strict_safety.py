"""Strict regression-safety: dual recovery failure, attribute presence, multi-fail rollback."""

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
from genesis.checkpoint_rng import (
    restore_global_rng, restore_population_rng, restore_rng_bundle,
)


def _build_eco(tmp_path, names=("alpha", "beta"), pop_size=14, seed=100, migration_rate=0.3):
    eco = Ecosystem(EcosystemConfig(
        experiment_id="strict",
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


def test_duplicate_recovery_with_remaining_in_flight(tmp_path):
    eco = _build_eco(tmp_path, pop_size=16)
    for isl in eco.islands.values():
        isl.step()
    src, tgt = eco.islands["alpha"], eco.islands["beta"]
    migrants = src.export_migrants(3)
    assert len(migrants) >= 2
    twin = migrants[0].clone(new_id=False)
    tgt.pop._register(twin)

    real_src = src.pop._register
    calls = {"n": 0}

    def fail_first(org):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("dup return fail")
        return real_src(org)

    in_flight = list(migrants)
    hard_error = None
    with patch.object(src.pop, "_register", side_effect=fail_first):
        while in_flight:
            m = in_flight[0]
            if m.id in tgt.pop._id_set:
                try:
                    if m.id not in src.pop._id_set:
                        src.pop._register(m)
                except Exception as exc:
                    hard_error = exc
                    break
                in_flight.pop(0)
                continue
            break

    assert hard_error is not None
    assert len(in_flight) >= 2
    eco._return_migrants_to_source(src, in_flight)
    for m in migrants:
        assert m.id in src.pop._id_set or m.id in tgt.pop._id_set
    for isl in eco.islands.values():
        assert isl.pop._id_set == {o.id for o in isl.pop.organisms}


def test_later_group_failure_preserves_earlier_commits(tmp_path):
    eco = _build_eco(tmp_path, names=("alpha", "beta", "gamma"), pop_size=18, migration_rate=0.25)
    for isl in eco.islands.values():
        isl.step()
    eco.generation = 1
    total = eco.total_organisms()
    originals = {n: i.pop._register for n, i in eco.islands.items()}
    count = {"n": 0}

    def make(name):
        real = originals[name]
        def boom(org):
            count["n"] += 1
            if count["n"] >= 3:
                real(org)
                raise RuntimeError("later group boom")
            return real(org)
        return boom

    for n, i in eco.islands.items():
        i.pop._register = make(n)
    with pytest.raises(RuntimeError, match="later group boom"):
        eco._migrate()
    for n, i in eco.islands.items():
        i.pop._register = originals[n]
    assert eco.total_organisms() == total
    all_ids = [o.id for isl in eco.islands.values() for o in isl.pop.organisms]
    assert len(all_ids) == len(set(all_ids))
    for ev in eco.migration_log:
        dest_ids = {o.id for o in eco.islands[ev.target_pop].pop.organisms}
        for mid in ev.migrant_ids:
            assert mid in dest_ids


def test_unexpected_exception_during_active_group_conserves(tmp_path):
    """Unexpected exception while a group is in-flight must not strand organisms.

    The active group stays recoverable until processing completes; outer recovery
    returns remaining in-flight organisms to their sources.
    """
    eco = _build_eco(tmp_path, names=("alpha", "beta", "gamma"), pop_size=16, migration_rate=0.25)
    for isl in eco.islands.values():
        isl.step()
    eco.generation = 1
    total = eco.total_organisms()
    originals = {n: i.pop._register for n, i in eco.islands.items()}
    count = {"n": 0}

    def make(name):
        real = originals[name]

        def boom(org):
            count["n"] += 1
            # Succeed a couple transfers then raise an unexpected non-registration error path
            # by corrupting migration_log append via a side channel on the 2nd accept.
            if count["n"] == 2:
                raise RuntimeError("unexpected mid-group failure")
            return real(org)

        return boom

    for n, i in eco.islands.items():
        i.pop._register = make(n)
    with pytest.raises(RuntimeError, match="unexpected mid-group failure"):
        eco._migrate()
    for n, i in eco.islands.items():
        i.pop._register = originals[n]
    # Exact conservation: every organism accounted for once.
    assert eco.total_organisms() == total
    all_ids = [o.id for isl in eco.islands.values() for o in isl.pop.organisms]
    assert len(all_ids) == len(set(all_ids))
    for isl in eco.islands.values():
        assert isl.pop._id_set == {o.id for o in isl.pop.organisms}
    # Successfully completed transfers remain on destinations with log entries.
    for ev in eco.migration_log:
        dest_ids = {o.id for o in eco.islands[ev.target_pop].pop.organisms}
        for mid in ev.migrant_ids:
            assert mid in dest_ids


def test_register_and_force_insert_both_fail_reports_unrecovered(tmp_path):
    eco = _build_eco(tmp_path, pop_size=10)
    src = eco.islands["alpha"]
    migrants = src.export_migrants(1)
    m = migrants[0]
    assert m.id not in src.pop._id_set

    def always_fail(org):
        raise RuntimeError("register blocked")

    def blocking_setattr(obj, name, value):
        if name == "organisms":
            raise RuntimeError("force insert blocked")
        object.__setattr__(obj, name, value)

    with patch.object(src.pop, "_register", side_effect=always_fail):
        with patch.object(type(src.pop), "__setattr__", blocking_setattr):
            notes = eco._return_migrants_to_source(src, [m])
    assert any("UNRECOVERED" in n for n in notes), notes
    assert any(u["migrant_id"] == m.id for u in eco._unrecovered_migrants)
    assert eco._unrecovered_migrants[0]["organism"] is m


def test_absent_vs_none_attrs_exact(tmp_path):
    cfg = GenesisConfig(population_size=6, eval_episodes=1, eval_horizon=2, seed=1)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    if hasattr(pop, "_checkpoint_history"):
        delattr(pop, "_checkpoint_history")
    if hasattr(pop, "_torch_rng_state"):
        delattr(pop, "_torch_rng_state")
    assert not hasattr(pop, "_checkpoint_history")
    assert not hasattr(pop, "_torch_rng_state")

    store = CheckpointStore(tmp_path)
    path = store.save("a", pop.generation, pop.organisms, pop.innov, cfg,
                      retention="full", rng_bundle=capture_rng_bundle(population=pop))
    data = dict(store.load(path))
    data["rng_bundle"] = dict(data["rng_bundle"])
    data["rng_bundle"]["torch_cpu"] = [1, 2, 3]
    with pytest.raises(CheckpointRestoreError):
        store.restore_into_population(data, pop)
    # Absent attributes must remain absent (not reintroduced as None).
    assert not hasattr(pop, "_checkpoint_history")
    assert not hasattr(pop, "_torch_rng_state")


def test_component_config_absent_restored_absent(tmp_path):
    """Component config that was absent must be absent again after failed restore."""
    cfg = GenesisConfig(population_size=6, eval_episodes=1, eval_horizon=2, seed=11)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    # Simulate a component that never had a config attribute.
    if hasattr(pop.breeding, "config"):
        delattr(pop.breeding, "config")
    assert not hasattr(pop.breeding, "config")

    store = CheckpointStore(tmp_path)
    path = store.save("cfg_abs", pop.generation, pop.organisms, pop.innov, cfg,
                      retention="full", rng_bundle=capture_rng_bundle(population=pop))
    data = dict(store.load(path))
    data["rng_bundle"] = dict(data["rng_bundle"])
    data["rng_bundle"]["torch_cpu"] = [1, 2, 3]
    with pytest.raises(CheckpointRestoreError):
        store.restore_into_population(data, pop)
    assert not hasattr(pop.breeding, "config")


def test_distinct_and_none_component_rng_refs(tmp_path):
    cfg = GenesisConfig(population_size=6, eval_episodes=1, eval_horizon=2, seed=2)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    distinct = random.Random(42)
    distinct.setstate(pop.rng.getstate())
    pop.selection.rng = distinct
    pop.breeding.rng = None
    before_sel = id(pop.selection.rng)
    assert pop.breeding.rng is None

    store = CheckpointStore(tmp_path)
    path = store.save("b", pop.generation, pop.organisms, pop.innov, cfg,
                      retention="full", rng_bundle=capture_rng_bundle(population=pop))
    data = dict(store.load(path))
    data["rng_bundle"] = dict(data["rng_bundle"])
    data["rng_bundle"]["torch_cpu"] = [1, 2, 3]
    with pytest.raises(CheckpointRestoreError):
        store.restore_into_population(data, pop)
    assert pop.selection.rng is distinct
    assert id(pop.selection.rng) == before_sel
    assert pop.breeding.rng is None


def test_python_global_rng_rollback_identity(tmp_path):
    cfg = GenesisConfig(population_size=6, eval_episodes=1, eval_horizon=2, seed=3)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    random.seed(777)
    before = random.getstate()
    store = CheckpointStore(tmp_path)
    path = store.save("c", pop.generation, pop.organisms, pop.innov, cfg,
                      retention="full", rng_bundle=capture_rng_bundle(population=pop))
    data = dict(store.load(path))
    data["rng_bundle"] = dict(data["rng_bundle"])
    data["rng_bundle"]["torch_cpu"] = [1, 2, 3]
    with pytest.raises(CheckpointRestoreError):
        store.restore_into_population(data, pop)
    assert random.getstate() == before


def test_torch_cpu_rng_rollback_identity(tmp_path):
    cfg = GenesisConfig(population_size=6, eval_episodes=1, eval_horizon=2, seed=4)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    torch.manual_seed(888)
    before = torch.get_rng_state().clone()
    store = CheckpointStore(tmp_path)
    path = store.save("d", pop.generation, pop.organisms, pop.innov, cfg,
                      retention="full", rng_bundle=capture_rng_bundle(population=pop))
    data = dict(store.load(path))
    data["rng_bundle"] = dict(data["rng_bundle"])
    data["rng_bundle"]["torch_cpu"] = [1, 2, 3]
    with pytest.raises(CheckpointRestoreError):
        store.restore_into_population(data, pop)
    assert torch.equal(torch.get_rng_state(), before)


def test_population_rng_component_ref_rollback():
    cfg = GenesisConfig(population_size=6, eval_episodes=1, eval_horizon=2, seed=5)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    distinct = random.Random(1)
    pop.selection.rng = distinct
    before_state = pop.rng.getstate()
    before_sel = pop.selection.rng
    bad = {"scope": "population", "population_rng": [3, "not-a-tuple", None]}
    with pytest.raises(CheckpointRestoreError):
        restore_population_rng(bad, pop)
    assert pop.rng.getstate() == before_state
    assert pop.selection.rng is before_sel


def test_combined_bundle_multi_failure_reports():
    bad = {
        "scope": "combined",
        "python_random": list(range(10)),
        "python_random_version": 3,
        "python_random_gauss": None,
        "torch_cpu": [1, 2, 3],
        "population_rng": [3, list(range(10)), None],
    }
    cfg = GenesisConfig(population_size=4, eval_episodes=1, eval_horizon=2, seed=6)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    before_py = random.getstate()
    before_t = torch.get_rng_state().clone()
    before_pop = pop.rng.getstate()
    with pytest.raises(CheckpointRestoreError) as ei:
        restore_rng_bundle(bad, population=pop)
    msg = str(ei.value).lower()
    assert "failed" in msg or "rollback" in msg
    try:
        assert random.getstate() == before_py
        assert torch.equal(torch.get_rng_state(), before_t)
        assert pop.rng.getstate() == before_pop
    except AssertionError:
        assert "rollback" in msg


def test_successful_restore_deterministic_continuation(tmp_path):
    cfg2 = GenesisConfig(population_size=10, eval_episodes=1, eval_horizon=2, seed=21)
    cfg2.use_vectorized_eval = False
    pop = Population(cfg2)
    pop.initialize()
    pop.step()
    store = CheckpointStore(tmp_path / "ok")
    path = store.save("y", pop.generation, pop.organisms, pop.innov, cfg2,
                      retention="full", rng_bundle=capture_rng_bundle(population=pop))
    data = store.load(path)
    ids_before = [o.id for o in pop.organisms]
    store.restore_into_population(data, pop)
    assert [o.id for o in pop.organisms] == ids_before
    pop.step()
    assert len(pop.organisms) == 10
