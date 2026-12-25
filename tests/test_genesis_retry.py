"""Retry/reconciliation of unrecovered migrants; config attr presence."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from genesis import (
    GenesisConfig, Population, Ecosystem, EcosystemConfig, EnvironmentRegime,
    CheckpointStore,
)
from genesis.checkpoint import CheckpointRestoreError, capture_rng_bundle


def _build_eco(tmp_path, names=("alpha", "beta"), pop_size=12, seed=110, migration_rate=0.25):
    eco = Ecosystem(EcosystemConfig(
        experiment_id="retry",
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


def test_retry_unrecovered_migrants_succeeds(tmp_path):
    eco = _build_eco(tmp_path)
    src = eco.islands["alpha"]
    migrants = src.export_migrants(1)
    m = migrants[0]
    total_after_export = eco.total_organisms()

    def always_fail(org):
        raise RuntimeError("blocked")

    def blocking_setattr(obj, name, value):
        if name == "organisms":
            raise RuntimeError("force blocked")
        object.__setattr__(obj, name, value)

    with patch.object(src.pop, "_register", side_effect=always_fail):
        with patch.object(type(src.pop), "__setattr__", blocking_setattr):
            notes = eco._return_migrants_to_source(src, [m], destination="beta")
    assert any("UNRECOVERED" in n for n in notes)
    assert len(eco._unrecovered_migrants) == 1
    entry = eco._unrecovered_migrants[0]
    assert entry["source"] == "alpha"
    assert entry["destination"] == "beta"
    assert entry["organism"] is m
    assert entry["generation"] == eco.generation

    notes2 = eco.retry_unrecovered_migrants()
    assert eco._unrecovered_migrants == []
    assert m.id in src.pop._id_set
    assert eco.total_organisms() == total_after_export + 1


def test_partial_transfer_then_fail_conserves(tmp_path):
    eco = _build_eco(tmp_path, pop_size=20, migration_rate=0.3)
    for isl in eco.islands.values():
        isl.step()
    eco.generation = 1
    total = eco.total_organisms()
    originals = {n: i.pop._register for n, i in eco.islands.items()}
    n = {"c": 0}

    def make(name):
        real = originals[name]
        def boom(org):
            n["c"] += 1
            if n["c"] > 2:
                real(org)
                raise RuntimeError("partial then fail")
            return real(org)
        return boom

    for name, isl in eco.islands.items():
        isl.pop._register = make(name)
    with pytest.raises(RuntimeError, match="partial then fail"):
        eco._migrate()
    for name, isl in eco.islands.items():
        isl.pop._register = originals[name]
    assert eco.total_organisms() == total
    all_ids = [o.id for isl in eco.islands.values() for o in isl.pop.organisms]
    assert len(all_ids) == len(set(all_ids))
    for ev in eco.migration_log:
        dest_ids = {o.id for o in eco.islands[ev.target_pop].pop.organisms}
        for mid in ev.migrant_ids:
            assert mid in dest_ids


def test_config_attr_presence_on_rollback(tmp_path):
    cfg = GenesisConfig(population_size=6, eval_episodes=1, eval_horizon=2, seed=9)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    assert hasattr(pop.breeding, "config")
    before_cfg = pop.breeding.config

    store = CheckpointStore(tmp_path)
    path = store.save("cfg", pop.generation, pop.organisms, pop.innov, cfg,
                      retention="full", rng_bundle=capture_rng_bundle(population=pop))
    data = dict(store.load(path))
    data["rng_bundle"] = dict(data["rng_bundle"])
    data["rng_bundle"]["torch_cpu"] = [1, 2, 3]
    with pytest.raises(CheckpointRestoreError):
        store.restore_into_population(data, pop)
    assert pop.breeding.config is before_cfg
