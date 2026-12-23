"""Regression: destination mutate-then-raise must not duplicate or lose organisms."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from genesis import (
    GenesisConfig, Population, Ecosystem, EcosystemConfig, EnvironmentRegime,
)


def _build_eco(tmp_path, names=("alpha", "beta"), pop_size=12, seed=20, migration_rate=0.2):
    eco = Ecosystem(EcosystemConfig(
        experiment_id="mig_mut",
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


def test_migration_dest_mutate_then_raise_no_duplicate_or_loss(tmp_path):
    eco = _build_eco(tmp_path, pop_size=16, migration_rate=0.25)
    for isl in eco.islands.values():
        isl.step()
    eco.generation = 1
    total = eco.total_organisms()
    src, tgt = eco.islands["alpha"], eco.islands["beta"]
    migrants = src.export_migrants(3)
    mid_ids = [m.id for m in migrants]
    real = tgt.pop._register
    n = {"c": 0}

    def mutate_then_raise(org):
        n["c"] += 1
        if n["c"] == 1:
            real(org)
            raise RuntimeError("post-mutation failure on dest")
        return real(org)

    in_flight = list(migrants)
    accepted_ids = []
    hard_error = None
    while in_flight:
        m = in_flight[0]
        if m.id in tgt.pop._id_set:
            in_flight.pop(0)
            if m.id not in src.pop._id_set:
                src.pop._register(m)
            continue
        try:
            with patch.object(tgt.pop, "_register", side_effect=mutate_then_raise):
                tgt.pop._register(m)
        except Exception as exc:
            if m.id in tgt.pop._id_set or any(o.id == m.id for o in tgt.pop.organisms):
                tgt.pop.organisms = [o for o in tgt.pop.organisms if o.id != m.id]
                tgt.pop._id_set.discard(m.id)
            hard_error = exc
            break
        in_flight.pop(0)
        accepted_ids.append(m.id)

    for m in in_flight:
        if m.id not in src.pop._id_set:
            src.pop._register(m)

    assert hard_error is not None
    assert accepted_ids == []
    src_ids = {o.id for o in src.pop.organisms}
    dest_ids = {o.id for o in tgt.pop.organisms}
    assert src_ids.isdisjoint(dest_ids)
    for mid in mid_ids:
        assert mid in src_ids
        assert mid not in dest_ids
    assert eco.total_organisms() == total
    all_ids = [o.id for isl in eco.islands.values() for o in isl.pop.organisms]
    assert len(all_ids) == len(set(all_ids))


def test_migrate_method_mutate_then_raise_recovers(tmp_path):
    eco = _build_eco(tmp_path, pop_size=18, migration_rate=0.3)
    for isl in eco.islands.values():
        isl.step()
    eco.generation = 1
    total = eco.total_organisms()
    originals = {name: isl.pop._register for name, isl in eco.islands.items()}
    fired = {"n": 0}

    def make_boom(name):
        real = originals[name]
        def boom(org):
            fired["n"] += 1
            if fired["n"] == 1:
                real(org)
                raise RuntimeError(f"post-mutate boom on {name}")
            return real(org)
        return boom

    for name, isl in eco.islands.items():
        isl.pop._register = make_boom(name)

    with pytest.raises(RuntimeError, match="post-mutate boom"):
        eco._migrate()

    for name, isl in eco.islands.items():
        isl.pop._register = originals[name]

    assert eco.total_organisms() == total
    all_ids = [o.id for isl in eco.islands.values() for o in isl.pop.organisms]
    assert len(all_ids) == len(set(all_ids))
    for isl in eco.islands.values():
        assert isl.pop._id_set == {o.id for o in isl.pop.organisms}


def test_register_atomic_on_duplicate():
    cfg = GenesisConfig(population_size=6, eval_episodes=1, eval_horizon=2, seed=1)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    org = pop.organisms[0]
    before_ids = set(pop._id_set)
    before_n = len(pop.organisms)
    with pytest.raises(ValueError, match="Duplicate"):
        pop._register(org.clone(new_id=False))
    assert set(pop._id_set) == before_ids
    assert len(pop.organisms) == before_n


def test_migration_checkpoint_failure_reload_continuation(tmp_path):
    eco = _build_eco(tmp_path / "mcf", pop_size=12, seed=60, migration_rate=0.2)
    for isl in eco.islands.values():
        isl.step()
    eco.generation = 1
    total = eco.total_organisms()
    originals = {name: isl.pop._register for name, isl in eco.islands.items()}
    failed = {"done": False}

    def make_boom(name):
        real = originals[name]
        def boom(org):
            if not failed["done"]:
                failed["done"] = True
                real(org)
                raise RuntimeError("mig fail after mutate")
            return real(org)
        return boom

    for name, isl in eco.islands.items():
        isl.pop._register = make_boom(name)

    with pytest.raises(RuntimeError, match="mig fail"):
        eco._migrate()

    for name, isl in eco.islands.items():
        isl.pop._register = originals[name]

    assert eco.total_organisms() == total
    path = eco.save_ecosystem(notes="after_failed_mig")
    restored = Ecosystem.load_ecosystem(path)
    assert restored.total_organisms() == total
    all_ids = [o.id for isl in restored.islands.values() for o in isl.pop.organisms]
    assert len(all_ids) == len(set(all_ids))
    restored.run(2)
    assert restored.total_organisms() == total
