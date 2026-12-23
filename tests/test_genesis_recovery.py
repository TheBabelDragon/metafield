"""Additional migration recovery and restore RNG-reference regressions."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch
import random

import pytest
import torch

from genesis import (
    GenesisConfig, Population, Ecosystem, EcosystemConfig, EnvironmentRegime,
    CheckpointStore,
)
from genesis.checkpoint import CheckpointRestoreError, capture_rng_bundle


def _build_eco(tmp_path, names=("alpha", "beta", "gamma"), pop_size=14, seed=70, migration_rate=0.25):
    eco = Ecosystem(EcosystemConfig(
        experiment_id="recov",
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


def _full_eco_state(eco):
    islands = {}
    for name in sorted(eco.islands.keys()):
        isl = eco.islands[name]
        orgs = sorted(isl.pop.organisms, key=lambda o: o.id)
        islands[name] = {
            "ids": [o.id for o in orgs],
            "hashes": [o.genome.structural_hash() for o in orgs],
            "fitness": [None if o.fitness is None else round(o.adjusted_fitness, 10) for o in orgs],
            "parents": [list(o.parent_ids) for o in orgs],
            "gens": [o.generation for o in orgs],
            "pop_rng": isl.pop.rng.getstate(),
            "id_set": set(isl.pop._id_set),
        }
    py = random.getstate()
    return {
        "generation": eco.generation,
        "innov": eco.shared_innov._next,
        "migration": [m.to_dict() for m in eco.migration_log],
        "islands": islands,
        "python_rng": py,
        "torch_cpu": torch.get_rng_state().tolist(),
        "total": eco.total_organisms(),
    }


def test_partial_multi_transfer_then_failure_preserves_committed(tmp_path):
    eco = _build_eco(tmp_path, names=("alpha", "beta"), pop_size=20, migration_rate=0.3)
    for isl in eco.islands.values():
        isl.step()
    eco.generation = 1
    total = eco.total_organisms()

    real = eco.islands["beta"].pop._register
    n = {"c": 0}

    def boom(org):
        n["c"] += 1
        if n["c"] > 2:
            real(org)
            raise RuntimeError("fail after two commits")
        return real(org)

    originals = {name: isl.pop._register for name, isl in eco.islands.items()}
    eco.islands["beta"].pop._register = boom

    with pytest.raises(RuntimeError, match="fail after two commits"):
        eco._migrate()

    for name, isl in eco.islands.items():
        isl.pop._register = originals[name]

    assert eco.total_organisms() == total
    all_ids = [o.id for isl in eco.islands.values() for o in isl.pop.organisms]
    assert len(all_ids) == len(set(all_ids))
    for isl in eco.islands.values():
        assert isl.pop._id_set == {o.id for o in isl.pop.organisms}

    for ev in eco.migration_log:
        dest = eco.islands[ev.target_pop]
        dest_ids = {o.id for o in dest.pop.organisms}
        for mid in ev.migrant_ids:
            assert mid in dest_ids


def test_source_recovery_surfaces_force_insert(tmp_path):
    eco = _build_eco(tmp_path, names=("alpha", "beta"), pop_size=12, migration_rate=0.3)
    for isl in eco.islands.values():
        isl.step()
    eco.generation = 1
    total = eco.total_organisms()

    src = eco.islands["alpha"]
    tgt = eco.islands["beta"]
    migrants = src.export_migrants(2)
    assert len(migrants) >= 1
    assert all(m.id not in src.pop._id_set for m in migrants)

    real_tgt = tgt.pop._register

    def dest_boom(org):
        real_tgt(org)
        raise RuntimeError("dest boom")

    def src_boom(org):
        raise RuntimeError("src register blocked")

    with patch.object(tgt.pop, "_register", side_effect=dest_boom):
        with patch.object(src.pop, "_register", side_effect=src_boom):
            notes = eco._return_migrants_to_source(src, migrants)
            assert notes
            assert all(m.id in src.pop._id_set for m in migrants)

    migrants2 = src.export_migrants(1)
    with patch.object(tgt.pop, "_register", side_effect=dest_boom):
        notes2 = eco._return_migrants_to_source(src, migrants2)
    assert eco.total_organisms() == total
    all_ids = [o.id for isl in eco.islands.values() for o in isl.pop.organisms]
    assert len(all_ids) == len(set(all_ids))


def test_restore_preserves_distinct_component_rng_refs(tmp_path):
    cfg = GenesisConfig(population_size=8, eval_episodes=1, eval_horizon=2, seed=3)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()

    distinct = random.Random(999)
    distinct.setstate(pop.rng.getstate())
    pop.selection.rng = distinct
    before_sel_id = id(pop.selection.rng)
    before_breed_id = id(pop.breeding.rng)

    store = CheckpointStore(tmp_path)
    path = store.save(
        "rngref", pop.generation, pop.organisms, pop.innov, cfg,
        retention="full", rng_bundle=capture_rng_bundle(population=pop),
    )
    data = store.load(path)
    data = dict(data)
    data["rng_bundle"] = dict(data["rng_bundle"])
    data["rng_bundle"]["torch_cpu"] = [1, 2, 3]

    with pytest.raises(CheckpointRestoreError):
        store.restore_into_population(data, pop)

    assert id(pop.selection.rng) == before_sel_id
    assert id(pop.breeding.rng) == before_breed_id
    assert pop.selection.rng is distinct


def test_migration_fail_checkpoint_reload_full_state(tmp_path):
    eco = _build_eco(tmp_path / "mfc", names=("alpha", "beta"), pop_size=12, seed=80, migration_rate=0.2)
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
                raise RuntimeError("post-mutate")
            return real(org)
        return boom

    for n, i in eco.islands.items():
        i.pop._register = make_boom(n)

    with pytest.raises(RuntimeError, match="post-mutate"):
        eco._migrate()

    for n, i in eco.islands.items():
        i.pop._register = originals[n]

    assert eco.total_organisms() == total
    pre = _full_eco_state(eco)
    path = eco.save_ecosystem()
    restored = Ecosystem.load_ecosystem(path)
    post = _full_eco_state(restored)
    assert post["total"] == pre["total"]
    assert post["innov"] == pre["innov"]
    assert post["migration"] == pre["migration"]
    for name in pre["islands"]:
        assert post["islands"][name]["ids"] == pre["islands"][name]["ids"]
        assert post["islands"][name]["hashes"] == pre["islands"][name]["hashes"]
        assert post["islands"][name]["parents"] == pre["islands"][name]["parents"]
        assert post["islands"][name]["gens"] == pre["islands"][name]["gens"]
        assert post["islands"][name]["pop_rng"] == pre["islands"][name]["pop_rng"]

    restored.run(2)
    assert restored.total_organisms() == total
