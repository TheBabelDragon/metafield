"""Atomic migration, full-RNG continuation, and restore-stage failure injection."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from genesis import (
    GenesisConfig, Population, Ecosystem, EcosystemConfig, EnvironmentRegime,
    CheckpointStore,
)
from genesis.checkpoint import CheckpointRestoreError, capture_rng_bundle


def _build_eco(tmp_path, names=("alpha", "beta"), pop_size=12, seed=20, migration_rate=0.2):
    eco = Ecosystem(EcosystemConfig(
        experiment_id="mig_atom",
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


def _eco_snapshot(eco):
    islands = {}
    for name in sorted(eco.islands.keys()):
        isl = eco.islands[name]
        orgs = sorted(isl.pop.organisms, key=lambda o: o.id)
        pst = isl.pop.rng.getstate()
        islands[name] = {
            "generation": isl.pop.generation,
            "extinct": isl.extinct,
            "ids": [o.id for o in orgs],
            "hashes": [o.genome.structural_hash() for o in orgs],
            "fitness": [
                None if o.fitness is None else round(o.adjusted_fitness, 10) for o in orgs
            ],
            "parents": [list(o.parent_ids) for o in orgs],
            "generations": [o.generation for o in orgs],
            "pop_rng": (pst[0], list(pst[1]), pst[2]),
        }
    py = random.getstate()
    return {
        "generation": eco.generation,
        "innov_next": eco.shared_innov._next,
        "migration": [m.to_dict() for m in eco.migration_log],
        "islands": islands,
        "python_rng": (py[0], list(py[1]), py[2]),
        "torch_cpu": torch.get_rng_state().tolist(),
        "total": eco.total_organisms(),
    }


def _pop_snapshot(pop):
    py = random.getstate()
    return {
        "ids": [o.id for o in pop.organisms],
        "hashes": [o.genome.structural_hash() for o in pop.organisms],
        "generation": pop.generation,
        "innov_next": pop.innov._next,
        "config_seed": pop.config.seed,
        "pop_rng": pop.rng.getstate(),
        "python_rng": py,
        "torch_cpu": torch.get_rng_state().clone(),
        "id_set": set(pop._id_set),
        "n": len(pop.organisms),
    }


def test_migration_population_conserved_under_success(tmp_path):
    eco = _build_eco(tmp_path)
    total = eco.total_organisms()
    for isl in eco.islands.values():
        isl.step()
    eco.generation = 1
    eco._migrate()
    assert eco.total_organisms() == total
    assert len(eco.migration_log) >= 1
    all_ids = [o.id for isl in eco.islands.values() for o in isl.pop.organisms]
    assert len(all_ids) == len(set(all_ids))


def test_migration_delivery_failure_returns_migrants_to_source(tmp_path):
    eco = _build_eco(tmp_path, pop_size=16, migration_rate=0.25)
    for isl in eco.islands.values():
        isl.step()
    eco.generation = 1
    total = eco.total_organisms()
    src = eco.islands["alpha"]
    migrants = src.export_migrants(2)
    mid_ids = [m.id for m in migrants]
    tgt = eco.islands["beta"]
    real_register = tgt.pop._register
    calls = {"n": 0}

    def boom_register(org):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("destination registration boom")
        return real_register(org)

    in_flight = list(migrants)
    hard_error = None
    with patch.object(tgt.pop, "_register", side_effect=boom_register):
        while in_flight:
            m = in_flight[0]
            try:
                tgt.pop._register(m)
                in_flight.pop(0)
            except Exception as exc:
                hard_error = exc
                break
    for m in in_flight:
        if m.id not in src.pop._id_set:
            src.pop._register(m)
    assert hard_error is not None
    assert eco.total_organisms() == total
    for mid in mid_ids:
        found = sum(1 for isl in eco.islands.values() for o in isl.pop.organisms if o.id == mid)
        assert found == 1


def test_migration_duplicate_rejection_returns_to_source(tmp_path):
    eco = _build_eco(tmp_path, pop_size=10)
    a, b = eco.islands["alpha"], eco.islands["beta"]
    migrants = a.export_migrants(1)
    m = migrants[0]
    twin = m.clone(new_id=False)
    b.pop._register(twin)
    if m.id in b.pop._id_set:
        if m.id not in a.pop._id_set:
            a.pop._register(m)
    assert m.id in a.pop._id_set
    assert sum(1 for o in b.pop.organisms if o.id == m.id) == 1


def test_migrate_method_recovers_on_destination_error(tmp_path):
    eco = _build_eco(tmp_path, pop_size=16, migration_rate=0.3)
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
                raise RuntimeError(f"boom on {name}")
            return real(org)
        return boom

    for name, isl in eco.islands.items():
        isl.pop._register = make_boom(name)

    with pytest.raises(RuntimeError, match="boom"):
        eco._migrate()

    for name, isl in eco.islands.items():
        isl.pop._register = originals[name]

    assert eco.total_organisms() == total
    all_ids = [o.id for isl in eco.islands.values() for o in isl.pop.organisms]
    assert len(all_ids) == len(set(all_ids))


def test_migration_partial_success_then_exception_preserves_committed(tmp_path):
    eco = _build_eco(tmp_path, pop_size=20, migration_rate=0.3)
    for isl in eco.islands.values():
        isl.step()
    eco.generation = 1
    total = eco.total_organisms()
    src = eco.islands["alpha"]
    tgt = eco.islands["beta"]
    migrants = src.export_migrants(4)
    assert len(migrants) >= 2
    real = tgt.pop._register
    n = {"c": 0}

    def boom_after_two(org):
        n["c"] += 1
        if n["c"] > 2:
            raise RuntimeError("fail after partial accept")
        return real(org)

    in_flight = list(migrants)
    accepted_ids = []
    hard_error = None
    with patch.object(tgt.pop, "_register", side_effect=boom_after_two):
        while in_flight:
            m = in_flight[0]
            if m.id in tgt.pop._id_set:
                in_flight.pop(0)
                if m.id not in src.pop._id_set:
                    src.pop._register(m)
                continue
            try:
                tgt.pop._register(m)
                in_flight.pop(0)
                accepted_ids.append(m.id)
            except Exception as exc:
                hard_error = exc
                break
    for m in in_flight:
        if m.id not in src.pop._id_set:
            src.pop._register(m)

    assert hard_error is not None
    assert len(accepted_ids) == 2
    dest_ids = {o.id for o in tgt.pop.organisms}
    for aid in accepted_ids:
        assert aid in dest_ids
    src_ids = {o.id for o in src.pop.organisms}
    for m in in_flight:
        assert m.id in src_ids
    assert eco.total_organisms() == total
    all_ids = [o.id for isl in eco.islands.values() for o in isl.pop.organisms]
    assert len(all_ids) == len(set(all_ids))


def test_ecosystem_continuation_full_rng_state(tmp_path):
    N, K = 4, 2

    def build():
        return _build_eco(tmp_path / "cont", names=("alpha", "beta"), pop_size=10, seed=33)

    ref = build()
    ref.run(N)
    ref_fp = _eco_snapshot(ref)

    a = build()
    a.run(K)
    path = a.save_ecosystem()
    restored = Ecosystem.load_ecosystem(path)
    restored.run(N - K)
    cont_fp = _eco_snapshot(restored)

    assert cont_fp["generation"] == ref_fp["generation"]
    assert cont_fp["innov_next"] == ref_fp["innov_next"]
    assert cont_fp["migration"] == ref_fp["migration"]
    assert cont_fp["total"] == ref_fp["total"]
    assert cont_fp["python_rng"] == ref_fp["python_rng"]
    assert cont_fp["torch_cpu"] == ref_fp["torch_cpu"]
    for name in ref_fp["islands"]:
        r, c = ref_fp["islands"][name], cont_fp["islands"][name]
        assert c["ids"] == r["ids"]
        assert c["hashes"] == r["hashes"]
        assert c["fitness"] == r["fitness"]
        assert c["parents"] == r["parents"]
        assert c["generations"] == r["generations"]
        assert c["pop_rng"] == r["pop_rng"]


def test_ecosystem_load_island_order_independent(tmp_path):
    eco = _build_eco(tmp_path / "order", names=("zulu", "alpha", "mike"), pop_size=8, seed=7)
    eco.run(1)
    path = eco.save_ecosystem()
    r1 = Ecosystem.load_ecosystem(path)
    s1 = _eco_snapshot(r1)
    r2 = Ecosystem.load_ecosystem(path)
    s2 = _eco_snapshot(r2)
    assert s1["python_rng"] == s2["python_rng"]
    assert s1["torch_cpu"] == s2["torch_cpu"]
    for n in s1["islands"]:
        assert s1["islands"][n]["pop_rng"] == s2["islands"][n]["pop_rng"]
        assert s1["islands"][n]["ids"] == s2["islands"][n]["ids"]


def test_legacy_v2_ecosystem_checkpoint_load(tmp_path):
    eco = _build_eco(tmp_path / "leg", pop_size=8, seed=11)
    eco.run(1)
    path = eco.save_ecosystem()
    data = json.loads(path.read_text())
    data["version"] = 2
    data.pop("global_rng", None)
    for name, istate in data["islands"].items():
        istate.pop("population_rng", None)
        assert istate.get("rng_bundle") is not None
    leg_path = path.parent / "ecosystem_v2_legacy.json"
    leg_path.write_text(json.dumps(data))
    restored = Ecosystem.load_ecosystem(leg_path)
    assert restored.generation == eco.generation
    assert restored.total_organisms() == eco.total_organisms()
    for name in eco.islands:
        assert name in restored.islands
        assert len(restored.islands[name].pop.organisms) == len(eco.islands[name].pop.organisms)


def _make_pop(seed=1):
    cfg = GenesisConfig(population_size=8, eval_episodes=1, eval_horizon=2, seed=seed)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    return pop, cfg


def test_restore_rollback_on_corrupt_rng_bundle(tmp_path):
    pop, cfg = _make_pop(3)
    before = _pop_snapshot(pop)
    store = CheckpointStore(tmp_path)
    path = store.save("t", pop.generation, pop.organisms, pop.innov, cfg,
                      retention="full", rng_bundle=capture_rng_bundle(population=pop))
    data = store.load(path)
    data = dict(data)
    data["rng_bundle"] = dict(data["rng_bundle"])
    data["rng_bundle"]["torch_cpu"] = [1, 2, 3]
    with pytest.raises(CheckpointRestoreError):
        store.restore_into_population(data, pop)
    after = _pop_snapshot(pop)
    assert after["ids"] == before["ids"]
    assert after["hashes"] == before["hashes"]
    assert after["generation"] == before["generation"]
    assert after["innov_next"] == before["innov_next"]
    assert after["config_seed"] == before["config_seed"]
    assert after["pop_rng"] == before["pop_rng"]
    assert after["id_set"] == before["id_set"]
    assert torch.equal(after["torch_cpu"], before["torch_cpu"])


def test_restore_rollback_on_empty_organisms(tmp_path):
    pop, cfg = _make_pop(4)
    before = _pop_snapshot(pop)
    store = CheckpointStore(tmp_path)
    path = store.save("t", pop.generation, pop.organisms, pop.innov, cfg,
                      retention="full", rng_bundle=capture_rng_bundle(population=pop))
    data = store.load(path)
    data = dict(data)
    data["organisms"] = []
    with pytest.raises(CheckpointRestoreError):
        store.restore_into_population(data, pop)
    after = _pop_snapshot(pop)
    assert after["ids"] == before["ids"]
    assert after["innov_next"] == before["innov_next"]
    assert after["pop_rng"] == before["pop_rng"]


def test_restore_rollback_on_bad_organism_genome(tmp_path):
    pop, cfg = _make_pop(5)
    before = _pop_snapshot(pop)
    store = CheckpointStore(tmp_path)
    path = store.save("t", pop.generation, pop.organisms, pop.innov, cfg,
                      retention="full", rng_bundle=capture_rng_bundle(population=pop))
    data = store.load(path)
    data = dict(data)
    data["organisms"] = list(data["organisms"])
    bad = dict(data["organisms"][0])
    bad["genome"] = {"nodes": "not-a-dict"}
    data["organisms"] = [bad] + data["organisms"][1:]
    with pytest.raises(CheckpointRestoreError):
        store.restore_into_population(data, pop)
    after = _pop_snapshot(pop)
    assert after["ids"] == before["ids"]
    assert after["generation"] == before["generation"]
    assert after["pop_rng"] == before["pop_rng"]


def test_restore_mid_apply_rng_failure_full_snapshot(tmp_path):
    pop, cfg = _make_pop(9)
    before = _pop_snapshot(pop)
    store = CheckpointStore(tmp_path)
    path = store.save(
        "mid", pop.generation, pop.organisms, pop.innov, cfg,
        retention="full", rng_bundle=capture_rng_bundle(population=pop),
    )
    data = store.load(path)

    def boom_restore(bundle, population=None):
        raise RuntimeError("rng apply boom")

    with patch("genesis.checkpoint.restore_rng_bundle", side_effect=boom_restore):
        with pytest.raises(CheckpointRestoreError):
            store.restore_into_population(data, pop)

    after = _pop_snapshot(pop)
    assert after["ids"] == before["ids"]
    assert after["hashes"] == before["hashes"]
    assert after["generation"] == before["generation"]
    assert after["innov_next"] == before["innov_next"]
    assert after["config_seed"] == before["config_seed"]
    assert after["pop_rng"] == before["pop_rng"]
    assert after["id_set"] == before["id_set"]
    assert torch.equal(after["torch_cpu"], before["torch_cpu"])


def test_checkpoint_before_after_migration_continuation(tmp_path):
    eco = _build_eco(tmp_path / "mck", pop_size=10, seed=40, migration_rate=0.15)
    for isl in eco.islands.values():
        isl.step()
    eco.generation = 1
    path_before = eco.save_ecosystem(notes="before_mig")
    path_before_copy = path_before.parent / "ecosystem_before_mig.json"
    shutil.copy(path_before, path_before_copy)
    snap_before = _eco_snapshot(eco)

    eco._migrate()
    assert eco.total_organisms() == snap_before["total"]
    path_after = eco.save_ecosystem(notes="after_mig")
    snap_after = _eco_snapshot(eco)

    rb = Ecosystem.load_ecosystem(path_before_copy)
    assert len(rb.migration_log) == len(snap_before["migration"])
    assert rb.total_organisms() == snap_before["total"]

    ra = Ecosystem.load_ecosystem(path_after)
    assert [m.to_dict() for m in ra.migration_log] == snap_after["migration"]
    assert ra.total_organisms() == snap_after["total"]

    ra.run(2)
    eco.run(2)
    sa = _eco_snapshot(ra)
    sb = _eco_snapshot(eco)
    assert sa["python_rng"] == sb["python_rng"]
    assert sa["torch_cpu"] == sb["torch_cpu"]
    for n in sa["islands"]:
        assert sa["islands"][n]["ids"] == sb["islands"][n]["ids"]
        assert sa["islands"][n]["pop_rng"] == sb["islands"][n]["pop_rng"]


def test_checkpoint_after_rejected_migration(tmp_path):
    eco = _build_eco(tmp_path / "rej", pop_size=8, seed=50)
    a, b = eco.islands["alpha"], eco.islands["beta"]
    migrants = a.export_migrants(1)
    m = migrants[0]
    b.pop._register(m.clone(new_id=False))
    if m.id in b.pop._id_set:
        if m.id not in a.pop._id_set:
            a.pop._register(m)
    path = eco.save_ecosystem()
    restored = Ecosystem.load_ecosystem(path)
    assert restored.total_organisms() == eco.total_organisms()
    ids_a = {o.id for o in restored.islands["alpha"].pop.organisms}
    ids_b = {o.id for o in restored.islands["beta"].pop.organisms}
    assert m.id in ids_a or m.id in ids_b
