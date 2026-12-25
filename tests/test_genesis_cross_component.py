"""Cross-component regression: ghost registration and observatory checkpoint."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch
import uuid

import pytest

from genesis import (
    GenesisConfig, Population, Ecosystem, EcosystemConfig, EnvironmentRegime,
)
from genesis.organism import Organism


def _tiny_pop(seed=1):
    cfg = GenesisConfig(population_size=4, eval_episodes=1, eval_horizon=2, seed=seed)
    cfg.use_vectorized_eval = False
    pop = Population(cfg)
    pop.initialize()
    return pop


def test_register_rollback_on_organisms_assign_failure_no_ghost():
    """If organisms assignment fails after staging, no ghost id remains."""
    pop = _tiny_pop()
    before_ids = set(pop._id_set)
    before_orgs = list(pop.organisms)
    donor = pop.organisms[0]
    orphan = donor.clone(new_id=False)
    orphan.id = str(uuid.uuid4())

    def flaky_register(self, org):
        if org.id in self._id_set:
            raise ValueError(f"Duplicate organism id: {org.id}")
        prev_ids = self._id_set
        prev_orgs = self.organisms
        new_ids = set(prev_ids)
        new_ids.add(org.id)
        new_orgs = list(prev_orgs)
        new_orgs.append(org)
        self.organisms = new_orgs
        # Simulate failure on second commit step
        self.organisms = prev_orgs
        self._id_set = prev_ids
        raise RuntimeError("simulated mid-commit failure")

    with patch.object(Population, "_register", flaky_register):
        with pytest.raises(RuntimeError, match="mid-commit"):
            pop._register(orphan)

    assert orphan.id not in pop._id_set
    assert not any(o.id == orphan.id for o in pop.organisms)
    assert set(pop._id_set) == before_ids
    assert [o.id for o in pop.organisms] == [o.id for o in before_orgs]


def test_register_atomic_real_path_no_ghost_on_success_and_duplicate():
    pop = _tiny_pop(seed=2)
    donor = pop.organisms[0]
    orphan = donor.clone(new_id=False)
    orphan.id = str(uuid.uuid4())
    pop._register(orphan)
    assert orphan.id in pop._id_set
    assert any(o.id == orphan.id for o in pop.organisms)
    with pytest.raises(ValueError, match="Duplicate"):
        pop._register(orphan)
    assert sum(1 for o in pop.organisms if o.id == orphan.id) == 1


def test_checkpoint_returns_paths_for_observatory(tmp_path):
    eco = Ecosystem(EcosystemConfig(
        experiment_id="obs_ck",
        checkpoint_dir=str(tmp_path / "ck"),
        checkpoint_interval=0,
        migration_rate=0.0,
        migration_interval=0,
    ))
    for i, name in enumerate(("alpha", "beta")):
        isl = eco.add_island(
            name, pop_size=6, seed=20 + i,
            regime=EnvironmentRegime(name=name, catastrophe_probability=0.0),
        )
        isl.config.eval_episodes = 1
        isl.config.eval_horizon = 2
        isl.use_vectorized = False
        isl.config.use_vectorized_eval = False
        isl.initialize()
    result = eco.checkpoint(notes="observatory")
    assert result is not None
    assert isinstance(result, dict)
    assert "ecosystem_path" in result
    assert "island_paths" in result
    assert Path(result["ecosystem_path"]).is_file()
    for name, p in result["island_paths"].items():
        assert Path(p).is_file(), name
    assert result["island_paths"]


def test_force_insert_rollback_no_ghost_on_id_set_failure(tmp_path):
    eco = Ecosystem(EcosystemConfig(
        experiment_id="fi_ghost",
        checkpoint_dir=str(tmp_path / "ck"),
        checkpoint_interval=0,
        migration_rate=0.0,
        migration_interval=0,
    ))
    isl = eco.add_island(
        "alpha", pop_size=6, seed=3,
        regime=EnvironmentRegime(name="alpha", catastrophe_probability=0.0),
    )
    isl.config.eval_episodes = 1
    isl.config.eval_horizon = 2
    isl.use_vectorized = False
    isl.config.use_vectorized_eval = False
    isl.initialize()
    src = isl
    donor = src.pop.organisms[0]
    m = donor.clone(new_id=False)
    m.id = str(uuid.uuid4())
    before_count = len(src.pop.organisms)

    def always_fail(org):
        raise RuntimeError("register blocked")

    def boom_setattr(self, name, value):
        if name == "_id_set" and any(o.id == m.id for o in getattr(self, "organisms", [])):
            raise RuntimeError("id_set boom")
        object.__setattr__(self, name, value)

    with patch.object(src.pop, "_register", side_effect=always_fail):
        with patch.object(Population, "__setattr__", boom_setattr):
            notes = eco._return_migrants_to_source(src, [m], destination="beta")

    assert any("UNRECOVERED" in n for n in notes)
    assert m.id not in {o.id for o in src.pop.organisms}
    assert m.id not in src.pop._id_set
    assert len(src.pop.organisms) == before_count
    assert set(src.pop._id_set) == {o.id for o in src.pop.organisms}
