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
