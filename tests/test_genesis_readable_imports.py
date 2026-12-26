"""Regression: direct import of recovered readable genesis modules."""
from __future__ import annotations


def test_checkpoint_module_direct_import():
    from genesis.checkpoint import (
        CheckpointStore,
        CheckpointRestoreError,
        capture_rng_bundle,
        restore_rng_bundle,
        validate_checkpoint_payload,
        CHECKPOINT_VERSION,
    )
    assert CheckpointStore is not None
    assert callable(capture_rng_bundle)
    assert CHECKPOINT_VERSION >= 1


def test_ecosystem_module_direct_import():
    from genesis.ecosystem import (
        Ecosystem,
        EcosystemConfig,
        EnvironmentRegime,
        IslandPopulation,
        MigrationEvent,
    )
    assert Ecosystem is not None
    assert EcosystemConfig is not None
    eco = Ecosystem(EcosystemConfig(scale="development", checkpoint_interval=0, migration_interval=0))
    assert eco.generation == 0
    assert isinstance(eco.islands, dict)
