"""Ecosystem full-state checkpoint/resume with correct RNG ownership.

Serialization version 3:
  - top-level ``global_rng``: process Python + Torch (+ CUDA) state, restored once
  - per-island ``population_rng``: only the island's Random instance
  - legacy v2 island ``rng_bundle`` (combined) is accepted for backward compatibility;
    only ``population_rng`` is applied from it so global state is not overwritten
    repeatedly while iterating islands.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from .config import GenesisConfig
from .genome import InnovationTracker
from .organism import Organism
from .checkpoint import CheckpointRestoreError
from .checkpoint_rng import (
    capture_global_rng,
    capture_population_rng,
    restore_global_rng,
    restore_population_rng,
    restore_rng_bundle,
)

if TYPE_CHECKING:
    from .ecosystem import Ecosystem

ECOSYSTEM_CHECKPOINT_VERSION = 3


def save_ecosystem(eco: "Ecosystem", notes: str = "") -> Path:
    root = Path(eco.eco_config.checkpoint_dir) / eco.eco_config.experiment_id
    root.mkdir(parents=True, exist_ok=True)
    islands = {}
    for name, island in eco.islands.items():
        st = island.to_state_dict()
        st["population_rng"] = capture_population_rng(island.pop)
        islands[name] = st
    payload = {
        "kind": "ecosystem",
        "version": ECOSYSTEM_CHECKPOINT_VERSION,
        "experiment_id": eco.eco_config.experiment_id,
        "generation": eco.generation,
        "branch_id": eco._branch_id,
        "eco_config": eco.eco_config.to_dict(),
        "shared_innovation": eco.shared_innov.state_dict(),
        "migration_log": [m.to_dict() for m in eco.migration_log],
        "history": list(eco.history[-20:]),
        "global_rng": capture_global_rng(),
        "islands": islands,
        "notes": notes,
    }
    path = root / f"ecosystem_gen_{eco.generation:06d}.json"
    path.write_text(json.dumps(payload, separators=(",", ":")))
    latest = root / "ecosystem_latest.json"
    latest.write_text(json.dumps({"generation": eco.generation, "path": str(path)}))
    return path


def load_ecosystem(path) -> "Ecosystem":
    from .ecosystem import (
        Ecosystem, EcosystemConfig, EnvironmentRegime, IslandPopulation, MigrationEvent,
    )
    path = Path(path)
    data = json.loads(path.read_text())
    if data.get("kind") != "ecosystem":
        raise CheckpointRestoreError("not an ecosystem checkpoint")
    version = int(data.get("version", 0))
    if version > ECOSYSTEM_CHECKPOINT_VERSION:
        raise CheckpointRestoreError(
            f"unsupported ecosystem checkpoint version: {version}"
        )
    required = ("eco_config", "shared_innovation", "islands", "generation")
    missing = [k for k in required if k not in data]
    if missing:
        raise CheckpointRestoreError(f"ecosystem checkpoint missing keys: {missing}")
    if not isinstance(data["islands"], dict) or not data["islands"]:
        raise CheckpointRestoreError("ecosystem checkpoint has no islands")
    for name, istate in data["islands"].items():
        for key in ("config", "organisms", "regime", "generation"):
            if key not in istate:
                raise CheckpointRestoreError(f"island {name} missing {key}")

    eco_cfg = EcosystemConfig.from_dict(data["eco_config"])
    eco = Ecosystem(eco_cfg)
    innov = InnovationTracker()
    innov.load_state_dict(data["shared_innovation"])
    eco.shared_innov = innov
    eco.generation = int(data["generation"])
    eco._branch_id = data.get("branch_id")
    eco.migration_log = [MigrationEvent.from_dict(m) for m in data.get("migration_log", [])]
    eco.history = list(data.get("history", []))

    island_names = sorted(data["islands"].keys())
    for name in island_names:
        istate = data["islands"][name]
        cfg = GenesisConfig.from_dict(istate["config"])
        regime = EnvironmentRegime.from_dict(istate["regime"])
        island = IslandPopulation(
            name=name, config=cfg, regime=regime,
            shared_innov=eco.shared_innov, device=istate.get("device", eco_cfg.device),
        )
        island.use_vectorized = bool(istate.get("use_vectorized", True))
        island.extinct = bool(istate.get("extinct", False))
        island.event_log = list(istate.get("event_log", []))
        island.pop.organisms = [Organism.from_dict(d) for d in istate["organisms"]]
        island.pop._id_set = {o.id for o in island.pop.organisms}
        island.pop.generation = int(istate["generation"])
        island.pop.innov = eco.shared_innov
        island.pop.breeding.innov = eco.shared_innov
        island.pop.config = cfg
        if istate.get("population_rng"):
            restore_population_rng(istate["population_rng"], island.pop)
        elif istate.get("rng_bundle"):
            rb = istate["rng_bundle"]
            if rb.get("population_rng") is not None:
                restore_population_rng(
                    {"scope": "population", "population_rng": rb["population_rng"]},
                    island.pop,
                )
        eco.islands[name] = island

    if data.get("global_rng"):
        restore_global_rng(data["global_rng"])
    elif version <= 2:
        for name in island_names:
            rb = data["islands"][name].get("rng_bundle")
            if rb and rb.get("python_random") is not None:
                restore_global_rng(rb)
                break

    return eco
