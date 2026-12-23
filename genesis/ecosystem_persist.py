"""Ecosystem full-state checkpoint/resume."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from .config import GenesisConfig
from .genome import InnovationTracker
from .organism import Organism
from .checkpoint import CheckpointRestoreError, restore_rng_bundle

if TYPE_CHECKING:
    from .ecosystem import Ecosystem


def save_ecosystem(eco: "Ecosystem", notes: str = "") -> Path:
    root = Path(eco.eco_config.checkpoint_dir) / eco.eco_config.experiment_id
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "ecosystem",
        "version": 2,
        "experiment_id": eco.eco_config.experiment_id,
        "generation": eco.generation,
        "branch_id": eco._branch_id,
        "eco_config": eco.eco_config.to_dict(),
        "shared_innovation": eco.shared_innov.state_dict(),
        "migration_log": [m.to_dict() for m in eco.migration_log],
        "history": list(eco.history[-20:]),
        "islands": {name: island.to_state_dict() for name, island in eco.islands.items()},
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
    if data.get("version", 0) > 2:
        raise CheckpointRestoreError(f"unsupported ecosystem checkpoint version: {data.get('version')}")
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
    for name, istate in data["islands"].items():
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
        if istate.get("rng_bundle"):
            restore_rng_bundle(istate["rng_bundle"], population=island.pop)
        eco.islands[name] = island
    return eco
