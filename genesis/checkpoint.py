"""
Checkpoint, recovery, and resumable experiment support for Genesis.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import GenesisConfig
from .genome import InnovationTracker
from .organism import Organism


CHECKPOINT_VERSION = 1


@dataclass
class CheckpointMeta:
    version: int = CHECKPOINT_VERSION
    experiment_id: str = ""
    generation: int = 0
    timestamp: float = 0.0
    population_size: int = 0
    seed: int = 0
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "experiment_id": self.experiment_id,
            "generation": self.generation,
            "timestamp": self.timestamp,
            "population_size": self.population_size,
            "seed": self.seed,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CheckpointMeta":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class CheckpointStore:
    """
    Persist populations, innovation trackers, and experiment metadata.
    Uses compact JSON + optional genome-only retention policies.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, experiment_id: str, generation: int) -> Path:
        return self.root / experiment_id / f"gen_{generation:06d}.json"

    def save(
        self,
        experiment_id: str,
        generation: int,
        organisms: List[Organism],
        innov: InnovationTracker,
        config: GenesisConfig,
        history: Optional[List[Dict[str, Any]]] = None,
        notes: str = "",
        retention: str = "full",
    ) -> Path:
        """
        retention:
          - full: genomes + ancestry + fitness
          - genome: genomes + ids + fitness scalars
          - elite: top 10% only + summary stats
        """
        meta = CheckpointMeta(
            experiment_id=experiment_id,
            generation=generation,
            timestamp=time.time(),
            population_size=len(organisms),
            seed=config.seed,
            notes=notes,
        )
        if retention == "elite":
            ranked = sorted(organisms, key=lambda o: o.adjusted_fitness, reverse=True)
            keep = max(1, len(ranked) // 10)
            orgs = ranked[:keep]
        else:
            orgs = organisms

        payload: Dict[str, Any] = {
            "meta": meta.to_dict(),
            "config": config.to_dict(),
            "innovation": innov.state_dict(),
            "history": history or [],
            "retention": retention,
        }
        if retention == "genome":
            payload["organisms"] = [
                {
                    "id": o.id,
                    "generation": o.generation,
                    "parent_ids": list(o.parent_ids),
                    "seed": o.seed,
                    "species_id": o.species_id,
                    "adjusted_fitness": o.adjusted_fitness,
                    "genome": o.genome.to_dict(),
                    "fitness": None if o.fitness is None else o.fitness.to_dict(),
                }
                for o in orgs
            ]
        else:
            payload["organisms"] = [o.to_dict() for o in orgs]

        path = self.path_for(experiment_id, generation)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, separators=(",", ":")))
        # Latest pointer
        latest = self.root / experiment_id / "latest.json"
        latest.write_text(json.dumps({"generation": generation, "path": str(path)}))
        return path

    def load(self, path: str | Path) -> Dict[str, Any]:
        path = Path(path)
        data = json.loads(path.read_text())
        if data.get("meta", {}).get("version", 0) > CHECKPOINT_VERSION:
            raise ValueError(f"Unsupported checkpoint version: {data['meta']}")
        return data

    def load_latest(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        latest = self.root / experiment_id / "latest.json"
        if not latest.exists():
            return None
        info = json.loads(latest.read_text())
        return self.load(info["path"])

    def restore_population(
        self, data: Dict[str, Any]
    ) -> tuple[List[Organism], InnovationTracker, GenesisConfig, CheckpointMeta]:
        config = GenesisConfig.from_dict(data["config"])
        innov = InnovationTracker()
        innov.load_state_dict(data["innovation"])
        organisms = [Organism.from_dict(d) for d in data["organisms"]]
        meta = CheckpointMeta.from_dict(data["meta"])
        return organisms, innov, config, meta

    def list_checkpoints(self, experiment_id: str) -> List[Path]:
        d = self.root / experiment_id
        if not d.exists():
            return []
        return sorted(d.glob("gen_*.json"))
