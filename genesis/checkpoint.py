"""Checkpoint store (persistence layer)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import GenesisConfig
from .genome import InnovationTracker
from .organism import Organism
from .checkpoint_rng import (
    capture_rng_bundle,
    restore_rng_bundle,
)

CHECKPOINT_VERSION = 3


class CheckpointRestoreError(RuntimeError):
    """Raised when a checkpoint cannot be safely restored."""


def validate_checkpoint_payload(data: Dict[str, Any]) -> None:
    """Validate required keys and version before applying a checkpoint."""
    if not isinstance(data, dict):
        raise CheckpointRestoreError("checkpoint payload must be a dict")
    version = data.get("version")
    if version is None:
        raise CheckpointRestoreError("checkpoint missing version")
    if int(version) > CHECKPOINT_VERSION:
        raise CheckpointRestoreError(
            f"unsupported checkpoint version: {version} (max {CHECKPOINT_VERSION})"
        )
    required = ("generation", "organisms", "innov", "config")
    missing = [k for k in required if k not in data]
    if missing:
        raise CheckpointRestoreError(f"checkpoint missing keys: {missing}")
    if not isinstance(data["organisms"], list):
        raise CheckpointRestoreError("organisms must be a list")
    if len(data["organisms"]) == 0:
        raise CheckpointRestoreError("checkpoint has empty organisms list")


class CheckpointMeta:
    def __init__(
        self,
        experiment_id: str,
        generation: int,
        path: Path,
        created_at: float,
        notes: str = "",
        version: int = CHECKPOINT_VERSION,
    ):
        self.experiment_id = experiment_id
        self.generation = generation
        self.path = Path(path)
        self.created_at = created_at
        self.notes = notes
        self.version = version

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "generation": self.generation,
            "path": str(self.path),
            "created_at": self.created_at,
            "notes": self.notes,
            "version": self.version,
        }


class CheckpointStore:
    """Filesystem checkpoint store with retention and RNG bundle support."""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, experiment_id: str, generation: int, tag: str = "") -> Path:
        name = f"gen_{generation:06d}"
        if tag:
            name = f"{name}_{tag}"
        return self.root / experiment_id / f"{name}.json"

    def save(
        self,
        experiment_id: str,
        generation: int,
        organisms: List[Organism],
        innov: InnovationTracker,
        config: GenesisConfig,
        retention: str = "full",
        rng_bundle: Optional[Dict[str, Any]] = None,
        notes: str = "",
        tag: str = "",
    ) -> Path:
        path = self.path_for(experiment_id, generation, tag=tag)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "version": CHECKPOINT_VERSION,
            "experiment_id": experiment_id,
            "generation": int(generation),
            "organisms": [o.to_dict() for o in organisms],
            "innov": innov.to_dict() if hasattr(innov, "to_dict") else innov,
            "config": config.to_dict() if hasattr(config, "to_dict") else dict(config.__dict__),
            "created_at": time.time(),
            "notes": notes,
        }
        if rng_bundle is not None:
            payload["rng_bundle"] = rng_bundle
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
        tmp.replace(path)
        self._apply_retention(experiment_id, retention)
        return path

    def _apply_retention(self, experiment_id: str, retention: str) -> None:
        if retention == "full":
            return
        paths = sorted((self.root / experiment_id).glob("gen_*.json"))
        if retention == "latest" and len(paths) > 1:
            for p in paths[:-1]:
                try:
                    p.unlink()
                except OSError:
                    pass
        elif retention.startswith("keep_"):
            try:
                n = int(retention.split("_", 1)[1])
            except ValueError:
                return
            for p in paths[:-n] if n > 0 else paths:
                try:
                    p.unlink()
                except OSError:
                    pass

    def load(self, path: Path | str) -> Dict[str, Any]:
        path = Path(path)
        if not path.exists():
            raise CheckpointRestoreError(f"checkpoint not found: {path}")
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise CheckpointRestoreError(f"corrupt checkpoint JSON: {exc}") from exp
        validate_checkpoint_payload(data)
        return data

    def load_latest(self, experiment_id: str) -> Dict[str, Any]:
        paths = sorted((self.root / experiment_id).glob("gen_*.json"))
        if not paths:
            raise CheckpointRestoreError(f"no checkpoints for experiment {experiment_id}")
        return self.load(paths[-1])

    def list_checkpoints(self, experiment_id: str) -> List[CheckpointMeta]:
        out: List[CheckpointMeta] = []
        for p in sorted((self.root / experiment_id).glob("gen_*.json")):
            try:
                data = json.loads(p.read_text())
                out.append(
                    CheckpointMeta(
                        experiment_id=str(data.get("experiment_id", experiment_id)),
                        generation=int(data.get("generation", 0)),
                        path=p,
                        created_at=float(data.get("created_at", 0.0)),
                        notes=str(data.get("notes", "")),
                        version=int(data.get("version", 0)),
                    )
                )
            except Exception:
                continue
        return out

    def restore_population(self, path: Path | str, population: Any) -> None:
        data = self.load(path)
        self.restore_into_population(data, population)

    def restore_into_population(self, data: Dict[str, Any], population: Any) -> None:
        """Apply a validated checkpoint payload into an existing Population.

        On any failure, rolls back RNG and organism state so the population is
        not left half-applied.
        """
        validate_checkpoint_payload(data)
        # Snapshot for rollback
        prev_organisms = list(population.organisms)
        prev_id_set = set(getattr(population, "_id_set", set()))
        prev_generation = getattr(population, "generation", 0)
        prev_innov = population.innov
        rng_bundle = data.get("rng_bundle")

        try:
            organisms = [Organism.from_dict(o) for o in data["organisms"]]
            if not organisms:
                raise CheckpointRestoreError("empty organisms after deserialize")
            innov_data = data["innov"]
            if hasattr(population.innov, "from_dict"):
                population.innov = type(population.innov).from_dict(innov_data)
            elif isinstance(innov_data, dict):
                for k, v in innov_data.items():
                    if hasattr(population.innov, k):
                        setattr(population.innov, k, v)
            population.organisms = organisms
            if hasattr(population, "_id_set"):
                population._id_set = {o.id for o in organisms}
            population.generation = int(data["generation"])
            if rng_bundle is not None:
                restore_rng_bundle(rng_bundle, population=population)
        except CheckpointRestoreError:
            population.organisms = prev_organisms
            if hasattr(population, "_id_set"):
                population._id_set = prev_id_set
            population.generation = prev_generation
            population.innov = prev_innov
            raise
        except Exception as exc:
            population.organisms = prev_organisms
            if hasattr(population, "_id_set"):
                population._id_set = prev_id_set
            population.generation = prev_generation
            population.innov = prev_innov
            raise CheckpointRestoreError(f"restore failed: {exc}") from exc


__all__ = [
    "CHECKPOINT_VERSION",
    "CheckpointRestoreError",
    "CheckpointMeta",
    "capture_rng_bundle",
    "restore_rng_bundle",
    "validate_checkpoint_payload",
    "CheckpointStore",
]
