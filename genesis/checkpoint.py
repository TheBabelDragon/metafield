"""
Checkpoint, recovery, and resumable experiment support for Genesis.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import GenesisConfig
from .genome import InnovationTracker
from .organism import Organism


CHECKPOINT_VERSION = 2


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



class CheckpointRestoreError(ValueError):
    """Raised when required checkpoint state cannot be restored."""


def capture_rng_bundle(population=None) -> Dict[str, Any]:
    """Capture Python, torch CPU, and CUDA (when available) RNG states.

    CUDA state is required when CUDA is available; failure raises RuntimeError.
    """
    import random as _random
    import torch
    st = _random.getstate()
    bundle: Dict[str, Any] = {
        "python_random": list(st[1]),
        "python_random_version": st[0],
        "python_random_gauss": st[2],
        "torch_cpu": torch.get_rng_state().tolist(),
        "torch_cuda": None,
        "cuda_available_at_capture": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        # Fail explicitly if CUDA is present but state cannot be read
        bundle["torch_cuda"] = torch.cuda.get_rng_state().tolist()
    if population is not None and hasattr(population, "rng"):
        pst = population.rng.getstate()
        bundle["population_rng"] = [pst[0], list(pst[1]), pst[2]]
    return bundle


def restore_rng_bundle(bundle: Optional[Dict[str, Any]], population=None) -> None:
    """Restore RNG states captured by capture_rng_bundle.

    Raises CheckpointRestoreError when a present required field cannot be applied.
    A missing optional field (e.g. torch_cuda on a CPU-only machine) is skipped.
    """
    if not bundle:
        raise CheckpointRestoreError("rng_bundle is missing or empty")
    import random as _random
    import torch

    if bundle.get("python_random") is None:
        raise CheckpointRestoreError("rng_bundle missing python_random")
    try:
        version = bundle.get("python_random_version", 3)
        gauss = bundle.get("python_random_gauss")
        _random.setstate((version, tuple(bundle["python_random"]), gauss))
    except Exception as exc:
        raise CheckpointRestoreError(f"failed to restore python_random: {exc}") from exc

    if bundle.get("torch_cpu") is None:
        raise CheckpointRestoreError("rng_bundle missing torch_cpu")
    try:
        torch.set_rng_state(torch.tensor(bundle["torch_cpu"], dtype=torch.uint8))
    except Exception as exc:
        raise CheckpointRestoreError(f"failed to restore torch_cpu: {exc}") from exc

    if bundle.get("torch_cuda") is not None:
        if not torch.cuda.is_available():
            raise CheckpointRestoreError(
                "checkpoint contains torch_cuda state but CUDA is not available"
            )
        try:
            torch.cuda.set_rng_state(torch.tensor(bundle["torch_cuda"], dtype=torch.uint8))
        except Exception as exc:
            raise CheckpointRestoreError(f"failed to restore torch_cuda: {exc}") from exc
    elif bundle.get("cuda_available_at_capture") and torch.cuda.is_available():
        raise CheckpointRestoreError(
            "checkpoint was captured with CUDA available but torch_cuda is missing"
        )

    if population is not None:
        if bundle.get("population_rng") is None:
            raise CheckpointRestoreError("rng_bundle missing population_rng")
        try:
            rs = bundle["population_rng"]
            population.rng.setstate((rs[0], tuple(rs[1]), rs[2]))
            if hasattr(population, "breeding"):
                population.breeding.rng = population.rng
            if hasattr(population, "selection"):
                population.selection.rng = population.rng
            if hasattr(population, "speciation"):
                population.speciation.rng = population.rng
        except Exception as exc:
            raise CheckpointRestoreError(f"failed to restore population_rng: {exc}") from exc


def validate_checkpoint_payload(data: Dict[str, Any], require_rng_bundle: bool = False) -> None:
    """Validate required checkpoint keys; raise CheckpointRestoreError on failure."""
    required = ("meta", "config", "innovation", "organisms")
    missing = [k for k in required if k not in data]
    if missing:
        raise CheckpointRestoreError(f"checkpoint missing required keys: {missing}")
    if not isinstance(data["organisms"], list) or len(data["organisms"]) == 0:
        raise CheckpointRestoreError("checkpoint organisms list is empty or invalid")
    if "innovation" not in data or not isinstance(data["innovation"], dict):
        raise CheckpointRestoreError("checkpoint innovation state is invalid")
    if require_rng_bundle and not data.get("rng_bundle"):
        raise CheckpointRestoreError("checkpoint missing required rng_bundle")


class CheckpointStore:
    """Persist populations, innovation trackers, RNG state, and experiment metadata."""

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
        rng_state: Optional[Any] = None,
        torch_rng_state: Optional[Any] = None,
        ecosystem_state: Optional[Dict[str, Any]] = None,
        migration_history: Optional[List[Dict[str, Any]]] = None,
        rng_bundle: Optional[Dict[str, Any]] = None,
    ) -> Path:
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
            "rng_state": rng_state,
            "torch_rng_state": torch_rng_state,
            "ecosystem_state": ecosystem_state,
            "migration_history": migration_history or [],
            "generation": generation,
            "rng_bundle": rng_bundle,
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
        latest = self.root / experiment_id / "latest.json"
        latest.write_text(json.dumps({"generation": generation, "path": str(path)}))
        return path

    def load(self, path: str | Path) -> Dict[str, Any]:
        path = Path(path)
        data = json.loads(path.read_text())
        if data.get("meta", {}).get("version", 0) > CHECKPOINT_VERSION:
            raise ValueError(f"Unsupported checkpoint version: {data['meta']}")
        validate_checkpoint_payload(data, require_rng_bundle=False)
        return data

    def load_latest(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        latest = self.root / experiment_id / "latest.json"
        if not latest.exists():
            return None
        info = json.loads(latest.read_text())
        return self.load(info["path"])

    def restore_population(
        self, data: Dict[str, Any]
    ) -> tuple[List[Organism], InnovationTracker, GenesisConfig, CheckpointMeta, Any]:
        config = GenesisConfig.from_dict(data["config"])
        innov = InnovationTracker()
        innov.load_state_dict(data["innovation"])
        organisms = [Organism.from_dict(d) for d in data["organisms"]]
        meta = CheckpointMeta.from_dict(data["meta"])
        rng_state = data.get("rng_state")
        return organisms, innov, config, meta, rng_state

    def restore_into_population(self, data: Dict[str, Any], population) -> CheckpointMeta:
        """Restore organisms, innov, config, generation, and RNG into a live Population."""
        import torch
        organisms, innov, config, meta, rng_state = self.restore_population(data)
        population.config = config
        population.innov = innov
        population.breeding.innov = innov
        population.organisms = organisms
        population._id_set = {o.id for o in organisms}
        population.generation = meta.generation
        if rng_state is not None:
            if isinstance(rng_state, list):
                version = rng_state[0]
                internal = tuple(rng_state[1]) if isinstance(rng_state[1], list) else rng_state[1]
                gauss = rng_state[2] if len(rng_state) > 2 else None
                population.rng.setstate((version, internal, gauss))
            else:
                population.rng.setstate(rng_state)
        population.breeding.rng = population.rng
        population.selection.rng = population.rng
        population.speciation.rng = population.rng
        validate_checkpoint_payload(data, require_rng_bundle=False)
        torch_state = data.get("torch_rng_state")
        if torch_state is not None:
            if not isinstance(torch_state, list):
                raise CheckpointRestoreError("torch_rng_state must be a list of bytes")
            try:
                population._torch_rng_state = torch.tensor(torch_state, dtype=torch.uint8)
                torch.set_rng_state(population._torch_rng_state)
            except Exception as exc:
                raise CheckpointRestoreError(f"failed to restore torch_rng_state: {exc}") from exc
        if "history" in data and hasattr(population, "history"):
            population._checkpoint_history = data.get("history") or []
        # Full RNG bundle (python + cuda) if present — fail loudly on error
        if data.get("rng_bundle"):
            restore_rng_bundle(data["rng_bundle"], population=population)
        return meta

    def list_checkpoints(self, experiment_id: str) -> List[Path]:
        d = self.root / experiment_id
        if not d.exists():
            return []
        return sorted(d.glob("gen_*.json"))
