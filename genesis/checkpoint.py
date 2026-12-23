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



def capture_rng_bundle(population=None) -> Dict[str, Any]:
    """Capture Python, torch CPU, and optional CUDA RNG states."""
    import random as _random
    import torch
    bundle: Dict[str, Any] = {
        "python_random": list(_random.getstate()[1]) if hasattr(_random, "getstate") else None,
        "python_random_version": _random.getstate()[0] if hasattr(_random, "getstate") else None,
        "python_random_gauss": _random.getstate()[2] if hasattr(_random, "getstate") else None,
        "torch_cpu": torch.get_rng_state().tolist(),
    }
    if torch.cuda.is_available():
        try:
            bundle["torch_cuda"] = torch.cuda.get_rng_state().tolist()
        except Exception:
            bundle["torch_cuda"] = None
    else:
        bundle["torch_cuda"] = None
    if population is not None and hasattr(population, "rng"):
        st = population.rng.getstate()
        bundle["population_rng"] = [st[0], list(st[1]), st[2]]
    return bundle


def restore_rng_bundle(bundle: Optional[Dict[str, Any]], population=None) -> None:
    """Restore RNG states previously captured by capture_rng_bundle."""
    if not bundle:
        return
    import random as _random
    import torch
    if bundle.get("python_random") is not None:
        try:
            version = bundle.get("python_random_version", 3)
            gauss = bundle.get("python_random_gauss")
            _random.setstate((version, tuple(bundle["python_random"]), gauss))
        except Exception:
            pass
    if bundle.get("torch_cpu") is not None:
        try:
            torch.set_rng_state(torch.tensor(bundle["torch_cpu"], dtype=torch.uint8))
        except Exception:
            pass
    if bundle.get("torch_cuda") is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state(torch.tensor(bundle["torch_cuda"], dtype=torch.uint8))
        except Exception:
            pass
    if population is not None and bundle.get("population_rng") is not None:
        try:
            rs = bundle["population_rng"]
            population.rng.setstate((rs[0], tuple(rs[1]), rs[2]))
            if hasattr(population, "breeding"):
                population.breeding.rng = population.rng
            if hasattr(population, "selection"):
                population.selection.rng = population.rng
            if hasattr(population, "speciation"):
                population.speciation.rng = population.rng
        except Exception:
            pass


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
        torch_state = data.get("torch_rng_state")
        if torch_state is not None:
            try:
                if isinstance(torch_state, list):
                    population._torch_rng_state = torch.tensor(torch_state, dtype=torch.uint8)
                    torch.set_rng_state(population._torch_rng_state)
            except Exception:
                pass
        if "history" in data and hasattr(population, "history"):
            population._checkpoint_history = data.get("history") or []
        # Full RNG bundle (python + cuda) if present
        if data.get("rng_bundle"):
            restore_rng_bundle(data["rng_bundle"], population=population)
        return meta

    def list_checkpoints(self, experiment_id: str) -> List[Path]:
        d = self.root / experiment_id
        if not d.exists():
            return []
        return sorted(d.glob("gen_*.json"))
