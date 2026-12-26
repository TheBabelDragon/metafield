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
    CHECKPOINT_VERSION,
    CheckpointMeta,
    CheckpointRestoreError,
    capture_rng_bundle,
    restore_rng_bundle,
    validate_checkpoint_payload,
    _validate_rng_bundle,
)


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
        validate_checkpoint_payload(data, require_rng_bundle=False)
        config = GenesisConfig.from_dict(data["config"])
        innov = InnovationTracker()
        innov.load_state_dict(data["innovation"])
        organisms = [Organism.from_dict(d) for d in data["organisms"]]
        meta = CheckpointMeta.from_dict(data["meta"])
        rng_state = data.get("rng_state")
        return organisms, innov, config, meta, rng_state

    def restore_into_population(self, data: Dict[str, Any], population) -> CheckpointMeta:
        """Atomically restore into a live Population.

        Stages reconstructed state offline. Snapshots the live population before
        mutation including attribute presence flags. On any failure the original
        population is restored exactly. Rollback attempts every step even if an
        earlier step fails; both apply and rollback errors are reported.
        """
        import torch
        import random as _random

        validate_checkpoint_payload(data, require_rng_bundle=False)
        if data.get("rng_bundle"):
            _validate_rng_bundle(data["rng_bundle"], population=population)

        try:
            organisms, innov, config, meta, rng_state = self.restore_population(data)
        except CheckpointRestoreError:
            raise
        except Exception as exc:
            raise CheckpointRestoreError(f"failed to stage restored population: {exc}") from exc

        snap = {
            "config": population.config,
            "innov": population.innov,
            "organisms": list(population.organisms),
            "id_set": set(population._id_set),
            "generation": population.generation,
            "rng": population.rng.getstate(),
            "python_global_rng": _random.getstate(),
            "vec_eval": getattr(population, "_vec_eval", None),
            "has_vec_eval": hasattr(population, "_vec_eval"),
            "has_checkpoint_history": hasattr(population, "_checkpoint_history"),
            "history": getattr(population, "_checkpoint_history", None),
            "gen_history": list(getattr(population, "history", []) or []),
            "breeding_innov": population.breeding.innov,
            "has_breeding_config": hasattr(population.breeding, "config"),
            "breeding_config": getattr(population.breeding, "config", None),
            "has_selection_config": hasattr(population, "selection") and hasattr(population.selection, "config"),
            "selection_config": getattr(population.selection, "config", None) if hasattr(population, "selection") else None,
            "has_speciation_config": hasattr(population, "speciation") and hasattr(population.speciation, "config"),
            "speciation_config": getattr(population.speciation, "config", None) if hasattr(population, "speciation") else None,
            "has_evaluator_config": hasattr(population, "evaluator") and hasattr(population.evaluator, "config"),
            "evaluator_config": getattr(population.evaluator, "config", None) if hasattr(population, "evaluator") else None,
            "has_torch_rng_attr": hasattr(population, "_torch_rng_state"),
            "torch_rng_attr": getattr(population, "_torch_rng_state", None),
            "has_breeding_rng": hasattr(population.breeding, "rng"),
            "breeding_rng_ref": getattr(population.breeding, "rng", None),
            "has_selection_rng": hasattr(population, "selection") and hasattr(population.selection, "rng"),
            "selection_rng_ref": getattr(population.selection, "rng", None) if hasattr(population, "selection") else None,
            "has_speciation_rng": hasattr(population, "speciation") and hasattr(population.speciation, "rng"),
            "speciation_rng_ref": getattr(population.speciation, "rng", None) if hasattr(population, "speciation") else None,
        }
        prev_torch = torch.get_rng_state()

        rollback_errors: list = []

        def _rollback():
            def _rb(label, fn):
                try:
                    fn()
                except Exception as e:
                    rollback_errors.append(f"{label}: {e}")

            _rb("config", lambda: setattr(population, "config", snap["config"]))
            _rb("innov", lambda: setattr(population, "innov", snap["innov"]))
            _rb("organisms", lambda: setattr(population, "organisms", snap["organisms"]))
            _rb("id_set", lambda: setattr(population, "_id_set", snap["id_set"]))
            _rb("generation", lambda: setattr(population, "generation", snap["generation"]))
            _rb("pop_rng_state", lambda: population.rng.setstate(snap["rng"]))
            # RNG refs: restore exact object identity including None; absent stays absent.
            if snap.get("has_breeding_rng"):
                _rb("breeding.rng", lambda: setattr(population.breeding, "rng", snap["breeding_rng_ref"]))
            elif hasattr(population.breeding, "rng"):
                try:
                    delattr(population.breeding, "rng")
                except Exception as e:
                    rollback_errors.append(f"breeding.rng delattr: {e}")
            if snap.get("has_selection_rng") and hasattr(population, "selection"):
                _rb("selection.rng", lambda: setattr(population.selection, "rng", snap["selection_rng_ref"]))
            elif hasattr(population, "selection") and hasattr(population.selection, "rng"):
                try:
                    delattr(population.selection, "rng")
                except Exception as e:
                    rollback_errors.append(f"selection.rng delattr: {e}")
            if snap.get("has_speciation_rng") and hasattr(population, "speciation"):
                _rb("speciation.rng", lambda: setattr(population.speciation, "rng", snap["speciation_rng_ref"]))
            elif hasattr(population, "speciation") and hasattr(population.speciation, "rng"):
                try:
                    delattr(population.speciation, "rng")
                except Exception as e:
                    rollback_errors.append(f"speciation.rng delattr: {e}")
            _rb("breeding.innov", lambda: setattr(population.breeding, "innov", snap["breeding_innov"]))
            # Config attrs: restore by presence flag; absent attributes are deleted.
            if snap.get("has_breeding_config"):
                _rb("breeding.config", lambda: setattr(population.breeding, "config", snap["breeding_config"]))
            elif hasattr(population.breeding, "config"):
                try:
                    delattr(population.breeding, "config")
                except Exception as e:
                    rollback_errors.append(f"breeding.config delattr: {e}")
            if snap.get("has_selection_config") and hasattr(population, "selection"):
                _rb("selection.config", lambda: setattr(population.selection, "config", snap["selection_config"]))
            elif hasattr(population, "selection") and hasattr(population.selection, "config"):
                try:
                    delattr(population.selection, "config")
                except Exception as e:
                    rollback_errors.append(f"selection.config delattr: {e}")
            if snap.get("has_speciation_config") and hasattr(population, "speciation"):
                _rb("speciation.config", lambda: setattr(population.speciation, "config", snap["speciation_config"]))
            elif hasattr(population, "speciation") and hasattr(population.speciation, "config"):
                try:
                    delattr(population.speciation, "config")
                except Exception as e:
                    rollback_errors.append(f"speciation.config delattr: {e}")
            if snap.get("has_evaluator_config") and hasattr(population, "evaluator"):
                _rb("evaluator.config", lambda: setattr(population.evaluator, "config", snap["evaluator_config"]))
            elif hasattr(population, "evaluator") and hasattr(population.evaluator, "config"):
                try:
                    delattr(population.evaluator, "config")
                except Exception as e:
                    rollback_errors.append(f"evaluator.config delattr: {e}")
            if snap.get("has_vec_eval"):
                population._vec_eval = snap["vec_eval"]
            elif hasattr(population, "_vec_eval"):
                try:
                    delattr(population, "_vec_eval")
                except Exception as e:
                    rollback_errors.append(f"_vec_eval delattr: {e}")
            if snap.get("has_checkpoint_history"):
                population._checkpoint_history = snap["history"]
            elif hasattr(population, "_checkpoint_history"):
                try:
                    delattr(population, "_checkpoint_history")
                except Exception as e:
                    rollback_errors.append(f"_checkpoint_history delattr: {e}")
            if "gen_history" in snap:
                population.history = list(snap["gen_history"])
            if snap.get("has_torch_rng_attr"):
                population._torch_rng_state = snap["torch_rng_attr"]
            elif hasattr(population, "_torch_rng_state"):
                try:
                    delattr(population, "_torch_rng_state")
                except Exception as e:
                    rollback_errors.append(f"_torch_rng_state delattr: {e}")
            try:
                _random.setstate(snap["python_global_rng"])
            except Exception as py_exc:
                rollback_errors.append(f"python_global_rng: {py_exc}")
            try:
                torch.set_rng_state(prev_torch)
            except Exception as torch_exc:
                rollback_errors.append(f"torch_cpu: {torch_exc}")

        try:
            population.config = config
            population.innov = innov
            population.breeding.innov = innov
            population.breeding.config = config
            if hasattr(population, "selection"):
                population.selection.config = config
            if hasattr(population, "speciation"):
                population.speciation.config = config
            if hasattr(population, "evaluator"):
                population.evaluator.config = config
            population.organisms = organisms
            population._id_set = {o.id for o in organisms}
            population.generation = meta.generation
            population._vec_eval = None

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
                if not isinstance(torch_state, list):
                    raise CheckpointRestoreError("torch_rng_state must be a list of bytes")
                population._torch_rng_state = torch.tensor(torch_state, dtype=torch.uint8)
                torch.set_rng_state(population._torch_rng_state)

            if "history" in data:
                population._checkpoint_history = data.get("history") or []

            if data.get("rng_bundle"):
                restore_rng_bundle(data["rng_bundle"], population=population)
        except CheckpointRestoreError as exc:
            try:
                _rollback()
            except Exception as rb_exc:
                raise CheckpointRestoreError(
                    f"restore failed and rollback also failed: restore={exc}; rollback={rb_exc}"
                ) from rb_exc
            if rollback_errors:
                raise CheckpointRestoreError(
                    f"restore failed and rollback had errors: restore={exc}; "
                    f"rollback_errors={rollback_errors}"
                ) from exc
            raise
        except Exception as exc:
            try:
                _rollback()
            except Exception as rb_exc:
                raise CheckpointRestoreError(
                    f"failed to apply restored population; rollback also failed: "
                    f"apply={exc}; rollback={rb_exc}"
                ) from rb_exc
            if rollback_errors:
                raise CheckpointRestoreError(
                    f"failed to apply restored population; rollback had errors: "
                    f"apply={exc}; rollback_errors={rollback_errors}"
                ) from exc
            raise CheckpointRestoreError(
                f"failed to apply restored population (rolled back): {exc}"
            ) from exc

        return meta

    def list_checkpoints(self, experiment_id: str) -> List[Path]:
        d = self.root / experiment_id
        if not d.exists():
            return []
        return sorted(d.glob("gen_*.json"))


__all__ = [
    "CHECKPOINT_VERSION",
    "CheckpointMeta",
    "CheckpointRestoreError",
    "capture_rng_bundle",
    "restore_rng_bundle",
    "validate_checkpoint_payload",
    "CheckpointStore",
]
