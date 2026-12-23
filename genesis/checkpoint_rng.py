"""RNG capture / restore helpers for Genesis checkpoints."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import time


CHECKPOINT_VERSION = 3


class CheckpointRestoreError(ValueError):
    """Raised when checkpoint validation or restore fails."""


@dataclass
class CheckpointMeta:
    experiment_id: str
    generation: int
    timestamp: float = field(default_factory=time.time)
    population_size: int = 0
    seed: int = 0
    notes: str = ""
    version: int = CHECKPOINT_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "generation": self.generation,
            "timestamp": self.timestamp,
            "population_size": self.population_size,
            "seed": self.seed,
            "notes": self.notes,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CheckpointMeta":
        return cls(
            experiment_id=str(d["experiment_id"]),
            generation=int(d["generation"]),
            timestamp=float(d.get("timestamp", time.time())),
            population_size=int(d.get("population_size", 0)),
            seed=int(d.get("seed", 0)),
            notes=str(d.get("notes", "")),
            version=int(d.get("version", CHECKPOINT_VERSION)),
        )


def capture_global_rng() -> Dict[str, Any]:
    import random as _random
    import torch

    py = _random.getstate()
    bundle: Dict[str, Any] = {
        "scope": "global",
        "python_random_version": py[0],
        "python_random": list(py[1]),
        "python_random_gauss": py[2],
        "torch_cpu": torch.get_rng_state().tolist(),
        "torch_cuda": None,
    }
    if torch.cuda.is_available():
        bundle["torch_cuda"] = torch.cuda.get_rng_state().tolist()
    return bundle


def capture_population_rng(population) -> Dict[str, Any]:
    st = population.rng.getstate()
    return {
        "scope": "population",
        "population_rng": [st[0], list(st[1]), st[2]],
    }


def capture_rng_bundle(population=None) -> Dict[str, Any]:
    import random as _random
    import torch

    py = _random.getstate()
    bundle: Dict[str, Any] = {
        "scope": "combined",
        "python_random_version": py[0],
        "python_random": list(py[1]),
        "python_random_gauss": py[2],
        "torch_cpu": torch.get_rng_state().tolist(),
        "torch_cuda": None,
    }
    if torch.cuda.is_available():
        bundle["torch_cuda"] = torch.cuda.get_rng_state().tolist()
    if population is not None and hasattr(population, "rng"):
        st = population.rng.getstate()
        bundle["population_rng"] = [st[0], list(st[1]), st[2]]
    return bundle


def _validate_global_fields(bundle: Dict[str, Any]) -> None:
    if "python_random" not in bundle:
        raise CheckpointRestoreError("rng_bundle missing python_random")
    if not isinstance(bundle["python_random"], (list, tuple)):
        raise CheckpointRestoreError("rng_bundle python_random must be a sequence")
    if "torch_cpu" not in bundle:
        raise CheckpointRestoreError("rng_bundle missing torch_cpu")
    if not isinstance(bundle["torch_cpu"], (list, tuple)):
        raise CheckpointRestoreError("rng_bundle torch_cpu must be a sequence")
    if bundle.get("torch_cuda") is not None:
        if not isinstance(bundle["torch_cuda"], (list, tuple)):
            raise CheckpointRestoreError("rng_bundle torch_cuda must be a sequence")


def _validate_population_fields(bundle: Dict[str, Any]) -> None:
    if "population_rng" not in bundle or bundle["population_rng"] is None:
        raise CheckpointRestoreError("rng_bundle missing population_rng")
    rs = bundle["population_rng"]
    if not isinstance(rs, (list, tuple)) or len(rs) < 2:
        raise CheckpointRestoreError("rng_bundle population_rng has invalid structure")


def _validate_rng_bundle(bundle: Optional[Dict[str, Any]], population=None) -> None:
    if not bundle:
        raise CheckpointRestoreError("rng_bundle is missing or empty")
    scope = bundle.get("scope", "combined")
    if scope == "population":
        _validate_population_fields(bundle)
        return
    if scope == "global":
        _validate_global_fields(bundle)
        return
    _validate_global_fields(bundle)
    if population is not None:
        if bundle.get("population_rng") is None:
            raise CheckpointRestoreError("rng_bundle missing population_rng")
        _validate_population_fields(bundle)


def restore_global_rng(bundle: Optional[Dict[str, Any]]) -> None:
    if not bundle:
        raise CheckpointRestoreError("global rng_bundle is missing or empty")
    _validate_global_fields(bundle)
    import random as _random
    import torch

    prev_python = _random.getstate()
    prev_torch_cpu = torch.get_rng_state()
    prev_torch_cuda = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    try:
        version = bundle.get("python_random_version", 3)
        gauss = bundle.get("python_random_gauss")
        _random.setstate((version, tuple(bundle["python_random"]), gauss))
        torch.set_rng_state(torch.tensor(bundle["torch_cpu"], dtype=torch.uint8))
        if bundle.get("torch_cuda") is not None:
            torch.cuda.set_rng_state(
                torch.tensor(bundle["torch_cuda"], dtype=torch.uint8)
            )
    except CheckpointRestoreError:
        raise
    except Exception as exc:
        rb_errors = []
        try:
            _random.setstate(prev_python)
        except Exception as e:
            rb_errors.append(f"python_random: {e}")
        try:
            torch.set_rng_state(prev_torch_cpu)
        except Exception as e:
            rb_errors.append(f"torch_cpu: {e}")
        if prev_torch_cuda is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state(prev_torch_cuda)
            except Exception as e:
                rb_errors.append(f"torch_cuda: {e}")
        if rb_errors:
            raise CheckpointRestoreError(
                f"failed to restore global rng; rollback also failed: "
                f"apply={exc}; rollback_errors={rb_errors}"
            ) from exc
        raise CheckpointRestoreError(
            f"failed to restore global rng (rolled back): {exc}"
        ) from exc


def restore_population_rng(bundle: Optional[Dict[str, Any]], population) -> None:
    if not bundle:
        raise CheckpointRestoreError("population rng_bundle is missing or empty")
    if population is None:
        raise CheckpointRestoreError("population is required for population RNG restore")
    _validate_population_fields(bundle)
    prev = population.rng.getstate()
    has_breed = hasattr(population, "breeding") and hasattr(population.breeding, "rng")
    has_sel = hasattr(population, "selection") and hasattr(population.selection, "rng")
    has_spec = hasattr(population, "speciation") and hasattr(population.speciation, "rng")
    prev_breed = getattr(population.breeding, "rng", None) if has_breed else None
    prev_sel = getattr(population.selection, "rng", None) if has_sel else None
    prev_spec = getattr(population.speciation, "rng", None) if has_spec else None
    try:
        rs = bundle["population_rng"]
        population.rng.setstate((rs[0], tuple(rs[1]), rs[2]))
        if has_breed:
            population.breeding.rng = population.rng
        if has_sel:
            population.selection.rng = population.rng
        if has_spec:
            population.speciation.rng = population.rng
    except Exception as exc:
        rb_errors = []
        try:
            population.rng.setstate(prev)
        except Exception as e:
            rb_errors.append(f"population_rng: {e}")
        try:
            if has_breed:
                population.breeding.rng = prev_breed
        except Exception as e:
            rb_errors.append(f"breeding.rng: {e}")
        try:
            if has_sel:
                population.selection.rng = prev_sel
        except Exception as e:
            rb_errors.append(f"selection.rng: {e}")
        try:
            if has_spec:
                population.speciation.rng = prev_spec
        except Exception as e:
            rb_errors.append(f"speciation.rng: {e}")
        if rb_errors:
            raise CheckpointRestoreError(
                f"failed to restore population_rng; rollback also failed: "
                f"apply={exc}; rollback_errors={rb_errors}"
            ) from exc
        raise CheckpointRestoreError(
            f"failed to restore population_rng (rolled back): {exc}"
        ) from exc


def restore_rng_bundle(bundle: Optional[Dict[str, Any]], population=None) -> None:
    _validate_rng_bundle(bundle, population=population)
    scope = bundle.get("scope", "combined")

    if scope == "population":
        restore_population_rng(bundle, population)
        return
    if scope == "global":
        restore_global_rng(bundle)
        return

    import random as _random
    import torch

    prev_python = _random.getstate()
    prev_torch_cpu = torch.get_rng_state()
    prev_torch_cuda = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    prev_pop = None
    prev_breed = prev_sel = prev_spec = None
    has_breed = has_sel = has_spec = False
    if population is not None and hasattr(population, "rng"):
        prev_pop = population.rng.getstate()
        has_breed = hasattr(population, "breeding") and hasattr(population.breeding, "rng")
        has_sel = hasattr(population, "selection") and hasattr(population.selection, "rng")
        has_spec = hasattr(population, "speciation") and hasattr(population.speciation, "rng")
        prev_breed = getattr(population.breeding, "rng", None) if has_breed else None
        prev_sel = getattr(population.selection, "rng", None) if has_sel else None
        prev_spec = getattr(population.speciation, "rng", None) if has_spec else None

    def _rollback_combined():
        errors = []
        try:
            _random.setstate(prev_python)
        except Exception as e:
            errors.append(f"python_random: {e}")
        try:
            torch.set_rng_state(prev_torch_cpu)
        except Exception as e:
            errors.append(f"torch_cpu: {e}")
        if prev_torch_cuda is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state(prev_torch_cuda)
            except Exception as e:
                errors.append(f"torch_cuda: {e}")
        if prev_pop is not None and population is not None:
            try:
                population.rng.setstate(prev_pop)
            except Exception as e:
                errors.append(f"population_rng: {e}")
            try:
                if has_breed:
                    population.breeding.rng = prev_breed
            except Exception as e:
                errors.append(f"breeding.rng: {e}")
            try:
                if has_sel:
                    population.selection.rng = prev_sel
            except Exception as e:
                errors.append(f"selection.rng: {e}")
            try:
                if has_spec:
                    population.speciation.rng = prev_spec
            except Exception as e:
                errors.append(f"speciation.rng: {e}")
        return errors

    try:
        version = bundle.get("python_random_version", 3)
        gauss = bundle.get("python_random_gauss")
        _random.setstate((version, tuple(bundle["python_random"]), gauss))
        torch.set_rng_state(torch.tensor(bundle["torch_cpu"], dtype=torch.uint8))
        if bundle.get("torch_cuda") is not None:
            torch.cuda.set_rng_state(
                torch.tensor(bundle["torch_cuda"], dtype=torch.uint8)
            )
        if population is not None:
            if bundle.get("population_rng") is None:
                raise CheckpointRestoreError("rng_bundle missing population_rng")
            rs = bundle["population_rng"]
            population.rng.setstate((rs[0], tuple(rs[1]), rs[2]))
            if has_breed:
                population.breeding.rng = population.rng
            if has_sel:
                population.selection.rng = population.rng
            if has_spec:
                population.speciation.rng = population.rng
    except CheckpointRestoreError as exc:
        rb_errors = _rollback_combined()
        if rb_errors:
            raise CheckpointRestoreError(
                f"rng_bundle restore failed and rollback also failed: "
                f"restore={exc}; rollback_errors={rb_errors}"
            ) from exc
        raise
    except Exception as exc:
        rb_errors = _rollback_combined()
        if rb_errors:
            raise CheckpointRestoreError(
                f"failed to restore rng_bundle; rollback also failed: "
                f"apply={exc}; rollback_errors={rb_errors}"
            ) from exc
        raise CheckpointRestoreError(
            f"failed to restore rng_bundle (rolled back): {exc}"
        ) from exc


def validate_checkpoint_payload(data: Dict[str, Any], require_rng_bundle: bool = False) -> None:
    if not isinstance(data, dict):
        raise CheckpointRestoreError("checkpoint payload must be a dict")
    required = ("meta", "config", "innovation", "organisms")
    missing = [k for k in required if k not in data]
    if missing:
        raise CheckpointRestoreError(f"checkpoint missing required keys: {missing}")
    if not isinstance(data["organisms"], list) or not data["organisms"]:
        raise CheckpointRestoreError("checkpoint organisms list is empty or invalid")
    if not isinstance(data["innovation"], dict):
        raise CheckpointRestoreError("checkpoint innovation state is invalid")
    if not isinstance(data["config"], dict):
        raise CheckpointRestoreError("checkpoint config is invalid")
    if not isinstance(data["meta"], dict):
        raise CheckpointRestoreError("checkpoint meta is invalid")
    for i, entry in enumerate(data["organisms"]):
        if not isinstance(entry, dict):
            raise CheckpointRestoreError(f"organism entry {i} is not a dict")
        if "id" not in entry:
            raise CheckpointRestoreError(f"organism entry {i} missing id")
    if require_rng_bundle and not data.get("rng_bundle"):
        raise CheckpointRestoreError("checkpoint missing required rng_bundle")
    if data.get("rng_bundle"):
        _validate_rng_bundle(data["rng_bundle"], population=None)
