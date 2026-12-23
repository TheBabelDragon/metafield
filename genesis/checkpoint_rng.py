"""
Checkpoint RNG capture, validation, and transactional restore for Genesis.

Ownership model
---------------
* Global RNG: Python ``random`` + Torch CPU (+ CUDA when present).
  Captured / restored once per ecosystem (or once per single-population checkpoint).
* Population RNG: the ``random.Random`` instance owned by a Population
  (and shared with breeding / selection / speciation). Independent per island.

Loading an ecosystem must restore global RNG **once**, then each island's
population RNG independently — never re-apply global state while iterating islands.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


CHECKPOINT_VERSION = 2
RNG_BUNDLE_VERSION = 2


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


def capture_global_rng() -> Dict[str, Any]:
    """Capture process-global Python and Torch RNG state (not population RNG)."""
    import random as _random
    import torch
    st = _random.getstate()
    bundle: Dict[str, Any] = {
        "bundle_version": RNG_BUNDLE_VERSION,
        "scope": "global",
        "python_random": list(st[1]),
        "python_random_version": st[0],
        "python_random_gauss": st[2],
        "torch_cpu": torch.get_rng_state().tolist(),
        "torch_cuda": None,
        "cuda_available_at_capture": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        bundle["torch_cuda"] = torch.cuda.get_rng_state().tolist()
    return bundle


def capture_population_rng(population) -> Dict[str, Any]:
    """Capture only the population-owned Random instance."""
    if population is None or not hasattr(population, "rng"):
        raise CheckpointRestoreError("population has no rng to capture")
    pst = population.rng.getstate()
    return {
        "bundle_version": RNG_BUNDLE_VERSION,
        "scope": "population",
        "population_rng": [pst[0], list(pst[1]), pst[2]],
    }


def capture_rng_bundle(population=None) -> Dict[str, Any]:
    """Capture global RNG and, when population is given, its population RNG."""
    bundle = capture_global_rng()
    bundle["scope"] = "combined"
    if population is not None and hasattr(population, "rng"):
        pst = population.rng.getstate()
        bundle["population_rng"] = [pst[0], list(pst[1]), pst[2]]
    return bundle


def _validate_global_fields(bundle: Dict[str, Any]) -> None:
    import torch
    if bundle.get("python_random") is None:
        raise CheckpointRestoreError("rng_bundle missing python_random")
    if not isinstance(bundle["python_random"], (list, tuple)):
        raise CheckpointRestoreError("rng_bundle python_random must be a sequence")
    if bundle.get("torch_cpu") is None:
        raise CheckpointRestoreError("rng_bundle missing torch_cpu")
    if not isinstance(bundle["torch_cpu"], (list, tuple)):
        raise CheckpointRestoreError("rng_bundle torch_cpu must be a sequence")
    try:
        torch.tensor(bundle["torch_cpu"], dtype=torch.uint8)
    except Exception as exc:
        raise CheckpointRestoreError(
            f"rng_bundle torch_cpu is not a valid tensor payload: {exc}"
        ) from exc
    if bundle.get("torch_cuda") is not None:
        if not isinstance(bundle["torch_cuda"], (list, tuple)):
            raise CheckpointRestoreError("rng_bundle torch_cuda must be a sequence")
        if not torch.cuda.is_available():
            raise CheckpointRestoreError(
                "checkpoint contains torch_cuda state but CUDA is not available"
            )
        try:
            torch.tensor(bundle["torch_cuda"], dtype=torch.uint8)
        except Exception as exc:
            raise CheckpointRestoreError(
                f"rng_bundle torch_cuda is not a valid tensor payload: {exc}"
            ) from exc
    elif bundle.get("cuda_available_at_capture") and torch.cuda.is_available():
        raise CheckpointRestoreError(
            "checkpoint was captured with CUDA available but torch_cuda is missing"
        )


def _validate_population_fields(bundle: Dict[str, Any]) -> None:
    if bundle.get("population_rng") is None:
        raise CheckpointRestoreError("rng_bundle missing population_rng")
    rs = bundle["population_rng"]
    if not isinstance(rs, (list, tuple)) or len(rs) < 3:
        raise CheckpointRestoreError("rng_bundle population_rng has invalid structure")


def _validate_rng_bundle(bundle: Optional[Dict[str, Any]], population=None) -> None:
    if not bundle:
        raise CheckpointRestoreError("rng_bundle is missing or empty")
    scope = bundle.get("scope", "combined")
    if scope in ("global", "combined"):
        _validate_global_fields(bundle)
    if scope in ("population", "combined") or population is not None:
        if population is not None or scope == "population":
            _validate_population_fields(bundle)
        elif "population_rng" in bundle:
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
        try:
            _random.setstate(prev_python)
        except Exception:
            pass
        try:
            torch.set_rng_state(prev_torch_cpu)
        except Exception:
            pass
        if prev_torch_cuda is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state(prev_torch_cuda)
            except Exception:
                pass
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
        try:
            population.rng.setstate(prev)
        except Exception:
            pass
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
    if population is not None and hasattr(population, "rng"):
        prev_pop = population.rng.getstate()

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
            if hasattr(population, "breeding"):
                population.breeding.rng = population.rng
            if hasattr(population, "selection"):
                population.selection.rng = population.rng
            if hasattr(population, "speciation"):
                population.speciation.rng = population.rng
    except CheckpointRestoreError:
        try:
            _random.setstate(prev_python)
        except Exception:
            pass
        try:
            torch.set_rng_state(prev_torch_cpu)
        except Exception:
            pass
        if prev_torch_cuda is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state(prev_torch_cuda)
            except Exception:
                pass
        if prev_pop is not None and population is not None:
            try:
                population.rng.setstate(prev_pop)
            except Exception:
                pass
        raise
    except Exception as exc:
        try:
            _random.setstate(prev_python)
        except Exception:
            pass
        try:
            torch.set_rng_state(prev_torch_cpu)
        except Exception:
            pass
        if prev_torch_cuda is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state(prev_torch_cuda)
            except Exception:
                pass
        if prev_pop is not None and population is not None:
            try:
                population.rng.setstate(prev_pop)
            except Exception:
                pass
        raise CheckpointRestoreError(
            f"failed to restore rng_bundle (rolled back): {exc}"
        ) from exc


def validate_checkpoint_payload(
    data: Dict[str, Any], require_rng_bundle: bool = False
) -> None:
    required = ("meta", "config", "innovation", "organisms")
    missing = [k for k in required if k not in data]
    if missing:
        raise CheckpointRestoreError(f"checkpoint missing required keys: {missing}")
    if not isinstance(data["organisms"], list) or len(data["organisms"]) == 0:
        raise CheckpointRestoreError("checkpoint organisms list is empty or invalid")
    if "innovation" not in data or not isinstance(data["innovation"], dict):
        raise CheckpointRestoreError("checkpoint innovation state is invalid")
    if not isinstance(data["config"], dict):
        raise CheckpointRestoreError("checkpoint config is invalid")
    if not isinstance(data["meta"], dict):
        raise CheckpointRestoreError("checkpoint meta is invalid")
    ids = []
    for i, org in enumerate(data["organisms"]):
        if not isinstance(org, dict):
            raise CheckpointRestoreError(f"organism entry {i} is not a dict")
        if "id" not in org:
            raise CheckpointRestoreError(f"organism entry {i} missing id")
        if "genome" not in org:
            raise CheckpointRestoreError(f"organism entry {i} missing genome")
        ids.append(org["id"])
    if len(ids) != len(set(ids)):
        raise CheckpointRestoreError("checkpoint contains duplicate organism ids")
    if require_rng_bundle and not data.get("rng_bundle"):
        raise CheckpointRestoreError("checkpoint missing required rng_bundle")
    if data.get("rng_bundle"):
        _validate_rng_bundle(data["rng_bundle"], population=None)
