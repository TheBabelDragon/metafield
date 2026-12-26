#!/usr/bin/env python3
"""
End-to-end Genesis ecosystem qualification harness.

Exercises population initialization, multi-island evolution, migration,
checkpoint create/restore, observation API, and resource measurements.

Profiles
--------
smoke         : CI-safe (small populations, few generations)
development   : ~1k total organisms across islands (measured path)
workstation   : 10,000 total organisms — OPT-IN only; never default

Reporting rules
---------------
* Emits machine-readable JSON.
* Distinguishes measured results from unmeasured scale targets.
* Never reports success for failed, skipped, or partial runs.
* CUDA is optional; CPU is fully supported.
* Does not conceal evaluation failures with sequential fallback.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore

from genesis import (
    Ecosystem,
    EcosystemConfig,
    EnvironmentRegime,
    ObservationAPI,
)


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------

PROFILES: Dict[str, Dict[str, Any]] = {
    "smoke": {
        "islands": 2,
        "pop_per_island": 16,
        "generations": 2,
        "migration_interval": 1,
        "migration_rate": 0.1,
        "eval_episodes": 1,
        "eval_horizon": 4,
        "checkpoint_interval": 1,
        "scale_label": "smoke",
        "measured_default": True,
    },
    "development": {
        "islands": 2,
        "pop_per_island": 500,
        "generations": 3,
        "migration_interval": 1,
        "migration_rate": 0.05,
        "eval_episodes": 1,
        "eval_horizon": 6,
        "checkpoint_interval": 2,
        "scale_label": "development",
        "measured_default": True,
    },
    "workstation": {
        "islands": 4,
        "pop_per_island": 2500,  # 4 * 2500 = 10_000
        "generations": 3,
        "migration_interval": 1,
        "migration_rate": 0.02,
        "eval_episodes": 1,
        "eval_horizon": 6,
        "checkpoint_interval": 2,
        "scale_label": "workstation",
        "measured_default": False,  # target until a run completes
    },
}

UNMEASURED_UNTIL_RUN = frozenset({"workstation", "heavy", "distributed"})


# ---------------------------------------------------------------------------
# Provenance / resources
# ---------------------------------------------------------------------------

def hardware_report() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "torch": None,
        "cuda_available": False,
        "cuda_version": None,
        "gpu_count": 0,
        "gpu_names": [],
    }
    if torch is not None:
        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = getattr(torch.version, "cuda", None)
        if info["cuda_available"]:
            info["gpu_count"] = torch.cuda.device_count()
            info["gpu_names"] = [
                torch.cuda.get_device_name(i) for i in range(info["gpu_count"])
            ]
    return info


def peak_rss_mb() -> Optional[float]:
    """Best-effort peak resident set size in MiB (POSIX)."""
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        # Linux: ru_maxrss is kilobytes; macOS: bytes
        rss = float(usage.ru_maxrss)
        if sys.platform == "darwin":
            return rss / (1024.0 * 1024.0)
        return rss / 1024.0
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Core qualification run
# ---------------------------------------------------------------------------

def _configure_islands(
    eco: Ecosystem,
    profile: Dict[str, Any],
    seed: int,
) -> None:
    n_islands = int(profile["islands"])
    pop = int(profile["pop_per_island"])
    regimes = [
        EnvironmentRegime(name="stable", catastrophe_probability=0.0),
        EnvironmentRegime(
            name="volatile",
            catastrophe_probability=0.0,
            perturbation_scale=0.2,
        ),
        EnvironmentRegime(name="scarce", resource_level=0.7, catastrophe_probability=0.0),
        EnvironmentRegime(name="novel", catastrophe_probability=0.0),
    ]
    for i in range(n_islands):
        regime = regimes[i % len(regimes)]
        island = eco.add_island(
            f"island_{i}",
            pop_size=pop,
            regime=regime,
            seed=seed + i,
        )
        island.config.eval_episodes = int(profile["eval_episodes"])
        island.config.eval_horizon = int(profile["eval_horizon"])
        island.config.use_vectorized_eval = True
        # Keep mutation light at larger scales
        if pop >= 500:
            island.config.mutation_rate_add_node = 0.01
            island.config.mutation_rate_add_conn = 0.02


def run_qualification(
    profile_name: str,
    *,
    device: str = "cpu",
    seed: int = 42,
    checkpoint_dir: Optional[str] = None,
    max_organisms: Optional[int] = None,
    force_workstation: bool = False,
) -> Dict[str, Any]:
    """
    Execute a full ecosystem qualification lifecycle.

    Returns a JSON-serializable report. ``status`` is one of:
    ``completed``, ``failed``, ``skipped``.
    """
    if profile_name not in PROFILES:
        return {
            "status": "failed",
            "error": f"unknown profile {profile_name!r}",
            "profile": profile_name,
        }

    profile = dict(PROFILES[profile_name])
    total = int(profile["islands"]) * int(profile["pop_per_island"])

    if max_organisms is not None and total > max_organisms:
        return {
            "status": "skipped",
            "reason": (
                f"profile total organisms {total} exceeds --max-organisms={max_organisms}"
            ),
            "profile": profile_name,
            "requested_total_organisms": total,
            "max_organisms": max_organisms,
            "hardware": hardware_report(),
            "measured": False,
            "scale_claim": "target_only",
        }

    if profile_name in UNMEASURED_UNTIL_RUN and not force_workstation and profile_name == "workstation":
        # Still allow explicit invocation; force_workstation is informational.
        # workstation is opt-in via selecting the profile itself.
        pass

    report: Dict[str, Any] = {
        "status": "failed",  # optimistic only after full completion
        "profile": profile_name,
        "scale_label": profile["scale_label"],
        "requested_total_organisms": total,
        "islands": int(profile["islands"]),
        "pop_per_island": int(profile["pop_per_island"]),
        "generations": int(profile["generations"]),
        "seed": seed,
        "device_requested": device,
        "hardware": hardware_report(),
        "measured": False,
        "scale_claim": "target_only",
        "phases": {},
        "timings_s": {},
        "observation": {},
        "checkpoint": {},
        "migration": {},
        "errors": [],
    }

    ckpt_root = checkpoint_dir or str(
        Path("checkpoints/genesis_qualification") / profile_name
    )
    Path(ckpt_root).mkdir(parents=True, exist_ok=True)

    try:
        eco_cfg = EcosystemConfig(
            experiment_id=f"qual_{profile_name}_{seed}",
            migration_rate=float(profile["migration_rate"]),
            migration_interval=int(profile["migration_interval"]),
            device=device,
            checkpoint_dir=ckpt_root,
            checkpoint_interval=int(profile["checkpoint_interval"]),
            retention="full",
            scale=profile["scale_label"] if profile["scale_label"] in EcosystemConfig.SCALE_SIZES else "development",
        )
        eco = Ecosystem(eco_cfg)
        _configure_islands(eco, profile, seed)

        # --- initialization ---
        t0 = time.perf_counter()
        for island in eco.islands.values():
            island.initialize()
        init_s = time.perf_counter() - t0
        report["timings_s"]["initialization"] = init_s
        report["phases"]["initialization"] = {
            "ok": True,
            "total_organisms": eco.total_organisms(),
            "duration_s": init_s,
        }
        if eco.total_organisms() != total:
            raise RuntimeError(
                f"init size mismatch: expected {total}, got {eco.total_organisms()}"
            )

        # --- evolution + migration ---
        gen_times: List[float] = []
        migration_count_before = len(eco.migration_log)
        for g in range(int(profile["generations"])):
            t_g = time.perf_counter()
            eco.step()
            gen_times.append(time.perf_counter() - t_g)

        report["timings_s"]["generations"] = gen_times
        report["timings_s"]["mean_generation"] = (
            sum(gen_times) / len(gen_times) if gen_times else 0.0
        )
        total_org_steps = total * int(profile["generations"])
        wall_gen = sum(gen_times)
        report["timings_s"]["evolution_wall"] = wall_gen
        report["organisms_per_second"] = (
            (total_org_steps / wall_gen) if wall_gen > 0 else 0.0
        )
        report["phases"]["evolution"] = {
            "ok": True,
            "generation": eco.generation,
            "total_organisms": eco.total_organisms(),
        }

        migrations = eco.migration_log[migration_count_before:]
        report["migration"] = {
            "events": len(migrations),
            "total_migrants": sum(m.count for m in migrations),
            "log_tail": [m.to_dict() for m in migrations[-5:]],
        }
        report["phases"]["migration"] = {
            "ok": True,
            "events": len(migrations),
        }

        # --- observation API ---
        api = ObservationAPI()
        api.attach(eco)
        overview = api.get_overview()
        telemetry = api.telemetry()
        report["observation"] = {
            "total_organisms": overview.get("total_organisms"),
            "island_count": overview.get("island_count"),
            "generation": overview.get("generation"),
            "telemetry_organisms": telemetry.get("total_organisms"),
            "api_version": overview.get("api_version"),
        }
        if overview.get("total_organisms") != eco.total_organisms():
            raise RuntimeError("observation overview organism count mismatch")
        report["phases"]["observation"] = {"ok": True}

        # --- checkpoint create ---
        t_ck = time.perf_counter()
        ck_path = eco.save_ecosystem(notes=f"qualification:{profile_name}")
        ck_write_s = time.perf_counter() - t_ck
        ck_size = Path(ck_path).stat().st_size if Path(ck_path).exists() else 0
        report["checkpoint"]["write_path"] = str(ck_path)
        report["checkpoint"]["write_duration_s"] = ck_write_s
        report["checkpoint"]["size_bytes"] = ck_size
        report["timings_s"]["checkpoint_write"] = ck_write_s
        report["phases"]["checkpoint_write"] = {"ok": True, "size_bytes": ck_size}

        # Snapshot identity before restore
        pre_gen = eco.generation
        pre_ids = {
            name: sorted(o.id for o in island.pop.organisms)
            for name, island in eco.islands.items()
        }
        pre_total = eco.total_organisms()

        # --- checkpoint restore ---
        t_rs = time.perf_counter()
        restored = Ecosystem.load_ecosystem(ck_path)
        restore_s = time.perf_counter() - t_rs
        report["checkpoint"]["restore_duration_s"] = restore_s
        report["timings_s"]["checkpoint_restore"] = restore_s

        if restored.generation != pre_gen:
            raise RuntimeError(
                f"restore generation mismatch: {restored.generation} != {pre_gen}"
            )
        if restored.total_organisms() != pre_total:
            raise RuntimeError(
                f"restore size mismatch: {restored.total_organisms()} != {pre_total}"
            )
        for name, ids in pre_ids.items():
            if name not in restored.islands:
                raise RuntimeError(f"missing island after restore: {name}")
            got = sorted(o.id for o in restored.islands[name].pop.organisms)
            if got != ids:
                raise RuntimeError(f"organism identity mismatch on island {name}")

        # Resume one generation on restored ecosystem
        restored.step()
        report["checkpoint"]["resume_generation"] = restored.generation
        report["checkpoint"]["resume_organisms"] = restored.total_organisms()
        if restored.generation != pre_gen + 1:
            raise RuntimeError("resume did not advance generation")
        report["phases"]["checkpoint_restore"] = {"ok": True}
        report["phases"]["resume"] = {"ok": True}

        # Memory
        rss = peak_rss_mb()
        report["peak_memory_mb"] = rss

        # Success only if every phase completed
        required_phases = (
            "initialization",
            "evolution",
            "migration",
            "observation",
            "checkpoint_write",
            "checkpoint_restore",
            "resume",
        )
        if all(report["phases"].get(p, {}).get("ok") for p in required_phases):
            report["status"] = "completed"
            report["measured"] = True
            report["scale_claim"] = "measured"
        else:
            report["status"] = "failed"
            report["errors"].append("incomplete phases")
            report["measured"] = False
            report["scale_claim"] = "target_only"

    except Exception as exc:
        report["status"] = "failed"
        report["measured"] = False
        report["scale_claim"] = "target_only"
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc()

    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Genesis ecosystem workstation qualification harness"
    )
    parser.add_argument(
        "--profile",
        choices=list(PROFILES.keys()),
        default="smoke",
        help="Qualification profile (default: smoke for CI)",
    )
    parser.add_argument("--device", default="cpu", help="cpu | cuda | auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", default="")
    parser.add_argument(
        "--max-organisms",
        type=int,
        default=0,
        help="Resource safeguard: skip if profile total exceeds this (0 = no limit)",
    )
    parser.add_argument("--out", default="", help="Write JSON report to path")
    parser.add_argument(
        "--allow-workstation",
        action="store_true",
        help="Acknowledge opt-in for workstation (10k) profile",
    )
    args = parser.parse_args(argv)

    if args.profile == "workstation" and not args.allow_workstation:
        print(
            "NOTE: workstation (10,000 organisms) is opt-in. "
            "Re-run with --allow-workstation to execute. "
            "Until measured, it remains a scale TARGET only.",
            file=sys.stderr,
        )
        report = {
            "status": "skipped",
            "reason": "workstation requires --allow-workstation",
            "profile": "workstation",
            "requested_total_organisms": (
                PROFILES["workstation"]["islands"]
                * PROFILES["workstation"]["pop_per_island"]
            ),
            "measured": False,
            "scale_claim": "target_only",
            "hardware": hardware_report(),
        }
        text = json.dumps(report, indent=2)
        print(text)
        if args.out:
            Path(args.out).write_text(text)
        return 2

    max_org = args.max_organisms if args.max_organisms > 0 else None
    report = run_qualification(
        args.profile,
        device=args.device,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir or None,
        max_organisms=max_org,
        force_workstation=args.allow_workstation,
    )
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
        print(f"Wrote {args.out}", file=sys.stderr)

    if report.get("status") == "completed":
        return 0
    if report.get("status") == "skipped":
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
