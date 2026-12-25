#!/usr/bin/env python3
"""
Benchmark Genesis vectorized evaluation at increasing population sizes.

Reports measured throughput and memory with full hardware/software provenance.
Does not claim unsupported scales. Unmeasured scales remain targets only.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from genesis import GenesisConfig, Population, VectorizedFitnessEvaluator


SCALES = {
    "smoke": 32,
    "development": 1_000,
    "workstation": 10_000,
    # heavy / distributed require substantial hardware — opt-in only; TARGETS not capabilities
    "heavy": 100_000,
}

# Scales that have never been measured on this harness must not be reported as supported.
UNMEASURED_TARGETS = ("workstation", "heavy", "distributed")


def hardware_report() -> dict:
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", None),
        "gpu_count": 0,
        "gpu_names": [],
        "cpu": platform.processor() or platform.machine(),
    }
    if torch.cuda.is_available():
        info["gpu_count"] = torch.cuda.device_count()
        info["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(info["gpu_count"])]
    return info


def run_scale(size: int, device: str, episodes: int, horizon: int) -> dict:
    cfg = GenesisConfig(
        population_size=size,
        eval_episodes=episodes,
        eval_horizon=horizon,
        seed=42,
        use_vectorized_eval=True,
        device=device,
        eval_shard_size=min(512, size),
    )
    # Lighter mutation during init for large pops
    if size >= 1000:
        cfg.mutation_rate_add_node = 0.01
        cfg.mutation_rate_add_conn = 0.02

    print(f"\n=== Scale n={size} device={device} episodes={episodes} horizon={horizon} ===")
    pop = Population(cfg)
    print("Initializing population (genome creation)…")
    pop.initialize()
    print(f"Initialized {len(pop.organisms)} organisms")

    vec = VectorizedFitnessEvaluator(cfg, device=device)
    print("Running vectorized evaluation benchmark…")
    bench = vec.benchmark(pop.organisms, generation=0)
    result = bench.to_dict()
    result["episodes"] = episodes
    result["horizon"] = horizon
    result["requested_device"] = device
    result["resolved_device"] = str(vec.device)
    result["hardware"] = hardware_report()
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description="Genesis scale benchmark")
    parser.add_argument("--scale", choices=list(SCALES.keys()) + ["custom"], default="smoke")
    parser.add_argument("--size", type=int, default=0, help="Custom population size")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--all-safe", action="store_true", help="Run smoke + development")
    args = parser.parse_args()

    print("=== Hardware / software provenance ===")
    print(json.dumps(hardware_report(), indent=2))

    results = []
    if args.all_safe:
        for name in ("smoke", "development"):
            results.append(run_scale(SCALES[name], args.device, args.episodes, args.horizon))
    else:
        size = args.size if args.scale == "custom" else SCALES[args.scale]
        if args.scale in UNMEASURED_TARGETS or size >= 10_000:
            print(
                f"NOTE: scale={args.scale!r} size={size} is a TARGET unless this run completes. "
                "Do not claim support without a measured result on the target hardware."
            )
        if size >= 100_000:
            print("WARNING: heavy scale may exhaust memory. Proceeding as requested.")
        results.append(run_scale(size, args.device, args.episodes, args.horizon))

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
