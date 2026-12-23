#!/usr/bin/env python3
"""
Benchmark Genesis vectorized evaluation at increasing population sizes.

Reports measured throughput and memory. Does not claim unsupported scales.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genesis import GenesisConfig, Population, VectorizedFitnessEvaluator


SCALES = {
    "smoke": 32,
    "development": 1_000,
    "workstation": 10_000,
    # heavy / distributed require substantial hardware — opt-in only
    "heavy": 100_000,
}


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

    results = []
    if args.all_safe:
        for name in ("smoke", "development"):
            results.append(run_scale(SCALES[name], args.device, args.episodes, args.horizon))
    else:
        size = args.size if args.scale == "custom" else SCALES[args.scale]
        if size >= 100_000:
            print("WARNING: heavy scale may exhaust memory. Proceeding as requested.")
        results.append(run_scale(size, args.device, args.episodes, args.horizon))

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
