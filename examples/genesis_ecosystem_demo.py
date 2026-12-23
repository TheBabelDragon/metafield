#!/usr/bin/env python3
"""Multi-island evolutionary ecosystem demonstration with migration and observation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genesis import Ecosystem, EcosystemConfig, ObservationAPI


def main():
    parser = argparse.ArgumentParser(description="Genesis multi-population ecosystem demo")
    parser.add_argument("--islands", type=int, default=2)
    parser.add_argument("--pop", type=int, default=50, help="Organisms per island")
    parser.add_argument("--gens", type=int, default=5)
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/genesis_demo")
    args = parser.parse_args()

    eco_cfg = EcosystemConfig(
        experiment_id="demo_ecosystem",
        migration_rate=0.05,
        migration_interval=2,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_interval=max(1, args.gens // 2),
        scale="development",
        retention="genome",
    )
    eco = Ecosystem(eco_cfg)
    eco.initialize_default(n_islands=args.islands, pop_size=args.pop)

    for island in eco.islands.values():
        island.config.eval_episodes = 2
        island.config.eval_horizon = 8
        island.vectorized.config = island.config

    api = ObservationAPI()
    api.attach(eco)

    print("=== Genesis Ecosystem Demo ===")
    print(f"islands={args.islands} pop/island={args.pop} gens={args.gens}")

    history = []
    for g in range(args.gens):
        report = eco.step()
        history.append(report)
        overview = api.refresh()
        parts = []
        for name, snap in overview.get("islands", {}).items():
            parts.append(
                f"{name}: n={snap['size']} best={snap['best_fitness']:.4f} "
                f"div={snap['genetic_diversity']:.3f} spp={snap['species_count']}"
            )
        print(f"Gen {eco.generation:3d} | " + " | ".join(parts))
        if report.get("migrations"):
            for m in report["migrations"]:
                print(f"       migration {m['source_pop']}\u2192{m['target_pop']} x{m['count']}")

    print("\n=== Final overview ===")
    final = api.get_overview()
    print(f"total organisms: {final['total_organisms']}")
    print(f"migrations logged: {len(eco.migration_log)}")
    for name, snap in final.get("islands", {}).items():
        print(f"  {name}: best={snap['best_fitness']:.4f} mean={snap['mean_fitness']:.4f}")

    if args.out:
        payload = {"history": history, "final": final, "migrations": [m.to_dict() for m in eco.migration_log]}
        Path(args.out).write_text(json.dumps(payload, indent=2, default=str))
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
