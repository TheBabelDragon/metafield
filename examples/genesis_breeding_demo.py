#!/usr/bin/env python3
"""
MetaField Genesis v0.1 — 100-organism, 10-generation breeding demonstration.

Two parental specializations (predictor / adapter) interbreed; offspring
inherit structural genes, parameters, and traits from both parents.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genesis import GenesisConfig, Population


def main():
    parser = argparse.ArgumentParser(description="MetaField Genesis breeding demo")
    parser.add_argument("--pop", type=int, default=100, help="Population size")
    parser.add_argument("--gens", type=int, default=10, help="Generations")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument("--out", type=str, default="", help="Write JSON report path")
    args = parser.parse_args()

    cfg = GenesisConfig(
        population_size=args.pop,
        generations=args.gens,
        seed=args.seed,
        eval_episodes=3,
        eval_horizon=12,
    )
    pop = Population(cfg)
    print("=== MetaField Genesis v0.1 Breeding Demo ===")
    print(f"population={cfg.population_size} generations={cfg.generations} seed={cfg.seed}")
    print("Initializing with predictor + adapter specializations …")
    pop.initialize(specializations=["predictor", "adapter"])
    print(pop.summary())
    print()

    reports = []
    for g in range(cfg.generations):
        report = pop.step()
        reports.append(report)
        print(
            f"Gen {report.generation:2d} | best={report.best_fitness:.4f} "
            f"mean={report.mean_fitness:.4f} med={report.median_fitness:.4f} | "
            f"spp={report.species_count} div={report.genetic_diversity:.3f} | "
            f"hybrids={report.hybrid_count} muts={report.mutation_events} | "
            f"traits pred={report.trait_frequencies.get('prediction_bias', 0):.2f} "
            f"expl={report.trait_frequencies.get('exploration', 0):.2f}"
        )

    print()
    print("=== Final Summary ===")
    print(pop.summary())

    hybrids = pop.find_hybrids()
    print(f"\nHybrid offspring in final population: {len(hybrids)}")
    if hybrids:
        h = max(hybrids, key=lambda o: o.adjusted_fitness)
        print(f"  Best hybrid id={h.id[:12]}… fit={h.adjusted_fitness:.4f}")
        print(f"  Parents: {h.parent_ids}")
        print(f"  Inheritance: {h.ancestry.inheritance_notes}")
        print(f"  Traits: { {k: (v.allele, round(v.value, 3)) for k, v in h.genome.traits.items()} }")
        print(f"  Nodes={len(h.genome.nodes)} Conns={len(h.genome.connections)}")

    best = max(pop.organisms, key=lambda o: o.adjusted_fitness)
    print(f"\nBest organism lineage:")
    print(f"  id={best.id}")
    print(f"  generation={best.generation} parents={best.parent_ids}")
    print(f"  fitness vector: {best.fitness.to_dict() if best.fitness else None}")
    print(f"  structural hash: {best.genome.structural_hash()}")

    if args.out:
        payload = {
            "config": cfg.to_dict(),
            "reports": [r.to_dict() for r in reports],
            "final_best": best.to_dict(),
            "hybrid_count": len(hybrids),
        }
        Path(args.out).write_text(json.dumps(payload, indent=2))
        print(f"\nWrote report → {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
