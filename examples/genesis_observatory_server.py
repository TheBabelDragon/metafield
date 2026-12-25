#!/usr/bin/env python3
"""
Launch Genesis Observatory with a live multi-island ecosystem.

Usage:
  python examples/genesis_observatory_server.py --pop 40 --port 8765
  # Open http://127.0.0.1:8765/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genesis import Ecosystem, EcosystemConfig, ObservationAPI
from genesis.observatory import ObservatoryServer


def main():
    parser = argparse.ArgumentParser(description="Genesis Observatory server")
    parser.add_argument("--islands", type=int, default=2)
    parser.add_argument("--pop", type=int, default=40, help="Organisms per island")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--warmup", type=int, default=1, help="Generations before serving")
    args = parser.parse_args()

    eco_cfg = EcosystemConfig(
        experiment_id="observatory_live",
        migration_rate=0.05,
        migration_interval=2,
        checkpoint_interval=10,
        scale="development",
        retention="genome",
    )
    eco = Ecosystem(eco_cfg)
    eco.initialize_default(n_islands=args.islands, pop_size=args.pop)
    for island in eco.islands.values():
        island.config.eval_episodes = 2
        island.config.eval_horizon = 8

    if args.warmup > 0:
        print(f"Warmup: {args.warmup} generation(s)…")
        eco.run(args.warmup)

    api = ObservationAPI()
    server = ObservatoryServer(eco, api=api, host=args.host, port=args.port)
    url = server.start(background=False)
    print(f"Observatory at {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
