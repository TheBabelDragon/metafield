# MetaField Genesis \u2014 Massive Evolutionary Ecosystem & Observatory

## Overview

Genesis v0.2 transforms the v0.1 sequential breeding demonstration into a
**scalable, persistent, instrumented evolutionary simulation platform** with a
scientific observatory.

This is an **engine-first** implementation: the simulation core, persistence,
and observation layers are independently testable. The observatory consumes the
versioned observation API and never couples to internal engine objects.

## Architecture

```
genesis/
  vectorized.py      # Batched tensor fitness evaluation (CPU / CUDA)
  checkpoint.py      # Checkpoint / resume / retention policies
  ecosystem.py       # Multi-island populations, migration, regimes, branching
  observation/       # Versioned observation API (events + snapshots)
  observatory/       # Interactive scientific dashboard (stdlib HTTP + Web UI)
  population.py      # Existing Population (optional vectorized eval)
```

## Scale targets

| Scale        | Organisms   | Notes                                      |
|--------------|-------------|--------------------------------------------|
| Development  | 1,000       | Default local experimentation              |
| Workstation  | 10,000      | Requires measured benchmark                |
| Heavy        | 100,000     | Opt-in; memory-bound                       |
| Distributed  | 1,000,000+  | Design target; needs BabelStack workers    |

**Never claim a scale is supported without a benchmark.**

```bash
python examples/genesis_scale_benchmark.py --scale smoke
python examples/genesis_scale_benchmark.py --scale development --device auto
```

## Measured benchmarks (agent host, CPU)

| Scale       | Device | orgs/s | wall_s | Notes                          |
|-------------|--------|--------|--------|--------------------------------|
| smoke 32    | cpu    | 90.2   | 0.35   | episodes=2 horizon=8           |
| development | cpu    | 296.1  | 3.38   | 1000 orgs, episodes=1 horizon=6|
| workstation | \u2014      | \u2014      | \u2014      | run on target hardware         |
| heavy       | \u2014      | \u2014      | \u2014      | opt-in; memory-bound           |

## Commands

```bash
python examples/genesis_breeding_demo.py --pop 100 --gens 10 --seed 42
python examples/genesis_ecosystem_demo.py --islands 2 --pop 50 --gens 5
python examples/genesis_scale_benchmark.py --all-safe --device auto
python examples/genesis_observatory_server.py --pop 40 --port 8765
python -m pytest tests/test_genesis.py tests/test_genesis_massive.py -q
```

## Design constraints

- Existing Genesis public interfaces preserved.
- Existing tests not removed.
- No fabricated benchmark numbers.
- No placeholder data in the live observatory.
- Simulation, observation, persistence, rendering independently testable.
- Modular for eventual distributed execution across BabelStack.
