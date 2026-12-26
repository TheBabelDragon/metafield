# Genesis Massive — scale and ecosystem notes

Genesis v0.2 introduces vectorized fitness evaluation, multi-island ecosystems,
checkpoint/resume with RNG bundles, and the Observatory observation API.

## Vectorized evaluation

- `VectorizedFitnessEvaluator` batches phenotype evaluation on CPU (CUDA optional).
- `use_vectorized_eval=True` is the default for large populations.
- Failures on the vectorized path must surface; sequential evaluation is used only when
  `use_vectorized_eval` is explicitly `False` (or the population is tiny).
- Regression tests deliberately break the vectorized path and assert the
  exception reaches the caller (`tests/test_genesis_correctness.py`).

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

Re-measured 2026-12-25 qualification pass on:

- platform: Linux-6.12.8-x86_64-with-glibc2.39
- python: 3.12.3
- torch: 2.12.0+cu130
- cuda_available: **false** (CPU only; no GPU on this host)
- cpu: x86_64
- full test suite: **155 passed, 4 skipped**

| Scale        | Device | pop | episodes | horizon | wall_s | orgs/s | Status |
|--------------|--------|-----|----------|---------|--------|--------|--------|
| smoke        | cpu    | 32  | 2        | 8       | 0.42   | 77     | measured |
| development  | cpu    | 1000| 2        | 8       | 9.91   | 101    | measured |
| workstation  | —      | 10k | —        | —       | —      | —      | **target only** — not measured |
| heavy        | —      | 100k| —        | —       | —      | —      | **target only** — not measured |
| distributed  | —      | 1M+ | —        | —       | —      | —      | **target only** — needs BabelStack |

These are **measured** results only. Unmeasured scales are targets, never claimed capabilities. Throughput varies with host load; both measurements used the vectorized CPU path.

## Commands

```bash
python examples/genesis_breeding_demo.py --pop 100 --gens 10 --seed 42
python examples/genesis_ecosystem_demo.py --islands 2 --pop 50 --gens 5
python examples/genesis_scale_benchmark.py --all-safe --device auto
python examples/genesis_workstation_qualification.py --profile smoke --device cpu
python examples/genesis_workstation_qualification.py --profile workstation --allow-workstation --device cpu
python examples/genesis_observatory_server.py --pop 40 --port 8765
python -m pytest tests/test_genesis_correctness.py tests/test_genesis.py tests/test_genesis_harness.py tests/test_genesis_massive.py -q
```

## Ecosystem qualification (workstation path)

End-to-end multi-island lifecycle (init → evolve → migrate → observe →
checkpoint → restore → resume) is exercised by
`examples/genesis_workstation_qualification.py`.

| Profile       | Total organisms | Default in CI | Claim until measured |
|---------------|-----------------|---------------|----------------------|
| smoke         | 32              | yes           | measured when run completes |
| development   | 1,000           | opt-in        | measured when run completes |
| workstation   | 10,000          | opt-in + `--allow-workstation` | **target only** until a completed JSON report exists |

Resource safeguard: `--max-organisms N` skips profiles above the limit.
JSON reports set `status` to `completed` | `failed` | `skipped` and never
mark unmeasured scales as supported.

## Design constraints

- Existing Genesis public interfaces preserved.
- Existing tests not removed.
- No fabricated benchmark numbers.
- No placeholder data in the live observatory.
- Simulation, observation, persistence, rendering independently testable.
- Modular for eventual distributed execution across BabelStack.
- No broad exception suppression on the vectorized evaluation path.
