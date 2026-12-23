# MetaField Genesis v0.1

Breeding-first artificial heredity and neural population engine.

## Quick start

```bash
python examples/genesis_breeding_demo.py --pop 100 --gens 10 --seed 42
python -m pytest tests/test_genesis.py -q
```

## Architecture

See [GENESIS_ARCHITECTURE.md](GENESIS_ARCHITECTURE.md) for genotype, phenotype, inheritance, crossover, mutation, compatibility, selection, and speciation details.

## Package

```
genesis/
  __init__.py
  config.py
  genome.py       # NodeGene, ConnectionGene, TraitGene, InnovationTracker, NeuralPhenotype
  organism.py     # Organism, AncestryRecord
  breeding.py     # BreedingEngine (crossover, mutation, inbreeding)
  selection.py    # SelectionEngine (tournament, elites)
  speciation.py   # Species, SpeciationEngine
  fitness.py      # FitnessVector, FieldEnvironment, FitnessEvaluator
  population.py   # Population, GenerationReport
```

## Definition of done (v0.1)

- `import genesis` succeeds
- Every exported class exists
- Two-parent breeding works (matching / disjoint / excess genes)
- Heritable material survives across generations
- Species form and evolve
- Fitness evaluation is reproducible and isolated from live FieldTick
- 10-generation demonstration completes
- Tests pass

## Genesis v0.2 — Massive Ecosystem & Observatory

See [GENESIS_MASSIVE.md](GENESIS_MASSIVE.md) for:

- Vectorized / batched fitness evaluation (CPU & CUDA)
- Multi-population ecosystems with migration and environmental regimes
- Checkpointing and resumable experiments
- Versioned observation API
- Interactive Genesis Observatory
- Scale benchmarks and hardware guidance

```bash
python examples/genesis_ecosystem_demo.py --pop 50 --gens 5
python examples/genesis_scale_benchmark.py --scale smoke
python examples/genesis_observatory_server.py --pop 40 --port 8765
python -m pytest tests/test_genesis.py tests/test_genesis_massive.py -q
```
