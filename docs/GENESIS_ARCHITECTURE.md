# MetaField Genesis v0.1 — Architecture

Breeding-first artificial heredity and neural population engine.

## Goal

Two genuinely different neural organisms can reproduce; their offspring inherit identifiable genetic material from both parents; those offspring can reproduce in subsequent generations; and the resulting population demonstrates measurable, reproducible changes in traits, fitness, and genetic diversity.

## Core Entities

### Genome
- **Node genes** — structural units (input / hidden / output / bias) with activation choice and stable innovation id.
- **Connection genes** — directed weighted links with enable flags and innovation ids.
- **Trait genes** — heritable behavioral parameters with dominant / recessive / quantitative modes.
- Innovation numbers are allocated globally (NEAT-style historical marking).
- Full serialization / deterministic reconstruction.

### Organism
- Stable UUID, genotype + lazily expressed phenotype, generation, parent IDs, AncestryRecord.
- Multi-objective FitnessVector and adjusted scalar for ranking.

### BreedingEngine
- Compatibility distance (excess / disjoint / weight coefficients).
- Crossover of matching, disjoint, and excess genes.
- Trait inheritance respecting dominance and quantitative blending.
- Mutation: weight, add node, add connection, toggle, activation, trait.
- Inbreeding coefficient; configurable penalty.
- Offspring always receive a new unique identity and full parentage metadata.

### SelectionEngine / SpeciationEngine / FitnessEvaluator
- Tournament, elites, fitness sharing, species by compatibility threshold.
- Isolated FieldEnvironment for multi-objective evaluation (no live FieldTick mutation).

## Breeding is recombination

Offspring are not clones with noise. Matching genes are chosen from either parent; structural material from both lineages can appear; traits follow Mendelian-style or quantitative rules; mutation then introduces novelty.

## Demonstration

```bash
python examples/genesis_breeding_demo.py --pop 100 --gens 10 --seed 42
```

## Known limitations (v0.1)

- Phenotype is sequential feed-forward only.
- Shared ancestry depth is shallow.
- Fitness uses a synthetic predictive field.
- Speciation threshold may keep a single species on small nets (configurable).
