"""
Vectorized / batched fitness evaluation for scalable Genesis populations.

Replaces sequential per-organism phenotype evaluation with batched tensor
operations. Supports CPU and CUDA. Designed for equivalence with the
sequential FitnessEvaluator where network topology permits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import math
import time

import torch
import torch.nn.functional as F

from .config import GenesisConfig
from .fitness import FitnessVector, FieldEnvironment
from .genome import Activation, Genome, NodeType
from .organism import Organism


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


@dataclass
class EvalBenchmark:
    population_size: int
    device: str
    wall_seconds: float
    organisms_per_second: float
    peak_memory_mb: float
    episodes: int
    horizon: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "population_size": self.population_size,
            "device": self.device,
            "wall_seconds": round(self.wall_seconds, 4),
            "organisms_per_second": round(self.organisms_per_second, 2),
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            "episodes": self.episodes,
            "horizon": self.horizon,
        }


def _org_episode_seed(org_seed: int, generation: int, ep: int, cfg_seed: int) -> int:
    """Canonical seed for organism × generation × episode (matches FitnessEvaluator)."""
    return (int(org_seed) ^ (generation * 10007) ^ (ep * 17) ^ (cfg_seed * 9176)) % (2**31)


class BatchedPhenotype:
    """Compact representation of many genomes for batched forward passes.

    Feedforward genomes use a single topological pass.
    Cyclic/recurrent genomes use explicit multi-step activation relaxation
    (same semantics as NeuralPhenotype.recurrent_steps), not a silent
    single sorted-node pass.
    """

    def __init__(self, genomes: Sequence[Genome], device: torch.device, input_size: int, output_size: int):
        self.device = device
        self.n = len(genomes)
        self.input_size = input_size
        self.output_size = output_size
        if self.n == 0:
            self.max_nodes = 0
            self.W = torch.zeros(0, 0, 0, device=device)
            self.mask = torch.zeros(0, 0, 0, dtype=torch.bool, device=device)
            self.act_codes = torch.zeros(0, 0, dtype=torch.long, device=device)
            self.input_idx = torch.zeros(0, input_size, dtype=torch.long, device=device)
            self.output_idx = torch.zeros(0, output_size, dtype=torch.long, device=device)
            self.bias_idx = torch.zeros(0, dtype=torch.long, device=device)
            self.eval_orders: List[List[int]] = []
            self.is_recurrent: List[bool] = []
            self.recurrent_steps: List[int] = []
            self._max_order = 0
            self._max_recurrent_steps = 1
            return

        node_maps: List[Dict[int, int]] = []
        max_nodes = 0
        for g in genomes:
            ids = sorted(g.nodes.keys())
            m = {nid: i for i, nid in enumerate(ids)}
            node_maps.append(m)
            max_nodes = max(max_nodes, len(ids))
        self.max_nodes = max_nodes

        W = torch.zeros(self.n, max_nodes, max_nodes, device=device)
        mask = torch.zeros(self.n, max_nodes, max_nodes, dtype=torch.bool, device=device)
        act_map = {Activation.LINEAR: 0, Activation.RELU: 1, Activation.TANH: 2, Activation.SIGMOID: 3, Activation.GELU: 4}
        act_codes = torch.zeros(self.n, max_nodes, dtype=torch.long, device=device)
        input_idx = torch.full((self.n, input_size), -1, dtype=torch.long, device=device)
        output_idx = torch.full((self.n, output_size), -1, dtype=torch.long, device=device)
        bias_idx = torch.full((self.n,), -1, dtype=torch.long, device=device)
        eval_orders: List[List[int]] = []
        is_recurrent: List[bool] = []
        recurrent_steps: List[int] = []

        for bi, g in enumerate(genomes):
            m = node_maps[bi]
            hidden_ids = []
            for nid, ng in g.nodes.items():
                idx = m[nid]
                act_codes[bi, idx] = act_map.get(ng.activation, 2)
                if ng.node_type == NodeType.BIAS:
                    bias_idx[bi] = idx
                if ng.node_type == NodeType.HIDDEN:
                    hidden_ids.append(nid)
            in_list = [nid for nid, ng in g.nodes.items() if ng.node_type == NodeType.INPUT]
            out_list = [nid for nid, ng in g.nodes.items() if ng.node_type == NodeType.OUTPUT]
            for i, nid in enumerate(sorted(in_list)[:input_size]):
                input_idx[bi, i] = m[nid]
            for i, nid in enumerate(sorted(out_list)[:output_size]):
                output_idx[bi, i] = m[nid]
            for c in g.connections.values():
                if not c.enabled or c.in_node not in m or c.out_node not in m:
                    continue
                i, j = m[c.in_node], m[c.out_node]
                W[bi, j, i] = c.weight
                mask[bi, j, i] = True
            try:
                order = g.topological_order()
                eval_orders.append([m[nid] for nid in order if nid in m])
                is_recurrent.append(False)
                recurrent_steps.append(1)
            except ValueError:
                bias_ids = [nid for nid, ng in g.nodes.items() if ng.node_type == NodeType.BIAS]
                order_ids = (
                    [m[nid] for nid in bias_ids if nid in m]
                    + [m[nid] for nid in sorted(in_list) if nid in m]
                    + [m[nid] for nid in sorted(hidden_ids) if nid in m]
                    + [m[nid] for nid in sorted(out_list) if nid in m]
                )
                eval_orders.append(order_ids)
                is_recurrent.append(True)
                recurrent_steps.append(max(2, len(hidden_ids) + 2))

        self.W = W
        self.mask = mask
        self.act_codes = act_codes
        self.input_idx = input_idx
        self.output_idx = output_idx
        self.bias_idx = bias_idx
        self.eval_orders = eval_orders
        self.is_recurrent = is_recurrent
        self.recurrent_steps = recurrent_steps
        self._max_order = max((len(o) for o in eval_orders), default=0)
        self._max_recurrent_steps = max(recurrent_steps) if recurrent_steps else 1

    def forward_batch(self, x: torch.Tensor) -> torch.Tensor:
        if self.n == 0:
            return torch.zeros(0, self.output_size, device=self.device)
        single = x.dim() == 2
        if single:
            x = x.unsqueeze(1)
        N, B, F = x.shape
        state = torch.zeros(N, B, self.max_nodes, device=self.device)

        valid_bias = self.bias_idx >= 0
        if valid_bias.any():
            bi = self.bias_idx[valid_bias]
            state[valid_bias, :, bi] = 1.0
        for fi in range(min(F, self.input_size)):
            idx = self.input_idx[:, fi]
            valid = idx >= 0
            if valid.any():
                rows = torch.arange(N, device=self.device)[valid]
                state[rows, :, idx[valid]] = x[rows, :, fi]

        bias_or_input = torch.zeros(self.n, self.max_nodes, dtype=torch.bool, device=self.device)
        for row in range(self.n):
            b = int(self.bias_idx[row].item())
            if b >= 0:
                bias_or_input[row, b] = True
            for fi in range(self.input_size):
                nidx = int(self.input_idx[row, fi].item())
                if nidx >= 0:
                    bias_or_input[row, nidx] = True

        order_tensor = torch.full((self.n, self._max_order), -1, dtype=torch.long, device=self.device)
        for bi, order in enumerate(self.eval_orders):
            for oi, node_idx in enumerate(order):
                order_tensor[bi, oi] = node_idx

        steps = self._max_recurrent_steps
        for _relax in range(steps):
            if valid_bias.any():
                bi = self.bias_idx[valid_bias]
                state[valid_bias, :, bi] = 1.0
            for fi in range(min(F, self.input_size)):
                idx = self.input_idx[:, fi]
                valid = idx >= 0
                if valid.any():
                    rows = torch.arange(N, device=self.device)[valid]
                    state[rows, :, idx[valid]] = x[rows, :, fi]

            for step in range(self._max_order):
                node_idxs = order_tensor[:, step]
                active = node_idxs >= 0
                if not active.any():
                    continue
                active_idx = torch.where(active)[0]
                keep = []
                keep_ni = []
                for row, node in zip(active_idx.tolist(), node_idxs[active_idx].tolist()):
                    if _relax < self.recurrent_steps[row]:
                        keep.append(row)
                        keep_ni.append(node)
                if not keep:
                    continue
                active_idx = torch.tensor(keep, device=self.device, dtype=torch.long)
                ni = torch.tensor(keep_ni, device=self.device, dtype=torch.long)
                W_a = self.W[active_idx, ni, :] * self.mask[active_idx, ni, :].float()
                s_a = state[active_idx]
                incoming = torch.einsum("abm,am->ab", s_a, W_a)
                acts = self.act_codes[active_idx, ni]
                activated = self._apply_acts(incoming, acts)
                for local, (row, node) in enumerate(zip(active_idx.tolist(), ni.tolist())):
                    if not bias_or_input[row, node]:
                        state[row, :, node] = activated[local]

        outs = torch.zeros(N, B, self.output_size, device=self.device)
        for oi in range(self.output_size):
            idx = self.output_idx[:, oi]
            for row in range(N):
                node = int(idx[row].item())
                if node >= 0:
                    outs[row, :, oi] = state[row, :, node]
        if single:
            outs = outs.squeeze(1)
        return outs

    def _apply_acts(self, x: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        for code, fn in ((0, lambda t: t), (1, torch.relu), (2, torch.tanh), (3, torch.sigmoid), (4, F.gelu)):
            m = codes == code
            if m.any():
                out[m] = fn(x[m])
        return out


class VectorizedFitnessEvaluator:
    """Batched fitness evaluator with optional sharding for large populations.

    Batch path uses the same organism×episode seeds and the same environment
    transition / fitness formulas as FitnessEvaluator. Per-organism torch
    Generators are advanced to match FieldEnvironment.reset + step consumption
    so trajectories align.
    """

    def __init__(self, config: GenesisConfig, device: str = "auto"):
        self.config = config
        self.device = resolve_device(device)
        self.env = FieldEnvironment(input_size=config.input_size, output_size=config.output_size, seed=config.seed)
        self.shard_size = getattr(config, "eval_shard_size", 512)
        self._last_benchmark: Optional[EvalBenchmark] = None

    def evaluate_population(self, organisms: List[Organism], generation: int = 0, sequential_fallback: bool = False) -> List[FitnessVector]:
        if not organisms:
            return []
        if sequential_fallback or len(organisms) <= 4:
            return self._evaluate_sequential(organisms, generation)
        results: List[Optional[FitnessVector]] = [None] * len(organisms)
        shard = max(1, self.shard_size)
        for start in range(0, len(organisms), shard):
            chunk = organisms[start : start + shard]
            fvs = self._evaluate_batch(chunk, generation)
            for i, fv in enumerate(fvs):
                results[start + i] = fv
                organisms[start + i].fitness = fv
                organisms[start + i].adjusted_fitness = fv.scalar(self.config.fitness_weights)
        return [r for r in results if r is not None]

    def _evaluate_sequential(self, organisms: List[Organism], generation: int) -> List[FitnessVector]:
        from .fitness import FitnessEvaluator
        seq = FitnessEvaluator(self.config)
        return [seq.evaluate(org, generation) for org in organisms]

    def _make_aligned_generator(self, seed: int, advance_draws: int = 1) -> torch.Generator:
        """Generator seeded like FieldEnvironment, advanced past reset noise draws."""
        g = torch.Generator(device="cpu")
        g.manual_seed(int(seed) & 0x7FFFFFFF)
        for _ in range(advance_draws):
            _ = torch.randn(self.config.input_size, generator=g)
        return g

    def _evaluate_batch(self, organisms: List[Organism], generation: int) -> List[FitnessVector]:
        cfg = self.config
        genomes = [o.genome for o in organisms]
        phenotype = BatchedPhenotype(genomes, self.device, cfg.input_size, cfg.output_size)
        n = len(organisms)
        pred_acc = torch.zeros(n, device=self.device)
        stab_acc = torch.zeros(n, device=self.device)
        eff_acc = torch.zeros(n, device=self.device)
        rob_acc = torch.zeros(n, device=self.device)
        adapt_acc = torch.zeros(n, device=self.device)

        for ep in range(cfg.eval_episodes):
            obs_list = []
            gens: List[torch.Generator] = []
            for oi, org in enumerate(organisms):
                seed = _org_episode_seed(org.seed, generation, ep, cfg.seed)
                obs_list.append(self.env.reset(seed))
                gens.append(self._make_aligned_generator(seed, advance_draws=1))
            obs = torch.stack(obs_list).to(self.device)
            pred_errors, energies = [], []
            for t in range(cfg.eval_horizon):
                action = phenotype.forward_batch(obs)
                next_obs = torch.roll(obs, shifts=1, dims=-1) * 0.9
                influence = action.mean(dim=-1, keepdim=True) * 0.15
                noise = torch.stack([
                    torch.randn(cfg.input_size, generator=gens[i]) for i in range(n)
                ]).to(self.device)
                next_obs = next_obs + influence + 0.05 * noise
                target = torch.roll(obs, shifts=1, dims=-1) * 0.9
                dim = min(action.shape[-1], target.shape[-1])
                err = ((action[:, :dim] - target[:, :dim]) ** 2).mean(dim=-1)
                pred_errors.append(err)
                energies.append(action.norm(dim=-1))
                obs = next_obs
            pe = torch.stack(pred_errors, dim=0)
            en = torch.stack(energies, dim=0)
            mean_err, mean_energy = pe.mean(dim=0), en.mean(dim=0)
            stability = 1.0 / (1.0 + pe.std(dim=0).clamp(min=1e-8))
            pred_score = 1.0 / (1.0 + mean_err)
            eff_score = 1.0 / (1.0 + mean_energy)

            obs_list_r = []
            gens_r: List[torch.Generator] = []
            for oi, org in enumerate(organisms):
                seed = _org_episode_seed(org.seed, generation, ep, cfg.seed)
                base = self.env.reset(seed)
                g = self._make_aligned_generator(seed, advance_draws=1)
                pert = cfg.perturbation_scale * torch.randn(cfg.input_size, generator=g)
                obs_list_r.append(base + pert)
                gens_r.append(g)
            obs_r = torch.stack(obs_list_r).to(self.device)
            rob_errors = []
            for t in range(cfg.eval_horizon):
                action = phenotype.forward_batch(obs_r)
                next_obs = torch.roll(obs_r, shifts=1, dims=-1) * 0.9
                influence = action.mean(dim=-1, keepdim=True) * 0.15
                noise = torch.stack([
                    torch.randn(cfg.input_size, generator=gens_r[i]) for i in range(n)
                ]).to(self.device)
                next_obs = next_obs + influence + 0.05 * noise
                target = torch.roll(obs_r, shifts=1, dims=-1) * 0.9
                dim = min(action.shape[-1], target.shape[-1])
                err = ((action[:, :dim] - target[:, :dim]) ** 2).mean(dim=-1)
                rob_errors.append(err)
                obs_r = next_obs
            rob_score = 1.0 / (1.0 + torch.stack(rob_errors).mean(dim=0))

            pred_acc += pred_score
            stab_acc += stability
            eff_acc += eff_score
            rob_acc += rob_score
            adapt_acc += stability * pred_score

        n_ep = float(cfg.eval_episodes)
        pred_acc = pred_acc / n_ep
        stab_acc = stab_acc / n_ep
        eff_acc = eff_acc / n_ep
        rob_acc = rob_acc / n_ep
        adapt_acc = adapt_acc / n_ep
        results = []
        for i, org in enumerate(organisms):
            novelty = 0.5
            if "exploration" in org.genome.traits:
                novelty = 0.3 + 0.7 * org.genome.traits["exploration"].value
            fv = FitnessVector(
                prediction=float(pred_acc[i].item()),
                adaptation=float(adapt_acc[i].item()),
                stability=float(stab_acc[i].item()),
                efficiency=float(eff_acc[i].item()),
                novelty=novelty,
                generalization=float(pred_acc[i].item()),
                robustness=float(rob_acc[i].item()),
            )
            results.append(fv)
        return results

    def benchmark(self, organisms: List[Organism], generation: int = 0) -> EvalBenchmark:
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.evaluate_population(organisms, generation)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
        else:
            peak = 0.0
        elapsed = time.perf_counter() - t0
        n = max(len(organisms), 1)
        bench = EvalBenchmark(
            population_size=n, device=str(self.device), wall_seconds=elapsed,
            organisms_per_second=n / max(elapsed, 1e-9), peak_memory_mb=peak,
            episodes=self.config.eval_episodes, horizon=self.config.eval_horizon,
        )
        self._last_benchmark = bench
        return bench
