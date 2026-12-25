"""
Genome representation for MetaField Genesis.

NEAT-inspired structural + parametric + trait inheritance with
stable innovation identifiers. Default topology is acyclic feed-forward;
recurrent/cyclic genomes are supported only with explicit recurrent evaluation semantics.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Any, Set
from enum import Enum
import hashlib
import json
import random

import torch


class NodeType(str, Enum):
    INPUT = "input"
    HIDDEN = "hidden"
    OUTPUT = "output"
    BIAS = "bias"


class Activation(str, Enum):
    LINEAR = "linear"
    RELU = "relu"
    TANH = "tanh"
    SIGMOID = "sigmoid"
    GELU = "gelu"


class TraitMode(str, Enum):
    DOMINANT = "dominant"
    RECESSIVE = "recessive"
    QUANTITATIVE = "quantitative"


@dataclass
class NodeGene:
    innovation: int
    node_id: int
    node_type: NodeType
    activation: Activation = Activation.TANH
    enabled: bool = True

    def copy(self) -> "NodeGene":
        return NodeGene(self.innovation, self.node_id, self.node_type, self.activation, self.enabled)

    def to_dict(self) -> Dict[str, Any]:
        return {"innovation": self.innovation, "node_id": self.node_id,
                "node_type": self.node_type.value, "activation": self.activation.value, "enabled": self.enabled}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "NodeGene":
        return cls(d["innovation"], d["node_id"], NodeType(d["node_type"]),
                   Activation(d.get("activation", "tanh")), d.get("enabled", True))


@dataclass
class ConnectionGene:
    innovation: int
    in_node: int
    out_node: int
    weight: float
    enabled: bool = True

    def copy(self) -> "ConnectionGene":
        return ConnectionGene(self.innovation, self.in_node, self.out_node, self.weight, self.enabled)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ConnectionGene":
        return cls(**d)


@dataclass
class TraitGene:
    name: str
    value: float
    mode: TraitMode = TraitMode.QUANTITATIVE
    allele: str = "A"
    enabled: bool = True

    def copy(self) -> "TraitGene":
        return TraitGene(self.name, self.value, self.mode, self.allele, self.enabled)

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "value": self.value, "mode": self.mode.value,
                "allele": self.allele, "enabled": self.enabled}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TraitGene":
        return cls(d["name"], d["value"], TraitMode(d.get("mode", "quantitative")),
                   d.get("allele", "A"), d.get("enabled", True))


class InnovationTracker:
    def __init__(self, start: int = 0):
        self._next = start
        self._conn_history: Dict[Tuple[int, int], int] = {}
        self._node_history: Dict[int, int] = {}

    def next(self) -> int:
        n = self._next
        self._next += 1
        return n

    def get_connection_innovation(self, in_node: int, out_node: int) -> int:
        key = (in_node, out_node)
        if key not in self._conn_history:
            self._conn_history[key] = self.next()
        return self._conn_history[key]

    def get_node_innovation(self, parent_conn_innov: int) -> int:
        if parent_conn_innov not in self._node_history:
            self._node_history[parent_conn_innov] = self.next()
        return self._node_history[parent_conn_innov]

    def state_dict(self) -> Dict[str, Any]:
        return {"next": self._next,
                "conn_history": {f"{k[0]}_{k[1]}": v for k, v in self._conn_history.items()},
                "node_history": dict(self._node_history)}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self._next = d["next"]
        self._conn_history = {tuple(map(int, k.split("_"))): v for k, v in d["conn_history"].items()}
        self._node_history = {int(k): v for k, v in d["node_history"].items()}


@dataclass
class Genome:
    nodes: Dict[int, NodeGene] = field(default_factory=dict)
    connections: Dict[int, ConnectionGene] = field(default_factory=dict)
    traits: Dict[str, TraitGene] = field(default_factory=dict)
    fitness_history: List[float] = field(default_factory=list)
    generation: int = 0
    species_id: Optional[int] = None

    @classmethod
    def create_minimal(cls, input_size: int, output_size: int, innov: InnovationTracker,
                       rng: random.Random, specialization: Optional[str] = None) -> "Genome":
        g = cls()
        node_id = 0
        bias = NodeGene(innov.next(), node_id, NodeType.BIAS, Activation.LINEAR)
        g.nodes[node_id] = bias
        node_id += 1
        input_ids = []
        for _ in range(input_size):
            g.nodes[node_id] = NodeGene(innov.next(), node_id, NodeType.INPUT, Activation.LINEAR)
            input_ids.append(node_id)
            node_id += 1
        output_ids = []
        for _ in range(output_size):
            g.nodes[node_id] = NodeGene(innov.next(), node_id, NodeType.OUTPUT, Activation.TANH)
            output_ids.append(node_id)
            node_id += 1
        for src in [bias.node_id] + input_ids:
            for dst in output_ids:
                iid = innov.get_connection_innovation(src, dst)
                g.connections[iid] = ConnectionGene(iid, src, dst, rng.gauss(0.0, 0.5))
        g.traits["prediction_bias"] = TraitGene("prediction_bias", 0.5)
        g.traits["exploration"] = TraitGene("exploration", 0.3)
        g.traits["energy_efficiency"] = TraitGene("energy_efficiency", 0.5)
        if specialization == "predictor":
            g.traits["prediction_bias"].value = 0.9
            g.traits["prediction_bias"].mode = TraitMode.DOMINANT
            g.traits["prediction_bias"].allele = "P"
            g.traits["specialization"] = TraitGene("specialization", 1.0, TraitMode.DOMINANT, "predictor")
        elif specialization == "adapter":
            g.traits["exploration"].value = 0.85
            g.traits["exploration"].mode = TraitMode.DOMINANT
            g.traits["exploration"].allele = "A"
            g.traits["specialization"] = TraitGene("specialization", 1.0, TraitMode.DOMINANT, "adapter")
        else:
            g.traits["specialization"] = TraitGene("specialization", 0.0, TraitMode.QUANTITATIVE, "general")
        return g

    def copy(self) -> "Genome":
        return Genome(
            nodes={k: v.copy() for k, v in self.nodes.items()},
            connections={k: v.copy() for k, v in self.connections.items()},
            traits={k: v.copy() for k, v in self.traits.items()},
            fitness_history=list(self.fitness_history),
            generation=self.generation, species_id=self.species_id,
        )

    def next_node_id(self) -> int:
        return 0 if not self.nodes else max(self.nodes.keys()) + 1

    def enabled_connections(self) -> List[ConnectionGene]:
        return [c for c in self.connections.values() if c.enabled]

    def structural_hash(self) -> str:
        parts = []
        for n in sorted(self.nodes.values(), key=lambda x: x.node_id):
            if n.enabled:
                parts.append(f"N{n.node_id}:{n.node_type.value}:{n.activation.value}")
        for c in sorted(self.connections.values(), key=lambda x: x.innovation):
            if c.enabled:
                parts.append(f"C{c.innovation}:{c.in_node}->{c.out_node}")
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]

    def parametric_hash(self) -> str:
        parts = [self.structural_hash()]
        for c in sorted(self.connections.values(), key=lambda x: x.innovation):
            parts.append(f"{c.innovation}:{c.weight:.6f}:{c.enabled}")
        for t in sorted(self.traits.values(), key=lambda x: x.name):
            parts.append(f"{t.name}:{t.value:.4f}:{t.allele}")
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return {"nodes": {str(k): v.to_dict() for k, v in self.nodes.items()},
                "connections": {str(k): v.to_dict() for k, v in self.connections.items()},
                "traits": {k: v.to_dict() for k, v in self.traits.items()},
                "fitness_history": self.fitness_history, "generation": self.generation,
                "species_id": self.species_id}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Genome":
        return cls(
            nodes={int(k): NodeGene.from_dict(v) for k, v in d["nodes"].items()},
            connections={int(k): ConnectionGene.from_dict(v) for k, v in d["connections"].items()},
            traits={k: TraitGene.from_dict(v) for k, v in d["traits"].items()},
            fitness_history=list(d.get("fitness_history", [])),
            generation=d.get("generation", 0), species_id=d.get("species_id"),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "Genome":
        return cls.from_dict(json.loads(s))

    def has_cycle(self) -> bool:
        try:
            self.topological_order()
            return False
        except ValueError:
            return True

    def topological_order(self) -> List[int]:
        nodes = list(self.nodes.keys())
        if not nodes:
            return []
        indeg = {n: 0 for n in nodes}
        adj: Dict[int, List[int]] = {n: [] for n in nodes}
        for c in self.connections.values():
            if not c.enabled:
                continue
            if c.in_node not in indeg or c.out_node not in indeg:
                continue
            adj[c.in_node].append(c.out_node)
            indeg[c.out_node] += 1
        type_rank = {NodeType.BIAS: 0, NodeType.INPUT: 1, NodeType.HIDDEN: 2, NodeType.OUTPUT: 3}
        queue = sorted([n for n, d in indeg.items() if d == 0],
                      key=lambda n: (type_rank.get(self.nodes[n].node_type, 9), n))
        order: List[int] = []
        while queue:
            n = queue.pop(0)
            order.append(n)
            for nxt in adj[n]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    queue.append(nxt)
                    queue.sort(key=lambda x: (type_rank.get(self.nodes[x].node_type, 9), x))
        if len(order) != len(nodes):
            raise ValueError("Genome contains a cycle among enabled connections")
        return order

    def validate_and_repair_topology(self, feed_forward: bool = True) -> List[str]:
        events: List[str] = []
        for innov_id in list(self.connections.keys()):
            c = self.connections[innov_id]
            if c.in_node not in self.nodes or c.out_node not in self.nodes:
                del self.connections[innov_id]
                events.append(f"drop_dangling:{innov_id}")
        if feed_forward:
            guard = 0
            while self.has_cycle() and guard < len(self.connections) + 2:
                guard += 1
                enabled = sorted([c for c in self.connections.values() if c.enabled],
                                 key=lambda c: -c.innovation)
                if not enabled:
                    break
                repaired = False
                for c in enabled:
                    c.enabled = False
                    if not self.has_cycle():
                        events.append(f"disable_cycle:{c.innovation}")
                        repaired = True
                        break
                    c.enabled = True
                if not repaired:
                    enabled[0].enabled = False
                    events.append(f"disable_cycle:{enabled[0].innovation}")
        return events

    def express_network(self, device: str = "cpu") -> "NeuralPhenotype":
        return NeuralPhenotype(self, device=device)


class NeuralPhenotype(torch.nn.Module):
    def __init__(self, genome: Genome, device: str = "cpu"):
        super().__init__()
        self.genome = genome
        self.device = device
        self.node_ids = sorted(genome.nodes.keys())
        self.id_to_idx = {nid: i for i, nid in enumerate(self.node_ids)}
        n = len(self.node_ids)
        self.register_buffer("W", torch.zeros(n, n, device=device))
        self.enabled_mask = torch.zeros(n, n, dtype=torch.bool, device=device)
        for c in genome.connections.values():
            if c.enabled and c.in_node in self.id_to_idx and c.out_node in self.id_to_idx:
                i = self.id_to_idx[c.in_node]
                j = self.id_to_idx[c.out_node]
                self.W[j, i] = c.weight
                self.enabled_mask[j, i] = True
        self.activations = {nid: genome.nodes[nid].activation for nid in self.node_ids}
        self.input_ids = [nid for nid, ng in genome.nodes.items() if ng.node_type == NodeType.INPUT]
        self.output_ids = [nid for nid, ng in genome.nodes.items() if ng.node_type == NodeType.OUTPUT]
        self.bias_ids = [nid for nid, ng in genome.nodes.items() if ng.node_type == NodeType.BIAS]
        self.hidden_ids = [nid for nid, ng in genome.nodes.items() if ng.node_type == NodeType.HIDDEN]
        self.is_recurrent = False
        self.recurrent_steps = 1
        try:
            self.eval_order = genome.topological_order()
        except ValueError:
            # Explicit recurrent semantics: do NOT silently substitute a single sorted-node pass.
            # Use a fixed activation relaxation schedule over enabled edges.
            self.is_recurrent = True
            self.recurrent_steps = max(2, len(self.hidden_ids) + 2)
            # Deterministic order for recurrent relaxation: bias, inputs, hidden (by id), outputs (by id)
            self.eval_order = (
                list(self.bias_ids)
                + list(self.input_ids)
                + sorted(self.hidden_ids)
                + sorted(self.output_ids)
            )

    def _act(self, x: torch.Tensor, act: Activation) -> torch.Tensor:
        if act == Activation.LINEAR:
            return x
        if act == Activation.RELU:
            return torch.relu(x)
        if act == Activation.TANH:
            return torch.tanh(x)
        if act == Activation.SIGMOID:
            return torch.sigmoid(x)
        if act == Activation.GELU:
            return torch.nn.functional.gelu(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze = False
        if x.dim() == 1:
            x = x.unsqueeze(0)
            squeeze = True
        batch = x.shape[0]
        n = len(self.node_ids)
        state = torch.zeros(batch, n, device=self.device)
        for bid in self.bias_ids:
            state[:, self.id_to_idx[bid]] = 1.0
        for i, iid in enumerate(self.input_ids):
            if i < x.shape[1]:
                state[:, self.id_to_idx[iid]] = x[:, i]

        def _one_pass(st: torch.Tensor) -> torch.Tensor:
            for nid in self.eval_order:
                if nid in self.input_ids or nid in self.bias_ids:
                    continue
                idx = self.id_to_idx[nid]
                incoming = (st * self.W[idx].unsqueeze(0)).sum(dim=1)
                act = self.activations.get(nid, Activation.TANH)
                st = st.clone()
                st[:, idx] = self._act(incoming, act)
            return st

        if not self.is_recurrent:
            state = _one_pass(state)
        else:
            # Explicit recurrent/cyclic evaluation: repeated activation relaxation.
            # Inputs/bias remain clamped each step; hidden/output update jointly.
            for _ in range(self.recurrent_steps):
                # Re-clamp inputs/bias so they are not overwritten by cycles into them
                for bid in self.bias_ids:
                    state[:, self.id_to_idx[bid]] = 1.0
                for i, iid in enumerate(self.input_ids):
                    if i < x.shape[1]:
                        state[:, self.id_to_idx[iid]] = x[:, i]
                state = _one_pass(state)

        out = torch.stack([state[:, self.id_to_idx[oid]] for oid in self.output_ids], dim=1)
        if squeeze:
            out = out.squeeze(0)
        return out

    def parameter_count(self) -> int:
        return int(self.enabled_mask.sum().item())
