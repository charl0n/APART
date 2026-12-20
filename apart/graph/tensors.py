"""Compact, pickle-free storage of partitioned graphs.

One ``.npz`` file holds all subgraphs of a partition as flat integer arrays:

    counts       [nodes, 12]  events per group as source (0-5) and as target (6-11)
    node_type    [nodes]      0 process, 1 file, 2 network flow, 3 other (StreamSpot: own codes)
    node_key     [nodes]      64-bit hash of the normalised entity name, 0 if unnamed
    node_start   [graphs + 1] first node of each subgraph
    edges        [2, edges]   endpoints, numbered within the subgraph
    edge_weight  [edges]      number of aggregated events
    edge_start   [graphs + 1] first edge of each subgraph
    label        [graphs]     1 if the subgraph holds a malicious entity
    group        [graphs]     StreamSpot scenario, otherwise 0
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data

NODE_TYPES = {"PROCESS": 0, "FILE": 1, "FLOW": 2}
OTHER_TYPE = 3
PROCESS = NODE_TYPES["PROCESS"]

_GUID = re.compile(r"\{?[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\}?")
_HEX = re.compile(r"\b[0-9a-f]{8,}\b")
_NUMBER = re.compile(r"\d+")
_ADDRESS = re.compile(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")
_UNNAMED = {"", "null", "none", "{null}", "unknown", "nan"}


def node_key(node_type: int, name: str | None) -> int:
    """Hash of an entity name with volatile parts (identifiers, numbers, ports) masked."""
    text = str(name).strip().lower() if name is not None else ""
    if text in _UNNAMED:
        return 0
    addresses = _ADDRESS.findall(text) if node_type == NODE_TYPES["FLOW"] else []
    if addresses:
        text = "|".join(sorted(set(addresses)))
    elif node_type == NODE_TYPES["FLOW"]:
        text = _NUMBER.sub("<n>", text)
    else:
        text = _NUMBER.sub("<n>", _HEX.sub("<hex>", _GUID.sub("<guid>", text)))
    digest = hashlib.blake2b(f"{node_type}|{text}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=True)


@dataclass
class SubgraphSet:
    counts: np.ndarray
    node_type: np.ndarray
    node_key: np.ndarray
    node_start: np.ndarray
    edges: np.ndarray
    edge_weight: np.ndarray
    edge_start: np.ndarray
    label: np.ndarray
    group: np.ndarray

    def __len__(self) -> int:
        return len(self.label)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **{field.name: getattr(self, field.name) for field in fields(self)})
        os.replace(temporary, path)

    @classmethod
    def load(cls, path: Path) -> SubgraphSet:
        with np.load(path, allow_pickle=False) as arrays:
            return cls(**{field.name: arrays[field.name] for field in fields(cls)})

    def keys(self, index: int) -> np.ndarray:
        """Distinct name keys of a subgraph."""
        keys = np.unique(self.node_key[self.node_start[index]:self.node_start[index + 1]])
        return keys[keys != 0]

    def samples(self, indices: Sequence[int], type_features: str = "none") -> list[Data]:
        """Selected subgraphs as PyG objects.

        Node features are log(1 + event count). ``type_features`` appends the node type:
        "none", "one_hot" (four columns) or "code" (one column, log(1 + type code)).
        """
        samples = []
        for index in indices:
            nodes = slice(self.node_start[index], self.node_start[index + 1])
            links = slice(self.edge_start[index], self.edge_start[index + 1])
            node_type = torch.from_numpy(self.node_type[nodes].astype(np.int64))
            x = torch.from_numpy(self.counts[nodes].astype(np.float32)).log1p()
            if type_features == "one_hot":
                x = torch.cat((x, torch.nn.functional.one_hot(node_type, OTHER_TYPE + 1).float()), dim=1)
            elif type_features == "code":
                x = torch.cat((x, node_type.float().log1p().unsqueeze(1)), dim=1)
            samples.append(Data(
                x=x,
                edge_index=torch.from_numpy(self.edges[:, links].astype(np.int64)),
                edge_attr=torch.from_numpy(self.edge_weight[links].astype(np.float32)).log1p(),
                node_type=node_type,
            ))
        return samples


def _smallest(values: np.ndarray) -> np.ndarray:
    """Unsigned copy in the smallest sufficient integer type."""
    return values.astype(np.min_scalar_type(int(values.max(initial=0))))


class SubgraphBuilder:
    def __init__(self) -> None:
        self.counts: list[np.ndarray] = []
        self.node_type: list[int] = []
        self.node_key: list[int] = []
        self.edges: list[np.ndarray] = []
        self.edge_weight: list[int] = []
        self.node_start, self.edge_start = [0], [0]
        self.label: list[int] = []
        self.group: list[int] = []

    def __len__(self) -> int:
        return len(self.label)

    def add(
        self,
        counts: Sequence[Sequence[int]],
        node_type: Sequence[int],
        keys: Sequence[int],
        weights: Mapping[tuple[int, int], int],
        malicious: bool,
        group: int = 0,
    ) -> None:
        self.counts.append(np.asarray(counts, dtype=np.int64).reshape(-1, 12))
        self.node_type.extend(node_type)
        self.node_key.extend(keys)
        self.edges.append(np.asarray(list(weights), dtype=np.int64).reshape(-1, 2).T)
        self.edge_weight.extend(weights.values())
        self.node_start.append(len(self.node_type))
        self.edge_start.append(len(self.edge_weight))
        self.label.append(int(malicious))
        self.group.append(group)

    def add_graph(self, graph: nx.DiGraph) -> None:
        index = {node: position for position, node in enumerate(graph)}
        attributes = [graph.nodes[node] for node in graph]
        types = [NODE_TYPES.get(item["type"], OTHER_TYPE) for item in attributes]
        self.add(
            counts=[item["counts"] for item in attributes],
            node_type=types,
            keys=[node_key(kind, item["name"]) for kind, item in zip(types, attributes)],
            weights={(index[source], index[target]): weight for source, target, weight in graph.edges(data="weight")},
            malicious=any(item["malicious"] for item in attributes),
        )

    def finish(self) -> SubgraphSet:
        return SubgraphSet(
            counts=_smallest(np.concatenate(self.counts) if self.counts else np.zeros((0, 12), dtype=np.int64)),
            node_type=np.asarray(self.node_type, dtype=np.uint8),
            node_key=np.asarray(self.node_key, dtype=np.int64),
            node_start=np.asarray(self.node_start, dtype=np.int64),
            edges=_smallest(np.concatenate(self.edges, axis=1) if self.edges else np.zeros((2, 0), dtype=np.int64)),
            edge_weight=_smallest(np.asarray(self.edge_weight, dtype=np.int64)),
            edge_start=np.asarray(self.edge_start, dtype=np.int64),
            label=np.asarray(self.label, dtype=np.uint8),
            group=np.asarray(self.group, dtype=np.uint8),
        )
