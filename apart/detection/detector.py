"""The fitted detector: network, benign references and calibration of every component."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from apart.config import ModelConfig
from apart.detection.profiles import BehaviorMemory, CenterDistance, NodeRarity, Profile, Reconstruction
from apart.graph.tensors import PROCESS
from apart.model.centers import Centers, embed_graphs
from apart.model.network import GraphAutoencoder

_FORMAT = 1
_EXACT_MATCH = {"cosine": 1e-5, "chebyshev": 0.0}  # smaller distances are float32 noise
_SAME_ROW = 1e-6


# ------------------------------------------------------------------------------ pooling
def pool_nodes(values: torch.Tensor, batch: torch.Tensor, size: int, pooling: str) -> torch.Tensor:
    """Pool non-negative node values per subgraph; a subgraph without nodes gets zeros."""
    shape = (size, *values.shape[1:])
    if pooling == "max":
        index = batch.view(-1, *[1] * (values.dim() - 1)).expand_as(values)
        return values.new_zeros(shape).scatter_reduce(0, index, values, "amax")
    count = torch.bincount(batch, minlength=size)
    if pooling.startswith("top"):
        k = int(pooling.removeprefix("top"))
        order = values.argsort(descending=True)
        order = order[batch[order].argsort(stable=True)]  # by subgraph, largest value first
        values, batch = values[order], batch[order]
        rank = torch.arange(len(batch), device=batch.device) - (count.cumsum(0) - count)[batch]
        values, count = values * (rank < k), count.clamp(max=k)
    total = values.new_zeros(shape).index_add(0, batch, values)
    if pooling == "sum":
        return total
    return total / count.clamp(min=1).view(-1, *[1] * (values.dim() - 1))


# -------------------------------------------------------------------------- calibration
@dataclass(frozen=True)
class Calibration:
    """Robust standard score against the benign training subgraphs."""

    base: float  # 0: the values are used as they are, otherwise log(1 + value / base)
    median: float
    scale: float

    @classmethod
    def fit(cls, values: np.ndarray, logarithmic: bool = True) -> Calibration:
        base = 0.0
        if logarithmic:
            base = float(np.median(values)) or float(np.mean(values)) or 1.0
            values = np.log1p(values / base)
        median, deviation = float(np.median(values)), float(np.std(values))
        robust = 1.4826 * float(np.median(np.abs(values - median)))
        if logarithmic:
            scale = next((value for value in (robust, deviation) if value > 1e-6), 1.0)
        else:
            scale = max(robust, deviation, 1e-6)
        return cls(base, median, scale)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        if self.base:
            values = np.log1p(values / self.base)
        return (values - self.median) / self.scale


# ----------------------------------------------------------------------- behavior memory
@dataclass
class Memory:
    """Scaled feature vectors of the benign training subgraphs."""

    offset: np.ndarray
    scale: np.ndarray
    references: np.ndarray
    metric: str

    @classmethod
    def fit(cls, vectors: np.ndarray, scaler: str, metric: str) -> Memory:
        if scaler == "standard":
            offset, scale = vectors.mean(axis=0), vectors.std(axis=0)
        else:
            offset, scale = np.zeros(vectors.shape[1], dtype=np.float32), np.abs(vectors).max(axis=0)
        scale = np.where(scale < 1e-12, 1.0, scale).astype(np.float32)
        return cls(offset, scale, np.unique((vectors - offset) / scale, axis=0), metric)

    def nearest(self, vectors: np.ndarray, device: torch.device) -> np.ndarray:
        """Distances to the two nearest references."""
        references = torch.from_numpy(self.references).to(device)
        queries = torch.from_numpy((vectors - self.offset) / self.scale).to(device)
        if self.metric == "cosine":
            references = torch.nn.functional.normalize(references, dim=1)
            queries = torch.nn.functional.normalize(queries, dim=1)
        rows = []
        for block in queries.split(1024):
            best = torch.full((len(block), 2), torch.inf, device=device)
            for chunk in references.split(2048 if self.metric == "cosine" else 512):
                if self.metric == "cosine":
                    distance = 1.0 - block @ chunk.T
                else:
                    distance = (block[:, None] - chunk[None]).abs().amax(dim=2)
                best = torch.cat((best, distance), dim=1).topk(2, dim=1, largest=False).values
            rows.append(best.cpu().numpy())
        return np.concatenate(rows).astype(np.float64)


# --------------------------------------------------------------------------- node rarity
@dataclass
class NameFrequency:
    """In how many benign training subgraphs each entity name occurs."""

    keys: np.ndarray  # sorted
    frequency: np.ndarray
    total: int

    @classmethod
    def fit(cls, keys: Sequence[np.ndarray]) -> NameFrequency:
        unnamed = np.zeros(1, dtype=np.int64)  # key 0 is never a name; it keeps the table non-empty
        names, frequency = np.unique(np.concatenate([unnamed, *keys]), return_counts=True)
        frequency[names == 0] = 0
        return cls(names, frequency, len(keys))

    def rarity(self, keys: Sequence[np.ndarray], training: bool = False) -> np.ndarray:
        """Per subgraph: log(1 + number of unseen names), and the mean rarity of its names.

        A training subgraph does not count as evidence for its own names.
        """
        own = int(training)
        rows = np.zeros((len(keys), 2))
        for row, names in zip(rows, keys):
            if len(names):
                position = np.searchsorted(self.keys, names).clip(max=len(self.keys) - 1)
                count = np.where(self.keys[position] == names, self.frequency[position] - own, 0)
                row[0] = np.log1p(np.sum(count <= 0))
                row[1] = np.mean(-np.log((count + 1) / (self.total - own + 1)))
        return rows


# ------------------------------------------------------------------------------ detector
class Detector:
    def __init__(
        self, profile: Profile, config: ModelConfig, model: GraphAutoencoder, centers: Centers, device: torch.device
    ):
        self.profile, self.config, self.model, self.centers, self.device = profile, config, model, centers, device
        self.memories: dict[int, Memory] = {}
        self.names: NameFrequency | None = None
        self.calibrations: list[list[Calibration]] = []

    def fit(self, samples: list[Data], keys: Sequence[np.ndarray], batch_size: int) -> Detector:
        """Store the benign references and calibrate every component on the training set."""
        raw = self._network_outputs(samples, batch_size)
        for index, component in enumerate(self.profile.components):
            if isinstance(component, BehaviorMemory):
                self.memories[index] = Memory.fit(raw[index], component.scaler, component.metric)
        if any(isinstance(component, NodeRarity) for component in self.profile.components):
            self.names = NameFrequency.fit(keys)
        self.calibrations = []
        for component, columns in zip(self.profile.components, self._deviations(raw, keys, training=True)):
            logarithmic = not isinstance(component, NodeRarity)
            self.calibrations.append([Calibration.fit(column, logarithmic) for column in columns.T])
        return self

    def score(
        self, samples: list[Data], keys: Sequence[np.ndarray], batch_size: int, training: bool = False
    ) -> np.ndarray:
        """Anomaly scores. With ``training``, the samples are training subgraphs, and each is
        compared with the other training subgraphs, as during calibration."""
        raw = self._network_outputs(samples, batch_size)
        total = np.zeros(len(samples))
        for component, columns, calibrations in zip(
            self.profile.components, self._deviations(raw, keys, training=training), self.calibrations
        ):
            standardized = [calibration(column) for calibration, column in zip(calibrations, columns.T)]
            total += component.weight * np.mean(standardized, axis=0)
        return total

    @torch.no_grad()
    def _network_outputs(self, samples: list[Data], batch_size: int) -> dict[int, np.ndarray]:
        """Pooled errors, center distances or pooled features, by component position."""
        self.model.eval()
        outputs: dict[int, list[np.ndarray]] = {
            index: [] for index, item in enumerate(self.profile.components) if not isinstance(item, NodeRarity)
        }
        for data in DataLoader(samples, batch_size=batch_size):
            data = data.to(self.device)
            embedding, decoded = self.model(data)
            error = (data.x - decoded).pow(2).mean(dim=1)
            for index in outputs:
                component = self.profile.components[index]
                if isinstance(component, CenterDistance):
                    pooling = self.profile.objective.graph_pooling
                    values = self.centers.distance(embed_graphs(embedding, data.batch, pooling, data.num_graphs))
                else:
                    nodes = error if isinstance(component, Reconstruction) else data.x
                    batch = data.batch
                    if component.scope == "process":
                        process = data.node_type == PROCESS
                        nodes, batch = nodes[process], batch[process]
                    values = pool_nodes(nodes, batch, data.num_graphs, component.pooling)
                outputs[index].append(values.cpu().numpy())
        return {index: np.concatenate(values) for index, values in outputs.items()}

    def _deviations(self, raw: dict[int, np.ndarray], keys: Sequence[np.ndarray], training: bool) -> list[np.ndarray]:
        """Uncalibrated deviation of every component, [subgraphs, columns]."""
        result = []
        for index, component in enumerate(self.profile.components):
            if isinstance(component, NodeRarity):
                assert self.names is not None
                values = self.names.rarity(keys, training)
            elif isinstance(component, BehaviorMemory):
                nearest = self.memories[index].nearest(raw[index], self.device)
                # A training subgraph is compared with the nearest *other* reference.
                itself = training & (nearest[:, 0] <= _SAME_ROW)
                values = np.where(itself, nearest[:, 1], nearest[:, 0])
                values = np.where(values < _EXACT_MATCH[component.metric], 0.0, values)
            else:
                values = raw[index].astype(np.float64)
            result.append(values.reshape(len(values), -1))
        return result

    # ---------------------------------------------------------------------------- storage
    def save(self, path: Path, information: dict[str, Any]) -> None:
        def arrays(item: Memory | NameFrequency) -> dict[str, Any]:
            return {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in vars(item).items()}

        state = {
            "format": _FORMAT,
            "information": information,
            "config": asdict(self.config),
            "input_dim": self.model.encoder.layers[0].lin_self.in_features,
            "model": {name: value.cpu() for name, value in self.model.state_dict().items()},
            "centers": self.centers.state(),
            "memories": {index: arrays(memory) for index, memory in self.memories.items()},
            "names": arrays(self.names) if self.names else None,
            "calibrations": [[asdict(item) for item in items] for items in self.calibrations],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        torch.save(state, temporary)
        os.replace(temporary, path)

    @classmethod
    def load(cls, path: Path, profile: Profile, device: torch.device) -> tuple[Detector, dict[str, Any]]:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["format"] != _FORMAT:
            raise ValueError(f"{path} has format {state['format']}, expected {_FORMAT}")

        def arrays(item: dict[str, Any]) -> dict[str, Any]:
            return {k: v.numpy() if isinstance(v, torch.Tensor) else v for k, v in item.items()}

        config = ModelConfig(**state["config"])
        model = GraphAutoencoder(state["input_dim"], config).to(device)
        model.load_state_dict(state["model"])
        detector = cls(profile, config, model, Centers.from_state(state["centers"], device), device)
        detector.memories = {index: Memory(**arrays(memory)) for index, memory in state["memories"].items()}
        detector.names = NameFrequency(**arrays(state["names"])) if state["names"] else None
        detector.calibrations = [[Calibration(**item) for item in items] for items in state["calibrations"]]
        return detector, state["information"]
