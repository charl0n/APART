"""Multiple hypersphere centers describing the benign subgraph embeddings."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool

_POOLS = {"mean": global_mean_pool, "max": global_max_pool, "sum": global_add_pool}


def embed_graphs(nodes: torch.Tensor, batch: torch.Tensor, pooling: str, size: int) -> torch.Tensor:
    """Subgraph embeddings; ``pooling`` is one pool or several joined with "+"."""
    return torch.cat([_POOLS[name](nodes, batch, size=size) for name in pooling.split("+")], dim=1)


@dataclass
class Centers:
    values: torch.Tensor  # [centers, dim]
    radii: torch.Tensor  # [centers]
    mean: torch.Tensor  # [dim]
    scale: torch.Tensor  # [dim]

    def distance(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Distance to the nearest center, in units of that center's radius."""
        standardized = (embeddings - self.mean) / self.scale
        return (torch.cdist(standardized, self.values) / self.radii).min(dim=1).values

    def state(self) -> dict[str, torch.Tensor]:
        return {name: value.cpu() for name, value in vars(self).items()}

    @classmethod
    def from_state(cls, state: dict[str, torch.Tensor], device: torch.device) -> Centers:
        return cls(**{name: value.to(device) for name, value in state.items()})


def fit_centers(
    embeddings: np.ndarray,
    count: int,
    seed: int,
    device: torch.device,
    standardize: bool,
    radius_quantile: float | None,
) -> Centers:
    """KMeans centers of the benign embeddings, optionally with one radius per center."""
    if len(embeddings) < count:
        raise ValueError(f"{len(embeddings)} benign subgraphs are too few for {count} centers")
    mean, scale = np.zeros(embeddings.shape[1]), np.ones(embeddings.shape[1])
    if standardize:
        mean, scale = embeddings.mean(axis=0), embeddings.std(axis=0)
        # Nearly constant dimensions are kept as they are instead of being blown up.
        scale = np.where(scale < 1e-3, 1.0, scale)
        embeddings = (embeddings - mean) / scale
    kmeans = KMeans(n_clusters=count, n_init=10, random_state=seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="KMeans is known to have a memory leak on Windows")
        kmeans.fit(embeddings)
    radii = np.ones(count)
    if radius_quantile is not None:
        distances = np.linalg.norm(embeddings - kmeans.cluster_centers_[kmeans.labels_], axis=1)
        for index in range(count):
            radii[index] = max(float(np.quantile(distances[kmeans.labels_ == index], radius_quantile)), 1e-12)
    tensor = lambda values: torch.tensor(values, dtype=torch.float, device=device)
    return Centers(tensor(kmeans.cluster_centers_), tensor(radii), tensor(mean), tensor(scale))
