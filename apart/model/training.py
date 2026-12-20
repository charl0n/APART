"""Two-stage training: autoencoder pretraining, then joint training with the centers.

The number of epochs is fixed in the configuration; no labeled data is used to select an
epoch or a model.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from apart.config import Config
from apart.detection.profiles import Objective
from apart.model.centers import Centers, embed_graphs, fit_centers
from apart.model.network import GraphAutoencoder

logger = logging.getLogger("apart")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def reconstruction_loss(
    data: Data, embedding: torch.Tensor, decoded: torch.Tensor, objective: Objective
) -> torch.Tensor:
    """Feature reconstruction plus a term that keeps connected nodes close to each other."""
    loss = F.mse_loss(decoded, data.x)
    if data.edge_index.numel() == 0:
        return loss

    def squared_distance(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (embedding[source] - embedding[target]).pow(2).sum(dim=1)

    def random_nodes() -> torch.Tensor:
        return torch.randint(0, len(embedding), (data.edge_index.size(1),), device=embedding.device)

    connected = (squared_distance(*data.edge_index) * data.edge_attr).mean()
    unconnected = F.relu(1.0 - squared_distance(random_nodes(), random_nodes())).mean()
    return loss + objective.structure_weight * (connected + objective.negative_weight * unconnected)


class Trainer:
    def __init__(self, config: Config, objective: Objective, device: torch.device):
        self.config, self.objective, self.device = config, objective, device

    def fit(self, samples: list[Data], progress: Callable[[float, str], None]) -> tuple[GraphAutoencoder, Centers]:
        settings = self.config.training
        set_seed(self.config.seed)
        model = GraphAutoencoder(samples[0].x.shape[1], self.config.model).to(self.device)
        shuffled = DataLoader(samples, batch_size=settings.batch_size, shuffle=True)
        ordered = DataLoader(samples, batch_size=settings.batch_size)
        total = settings.pretrain_epochs + settings.joint_epochs

        optimizer = self._optimizer(model, settings.pretrain_lr)
        for epoch in range(settings.pretrain_epochs):
            progress(epoch / total, f"pretraining epoch {epoch + 1}/{settings.pretrain_epochs}")
            loss = self._epoch(model, shuffled, optimizer, centers=None)
            logger.info("pretraining epoch %d/%d: loss %.6f", epoch + 1, settings.pretrain_epochs, loss)
        centers = self._centers(model, ordered)

        set_seed(self.config.seed)  # the joint stage does not depend on the length of pretraining
        optimizer = self._optimizer(model, settings.joint_lr)
        for epoch in range(settings.joint_epochs):
            progress(
                (settings.pretrain_epochs + epoch) / total, f"joint training epoch {epoch + 1}/{settings.joint_epochs}"
            )
            loss = self._epoch(model, shuffled, optimizer, centers)
            logger.info("joint training epoch %d/%d: loss %.6f", epoch + 1, settings.joint_epochs, loss)
            if self.objective.update_centers:
                centers = self._centers(model, ordered)
        return model.eval(), self._centers(model, ordered)

    def _optimizer(self, model: GraphAutoencoder, learning_rate: float) -> torch.optim.Optimizer:
        return torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=self.config.training.weight_decay)

    def _epoch(
        self, model: GraphAutoencoder, loader: DataLoader, optimizer: torch.optim.Optimizer, centers: Centers | None
    ) -> float:
        """One pass over the data; the center objective is active when centers are given."""
        model.train()
        if centers is not None:
            model.encoder.bns.eval()  # keep the embedding space of the centers fixed
        total = 0.0
        for data in loader:
            data = data.to(self.device)
            optimizer.zero_grad()
            embedding, decoded = model(data)
            loss = reconstruction_loss(data, embedding, decoded, self.objective)
            if centers is not None:
                graphs = embed_graphs(embedding, data.batch, self.objective.graph_pooling, data.num_graphs)
                loss = loss + self.objective.center_weight * centers.distance(graphs).pow(2).mean()
            loss.backward()
            optimizer.step()
            total += float(loss)
        return total / len(loader)

    @torch.no_grad()
    def _centers(self, model: GraphAutoencoder, loader: DataLoader) -> Centers:
        model.eval()
        embeddings = []
        for data in loader:
            data = data.to(self.device)
            graphs = embed_graphs(model(data)[0], data.batch, self.objective.graph_pooling, data.num_graphs)
            embeddings.append(graphs.cpu().numpy())
        return fit_centers(
            np.concatenate(embeddings),
            count=self.objective.center_count,
            seed=self.config.seed,
            device=self.device,
            standardize=self.objective.standardize_embeddings,
            radius_quantile=self.objective.radius_quantile,
        )
