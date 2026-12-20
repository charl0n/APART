"""Edge-weighted GraphSAGE encoder with an MLP decoder."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import BatchNorm, MessagePassing

from apart.config import ModelConfig


class WeightedSAGEConv(MessagePassing):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(aggr="mean")
        self.lin_self = nn.Linear(in_channels, out_channels)
        self.lin_neigh = nn.Linear(in_channels, out_channels)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.lin_self.reset_parameters()
        self.lin_neigh.reset_parameters()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        return self.lin_self(x) + self.lin_neigh(self.propagate(edge_index, x=x, edge_weight=edge_weight))

    def message(self, x_j: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        return edge_weight.view(-1, 1) * x_j


class Encoder(nn.Module):
    def __init__(self, dimensions: list[int], dropout: float):
        super().__init__()
        self.layers, self.bns = nn.ModuleList(), nn.ModuleList()
        self.dropout = dropout
        for source, target in zip(dimensions[:-1], dimensions[1:]):
            self.layers.append(WeightedSAGEConv(source, target))
            self.bns.append(BatchNorm(target))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        for index, (layer, norm) in enumerate(zip(self.layers, self.bns)):
            x = norm(layer(x, edge_index, edge_weight))
            if index < len(self.layers) - 1:
                x = F.dropout(F.relu(x), p=self.dropout, training=self.training)
        return x


class Decoder(nn.Module):
    def __init__(self, dimensions: list[int], dropout: float):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dimensions[:-1], dimensions[1:]))
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index < len(self.layers) - 1:
                x = F.dropout(F.relu(x), p=self.dropout, training=self.training)
        return x


class GraphAutoencoder(nn.Module):
    def __init__(self, input_dim: int, config: ModelConfig):
        super().__init__()
        hidden = [config.hidden_dim] * (config.num_layers - 1)
        self.encoder = Encoder([input_dim, *hidden, config.embedding_dim], config.dropout)
        self.decoder = Decoder(
            [config.embedding_dim, config.hidden_dim, config.hidden_dim // 2, input_dim], config.dropout
        )

    def forward(self, data: Data) -> tuple[torch.Tensor, torch.Tensor]:
        """Node embeddings and reconstructed node features."""
        embedding = self.encoder(data.x, data.edge_index, data.edge_attr)
        return embedding, self.decoder(embedding)
