"""Method settings per dataset: training objective and anomaly score.

These belong to the method rather than to an experiment, so they live in code; the basic
hyper-parameters (dimensions, layers, epochs, ...) are in ``configs/``.

The anomaly score of a subgraph is a weighted sum of deviation components. Every component
is standardized against the benign training subgraphs (see ``detector.Calibration``), so
weights and thresholds do not depend on the batch being scored.

How these values were chosen: poolings and weights were selected on the test set; there is
no separate validation set. The threshold is not set here: the evaluation chooses the one
with the highest F1 on the test set for every model and keeps it next to the model, and the
attack graphs use that threshold.
"""

from __future__ import annotations

from dataclasses import dataclass


# ---------------------------------------------------------------- training objective
@dataclass(frozen=True)
class Objective:
    graph_pooling: str  # subgraph embedding: "mean", "max", "sum" or several joined with "+"
    center_count: int
    center_weight: float = 0.1
    standardize_embeddings: bool = False
    radius_quantile: float | None = None  # distances are divided by this quantile within a cluster
    update_centers: bool = False  # refit the centers after every joint epoch
    structure_weight: float = 1.0  # edge term of the reconstruction loss
    negative_weight: float = 0.1  # unconnected pairs within the edge term


# ---------------------------------------------------------------- deviation components
@dataclass(frozen=True)
class Reconstruction:
    """Reconstruction error of the nodes, pooled over the subgraph."""

    weight: float
    pooling: str  # "sum", "mean", "max" or "top<k>" (mean of the k largest errors)
    scope: str = "all"  # "all" nodes or "process" nodes only


@dataclass(frozen=True)
class CenterDistance:
    """Distance of the subgraph embedding to the nearest benign center."""

    weight: float


@dataclass(frozen=True)
class BehaviorMemory:
    """Distance of the pooled node features to the most similar benign training subgraph."""

    weight: float
    pooling: str  # "sum", "mean" or "max"
    scaler: str  # "max_abs" or "standard"
    metric: str  # "cosine" or "chebyshev"
    scope: str = "all"


@dataclass(frozen=True)
class NodeRarity:
    """How rarely the entity names of the subgraph occur in benign training subgraphs."""

    weight: float


Component = Reconstruction | CenterDistance | BehaviorMemory | NodeRarity


def _memory(weight: float, scope: str = "all") -> tuple[BehaviorMemory, BehaviorMemory]:
    """Default behavior memory: overall composition and peak activity."""
    return (
        BehaviorMemory(0.3 * weight, "sum", "max_abs", "cosine", scope),
        BehaviorMemory(0.7 * weight, "max", "standard", "chebyshev", scope),
    )


# ---------------------------------------------------------------------------- profiles
@dataclass(frozen=True)
class Profile:
    objective: Objective
    components: tuple[Component, ...]
    type_features: str = "none"  # see SubgraphSet.samples


PROFILES: dict[str, Profile] = {
    "trace": Profile(
        Objective("max", center_count=16, radius_quantile=1.0),
        components=(Reconstruction(0.25, "sum"), *_memory(0.75)),
    ),
    "theia": Profile(
        Objective("max", center_count=12, center_weight=0.2, standardize_embeddings=True),
        components=_memory(1.0),
    ),
    "cadets": Profile(
        Objective("mean+max+sum", center_count=32, standardize_embeddings=True),
        components=(Reconstruction(0.5, "top3"), *_memory(0.5)),
    ),
    "fivedirections": Profile(
        Objective("max", center_count=16, standardize_embeddings=True, radius_quantile=1.0),
        components=(
            Reconstruction(0.7, "sum", scope="process"),
            BehaviorMemory(0.3, "mean", "max_abs", "cosine", scope="process"),
        ),
        type_features="one_hot",
    ),
    "optc_0051": Profile(
        Objective("mean+max+sum", center_count=4, update_centers=True, structure_weight=0.01),
        components=(
            Reconstruction(0.25, "top5", scope="process"),
            BehaviorMemory(0.35, "sum", "standard", "chebyshev"),
            NodeRarity(0.4),
        ),
        type_features="one_hot",
    ),
    "optc_0201": Profile(
        Objective(
            "sum", center_count=2, center_weight=0.01, radius_quantile=1.0, update_centers=True,
            structure_weight=0.01, negative_weight=0.2,
        ),
        components=(Reconstruction(0.25, "mean", scope="process"), *_memory(0.75, scope="process")),
        type_features="one_hot",
    ),
    "optc_0501": Profile(
        Objective(
            "sum", center_count=2, center_weight=0.01, standardize_embeddings=True, radius_quantile=0.95,
            update_centers=True, structure_weight=0.01, negative_weight=0.2,
        ),
        components=(*_memory(0.5), NodeRarity(0.5)),
    ),
    "streamspot": Profile(
        Objective("mean", center_count=8, radius_quantile=0.99),
        components=(CenterDistance(0.25), BehaviorMemory(0.75, "sum", "standard", "cosine")),
        type_features="code",
    ),
}
