"""Directory layout of the repository: where every stage reads and writes.

    data/archives/<source>/      downloaded audit-log archives                      (stage 1)
    data/graphs/<dataset>/       provenance graph of every partition, as parsed     (stage 2)
    data/decoupled/<dataset>/    its subgraphs after decoupling, with entity names  (stage 3)
    data/subgraphs/<dataset>/    the same subgraphs as arrays: the model's data     (stage 3)
    checkpoints/retrained/       detectors trained locally                          (stage 4)
    results/<mode>/<dataset>/    metrics and per-subgraph predictions               (stage 5)
    logs/                        one detailed log file per run
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Workspace:
    data: Path = REPOSITORY / "data"
    checkpoints: Path = REPOSITORY / "checkpoints"
    results: Path = REPOSITORY / "results"
    logs: Path = REPOSITORY / "logs"
    configs: Path = REPOSITORY / "configs"
    groundtruth: Path = REPOSITORY / "groundtruth"

    @property
    def retrained(self) -> Path:
        return self.checkpoints / "retrained"

    def archives(self, source: str) -> Path:
        """Downloaded audit-log archives."""
        return self.data / "archives" / source

    def graphs(self, dataset: str) -> Path:
        """One provenance graph per partition, as parsed, before decoupling."""
        return self.data / "graphs" / dataset

    def decoupled(self, dataset: str) -> Path:
        """The subgraphs of every partition after decoupling, with entity names, times and event types."""
        return self.data / "decoupled" / dataset

    def subgraphs(self, dataset: str) -> Path:
        """The subgraphs of every partition after decoupling, as arrays: the data set of the model."""
        return self.data / "subgraphs" / dataset


def display(path: Path) -> str:
    """Path relative to the repository when possible, for messages."""
    try:
        return path.resolve().relative_to(REPOSITORY).as_posix()
    except ValueError:
        return str(path)
