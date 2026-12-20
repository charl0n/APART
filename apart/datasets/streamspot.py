"""StreamSpot edge list -> one subgraph per recorded graph (no partitioning needed)."""

from __future__ import annotations

import io
import tarfile
from collections import defaultdict
from collections.abc import Callable, Iterator
from itertools import groupby
from operator import itemgetter
from pathlib import Path

from apart.datasets.registry import READ_SIZE, Dataset
from apart.graph.tensors import SubgraphBuilder, SubgraphSet

# Symbols of the data set's own encoding; edges of anonymous mappings ("d") are dropped.
NODE_TYPES = {"a": 0, "b": 1, "c": 2, "f": 3, "g": 4, "h": 5, "e": 6}
EVENT_GROUPS = {
    "m": 0, "p": 0,  # clone, execve
    "i": 1, "o": 1, "u": 1, "t": 1,  # accept, connect, open, mmap2
    "n": 2, "E": 2,  # close, unlink
    "z": 3, "A": 3, "B": 3, "G": 3, "H": 3,  # send, sendmsg, sendto, write, writev
    "v": 4, "w": 4, "x": 4, "y": 4,  # read, recv, recvfrom, recvmsg
    "j": 5, "q": 5, "C": 5, "F": 5, "l": 5, "r": 5, "D": 5,  # access, fstat, stat, waitpid, chmod, ...
}


def _edges(archive: Path) -> Iterator[list[str]]:
    """[source, source type, target, target type, event, graph], without immediate repeats."""
    with archive.open("rb", buffering=READ_SIZE) as compressed, tarfile.open(fileobj=compressed, mode="r:gz") as tar:
        member = tar.extractfile("all.tsv")
        assert member is not None
        previous = None
        for line in io.TextIOWrapper(member, encoding="utf-8"):
            edge = line.split()
            signature = (edge[0], edge[2], edge[4], edge[5])
            if signature != previous:
                previous = signature
                yield edge


def build(
    dataset: Dataset, directory: Path, progress: Callable[[float, str], None], statistics: dict | None = None
) -> SubgraphSet:
    """All graphs; ``statistics["events"]`` counts the events used."""
    options = dataset.options
    total = options["graph_count"]
    builder = SubgraphBuilder()
    for identifier, edges in groupby(_edges(directory / dataset.archives[0].filename), key=itemgetter(5)):
        graph = int(identifier)
        if graph != len(builder):
            raise ValueError(f"StreamSpot graphs are out of order: expected {len(builder)}, found {graph}")
        progress(graph / total, f"graph {graph + 1}/{total}")
        index: dict[str, int] = {}
        counts: list[list[int]] = []
        types: list[int] = []
        weights: defaultdict[tuple[int, int], int] = defaultdict(int)
        for source, source_type, target, target_type, event, _ in edges:
            if source_type not in NODE_TYPES or target_type not in NODE_TYPES or event not in EVENT_GROUPS:
                continue
            group = EVENT_GROUPS[event]
            for node, kind, column in ((source, source_type, group), (target, target_type, group + 6)):
                if node not in index:
                    index[node] = len(index)
                    counts.append([0] * 12)
                    types.append(0)
                counts[index[node]][column] += 1
                types[index[node]] = NODE_TYPES[kind]
            weights[(index[source], index[target])] += 1
            if statistics is not None:
                statistics["events"] = statistics.get("events", 0) + 1
        scenario = graph // options["graphs_per_scenario"]
        builder.add(counts, types, [0] * len(types), weights, scenario in options["attack_scenarios"], group=scenario)
    if len(builder) != total:
        raise ValueError(f"StreamSpot holds {len(builder)} graphs, expected {total}")
    return builder.finish()
