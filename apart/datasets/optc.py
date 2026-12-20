"""OpTC (eCAR) host logs -> one provenance graph per fixed-size block of events."""

from __future__ import annotations

import gzip
import re
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path

import networkx as nx

from apart.datasets.registry import READ_SIZE, Dataset

# Same six event groups as for the DARPA TC logs.
EVENT_GROUPS = {
    "CREATE": 0, "ADD": 0, "REMOTE_CREATE": 0,
    "START": 1, "OPEN": 1,
    "TERMINATE": 2, "REMOVE": 2, "DELETE": 2,
    "MESSAGE": 3, "WRITE": 3,
    "LOAD": 4, "READ": 4,
    "MODIFY": 5, "RENAME": 5, "GRANT": 5, "EDIT": 5,
}
_PATTERNS = {
    name: re.compile(rf'"{name}"\s*:\s*"([^"]*)"')
    for name in (
        "action", "object", "actorID", "objectID", "image_path", "parent_image_path",
        "file_path", "dest_ip", "dest_port", "timestamp",
    )
}
_MISSING = "NULL"
_REPORT_EVERY = 200_000  # log lines


def _field(name: str, line: str) -> str | None:
    match = _PATTERNS[name].search(line)
    return match.group(1) if match else None


class _Block:
    """Aggregated events of one partition."""

    def __init__(self) -> None:
        self.counts: defaultdict[str, list[int]] = defaultdict(lambda: [0] * 12)
        self.weights: defaultdict[tuple[str, str], int] = defaultdict(int)
        self.times: dict[tuple[str, str], tuple[str, str]] = {}
        self.lineage: set[tuple[str, str]] = set()
        self.operations: defaultdict[tuple[str, str], int] = defaultdict(int)  # bit mask of event groups

    def add(self, source: str, target: str, group: int, timestamp: str, lineage: bool) -> None:
        edge = (source, target)
        self.counts[source][group] += 1
        self.counts[target][group + 6] += 1
        self.weights[edge] += 1
        self.operations[edge] |= 1 << group
        if lineage:
            self.lineage.add(edge)
        if timestamp:
            first, last = self.times.get(edge, (timestamp, timestamp))
            self.times[edge] = (min(first, timestamp), max(last, timestamp))

    def graph(self, partition: str, nodes: dict[str, tuple[str, str]], malicious: set[str]) -> nx.DiGraph:
        graph = nx.DiGraph(partition=partition)
        for edge, weight in self.weights.items():
            for node in edge:
                if node not in graph:
                    kind, name = nodes[node]
                    graph.add_node(
                        node, entity=node, type=kind, name=name,
                        malicious=node in malicious, counts=list(self.counts[node]),
                    )
            first, last = self.times.get(edge, (None, None))
            groups = [group for group in range(6) if self.operations[edge] >> group & 1]
            graph.add_edge(
                *edge, weight=weight, lineage=edge in self.lineage, first_seen=first, last_seen=last,
                event_groups=groups,
            )
        return graph


def _read_lines(paths: list[Path], progress: Callable[[float, str], None]) -> Iterator[str]:
    total = sum(path.stat().st_size for path in paths)
    finished = 0
    for path in paths:
        with path.open("rb", buffering=READ_SIZE) as compressed, gzip.open(compressed, "rt", encoding="utf-8") as log:
            for number, line in enumerate(log):
                if number % _REPORT_EVERY == 0:
                    progress((finished + compressed.tell()) / total, "reading events")
                yield line
        finished += path.stat().st_size


def iter_graphs(
    dataset: Dataset,
    directory: Path,
    malicious: set[str],
    progress: Callable[[float, str], None],
    statistics: dict | None = None,
) -> Iterator[tuple[str, nx.DiGraph]]:
    """Yield (partition, graph); ``statistics["events"]`` counts the events of the host."""
    host, block_size = dataset.options["host"], dataset.options["events_per_partition"]
    nodes: dict[str, tuple[str, str]] = {}  # names can be completed by later events
    blocks: list[_Block] = []
    accepted = 0

    def remember_process(node: str, name: str | None) -> None:
        if node not in nodes or (name and nodes[node] == ("PROCESS", _MISSING)):
            nodes[node] = ("PROCESS", name or _MISSING)

    for line in _read_lines([directory / archive.filename for archive in dataset.archives], progress):
        if host not in line:
            continue
        action = _field("action", line)
        if action not in EVENT_GROUPS:
            continue
        kind, source, target = _field("object", line), _field("actorID", line), _field("objectID", line)
        if not source or not target:
            continue
        image = _field("image_path", line)
        lineage = kind == "PROCESS" and action in {"CREATE", "REMOTE_CREATE"}
        if lineage:
            remember_process(source, _field("parent_image_path", line))
            remember_process(target, image)
        else:
            remember_process(source, image)
        if kind == "PROCESS":
            if not lineage:
                remember_process(target, None)
        elif kind == "FILE":
            nodes[target] = ("FILE", _field("file_path", line) or _MISSING)
        elif kind == "FLOW":
            nodes[target] = ("FLOW", f"{_field('dest_ip', line) or _MISSING}:{_field('dest_port', line) or _MISSING}")
        else:
            continue
        if accepted % block_size == 0:
            blocks.append(_Block())
        blocks[-1].add(source, target, EVENT_GROUPS[action], _field("timestamp", line) or "", lineage)
        accepted += 1

    if statistics is not None:
        statistics["events"] = accepted
    for index, block in enumerate(blocks):
        partition = f"{host}.part{index:03d}"
        yield partition, block.graph(partition, nodes, malicious)
