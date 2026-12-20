"""Cut a provenance graph at behavioral boundaries into activity-coherent subgraphs.

Each rule detects one kind of boundary and cuts it by replicating a shared vertex, so that
no interaction is lost. The subgraphs are the connected components that remain:

    shared_resource     processes of different lineages use the same file or address
    fan_out             a manager process starts many workers
    activity_surge      a child is far more active than the process that started it
    independent_child   a child shares no resource with its ancestors
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from functools import cache

import networkx as nx

MAX_CHILDREN = 4
SURGE_RATIO = 2.0
MAX_LINEAGE_DEPTH = 100


class _Cutter:
    def __init__(self, graph: nx.DiGraph):
        self.graph = graph
        self.replicas = 0

    def is_process(self, node: str) -> bool:
        return self.graph.nodes[node]["type"] == "PROCESS"

    def is_lineage(self, source: str, target: str) -> bool:
        return self.graph.edges[source, target]["lineage"] and self.is_process(source) and self.is_process(target)

    def parents(self, node: str) -> list[str]:
        return [parent for parent in self.graph.predecessors(node) if self.is_lineage(parent, node)]

    def children(self, node: str) -> list[str]:
        return [child for child in self.graph.successors(node) if self.is_lineage(node, child)]

    def lineage_edges(self) -> list[tuple[str, str]]:
        return [edge for edge in self.graph.edges if self.is_lineage(*edge)]

    def root(self, node: str) -> str:
        visited = {node}
        for _ in range(MAX_LINEAGE_DEPTH):
            parents = self.parents(node)
            if not parents or parents[0] in visited:
                break
            node = parents[0]
            visited.add(node)
        return node

    def resources(self, node: str) -> set[str]:
        """Non-process vertices the process acts on."""
        return {target for target in self.graph.successors(node) if not self.is_process(target)}

    def replicate(self, node: str) -> str:
        self.replicas += 1
        replica = f"{self.graph.nodes[node]['entity']}#{self.replicas}"
        self.graph.add_node(replica, **self.graph.nodes[node])
        return replica

    def link(self, source: str, target: str, attributes: dict) -> None:
        if source != target and not self.graph.has_edge(target, source):
            self.graph.add_edge(source, target, **attributes)

    def cut_children(self, edges: Iterable[tuple[str, str]]) -> None:
        """Give each child its own replica of the parent process."""
        for parent, child in edges:
            if not self.graph.has_edge(parent, child):
                continue
            replica = self.replicate(parent)
            for grandparent in self.parents(parent):
                self.link(grandparent, replica, self.graph.edges[grandparent, parent])
            self.link(replica, child, self.graph.edges[parent, child])
            self.graph.remove_edge(parent, child)

    # ------------------------------------------------------------------ rules
    def shared_resource(self) -> None:
        root = cache(self.root)  # replicating resources leaves the lineage of every process as it is
        for resource in [node for node in self.graph if not self.is_process(node)]:
            users: defaultdict[str, list[str]] = defaultdict(list)
            for process in self.graph.predecessors(resource):
                if self.is_process(process):
                    users[root(process)].append(process)
            # The largest group keeps the original vertex, every other group gets a replica.
            for group in sorted(users.values(), key=len, reverse=True)[1:]:
                replica = self.replicate(resource)
                for process in group:
                    self.link(process, replica, self.graph.edges[process, resource])
                    self.graph.remove_edge(process, resource)

    def fan_out(self) -> None:
        cuts = []
        for node in self.graph:
            if self.is_process(node):
                children = self.children(node)
                if len(children) > MAX_CHILDREN:
                    cuts.extend((node, child) for child in children)
        self.cut_children(cuts)

    # The cuts of a rule are chosen before any is made, so within a rule the graph does not
    # change and what is computed about a vertex can be kept for all its edges.
    def activity_surge(self) -> None:
        activity = cache(lambda node: len(self.resources(node)))

        def surges(parent: str, child: str) -> bool:
            before, after = activity(parent), activity(child)
            return after > 0 and (before == 0 or after / before >= SURGE_RATIO)

        self.cut_children([edge for edge in self.lineage_edges() if surges(*edge)])

    def independent_child(self) -> None:
        resources = cache(self.resources)

        def family(node: str, step: Callable[[str], list[str]]) -> set[str]:
            """Resources of a process and of everything reachable through ``step``."""
            members, pending = {node}, [node]
            while pending:
                for relative in step(pending.pop()):
                    if relative not in members:
                        members.add(relative)
                        pending.append(relative)
            return set().union(*map(resources, members))

        ancestry = cache(lambda node: family(node, self.parents))
        self.cut_children([
            (parent, child)
            for parent, child in self.lineage_edges()
            if not ancestry(parent) & family(child, self.children)
        ])


def _components(graph: nx.DiGraph) -> list[nx.DiGraph]:
    """Connected components, in the order of their first vertex; process-to-process edges
    connect only if they are lineage. Single vertices are left out."""
    processes = {node for node, kind in graph.nodes(data="type") if kind == "PROCESS"}
    neighbours: dict[str, list[str]] = {node: [] for node in graph}
    for source, target, lineage in graph.edges(data="lineage"):
        if source not in processes or target not in processes or lineage:
            neighbours[source].append(target)
            neighbours[target].append(source)

    position = {node: index for index, node in enumerate(graph)}
    seen: set[str] = set()
    subgraphs = []
    for start in graph:
        if start in seen:
            continue
        component, pending = {start}, [start]
        while pending:
            for other in neighbours[pending.pop()]:
                if other not in component:
                    component.add(other)
                    pending.append(other)
        seen |= component
        if len(component) == 1:
            continue
        nodes = sorted(component, key=position.__getitem__)
        subgraph = nx.DiGraph(**graph.graph)
        subgraph.add_nodes_from(nodes)
        for node in nodes:
            subgraph.nodes[node].update(graph.nodes[node])
        subgraph.add_edges_from(
            (node, target, attributes)
            for node in nodes
            for target, attributes in graph.adj[node].items()
            if target in component
        )
        if subgraph.number_of_edges() > 0:
            subgraphs.append(subgraph)
    return subgraphs


def decouple(graph: nx.DiGraph, rules: Iterable[str]) -> list[nx.DiGraph]:
    """Apply the cutting rules in order (``graph`` is modified) and return the subgraphs."""
    cutter = _Cutter(graph)
    for rule in rules:
        getattr(cutter, rule)()
    return _components(graph)
