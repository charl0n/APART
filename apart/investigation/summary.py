"""Attack graph of one incident and its compression into a summary graph.

Compression follows Section III-G of the paper. Nothing is dropped: every summary node lists
the entities it stands for, their number and their time span.

* radial access: resources that share an attribute (directory, subnet, address) become one node
  if largely the same processes access them;
* concurrent substructures: sibling processes with the same executable become one node if they
  share a resource that is specific to few subgraphs, such as a command-and-control address, or
  if what they access (by directory or subnet) and the programs they start are similar enough.
  Processes whose parent lies outside the incident count as siblings of each other;
* process chains: consecutive processes with the same executable on a linear chain become one.

Connections to the same address and port are one node from the start. The steps are repeated
until the graph no longer changes. If the result is larger than wanted, ``summarize`` uses higher
and higher directories for the radial step, except for files handed from one process to another.
Programs that one process of the graph drops and another one runs are kept apart from other files;
copies with the same file name in different directories become one node.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from os.path import commonprefix

import networkx as nx

from .correlation import (
    FLOW_TYPES,
    MAX_OCCURRENCES,
    MAX_PROGRAMS,
    USE,
    WRITE,
    Alert,
    Population,
    address_of,
    clean_name,
    entity_of,
    executable,
    is_process,
    seconds,
)

_ADDRESS = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){3}):?(.*)$")
OPERATIONS = {0: "create/exec", 1: "open/connect", 2: "close/delete", 3: "write/send", 4: "read/receive", 5: "modify"}


def _span(values: Iterable[float | None], choose) -> float | None:
    known = [value for value in values if value is not None]
    return choose(known) if known else None


def build_attack_graph(
    incident: Sequence[Alert],
    parents: Mapping[str, str] | None = None,
    population: Population | None = None,
) -> nx.DiGraph:
    """Reconnect the subgraphs of an incident: copies of an entity become one node again.

    Recorded parents add a lineage edge between two processes of the incident (weight 0, since
    no event of the subgraphs stands behind it). With ``population``, resources specific to few
    subgraphs are marked with the key that identifies them (the address or the entity).
    """
    graph = nx.DiGraph()
    for alert in incident:
        for node, data in alert.graph.nodes(data=True):
            item = entity_of(node, data)
            kind = "process" if is_process(data) else "flow" if data["type"] in FLOW_TYPES else "file"
            if item not in graph:
                graph.add_node(item, kind=kind, name=clean_name(data.get("name")), subgraphs=set(), specific=None)
                if population and kind != "process":
                    key = address_of(data.get("name")) if kind == "flow" else item
                    if key and not population.is_common(key, MAX_OCCURRENCES, MAX_PROGRAMS):
                        graph.nodes[item]["specific"] = key
            graph.nodes[item]["subgraphs"].add(alert.key)
            graph.nodes[item]["name"] = graph.nodes[item]["name"] or clean_name(data.get("name"))
        for source, target, edge in alert.graph.edges(data=True):
            a, b = (entity_of(node, alert.graph.nodes[node]) for node in (source, target))
            if a == b:
                continue
            first, last = seconds(edge.get("first_seen")), seconds(edge.get("last_seen"))
            if graph.has_edge(a, b):
                known = graph.edges[a, b]
                known["operations"] |= set(edge.get("event_groups") or ())
                known["weight"] += edge.get("weight", 1)
                known["lineage"] |= bool(edge.get("lineage"))
                known["first"], known["last"] = _span((known["first"], first), min), _span((known["last"], last), max)
            else:
                graph.add_edge(
                    a,
                    b,
                    operations=set(edge.get("event_groups") or ()),
                    weight=edge.get("weight", 1),
                    lineage=bool(edge.get("lineage")),
                    first=first,
                    last=last,
                )
    for child in list(graph) if parents else ():
        parent = parents.get(child)
        if (
            parent in graph
            and parent != child
            and not graph.has_edge(parent, child)
            and not graph.has_edge(child, parent)
        ):
            start = _span((edge["first"] for *_, edge in graph.out_edges(child, data=True)), min)
            graph.add_edge(parent, child, operations={0}, weight=0, lineage=True, first=start, last=start)
    return graph


# ------------------------------------------------------------------------------ attributes
def _resource_group(kind: str, name: str) -> str:
    """Attribute shared by resources that radial compression may merge."""
    if not name:
        return f"unnamed {kind}"
    if kind == "flow":
        match = _ADDRESS.match(name)
        return f"{match[1]}:*" if match else name
    if name.startswith("/etc/ld.so"):  # loader files say nothing about the other files in /etc
        return name
    parts = name.split("/")
    if len(parts) > 2 and parts[1] == "proc" and parts[2].isdigit():
        return "/proc/*/" + "/".join(parts[3:])
    folder = name.rsplit("/", 1)[0] + "/*" if "/" in name.strip("/") else name
    return folder.lower() if re.match(r"^[A-Za-z]:|^%", folder) else folder  # Windows ignores case


def _same_name(kind: str, name: str) -> str:
    """Attribute shared by copies of a dropped program in different directories."""
    return "*/" + name.rsplit("/", 1)[-1].lower() if kind == "file" and "/" in name else name


def _truncate(group: str, depth: int) -> str:
    """Keep the first ``depth`` directories of a file group."""
    parts = group.split("/")
    return "/".join([*parts[: depth + 1], "*"]) if len(parts) > depth + 2 else group


def _subnet(group: str) -> str:
    match = _ADDRESS.match(group)
    return match[1].rsplit(".", 1)[0] + ".*" if match else group


# ----------------------------------------------------------------------------- compression
class _Quotient:
    """The attack graph while its nodes are merged into summary nodes.

    Every node of ``graph`` is a block with the names and original nodes (``members``) it stands for.
    """

    def __init__(self, graph: nx.DiGraph):
        self.graph = nx.DiGraph()
        for node, data in graph.nodes(data=True):
            self.graph.add_node(
                node,
                kind=data["kind"],
                names={data["name"]},
                members=[node],
                specific={data["specific"]} if data["specific"] else set(),
            )
        for a, b, edge in graph.edges(data=True):
            self.graph.add_edge(a, b, **{**edge, "operations": set(edge["operations"])})

    def merge(self, key_of: dict) -> bool:
        """Merge blocks with equal keys; blocks missing from ``key_of`` stay as they are."""
        representative = {}
        return self.rename({block: representative.setdefault(key, block) for block, key in key_of.items()})

    def rename(self, target: dict) -> bool:
        """Merge every block into its target, which is a block itself."""
        target = {block: other for block, other in target.items() if block != other}
        if not target:
            return False
        result = nx.DiGraph()
        for node, data in self.graph.nodes(data=True):
            block = target.get(node, node)
            if block not in result:
                result.add_node(block, **data)
            else:
                known = result.nodes[block]
                known["names"] |= data["names"]
                known["members"] += data["members"]
                known["specific"] |= data["specific"]
        for a, b, edge in self.graph.edges(data=True):
            a, b = target.get(a, a), target.get(b, b)
            if a == b:
                continue
            if result.has_edge(a, b):
                known = result.edges[a, b]
                known["operations"] |= edge["operations"]
                known["weight"] += edge["weight"]
                known["lineage"] |= edge["lineage"]
                known["first"], known["last"] = (
                    _span((known["first"], edge["first"]), min),
                    _span((known["last"], edge["last"]), max),
                )
            else:
                result.add_edge(a, b, **edge)
        self.graph = result
        return True


def _cluster(features: dict, similarity: float) -> dict:
    """Assign each item to the first leader whose feature set has at least this Jaccard index."""
    leaders, result = [], {}
    for item in sorted(features, key=lambda item: (-len(features[item]), item)):
        mine = features[item]
        for leader in leaders:
            other = features[leader]
            if mine == other or len(mine & other) >= similarity * len(mine | other):
                break
        else:
            leader = item
            leaders.append(item)
        result[item] = leader
    return result


def _connected(features: dict) -> dict:
    """Assign items that share a feature, directly or through others, to one representative."""
    graph = nx.Graph()
    graph.add_nodes_from((0, item) for item in features)
    graph.add_edges_from(((0, item), (1, feature)) for item, found in features.items() for feature in found)
    result = {}
    for component in nx.connected_components(graph):
        items = sorted(item for side, item in component if side == 0)
        result.update(dict.fromkeys(items, items[0]))
    return result


def _radial(quotient: _Quotient, attribute, similarity: float, exempt=frozenset()) -> bool:
    view = quotient.graph
    groups = defaultdict(dict)
    for block, data in view.nodes(data=True):
        if data["kind"] == "process" or not exempt.isdisjoint(data["members"]):
            continue
        shared = {attribute(data["kind"], name) for name in data["names"]}
        if len(shared) == 1:
            groups[data["kind"], shared.pop()][block] = {*view.predecessors(block), *view.successors(block)}
    return quotient.merge(
        {block: leader for group in groups.values() for block, leader in _cluster(group, similarity).items()}
    )


def _concurrent(quotient: _Quotient, similarity: float) -> bool:
    view = quotient.graph
    program, siblings = {}, defaultdict(list)
    for block, data in view.nodes(data=True):
        if data["kind"] == "process":
            names = {executable(name) for name in data["names"]}
            program[block] = names.pop() if len(names) == 1 else None
    specific, accessed = {}, {}
    for block, name in program.items():
        if name is None:
            continue
        resources = [other for other in (*view.successors(block), *view.predecessors(block)) if other not in program]
        specific[block] = set().union(*(view.nodes[other]["specific"] for other in resources)) if name else set()
        accessed[block] = {
            _subnet(_resource_group(view.nodes[other]["kind"], item))
            for other in resources
            for item in view.nodes[other]["names"]
        } | {"run " + (program[other] or "?") for other in view.successors(block) if other in program}
        siblings[name, frozenset(other for other in view.predecessors(block) if other in program)].append(block)
    target = {}
    for group in siblings.values():
        shared = _connected({block: specific[block] for block in group})
        joined = defaultdict(set)
        for block in group:
            joined[shared[block]] |= accessed[block]
        leader = _cluster(joined, similarity)
        target.update({block: leader[shared[block]] for block in group})
    return quotient.merge(target)


def _chains(quotient: _Quotient) -> bool:
    view = quotient.graph
    rename = {}
    for block, data in view.nodes(data=True):
        if data["kind"] != "process":
            continue
        executables = {executable(name) for name in data["names"]}
        parents = [other for other in view.predecessors(block) if view.nodes[other]["kind"] == "process"]
        if len(parents) != 1 or len(executables) != 1 or executables == {""}:
            continue
        parent = parents[0]
        children = [other for other in view.successors(parent) if view.nodes[other]["kind"] == "process"]
        if children == [block] and {executable(name) for name in view.nodes[parent]["names"]} == executables:
            rename[block] = parent
    if not rename:
        return False

    def root(block):
        seen = set()
        while block in rename and block not in seen:
            seen.add(block)
            block = rename[block]
        return block

    return quotient.rename({block: root(block) for block in rename})


def _label(kind: str, names: set[str]) -> str:
    known = sorted(name for name in names if name)
    if not known:
        return f"(unnamed {kind})"
    if len(known) == 1:
        return known[0]
    if kind == "process":
        short = sorted({executable(name) for name in known})
        return short[0] if len(short) == 1 else " | ".join(short[:3])
    groups = sorted({_resource_group(kind, name) for name in known})
    if len(groups) > 1 and len({_same_name(kind, name) for name in known}) == 1:
        common = commonprefix([name.lower() for name in known])
        return known[0][: common.rfind("/") + 1] + "*/" + known[0].rsplit("/", 1)[-1]
    if len(groups) == 1 and len(known) <= 3 and groups[0].endswith("/*") and kind == "file":
        return groups[0][:-1] + "{" + ", ".join(name.rsplit("/", 1)[-1] for name in known) + "}"
    if len(groups) == 1:
        return groups[0]
    subnets = sorted({_subnet(group) for group in groups})
    if len(subnets) == 1:
        return subnets[0]
    for depth in (4, 3, 2, 1):
        prefixes = {_truncate(group, depth) for group in groups}
        if len(prefixes) == 1:
            return prefixes.pop()
    return " | ".join(groups[:3])


def _handed_over(graph: nx.DiGraph) -> set[str]:
    """Files specific to few subgraphs that one process wrote and another one used."""
    result = set()
    for node, data in graph.nodes(data=True):
        if data["kind"] == "file" and data["specific"]:
            writers = {user for user in graph.predecessors(node) if graph.edges[user, node]["operations"] & WRITE}
            users = {user for user in graph.predecessors(node) if graph.edges[user, node]["operations"] & USE}
            if writers and len(writers | users) > 1:
                result.add(node)
    return result


def summarize(
    graph: nx.DiGraph,
    *,
    max_nodes: int | None = None,
    keep=frozenset(),
    merge_subnets: bool = True,
    similarity: float = 0.5,
    max_rounds: int = 50,
) -> nx.DiGraph:
    """Compressed attack graph. Node attributes: kind, label, count, members, first, last.

    ``max_nodes`` is the size to aim for; the result is larger if directories alone cannot reach it.
    Files in ``keep``, the dropped programs, are merged only with copies of themselves.
    """
    quotient, keep = _Quotient(graph), frozenset(keep)
    quotient.merge(
        {node: data["name"] for node, data in graph.nodes(data=True) if data["kind"] == "flow" and data["name"]}
    )

    def compress(group=_resource_group, limit: float = similarity, exempt=frozenset()) -> None:
        for _ in range(max_rounds):
            changed = _radial(quotient, group, limit, exempt | keep)
            changed |= bool(keep) and _radial(quotient, _same_name, similarity, graph.nodes - keep)
            if merge_subnets:
                changed |= _radial(quotient, lambda kind, name: _subnet(group(kind, name)), limit, exempt | keep)
            changed |= _concurrent(quotient, similarity)
            changed |= _chains(quotient)
            if not changed:
                break

    compress()
    if max_nodes is not None:
        exempt, last = _handed_over(graph), None
        for depth in (4, 3, 2, 1, 1):
            if len(quotient.graph) <= max_nodes:
                break
            if depth == last:
                exempt = frozenset()
            last = depth
            compress(
                lambda kind, name, depth=depth: _truncate(_resource_group(kind, name), depth),
                0.0 if depth == 1 else similarity,
                exempt,
            )
    view = quotient.graph
    times = defaultdict(list)
    for a, b, edge in view.edges(data=True):
        times[a] += [edge["first"], edge["last"]]
        times[b] += [edge["first"], edge["last"]]
    for block, data in view.nodes(data=True):
        data["label"] = _label(data["kind"], data["names"])
        data["count"] = len(data["members"])
        data["first"], data["last"] = _span(times[block], min), _span(times[block], max)
        data["names"] = sorted(data["names"])
    return nx.convert_node_labels_to_integers(view, label_attribute="block")
