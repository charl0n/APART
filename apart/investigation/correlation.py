"""Cross-subgraph correlation of anomalous subgraphs.

Cutting replicates an entity at every boundary, and every copy keeps the identifier of the
original entity (the correspondence map M of the paper). Two correlation modes use it:

``shared``
    The rule as written in the paper: two anomalous subgraphs are correlated if they hold
    copies of the same entity. Files that nearly every process touches (libc, ld.so.cache,
    /dev/null) then connect unrelated alerts.

``causal``
    Only entities that can carry an attack from one subgraph to the other count:

    * process: the subgraph in which a process acts is connected to those of its children.
      ``parents`` adds the lineage that the log records without a fork event;
    * object: one subgraph writes or modifies the object, and a process of the other one uses
      it no earlier than that. Devices, loaded libraries and remote addresses are excluded;
    * remote: both subgraphs contact the same remote address.

    An entity must also be specific. A process found in (or recorded as the parent in) more than
    ``max_children`` subgraphs is a shell or session manager. An object or address held by more
    than ``max_occurrences`` subgraphs or used by more than ``max_programs`` different programs
    is common infrastructure, such as a system file or a name server. All three numbers are
    counted over all subgraphs, flagged or not. No attack labels are involved.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

import networkx as nx

# Event groups: write/send and rename/change mode; create/execute and read/receive.
WRITE, USE = {3, 5}, {0, 4}
# Objects whose content is not handed from one process to another.
NOT_EXCHANGED = re.compile(
    r"^(/dev/|/proc/|/sys/|NULL$|None$|UNKNOWN$|$)|[\\/](\$\w+|pagefile\.sys|swapfile\.sys)$|\.(dll|mui|nls)$",
    re.IGNORECASE,
)
_LOCAL = re.compile(r"^(127\.|0\.0\.0\.0|::1?$|localhost|NULL|None|NA$|$)", re.IGNORECASE)
_STAMP = re.compile(r"(.*T\d\d:\d\d:\d\d)(\.\d+)?(.*)$")


_WINDOWS_PROGRAM = re.compile(r"^(.*?\.(?:exe|com|scr))(?=\s|$)", re.IGNORECASE)
FLOW_TYPES = {"FLOW"}
MAX_CHILDREN, MAX_OCCURRENCES, MAX_PROGRAMS = 20, 50, 2


def entity_of(node: str, data: Mapping) -> str:
    """The entity a node stands for; replicas made by decoupling carry it in ``entity``."""
    return str(data.get("entity", node)).upper()


def is_process(data: Mapping) -> bool:
    return data.get("type") == "PROCESS"


def seconds(value) -> float | None:
    """CDM nanoseconds or an OpTC ISO time stamp as epoch seconds."""
    if value is None:
        return None
    if isinstance(value, str):
        base, fraction, zone = _STAMP.match(value).groups()
        moment = datetime.fromisoformat(base + (zone or "+00:00").replace("Z", "+00:00"))
        return moment.timestamp() + float(fraction or 0)
    return value / 1e9


@dataclass(frozen=True)
class Alert:
    key: tuple[str, int]  # partition, index of the subgraph in it
    graph: nx.DiGraph
    score: float  # anomaly score above the detection threshold


@dataclass(frozen=True)
class Link:
    source: tuple[str, int]
    target: tuple[str, int]
    entity: str
    kind: str  # "shared", "process", "object" or "remote"


def clean_name(name) -> str:
    """Printable name without device prefixes; empty if the log has none."""
    text = re.sub(r"[\\\\/]+", "/", str(name or "")).strip()
    text = re.sub(r"^/?\?\?/", "", text)
    text = re.sub(r"^/Device/HarddiskVolume\d+", "C:", text, flags=re.IGNORECASE)
    return "" if text.upper() in {"", "NULL", "NONE", "UNKNOWN"} else text


def executable(name: str) -> str:
    """Program of a process name that may include arguments; Windows paths may contain spaces."""
    match = _WINDOWS_PROGRAM.match(name)
    return (match[1] if match else name.split(" ")[0]).rsplit("/", 1)[-1].lower()


def address_of(name) -> str | None:
    """Remote address of a flow, without the port; None for local or unnamed flows."""
    address = str(name or "").rsplit(":", 1)[0]
    return None if _LOCAL.match(address) else address


@dataclass
class Population:
    """How common entities and remote addresses are over all subgraphs, flagged or not."""

    subgraphs: Counter = field(default_factory=Counter)
    programs: defaultdict = field(default_factory=lambda: defaultdict(set))

    @classmethod
    def of(cls, graphs: Iterable[nx.DiGraph], parents: Mapping[str, str] | None = None) -> Population:
        result = cls()
        for graph in graphs:
            held = set()
            for node, data in graph.nodes(data=True):
                keys = {entity_of(node, data)}
                if data["type"] in FLOW_TYPES and (address := address_of(data.get("name"))):
                    keys.add(address)
                held |= keys
                if is_process(data):
                    if parents and (parent := parents.get(entity_of(node, data))):
                        held.add(parent)
                else:
                    users = {executable(clean_name(graph.nodes[user].get("name"))) for user in graph.predecessors(node)}
                    for key in keys:
                        result.programs[key] |= users
            result.subgraphs.update(held)
        return result

    @classmethod
    def together(cls, parts: Iterable[Population]) -> Population:
        result = cls()
        for part in parts:
            result.subgraphs.update(part.subgraphs)
            for key, programs in part.programs.items():
                result.programs[key] |= programs
        return result

    def is_common(self, key: str, max_occurrences: int, max_programs: int) -> bool:
        """Whether an object or address is infrastructure rather than specific to few subgraphs."""
        return self.subgraphs[key] > max_occurrences or len(self.programs.get(key, ())) > max_programs


def _shared_links(alerts: Sequence[Alert]) -> list[Link]:
    holders = defaultdict(list)
    for alert in alerts:
        for item in {entity_of(node, data) for node, data in alert.graph.nodes(data=True)}:
            holders[item].append(alert.key)
    return [Link(keys[0], other, item, "shared") for item, keys in holders.items() for other in keys[1:]]


def _causal_links(
    alerts: Sequence[Alert],
    population: Population,
    parents: Mapping[str, str],
    max_children: int,
    max_occurrences: int,
    max_programs: int,
) -> list[Link]:
    homes, copies, remote = defaultdict(list), defaultdict(list), defaultdict(list)
    writers, users = defaultdict(list), defaultdict(list)

    def few_children(process: str) -> bool:
        return population.subgraphs[process] <= max_children

    def specific(key: str) -> bool:
        return not population.is_common(key, max_occurrences, max_programs)

    for alert in alerts:
        graph = alert.graph
        for node, data in graph.nodes(data=True):
            item = entity_of(node, data)
            if is_process(data):
                if few_children(item):
                    (copies if data.get("is_replica") else homes)[item].append(alert.key)
                if (parent := parents.get(item)) and few_children(parent):
                    copies[parent].append(alert.key)
            elif data["type"] in FLOW_TYPES and (address := address_of(data.get("name"))) and specific(address):
                remote[address].append(alert.key)
        for source, target, edge in graph.edges(data=True):
            data = graph.nodes[target]
            name = str(data.get("name") or "")
            if is_process(data) or NOT_EXCHANGED.search(name):
                continue
            if data["type"] in FLOW_TYPES and address_of(name):
                continue
            item = entity_of(target, data)
            if not specific(item):
                continue
            groups = set(edge.get("event_groups") or ())
            actor = entity_of(source, graph.nodes[source])
            if groups & WRITE:
                writers[item].append((seconds(edge.get("first_seen")), alert.key, actor))
            if groups & USE:
                users[item].append((seconds(edge.get("last_seen")), alert.key, actor))

    links = {}
    for kind, first, others in (("process", homes, copies), ("remote", remote, {})):
        for item in first.keys() | others.keys():
            # The subgraph in which a process acts is the hub of its copies.
            hub, *rest = dict.fromkeys([*first.get(item, ()), *others.get(item, ())])
            for other in rest:
                links[hub, other, item] = Link(hub, other, item, kind)
    for item, written in writers.items():
        for first, writer, author in written:
            for last, user, reader in users.get(item, ()):
                if writer != user and author != reader and (first is None or last is None or first <= last):
                    links.setdefault((writer, user, item), Link(writer, user, item, "object"))
    return list(links.values())


def _components(alerts: Sequence[Alert], links: Iterable[Link]) -> list[list[tuple[str, int]]]:
    graph = nx.Graph()
    graph.add_nodes_from(alert.key for alert in alerts)
    graph.add_edges_from((link.source, link.target) for link in links)
    return [sorted(component) for component in nx.connected_components(graph)]


def correlate(
    alerts: Sequence[Alert],
    population: Population | None = None,
    parents: Mapping[str, str] | None = None,
    *,
    mode: str = "causal",
    max_children: int = MAX_CHILDREN,
    max_occurrences: int = MAX_OCCURRENCES,
    max_programs: int = MAX_PROGRAMS,
) -> tuple[list[list[Alert]], list[Link]]:
    """Group alerts into incidents, ordered by the sum of their alert scores.

    ``population`` should cover the unflagged subgraphs too; by default it is the alerts only.
    ``parents`` maps a process to the parent recorded in the log, if that is available.
    """
    if mode == "shared":
        links = _shared_links(alerts)
    elif mode == "causal":
        population = population or Population.of((alert.graph for alert in alerts), parents)
        links = _causal_links(alerts, population, parents or {}, max_children, max_occurrences, max_programs)
    else:
        raise ValueError(f"unknown correlation mode {mode!r}")
    by_key = {alert.key: alert for alert in alerts}
    incidents = [[by_key[key] for key in keys] for keys in _components(alerts, links)]
    incidents.sort(key=lambda items: -sum(item.score for item in items))
    return incidents, links
