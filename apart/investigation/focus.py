"""Localization of the attack inside anomalous subgraphs, at the level of processes.

The detector rates whole subgraphs, and some of them hold thousands of unrelated processes. This
module starts from the few processes that stand out by themselves and follows causality from there.

Seeds, found without labels from a ``History`` of all subgraphs:

* a process that contacts an external address which different programs contact. Ordinary sites are
  visited by one program, the browser; different tools of one attacker report to the same server;
* a process of a program that appears in one short burst only, if the history is long enough to
  tell: in at most ``burst_share`` of all half-hour slots, and all of them within a day. Jobs that
  run every night or every week are no bursts.

Seeds belong to one incident if they are causally connected, directly or through one process, or
if they use the same file and at least half of its users are seeds.

From the seeds, ``investigate`` first follows the parents up to a shell or session manager, however
long the chain is. Then it goes back to parents and to the process that wrote the program file,
and forward to children and to processes that run a file written by the seed. Reading a file is not
enough: a process that searches the disk would depend on everything else. Processes that contact
the same suspicious external address or run the same program under the same parent join. Every hop
adds causes, effects and such peers in turn, causes first because they lead to the entry point. If
not all of them fit into ``max_processes`` process nodes of the summary, programs that run rarely
take precedence; the parents found first are not counted. After ``max_hops`` hops the search ends.
"""

from __future__ import annotations

import ipaddress
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import networkx as nx

from .correlation import (
    FLOW_TYPES,
    MAX_CHILDREN,
    USE,
    WRITE,
    address_of,
    clean_name,
    executable,
    is_process,
    seconds,
)
from .summary import _resource_group, summarize

SLOT, BURST = 1800, 24 * 3600  # seconds
KERNEL = "system"  # process 4 of Windows; it writes cached files back for every other process
_DIGITS = re.compile(r"[0-9a-f]{8,}|\d+")


def program_of(name) -> str:
    """Program name with numbers masked, so that versions and random suffixes fall together."""
    return _DIGITS.sub("#", executable(clean_name(name)))


@dataclass
class History:
    """When each program ran and which programs contacted each external address."""

    internal: Sequence[str] = ()  # networks of the monitored site, besides the private ranges
    slots: set = field(default_factory=set)
    programs: defaultdict = field(default_factory=lambda: defaultdict(set))
    contacts: defaultdict = field(default_factory=lambda: defaultdict(set))

    def __post_init__(self):
        self._networks = [ipaddress.ip_network(item) for item in self.internal]

    def is_external(self, address: str | None) -> bool:
        try:
            parsed = ipaddress.ip_address(address or "")
        except ValueError:
            return False
        inside = any(parsed.version == network.version and parsed in network for network in self._networks)
        return parsed.is_global and not parsed.is_multicast and not inside

    def add(self, graphs: Iterable[nx.DiGraph]) -> None:
        for graph in graphs:
            for source, target, edge in graph.edges(data=True):
                program, data = program_of(graph.nodes[source].get("name")), graph.nodes[target]
                times = [seconds(edge.get(key)) for key in ("first_seen", "last_seen")]
                active = {int(time // SLOT) for time in times if time is not None}
                self.slots |= active
                if program:
                    self.programs[program] |= active
                if is_process(data):
                    if child := program_of(data.get("name")):
                        self.programs[child] |= active
                elif (
                    program and data["type"] in FLOW_TYPES and self.is_external(address := address_of(data.get("name")))
                ):
                    self.contacts[address].add(program)

    def shared_addresses(self) -> set[str]:
        return {address for address, programs in self.contacts.items() if len(programs) > 1}

    def reporting_addresses(self, max_contacts: int = 5) -> set[str]:
        """Addresses contacted by different programs, or by one that contacts hardly any others.

        A browser visits many sites, so that its sites say nothing about the processes behind them.
        """
        contacted = defaultdict(int)
        for programs in self.contacts.values():
            for program in programs:
                contacted[program] += 1
        return {
            address
            for address, programs in self.contacts.items()
            if len(programs) > 1 or all(contacted[program] <= max_contacts for program in programs)
        }

    def activity(self, name) -> int:
        """Number of half-hour slots in which the program ran."""
        return len(self.programs.get(program_of(name), ()))

    def burst_programs(self, share: float) -> set[str]:
        return {
            program
            for program, active in self.programs.items()
            if active and len(active) <= share * len(self.slots) and (max(active) - min(active)) * SLOT < BURST
        }


@dataclass
class Incident:
    graph: nx.DiGraph  # selected processes with their resources
    summary: nx.DiGraph
    seeds: dict[str, str]  # process: reason
    complete: bool  # nothing further is causally connected
    addresses: frozenset[str] = frozenset()  # external addresses that different programs contact

    @property
    def corroborated(self) -> bool:
        """Whether more than one program that happened to run for the first time stands behind it."""
        reasons = set(self.seeds.values())
        return len(reasons) > 1 or any(reason.startswith("contacts") for reason in reasons)


def find_seeds(graph: nx.DiGraph, history: History, burst_share: float = 0.01) -> dict[str, str]:
    """Processes of a merged attack graph that stand out by themselves, with the reason."""
    shared, burst, seeds = history.shared_addresses(), history.burst_programs(burst_share), {}
    for node, data in graph.nodes(data=True):
        if data["kind"] != "process":
            continue
        if (program := program_of(data["name"])) in burst:
            seeds[node] = f"program {program} ran in a single burst"
        for other in graph.successors(node):
            if graph.nodes[other]["kind"] == "flow" and (address := address_of(graph.nodes[other]["name"])) in shared:
                seeds[node] = f"contacts {address}, as do other programs"
                break
    return seeds


def _runs(process: str, file: str) -> bool:
    """Whether the file is the program of the process; the kernel cuts names after 15 characters."""
    program, image = executable(process), file.rsplit("/", 1)[-1].lower()
    return bool(program) and (image == program or len(program) == 15 and image.startswith(program))


def _path(name: str) -> str | None:
    """Full path of a program or file in lower case, if the log has it."""
    name = clean_name(name).lower()
    return name if "/" in name else None


class _Causality:
    """Direct causes and effects of the processes of a merged attack graph."""

    def __init__(self, graph: nx.DiGraph, history: History, max_children: int):
        self.before, self.after, self.peers = defaultdict(set), defaultdict(set), defaultdict(set)
        self.graph, self.children, self.parents = graph, defaultdict(set), defaultdict(set)
        contacts, reporting = defaultdict(set), history.reporting_addresses()
        process = {node for node, data in graph.nodes(data=True) if data["kind"] == "process"}
        images, ended = defaultdict(set), {}  # some logs do not show that a process reads its program file
        for node in process:
            if path := _path(graph.nodes[node]["name"]):
                images[path].add(node)
                ended[node] = max(
                    (edge["last"] for *_, edge in graph.out_edges(node, data=True) if edge["last"] is not None),
                    default=None,
                )
        for a, b, edge in graph.edges(data=True):
            if a in process and b in process and (edge["lineage"] or 0 in edge["operations"]):
                self.children[a].add(b)
        for parent, children in self.children.items():
            for child in children:
                self.after[parent].add(child)
                if len(children) <= max_children:
                    self.before[child].add(parent)
                    self.parents[child].add(parent)
        self.drops = defaultdict(lambda: defaultdict(set))  # writer: program file: processes that run it
        for node, data in graph.nodes(data=True):
            if data["kind"] == "flow":
                if (address := address_of(data["name"])) in reporting:
                    contacts[address] |= set(graph.predecessors(node))
            elif data["kind"] == "file" and data["name"]:
                edges = [(user, graph.edges[user, node]) for user in graph.predecessors(node)]
                # Operation 0 creates a file on Windows, but executes it on the other systems.
                writing = WRITE | {0} if data["name"][1:2] == ":" else WRITE
                writers = [
                    (user, edge["first"])
                    for user, edge in edges
                    if edge["operations"] & writing and executable(graph.nodes[user]["name"]) != KERNEL
                ]
                runs = {
                    user: edge["last"]
                    for user, edge in edges
                    if edge["operations"] & USE and _runs(graph.nodes[user]["name"], data["name"])
                }
                runs |= {node: ended[node] for node in images.get(_path(data["name"]), set()) - runs.keys()}
                for user, last in runs.items():
                    for writer, start in writers:
                        if (
                            writer != user
                            and not _runs(graph.nodes[writer]["name"], data["name"])
                            and (start is None or last is None or start <= last)
                        ):
                            self.drops[writer][node].add(user)
        for writer, files in self.drops.items():
            if len(files) > max_children:  # an installer
                continue
            for users in files.values():
                self.after[writer] |= users
                for user in users:
                    self.before[user].add(writer)
        for users in contacts.values():
            for user in users:
                self.peers[user] |= users - {user}

    def dropped_between(self, processes: set[str]) -> set[str]:
        """Program files that one of the processes wrote and another one runs."""
        return {
            file
            for writer in processes & self.drops.keys()
            for file, users in self.drops[writer].items()
            if users & processes
        }

    def ancestors(self, nodes: set[str]) -> set[str]:
        found, pending = set(), list(nodes)
        while pending:
            new = self.parents[pending.pop()] - found
            found |= new
            pending += new
        return found

    def siblings(self, node: str) -> set[str]:
        """Other children of the same parents that run the same program."""
        program = program_of(self.graph.nodes[node]["name"])
        return {
            other
            for parent in self.before[node]
            for other in self.children[parent]
            if other != node and program and program_of(self.graph.nodes[other]["name"]) == program
        }


def investigate(
    graph: nx.DiGraph,
    history: History,
    *,
    max_nodes: int = 60,
    max_processes: int = 20,
    max_hops: int = 2,
    max_children: int = MAX_CHILDREN,
    burst_share: float = 0.01,
) -> list[Incident]:
    """Incidents around the seeds of a merged graph of all alerts, those with most seeds first.

    Directories are coarsened until a summary has at most about ``max_nodes`` nodes.
    """
    seeds = find_seeds(graph, history, burst_share)
    shared = history.shared_addresses()
    for _, data in graph.nodes(data=True):  # siblings that report to such an address may be merged
        if data["kind"] == "flow" and (address := address_of(data["name"])) in shared:
            data["specific"] = address
    causality = _Causality(graph, history, max_children)

    def view(processes: set[str], source: nx.DiGraph = graph) -> nx.DiGraph:
        resources = {
            other
            for node in processes
            for other in (*source.successors(node), *source.predecessors(node))
            if source.nodes[other]["kind"] != "process"
        }
        return source.subgraph(processes | resources)

    # To count processes, one resource stands for all that the same processes use in the same place:
    # the summary merges them anyway, and a port scan has tens of thousands of them.
    place = {}
    for node, data in graph.nodes(data=True):
        if data["kind"] != "process":
            key = (
                data["kind"],
                _resource_group(data["kind"], data["name"]),
                frozenset(graph.predecessors(node)),
                frozenset(graph.successors(node)),
            )
            if key not in place or data["specific"] and not graph.nodes[place[key]]["specific"]:
                place[key] = node
    small = nx.DiGraph(
        graph.subgraph(
            {node for node, data in graph.nodes(data=True) if data["kind"] == "process"} | set(place.values())
        )
    )

    # Seeds meet in each other, in one other process, or in a file used mostly by seeds.
    together = nx.Graph()
    together.add_nodes_from(seeds)
    reach = {seed: causality.before[seed] | causality.after[seed] | causality.peers[seed] for seed in seeds}
    meeting, own = defaultdict(list), defaultdict(set)
    for node in {other for seed in seeds for other in graph.successors(seed)}:
        if graph.nodes[node]["kind"] == "file" and graph.nodes[node]["name"]:
            users = set(graph.predecessors(node))
            if 2 * len(users & seeds.keys()) >= len(users):
                for seed in users & seeds.keys():
                    own[seed].add(node)
    for seed, near in reach.items():
        for other in near | {seed} | own[seed]:
            meeting[other].append(seed)
    for group in meeting.values():
        together.add_edges_from((group[0], other) for other in group[1:])

    incidents, claimed = [], set(seeds)  # a process belongs to the incident with the most seeds near it
    for component in sorted(nx.connected_components(together), key=len, reverse=True):
        back, forth, chosen, complete = set(component), set(component), set(component), False
        limit = max_processes

        def size(processes: set[str]) -> int:
            return sum(data["kind"] == "process" for _, data in summarize(view(processes, small)).nodes(data=True))

        def take(new: set[str]) -> set[str]:
            """Add the processes, or as many of their programs as fit, rare programs first."""
            nonlocal chosen, complete
            new = new - claimed - chosen  # noqa: B023 (used within the iteration)
            complete &= not new
            if not new or size(chosen | new) <= limit:  # noqa: B023 (used within the iteration)
                chosen |= new
                return new
            programs, taken = defaultdict(set), set()
            for node in new:
                programs[program_of(graph.nodes[node]["name"])].add(node)
            for name in sorted(programs, key=lambda name: (history.activity(name), name)):
                if size(chosen | programs[name]) <= limit:  # noqa: B023 (used within the iteration)
                    chosen |= programs[name]
                    taken |= programs[name]
            return taken

        if lineage := causality.ancestors(component) - claimed:
            limit += size(chosen | lineage) - size(chosen)
            chosen |= lineage
            back |= lineage
        for _ in range(max_hops):
            complete = True
            causes = take(set().union(*(causality.before[node] for node in back)))
            effects = take(set().union(*(causality.after[node] for node in forth)))
            peers = take(
                set().union(
                    *(causality.peers[node] | causality.siblings(node) for node in back | forth | causes | effects)
                )
            )
            back, forth = causes | peers, effects | peers
            if complete or not back | forth:
                break
        claimed |= chosen
        found = view(chosen)
        summary = summarize(found, max_nodes=max_nodes, keep=causality.dropped_between(chosen))
        addresses = {address_of(data["name"]) for _, data in found.nodes(data=True) if data["kind"] == "flow"} & shared
        incidents.append(
            Incident(found, summary, {node: seeds[node] for node in component}, complete, frozenset(addresses))
        )
    return incidents
