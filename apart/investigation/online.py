"""Investigation behind the detector: alerts come in, attacks with a number come out.

A ``Monitor`` follows one log. It receives the subgraphs of one stretch of the log after the other,
with the detector's scores, and uses nothing but what it has seen so far. The alerts of the last
day are investigated together, so that an attack that continues in the next stretch extends the
incident found before instead of starting another one. Alerts of an incident that is still active
are kept for as long as it is.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import networkx as nx

from .correlation import Alert, Population, entity_of, seconds
from .focus import History, Incident, investigate
from .summary import build_attack_graph

DAY = 24 * 3600


@dataclass
class Attack:
    """An incident that keeps its number while it grows."""

    number: int
    incident: Incident
    start: float | None  # first event of its seeds when it was found

    @property
    def processes(self) -> set[str]:
        return {node for node, data in self.incident.graph.nodes(data=True) if data["kind"] == "process"}

    @property
    def last(self) -> float:
        return _latest(self.incident.graph)


@dataclass
class _Stretch:
    alerts: list[Alert]
    population: Population
    end: float


def _latest(graph: nx.DiGraph) -> float:
    """Time of the last event; subgraphs and merged graphs name the attribute differently."""
    times = (edge["last"] if "last" in edge else seconds(edge.get("last_seen")) for *_, edge in graph.edges(data=True))
    return max((time for time in times if time is not None), default=float("-inf"))


class Monitor:
    """``internal`` lists the networks of the monitored site, ``parents`` the recorded lineage."""

    def __init__(
        self, internal: Sequence[str] = (), parents: Mapping[str, str] | None = None, *, window: float = DAY, **limits
    ):
        self.history, self.parents, self.window, self.limits = History(internal), parents or {}, window, limits
        self.attacks: dict[int, Attack] = {}
        self._stretches: list[_Stretch] = []
        self._found = 0

    def add(
        self, name: str, graphs: Sequence[nx.DiGraph], scores: Sequence[float], threshold: float
    ) -> tuple[list[Attack], list[int]]:
        """Take in one stretch of the log.

        Returns the attacks that are new or have changed, and the numbers of those that turned out
        to be part of another one.
        """
        self.history.add(graphs)
        alerts = [
            Alert((name, index), graph, float(score) - threshold)
            for index, (graph, score) in enumerate(zip(graphs, scores, strict=True))
            if score >= threshold
        ]
        now = max(map(_latest, graphs), default=float("-inf"))
        self._stretches.append(_Stretch(alerts, Population.of(graphs, self.parents), now))
        self._forget(now)
        if not alerts:
            return [], []
        kept = [alert for stretch in self._stretches for alert in stretch.alerts]
        population = Population.together(stretch.population for stretch in self._stretches)
        incidents = investigate(build_attack_graph(kept, self.parents, population), self.history, **self.limits)
        return self._number(incidents)

    def _forget(self, now: float) -> None:
        """Drop what is older than the window, except for the alerts of attacks that go on."""
        active = {
            process
            for attack in self.attacks.values()
            if attack.last >= now - self.window
            for process in attack.processes
        }
        for stretch in self._stretches:
            if stretch.end < now - self.window:
                stretch.population = Population()
                stretch.alerts = [
                    alert
                    for alert in stretch.alerts
                    if any(entity_of(node, data) in active for node, data in alert.graph.nodes(data=True))
                ]
        self._stretches = [stretch for stretch in self._stretches if stretch.alerts or stretch.end >= now - self.window]

    def _number(self, incidents: list[Incident]) -> tuple[list[Attack], list[int]]:
        changed, merged = [], []
        for incident in incidents:
            known = sorted(
                number
                for number, attack in self.attacks.items()
                if attack.incident.seeds.keys() & incident.seeds.keys()
            )
            if known:
                first, *rest = known
                for number in rest:
                    del self.attacks[number]
                merged += rest
                attack = self.attacks[first]
                same = (
                    attack.incident.graph.nodes == incident.graph.nodes
                    and attack.incident.graph.edges == incident.graph.edges
                )
                attack.incident = incident
                if same and not rest:
                    continue
            else:
                self._found += 1
                times = [
                    edge["first"]
                    for *_, edge in incident.graph.edges(incident.seeds, data=True)
                    if edge["first"] is not None
                ]
                attack = self.attacks[self._found] = Attack(self._found, incident, min(times, default=None))
            changed.append(attack)
        return changed, merged
