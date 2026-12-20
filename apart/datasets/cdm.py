"""DARPA TC Engagement 3 (CDM18) audit logs -> one provenance graph per archive member."""

from __future__ import annotations

import json
import re
import shlex
import tarfile
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path, PurePosixPath

import networkx as nx

from apart.datasets.registry import READ_SIZE, Dataset

# Six event groups: create/execute, open/connect, close/unlink, write/send, read/receive, modify.
_BASE_EVENTS = {
    "EVENT_EXECUTE": 0,
    "EVENT_OPEN": 1, "EVENT_CONNECT": 1, "EVENT_MMAP": 1,
    "EVENT_UNLINK": 2,
    "EVENT_WRITE": 3, "EVENT_SENDMSG": 3,
    "EVENT_READ": 4, "EVENT_RECVMSG": 4,
    "EVENT_MODIFY_FILE_ATTRIBUTES": 5,
}
_UNIX_EVENTS = {
    **_BASE_EVENTS,
    "EVENT_CREATE_OBJECT": 0, "EVENT_FORK": 0,
    "EVENT_ACCEPT": 1, "EVENT_LINK": 1,
    "EVENT_CLOSE": 2,
    "EVENT_CHANGE_PRINCIPAL": 5, "EVENT_RENAME": 5, "EVENT_TRUNCATE": 5,
}
_CADETS_EVENTS = {
    **_UNIX_EVENTS,
    "EVENT_SENDTO": 3, "EVENT_FLOWS_TO": 3,
    "EVENT_MODIFY_PROCESS": 4, "EVENT_LSEEK": 4, "EVENT_RECVFROM": 4,
}
EVENT_GROUPS = {
    "trace": {**_UNIX_EVENTS, "EVENT_CLONE": 0, "EVENT_LOADLIBRARY": 4, "EVENT_MPROTECT": 5},
    "theia": {**_BASE_EVENTS, "EVENT_SENDTO": 3, "EVENT_RECVFROM": 4, "EVENT_MPROTECT": 5},
    "cadets": _CADETS_EVENTS,
    "fivedirections": {**_CADETS_EVENTS, "EVENT_CREATE_THREAD": 0, "EVENT_LOADLIBRARY": 4, "EVENT_UPDATE": 5},
}
LINEAGE_EVENTS = {"EVENT_CREATE_OBJECT", "EVENT_FORK", "EVENT_CLONE", "EVENT_CREATE_THREAD"}

_UUID = r'\{"com\.bbn\.tc\.schema\.avro\.cdm18\.UUID":"(.*?)"\}'
_FIELDS = {
    "uuid": re.compile(r'uuid":"(.*?)"'),
    "type": re.compile(r'type":"(.*?)"'),
    "subject": re.compile(rf'subject":{_UUID}'),
    "object": re.compile(rf'predicateObject":{_UUID}'),
    "object_path": re.compile(r'predicateObjectPath":\{"string":"(.*?)"\}'),
    "command_line": re.compile(r'cmdLine":\{"string":"((?:\\.|[^"\\])*)"\}'),
    "timestamp": re.compile(r'timestampNanos":\s*(\d+)'),
    "remote_address": re.compile(r'remoteAddress":"(.*?)"'),
    "remote_port": re.compile(r'remotePort":\s*(\d+)'),
    "parent": re.compile(rf'parentSubject":{_UUID}'),
}
# The fields of an event record, the bulk of a log, are read with str.find, which is faster: a
# field is the text from the first occurrence of its start up to the next occurrence of its end,
# as the pattern start(.*?)end of _FIELDS finds it (a line holds no newline but its last character).
_UUID_START = '{"com.bbn.tc.schema.avro.cdm18.UUID":"'
_TYPE = ('type":"', '"')
_SUBJECT = (f'subject":{_UUID_START}', '"}')
_OBJECT = (f'predicateObject":{_UUID_START}', '"}')
_OBJECT_PATH = ('predicateObjectPath":{"string":"', '"}')
_TIMESTAMP = 'timestampNanos":'
_DIGITS = re.compile(r"\s*(\d+)")
# THEIA and TRACE keep names in the free-form property map of a record.
_NAME_FIELDS = {
    "theia": {
        "file_name": re.compile(r'"map"\s*:\s*\{[^}]*"filename"\s*:\s*"([^"]+)"'),
        "process_name": re.compile(r'"map"\s*:\s*\{[^}]*"path"\s*:\s*"([^"]+)"'),
    },
    "trace": {
        "file_name": re.compile(r'map":\{"path":"(.*?)"'),
        "process_name": re.compile(r'map":\{"name":"(.*?)"'),
    },
}
_RECORDS = ("Event", "Subject", "FileObject", "NetFlowObject")
_MISSING = "NULL"


def _value(line: str, field: tuple[str, str]) -> str:
    start, end = field
    position = line.find(start)
    if position < 0:
        return _MISSING
    position += len(start)
    stop = line.find(end, position)
    return line[position:stop] if stop >= 0 else _MISSING


def _is_name(value: str) -> bool:
    return value != _MISSING and "unknown" not in value.lower() and bool(value.strip())


def _executable(command_line: str) -> str:
    """First word of a (JSON-escaped) command line."""
    if not _is_name(command_line):
        return _MISSING
    try:
        command_line = json.loads(f'"{command_line}"')
    except json.JSONDecodeError:
        pass
    try:
        words = shlex.split(command_line, posix=True)
    except ValueError:
        words = command_line.strip().split(maxsplit=1)
    return words[0] if words else _MISSING


class CdmParser:
    """Turns the records of one partition into a provenance graph.

    Entities (type and name) are kept over partitions, since an archive records an entity
    once and later files only refer to it. The event counts of a node cover the events of
    its own partition only.
    """

    def __init__(self, dataset: Dataset, malicious: set[str]):
        self.options = dataset.options
        self.events = EVENT_GROUPS[dataset.name]
        self.patterns = {**_FIELDS, **_NAME_FIELDS.get(dataset.name, {})}
        self.file_object_type = self.options.get("file_object_type", "FILE_OBJECT_FILE")
        self.malicious = malicious
        # FiveDirections records are matched by the bare record name.
        loose = self.options.get("loose_record_match", False)
        self.markers = [(kind, kind if loose else f"com.bbn.tc.schema.avro.cdm18.{kind}") for kind in _RECORDS]
        self.object_path_from_events = self.options.get("object_path_from_events", False)
        self.process_name_from_execute = self.options.get("process_name_from_execute", False)
        self.require_known_nodes = self.options.get("require_known_nodes", False)
        self.event_count = 0  # event records read, over all partitions
        self.parents: dict[str, str] = {}  # process -> parent recorded in its Subject record
        self.nodes: dict[str, list] = {}  # uuid -> [type, name]

    def _field(self, name: str, line: str) -> str:
        pattern = self.patterns.get(name)
        match = pattern.search(line) if pattern else None
        return match.group(1) if match else _MISSING

    def parse(self, partition: str, lines: Iterable[bytes]) -> nx.DiGraph:
        self.counts: defaultdict[str, list[int]] = defaultdict(lambda: [0] * 12)
        self.weights: defaultdict[tuple[str, str], int] = defaultdict(int)
        self.times: dict[tuple[str, str], tuple[int, int]] = {}
        self.lineage: set[tuple[str, str]] = set()
        self.operations: defaultdict[tuple[str, str], int] = defaultdict(int)  # bit mask of event groups
        # CADETS can report an execute event before the record of the process itself.
        self.executed: dict[str, str] = {}
        handlers = {
            "Event": self._event,
            "Subject": self._subject,
            "FileObject": self._file,
            "NetFlowObject": self._flow,
        }
        for raw in lines:
            line = raw.decode("utf-8", errors="replace")
            for kind, marker in self.markers:
                if marker in line:
                    if kind == "Event":
                        self.event_count += 1
                    handlers[kind](line)
                    break
        return self._graph(partition)

    def _event(self, line: str) -> None:
        event = _value(line, _TYPE)
        group = self.events.get(event)
        if group is None:
            return
        subject, target = _value(line, _SUBJECT), _value(line, _OBJECT)
        if subject == _MISSING or target == _MISSING:
            return
        nodes = self.nodes
        path = _value(line, _OBJECT_PATH) if self.object_path_from_events else _MISSING
        if self.process_name_from_execute and event == "EVENT_EXECUTE" and _is_name(path):
            self.executed.setdefault(subject, path)
            if nodes.get(subject, [None])[0] == "PROCESS":
                nodes[subject][1] = self.executed[subject]
        if self.require_known_nodes and (subject not in nodes or target not in nodes):
            return
        if target in nodes and _is_name(path):
            nodes[target][1] = path

        self.counts[subject][group] += 1
        self.counts[target][group + 6] += 1
        edge = (subject, target)
        if subject == target or (target, subject) in self.weights:
            return
        self.weights[edge] += 1
        self.operations[edge] |= 1 << group
        if event in LINEAGE_EVENTS:
            self.lineage.add(edge)
        timestamp = self._timestamp(line)
        if timestamp != _MISSING:
            moment = int(timestamp)
            span = self.times.get(edge)
            if span is None:
                self.times[edge] = (moment, moment)
            elif not span[0] <= moment <= span[1]:
                self.times[edge] = (min(span[0], moment), max(span[1], moment))

    def _timestamp(self, line: str) -> str:
        position = line.find(_TIMESTAMP)
        if position < 0:
            return _MISSING
        match = _DIGITS.match(line, position + len(_TIMESTAMP))
        # Without digits here the pattern of _FIELDS goes on to a later occurrence.
        return match.group(1) if match else self._field("timestamp", line)

    def _subject(self, line: str) -> None:
        uuid = self._field("uuid", line)
        name = self._field("process_name", line)
        if not _is_name(name):
            name = _executable(self._field("command_line", line))
        if not _is_name(name):
            name = self.executed.get(uuid, _MISSING)
        known = self.nodes.get(uuid)
        if not _is_name(name) and known is not None and known[0] == "PROCESS" and _is_name(known[1]):
            name = known[1]
        self.nodes[uuid] = ["PROCESS", name]
        parent = self._field("parent", line)
        if parent != _MISSING:
            self.parents[uuid] = parent

    def _file(self, line: str) -> None:
        if self._field("type", line) == self.file_object_type:
            self.nodes[self._field("uuid", line)] = ["FILE", self._field("file_name", line)]

    def _flow(self, line: str) -> None:
        address = self._field("remote_address", line).strip()
        name = f"{address}:{self._field('remote_port', line).strip()}"
        invalid = address == "NA" or name.upper() in {"NA:0", "NETLINK:0", "NA:NA"}
        if not (invalid and self.options.get("drop_invalid_flows")):
            self.nodes[self._field("uuid", line)] = ["FLOW", name]

    def _graph(self, partition: str) -> nx.DiGraph:
        graph = nx.DiGraph(partition=partition)
        for edge, weight in self.weights.items():
            source, target = edge
            if source not in self.nodes or target not in self.nodes:
                continue
            for node in edge:
                if node not in graph:
                    kind, name = self.nodes[node]
                    graph.add_node(
                        node, entity=node, type=kind, name=name,
                        malicious=node in self.malicious, counts=list(self.counts[node]),
                    )
            first, last = self.times.get(edge, (None, None))
            graph.add_edge(
                *edge, weight=weight, lineage=edge in self.lineage, first_seen=first, last_seen=last,
                event_groups=_groups(self.operations[edge]),
            )
        return graph


def _groups(mask: int) -> list[int]:
    return [group for group in range(6) if mask >> group & 1]


def _member_order(name: str) -> int:
    suffix = name.rsplit(".", 1)[-1]
    return int(suffix) if suffix.isdigit() else -1


def _extract(tar: tarfile.TarFile, member: tarfile.TarInfo) -> Iterable[bytes]:
    stream = tar.extractfile(member)
    assert stream is not None
    return stream


def _open_members(
    archive: Path, wanted: set[str], on_scan: Callable[[], None]
) -> Iterator[tuple[str, int, Iterable[bytes]]]:
    """Wanted members of a .tar.gz archive (name, size, lines), in chronological (numeric) order.

    The archives are usually written in that order, and then a single pass is enough.
    Otherwise the remaining members are located first (announced by ``on_scan``), which
    reads the whole archive.
    """
    pending = sorted(wanted, key=_member_order)
    with archive.open("rb", buffering=READ_SIZE) as compressed, tarfile.open(fileobj=compressed, mode="r:gz") as tar:
        for member in tar:
            name = PurePosixPath(member.name).name
            if not member.isfile() or name not in wanted:
                continue
            if name != pending[0]:
                break
            yield pending.pop(0), member.size, _extract(tar, member)
            if not pending:
                return
        on_scan()
        members = {PurePosixPath(member.name).name: member for member in tar.getmembers() if member.isfile()}
        for name in pending:
            if name in members:
                yield name, members[name].size, _extract(tar, members[name])


def _report_lines(stream: Iterable[bytes], size: int, report: Callable[[float], None]) -> Iterator[bytes]:
    position = 0
    for number, line in enumerate(stream):
        if number % 100_000 == 0:
            report(position / size)
        position += len(line)
        yield line


def iter_graphs(
    dataset: Dataset,
    directory: Path,
    malicious: set[str],
    progress: Callable[[float, str], None],
    statistics: dict | None = None,
) -> Iterator[tuple[str, nx.DiGraph]]:
    """Yield (partition, graph). ``statistics`` receives the number of audit events read
    ("events") and the parent recorded for every process ("parents")."""
    parser = CdmParser(dataset, malicious)
    total, done = len(dataset.partitions), 0
    for archive in dataset.archives:
        stem = archive.filename.removesuffix(".tar.gz")
        wanted = {name for name in dataset.partitions if name == stem or name.startswith(f"{stem}.")}

        def announce() -> None:
            progress(done / total, "locating log files in the archive")  # noqa: B023

        for name, size, stream in _open_members(directory / archive.filename, wanted, announce):

            def report(fraction: float, before: int = done) -> None:
                progress((before + fraction) / total, f"partition {before + 1}/{total}")

            graph = parser.parse(name, _report_lines(stream, size, report))
            if statistics is not None:
                statistics["events"], statistics["parents"] = parser.event_count, parser.parents
            yield name, graph
            done += 1
