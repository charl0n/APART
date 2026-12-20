"""Export of summary graphs: JSON with the evidence behind every node, and a drawing as PDF.

The drawing is a process tree read from left to right, with time running down. Every process node
(gear) is a card that lists the files (sheet) and addresses (globe) it used, so that lines are left
for what connects processes: a solid one if a process starts another, a dashed one if it writes
the program that the other runs. An orange globe is an external address that different programs
contact, a blue sheet a program that was written and then run. Nothing in it comes from labels.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Collection
from datetime import datetime, timedelta, timezone

import networkx as nx

from .correlation import address_of, executable
from .focus import KERNEL, _runs
from .pdf import Page, measure
from .summary import OPERATIONS

EASTERN = timezone(timedelta(hours=-4))

# Accesses that nearly every process makes; a card counts them but does not name them.
_ROUTINE = re.compile(
    r"^/(usr/)?(local/)?(lib(32|64)?|share)/|^/etc/(ld\.so|libmap\.conf|fonts/|xdg/)|^/var/(run/ld-elf|cache/fontconfig/)"
    r"|^/proc/(filesystems|meminfo)$"
    r"|^c:/(windows|program files|pagefile\.sys|\$extend)|desktop\.ini$",
    re.IGNORECASE,
)
_COARSE = re.compile(r"^(/|[a-z]:/?)([^/]+/)?\*?$|^\(unnamed file\)$|\$", re.IGNORECASE)  # at most one directory deep
_DEVICE = re.compile(r"^/dev/(hpet|null|zero|tty|pts|u?random)")  # even written they say nothing
_BROADCAST = re.compile(r"^(NULL|ff0|fe80|22[4-9]\.|23\d\.|127\.|::1)|\.255:", re.IGNORECASE)

_INK, _MUTED, _LINE, _HEAD, _DARK, _BORDER = "#191919", "#666666", "#8a94a3", "#eef1f5", "#2b3340", "#c3cad4"
_ADDRESS, _PROGRAM = "#e8641f", "#257de0"  # shared external address, program written by one process and run by another
_WIDTH, _HEAD_HEIGHT, _ROW, _GAP_X, _GAP_Y, _MARGIN = 272, 40, 18, 88, 16, 20
_MAX_ROWS = 6


def clock(value: float | None) -> str:
    return "" if value is None else datetime.fromtimestamp(value, EASTERN).strftime("%m-%d %H:%M:%S")


def to_json(summary: nx.DiGraph, max_members: int | None = None) -> dict:
    """Nodes with label, count, time span and original entities; edges with operations and times."""
    return {
        "nodes": [
            {
                "id": node,
                "kind": data["kind"],
                "label": data["label"],
                "count": data["count"],
                "first": clock(data["first"]),
                "last": clock(data["last"]),
                "names": data["names"][:max_members],
                "entities": data["members"][:max_members],
            }
            for node, data in summary.nodes(data=True)
        ],
        "edges": [
            {
                "source": a,
                "target": b,
                "operations": [OPERATIONS[item] for item in sorted(edge["operations"])],
                "events": edge["weight"],
                "lineage": edge["lineage"],
                "first": clock(edge["first"]),
                "last": clock(edge["last"]),
            }
            for a, b, edge in sorted(summary.edges(data=True), key=lambda item: item[2]["first"] or 0)
        ],
    }


# ------------------------------------------------------------------------------------ text
def _fit(text: str, width: float, size: float, bold: bool = False) -> str:
    """The end of the text, which tells most about a path, cut to the width."""
    if measure(text, size, bold) <= width:
        return text
    while text and measure("…" + text, size, bold) > width:
        text = text[1:]
    return "…" + text


def _when(data: dict, day: str) -> str:
    """Time span of a node; the date is given where it differs from the ``day`` of the drawing."""
    first, last = clock(data["first"]), clock(data["last"])
    start = first.removeprefix(day + " ")
    return start if first == last else f"{start} – {last.removeprefix(first[:5] + ' ')}"


def _verb(kind: str, label: str, operations: set[int]) -> str:
    """The most telling operation in one word."""
    if kind == "process":
        return "open"
    if kind == "flow":
        return next(
            (
                word
                for needed, word in (({3, 4}, "exchange"), ({3}, "send"), ({4}, "receive"), ({1}, "connect"))
                if needed <= operations
            ),
            "close",
        )
    start = "create" if label[1:2] == ":" else "create/run"  # the logs of the other systems do not tell them apart
    return next(
        (
            word
            for number, word in ((3, "write"), (0, start), (5, "modify"), (4, "read"), (1, "open"))
            if number in operations
        ),
        "close",
    )


# --------------------------------------------------------------------------------- content
def _programs(summary: nx.DiGraph) -> dict[tuple[int, int], set[int]]:
    """(writer, program file): processes that run the file."""
    process = [node for node, data in summary.nodes(data=True) if data["kind"] == "process"]
    result = {}
    for file, data in summary.nodes(data=True):
        names = {name.rsplit("/", 1)[-1].lower() for name in data["names"] if name}
        if data["kind"] != "file" or len(names) != 1:
            continue
        runs = {
            node for node in process if any(_runs(name, data["label"]) for name in summary.nodes[node]["names"] if name)
        }
        for writer in summary.predecessors(file):
            edge = summary.edges[writer, file]
            # Operation 0 creates files only on Windows, where services also modify attributes of any program.
            writes = edge["operations"] & ({0, 3} if data["label"][1:2] == ":" else {3, 5})
            kernel = any(executable(name) == KERNEL for name in summary.nodes[writer]["names"])
            if writes and not kernel and writer not in runs:
                after = {
                    node
                    for node in runs
                    if edge["first"] is None
                    or summary.nodes[node]["last"] is None
                    or edge["first"] <= summary.nodes[node]["last"]
                }
                if after:
                    result[writer, file] = after
    return result


def _rows(summary: nx.DiGraph, node: int, addresses: Collection[str], programs: dict) -> tuple[list[dict], int]:
    """Resources to name on the card, the most telling first, and how many are left out."""
    rows, hidden = [], 0
    for other in summary.successors(node):
        data, edge = summary.nodes[other], summary.edges[node, other]
        if data["kind"] == "process" and (edge["lineage"] or 0 in edge["operations"]):
            continue  # drawn as a line
        mark = None
        if data["kind"] == "flow" and any(address_of(name) in addresses for name in data["names"]):
            mark = "address"
        elif (node, other) in programs:
            mark = "program"
        verb = _verb(data["kind"], data["label"], edge["operations"])
        written = verb in ("write", "create", "modify", "create/run")
        own = data["kind"] != "flow" and any(
            _runs(name, data["label"]) for name in summary.nodes[node]["names"] if name
        )
        if not mark and (
            own
            or data["kind"] == "file"
            and (
                _COARSE.search(data["label"])
                or all(_DEVICE.search(name) for name in data["names"])
                or not written
                and all(_ROUTINE.search(name) or not name for name in data["names"])
            )
            or data["kind"] == "flow"
            and _BROADCAST.search(data["label"])
        ):
            hidden += 1
            continue
        rank = (
            0
            if mark == "address"
            else 1
            if mark
            else 2
            if data["kind"] == "flow"
            else 3
            if written
            else 4
            if data["kind"] == "file"
            else 5
        )
        rows.append(
            {
                "rank": (rank, bool(_ROUTINE.search(data["label"])), summary.in_degree(other), edge["first"] or 0),
                "node": other,
                "mark": mark,
                "verb": verb,
            }
        )
    rows.sort(key=lambda row: row["rank"])
    shown = max(_MAX_ROWS, sum(row["mark"] is not None for row in rows))
    return rows[:shown], hidden + len(rows[shown:])


def _forest(summary: nx.DiGraph, process: list[int], programs: dict) -> tuple[dict, list]:
    """One parent for every process where there is one, and the links that the tree leaves out.

    Links are (source, target, program file), without a file if the source started the target. A
    process is linked to the first writer of its program, unless that also started it, or the
    program already ran further up and started itself again.
    """
    parent, others, starters = {}, [], defaultdict(set)

    def above(node: int) -> list[int]:
        found = []
        while node in parent:
            node = parent[node][0]
            found.append(node)
        return found

    def link(a: int, b: int, file: int | None) -> None:
        if b in parent or b in above(a):
            others.append((a, b, file))
        else:
            parent[b] = (a, file)

    for a, b, edge in sorted(summary.edges(data=True), key=lambda item: (item[2]["first"] or 0, *item[:2])):
        if summary.nodes[b]["kind"] == "process" and a != b and (edge["lineage"] or 0 in edge["operations"]):
            starters[b].add(a)
            link(a, b, None)

    writers = defaultdict(list)
    for (writer, file), runners in programs.items():
        edge = summary.edges[writer, file]
        for runner in runners:  # whoever wrote the content comes before whoever changed its attributes
            writers[runner].append((not edge["operations"] & {0, 3}, edge["first"] or 0, writer, file))
    for runner in process:
        sources = {writer for *_, writer, _ in writers[runner]}
        again = any(
            sources & {writer for *_, writer, _ in writers[other]} for other in above(runner) if other in writers
        )
        if sources and not again:
            handed = {
                file for *_, writer, file in writers[runner] if writer in starters[runner]
            }  # surely the right one
            *_, writer, file = min(item for item in writers[runner] if not handed or item[-1] in handed)
            if writer not in starters[runner]:
                link(writer, runner, file)
    return parent, others


# --------------------------------------------------------------------------------- drawing
def _elbow(x1: float, y1: float, x2: float, y2: float, middle: float) -> str:
    """Horizontal, vertical, horizontal, with round corners."""
    if abs(y2 - y1) < 1:
        return f"M{x1:.0f} {y1:.0f}H{x2:.0f}"
    radius = min(8, abs(y2 - y1) / 2)
    turn = radius if y2 > y1 else -radius
    side = radius if x2 > middle else -radius
    return (
        f"M{x1:.0f} {y1:.0f}H{middle - radius:.0f}Q{middle:.0f} {y1:.0f} {middle:.0f} {y1 + turn:.0f}"
        f"V{y2 - turn:.0f}Q{middle:.0f} {y2:.0f} {middle + side:.0f} {y2:.0f}H{x2:.0f}"
    )


def _lanes(spans: list[tuple[float, float]]) -> list[int]:
    """Order of the vertical parts of lines (from, to) side by side in a gap, with few crossings."""

    def crossings(order: list[int]) -> int:
        lane = {line: position for position, line in enumerate(order)}
        return sum(
            (lane[a] < lane[b] and min(spans[a]) < spans[b][0] < max(spans[a]))
            + (lane[a] > lane[b] and min(spans[a]) < spans[b][1] < max(spans[a]))
            for a in lane
            for b in lane
            if a != b
        )

    order, improved = list(range(len(spans))), True
    while improved:
        improved = False
        for first in range(len(order)):
            for second in range(first + 1, len(order)):
                other = order.copy()
                other[first], other[second] = other[second], other[first]
                if crossings(other) < crossings(order):
                    order, improved = other, True
    return [order.index(line) for line in range(len(spans))]


def _gear(page: Page, x: float, y: float, radius: float, colour: str) -> None:
    teeth, outline = 8, []
    for tooth in range(teeth):
        for turn, size in ((-0.30, 0.74), (-0.18, 1.0), (0.18, 1.0), (0.30, 0.74)):
            angle = 2 * math.pi * (tooth + turn) / teeth
            outline.append(f"{x + radius * size * math.cos(angle):.2f} {y + radius * size * math.sin(angle):.2f}")
    hole = [
        f"{x + radius * 0.34 * math.cos(math.pi * step / 8):.2f} {y + radius * 0.34 * math.sin(math.pi * step / 8):.2f}"
        for step in range(16)
    ]
    page.path(f"M{'L'.join(outline)}ZM{'L'.join(hole)}Z", fill=colour)


def _sheet(page: Page, x: float, y: float, radius: float, colour: str) -> None:
    left, right, top, bottom, fold = x - radius * 0.75, x + radius * 0.75, y - radius, y + radius, radius * 0.6
    page.path(
        f"M{left} {top}H{right - fold}L{right} {top + fold}V{bottom}H{left}ZM{right - fold} {top}V{top + fold}H{right}",
        stroke=colour,
    )


def _globe(page: Page, x: float, y: float, radius: float, colour: str) -> None:
    page.circle(x, y, radius, stroke=colour)
    page.circle(x, y, radius, 0.45, stroke=colour)
    page.path(f"M{x - radius} {y}H{x + radius}", stroke=colour)


def _arrow(page: Page, x: float, y: float, forward: bool, colour: str) -> None:
    back = x - 7 if forward else x + 7
    page.path(f"M{x} {y}L{back} {y - 3.5}L{back} {y + 3.5}Z", fill=colour)


def _height(rows: list[dict], hidden: int) -> int:
    """A process with nothing but routine accesses is a heading only."""
    return _HEAD_HEIGHT + ((len(rows) + bool(hidden)) * _ROW + 8 if rows else 0)


def _card(
    page: Page, summary: nx.DiGraph, node: int, x: float, y: float, rows: list[dict], hidden: int, day: str
) -> None:
    data, right = summary.nodes[node], x + _WIDTH - 10
    folder, _, name = (
        data["label"].rpartition("/")
        if "/" in data["label"] and " | " not in data["label"]
        else ("", "", data["label"])
    )
    page.rectangle(x, y, _WIDTH, _height(rows, hidden), 7, fill="#ffffff")
    page.rectangle(x, y, _WIDTH, _HEAD_HEIGHT, 7, flat=bool(rows), fill=_HEAD)
    page.rectangle(x, y, _WIDTH, _height(rows, hidden), 7, stroke=_BORDER)
    _gear(page, x + 20, y + _HEAD_HEIGHT / 2, 10, _DARK)
    many = f"×{data['count']}" if data["count"] > 1 else ""
    page.text(right, y + 17, many, 12, _INK, bold=True, right=True)
    page.text(x + 38, y + 17, _fit(name, right - x - 44 - measure(many, 12, True), 13, True), 13, _INK, bold=True)
    time = _when(data, day)
    page.text(right, y + 32, time, 10, _MUTED, right=True)
    if folder:
        page.text(x + 38, y + 32, _fit(folder + "/", right - x - 46 - measure(time, 10), 10), 10, _MUTED)
    for number, row in enumerate(rows):
        target, line = summary.nodes[row["node"]], y + _HEAD_HEIGHT + 17 + number * _ROW
        icon = {"process": _gear, "file": _sheet, "flow": _globe}[target["kind"]]
        icon(page, x + 20, line - 4, 5.5, {"address": _ADDRESS, "program": _PROGRAM}.get(row["mark"], _LINE))
        many = f"×{target['count']}" if target["count"] > 1 else ""
        page.text(right, line, many, 10, _MUTED, right=True)
        page.text(x + 38, line, row["verb"], 10, _MUTED)
        label = target["label"].rsplit("/", 1)[-1] if target["kind"] == "process" else target["label"]
        page.text(x + 90, line, _fit(label, right - x - 96 - measure(many, 10), 11), 11, _INK)
    if rows and hidden:
        page.text(x + 38, y + _HEAD_HEIGHT + 17 + len(rows) * _ROW, f"+ {hidden} more", 10, _MUTED)


def to_pdf(summary: nx.DiGraph, *, addresses: Collection[str] = ()) -> bytes:
    """One page with the drawing. ``addresses``: the external addresses that different programs contact."""
    process = sorted(
        (node for node, data in summary.nodes(data=True) if data["kind"] == "process"),
        key=lambda node: (summary.nodes[node]["first"] or 0, node),
    )
    programs = _programs(summary)
    content = {node: _rows(summary, node, set(addresses), programs) for node in process}
    place, lines = _layout(summary, process, content, *_forest(summary, process, programs))
    page = Page(
        max((x + _WIDTH for x, _ in place.values()), default=_WIDTH) + _MARGIN,
        max((y + _height(*content[node]) for node, (_, y) in place.items()), default=_HEAD_HEIGHT) + _MARGIN,
    )
    for (x1, y1), (x2, y2), middle, kind in lines:  # below the cards
        colour = _LINE if kind == "start" else _PROGRAM
        tip = x2 - 5 if x2 > middle else x2 + 5
        page.path(_elbow(x1, y1, tip, y2, middle), stroke=colour, width=1.5, dash="" if kind == "start" else "5 3")
        _arrow(page, x2, y2, x2 > middle, colour)
    day = min(
        (clock(summary.nodes[node]["first"])[:5] for node in process if summary.nodes[node]["first"] is not None),
        default="",
    )
    for node in process:
        _card(page, summary, node, *place[node], *content[node], day)
    return page.to_bytes()


def _layout(summary: nx.DiGraph, process: list[int], content: dict, parent: dict, others: list) -> tuple[dict, list]:
    """Upper left corner of every card, and the lines as (from, to, where they turn, kind)."""
    height = {node: _height(*content[node]) for node in process}
    children = defaultdict(list)
    for node in process:  # in order of time
        if node in parent:
            children[parent[node][0]].append(node)
    linked = {node for a, b, _ in others for node in (a, b)}
    roots = [node for node in process if node not in parent and (children[node] or node in linked)]
    single = [node for node in process if node not in parent and node not in roots]
    place = {}

    def put(node: int, level: int, top: float) -> float:
        """Place a subtree below ``top`` and return where it ends."""
        place[node] = (_MARGIN + level * (_WIDTH + _GAP_X), top)
        end = top
        for child in children[node]:
            end = put(child, level + 1, end) + _GAP_Y
        return max(end - _GAP_Y, top + height[node])

    top = _MARGIN
    for root in roots:
        top = put(root, 0, top) + 1.75 * _GAP_Y
    # Processes without a link to another one fill rows below the trees.
    columns = max(
        3 if roots else math.ceil(math.sqrt(len(single))),
        round((max((x for x, _ in place.values()), default=0) + _GAP_X) / (_WIDTH + _GAP_X)),
    )
    for start in range(0, len(single), columns):
        line = single[start : start + columns]
        for column, node in enumerate(line):
            place[node] = (_MARGIN + column * (_WIDTH + _GAP_X), top)
        top += max(height[node] for node in line) + _GAP_Y

    # In the gap between two columns, the lines for programs run side by side.
    lines, gaps = [], defaultdict(list)
    for a, b, file in [*((a, b, file) for b, (a, file) in parent.items()), *others]:
        (xa, ya), (xb, yb) = place[a], place[b]
        row = (
            next((number for number, row in enumerate(content[a][0]) if row["node"] == file), None)
            if file is not None
            else None
        )
        y1 = ya + (_HEAD_HEIGHT / 2 if row is None else _HEAD_HEIGHT + 4 + (row + 0.5) * _ROW)
        end = (xb if xb > xa else xb + _WIDTH, yb + _HEAD_HEIGHT / 2 + (0 if file is None else 9))
        lines.append([(xa + _WIDTH, y1), end, xa + _WIDTH + _GAP_X * 0.3, "start" if file is None else "program"])
        if file is not None:
            gaps[xa].append(lines[-1])
    for group in gaps.values():
        pitch = min(8, _GAP_X * 0.45 / len(group))
        for line, lane in zip(group, _lanes([(line[0][1], line[1][1]) for line in group])):
            line[2] = line[0][0] + _GAP_X * 0.42 + lane * pitch
    return place, lines
