"""Command line: python -m apart.investigation [dataset ...]

Detect attacks and draw each one (paper Section III-G, Table V). The partitions of a dataset
are read in the order in which they were recorded: the subgraphs of each with entity names
from data/decoupled/ and as arrays from data/subgraphs/. The detector scores every subgraph
at the threshold that the evaluation chose for the model, and ``Monitor`` turns the alerts
into attacks, knowing only what was recorded up to then. Attack labels are removed from the
graphs as they are read and are not used.

Output in results/attack-graph/:
  <dataset>/<dataset>_<date>-<time>.pdf   one attack graph; the time is that of the first
                                          suspicious event
  <dataset>/<dataset>_<date>-<time>.json  the same graph with every entity behind it
  summary.csv                             per attack graph: its nodes before and after
                                          compression, and the reduction (Table V)
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import logging
import os
import re
import time
from pathlib import Path

from apart.cli import select_device
from apart.datasets.registry import DATASETS as REGISTRY
from apart.utils.console import Console, duration
from apart.utils.logging import log_environment, start_log
from apart.workspace import Workspace, display

logger = logging.getLogger("apart")
DATASETS = ("trace", "theia", "cadets", "optc_0051", "optc_0201", "optc_0501")
INTERNAL = {"cdm": "128.55.0.0/16", "optc": "142.20.0.0/16"}  # networks of the monitored sites
COLUMNS = ("dataset", "file", "attack_graph_nodes", "summary_nodes", "reduction")  # Table V


class Output:
    """Files of one dataset; those of an earlier run are removed first."""

    def __init__(self, folder: Path, dataset: str, everything: bool):
        self.folder, self.dataset, self.everything, self.names = folder, dataset, everything, {}
        folder.mkdir(parents=True, exist_ok=True)
        for path in [*folder.glob(f"{dataset}_*.pdf"), *folder.glob(f"{dataset}_*.json")]:
            path.unlink()

    def draw(self, attack) -> str | None:
        from apart.investigation import to_json, to_pdf
        from apart.investigation.render import clock

        incident = attack.incident
        if attack.number not in self.names:
            if not (incident.corroborated or self.everything):
                return None
            month, day, hour, minute = re.match(
                r"(\d+)-(\d+) (\d+):(\d+)", clock(attack.start) or "00-00 00:00"
            ).groups()
            name = first = f"{self.dataset}_{month}{day}-{hour}{minute}"
            while name in self.names.values():
                name = f"{first}-{sum(other.startswith(first) for other in self.names.values()) + 1}"
            self.names[attack.number] = name
        name = self.names[attack.number]
        (self.folder / f"{name}.pdf").write_bytes(to_pdf(incident.summary, addresses=incident.addresses))
        text = json.dumps(to_json(incident.summary), ensure_ascii=False, indent=1)
        (self.folder / f"{name}.json").write_text(text, encoding="utf-8")
        return f"{name}.pdf"

    def merge(self, number: int) -> None:
        if name := self.names.pop(number, None):
            for suffix in (".pdf", ".json"):
                (self.folder / (name + suffix)).unlink(missing_ok=True)


def run(dataset, workspace: Workspace, console: Console, device, checkpoint: Path, everything: bool) -> list[dict]:
    from apart.config import load_config
    from apart.detection.detector import Detector
    from apart.detection.profiles import PROFILES
    from apart.graph.tensors import SubgraphSet
    from apart.investigation import Monitor
    from apart.pipeline import load_decoupled, load_parents, load_threshold, missing_model

    profile = PROFILES[dataset.name]
    config = load_config(workspace.configs / f"{dataset.name}.yaml")
    console.section(f"{dataset.title}: attack graphs", steps=2)
    if not checkpoint.exists():
        raise missing_model(dataset, checkpoint)
    detector, information = Detector.load(checkpoint, profile, device)
    threshold = load_threshold(checkpoint, dataset)
    logger.info("checkpoint loaded: %s %s, threshold %s", checkpoint, information, threshold)
    parents = {child.upper(): parent.upper() for child, parent in load_parents(workspace, dataset).items()}
    monitor = Monitor([INTERNAL[dataset.family]], parents)
    output = Output(workspace.results / "attack-graph" / dataset.name, dataset.name, everything)

    with console.step("Detect and investigate") as step:
        for number, partition in enumerate(dataset.partitions):
            step.progress(number / len(dataset.partitions), partition)
            graphs = load_decoupled(workspace, dataset, partition)
            arrays = SubgraphSet.load(workspace.subgraphs(dataset.name) / f"{partition}.npz")
            if len(arrays) != len(graphs):
                raise ValueError(f"{partition}: data/decoupled and data/subgraphs come from different builds")
            for graph in graphs:  # the attack labels are not used
                for _, data in graph.nodes(data=True):
                    data.pop("malicious", None)
            everyone = range(len(arrays))
            scores = detector.score(
                arrays.samples(everyone, profile.type_features),
                [arrays.keys(index) for index in everyone],
                config.training.batch_size,
            )
            changed, merged = monitor.add(partition, graphs, scores, threshold)
            for attack in merged:
                output.merge(attack)
            files = [file for attack in changed if (file := output.draw(attack))]
            logger.info("%s: drawn %s", partition, files)
        step.summary = f"{len(output.names)} attack graphs"

    with console.step("Write the summary"):
        rows = []
        for attack in monitor.attacks.values():
            if (drawn := output.names.get(attack.number)) is None:
                continue
            incident = attack.incident
            rows.append(
                {
                    "dataset": dataset.name,
                    "file": f"{drawn}.pdf",
                    "attack_graph_nodes": incident.graph.number_of_nodes(),
                    "summary_nodes": incident.summary.number_of_nodes(),
                    "reduction": incident.graph.number_of_nodes() / max(1, incident.summary.number_of_nodes()),
                }
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m apart.investigation", description="Attack graphs (Table V).")
    parser.add_argument("datasets", nargs="*", metavar="dataset", help=f"{', '.join(DATASETS)} (default: all)")
    parser.add_argument("--checkpoints", type=Path, help="model directory (default: checkpoints/retrained)")
    parser.add_argument("--all", action="store_true", help="also draw findings that rest on a single unusual program")
    parser.add_argument("--data-dir", type=Path, help="data directory (default: data/)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    arguments = parser.parse_args(argv)
    names = list(dict.fromkeys(arguments.datasets or DATASETS))
    if unknown := [name for name in names if name not in DATASETS]:
        parser.error(f"unknown dataset '{unknown[0]}'; choose from {', '.join(DATASETS)}")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    workspace = Workspace()
    if arguments.data_dir:
        workspace = dataclasses.replace(workspace, data=arguments.data_dir.resolve())
    console = Console()
    log = start_log(workspace.logs, "attack-graph")
    log_environment()
    device = select_device(arguments.device)
    console.line(f"APART | attack graphs | {len(names)} dataset(s) | {device.type}")
    console.line(f"Details: {display(log)}")
    started, rows, failed = time.monotonic(), [], []
    for name in names:
        dataset = REGISTRY[name]
        checkpoint = (arguments.checkpoints or workspace.retrained) / f"{name}.pt"
        try:
            rows += run(dataset, workspace, console, device, checkpoint, arguments.all)
        except KeyboardInterrupt:
            console.line("Interrupted.")
            return 130
        except Exception as error:
            failed.append(dataset.title)
            logger.exception("%s failed", dataset.title)
            console.line(f"  {error or type(error).__name__}")
    if rows:
        directory = workspace.results / "attack-graph"
        with (directory / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(COLUMNS)
            for row in rows:
                writer.writerow(f"{row[key]:.1f}" if key == "reduction" else row[key] for key in COLUMNS)
        console.line()
        console.line(f"{'Attack graph':<32}{'Nodes':>8}{'Summary':>9}{'Reduction':>11}")
        for row in rows:
            console.line(
                f"{row['file']:<32}{row['attack_graph_nodes']:>8}{row['summary_nodes']:>9}{row['reduction']:>10.1f}x"
            )
        console.line(f"Results: {display(directory)}")
    if failed:
        console.line(f"Failed: {', '.join(failed)} (see {display(log)})")
    console.line(f"Finished in {duration(time.monotonic() - started)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
