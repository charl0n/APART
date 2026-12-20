"""Command line: python -m apart {end-to-end,train,evaluate} [dataset ...]"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import logging
import os
import time
from pathlib import Path

from apart.datasets.registry import DATASETS, GROUPS, resolve
from apart.utils.console import Console, duration
from apart.utils.logging import log_environment, start_log
from apart.workspace import Workspace, display

logger = logging.getLogger("apart")
COLUMNS = ("precision", "recall", "accuracy", "f1")  # Table IV, shown in the terminal
DETAILED = (*COLUMNS, "fpr", "fnr", "mcc", "roc_auc", "pr_auc", "tp", "fp", "fn", "tn", "threshold")  # end to end


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m apart", description="Provenance-graph APT detection.")
    modes = parser.add_subparsers(dest="mode", required=True)
    for name, text in (
        ("end-to-end", "download the audit logs, build the graphs, train, evaluate and measure the throughput"),
        ("train", "train on existing partitioned graphs and evaluate"),
        ("evaluate", "evaluate an existing model on the test set"),
    ):
        mode = modes.add_parser(name, help=text, description=text)
        mode.add_argument(
            "datasets", nargs="*", metavar="dataset", help=f"{', '.join((*DATASETS, *GROUPS))} (default: all)"
        )
        mode.add_argument("--data-dir", type=Path, help="data directory (default: data/)")
        mode.add_argument(
            "--checkpoints", type=Path,
            help="model directory (default: checkpoints/retrained)",
        )
        mode.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser


def select_device(name: str):
    import torch

    # Reproducible kernels where PyTorch offers them; the others only log a warning.
    torch.use_deterministic_algorithms(True, warn_only=True)
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def print_summary(console: Console, results: dict[str, dict], path: Path, columns: tuple[str, ...] = COLUMNS) -> None:
    console.line()
    console.line(f"{'Dataset':<16}{'Precision':>10}{'Recall':>9}{'Accuracy':>10}{'F1':>9}")
    for title, metrics in results.items():
        console.line(
            f"{title:<16}{metrics['precision']:>10.4f}{metrics['recall']:>9.4f}"
            f"{metrics['accuracy']:>10.4f}{metrics['f1']:>9.4f}"
        )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("dataset", *columns))
        for title, metrics in results.items():
            values = (metrics[name] for name in columns)
            writer.writerow((title, *(f"{value:.6f}" if isinstance(value, float) else value for value in values)))


THROUGHPUT = (  # the terminal shows those of Table VI: events, days, minutes and events per second
    "dataset", "events", "days", "subgraphs", "build_seconds", "scoring_seconds", "minutes", "events_per_second",
)


def print_throughput(console: Console, reports: list[dict], path: Path) -> None:
    console.line()
    console.line(f"{'Dataset':<16}{'Events (M)':>11}{'Days':>8}{'Minutes':>9}{'Events/s (M)':>14}")
    for report in reports:
        days = f"{report['days']:.3f}" if report["days"] is not None else "-"
        console.line(
            f"{report['dataset']:<16}{report['events'] / 1e6:>11.2f}{days:>8}{report['minutes']:>9.2f}"
            f"{report['events_per_second'] / 1e6:>14.3f}"
        )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(THROUGHPUT)
        writer.writerows([report[name] for name in THROUGHPUT] for report in reports)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        datasets = resolve(arguments.datasets)
    except ValueError as error:
        parser.error(str(error))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    workspace = Workspace()
    if arguments.data_dir:
        workspace = dataclasses.replace(workspace, data=arguments.data_dir.resolve())
    checkpoints = arguments.checkpoints or workspace.retrained
    console = Console()
    log = start_log(workspace.logs, arguments.mode)
    try:
        from apart import pipeline  # heavy imports after argument errors have been reported
    except ModuleNotFoundError as error:
        console.line(f"Missing Python package '{error.name}'. Create the environment first (see README.md).")
        return 2
    log_environment()
    device = select_device(arguments.device)

    console.line(f"APART | {arguments.mode} | {len(datasets)} dataset(s) | {device.type}")
    console.line(f"Details: {display(log)}")
    started, results, failed = time.monotonic(), {}, []
    for number, dataset in enumerate(datasets, start=1):
        console.section(f"({number}/{len(datasets)}) {dataset.title}", steps=len(pipeline.MODES[arguments.mode]))
        try:
            results[dataset.title] = pipeline.run(
                dataset, arguments.mode, workspace, console, device, checkpoints / f"{dataset.name}.pt"
            )
        except KeyboardInterrupt:
            console.line("Interrupted.")
            return 130
        except Exception as error:
            failed.append(dataset.title)
            logger.exception("%s failed", dataset.title)
            console.line(f"  {error or type(error).__name__}")
    if results:
        directory = workspace.results / arguments.mode
        columns = DETAILED if arguments.mode == "end-to-end" else COLUMNS
        print_summary(console, results, directory / "summary.csv", columns)
        throughput = [metrics["throughput"] for metrics in results.values() if "throughput" in metrics]
        if throughput:
            print_throughput(console, throughput, directory / "throughput.csv")
        console.line(f"Results: {display(directory)}")
    if failed:
        console.line(f"Failed: {', '.join(failed)} (see {display(log)})")
    console.line(f"Finished in {duration(time.monotonic() - started)}")
    return 1 if failed else 0
