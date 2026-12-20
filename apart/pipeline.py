"""The stages shared by the three run modes: download, build graphs, train, evaluate."""

from __future__ import annotations

import csv
import gzip
import json
import logging
import pickle
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data

from apart.config import Config, load_config
from apart.datasets import cdm, optc, streamspot
from apart.datasets.download import download
from apart.datasets.registry import Dataset
from apart.detection.detector import Detector
from apart.detection.metrics import best_threshold, detailed, evaluate
from apart.detection.profiles import PROFILES
from apart.graph.decoupling import decouple
from apart.graph.tensors import SubgraphBuilder, SubgraphSet
from apart.model.training import Trainer
from apart.utils.console import Console
from apart.workspace import Workspace, display

logger = logging.getLogger("apart")
Progress = Callable[[float, str], None]
PARENTS = "parents.json.gz"  # process -> parent recorded in the log (DARPA TC), next to the parsed graphs


class MissingInput(RuntimeError):
    """An earlier stage has not been run; the message says which one."""


# --------------------------------------------------------------------------- build graphs
def _seconds(moment: int | str) -> float:
    """A DARPA TC timestamp (nanoseconds) or an OpTC one (ISO 8601) in seconds."""
    if isinstance(moment, str):
        moment = re.sub(r"\.(\d+)", lambda match: "." + match.group(1)[:6].ljust(6, "0"), moment.replace("Z", "+00:00"))
        return datetime.fromisoformat(moment).timestamp()
    return moment / 1e9


def build_graphs(dataset: Dataset, workspace: Workspace, progress: Progress) -> dict[str, Any]:
    """Parse the audit logs into one provenance graph per partition, decouple it into subgraphs
    and store every stage: the parsed graphs (before decoupling) and the parent recorded for
    every process in data/graphs/, the subgraphs with entity names, times and event types in
    data/decoupled/, and the same subgraphs as arrays in data/subgraphs/. StreamSpot records
    every graph whole; its graphs go to data/subgraphs/ directly.

    The output replaces earlier results only after every partition has been written. The
    statistics hold the number of audit events, their time span and the seconds spent on
    parsing, decoupling and conversion to arrays (not on writing files).
    """
    archives = workspace.archives(dataset.source)
    graphs, decoupled = workspace.graphs(dataset.name), workspace.decoupled(dataset.name)
    subgraphs = workspace.subgraphs(dataset.name)
    outputs = [subgraphs] if dataset.family == "streamspot" else [graphs, decoupled, subgraphs]
    building = {final: final.with_name(final.name + ".building") for final in outputs}
    for path in building.values():
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True)

    written = []
    statistics: dict[str, Any] = {"events": 0}
    first = last = None
    processing = 0.0
    if dataset.family == "streamspot":
        started = time.perf_counter()
        arrays = streamspot.build(dataset, archives, progress, statistics)
        processing = time.perf_counter() - started
        arrays.save(building[subgraphs] / f"{dataset.partitions[0]}.npz")
        written = list(dataset.partitions)
    else:
        assert dataset.groundtruth is not None
        listed = (workspace.groundtruth / dataset.groundtruth).read_text(encoding="utf-8").split()
        parser = cdm if dataset.family == "cdm" else optc
        partitions = parser.iter_graphs(dataset, archives, set(listed), progress, statistics)
        while True:
            started = time.perf_counter()
            try:
                name, graph = next(partitions)
            except StopIteration:
                break
            times = [moment for _, _, moment in graph.edges(data="first_seen") if moment is not None]
            times += [moment for _, _, moment in graph.edges(data="last_seen") if moment is not None]
            processing += time.perf_counter() - started
            _save(graph, building[graphs] / f"{name}.pkl.gz")  # before decoupling, which changes it
            started = time.perf_counter()
            parts = decouple(graph, dataset.cutting_rules)
            builder = SubgraphBuilder()
            for subgraph in parts:
                builder.add_graph(subgraph)
            arrays = builder.finish()
            processing += time.perf_counter() - started
            _save(parts, building[decoupled] / f"{name}.pkl.gz")
            if times:
                first = min(times) if first is None else min(first, min(times))
                last = max(times) if last is None else max(last, max(times))
            arrays.save(building[subgraphs] / f"{name}.npz")
            written.append(name)
            logger.info("partition %s written", name)
    if set(written) != set(dataset.partitions):
        raise RuntimeError(f"the audit logs lack partitions {sorted(set(dataset.partitions) - set(written))}")
    if statistics.get("parents"):
        with gzip.open(building[graphs] / PARENTS, "wt", encoding="utf-8") as handle:
            json.dump(statistics.pop("parents"), handle)
    for final, new in building.items():
        shutil.rmtree(final, ignore_errors=True)
        new.rename(final)
    statistics["seconds"] = processing
    statistics["days"] = (_seconds(last) - _seconds(first)) / 86400 if first is not None else None
    return statistics


def _save(value: Any, path: Path) -> None:
    with gzip.open(path, "wb", compresslevel=1) as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _load(path: Path, what: str, dataset: Dataset) -> Any:
    if not path.exists():
        raise MissingInput(
            f"No {what} for {dataset.title} in {display(path.parent)}.\n"
            f"  Build them with: bash run_end_to_end.sh {dataset.name}"
        )
    with gzip.open(path, "rb") as handle:
        return pickle.load(handle)


def load_decoupled(workspace: Workspace, dataset: Dataset, partition: str) -> list[nx.DiGraph]:
    """The subgraphs of one partition with entity names, times and event types, in the order
    of their arrays in data/subgraphs/."""
    return _load(workspace.decoupled(dataset.name) / f"{partition}.pkl.gz", "decoupled graphs", dataset)


def load_parents(workspace: Workspace, dataset: Dataset) -> dict[str, str]:
    """Process -> parent as recorded in the log, if the graphs were built with it."""
    path = workspace.graphs(dataset.name) / PARENTS
    if not path.exists():
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


# ---------------------------------------------------------------------------- data split
@dataclass
class Selection:
    samples: list[Data]
    keys: list[np.ndarray]
    labels: np.ndarray
    origins: list[tuple[str, int]]  # (partition, index of the subgraph within it)

    def add(self, dataset: Dataset, partition: str, graphs: SubgraphSet, part: str) -> None:
        """Append the subgraphs of one partition that belong to ``part`` ("train" or "test")."""
        indices = _indices(dataset, partition, graphs, part)
        self.samples += graphs.samples(indices, PROFILES[dataset.name].type_features)
        self.keys += [graphs.keys(index) for index in indices]
        self.origins += [(partition, int(index)) for index in indices]
        self.labels = np.concatenate([self.labels, graphs.label[indices].astype(np.int64)])


def _streamspot_indices(dataset: Dataset, graphs: SubgraphSet, part: str) -> np.ndarray:
    """Seeded split of the benign graphs, stratified by scenario; all attacks are tested."""
    generator = np.random.RandomState(dataset.options["split_seed"])
    train, test = [], []
    for scenario in np.unique(graphs.group[graphs.label == 0]):
        order = generator.permutation(np.flatnonzero(graphs.group == scenario))
        cut = int(len(order) * dataset.options["train_ratio"])
        train.append(order[:cut])
        test.append(order[cut:])
    if part == "train":
        return generator.permutation(np.concatenate(train))
    return np.concatenate([*test, np.flatnonzero(graphs.label == 1)])


def _indices(dataset: Dataset, partition: str, graphs: SubgraphSet, part: str) -> np.ndarray:
    if dataset.family == "streamspot":
        return _streamspot_indices(dataset, graphs, part)
    if part == "train":
        return np.flatnonzero(graphs.label == 0)
    return np.arange(len(graphs)) if partition in dataset.test_partitions else np.flatnonzero(graphs.label == 1)


def load_split(dataset: Dataset, workspace: Workspace, part: str) -> Selection:
    """Training: benign subgraphs of the training partitions. Test: benign subgraphs of the
    test partitions and the malicious subgraphs of every partition."""
    directory = workspace.subgraphs(dataset.name)
    partitions = dataset.train_partitions if part == "train" else dataset.partitions
    missing = [name for name in partitions if not (directory / f"{name}.npz").exists()]
    if missing:
        raise MissingInput(
            f"No decoupled subgraphs for {dataset.title} in {display(directory)} ({len(missing)} of "
            f"{len(partitions)} partitions missing).\n"
            f"  Build them with: bash run_end_to_end.sh {dataset.name}"
        )
    selection = Selection([], [], np.zeros(0, dtype=np.int64), [])
    for name in partitions:
        selection.add(dataset, name, SubgraphSet.load(directory / f"{name}.npz"), part)
    return selection


# ------------------------------------------------------------------------------ training
def train_detector(
    dataset: Dataset, config: Config, training: Selection, device: torch.device, progress: Progress
) -> Detector:
    profile = PROFILES[dataset.name]
    logger.info("configuration: %s", config)
    model, centers = Trainer(config, profile.objective, device).fit(training.samples, progress)
    progress(1.0, "calibrating")
    detector = Detector(profile, config.model, model, centers, device)
    return detector.fit(training.samples, training.keys, config.training.batch_size)


# ---------------------------------------------------------------------------- evaluation
def write_results(
    directory: Path, dataset: Dataset, metrics: dict[str, Any], test: Selection | None = None,
    scores: np.ndarray | None = None,
) -> None:
    """``metrics.json``; with ``test`` and ``scores`` (end to end) also the size of the test set and
    the score of every test subgraph in ``predictions.csv``."""
    directory.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"dataset": dataset.name, **metrics}
    if test is not None and scores is not None:
        report = {
            "dataset": dataset.name,
            "benign": int((test.labels == 0).sum()),
            "malicious": int(test.labels.sum()),
            "test_partitions": list(dataset.test_partitions),
            "metrics": metrics,
        }
        with (directory / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("partition", "subgraph", "nodes", "edges", "label", "score", "predicted"))
            for (partition, index), sample, label, score in zip(test.origins, test.samples, test.labels, scores):
                predicted = int(score >= metrics["threshold"])
                writer.writerow(
                    (partition, index, sample.num_nodes, sample.num_edges, label, f"{score:.6f}", predicted)
                )
    (directory / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- run modes
MODES = {
    "end-to-end": ("download", "build", "train", "evaluate", "throughput"),
    "train": ("train", "evaluate"),
    "evaluate": ("evaluate",),
}


def run(
    dataset: Dataset, mode: str, workspace: Workspace, console: Console, device: torch.device, checkpoint: Path
) -> dict[str, Any]:
    """Run one dataset. ``checkpoint`` is written by training and read by evaluation. The
    evaluation reports the metrics of Table IV at the threshold with the highest F1 on the test
    set. End to end also measures the throughput of Table VI and keeps the full results in its
    files: further metrics, the score of every test subgraph and the parts of the processing
    time."""
    stages = MODES[mode]
    config = load_config(workspace.configs / f"{dataset.name}.yaml")
    detector, built, metrics = None, None, {}
    if "download" in stages:
        with console.step("Download audit logs") as step:
            downloaded, total = download(dataset, workspace.archives(dataset.source), step.progress)
            step.summary = f"{downloaded} downloaded, {total - downloaded} already present"
    if "build" in stages:
        with console.step("Build and decouple graphs") as step:
            built = build_graphs(dataset, workspace, step.progress)
    if "train" in stages:
        with console.step("Train model") as step:
            step.progress(0.0, "loading graphs")
            training = load_split(dataset, workspace, "train")
            detector = train_detector(dataset, config, training, device, step.progress)
            information = {"dataset": dataset.name, "training_subgraphs": len(training.samples), "seed": config.seed}
            detector.save(checkpoint, information)
            logger.info("checkpoint written: %s", checkpoint)
    if "evaluate" in stages:
        with console.step("Evaluate on the test set") as step:
            metrics = _evaluate(dataset, mode, workspace, device, detector, checkpoint)
            step.summary = f"P {metrics['precision']:.4f}  R {metrics['recall']:.4f}  F1 {metrics['f1']:.4f}"
    if "throughput" in stages:
        with console.step("Score every subgraph") as step:
            assert detector is not None and built is not None
            metrics["throughput"] = measure_throughput(dataset, workspace, detector, config, built, step.progress)
            report = metrics["throughput"]
            path = workspace.results / mode / dataset.name / "throughput.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            step.summary = f"{report['events_per_second']:,.0f} events/s"
    return metrics


def _evaluate(
    dataset: Dataset, mode: str, workspace: Workspace, device: torch.device, detector: Detector | None,
    checkpoint: Path,
) -> dict[str, Any]:
    profile = PROFILES[dataset.name]
    config = load_config(workspace.configs / f"{dataset.name}.yaml")
    if detector is None:
        if not checkpoint.exists():
            raise missing_model(dataset, checkpoint)
        detector, information = Detector.load(checkpoint, profile, device)
        logger.info("checkpoint loaded: %s %s", checkpoint, information)
    test = load_split(dataset, workspace, "test")
    scores = detector.score(test.samples, test.keys, config.training.batch_size)
    threshold = best_threshold(scores, test.labels)
    save_threshold(checkpoint, threshold)
    if mode == "end-to-end":
        metrics = detailed(scores, test.labels, threshold)
        write_results(workspace.results / mode / dataset.name, dataset, metrics, test, scores)
    else:
        metrics = evaluate(scores, test.labels, threshold)
        write_results(workspace.results / mode / dataset.name, dataset, metrics)
    logger.info("%s metrics: %s", dataset.title, json.dumps(metrics))
    return metrics


def missing_model(dataset: Dataset, checkpoint: Path) -> MissingInput:
    return MissingInput(
        f"No trained model for {dataset.title} at {display(checkpoint)}.\n"
        f"  Build the graphs and train one with: bash run_end_to_end.sh {dataset.name}"
    )


def _threshold_path(checkpoint: Path) -> Path:
    return checkpoint.with_name(checkpoint.stem + ".threshold.json")


def save_threshold(checkpoint: Path, threshold: float) -> None:
    """Keep the threshold chosen by the evaluation next to the model."""
    _threshold_path(checkpoint).write_text(json.dumps({"threshold": threshold}) + "\n", encoding="utf-8")


def load_threshold(checkpoint: Path, dataset: Dataset) -> float:
    """The threshold the evaluation chose for this model: the one with the highest F1 on the
    test set. The attack graphs keep it throughout."""
    path = _threshold_path(checkpoint)
    if not path.exists():
        raise MissingInput(
            f"No threshold for the model at {display(checkpoint)}: it has not been evaluated.\n"
            f"  Evaluate it with:\n"
            f"  python -m apart evaluate {dataset.name} --checkpoints {display(checkpoint.parent)}"
        )
    return float(json.loads(path.read_text(encoding="utf-8"))["threshold"])


def measure_throughput(
    dataset: Dataset, workspace: Workspace, detector: Detector, config: Config, built: dict[str, Any],
    progress: Progress,
) -> dict[str, Any]:
    """Score every subgraph of every partition, as online detection would, and relate the
    time for building the graphs and for scoring to the number of audit events."""
    profile = PROFILES[dataset.name]
    directory = workspace.subgraphs(dataset.name)
    scoring, subgraphs = 0.0, 0
    for number, partition in enumerate(dataset.partitions):
        progress(number / len(dataset.partitions), partition)
        graphs = SubgraphSet.load(directory / f"{partition}.npz")
        started = time.perf_counter()
        indices = range(len(graphs))
        detector.score(
            graphs.samples(indices, profile.type_features), [graphs.keys(index) for index in indices],
            config.training.batch_size,
        )
        scoring += time.perf_counter() - started
        subgraphs += len(graphs)
    seconds = built["seconds"] + scoring
    report = {
        "dataset": dataset.name,
        "events": built["events"],
        "days": built["days"],
        "subgraphs": subgraphs,
        "build_seconds": built["seconds"],
        "scoring_seconds": scoring,
        "minutes": seconds / 60,
        "events_per_second": built["events"] / seconds if seconds else 0.0,
    }
    logger.info("%s throughput: %s", dataset.title, report)
    return report
