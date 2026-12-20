"""Supported datasets.

A dataset is a chronological list of *partitions*: the files of a DARPA TC archive, or
blocks of a fixed number of events for OpTC. Training uses the benign subgraphs of
``train_partitions``. The test set holds the benign subgraphs of ``test_partitions`` and
the malicious subgraphs of every partition. Archive members after the last test partition
are not used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

READ_SIZE = 1 << 20  # buffer for reading archives, in bytes


@dataclass(frozen=True)
class Archive:
    filename: str
    url: str  # where DARPA (Google Drive) or the StreamSpot authors (GitHub) publish it
    size: int  # bytes
    md5: str


@dataclass(frozen=True)
class Dataset:
    name: str
    title: str
    family: str  # "cdm" | "optc" | "streamspot"
    source: str  # folder below data/archives; the OpTC hosts share one
    archives: tuple[Archive, ...]
    partitions: tuple[str, ...]
    train_partitions: tuple[str, ...]
    test_partitions: tuple[str, ...]
    groundtruth: str | None = None
    cutting_rules: tuple[str, ...] = ()
    options: dict = field(default_factory=dict)


def _drive(identifier: str) -> str:
    return f"https://drive.google.com/file/d/{identifier}/view"


def _members(stem: str, last: int) -> tuple[str, ...]:
    return (stem, *(f"{stem}.{index}" for index in range(1, last + 1)))


ALL_RULES = ("shared_resource", "fan_out", "activity_surge", "independent_child")

_TRACE = _members("ta1-trace-e3-official-1.json", 6)
_THEIA = _members("ta1-theia-e3-official-6r.json", 11)
_CADETS = _members("ta1-cadets-e3-official.json", 2) + _members("ta1-cadets-e3-official-1.json", 3)
_FIVEDIRECTIONS = _members("ta1-fivedirections-e3-official-2.json", 51)


def _optc(host: str, events: int, count: int, train: range, test: range, archives: tuple[Archive, ...]) -> Dataset:
    partitions = tuple(f"{host}.part{index:03d}" for index in range(count))
    number = host.removeprefix("SysClient")
    return Dataset(
        name=f"optc_{number}",
        title=f"OpTC-{number}",
        family="optc",
        source="optc",
        archives=archives,
        partitions=partitions,
        train_partitions=tuple(partitions[index] for index in train),
        test_partitions=tuple(partitions[index] for index in test),
        groundtruth="optc.txt",
        cutting_rules=ALL_RULES,
        options={"host": host, "events_per_partition": events},
    )


_DATASETS = (
    Dataset(
        name="trace",
        title="TRACE",
        family="cdm",
        source="trace",
        archives=(
            Archive(
                "ta1-trace-e3-official-1.json.tar.gz",
                _drive("1GG1aUnPjjzzdbxznVTN8X6oVfA-K4oIV"),
                1_281_892_428,
                "1533dd11f2e7a299d78cb2db4e08134b",
            ),
        ),
        partitions=_TRACE,
        train_partitions=_TRACE[2:6],
        test_partitions=_TRACE[6:7],
        groundtruth="trace.txt",
        cutting_rules=ALL_RULES,
    ),
    Dataset(
        name="theia",
        title="THEIA",
        family="cdm",
        source="theia",
        archives=(
            Archive(
                "ta1-theia-e3-official-6r.json.tar.gz",
                _drive("1Kadc6CUTb4opVSDE4x6RFFnEy0P1cRp0"),
                1_546_028_723,
                "142b66a44fa5c1502c69d8bc5f1aff25",
            ),
        ),
        partitions=_THEIA,
        train_partitions=_THEIA[7:11],
        test_partitions=_THEIA[11:12],
        groundtruth="theia.txt",
        cutting_rules=ALL_RULES,
        options={"file_object_type": "FILE_OBJECT_BLOCK", "drop_invalid_flows": True},
    ),
    Dataset(
        name="cadets",
        title="CADETS",
        family="cdm",
        source="cadets",
        archives=(
            Archive(
                "ta1-cadets-e3-official.json.tar.gz",
                _drive("1AcWrYiBmgAqp7DizclKJYYJJBQbnDMfb"),
                585_737_522,
                "b0751df792368f5fb7976df4f239cc3a",
            ),
            Archive(
                "ta1-cadets-e3-official-1.json.tar.gz",
                _drive("1XLCEhf5DR8xw3S-Fimcj32IKnfzHFPJW"),
                949_955_569,
                "1b6110581e1c655b4193094b87985afa",
            ),
        ),
        partitions=_CADETS,
        train_partitions=_CADETS[1:5],
        test_partitions=_CADETS[5:7],
        groundtruth="cadets.txt",
        cutting_rules=ALL_RULES,
        options={
            "require_known_nodes": True,
            "object_path_from_events": True,
            "process_name_from_execute": True,
        },
    ),
    Dataset(
        name="fivedirections",
        title="FiveDirections",
        family="cdm",
        source="fivedirections",
        archives=(
            Archive(
                "ta1-fivedirections-e3-official-2.json.tar.gz",
                _drive("1BeP80zUUmm4eZl0UuU43PsKNkl_xgskj"),
                12_393_279_673,
                "aac23ff79c3e9f61a2fa6093a6559d99",
            ),
        ),
        partitions=_FIVEDIRECTIONS,
        train_partitions=_FIVEDIRECTIONS[44:48],
        test_partitions=_FIVEDIRECTIONS[49:52],
        groundtruth="fivedirections.txt",
        cutting_rules=("shared_resource", "independent_child"),
        options={"require_known_nodes": True, "object_path_from_events": True, "loose_record_match": True},
    ),
    _optc(
        "SysClient0051", 50_000, 22, range(10, 14), range(0, 2),
        (
            Archive(
                "AIA-51-75.ecar-last.json.gz",
                _drive("10N9ZPolq_L8HivBqzf_jFKbwjSxddsZp"),
                1_444_234_333,
                "c0bbde6d5c5f5d0335d3990be4ad6e6c",
            ),
        ),
    ),
    _optc(
        "SysClient0201", 50_000, 24, range(0, 19), range(20, 24),
        (
            Archive(
                "AIA-201-225.ecar-2019-12-08T11-05-10.046.json.gz",
                _drive("1pJLxJsDV8sngiedbfVajMetczIgM3PQd"),
                109_692_169,
                "db72c325748c506b92a18b763b741a9a",
            ),
            Archive(
                "AIA-201-225.ecar-last.json.gz",
                _drive("1HFSyvmgH0jvdnnnTdKfWRjZYOrLWoIkv"),
                2_217_842_713,
                "292b15924c20bcf810a5154760892cf4",
            ),
        ),
    ),
    _optc(
        "SysClient0501", 200_000, 20, range(13, 17), range(17, 20),
        (
            Archive(
                "AIA-501-525.ecar-2019-11-17T04-01-58.625.json.gz",
                _drive("1VfyGr8wfSe8LBIHBWuYBlU8c2CyEgO5C"),
                1_800_808_230,
                "96cf7aa0b7e8a97c40084127f99ece50",
            ),
            Archive(
                "AIA-501-525.ecar-last.json.gz",
                _drive("1fRQqc68r8-z5BL7H_eAKIDOeHp7okDuM"),
                4_012_042_204,
                "a6e75853fa362c0a02c57823b5ebdd13",
            ),
        ),
    ),
    Dataset(
        # 600 complete graphs in one partition; a seeded split keeps 80% of the benign
        # graphs of each scenario for training (see pipeline.load_split).
        name="streamspot",
        title="StreamSpot",
        family="streamspot",
        source="streamspot",
        archives=(
            Archive(
                "all.tar.gz",
                "https://github.com/sbustreamspot/sbustreamspot-data/raw/refs/heads/master/all.tar.gz",
                87_860_166,
                "5a118e0e19c2d0124703411fa66144d2",
            ),
        ),
        partitions=("streamspot",),
        train_partitions=("streamspot",),
        test_partitions=("streamspot",),
        options={
            "graph_count": 600,
            "graphs_per_scenario": 100,
            "attack_scenarios": (2,),
            "train_ratio": 0.8,
            "split_seed": 2025,
        },
    ),
)

DATASETS: dict[str, Dataset] = {dataset.name: dataset for dataset in _DATASETS}
GROUPS: dict[str, tuple[str, ...]] = {
    "all": tuple(DATASETS),
    "optc": tuple(name for name in DATASETS if name.startswith("optc_")),
}


def resolve(names: list[str]) -> list[Dataset]:
    """Expand groups, drop duplicates and keep the given order."""
    selected: dict[str, Dataset] = {}
    for name in names or ["all"]:
        for item in GROUPS.get(name, (name,)):
            if item not in DATASETS:
                raise ValueError(f"unknown dataset '{item}'; choose from {', '.join((*DATASETS, *GROUPS))}")
            selected[item] = DATASETS[item]
    return list(selected.values())
