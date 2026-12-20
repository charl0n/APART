# APART

This repository provides the implementation of our paper *APART: Untangling Provenance Graphs
at Behavioral Boundaries for Online APT Detection and Investigation* (NDSS 2027). APART turns
audit logs into provenance graphs, separates them into subgraphs at behavioral boundaries,
learns what benign subgraphs look like, reports the subgraphs that deviate, and reconstructs
attack graphs from the alerts.

![Overview](assets/overview.png)

## 1. Environment Setup

The code requires Python 3.10. Install the dependencies with conda or pip:

```bash
conda env create -f environment.yml && conda activate apart
# or, in an existing Python 3.10 environment:
pip install -r requirements.txt
```

## 2. Operating System

The code has been tested on Ubuntu 22.04 with an NVIDIA RTX 4060 Laptop GPU. Linux is
recommended. Windows also works, but consistency of results cannot be guaranteed.

## 3. Datasets

The experiments use [DARPA Transparent Computing Engagement 3](https://github.com/darpa-i2o/Transparent-Computing)
(TRACE, THEIA, CADETS, FiveDirections), [DARPA OpTC](https://github.com/FiveDirections/OpTC-data)
(hosts 0051, 0201, 0501) and [StreamSpot](https://github.com/sbustreamspot/sbustreamspot-data):
11 archives, 26 GB in total.

**Download the archives by hand.** The DARPA archives are on Google Drive, which limits
automatic downloads. Open each link and save the file, unchanged and not unpacked, under its name in the directory given for it:

```bash
mkdir -p data/archives/{trace,theia,cadets,fivedirections,optc,streamspot}
```

| File | Size | Directory |
|---|---:|---|
| [`ta1-trace-e3-official-1.json.tar.gz`](https://drive.google.com/file/d/1GG1aUnPjjzzdbxznVTN8X6oVfA-K4oIV/view) | 1.28 GB | `data/archives/trace/` |
| [`ta1-theia-e3-official-6r.json.tar.gz`](https://drive.google.com/file/d/1Kadc6CUTb4opVSDE4x6RFFnEy0P1cRp0/view) | 1.55 GB | `data/archives/theia/` |
| [`ta1-cadets-e3-official.json.tar.gz`](https://drive.google.com/file/d/1AcWrYiBmgAqp7DizclKJYYJJBQbnDMfb/view) | 0.59 GB | `data/archives/cadets/` |
| [`ta1-cadets-e3-official-1.json.tar.gz`](https://drive.google.com/file/d/1XLCEhf5DR8xw3S-Fimcj32IKnfzHFPJW/view) | 0.95 GB | `data/archives/cadets/` |
| [`ta1-fivedirections-e3-official-2.json.tar.gz`](https://drive.google.com/file/d/1BeP80zUUmm4eZl0UuU43PsKNkl_xgskj/view) | 12.39 GB | `data/archives/fivedirections/` |
| [`AIA-51-75.ecar-last.json.gz`](https://drive.google.com/file/d/10N9ZPolq_L8HivBqzf_jFKbwjSxddsZp/view) | 1.44 GB | `data/archives/optc/` |
| [`AIA-201-225.ecar-2019-12-08T11-05-10.046.json.gz`](https://drive.google.com/file/d/1pJLxJsDV8sngiedbfVajMetczIgM3PQd/view) | 0.11 GB | `data/archives/optc/` |
| [`AIA-201-225.ecar-last.json.gz`](https://drive.google.com/file/d/1HFSyvmgH0jvdnnnTdKfWRjZYOrLWoIkv/view) | 2.22 GB | `data/archives/optc/` |
| [`AIA-501-525.ecar-2019-11-17T04-01-58.625.json.gz`](https://drive.google.com/file/d/1VfyGr8wfSe8LBIHBWuYBlU8c2CyEgO5C/view) | 1.80 GB | `data/archives/optc/` |
| [`AIA-501-525.ecar-last.json.gz`](https://drive.google.com/file/d/1fRQqc68r8-z5BL7H_eAKIDOeHp7okDuM/view) | 4.01 GB | `data/archives/optc/` |
| [`all.tar.gz`](https://github.com/sbustreamspot/sbustreamspot-data/raw/refs/heads/master/all.tar.gz) | 0.09 GB | `data/archives/streamspot/` |

## 4. Experiments

**(1) End-to-end detection.**

**Execution Procedure:**

```bash
bash run_end_to_end.sh
```

For each dataset the script builds the graphs from the audit logs, trains a model, evaluates
it on the test set and measures the detection throughput.

**(2) Attack graph reconstruction.**

**Execution Procedure:**

```bash
bash run_attack_graph.sh
```

For TRACE, THEIA, CADETS and the three OpTC hosts, the script detects attacks online with the
models of (1) and reconstructs their attack graphs.

Results may vary between runs.

## 5. Repository Structure

```text
run_*.sh          experiment scripts
apart/            datasets/ (download, log parsers), graph/ (decoupling, arrays),
                  model/ (autoencoder, centers, training), detection/ (score, settings,
                  metrics), investigation/ (attack graphs), pipeline.py and cli.py
                  (end-to-end, train, evaluate)
configs/          network and training settings, one file per dataset
groundtruth/      identifiers of the malicious entities
data/             (created) archives/, graphs/ (parsed graphs), decoupled/ (subgraphs),
                  subgraphs/ (arrays for the model)
checkpoints/      (created) retrained/<dataset>.pt and the threshold its evaluation chose
results/, logs/   (created) outputs of the experiments
```

## 6. Ground Truth

The malicious entities in `groundtruth/` come unchanged from
[threaTrace](https://github.com/threaTrace-detector/threaTrace) for DARPA TC E3 (S. Wang et
al., IEEE TIFS 2022) and from [FLASH](https://github.com/DART-Laboratory/Flash-IDS) for OpTC
(M. U. Rehman et al., IEEE S&P 2024).

## 7. License

The code is released under the [MIT License](LICENSE). It does not cover the audit logs, the
graphs derived from them (`data/`) and the entity lists (`groundtruth/`), which remain subject
to the terms of their providers. The E3 lists are distributed under the
[MIT License of threaTrace](groundtruth/LICENSE-threaTrace).
