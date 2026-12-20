"""One detailed log file per run."""

from __future__ import annotations

import logging
import platform
import sys
from datetime import datetime
from pathlib import Path


def start_log(directory: Path, name: str) -> Path:
    """Send all log records and Python warnings to a new file and nothing to the terminal."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{datetime.now():%Y%m%d-%H%M%S}_{name}.log"
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    logging.captureWarnings(True)
    for target in (logging.getLogger("apart"), logging.getLogger("py.warnings")):
        for old in target.handlers[:]:
            target.removeHandler(old)
            old.close()
        target.addHandler(handler)
        target.propagate = False
    logging.getLogger("apart").setLevel(logging.DEBUG)
    return path


def log_environment() -> None:
    import networkx
    import numpy
    import sklearn
    import torch
    import torch_geometric

    logger = logging.getLogger("apart")
    logger.info("command: %s", " ".join(sys.argv[1:]))
    logger.info("python %s on %s", platform.python_version(), platform.platform())
    for module in (torch, torch_geometric, sklearn, numpy, networkx):
        logger.info("%s %s", module.__name__, module.__version__)
    if torch.cuda.is_available():
        logger.info("gpu: %s", torch.cuda.get_device_name())
