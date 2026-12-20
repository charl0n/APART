"""Download of the audit-log archives: DARPA's Google Drive, and GitHub for StreamSpot.

Every archive, downloaded here or by hand, is checked against its size and MD5 checksum.
"""

from __future__ import annotations

import hashlib
import logging
import os
import ssl
import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path

from apart.datasets.registry import Archive, Dataset

logger = logging.getLogger("apart")
_CHUNK = 1 << 20
_POLL = 0.5  # seconds


class DownloadError(RuntimeError):
    pass


def _partial_size(partial: Path) -> int:
    """Bytes on disk; gdown appends a random suffix to the file it is writing."""
    return max((path.stat().st_size for path in partial.parent.glob(f"{partial.name}*")), default=0)


def _from_drive(url: str, partial: Path) -> None:
    import gdown

    if gdown.download(url, str(partial), quiet=True, fuzzy=True, use_cookies=False, resume=True) is None:
        raise DownloadError("Google Drive did not return the file")


def _from_web(url: str, partial: Path) -> None:
    import certifi

    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(request, timeout=60, context=context) as response, partial.open("wb") as output:
        while chunk := response.read(_CHUNK):
            output.write(chunk)


def _fetch(archive: Archive, partial: Path, report: Callable[[int], None]) -> None:
    """Run the transfer in a thread and report the size of the partial file meanwhile."""
    failure: list[BaseException] = []

    def transfer() -> None:
        try:
            (_from_drive if "drive.google.com" in archive.url else _from_web)(archive.url, partial)
        except BaseException as error:  # handed over to the main thread
            failure.append(error)

    worker = threading.Thread(target=transfer, daemon=True)
    worker.start()
    while worker.is_alive():
        worker.join(_POLL)
        report(_partial_size(partial))
    if failure:
        raise failure[0]


def _mismatch(path: Path, archive: Archive, report: Callable[[int], None]) -> str | None:
    """Why the file is not the published archive, or None if it is."""
    size = path.stat().st_size
    if size != archive.size:
        return f"it has {size:,} bytes instead of {archive.size:,}"
    digest, done = hashlib.md5(), 0
    with path.open("rb") as handle:
        while chunk := handle.read(16 * _CHUNK):
            digest.update(chunk)
            done += len(chunk)
            report(done)
    if digest.hexdigest() != archive.md5:
        return f"its MD5 is {digest.hexdigest()} instead of {archive.md5}"
    return None


def download(dataset: Dataset, directory: Path, progress: Callable[[float, str], None]) -> tuple[int, int]:
    """Fetch missing archives and check all; returns (downloaded, total) archive counts."""
    directory.mkdir(parents=True, exist_ok=True)
    missing = {archive.filename for archive in dataset.archives if not (directory / archive.filename).exists()}
    work = sum(archive.size * (2 if archive.filename in missing else 1) for archive in dataset.archives)
    done = downloaded = 0
    for archive in dataset.archives:
        path = directory / archive.filename

        def reporter(action: str, before: int = done, name: str = archive.filename) -> Callable[[int], None]:
            return lambda size: progress((before + size) / work, f"{action} {name}")

        manual = f"  Download it in a browser from\n  {archive.url}\n  save it as {path} and start the script again."
        if archive.filename in missing:
            logger.info("downloading %s (%d bytes) from %s", archive.filename, archive.size, archive.url)
            partial = path.with_name(path.name + ".download")
            try:
                _fetch(archive, partial, reporter("downloading"))
            except Exception as error:
                limit = (
                    "  Google Drive allows only a limited number of anonymous downloads per file, and the\n"
                    "  limit is often used up.\n" if "drive.google.com" in archive.url else ""
                )
                raise DownloadError(
                    f"Could not download {archive.filename} ({type(error).__name__}).\n{limit}{manual}"
                ) from error
            done += archive.size
            if problem := _mismatch(partial, archive, reporter("checking", done)):
                partial.unlink()
                raise DownloadError(f"The download of {archive.filename} is damaged: {problem}.\n{manual}")
            os.replace(partial, path)
            downloaded += 1
        elif problem := _mismatch(path, archive, reporter("checking")):
            raise DownloadError(f"{path} is not the published archive: {problem}.\n  Delete it.\n{manual}")
        done += archive.size
        logger.info("archive ready: %s", archive.filename)
    return downloaded, len(dataset.archives)
