"""Short terminal output (steps and progress); every detail goes to the log file."""

from __future__ import annotations

import logging
import shutil
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager

logger = logging.getLogger("apart")
_BAR = 24
_REFRESH = 0.1  # seconds


def duration(seconds: float) -> str:
    minutes, seconds = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m{seconds:02d}s" if minutes else f"{seconds}s"


class Step:
    """One numbered step; ``progress`` redraws its line on an interactive terminal."""

    def __init__(self, label: str, interactive: bool):
        self.label, self.interactive = label, interactive
        self.started = self.drawn = time.monotonic()
        self.summary = ""
        self.width = 0
        self.logged = 0  # last tenth written to the log file
        self._draw("...")

    def _draw(self, text: str, end: str = "") -> None:
        if not self.interactive and not end:
            return
        line = f"{self.label} {text}"
        if self.interactive:
            line = line[: shutil.get_terminal_size().columns - 1]
            line, self.width = line.ljust(self.width), len(line)
            line = "\r" + line
        print(line, end=end, flush=True)

    def progress(self, fraction: float, detail: str = "") -> None:
        if int(10 * fraction) > self.logged:
            self.logged = int(10 * fraction)
            logger.info("%3.0f%%  %s", 100 * fraction, detail)
        now = time.monotonic()
        if self.interactive and now - self.drawn >= _REFRESH:
            self.drawn = now
            filled = int(_BAR * min(max(fraction, 0.0), 1.0))
            self._draw(f"[{'#' * filled}{'.' * (_BAR - filled)}] {100 * fraction:3.0f}%  {detail}")

    def finish(self, status: str) -> None:
        elapsed = duration(time.monotonic() - self.started)
        self._draw(f"{status} ({f'{self.summary}, ' if self.summary else ''}{elapsed})", end="\n")


class Console:
    def __init__(self) -> None:
        self.interactive = sys.stdout.isatty()
        self.steps = self.current = 0

    def line(self, text: str = "") -> None:
        print(text, flush=True)
        if text.strip():
            logger.info("%s", text.strip())

    def section(self, title: str, steps: int) -> None:
        self.steps, self.current = steps, 0
        print(flush=True)
        self.line(title)

    @contextmanager
    def step(self, title: str) -> Iterator[Step]:
        self.current += 1
        logger.info("step %d/%d: %s", self.current, self.steps, title)
        step = Step(f"  [{self.current}/{self.steps}] {title:<32}", self.interactive)
        try:
            yield step
        except BaseException:
            step.finish("failed")
            raise
        step.finish("done")
        elapsed = duration(time.monotonic() - step.started)
        logger.info("step %d/%d done in %s: %s", self.current, self.steps, elapsed, step.summary)
