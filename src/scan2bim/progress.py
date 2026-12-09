"""Composable percentage progress reporting and thread-scoped job log capture."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


class JobLogCollector:
    """Thread-safe bounded ring buffer + optional file sink for process logs."""

    def __init__(
        self,
        max_lines: int = 500,
        log_file: str | Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._lines: deque[str] = deque(maxlen=max_lines)
        self._total_count = 0
        self._log_path = Path(log_file) if log_file is not None else None
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, line: str) -> None:
        clean = line.rstrip("\r\n")
        if not clean:
            return
        with self._lock:
            self._lines.append(clean)
            self._total_count += 1
            if self._log_path is not None:
                with self._log_path.open("a", encoding="utf-8") as fh:
                    fh.write(clean + "\n")

    def snapshot(self, since: int = 0) -> tuple[list[str], int, int]:
        """Return `(lines_after_since, start_index, total_count)` safely."""
        with self._lock:
            total = self._total_count
            buf = list(self._lines)
        base_idx = total - len(buf)
        req_since = max(base_idx, int(since))
        rel = req_since - base_idx
        return buf[rel:], req_since, total


class _ThreadScopedLogHandler(logging.Handler):
    """Capture `scan2bim` logs emitted by a single worker thread into JobLogCollector."""

    def __init__(self, collector: JobLogCollector, thread_id: int) -> None:
        super().__init__(level=logging.INFO)
        self._collector = collector
        self._thread_id = thread_id
        self.setFormatter(
            logging.Formatter(
                "%(asctime)s  %(levelname)-7s  %(message)s",
                datefmt="%H:%M:%S",
            )
        )

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread != self._thread_id:
            return
        if not record.name.startswith("scan2bim"):
            return
        try:
            self._collector.append(self.format(record))
        except Exception:
            self.handleError(record)


@contextmanager
def capture_job_logs(collector: JobLogCollector | None) -> Iterator[None]:
    """Attach thread-scoped log capture on `scan2bim` loggers for the current block."""
    if collector is None:
        yield
        return

    handler = _ThreadScopedLogHandler(collector, threading.get_ident())
    root_pkg_logger = logging.getLogger("scan2bim")
    prev_level = root_pkg_logger.level
    raised_level = False
    if root_pkg_logger.getEffectiveLevel() > logging.INFO:
        root_pkg_logger.setLevel(logging.INFO)
        raised_level = True
    root_pkg_logger.addHandler(handler)
    try:
        yield
    finally:
        root_pkg_logger.removeHandler(handler)
        if raised_level:
            root_pkg_logger.setLevel(prev_level)


class ProgressReporter:
    """Composable 0-100% progress reporter with subrange scaling."""

    def __init__(
        self,
        sink: Callable[[float, str, str], None],
        *,
        start_pct: float = 0.0,
        end_pct: float = 100.0,
        default_stage: str = "",
        _state: dict[str, float] | None = None,
    ) -> None:
        self._sink = sink
        self._start = float(start_pct)
        self._end = float(end_pct)
        self._default_stage = default_stage
        self._state = _state if _state is not None else {"last_pct": 0.0}

    def report(
        self,
        local_pct: float,
        message: str,
        *,
        stage: str | None = None,
    ) -> float:
        """Map local `[0, 100]` progress onto this reporter's range and notify sink."""
        clamped_local = min(100.0, max(0.0, float(local_pct)))
        mapped = self._start + (clamped_local / 100.0) * (self._end - self._start)
        # Keep progress monotonic across rapid nested stage transitions.
        mapped = max(self._state["last_pct"], min(100.0, mapped))
        self._state["last_pct"] = mapped
        resolved_stage = stage if stage is not None else self._default_stage
        self._sink(round(mapped, 1), message, resolved_stage)
        return mapped

    def subrange(
        self,
        local_start_pct: float,
        local_end_pct: float,
        *,
        stage: str | None = None,
    ) -> ProgressReporter:
        """Create a child reporter mapping `[0, 100]` onto a sub-interval of this reporter."""
        span = self._end - self._start
        child_start = self._start + (min(100.0, max(0.0, local_start_pct)) / 100.0) * span
        child_end = self._start + (min(100.0, max(0.0, local_end_pct)) / 100.0) * span
        return ProgressReporter(
            self._sink,
            start_pct=child_start,
            end_pct=max(child_start, child_end),
            default_stage=stage if stage is not None else self._default_stage,
            _state=self._state,
        )

    def __call__(self, message: str) -> None:
        self._sink(round(self._state["last_pct"], 1), message, self._default_stage)


def coerce_progress_reporter(
    progress_callback: Any | None,
    *,
    default_stage: str = "Pipeline",
) -> ProgressReporter:
    """Adapt any callback (`ProgressReporter`, `Callable[[str], None]`, or `None`)."""
    if isinstance(progress_callback, ProgressReporter):
        return progress_callback

    if progress_callback is None:
        return ProgressReporter(lambda _pct, _msg, _st: None, default_stage=default_stage)

    def _legacy_sink(pct: float, msg: str, _stage: str) -> None:
        progress_callback(f"[{pct:5.1f}%] {msg}")

    return ProgressReporter(_legacy_sink, default_stage=default_stage)


def read_log_tail(log_path: str | Path, max_lines: int = 250) -> list[str]:
    """Read the last `max_lines` from a persisted process.log file safely."""
    path = Path(log_path)
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-max_lines:] if len(lines) > max_lines else lines
    except OSError:
        return []


def format_cli_progress_line(pct: float, message: str, stage: str, elapsed_s: float) -> str:
    prefix = f"[{pct:5.1f}% | {elapsed_s:5.1f}s]"
    return f"{prefix} {stage}: {message}" if stage else f"{prefix} {message}"


def make_cli_reporter(logger_obj: logging.Logger) -> ProgressReporter:
    """Build a CLI ProgressReporter that logs milestone jumps clearly without spam."""
    t_start = time.perf_counter()
    last_emit = {"pct": -10.0, "stage": ""}

    def _sink(pct: float, msg: str, stage: str) -> None:
        if (pct - last_emit["pct"] >= 5.0) or (stage != last_emit["stage"]) or pct >= 99.9:
            last_emit["pct"] = pct
            last_emit["stage"] = stage
            logger_obj.info(
                "%s", format_cli_progress_line(pct, msg, stage, time.perf_counter() - t_start)
            )

    return ProgressReporter(_sink, default_stage="Pipeline")
