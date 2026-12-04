"""Dependency-free progress bar + speed formatting for the CLI.

Deliberately without an external dependency (no tqdm): a carriage-return bar
on stdout. The pure render/format functions are side-effect free and
tested; ``ProgressBar`` is the thin IO shell that only animates on a real
terminal (``isatty``) — for pipes/non-TTY (e.g. install.py
self-test) it stays silent, so that no \\r spam ends up in logs.
"""

from __future__ import annotations

import sys
import threading
from typing import TextIO

BAR_WIDTH = 15
_FILLED = "█"
_EMPTY = "░"


def render_bar(label: str, done: int, total: int, width: int = BAR_WIDTH) -> str:
    """Return the bar line as a string (without ``\\r``/newline).

    ``total <= 0`` is treated as 0 % (no ZeroDivision); ``done`` is
    clamped to ``[0, total]``. Look:
    ``[2/3] Transkription  [██████████░░░░░]  67%  (10/15)``.
    """
    if total <= 0:
        done, total = 0, 0
        ratio = 0.0
        filled = 0
    else:
        done = max(0, min(done, total))
        ratio = done / total
        filled = round(width * ratio)

    bar = _FILLED * filled + _EMPTY * (width - filled)
    percent = round(ratio * 100)
    return f"{label}  [{bar}]  {percent}%  ({done}/{total})"


def format_mmss(seconds: float) -> str:
    """Format seconds as ``M:SS`` (e.g. ``0:57``, ``12:03``)."""
    total = int(round(seconds))
    minutes, secs = divmod(total, 60)
    return f"{minutes}:{secs:02d}"


def format_rtf(audio_seconds: float, elapsed_seconds: float) -> str:
    """Realtime factor as ``18× Echtzeit`` (German decimal comma).

    ``elapsed_seconds <= 0`` -> ``—`` (no meaningful factor measurable).
    From a factor of 10 onwards integer, below that with one decimal place.
    """
    if elapsed_seconds <= 0:
        return "—"
    rtf = audio_seconds / elapsed_seconds
    if rtf >= 10:
        value = f"{round(rtf)}"
    else:
        value = f"{rtf:.1f}".replace(".", ",")
    return f"{value}× Echtzeit"


class ProgressBar:
    """Carriage-return bar on ``stream`` — only active on a real terminal."""

    def __init__(self, label: str, *, stream: TextIO | None = None, width: int = BAR_WIDTH):
        self.label = label
        self.width = width
        self.stream = stream if stream is not None else sys.stdout
        isatty = getattr(self.stream, "isatty", None)
        self.enabled = bool(isatty()) if callable(isatty) else False

    def update(self, done: int, total: int) -> None:
        if not self.enabled:
            return
        self.stream.write("\r" + render_bar(self.label, done, total, self.width))
        self.stream.flush()

    def finish(self) -> None:
        if not self.enabled:
            return
        self.stream.write("\n")
        self.stream.flush()


def _enable_ansi_windows() -> None:
    """Enable VT100 escape codes on the Windows console (ENABLE_VIRTUAL_TERMINAL_PROCESSING)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_ulong()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass


class ParallelProgressBar:
    """Two progress bars on one line each, thread-safe.

    Both slots write under a lock; the renderer overwrites both lines
    atomically via ANSI cursor-up — only active on a real terminal.
    """

    def __init__(
        self,
        label_top: str,
        label_bottom: str,
        *,
        stream: TextIO | None = None,
        width: int = BAR_WIDTH,
    ):
        self._labels = [label_top, label_bottom]
        self._state = [(0, 0), (0, 0)]
        self._width = width
        self._stream = stream if stream is not None else sys.stdout
        isatty = getattr(self._stream, "isatty", None)
        self.enabled = bool(isatty()) if callable(isatty) else False
        self._lock = threading.Lock()
        self._initialized = False
        _enable_ansi_windows()

    def _render(self) -> None:
        s = self._stream
        line0 = render_bar(self._labels[0], *self._state[0], self._width)
        line1 = render_bar(self._labels[1], *self._state[1], self._width)
        if not self._initialized:
            # First output: write both lines, cursor stays at the end of line 2.
            s.write(f"\r{line0}\n\r{line1}")
            self._initialized = True
        else:
            # 1 line up (we are at the end of line 2), overwrite both lines.
            s.write(f"\033[1A\r\033[2K{line0}\n\r\033[2K{line1}")
        s.flush()

    def updater(self, slot: int):
        """Return a ``(done, total) -> None`` callback for slot 0 or 1."""
        def _update(done: int, total: int) -> None:
            if not self.enabled:
                return
            with self._lock:
                self._state[slot] = (done, total)
                self._render()
        return _update

    def finish(self) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._stream.write("\n")
            self._stream.flush()
