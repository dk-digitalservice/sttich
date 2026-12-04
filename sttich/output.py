"""Markdown generation (frontmatter + body) and output path logic."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Optional

from . import glossary as gloss
from .merge import MergedSegment

# Date patterns for deriving the date from file names.
_DATE_PATTERNS = (
    re.compile(r"(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})"),   # 2026-06-02
    re.compile(r"(?P<y>\d{4})(?P<m>\d{2})(?P<d>\d{2})"),     # 20260602
)


def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS."""
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def derive_date(input_path: str, override: Optional[str] = None) -> date:
    """Determine the meeting date.

    Priority: explicit `override` > date from file name > today.
    """
    if override:
        return datetime.strptime(override, "%Y-%m-%d").date()

    stem = Path(input_path).name
    for pattern in _DATE_PATTERNS:
        m = pattern.search(stem)
        if m:
            try:
                return date(int(m["y"]), int(m["m"]), int(m["d"]))
            except ValueError:
                continue
    return date.today()


def build_output_path(
    input_path: str,
    output: Optional[str],
    prefix: str = "",
    suffix: str = "",
    prefix_date: bool = False,
    meeting_date: Optional[date] = None,
) -> Path:
    """Build the final output path.

    File name schema: ``{prefix}{date?}{input-stem}{suffix}.md``.
    `output` can be a target directory OR a full file path (.md).
    """
    stem = Path(input_path).stem

    # Full file path explicitly given.
    if output and output.lower().endswith(".md"):
        return Path(output).expanduser()

    date_part = ""
    if prefix_date:
        d = meeting_date or date.today()
        date_part = d.strftime("%Y%m%d") + "-"

    filename = f"{prefix}{date_part}{stem}{suffix}.md"

    if output:
        return Path(output).expanduser() / filename
    return Path(input_path).expanduser().resolve().parent / filename


def _yaml_frontmatter(meta: dict) -> str:
    """Create the YAML frontmatter block."""
    lines = ["---"]
    lines.append(f"created: {meta['created']}")
    lines.append(f"modified: {meta['modified']}")
    lines.append("tags: [meeting, transcript]")
    lines.append(f"meeting_date: {meta['meeting_date']}")
    lines.append(f"audio_file: {meta['audio_file']}")
    lines.append(f"duration_min: {meta['duration_min']}")
    lines.append(f"speaker_count: {meta['speaker_count']}")
    lines.append("participants: []")
    lines.append('topic: ""')
    lines.append("---")
    return "\n".join(lines)


def _group_turns(segments: list[MergedSegment]) -> list[tuple[str, float, str]]:
    """Group consecutive segments of the same speaker into turns.

    Yields (speaker_label, start_seconds, text) per speaker change.
    """
    turns: list[tuple[str, float, list[str]]] = []
    for seg in segments:
        if turns and turns[-1][0] == seg.speaker_label:
            turns[-1][2].append(seg.text)
        else:
            turns.append((seg.speaker_label, seg.start, [seg.text]))
    return [(label, start, " ".join(parts)) for label, start, parts in turns]


def build_markdown(
    segments: list[MergedSegment],
    meta: dict,
    glossary: Optional[Sequence[gloss.Entry]] = None,
) -> str:
    """Build the complete Markdown document (frontmatter + body).

    `glossary` is the ONE replacement point per speaker turn (glossary.md):
    AFTER `_group_turns`, BEFORE formatting the line. `None` or empty means
    byte for byte the same as without glossary.
    """
    parts = [_yaml_frontmatter(meta), ""]
    for label, start, text in _group_turns(segments):
        ts = format_timestamp(start)
        if glossary:
            text = gloss.replace(text, glossary)
        parts.append(f"**[{label} | {ts}]** {text}")
    # Trailing newline.
    return "\n".join(parts) + "\n"


def write_markdown(path: Path, content: str) -> None:
    """Write the Markdown document (creates the target directory if needed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
