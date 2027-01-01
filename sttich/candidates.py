"""The central collection box for glossary suggestions and their decisions.

Spec: `docs/architecture/candidates.md`. Pure logic without FastAPI: imports
only `glossary` from `sttich`, otherwise only the standard library. No
header, no token, no role. The files ARE the state: no cache, no stamp. The
only file accesses are the three seams `_read`, `_append`, `_replace`, looked
up through the module at runtime so a test can hook them.
"""

import collections
import dataclasses
import json
import logging
import os
import pathlib
import stat
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime, timezone

from sttich import glossary

# Limits (candidates.md). Read as module attributes on EVERY check, never
# bound as default arguments.
MAX_PER_REQUEST: int = 1000
MAX_CHARS: dict[str, int] = {"host": 64, "heard": 200, "guess": 200,
                             "sentence": 1000, "context": 2000, "id": 64,
                             "entry": 1000, "reason": 1000}

LOGGER = "sttich.candidates"
FIELDS = ("id", "ts", "host", "heard", "guess", "sentence", "context")
DECISION_FIELDS = ("decision", "decided_at", "reason", "entry")
DECISIONS = ("accept", "reject")
_OPTIONAL = ("guess", "sentence", "context")

_log = logging.getLogger(LOGGER)


class CandidateError(ValueError):
    """Broken request; the message names the field (with index) and the
    reason."""


class Conflict(Exception):
    """A valid decision the current state does not allow; nothing written."""


@dataclasses.dataclass(frozen=True)
class Candidate:
    heard: str
    guess: str
    sentence: str
    context: str


@dataclasses.dataclass(frozen=True)
class Report:
    id: str
    ts: str
    host: str
    heard: str
    guess: str
    sentence: str
    context: str


@dataclasses.dataclass(frozen=True)
class Decision:
    ids: tuple[str, ...]
    decision: str
    entry: glossary.Entry | None
    reason: str


# --- The three file seams ----------------------------------------------------

def _read(path) -> bytes:
    """The whole content; `FileNotFoundError` propagates."""
    return pathlib.Path(path).read_bytes()


def _append(path, data: bytes) -> None:
    with open(path, "ab") as f:
        f.write(data)


def _replace(path, data: bytes) -> None:
    """Atomic via a temp file in the same directory; the permission bits of
    the old file are kept, a new one gets 0o644 (mkstemp creates 0o600)."""
    try:
        mode = stat.S_IMODE(os.stat(path).st_mode)
    except FileNotFoundError:
        mode = 0o644
    fd, tmp = tempfile.mkstemp(dir=pathlib.Path(path).parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.fchmod(f.fileno(), mode)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


# --- Checks on the raw bytes -------------------------------------------------

def _object(body: bytes) -> dict:
    try:
        o = json.loads(body.decode("utf-8"))
    except ValueError as exc:   # UnicodeDecodeError and JSONDecodeError
        raise CandidateError(f"not UTF-8 JSON: {exc}") from None
    if not isinstance(o, dict):
        raise CandidateError("not a JSON object")
    return o


def _text(value, field: str, name: str, required: bool) -> str:
    """Stripped and within the limit; missing/null when not required is ""."""
    if value is None and not required:
        return ""
    if not isinstance(value, str):
        raise CandidateError(f"{name}: not a string")
    s = value.strip()
    if required and not s:
        raise CandidateError(f"{name}: empty")
    if len(s) > MAX_CHARS[field]:
        raise CandidateError(f"{name}: longer than {MAX_CHARS[field]} characters")
    return s


def _list(value, name: str) -> list:
    if not isinstance(value, list):
        raise CandidateError(f"{name}: not a list")
    if len(value) > MAX_PER_REQUEST:
        raise CandidateError(f"{name}: more than {MAX_PER_REQUEST} elements")
    return value


def check_report(body: bytes) -> tuple[str, list[Candidate]]:
    o = _object(body)
    host = _text(o.get("host"), "host", "host", True)
    candidates = []
    for i, c in enumerate(_list(o.get("candidates"), "candidates")):
        if not isinstance(c, dict):
            raise CandidateError(f"candidates[{i}]: not an object")
        name = f"candidates[{i}].heard"
        heard = _text(c.get("heard"), "heard", name, True)
        if not glossary.normalize(heard):
            raise CandidateError(f"{name}: empty normal form")
        candidates.append(Candidate(heard, *(
            _text(c.get(f), f, f"candidates[{i}].{f}", False)
            for f in _OPTIONAL)))
    return host, candidates


def check_decision(body: bytes) -> Decision:
    o = _object(body)
    ids = () if o.get("ids") is None else tuple(dict.fromkeys(
        _text(x, "id", f"ids[{i}]", True)
        for i, x in enumerate(_list(o["ids"], "ids"))))
    d = o.get("decision")
    d = d.strip() if isinstance(d, str) else d
    if d not in DECISIONS:
        raise CandidateError("decision: neither accept nor reject")
    raw = o.get("entry")
    entry = None
    if d == "accept":
        s = _text(raw, "entry", "entry", True)
        try:
            entries = glossary.parse_param(s)
        except glossary.GlossaryError as exc:
            raise CandidateError(f"entry: {exc}") from None
        if len(entries) != 1:
            raise CandidateError(
                f"entry: {len(entries)} entries instead of exactly one")
        entry = entries[0]
    else:
        if raw is not None and not (isinstance(raw, str) and not raw.strip()):
            raise CandidateError("entry: not allowed when rejecting")
        if not ids:
            raise CandidateError("ids: empty when rejecting")
    reason = o.get("reason")
    if reason is None:
        reason = ""
    elif not isinstance(reason, str):
        raise CandidateError("reason: not a string")
    elif len(reason) > MAX_CHARS["reason"]:
        raise CandidateError(
            f"reason: longer than {MAX_CHARS['reason']} characters")
    return Decision(ids=ids, decision=d, entry=entry, reason=reason)


def archive_path(path) -> pathlib.Path:
    p = pathlib.Path(path)
    return p.with_name(p.stem + ".archive" + p.suffix)


def replacements_path(path) -> pathlib.Path:
    p = pathlib.Path(path)
    return p.with_name(p.stem + ".replacements" + p.suffix)


# --- Lines -------------------------------------------------------------------

def _valid(raw: bytes, keys: tuple[str, ...]):
    """The dict of a valid line, "" for an empty one, None for a broken one."""
    try:
        text = raw.decode("utf-8")
        if not text.strip():
            return ""
        o = json.loads(text)
    except ValueError:
        return None
    if (not isinstance(o, dict) or set(o) != set(keys)
            or not all(isinstance(v, str) for v in o.values())
            or not o["id"] or not o["heard"]
            or o.get("decision", "accept") not in DECISIONS):
        return None
    return {k: o[k] for k in keys}


def _line(d: dict) -> bytes:
    return json.dumps(d, ensure_ascii=False).encode("utf-8") + b"\n"


def _repair(data: bytes) -> bytes:
    """A leading \\n if the last byte is not one (half a last line)."""
    return b"\n" if data and not data.endswith(b"\n") else b""


def _time(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(
        timespec="seconds")


class CandidateBox:
    """Candidates file, the archive next to it and (on accept) the glossary
    file, all under ONE lock per box."""

    def __init__(self, path: str | os.PathLike, *,
                 glossary_path: str | os.PathLike | None = None,
                 clock=time.time,
                 guard: Callable[[Sequence[glossary.Entry], glossary.Entry],
                                 None] | None = None) -> None:
        self.path = path
        self.glossary_path = glossary_path
        self._archive = archive_path(path)
        self._clock = clock
        self._guard = guard
        # Own file, own lock: a dictation never waits for a decision.
        self._replacements = replacements_path(path)
        self._replacements_lock = threading.Lock()
        self._lock = threading.Lock()
        self._broken: dict[object, int] = {}    # per file: count at last read
        with self._lock:
            self._load(self.path, FIELDS)       # the warning comes at construction

    def _load(self, path, keys):
        """(bytes, [(raw line with terminator, dict | "" | None)]); a missing
        file is empty. EXACTLY ONE WARNING per change in the number of broken
        lines of this file."""
        try:
            data = _read(path)
        except FileNotFoundError:
            data = b""
        segments = data.split(b"\n")
        raw = [s + b"\n" for s in segments[:-1]] + segments[-1:]
        lines = list(zip(raw, (_valid(s, keys) for s in segments)))
        broken = sum(1 for _, z in lines if z is None)
        if broken != self._broken.get(path, 0):
            _log.warning("%s: %d broken line(s), left in place", path, broken)
        self._broken[path] = broken
        return data, lines

    def pending(self) -> list[Report]:
        with self._lock:
            return [Report(**z) for _, z in self._load(self.path, FIELDS)[1] if z]

    def archive(self) -> list[dict]:
        with self._lock:
            return [z for _, z in self._load(
                self._archive, FIELDS + DECISION_FIELDS)[1] if z]

    def report(self, host: str, candidates: Sequence[Candidate],
               glossary_entries: Sequence[glossary.Entry]) -> list[dict]:
        with self._lock:
            data, lines = self._load(self.path, FIELDS)
            forms = [glossary.normalize(z["heard"]) for _, z in lines if z]
            ts = _time(self._clock())
            out, new = [], b""
            for c in candidates:
                replaced = glossary.replace(c.heard, glossary_entries, log=False)
                if replaced != c.heard:
                    out.append({"heard": c.heard, "status": "covered",
                                "replaced": replaced})
                    continue
                r = Report(uuid.uuid4().hex[:12], ts, host, c.heard,
                           c.guess, c.sentence, c.context)
                form = glossary.normalize(c.heard)
                forms.append(form)
                out.append({"heard": c.heard, "status": "reported",
                            "id": r.id, "count": forms.count(form)})
                new += _line(dataclasses.asdict(r))
            if new:
                _append(self.path, _repair(data) + new)
            if candidates:
                reported = sum(1 for a in out if a["status"] == "reported")
                _log.info("candidates from %s: %d reported, %d covered", host,
                          reported, len(out) - reported)
            return out

    def decide(self, d: Decision) -> dict:
        with self._lock:
            _, lines = self._load(self.path, FIELDS)
            pending_ids = {z["id"] for _, z in lines if z}
            hits = {i for i, (_, z) in enumerate(lines)
                    if z and z["id"] in d.ids}
            line, written = None, False
            if d.decision == "accept":
                line, written = self._add_to_glossary(d.entry)
            if hits:
                archive_data, _ = self._load(self._archive,
                                             FIELDS + DECISION_FIELDS)
                decided_at = _time(self._clock())
                _append(self._archive, _repair(archive_data) + b"".join(
                    _line({**lines[i][1], "decision": d.decision,
                           "decided_at": decided_at, "reason": d.reason,
                           "entry": line or ""})
                    for i in sorted(hits)))
                _replace(self.path, b"".join(
                    r for i, (r, _) in enumerate(lines) if i not in hits))
            answer = {
                "decision": d.decision,
                "archived": [lines[i][1]["id"] for i in sorted(hits)],
                "unknown": [i for i in d.ids if i not in pending_ids],
                "line": line, "written": written}
            _log.info("decision %s: %d archived, %d unknown, line %r %s",
                      d.decision, len(answer["archived"]),
                      len(answer["unknown"]), line,
                      "written" if written else "not written")
            return answer

    def _add_to_glossary(self, entry: glossary.Entry) -> tuple[str, bool]:
        """Steps 2 to 4 of "What accept does"; Conflict means: nothing
        written."""
        if self.glossary_path is None:
            raise Conflict("accept without a glossary file (--glossary-file)")
        try:
            text = _read(self.glossary_path).decode("utf-8")
        except FileNotFoundError:
            text = ""
        except UnicodeDecodeError as exc:
            raise Conflict(f"glossary file {self.glossary_path}: not UTF-8 "
                           f"({exc})") from None
        try:
            result = glossary.add_entry(text, entry)
            if self._guard is not None:
                self._guard(glossary.merge([], glossary.parse_file(text)),
                            entry)
        except glossary.GlossaryError as exc:     # Collision, Falsifies included
            raise Conflict(str(exc)) from None
        if result.changed:
            _replace(self.glossary_path, result.text.encode("utf-8"))
        return result.line, result.changed

    # --- Replacements (candidates.md, "Replacements") -----------------------

    def record(self, heard: str, name: str, distance: int) -> None:
        """One line per replacement: only the pair, never the text around it.
        A write error costs the line, never the dictation."""
        line = _line({"ts": _time(self._clock()), "heard": heard,
                      "name": name, "distance": distance})
        try:
            with self._replacements_lock:
                _append(self._replacements, line)
        except OSError as exc:
            _log.warning("replacement not recorded: %s", exc)

    def replacements(self, entries: Sequence[glossary.Entry]) -> list[dict]:
        """The recorded pairs with count and last time, most frequent first.
        `current`: would the glossary of today still do exactly this?"""
        try:
            with self._replacements_lock:
                data = _read(self._replacements)
        except FileNotFoundError:
            return []
        count: collections.Counter = collections.Counter()
        last: dict[tuple[str, str], dict] = {}
        for raw in data.split(b"\n"):
            try:
                o = json.loads(raw)
                pair = (o["heard"], o["name"])
                o["ts"], o["distance"]
            except (ValueError, KeyError, TypeError):
                continue            # empty or half a line after a crash
            count[pair] += 1
            last[pair] = o
        return [{"heard": heard, "name": name, "count": n,
                 "distance": last[heard, name]["distance"],
                 "last": last[heard, name]["ts"],
                 "current": glossary.replace(heard, entries, log=False) == name}
                for (heard, name), n in count.most_common()]
