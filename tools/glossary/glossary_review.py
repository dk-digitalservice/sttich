#!/usr/bin/env python3
"""glossary-review: work through the central candidate box of sttich-server.

    glossary-review                           fetch the box, start a review session
    glossary-review pending                   show the pending box, grouped
    glossary-review glossary                  show the server's current glossary
    glossary-review replacements [all]        heard → replaced, most frequent first
    glossary-review accept "ENTRY" ID…        write to the glossary, archive the reports
    glossary-review reject "REASON" ID…       only archive the reports

ENTRY has the form of a glossary line: `Correct = Variant1, !Variant2`.
The server owns the glossary and checks for collisions on accept (then
error 409, nothing written). It also refuses a spelling that would replace
another known name or an ordinary word; `!` marks it literal-only.
`replacements` leaves out what today's glossary no longer does (`all` shows
it). `accept` without IDs only writes the entry.

Without arguments a Claude session (Sonnet) starts with the pending box and
the instructions from agent.md; it proposes, you decide. Inside this session
glossary-report does nothing (STTICH_GLOSSARY_REPORT_OFF=1).

Environment: STTICH_SERVER (default http://127.0.0.1:9001, same as
glossary-report).
"""

import collections
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

SERVER = os.environ.get("STTICH_SERVER", "http://127.0.0.1:9001").rstrip("/")
HERE = Path(__file__).resolve().parent
# When packaged, agent.md lives under share/; during development next to the script.
AGENT = next((p for p in (HERE.parent / "share" / "sttich-glossary" / "agent.md",
                          HERE / "agent.md") if p.exists()), None)


class Error(Exception):
    pass


def call(path: str, body: dict | None = None):
    req = urllib.request.Request(
        SERVER + path,
        data=None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="GET" if body is None else "POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:2000]
        try:
            detail = json.loads(detail).get("detail", detail)
        except (ValueError, AttributeError):
            pass
        raise Error(f"HTTP {e.code}: {detail}") from None
    except (urllib.error.URLError, OSError) as e:
        raise Error(f"{SERVER} unreachable: {getattr(e, 'reason', e)}") from None


def rough(word: str) -> str:
    """Display only: same spelling up to case and punctuation."""
    return "".join(c for c in word.casefold() if c.isalnum())


def box_text() -> str:
    box = call("/v1/glossary/candidates")
    if not box:
        return "box empty"
    groups = collections.defaultdict(list)
    for m in box:
        groups[rough(m["heard"]) or m["heard"]].append(m)
    lines = [f"Pending box: {len(box)} reports, {len(groups)} spellings"]
    for ms in groups.values():
        lines.append(f"\n{ms[0]['heard']} ({len(ms)}×)")
        for m in ms:
            lines.append(f"  id={m['id']} {m['ts'][:10]} {m['host']}"
                         f" | guess: {m['guess'] or '–'}"
                         f" | sentence: {m['sentence'] or '–'}"
                         f" | context: {m['context'] or '–'}")
    return "\n".join(lines)


def glossary_text() -> str:
    lines = []
    for e in call("/v1/glossary"):
        names = [("!" if lit else "") + n
                 for n, lit in zip([e["name"], *e["variants"]], e["literal"])]
        lines.append(names[0] + (" = " + ", ".join(names[1:]) if len(names) > 1 else ""))
    return "\n".join(lines) or "glossary empty"


def replacements_text(everything: bool) -> str:
    lines = []
    for r in call("/v1/glossary/replacements"):
        if r["current"] or everything:
            kind = "exact" if r["distance"] == 0 else "fuzzy"
            lines.append(f"{r['count']}× {r['heard']} → {r['name']} ({kind}, last "
                         f"{r['last'][:10]}{'' if r['current'] else ', no longer'})")
    return "\n".join(lines) or "no replacements"


def accept(entry: str, ids: list[str]) -> str:
    a = call("/v1/glossary/candidates/decide",
             {"ids": ids, "decision": "accept", "entry": entry})
    text = f"accepted: {a['line']}" + ("" if a.get("written") else " (was already there)")
    text += f" — archived {len(a['archived'])}"
    return text + (f", unknown {a['unknown']}" if a["unknown"] else "")


def reject(reason: str, ids: list[str]) -> str:
    a = call("/v1/glossary/candidates/decide",
             {"ids": ids, "decision": "reject", "reason": reason})
    return (f"rejected: {len(a['archived'])} archived"
            + (f", unknown {a['unknown']}" if a["unknown"] else ""))


def session() -> int:
    text = box_text()
    if text == "box empty":
        print(text)
        return 0
    claude = shutil.which("claude")
    if not claude or not AGENT:
        print(text)
        print("\nclaude or agent.md not found — box only shown", file=sys.stderr)
        return 1
    os.environ["STTICH_GLOSSARY_REPORT_OFF"] = "1"
    os.execv(claude, [claude, "--model", "sonnet",
                      "--append-system-prompt-file", str(AGENT), text])


def main(argv: list[str]) -> int:
    cmd, rest = (argv[0], argv[1:]) if argv else ("", [])
    try:
        if not argv:
            return session()
        if cmd in ("-h", "--help"):
            print(__doc__.strip())
            return 0
        if cmd == "pending" and not rest:
            print(box_text())
            return 0
        if cmd == "glossary" and not rest:
            print(glossary_text())
            return 0
        if cmd == "replacements" and rest in ([], ["all"]):
            print(replacements_text(bool(rest)))
            return 0
        if cmd == "accept" and rest:
            print(accept(rest[0], rest[1:]))
            return 0
        if cmd == "reject" and len(rest) >= 2:
            print(reject(rest[0], rest[1:]))
            return 0
    except Error as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(__doc__.strip(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
