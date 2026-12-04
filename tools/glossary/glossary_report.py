#!/usr/bin/env python3
"""glossary-report: report misheard proper names to the central candidate box
of sttich-server.

    glossary-report "heard|guess|sentence|context" ...   report
    glossary-report --flush                               only send the queue

guess, sentence and context may be empty ("Remina||I start Remina|").
The server checks against its glossary: "covered" means the glossary already
corrects the word (nothing stored); "reported" says how many times the same
name is pending in the box.

Never disturbs the workflow: timeout per request, exit code always 0. If the
server is unreachable (or has no candidate box, 404), the report goes into a
local queue; every later call sends the queue first.

In the review session (STTICH_GLOSSARY_REPORT_OFF set) the command does nothing.

Environment: STTICH_SERVER (default http://127.0.0.1:9001), STTICH_TIMEOUT
(seconds, default 5).
"""

import fcntl
import json
import os
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path

SERVER = os.environ.get("STTICH_SERVER", "http://127.0.0.1:9001").rstrip("/")
TIMEOUT = float(os.environ.get("STTICH_TIMEOUT", "5"))
STATE = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
QUEUE = STATE / "glossary-report" / "queue.jsonl"
FIELDS = ("heard", "guess", "sentence", "context")


class Unreachable(Exception):
    """Server gone, without a candidate box or broken: try again later."""


class Rejected(Exception):
    """400: the request will never be accepted, do not queue it."""


def send(body: dict) -> list:
    req = urllib.request.Request(
        SERVER + "/v1/glossary/candidates",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:200]
        if e.code == 400:
            raise Rejected(detail) from None
        raise Unreachable(f"HTTP {e.code}") from None
    except (urllib.error.URLError, socket.timeout, TimeoutError, OSError, ValueError) as e:
        raise Unreachable(str(getattr(e, "reason", e))) from None


def show(results: list, prefix: str = "") -> None:
    for r in results:
        if r.get("status") == "covered":
            print(f"{prefix}covered: {r.get('heard')} → {r.get('replaced')}")
        else:
            print(f"{prefix}reported: {r.get('heard')} ({r.get('count')}×)")


def parse(arg: str) -> dict | None:
    parts = (arg.split("|", 3) + ["", "", ""])[:4]
    cand = {k: v.strip() for k, v in zip(FIELDS, parts)}
    if not cand["heard"]:
        return None
    return {k: v for k, v in cand.items() if v or k == "heard"}


def hold_back(body: dict) -> None:
    QUEUE.parent.mkdir(parents=True, exist_ok=True)
    with open(QUEUE, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(body, ensure_ascii=False) + "\n")


def flush() -> bool:
    """Sends the queue; False if the server was unreachable."""
    if not QUEUE.exists():
        return True
    with open(QUEUE, "r+", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        lines = [z for z in f.read().splitlines() if z.strip()]
        rest, reachable = [], True
        for i, z in enumerate(lines):
            try:
                body = json.loads(z)
            except ValueError:
                print(f"glossary-report: broken line in {QUEUE} dropped", file=sys.stderr)
                continue
            try:
                show(send(body), prefix="sent later, ")
            except Rejected as e:
                print(f"glossary-report: rejected by the server, dropped: {e}", file=sys.stderr)
            except Unreachable:
                rest, reachable = lines[i:], False
                break
        f.seek(0)
        f.truncate()
        f.write("".join(z + "\n" for z in rest))
    return reachable


def main(argv: list[str]) -> int:
    if argv[:1] in (["-h"], ["--help"]):
        print(__doc__.strip())
        return 0
    if os.environ.get("STTICH_GLOSSARY_REPORT_OFF"):  # in the review session
        return 0
    try:
        reachable = flush()
        if argv[:1] == ["--flush"]:
            if not reachable:
                print(f"server {SERVER} unreachable, queue stays")
            return 0
        candidates = [c for c in map(parse, argv) if c]
        if not candidates:
            return 0
        body = {"host": socket.gethostname().split(".")[0], "candidates": candidates}
        if not reachable:
            hold_back(body)
            print(f"queued ({len(candidates)}): server unreachable")
            return 0
        try:
            show(send(body))
        except Unreachable as e:
            hold_back(body)
            print(f"queued ({len(candidates)}): {e}")
        except Rejected as e:
            print(f"glossary-report: rejected: {e}", file=sys.stderr)
    except Exception as e:  # never disturb the caller
        print(f"glossary-report: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
