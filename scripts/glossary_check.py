"""Checks a glossary file without a server and without a venv (glossary.py is
pure standard library).

    python3 scripts/glossary_check.py                  check the file (broken → exit 1)
    python3 scripts/glossary_check.py WORD|SENTENCE …  per argument: what the glossary makes of it

The file is `glossary.example.txt` in the repo, or the path in
STTICH_GLOSSARY_FILE (relative paths are relative to the repo).
"""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from sttich import glossary  # noqa: E402


def main() -> int:
    path = REPO / os.environ.get("STTICH_GLOSSARY_FILE", "glossary.example.txt")
    try:
        entries = glossary.parse_file(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, glossary.GlossaryError) as exc:
        print(f"glossary broken: {exc}", file=sys.stderr)
        return 1
    if len(sys.argv) == 1:
        print(f"glossary valid, {len(entries)} entries")
    for text in sys.argv[1:]:
        print(glossary.replace(text, entries, log=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
