# Glossary tools

Two small command-line tools (Python standard library only) around the
glossary candidate box of `sttich-server`. The server must run with
`--candidates-file` (and `--glossary-file`, so accepted entries have a place
to go).

## glossary-report

Reports misheard proper names from dictations to ONE central box
(`POST /v1/glossary/candidates`). The server checks against its glossary and
answers per finding:

- `covered: Pferdium → Ferdium` – the glossary already corrects it, nothing stored
- `reported: Quorbel (2×)` – stored; the number says how often the same name is pending in the box

```
glossary-report "heard|guess|sentence|context" …
glossary-report --flush
```

`guess`, `sentence` and `context` may be empty. Review happens later in bulk
(AI prepares, human decides, `POST /v1/glossary/candidates/decide`).

The call never gets in the way: timeout per request (`STTICH_TIMEOUT`,
default 5 s), exit code always 0. If the server is unreachable or has no
candidate box (404), the reports go to
`~/.local/state/glossary-report/queue.jsonl`; every later call sends them
first. Server address: `STTICH_SERVER` (default `http://127.0.0.1:9001`).
No auth, like the server.

### Letting AI agents report

The idea: whoever reads your dictated text is an AI agent anyway, and it
notices misheard names. `rule.md` is a short instruction for that. For Claude
Code, copy it to e.g. `~/.claude/rules/sttich-glossary.md` and include it from
`~/.claude/CLAUDE.md` with the line `@~/.claude/rules/sttich-glossary.md`.
Other agents take the same text in their own instruction file.

## glossary-review

Works through the box whenever it suits you (about once a month), on any
machine that can reach the server:

```
glossary-review
```

fetches the pending box and starts a Claude Code session (Sonnet, `agent.md`):
it groups duplicates, proposes in/out per name and, after your yes, decides on
the server (`accept` writes to the glossary and takes effect with the next
dictation; `reject` only goes to the archive). Subcommands: `pending`,
`glossary`, `replacements [all]` (what was heard → what the glossary made of it,
with counts; look here for false replacements), `accept "ENTRY" ID…`,
`reject "REASON" ID…`. The server rejects a collision with 409, and likewise a
spelling that would replace another known name or a common German word (mark it
with `!` or leave it out); then nothing is written. Inside the session
`glossary-report` reports nothing.

From a running Claude Code session the slash command `/glossary-review` does
the same: concatenate `command-header.md` and `agent.md` into
`~/.claude/commands/glossary-review.md`.

## Installation

Put both scripts on your `PATH` under their command names, for example:

```
ln -s "$PWD/tools/glossary/glossary_report.py" ~/.local/bin/glossary-report
ln -s "$PWD/tools/glossary/glossary_review.py" ~/.local/bin/glossary-review
```

`glossary-review` finds `agent.md` next to the script (symlinks are resolved).

With Nix, the flake package `glossary-tools` provides both commands
(`nix profile install github:dk-digitalservice/sttich#glossary-tools`, or
`programs.sttich-dictate.glossaryTools = true` in the home-manager module).

The server owns the glossary file; edit it by hand only while no review is
running.
