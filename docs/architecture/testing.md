# Testing

What is tested, how, and what is measured instead of tested. Framework:
**pytest**, test files `tests/test_*.py`; property tests with **hypothesis**;
mutation testing with **mutmut**. No linter or type checker is part of the
gate; the tests ARE the gate.

## Running tests

- Plain: `uv run pytest -q`. pytest only collects under `tests/`
  (`testpaths` in `pyproject.toml`); mutmut puts a copy of the tests under
  `mutants/`, which a run without a path would otherwise collect twice.
- **On a shared machine, run through `scripts/test-run.sh`:**
  `bash scripts/test-run.sh pytest -q`. Every run gets its own systemd user
  scope with `MemoryMax` 6G without swap, `CPUQuota` 400 % and `nice 15`
  (adjustable via `STTICH_TEST_MEM` / `STTICH_TEST_CPU`, never without a cap).
  If a run exceeds that, the scope dies and the run is red; the machine stays
  up. Why: an uncapped mutmut run once made a machine unreachable together with
  the production server running on it. The script also takes Python 3.11,
  ffmpeg, uv and the wheels' runtime libraries (libstdc++, zlib) from nixpkgs,
  for machines without nix-ld.
- Tests need no GPU and no model: only Python 3.11 and the manylinux wheels.
- Hypothesis profiles in `tests/conftest.py`: `gate` (default, 100 examples)
  and `strength` (`HYPOTHESIS_PROFILE=strength`, 2000 examples), both without a
  per-example deadline: tests may run on a machine that also serves sttich, and
  a time limit would just be noise there.

## Test hygiene

- **Tests never run against a production service.** API tests use FastAPI's
  `TestClient` with a fake engine instead of a model, in-process, never on port
  9001.
- What the `TestClient` cannot express (splitting of the body, gaps between two
  pieces, a disconnect in the middle of the body) runs in-process via
  `httpx.ASGITransport`, and for the disconnect via `scope`/`receive`/`send`
  directly; also with a fake instead of a model. Why: the `TestClient` joins a
  generator body into ONE piece (it calls `request.read()`), so a test with it
  would also pass for a handler using `await request.body()`, blind to exactly
  what the stream does. `httpx.ASGITransport` streams piece by piece, but sends
  `http.disconnect` only when request AND response are done.
- Tests that load the real model are measurements (below), not unit tests.
- **Test data are meeting contents.** Recordings and reference transcripts
  never go into the repo; `.gitignore` excludes audio in both spellings
  (`*.mp3`, `*.MP3`, …) and transcript files. German dictation sentences used
  as test strings are fine.
- **Every test file starts with `# because: <ID | bug <id> | contract
  <interface> | example <ref>>`**, naming the invariant or reason it exists
  for. Older files from before the rule have no marker.

## Which modules get strong tests

Tiers by consequence, not by effort:

| Tier | What a bug does | Modules |
|---|---|---|
| 1 | silent data loss or a security hole | none (there is no auth by design; see below) |
| 2 | silent but repairable: missing, duplicated or swapped words in a dictation that can be spoken again; a lost or wrongly rejected glossary suggestion that the next dictation produces again; a glossary line recoverable from archive and backup | `sttich/stream.py`, `sttich/server.py`, `sttich/transcribe.py`, `sttich/glossary.py`, `sttich/candidates.py` |
| 3 | visible: error message, crash, wrong format | everything else |

- Tier 2 modules get property tests derived from the invariants in the
  architecture documents (IDs like `BS-1`, `SA-5`, `GL-12`), and mutation
  testing. The list of tier 2 modules must match `[tool.mutmut] only_mutate` in
  `pyproject.toml`.
- Why `server.py` is tier 2: the stream handler sits on the word path (a
  skipped or doubly fed body piece means missing or doubled words while the
  client sees 200), and the engine assembly decides at start WHAT decodes (a
  device branch that silently switches to greedy costs WER points nobody
  attributes correctly; AE-1).
- Why the candidate box is tier 2 although it writes durable files: every
  decision is recorded in the archive with the line written, a mistake is a
  readable text line that can be undone by hand, and no auth is a deliberate
  decision for a trusted network, not a hole.
- Deliberately untested assembly: `Engine._run_job`'s real seams, `_warmup`,
  the loaders (`_build_recognizer`, `_build_vad`, `load_faster_whisper`, …) and
  the CLI-only offline path. The equality of fakes and real libraries is proven
  by measurement runs, not by tests.

## Rules for writing tests

- **Fakes, not models.** Property tests run against fakes of the VAD, the queue
  and the engine, never against a real model.
- **The interface of a fake is exactly what the code uses**, no more: five
  points for the VAD, two for the `Future`, four for the recognizer
  (`chunking.md`, `asr-engine.md`). If the list grows, the fake grows, and at
  some point the test checks the fake instead of the code.
- **A reference implementation is written from the document, never imported
  from `sttich`.** An oracle that is the production function is blind to every
  bug in it. (Lesson from AE-8: `_fw_windows` as its own oracle hid three
  bugs.)
- **A differential oracle over two callers of ONE shared function only proves
  that they share it.** SA-1 compares the file and the stream endpoint, and
  both format in ONE place; every mutation there changes both responses alike.
  Where a contract fixes an outside view, the test needs, alongside the
  differential, at least one written-out expectation as an anchor (SA-7).
- **A test that should catch an INTENT checks it at runtime.** A source-text
  predicate (SA-4) is acceptable only when the rule itself is about text.
- **A fake at a seam is measured by what the production side READS**, not by
  what the test needs. Whoever builds a real `Engine` through its seams gives
  the pipeline fake `model=SimpleNamespace(model=SimpleNamespace(device="cpu"))`,
  because `Engine.__init__` reads that chain without fallback.
- **A hygiene promise in a module docstring is no guard.** If a test module
  promises "never ffmpeg", it routes every call through ONE helper that
  enforces it, instead of trusting 29 call sites.

### Concurrency

Concurrency tests (SA-5, GL-6, KA-5) use the REAL `GpuQueue` and the real job
pool; a queue fake without threads cannot show overlap. Four rules:

1. Per SETTING exactly ONE real queue or pool, shared by all examples of a
   property test and built outside the `@given` function. `GpuQueue` has no
   stop; its workers are daemon threads, and one queue per example would leave
   2000 × `GPU_WORKERS` orphaned threads under the `strength` profile. The test
   sets the constants BEFORE construction and resets them afterwards.
2. Step and job fakes report start and end to a log and wait on
   `threading.Event`s the test releases. The test observes OVERLAP and ORDER,
   never time; no `sleep` oracle.
3. Every wait has a timeout (`Event.wait(timeout)`,
   `Future.result(timeout)`), so a hang is a red assertion, not a hanging run.
4. The job fake hangs at the seam to the pool and replaces the job's work:
   `_run_job` never runs, so no ffmpeg, no diarization, no model.

For the candidate box the oracle is the same idea at the file level: hooks at
the three file seams log every call with its thread, and under ONE lock per box
the seam calls of one operation must never interleave with another's.

### Decisions with dates

Test comments refer to these by date.

- **2026-10-05: tests of a FUNCTION check it directly; tests of a PLACE may take
  the function as an oracle.** GL-1 to GL-6 pin `sttich/glossary.py` against
  their own reference implementations; SA-11 pins the PLACES in the server and
  may use `glossary.replace`/`glossary.merge` as the expectation, because the
  contract there is "the same function, here and here", not "the function is
  right". Mixing both in one test ends up checking the fake. Since `create_app`
  is a factory, at least one test calls it DIRECTLY, otherwise mutation testing
  is blind to it.
- **2026-10-06: a generator may only produce what the interface can EXPRESS.**
  A path from `st.text(alphabet="abc/._-")` passed after `--glossary-file` can be
  `-_`, which argparse reads as an option (exit code 2); no correct code can
  accept that. Whoever generates a command-line value, a file name or a header
  value cuts away the characters the reader parses as syntax (a header reader
  trims CR, LF and edge whitespace; argparse reads a leading `-`), and writes the
  reason at the generator, not in the test.
- **2026-10-06: a broken test is reported and re-frozen, not worked around.** A
  report that lacks "why no code can make this green" is a request to bend the
  rules, not a finding.
- **2026-10-20: an exclusion inherited by an extended test is re-checked
  against the new code.** An `assume()` that was justified by "unreachable"
  stays only if the new code really cannot reach the excluded input (GL-14 was
  found exactly there).
- **2026-10-20: a fake that DISCARDS arguments makes every hand-over untestable.**
  A fake at a seam records EVERY argument the production code passes, and the
  test checks at least one of them against a value different from the default
  (AE-11).

## Mutation testing

- `mutmut` on the tier 2 modules (`[tool.mutmut]` in `pyproject.toml`), run
  capped through `scripts/test-run.sh`. Two test exclusions apply under
  `mutants/` only (see the comments in `pyproject.toml`).
- **Surviving mutants and mutants without a test are candidates for new
  invariants.** Each survivor is judged individually: equivalent (with the
  reason), a message text (excluded on purpose; tests do not pin exception
  texts, only their type and, for HTTP, the `detail` prefix), or a real gap
  that becomes a new invariant with a test.
- **A run with timeouts has not measured its timeout mutants.** Rerun them
  serially with a high `timeout_multiplier`; a growing endless loop dies under
  a memory cap, an endless loop without allocation stays undecidable by waiting.
- **The run is not bit-reproducible**; a single mutant's verdict is cross-checked
  with a bite test (apply the mutant to a copy, run the relevant tests).
- **A mutant that MUST survive needs no test**, but a written reason, e.g. the
  redundant ranking criterion in `glossary.md`.

## Measurements instead of tests

Quality and speed of the engines are **measurements, run and read by a
person**, not automatic gates: they need test recordings, often a GPU, and up
to minutes per run.

| Script | Measures |
|---|---|
| `scripts/fw_eval.py` | engine directly: time and WER against a reference; `--device cpu`, `--engine parakeet`, `--beam` as measurement axes |
| `scripts/server_eval.py --mode dictation` | dictation endpoint: wall time, WER |
| `scripts/server_eval.py --mode job` | meeting job: time, WER, speaker accuracy on the output segments |
| `scripts/server_eval.py --mode stream` | stream endpoint: stop to text, WER |
| `scripts/diar_ref_eval.py` | diarization windows against a reference |
| `scripts/tr_eval.py` | WER with the project's normalization |

How a measurement script is built:

- The measuring work sits in small functions with ONE seam each (decoder,
  `transcribe_fn`, `post`, `sleep`, `clock` as parameters); `main()` is only
  wiring. Only then can a test check the script without a model or a recording.
- **What is not in the `dev` group is imported INSIDE the function**, not at
  module level (`requests` for `server_eval.py`, run via
  `uv run --with requests`); otherwise no test could import the script.
- **WHEN a number is read is part of WHAT is measured.** `ru_maxrss` read right
  after loading is the model alone; read after the loop it is the high-water
  mark including decode buffers. Load time and high-water mark are two lines in
  the report, never one.
- **A measurement axis that does not reach the chosen engine is rejected at the
  input** (exit code 2), never silently swallowed; a report that lies about the
  configuration it measured is the same class of error AE-1 guards against.
- **Service and measurement tool call the same seam in the SAME form**, and a
  check compares against the constant (`FW_BEAM_SIZE`), not a written-out
  number.
- **Real-time pacing computes against an absolute target time**
  (`t0 + sent_samples / sample_rate`), never a fixed `sleep` per piece:
  otherwise the compute time of each piece adds up (measured: 1.80 s instead of
  1.43 s wall time). The "end of body" mark is set by the generator right after
  its last `yield`, otherwise "stop to text" includes the whole upload.
- **The report names the measured numbers and invents no third one**: local
  (end of body to response, including the network) and `processing_seconds`
  (server) side by side, no "adjusted" number.
- How a client sends chunked (measured): `requests.post(data=<generator>)`
  sends `Transfer-Encoding: chunked`, `data=<bytes>` buffers with
  `Content-Length`; `curl -X POST -T -` sends chunked (plus
  `Expect: 100-continue`, no delay against uvicorn), `--data-binary @-`
  buffers.

Reference values and how to read them are in `asr-engine.md` and
`diarization.md`:

- WER always with the normalization from `scripts/tr_eval.py`; references are
  Word/Azure exports (cp1252 or UTF-8).
- The long meeting's reference is itself machine output and writes colloquial
  forms that Whisper normalizes to standard German; the number is good for
  comparing variants, not as an absolute error rate.
- The long meeting cannot be measured through the stream (413 from 30 minutes
  on); `server_eval.py --start/--duration` cuts an excerpt.
- **Glossary thresholds are a measurement too.** A test can check that the
  FUZZY constants WORK (GL-2), not which value is right. Right means: real
  dictations with your own names against a server with `--glossary-file`, hits
  and false hits counted from the INFO lines of `sttich.glossary`. Likewise
  timing: replacing a long meeting with ~200 entries must cost seconds, not
  minutes, and stop-to-text of a dictation must not shift measurably.
