# Candidates: the central glossary inbox

The candidate box collects proper names that clients suspect were misheard, and
turns a person's decision into a glossary entry or an archived rejection.
Implemented in `sttich/candidates.py` (pure logic without FastAPI: request
checks, JSONL storage, check against glossary and box, decisions with archive
and writing the glossary file). The endpoints are in `server-api.md`,
"Glossary maintenance"; start line, files and write permissions in
`operations.md`; the TEXT addition to the glossary file (`entry_line`,
`add_entry`, `Collision`) in `glossary.md`, "Writing the file".

Ground rules:

- ONE central box at the server all clients report to, not one per machine.
  Why: every machine can reach the server over HTTP; nobody needs SSH keys or
  tokens to report. Rejected alternatives: one box per host collected over SSH,
  a box as a file in a Git repo, maintaining the glossary only in a repo and
  distributing it.
- The SERVER checks "already in the glossary / already reported?" when a report
  comes in; duplicates count as frequency.
- The server maintains the glossary: the file behind `--glossary-file` is the
  authoritative version, and the server writes it on accept.
- Deciding (accept into the glossary, reject into the archive, both recorded in
  the archive) is ONE endpoint.
- **No auth**, like the rest of the server (`server-api.md`, "No auth"):
  whoever reaches the server may report, read and decide. The damage a wrong
  `accept` can do is limited by the collision rule (`glossary.md`) and by the
  archive, which records every decision with the line written: a mistake
  leaves a trace and can be undone by hand. Roles via tokens come when practice
  demands them.
- Storage as a file via a start switch; without the switch there are no
  candidate endpoints.

A typical client is an AI coding assistant that notices a misheard name in a
dictated prompt and reports it in the background (`tools/glossary/`); a person
reviews the box later in one go.

## Message and line

- **A message** (class `Report`) is a probably misheard proper name from a
  dictation. It has EXACTLY SEVEN fields, all strings, in this order:
  - `id`: 12 hex characters (`uuid.uuid4().hex[:12]`), assigned on intake, the
    same form as the job id.
  - `ts`: time of INTAKE on the server, ISO 8601 with second resolution in UTC
    with offset `+00:00` (`2026-11-15T09:51:02+00:00`), the same form as
    `created` in the job status. Why UTC: the reader does not know the server's
    time zone, and several hosts report into the ONE box.
  - `host`: the reporting host, as the client names it.
  - `heard`: the wrong spelling, as it stood in the dictation.
  - `guess`: the presumed correct name.
  - `sentence`: the sentence from the dictation.
  - `context`: a short summary of what the dictation was about, so a person can
    check the assignment later.

  `guess`, `sentence` and `context` may be empty (`""`); `id`, `ts`, `host` and
  `heard` are never empty. A message is never modified: there is no editing,
  only intake into the box and a decision into the archive.
- **The candidate file is JSONL:** UTF-8, one message per line, the line is
  `json.dumps(message_as_dict, ensure_ascii=False)` with the seven keys in the
  order above, followed by EXACTLY ONE `\n`. Why JSONL: appending is one
  `write`, reading is `json.loads` per line, `jq` reads it, and a person can
  read it in an editor, hence `ensure_ascii=False`. The server never writes
  `\r\n`.
- **Lines are split ONLY at `\n`, never with `str.splitlines()`.** `json.dumps`
  escapes `\n`, `\r` and every control character below U+0020, but leaves
  U+2028, U+2029 and U+0085 RAW in the string, and `str.splitlines()` splits at
  exactly those. A reader using `splitlines()` would take one valid message for
  three broken lines. That is why the module reads the file as BYTES, splits at
  `b"\n"` and decodes each line on its own.
- **Valid** is a line that decodes as UTF-8 and whose `json.loads` yields an
  object with exactly the seven keys, all string values, `id` and `heard` not
  empty. Anything else is a **broken line**. Empty lines (whitespace only,
  including the empty rest after the last `\n`) are neither valid nor broken:
  they are skipped and not counted. Why per line and not "the whole file is
  broken" as with the glossary: the glossary's entries form one version
  together; the box is written only by the server, line by line, every line is
  an independent message, and a broken line practically only comes from a
  crash in the middle of a `write` or from a hand in an editor. A broken line
  must not swallow the other messages.
- **Broken lines stay byte for byte.** No path of the module ever writes the
  file without them: appending does not touch old lines, deciding writes every
  untouched line (valid, broken or empty) back unchanged. Before appending,
  `report` checks whether the last byte of the file is `\n`; if not (half last
  line) it FIRST writes a `\n`, so every new line is complete and every old
  line stays separate. Broken lines are counted, and EXACTLY ONE warning is
  logged when that count changes since the last read of THIS file (also at
  construction if it is above zero), never per request; candidate file and
  archive count separately. A broken line has no `id` and can never be decided.

## Accept: checking the report request

- The body of `POST /v1/glossary/candidates` is UTF-8 JSON: an object with
  `host` (string) and `candidates` (list of objects, each with `heard` and
  optionally `guess`, `sentence`, `context`). `check_report(body: bytes)`
  checks the RAW bytes, not FastAPI: a body that is not JSON should give 400,
  not FastAPI's 422. It returns `(host, candidates)` or raises
  `CandidateError` with a message naming the field and the reason
  (`candidates[2].heard: empty`); the server turns it into 400 with `detail`
  `candidates: <message>`.
- **Every string is stripped at the edges** before emptiness and length are
  checked, and stored that way. Lengths count code points, not bytes.
- **BROKEN** is a request when:
  - the body is not UTF-8 or not JSON, or the JSON is not an object;
  - `host` is missing, not a string, empty after stripping, or longer than
    `MAX_CHARS["host"]`;
  - `candidates` is missing, not a list, or has more than `MAX_PER_REQUEST`
    elements;
  - an element is not an object;
  - `heard` is missing, not a string, empty after stripping, longer than
    `MAX_CHARS["heard"]`, or has an EMPTY normal form (`...`, `--`: such a word
    can never become a glossary entry);
  - `guess`, `sentence` or `context` is neither missing nor `null` nor a
    string, or longer than its `MAX_CHARS`.

  Broken means the WHOLE request is rejected: no message from it is stored,
  the file is neither touched nor created. Why whole: the client should see the
  error and retry correctly, not have half its messages in the box and half in
  its local queue.
- **Missing or `null` optional fields become `""`**, so every line carries all
  seven keys. Unknown keys are ignored. An empty list `candidates: []` is
  valid: response `[]`, nothing written, no file created.
- **Limits:** `MAX_PER_REQUEST = 1000` (candidates per report; the same number
  applies to the `ids` of a decision) and `MAX_CHARS = {"host": 64, "heard":
  200, "guess": 200, "sentence": 1000, "context": 2000, "id": 64, "entry": 1000,
  "reason": 1000}`. Why: a session reports a handful of names, a client
  catching up after an outage maybe dozens; 1000 is far for every real case but
  caps what ONE request writes to disk (at most ~3.5 MB), like the 30-minute
  limit caps a stream. Both are module attributes read on EVERY check, never
  bound as default arguments, so a test can set them.

## Accept: check against glossary and box

- `CandidateBox.report(host, candidates, glossary_entries)` takes the checked
  request and the entries of the FILE glossary (`FileGlossary.entries()` at
  call time; without a file glossary the empty list, so nothing is covered) and
  answers PER CANDIDATE, in the same order, with an object that always carries
  `heard` (stripped, as stored) and `status`:
  - **`covered`** if the file glossary already changes `heard`:
    `glossary.replace(heard, glossary_entries, log=False) != heard`. Plus
    `replaced`: the result of that `replace`, so the client sees WHICH entry
    covers it. A covered candidate is NOT stored. `log=False`, because the INFO
    lines of the logger `sttich.glossary` are the basis for counting hits and
    false hits, and a check is not a hit. Only `heard` is checked, not
    `sentence`.
  - **`reported`** otherwise, with `id` (the new message) and `count` = the
    number of OPEN messages whose `glossary.normalize(heard)` equals this
    candidate's, INCLUDING this one: counted over the file before the request
    plus those stored earlier in THIS request. Two identical candidates in one
    request get `n+1` and `n+2`. Why the normal form: `Pferdium`, `pferdium`
    and `Pferdium,` are ONE suspicion, with the equality the glossary itself
    uses. Duplicates are STORED, not deduplicated: frequency is the signal (a
    name that is misheard repeatedly certainly belongs in the glossary), and
    every message has its own sentence and context. Archived messages do not
    count.
- All reported candidates of a request are appended in ONE `write` (after the
  `\n` repair above), with the request's `host` and one `ts` from the box's
  clock (one request, one time). An `OSError` while writing (directory missing,
  no permission, disk full) propagates; the server turns it into 500. At most a
  half last line can result, which is a broken line on the next read.
- Per request with at least one candidate EXACTLY ONE INFO line at the logger
  `sttich.candidates` (number reported, number covered, host). The text is not
  a contract; that it is one line per request, and none at `sttich.glossary`,
  is.

## Deciding: accept into the glossary, reject into the archive

- The body of `POST /v1/glossary/candidates/decide` is UTF-8 JSON: an object
  with `ids` (list of strings, MAY be missing or empty), `decision` (exactly
  `accept` or `reject`), for `accept` an `entry` (ONE glossary line in the
  format of `glossary.md`, with or without `!` per spelling; ONE parser,
  `glossary.parse_param`), and optionally `reason` (string).
  `check_decision(body: bytes)` returns a `Decision` or raises
  `CandidateError` (400). **BROKEN** is:
  - not UTF-8, not JSON, not an object;
  - `ids` neither missing nor `null` nor a list, more than `MAX_PER_REQUEST`
    elements, an element not a string, empty after stripping, or longer than
    `MAX_CHARS["id"]`;
  - `decision` missing, not a string, or not exactly `accept` or `reject`
    after stripping;
  - for `accept`: an `entry` that is missing, `null`, not a string, empty after
    stripping, longer than `MAX_CHARS["entry"]`, or that `parse_param` does NOT
    turn into EXACTLY ONE entry (`GlossaryError`, zero entries like `# x`, or
    two like `a; b`);
  - for `reject`: an `entry` that is not missing, `null` or empty (an entry on
    reject is a client error, not noise), or an empty `ids` list (rejecting
    nothing is nothing);
  - `reason` neither missing nor `null` nor a string, or longer than
    `MAX_CHARS["reason"]`.

  Duplicate `ids` are reduced to their first occurrence (order kept), a missing
  or `null` `reason` becomes `""`, unknown keys are ignored. Why empty `ids` are
  allowed for `accept`: the glossary is maintained through the server only, so
  also an entry nobody ever reported.
- **What `accept` does (`CandidateBox.decide`)**, in THIS order, all under the
  one lock of the box:
  1. Read the candidate file; resolve the `ids` against the valid open
     messages: `archived` are the matched ones (file order), `unknown` those
     without an open message (request order). An unknown id is NOT an error;
     the reviewer may have clicked twice, or the message is already decided.
  2. Without `glossary_path` (the server has no `--glossary-file`): `Conflict`,
     nothing written, nothing archived (409).
  3. Read the glossary file as bytes (missing means empty text: the file is
     then created with this one line), decode as UTF-8 (not UTF-8 →
     `Conflict`, the file is broken and is not touched), then
     `glossary.add_entry(text, entry)`. A `GlossaryError` (the file is broken)
     or a `glossary.Collision` (a spelling of the entry already belongs to
     ANOTHER entry) is a `Conflict`, and NOTHING is written. Why reject a
     collision instead of warning like `merge`: at runtime a warning is all
     that is possible; here a person decides explicitly and should resolve the
     conflict (remove the variant from the other name, choose another name).
  4. If `add_entry` changed the text, replace the glossary file atomically via
     `_replace` (temp file in the same directory, `write`, `flush`, `fsync`,
     `os.replace`; permission bits of the old file kept). `FileGlossary` picks
     up the new version on the next `entries()` through the changed stamp, so
     the entry applies to the next transcript without a restart. If nothing
     changed (the entry already stands exactly like that), the file is not
     touched.
  5. If messages matched: append ONE archive line per message to the archive
     file (one `write`, after the same `\n` repair), THEN replace the candidate
     file via `_replace` with the remaining lines (valid, broken and empty, byte
     for byte in the old order; a last line without `\n` stays without). Without
     matches neither box nor archive is touched or created.

  Return value: `{"decision": "accept", "archived": [...], "unknown": [...],
  "line": <the glossary line as it now stands in the file>, "written": <bool,
  whether the glossary file changed>}`.
- **Guard on accept** (`sttich/guard.py`, passed in by `main()` as `guard=`):
  between step 3 and 4 every NEW, UNMARKED spelling of the entry is checked
  against all spellings of OTHER names and against the 10,000 most frequent
  German words (`sttich/words_de.txt`). If it matches one of them, exactly or
  fuzzily and regardless of the ranking, that is a `Conflict` naming the word;
  nothing is written. There is no override switch; the deliberate way through is
  `!` (literal only) on that spelling. Spellings already in the glossary are not
  judged again. Limit: word groups (`Cloud oder`) are not in the list; they show
  up in the replacements. Measured on a real glossary of 254 spellings: 19
  match a word, 3 another name, almost all rightly.
- **What `reject` does:** step 1, then step 5; without matches nothing.
  Return value as above with `"decision": "reject"`, `"line": null`,
  `"written": false`.
- **Why this order** ("a crash loses nothing; a message at most twice, never
  gone"): the glossary is the work, the archive the bookkeeping about it. If the
  process dies AFTER writing the glossary and BEFORE the archive, the entry is
  in the glossary and the messages stay open; the next report of the same
  spelling answers `covered`, and a second `accept` finds the entry (`written`
  false) and only archives. If it dies AFTER appending to the archive and
  BEFORE replacing the box, the message is open AND archived: duplicated,
  visible, to be cleaned up by hand. The other way round (archive first) a crash
  would mean the archive claims an `accept` for an entry the glossary never got:
  the decision would be silently lost.
- **Atomicity:** `os.replace` instead of overwriting in place, for BOTH
  replaced files: a crash in the middle of overwriting would leave half a file.
  For the glossary file `FileGlossary` would keep the last good version in
  memory, but only until the next restart. Consequence for operations
  (`operations.md`): the service user needs write access to the DIRECTORIES of
  both files, not just the files.
- **The archive line** has EXACTLY ELEVEN keys in this order: the seven of the
  message (`FIELDS`), then `decision` (`accept` | `reject`), `decided_at` (time
  of the decision, box clock, same form as `ts`), `reason` (`""` if none),
  `entry` (for `accept` the glossary line written, i.e. `line` of the return
  value; for `reject` `""`). All values strings; `ensure_ascii=False`, exactly
  one `\n`. Why the decision IN the line: the archive should show what was
  rejected and why, and what an `accept` really wrote. An `accept` with empty
  `ids` writes the glossary and NO archive line; the INFO log line names the
  line written.
- **Valid** is an archive line that decodes as UTF-8 and whose `json.loads` is
  an object with exactly the eleven keys and string values, `id` and `heard`
  not empty, `decision` one of the two. Anything else is broken (counted,
  warned on change, left in place) or empty (skipped).
  `CandidateBox.archive()` returns the valid archive lines in file order as
  dicts (the response of `GET /v1/glossary/candidates/archive`); a missing
  archive file means an empty list without a warning.
- Per decision EXACTLY ONE INFO line at the logger `sttich.candidates`
  (decision, number archived, number unknown, line written or not). The text is
  not a contract.

## The box: reading, concurrency, files

- `CandidateBox.pending()` returns the valid messages of the candidate file in
  file order (intake order). There is NO cache and no stamp comparison: every
  call reads the file. Why different from `FileGlossary`: there reading should
  stay cheap for every dictation; here only someone looking at the box reads,
  the file has hundreds of lines, and an in-memory copy would be a second truth
  that is wrong after a crash. The file IS the state. If it is missing, the box
  is empty, without error or warning: "nothing reported yet" is the normal state
  after the first start; the file comes into being with the first report.
- **The archive file lies next to the candidate file:
  `<stem>.archive<suffix>`** (`archive_path(path)` =
  `path.with_name(path.stem + ".archive" + path.suffix)`; `candidates.jsonl` →
  `candidates.archive.jsonl`). No second start switch: one path, two files.
- **Concurrency:** `pending`, `archive`, `report` and `decide` are called from
  several threads (thread pool of the endpoints). All four run completely under
  ONE `threading.Lock` per `CandidateBox`, and that lock also covers reading and
  replacing the GLOSSARY file in `decide`. Reading, checking, writing and
  replacing are one piece per call; concurrent calls run one after another (in
  some order), and afterwards every message stands exactly once, in the
  candidate file or in the archive. `FileGlossary` keeps reading the glossary
  file under its own lock; because the box replaces it atomically, it always
  sees a whole version. A second PROCESS on the same files is not supported:
  ONE server with ONE box. Whoever edits one of the three files by hand while
  the service runs can collide with a replacement; don't.
- **Nothing here goes through the GPU queue**, and nothing reads the engine
  (`server-api.md`, SA-4).
- **The three file accesses of the module are seams**, like `glossary._stat` /
  `glossary._read_text`: `_read(path) -> bytes` (the whole content;
  `FileNotFoundError` propagates and means "empty" to the caller),
  `_append(path, data: bytes)` (one `open(path, "ab")` and one `write`),
  `_replace(path, data: bytes)` (temp file in the same directory via
  `tempfile.mkstemp`, `write`, `flush`, `os.fsync`, set permission bits,
  `os.replace`). No other code of the module opens a file. Why: a test can count
  reads and writes, inject a failure into exactly one step (e.g. `_replace`
  raises after the archive append) and check the order of a decision without
  stressing the disk.
- **Permission bits on replace:** `mkstemp` creates the temp file with `0600`.
  `_replace` sets the temp file's permission bits to those of the replaced file
  (`stat.S_IMODE`) before `os.replace`, and to `0o644` if the file did not
  exist yet. Why: after the first `accept` the glossary file belongs to the
  service user; without this it would be `0600`, and nobody else could read it
  for a backup. The owner necessarily changes to the service user on replace.

## Replacements

With a box, the server records every replacement of a dictation or meeting in
`<stem>.replacements<suffix>` next to the candidates file, one JSON line with
exactly `ts`, `heard`, `name`, `distance`. Only the pair, never the text around
it. Why: after the glossary ran, nobody sees what the recognizer heard, so a
false replacement looks like a recognition error. The file has its own lock, and
a write error costs the line (WARNING), never the dictation.
`replacements(entries)` (`GET /v1/glossary/replacements`) groups by pair: `heard`,
`name`, `count`, `distance`, `last`, and `current` (does today's glossary still
do this?), most frequent first; broken lines are skipped.

## Interface of `sttich/candidates.py`

The module imports from `sttich` ONLY `glossary` and otherwise nothing beyond
the standard library (no FastAPI, no numpy); cheap to import. There is no
function for headers, tokens or roles.

- `MAX_PER_REQUEST: int = 1000`, `MAX_CHARS: dict[str, int]` (above).
- `LOGGER = "sttich.candidates"`.
- `FIELDS = ("id", "ts", "host", "heard", "guess", "sentence", "context")`: the
  key order of every candidate line.
- `DECISION_FIELDS = ("decision", "decided_at", "reason", "entry")`: an archive
  line has the keys `FIELDS + DECISION_FIELDS`.
- `DECISIONS = ("accept", "reject")`.
- `class CandidateError(ValueError)`: broken request; the message names the
  field (with index for a candidate or an id) and the reason. Server: 400,
  `candidates: <message>`.
- `class Conflict(Exception)`: a valid decision the STATE does not allow (no
  `glossary_path`, glossary file broken or not UTF-8, collision). Server: 409,
  `candidates: <message>`; nothing is written.
- `@dataclass(frozen=True) class Candidate`: `heard`, `guess`, `sentence`,
  `context`, a checked, stripped candidate from the request.
- `@dataclass(frozen=True) class Report`: the seven `FIELDS`, all `str`;
  `dataclasses.asdict` is the JSON form of the line and of the response of
  `GET /v1/glossary/candidates`.
- `@dataclass(frozen=True) class Decision`: `ids: tuple[str, ...]` (stripped,
  deduplicated), `decision: str`, `entry: glossary.Entry | None` (the ONE
  parsed entry for `accept`, otherwise `None`), `reason: str`.
- `check_report(body: bytes) -> tuple[str, list[Candidate]]` and
  `check_decision(body: bytes) -> Decision`: the checks above, without file
  access, both raise `CandidateError`.
- `archive_path(path) -> pathlib.Path`.
- `class CandidateBox`: `__init__(self, path, *, glossary_path=None,
  clock=time.time)` (`clock` only for `ts` and `decided_at`, so a test can set
  the time; ids have no seam, a test reads them from the response), `path`,
  `glossary_path`, `pending()`, `archive()`, `report(host, candidates,
  glossary_entries) -> list[dict]`, `decide(d) -> dict` (raises `Conflict`,
  lets `OSError` of the seams through). Construction reads the candidate file
  once (so the warning about broken lines comes at start) and does not fail if
  it is missing; it does not read the archive or the glossary file.

## Invariants

Every reference implementation in the tests is written from this document and
never imported from `sttich.candidates`. `glossary.replace`, `normalize`,
`parse_param`, `add_entry` and `entry_line` are allowed as oracles in KA-2,
KA-3 and KA-4, because the contract there is "the same function"
(`testing.md`); their correctness is carried by GL-1 to GL-17.

| ID | Statement |
|---|---|
| KA-1 | For every message with arbitrary Unicode text (including `\n`, `\r`, control characters, U+2028, U+2029, U+0085, `"`, `\`, emoji, empty optional fields) the written line is EXACTLY ONE line (valid UTF-8, no U+000A inside, one `\n` at the end) whose `json.loads` has exactly the seven keys in `FIELDS` order; `pending()` over such a file returns the same messages field by field in the same order. |
| KA-2 | `report` returns exactly n results in request order: `covered` with `replaced` iff `glossary.replace(heard, E, log=False) != heard` (not stored); otherwise `reported` with a new 12-hex id unique among open and archived messages and `count` as defined above. |
| KA-3 | `check_report` accepts exactly the requests described in "Accept: checking the report request" (stripped, missing/null → `""`, unknown keys ignored, order kept), and `check_decision` exactly the decisions described above; everything else raises `CandidateError`. |
| KA-4 | For every box state, glossary file state and checked decision: `accept` without glossary path, with a broken or non-UTF-8 glossary file, or on a collision raises `Conflict` and touches none of the three files; otherwise the glossary file is exactly `add_entry(old text, entry).text` (replaced only if changed), the archive gains one line per matched message, and the box keeps every other line byte for byte. |
| KA-5 | For concurrent calls of `report`, `pending`, `archive` and `decide` from several threads on ONE box: every reported id stands exactly once in box or archive, every line of all three files is valid, the glossary file is the result of the accepted entries in some serial order, and every call's result is that of some serial execution. |
| KA-6 | For every content of candidate and archive file (missing, empty, valid, every kind of broken line, empty lines, last line without `\n`): construction does not raise and reads the candidate file at most once; `pending()` and `archive()` return exactly the valid lines in file order; broken lines are never lost by any write path; exactly one warning per change of the broken-line count. |
| KA-8 | `_replace` creates its temp file in the directory of the target path and nowhere else (not in `tempfile.gettempdir()`), and `os.replace` gets a source in that directory. |
| KA-9 | If any step inside `_replace` raises, exactly that exception leaves `_replace`, the target file is unchanged byte for byte and in its permission bits (a missing one stays missing), and no temp file is left in the target directory. Through the server that is a 500 with `candidates: <message>`. |

KA-7 is unused (it belonged to a withdrawn design with roles via tokens).
| KA-9 | With `guard.check`, `accept` of an entry with a new unmarked spelling that matches another name's spelling or a common word raises `Conflict` and touches no file; marked and already present spellings never do. |
| KA-10 | `record` appends one line per call and never raises on an `OSError`; `replacements` returns every valid pair once with its count, last time and whether `glossary.replace` still yields it. |
