# Glossary

A post-processing step that corrects misheard proper names in the FINISHED
text. Implemented in `sttich/glossary.py` (pure logic; imports nothing from
`sttich` and nothing beyond the standard library) and in the one replacement
point per speaker turn in `output.build_markdown`. What the server does with it
(start switch, query parameter, replacement points) is in `server-api.md`,
"Glossary"; the start line in `operations.md`; how the server writes the file in
`candidates.md`.

Ground rules:

- Post-processing on the finished text, independent of the engine, the same for
  dictation, stream, meeting and CLI.
- A server file plus a query parameter that always ADDS to the file (no
  override, no form field, no header).
- Fuzzy matching by Levenshtein distance without a new dependency (no
  phonetics; Kölner Phonetik was rejected because it maps very different short
  words to the same code).
- Replacement on the whole dictation text and per speaker turn, never per
  segment only (pauses and block cuts split names).
- A missing or broken file never prevents the server from starting.
- Not built: hotwords for faster-whisper (measure without them first), a web UI.

## Entry and format

- **An entry** is a correct spelling (`name`), zero to n variants, a source
  (`request` | `file`) and the number of its line or position in the source
  (from 1). Format in file and parameter is THE SAME:
  `Correct = Variant1, Variant2`. Split at the FIRST `=`, the right side at `,`;
  whitespace around `=`, around `,` and at the edges is dropped. Variants are
  optional: `Photosphäre` alone is a valid entry. Why one format: one person
  maintains both, and the left sides can later serve directly as `hotwords` for
  faster-whisper.
- **Marker `!`:** a `!` as the FIRST character of the left side or of a variant
  (after edge whitespace is dropped) marks EXACTLY THIS spelling as "literal
  only" (see "Wording" below). The spelling's text is the rest without the `!`,
  again without edge whitespace: `! Home-Server` is `!Home-Server`. Only this one
  `!` is syntax; any other `!` (a second one, one in the middle or at the end,
  `Vel!to`, `Velto!`) is text. The marker applies per spelling, never per entry:
  `!homeserver = Homeserfer, !Home-Server` has a marked name, an unmarked and a
  marked variant. The `name` of an entry is the text WITHOUT `!`: it is what
  gets written into the text. Why per spelling: with the entry above,
  `Homeserfer` and `Homeserwer` should still be found fuzzily, while
  `Home Server` and `Home-Servern` should stay as they are; that only works if
  every spelling decides for itself.
- **File:** UTF-8, one line per entry; empty lines and lines whose first
  non-whitespace character is `#` are skipped. No comments AFTER an entry: a `#`
  there belongs to the variant.
- **Parameter** (`glossary`): the same grammar per entry, `;` separates entries;
  empty entries (`;;`, a trailing `;`) and entries starting with `#` are skipped
  like empty lines. Why `;`: `,` already separates variants, and a line break in
  a query is too much to ask of clients.
- **BROKEN** is an input in which an entry has an empty `name` (also whitespace
  only: `= a`), an empty variant (`a = ,b`, `a = b,`), a `name` with an empty
  normal form (`--- = x`), or a spelling that is empty after the `!` (`!`,
  `= !`, `a = b, !`); and a file that is not readable as UTF-8. Broken means the
  WHOLE input is rejected and no entry from it applies. Why the whole input: in
  the service the last good version stays in place (below), and a half-read file
  would silently be a third version nobody wrote; for the parameter the client
  should see the error (400), not get half a glossary.
- An empty input (only empty lines and comments; the parameter `""`) is valid
  and empty. Everything that is not broken is valid; no character is forbidden
  (a second `=` belongs to the variant). A marked spelling whose wording starts
  or ends with punctuation (`!Velto.`) is valid and never matches.

## Merging request and file

- The entries of both sources become ONE list (request first, then file, each
  in line order). Two entries with the same normal form of `name` (also within
  ONE source) are ONE entry: the variants are united (deduplicated by normal
  form; request before file, earlier line first); spelling of `name`, source and
  line come from the REQUEST if the name is there, otherwise from the file
  (within one source: from the earlier line). The parameter always ADDS to the
  file; there is no switch to override it.
- If the same normal form appears as a variant under two different names, or a
  variant equals the `name` of ANOTHER entry, both stay and merging logs ONE
  warning per pair; the ranking then decides on the text. A variant equal to its
  own `name` is dropped silently.
- **Merging with markers (union with marking).** Principles: a marker is never lost silently, and
  marked spellings are deduplicated by their wording, not by their normal form.
  Groups stay as above (by `normalize(name)`; the name's marker plays no role).
  Within a group:
  1. The **pool** is all spellings of all entries of the group in that order
     (per entry first the `name`, then its variants), each as (text, marked).
  2. **Collapse by wording:** spellings with the same `wording` are ONE spelling,
     with text and position of the FIRST occurrence, marked if ANY occurrence is
     marked.
  3. The merged entry's `name` is the first spelling of the pool (text, source
     and line from the first entry as before), with the marker from step 2.
  4. The variants are the remaining spellings from step 2 in pool order. An
     UNMARKED one is dropped if the `name` is unmarked and has the same normal
     form, or an EARLIER kept unmarked variant has the same normal form. A
     MARKED spelling is never dropped for its normal form, and an unmarked one
     is never dropped because of a marked one with the same normal form but
     different wording: `homeserver` and `!Home-Server` are TWO anchors.
  5. Consequences: every marked spelling of the input is marked in the result;
     without a single marker the result is byte for byte that of the unmarked
     rules.

  Examples (checked against the code):

  | Request | File | Result |
  |---|---|---|
  | `!homeserver` | `homeserver = Homeserfer` | `!homeserver = Homeserfer` |
  | `homeserver` | `!Home-Server = Homeserfer` | `homeserver = !Home-Server, Homeserfer` |
  | `!Home-Server` | `homeserver = Homeserfer` | `!Home-Server = homeserver, Homeserfer` |
  | — | `Velto = Welto, !velto` | `!Velto = Welto` |

- The merge warning still compares only the NORMAL FORM, marked spellings
  included: ONE warning per pair of entries sharing a normal form. Price,
  accepted: two marked spellings with the same normal form but different
  wording under two names (`!Home-Server`, `!Home Server`) warn although no
  window matches both. The warning is a hint, not behaviour.

## Normal form, words, windows, matches

- **Normal form** `normalize(s)`: `s.lower()`, then every character removed
  whose Unicode category starts with `P` (punctuation, including the hyphen) or
  `Z` (separator), or for which `str.isspace()` holds. Letters, digits and
  umlauts stay; NO ß→ss or umlaut transliteration (that is the job of the
  Levenshtein distance). `Acme Digital`, `Acme-Digital`, `acme digital` →
  `acmedigital`.
- **Words of the text:** the text is split at `str.isspace()` into pieces and
  every piece at the ASCII hyphen `-` (U+002D) into parts; every non-empty part
  is a word with its position (start, end) in the ORIGINAL text. Punctuation
  sticks to the word and only disappears in the normal form. Hyphen parts count
  as words, so `Velto-Server` also matches `Welto-Server` via the part, and the
  entry `Acme Digital` matches the text `Acme-Digital`.
- **Anchors** of an entry are `name` and every variant, each in normal form.
  `n` of an entry is the largest word count among its anchors (marked spellings
  included).
- **Windows:** for every entry every sequence of `1` to `n+1` consecutive words.
  A window's normal form is `normalize` over the original text from the start of
  its first to the end of its last word. Why up to `n+1`: engines split names
  (`Photo sphäre`); one part more catches that, more would lay windows over
  unrelated words.
- **Exact** match: the window's normal form equals an unmarked anchor's.
  **Fuzzy** match, for an unmarked anchor, when all of these hold (`len` of the
  normal forms):
  - `len(anchor) >= FUZZY_MIN_CHARS`,
  - the window has AT MOST as many words as the anchor,
  - `abs(len(window) - len(anchor)) <= FUZZY_MAX_LENGTH_DIFF`,
  - `levenshtein(window, anchor) <= len(anchor) // FUZZY_DISTANCE_DIVISOR`.

  An anchor with a shorter normal form matches ONLY exactly; otherwise a short
  name would hit common words. The **distance** of a candidate is the minimum
  over all anchors, 0 for an exact match; "fuzzy" means distance > 0.
- **Wording** `wording(s)`: `" ".join(s.lower().split())`, i.e. lowercase, every
  run of whitespace replaced by exactly one space, no edge whitespace.
  Punctuation, hyphens, digits and umlauts stay. `Home-Server`, `HOME-SERVER` →
  `home-server`; `home server` ≠ `home-server` ≠ `homeserver`.
- **Literal (verbatim)** match of a MARKED spelling: `wording(core) == wording(spelling)`,
  where `core` is the window's span without leading and trailing characters of
  categories P and Z and whitespace (see "Ranking, locking, replacement"). NEVER
  fuzzy and NEVER via the normal form; the three FUZZY constants have no effect
  on marked spellings. A literal match IS an exact match: distance 0, logged as
  `(exact, d=0)`, and in the ranking its anchor length is the length of the
  NORMAL FORM of the matched spelling, so the ranking stays ONE order over all
  spellings. Marked and unmarked spellings in the same entry complement each
  other.

  Example `!homeserver = Homeserfer, !Home-Server` (checked against the code):
  `Homeserfer` → `homeserver` (exact via the variant), `Homeserwer` →
  `homeserver` (fuzzy via `Homeserfer`, d=1), `Home-Server` and `Homeserver` →
  `homeserver` (literal), `Home Server` and `Home-Servern` stay. The same entry
  WITHOUT `!` (`homeserver = Homeserfer`) turns `Home Server`, `Home-Server`,
  `Home - Server` and `(Home-Server),` all into `homeserver` (normal form).
  Limit: `Home-Server` is also a common noun; the hyphen does not separate the
  proper name from it.
- **The literal check computes the core of EVERY window**, including a window of
  pure punctuation. A word like `–`, `...` or `!?` has an EMPTY core
  (`start == end`), and at the end of the text `end == len(text)`. Dictations
  often end exactly like that. The core must stay cleanly empty there without
  reading past the span (GL-14).
- **Tuning values** (the starting values, confirmed on real dictations): `FUZZY_MIN_CHARS = 6`, `FUZZY_DISTANCE_DIVISOR = 4`,
  `FUZZY_MAX_LENGTH_DIFF = 1`: fuzzy from 6 characters of normal form, distance
  at most `len // 4` (6–7 characters: 1; 8–11: 2; 12–15: 3; …). Module
  constants in `sttich/glossary.py`, read as module attributes on EVERY match,
  never bound as default arguments, so a test can set them.
- **What these values really find** (measured on the code):
  - `Fotosfähre` against the entry `Photosphäre` does NOT match:
    `levenshtein("fotosfähre", "photosphäre") == 5`, allowed is
    `len("photosphäre") // 4 == 2`. `Photosfäre` matches (distance 2 = allowed
    2), the edge case.
  - `Photo sphäre` (the engine split the name) matches EXACTLY via the `n+1`
    window. The window rule carries split names; fuzzy matching only carries
    errors in SINGLE characters.
  - A five-letter name like `Velto` never matches fuzzily (below
    `FUZZY_MIN_CHARS`). For short names only the variant list works
    (`Velto = Welto, Feltow`).
- **Numbers at calibration** (25 proper names, a few sessions of
  dictated messages):
  - With variants entered, EVERY observed error matched EXACTLY. Most errors are
    so far from the name that no fuzzy match reaches them. The variant list
    carries the glossary; fuzzy matching is a bonus.
  - Under the first rule (divisor 4, without the word-count and length-diff
    conditions) 8 of 31 replacements were false hits, e.g. the common word
    `Server` turned into a host name like `myserver` (distance 2 through two
    INSERTED characters). With divisor 3 there were more false hits, not fewer.
  - With both conditions and divisor 4: 0 false hits.
  - Not the job of a glossary: misrecognized COMMON words. Names close to a
    common word are a risk in the glossary; whether they belong there is a
    content decision.
  - Price of the word-count rule, accepted: a name that is split AND misspelled
    (`Photo sfäre`) no longer matches fuzzily; split and spelled right it still
    matches exactly.
- **Levenshtein** is the classic edit distance (insert, delete, substitute each
  1) in its own implementation (~15 lines). Before computing it comes the
  LENGTH FILTER: if `abs(len(window) - len(anchor))` exceeds the allowed
  distance or `FUZZY_MAX_LENGTH_DIFF`, it is no match and Levenshtein does not
  run. Why this matters: a 2-hour meeting has ~19,000 words; with 200 entries
  and three window widths that is ~11 million pairs, minutes in pure Python.
  With the filter it stays in the seconds range, and the stop-to-text time of a
  dictation must not shift measurably.
- **Limit, deliberate:** matching does NOT look inside words. `Weltoserver`
  without its own entry is not found; `Welto-Server` via the hyphen part is.
  Compounds get their own entry (`Velto-Server`).

## Ranking, locking, replacement

- **Exact beats fuzzy on the same window, BEFORE the ranking:** if any entry
  matches a window exactly (or literally), all fuzzy candidates of exactly this
  window are dropped. Why: length comes first below, so the variant
  `BAi-Server` (9) of one name swallowed the correctly heard `AI-Server` (8) of
  another. Between DIFFERENT, overlapping windows the length still decides.
- All remaining candidates (window × entry, exact or fuzzy) are sorted by:
  1. longer normal form of the MATCHED anchor first,
  2. exact before fuzzy,
  3. smaller distance,
  4. source `request` before `file`,
  5. earlier line in the source,
  6. earlier position in the text (word index of the window start),
  7. shorter window (fewer words).

  A literal match is an exact candidate with distance 0 and the normal-form
  length of its spelling in (1). "Length of what MATCHED" is what lets
  `Velto-Server` beat the entry `Velto` in the text `Velto-Server`, and lets an
  entry with a short name and a long variant win through the variant.
- Criterion (2) is provably redundant: it is a monotone function of (3)
  directly after it. It stays because it makes the intent readable; mutants that
  turn it into a constant survive by necessity and need no test.
- (6) and (7) make the order unique only if `(source, line)` identifies an
  entry. `replace` accepts any `Sequence[Entry]`; with two entries sharing
  `(source, line)` the stable sort decides (GL-10).
- In this order every candidate whose words are all still free is ACCEPTED, and
  its words are LOCKED; a candidate touching a locked word is skipped. `Velto`
  no longer reaches into a replaced `Velto-Server`, and no word is replaced
  twice. There is no second pass over the replaced text.
- What gets replaced is the **core** of an accepted span: the span runs in the
  original text from the start of the first to the end of the last word of the
  window; the core is the span without leading and trailing characters of
  categories `P`, `Z` and whitespace. The core is replaced by `name`, the
  spelling from the list, unchanged, also at the start of a sentence. What stood
  BETWEEN the words of the core goes with it (`(Acme-Digital),` →
  `(Acme Digital),` for `name` = `Acme Digital`). Everything outside the cores
  stays byte for byte. If the core already is `name`, nothing changes and
  nothing is logged; the words are locked anyway.
- **The message of a `GlossaryError` reaches the user verbatim:** the server
  returns `detail=f"glossary: {exc}"` (400), the CLI prints it on stderr. It
  names the entry or line and the reason. This is intent, not a tested
  contract: message texts are excluded from mutation testing.
- **Log:** logger `sttich.glossary`. Per actual replacement exactly one INFO
  line in the format `<core> → <name> (exact|fuzzy, d=<distance>)`, e.g.
  `Photosfäre → Photosphäre (fuzzy, d=2)`; WARNING for the merge warning and
  for a missing or broken file. Hits and false hits are counted from exactly
  these lines, so the format is part of the contract and pinned by tests. With
  `log=False` `replace` writes no line (used for segment lists and for checks).
- **Without entries `replace` is the identity:** output byte for byte equal to
  the input, no log line. The same when no window matches.

## The file in the service

- `FileGlossary(path)` reads the file once at CONSTRUCTION (so the warning
  comes at start) and afterwards on every `entries()` only after an `os.stat`:
  only if `st_mtime_ns` or `st_size` changed is it re-read and parsed. No
  watcher, no own thread, no reading at submission. State: the last good
  version (initially empty), the stamp, and whether the file was last good,
  missing or broken.
- If the file is missing or broken at construction: warning, entries empty (no
  replacement from the file; the parameter still works). If it breaks or
  disappears LATER: warning, the last good version stays. If it becomes good
  again: re-read. EXACTLY ONE warning per state change, not per request.
  Replacing a broken file with different broken content is no state change and
  gives no second warning (GL-15).
- `entries()` is called from several threads (thread pool of the `sync`
  endpoints, `run_in_threadpool` of the stream, job pool): checking, reloading
  and switching happen under ONE lock, and a caller never gets a half-read
  list. No caller modifies the returned list.
- The file is read only AT REPLACEMENT (dictation: in the response after
  decoding; stream: after `finish()`; meeting: at the end of the job before
  `build_markdown`), never at submission. A change during a running meeting
  therefore affects that meeting. Why: no watcher needed, and a two-hour meeting
  picks up maintenance that happened meanwhile.
- **Two more readers and one writer.** `GET /v1/glossary` returns `entries()`
  at call time, i.e. the version the server applies NOW (the last good one for
  a broken or missing file). Reporting glossary candidates checks `heard` with
  `replace(heard, entries(), log=False)` (`candidates.md`). Both go through the
  same stamp path. The writer is `CandidateBox.decide` (accept): it reads the
  file's TEXT itself (not via `FileGlossary`), calls `add_entry` (below) and
  replaces the file ATOMICALLY (`os.replace`, under the box's lock).
  `FileGlossary` needs no change for that: the new stamp triggers a re-read on
  the next `entries()`, so the entry applies to the next transcript without a
  restart. Because the file is replaced and not overwritten, `FileGlossary`
  always sees a whole version, old or new.

## Writing the file

The server maintains the glossary: the file behind `--glossary-file` is the
authoritative version, and the server writes it itself when a candidate is
accepted. The TEXT addition lives here in `sttich/glossary.py` as a pure
function over strings (this module knows the grammar; a second place rendering
it would be a second home of the format). FILE writing (bytes, temp file,
`os.replace`, permissions, lock) lives in `sttich/candidates.py`, because it
runs there together with box and archive under ONE lock.

- **The entry comes in this grammar:** ONE line `Correct = Variant1, Variant2`,
  with or without `!` per spelling, parsed with `parse_param` (`candidates.md`
  requires EXACTLY ONE entry from it). Why text and not a JSON object: the same
  form people write in the file and the parameter, one parser, no second error
  class.
- **`entry_line(entry) -> str`** renders an `Entry` as a line: `!` before the
  name if `literal[0]`, the name, then (only with variants) ` = ` and the
  variants joined by `, `, each with `!` if marked. No edge whitespace, no line
  break, no comment. Round trip: `parse_param(entry_line(e))` is `[e]` except
  for `source` and `line` (GL-16).
- **`add_entry(text, new) -> Addition`** takes the WHOLE text of the file and
  the parsed entry `new` and returns `Addition(text, line, number, changed)`:
  the new text, the line as it now stands in it, its line number (from 1, like
  `Entry.line`) and whether the text changed. Steps, in this order:
  1. `old = parse_file(text)`. If the text is BROKEN (`GlossaryError`), the
     error propagates: a version the service itself does not read is no basis
     for writing.
  2. `E` is the FIRST entry in `old` with `normalize(E.name) ==
     normalize(new.name)`, if any.
  3. **Collision:** the NEW normal forms are those of `(new.name,
     *new.variants)` minus those of `(E.name, *E.variants)` (without `E`: all).
     If one of them shares its normal form with a spelling of any OTHER entry
     `O`, `add_entry` raises `Collision` (a `GlossaryError` naming the spelling,
     `O.name` and `O.line`) and NOTHING changes. This is the criterion of the
     merge warning, as a rejection: at runtime a warning is all that is
     possible; here a person decides explicitly and should resolve the conflict
     instead of leaving the file a duel that the ranking decides. Existing
     collisions between other entries do not block; only what `new` brings in.
  4. **Merge:** `R` is the ONE entry from `merge([], [E, new'])` with `new'` =
     `new` as source `file` and line `E.line + 1` (without `E`:
     `merge([], [new'])`, line 1). So `E` comes FIRST in the pool: the file's
     `name` stays (text, case, position), a marker of `new.name` passes to it by
     OR, `new.name` in different wording becomes a variant. Checked against the
     code: `E` = `homeserver = Homeserfer`, `new` = `!Home-Server = Homeserwer`
     → `homeserver = Homeserfer, !Home-Server, Homeserwer`; `E` = `Parakeet`,
     `new` = `parakeet = Parakit, Parakeet` → `Parakeet = Parakit`. Why via
     `merge`: there is ONE merge, GL-5 pins it, and after writing the file should
     contain exactly what the service would have built from file and request
     anyway.
  5. **With `E`:** if `R == E` (nothing new), the text stays byte for byte,
     `changed` is `False`, `number` is `E.line`. Otherwise EXACTLY line
     `E.line` (counting empty and comment lines) is replaced by
     `entry_line(R)`; a trailing `\r` of the old line stays; every other line
     stays byte for byte.
  6. **Without `E`:** `entry_line(R)` is appended as the new LAST line; if the
     text is not empty and lacks a final `\n`, one comes first. An empty text
     becomes exactly `entry_line(R) + "\n"`. Why at the end and not in a group:
     a glossary file may group entries under `#` headings, but the server does
     not know the groups and should not guess; people move lines by hand with
     the service stopped.

  Promises (GL-17): every line except `number` is byte for byte the old one; a
  second `add_entry` with the same `new` changes nothing (idempotent).
- **What `add_entry` does NOT do:** delete a line, rename a name, remove a
  variant, touch comments or empty lines, recognize groups, open a file. There
  is no endpoint for any of that; edit the file by hand with the service
  stopped.

## Interface of `sttich/glossary.py`

- `FUZZY_MIN_CHARS`, `FUZZY_DISTANCE_DIVISOR`, `FUZZY_MAX_LENGTH_DIFF` (above).
- `class GlossaryError(ValueError)`: broken input. The server turns it into
  400, the CLI into exit code 1; both show the message.
- `@dataclass(frozen=True) class Entry`: `name: str`, `variants: tuple[str,
  ...]`, `source: str` (`"request"` | `"file"`), `line: int` (from 1),
  `literal: tuple[bool, ...]` (the marker per spelling in the order
  `(name, *variants)`, exactly `1 + len(variants)` items). Five fields, no
  defaults, always built with keywords; only `parse_*` and `merge` build one.
  Why a parallel tuple and not a type per spelling: `name: str` stays what is
  written into the text, and existing callers stay untouched.
- `parse_file(text) -> list[Entry]` (source `file`) and
  `parse_param(text) -> list[Entry]` (source `request`); both raise
  `GlossaryError`.
- `merge(request, file) -> list[Entry]`: the merge above; logs the warnings.
- `normalize(s)`, `wording(s)`, `levenshtein(a, b)`.
- `replace(text, entries, *, log=True) -> str`: the replacement in ONE text (a
  whole dictation, a speaker turn, a segment).
- `class FileGlossary`: `__init__(self, path)`, `entries(self)`, `path`.
- `entry_line(entry) -> str`, `@dataclass(frozen=True) class Addition`
  (`text`, `line`, `number`, `changed`), `add_entry(text, new) -> Addition`,
  `class Collision(GlossaryError)`.
- `output.build_markdown(segments, meta, glossary=None)`: per speaker turn
  (AFTER `_group_turns`, BEFORE formatting the line) `replace(text, glossary)`;
  `None` or empty: byte for byte unchanged. Server and CLI both call EXACTLY
  this point; nobody replaces per segment before grouping. Why in `output.py`:
  the turns only come into being there.

## CLI

- `sttich` has `--glossary-file PATH` and `--glossary TEXT` (format as above,
  `;`-separated); both optional, both together allowed, merged via `merge` like
  in the server. The file is read ONCE with `parse_file` (no `FileGlossary`, no
  mtime: a run is a run).
- A broken `--glossary`, a missing or broken `--glossary-file` end with a
  message on stderr and exit code 1 BEFORE any audio is decoded. Why different
  from the service: the service must not die from its file because nobody sits
  next to it; in front of a CLI run somebody does, nothing is lost yet, and a
  silently ignored glossary would be a miss they never see.
- Replacement goes through `output.build_markdown(merged, meta,
  glossary=entries)`, the same point as the server. The CLI configures logging
  to stderr (INFO) so the replacement lines are visible without disturbing
  stdout.

## Invariants

Every reference implementation in the tests is written from THIS document and
never imported from `sttich` (an oracle that is the production function is
blind to every bug in it). For `add_entry` the functions `parse_file`,
`parse_param`, `merge`, `normalize` and `replace` are allowed as oracles,
because its contract is defined through them.

| ID | Statement |
|---|---|
| GL-1 | If no window matches an anchor (in particular for the empty list), `replace` returns the input byte for byte and logs nothing; `build_markdown(..., glossary=entries)` equals `build_markdown(...)`, also with `None` and `[]`. |
| GL-2 | A window of 1 to n+1 words matches EXACTLY iff its normal form equals an unmarked anchor's, and FUZZILY iff the four conditions of "Normal form, words, windows, matches" hold; an anchor shorter than `FUZZY_MIN_CHARS` never matches fuzzily; `normalize` is idempotent and returns only lowercase without P/Z characters or whitespace. |
| GL-3 | The set of replaced spans is exactly the result of the ranking (no fuzzy candidate on a window another one matches exactly, seven criteria, accept-if-free, then lock); no two replaced spans overlap; with everything else equal the request entry wins over the file entry. |
| GL-4 | The output of `replace` is the input with EXACTLY the cores of the accepted spans replaced by `name`; every byte outside the cores is unchanged; one INFO line per changed core in the pinned format, none with `log=False`. |
| GL-5 | For every entry list, `parse_file` of its file form (empty lines, comments, arbitrary whitespace, `!` with or without whitespace after it) and `parse_param` of its parameter form return exactly that list; a `!` after the first character is text; every broken input raises `GlossaryError` for the WHOLE input. |
| GL-6 | For every sequence of file states (good A, good B, broken, missing, good C, in any order) `entries()` returns the file's entries when it is good and otherwise the last good version; without a change at most one `stat` and no read; exactly one warning per state change; concurrent calls never see a half-read list. |
| GL-8 | When a window matches several anchors of one entry, the distance is the minimum, and the MATCHED anchor (whose length enters criterion 1) is the LONGEST among those reaching that minimum. |
| GL-9 | The window limit `1 … n+1` is a property PER ENTRY: output and log lines do not depend on the order of `entries` (with fixed `source` and `line`). |
| GL-10 | With two entries sharing `(source, line)` the seven-part key alone decides; on a full tie the EARLIER entry in `entries` wins (stable sort); no other field, in particular not `name`, enters the ranking. |
| GL-11 | `_read_text` reads the file as UTF-8 regardless of the process locale; non-UTF-8 content leads to the broken path even if the locale could decode it. |
| GL-12 | A MARKED spelling matches a window iff `wording(core) == wording(spelling)`; never fuzzily and never via the normal form, for every value of the three constants; the match has distance 0, enters the ranking as exact with the normal-form length of the spelling, and is replaced by `name` without `!`. |
| GL-13 | Without a single marker, `parse_file`, `parse_param`, `merge` (including warning count), `replace` (output and log lines) and `build_markdown` are byte for byte the unmarked behaviour; a `!` after the first character is text. |
| GL-14 | With at least one marked spelling and text containing pure punctuation words (at start, middle, end, or as the whole text) `replace` does not raise, and `_core` never reads outside `[start, end)`. |
| GL-15 | Replacing a broken file with different broken content (and missing → broken → broken) keeps the last good version, reads once per new stamp, and logs no further warning. |
| GL-16 | For every valid `Entry` e, `entry_line(e)` has no line break and no edge whitespace, starts with `!` iff `literal[0]`, contains ` = ` iff there are variants, and `parse_param(entry_line(e))` is `[e]` except for `source` and `line`. |
| GL-17 | `add_entry` raises `GlossaryError` for a broken text and `Collision` for a new normal form owned by another entry; otherwise it follows steps 4–6 above, changes no other line, is idempotent, and afterwards every spelling of `new` that `R` anchors is replaced by `R.name`. |

GL-7 was rejected: a variant with an empty normal form (`X = ...`) is a parser
question, not a matching rule.
