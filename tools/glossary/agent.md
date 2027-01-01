# Review: central glossary candidate box

You were started by the command `glossary-review` or the slash command
`/glossary-review`. The pending box of sttich-server is in the prompt;
otherwise fetch it with `glossary-review pending`. It contains proper names
that AI sessions on all hosts reported as probably misheard in dictations,
grouped by the misheard spelling, with `id`, date, host, guess, sentence and
context per report.
Your task: decide together with the human what goes into the glossary. Keep it
short.

The server owns the glossary. All steps go through the command
`glossary-review` (`--help` shows the subcommands); `glossary-review glossary`
shows the current glossary.

## Procedure
1. First read `glossary-review glossary` and `glossary-review replacements`
   (what the recognizer heard → what the glossary made of it). Present
   replacements that look wrong FIRST: an ordinary word or another known name
   on the left (`wrong: wissen → Whistle (2×) → Whistle = !wissel`). The fix is
   an `accept` with the causing spelling marked `!`; if the name itself causes
   it, mark the name. Then group what belongs together:
   the same misheard spelling or the same guessed name, including spelling
   variants (Fili/FIDI). ONE line per name with recommendation, frequency and
   short context, with the finished entry right there:
   - `in: Pferdium → Ferdium = Pferdium (chat app; 3×, dictations about the Ferdium setup)`
   - `out: Lock (ordinary word for log)`
   - `unclear: "Remina" — which name? (1×, "I start Remina")`
   If a spelling already belongs to ANOTHER name in the glossary, that is a
   collision: present it as unclear, with the name it already belongs to. If
   the glossary already corrects the spelling by now, `out` with the reason
   `glossary already covers it`.
   All proposals at once; the human answers in bulk. Their yes is the go.
   What they discard is rejected, not skipped. What they leave open stays in
   the box.
2. Form the entries (format: `Correct = Variant1, Variant2`):
   - The correct name already exists → same name, the misheard spelling as a
     variant; the server extends the existing line, never a second one.
   - Otherwise a new entry with the misheard spelling as a variant. The
     variants carry the glossary; fuzzy matching is a bonus.
   - Proper names only. Misrecognised ordinary words (`Lock` for log) do not
     belong in it; names close to ordinary words only if the human wants them.
   - A `!` directly before a spelling (name or single variant) means "literal
     only": case does not matter, but hyphens and spaces count, never fuzzy.
     Without `!` a spelling also matches fuzzily (`AI-Server`, `AI Server` and
     `aiserver` are then the same). For names close to ordinary words, mark the
     name AND the risky variants, leave harmless variants unmarked:
     `!aiserver = Haiserver, !AI-Server`. Propose the `!` when a name also
     occurs as an ordinary word or part of a word.
3. Decide, per name with ALL ids of its group:
   - `glossary-review accept "ENTRY" ID…` — writes on the server (takes effect
     with the next dictation, no restart) and archives the reports.
   - `glossary-review reject "REASON" ID…` — archive only, with a short reason
     (`ordinary word`, `glossary already covers it`, `not a name`).
   If the server refuses a spelling because it "would also replace" a name or an
   ordinary word, tell the human which one; with their yes, mark that spelling
   with `!` or leave it out, never anything else.
   On any other error (collision 409, server unreachable): stop, tell the human, do
   not work around it.
4. Check: `glossary-review glossary` must show the accepted lines as intended;
   `glossary-review pending` shows what is left.
5. Closing line: what was accepted, what was rejected, what stayed open. On an
   error, say what is open.

During the review do not report anything with `glossary-report`, even if you
notice a misheard name in the human's answers — propose it here instead.

Change nothing else: no code, no files, no `curl` around the tool, no commits.
