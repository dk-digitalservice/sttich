# Lessons: measurement tools

Traps met while building the scripts under `scripts/`. The rules that came out
of them are in `docs/architecture/testing.md`, "How a measurement script is
built"; these are the stories and measurements behind them.

## A wrapper on a missing attribute is silent

`measure_axes` hooked a wrapper onto `pipeline.transcribe` to record beam and
batch. A sherpa recognizer has no `transcribe`. Python simply creates the
attribute, nobody calls it, nothing turns red, and the report still says
`beam=1`. Neither the language nor a test makes this visible; only a rejection
at the INPUT does. A `--compute-type float32` with `--engine parakeet` would be
just as silent.

The damage is not a crash but a report that lies about the configuration it
measured: the same class of error AE-1 guards against in the engine, here in
the tool meant to judge the engine.

## `ru_maxrss` is KiB, and measuring beats reading up

`resource.getrusage(...).ru_maxrss` is KiB on Linux and bytes on macOS. A bare
`python3` reports 15896, i.e. 15.5 MiB; in bytes that would be 15 KB and
impossible. A measurement on the machine at hand is a better source than any
documentation covering three operating systems.

## A seam fake alone cannot see a unit error

`max_rss_mib` converts KiB to MiB. A fake with `ru_maxrss=2048` yields `2.0`,
and would pass just the same with the unit swapped, because the fake sets the
unit itself. So there is additionally ONE real call with a range assertion
(`5.0 < real < 100000.0`). General rule: **whoever checks a unit or scale across
a seam checks the seam; the unit needs one real call with a range
assertion.** A fake cannot testify to what it invents itself.

## Zero collected tests is exit code 5, not 0

`pytest <file>` exits with 5 if nothing was collected. That is a tool, not a
nuisance: it reveals an emptied test file, but only if the file runs ALONE; in a
joint run with a full file pytest collects something and exits 0.

## A shared step contract is not keyword-identical

`transcribe_parakeet(..., batch_size=8)` ends with `TypeError: got an unexpected
keyword argument 'batch_size'`. The step contract (`asr-engine.md`) names
`language=`, `num_threads=`, `pipeline=`, `window_seconds=`, `run=`,
`on_block=`; `batch_size` belongs to faster-whisper alone. Hard-wired, the run
dies IN THE MIDDLE of the measurement, after the model is loaded and the
recording read. The answer is an `extra` bag: engine-specific keywords travel as
data.

## A tool that gets a new engine inherits its supply chain

Two assumptions broke while adding Parakeet to the tools:
`resolve_paths(engine="faster-whisper")` was hard-wired and returns
`encoder=None` for Parakeet; and the measuring machine did not have the
Parakeet model at all, so the tool needed a download step nobody had planned.
Models, cache and network belong in the plan, not in the surprise.

## A guard that only claims a check paints the gap green

Two README tables are checked by a person, not by a script: a table cannot be
grepped meaningfully, and a guard pretending to would be worse than none. A
guard that only CLAIMS a check colours the gap green, which costs more than a
gap left open, because nobody looks anymore.

## A timeout on a tool of unknown duration is a coin toss

A check ran `timeout 1500 mutmut run …` and then required at least one killed
mutant. The time estimate was measured, but on the code BEFORE the change; the
full run later took 93 minutes for 1516 mutants. Whether a verdict is written
within 25 minutes depends on mutmut's bookkeeping. Rule: **whoever ties a
criterion to a time limit checks the criterion ONCE under exactly that limit,
after the fix, not before.**

## A counter over a tool's output is checked once against output where it MUST hit

`mutmut results` without `--all` prints only the NOT killed mutants, so
`grep -c killed` over it can never find anything; the check could not turn
green regardless of time. The number it wanted is in
`mutants/mutmut-cicd-stats.json` (`mutmut export-cicd-stats`).

Cost for orientation (2026): generating mutants about 10 s; the stats phase
(full suite under coverage) about 2 min; a full run over ~1500 mutants about
90 min.
