# Lessons: streams over HTTP

Traps of the libraries and the tests met while building `POST /v1/audio/stream`.
The rules are short in `docs/architecture/server-api.md` and `testing.md`; the
stories are here. Line numbers refer to the versions pinned in `uv.lock` at the
time (uvicorn 0.53.0, starlette from `uv.lock`, httpx, numpy 2.4.6).

## The test that lies, and how to find it

- **A `TestClient` test of a stream endpoint passes even if nothing streams.**
  `starlette/testclient.py` calls `request.read()`; httpx joins a generator
  body into ONE `bytes`, and the handler sees exactly one `http.request`
  message. A handler with `await request.body()` and a single `feed()` at the
  end would pass the same test, and the whole point (computing WHILE uploading)
  would be silently gone. Same bug as SS-4 catches for the session, one floor
  higher: the property was right, the transport no longer carried it.
- **The counter-check is cheap and mandatory.** Every risky promise was broken
  on purpose, the named test watched failing, and the change reverted:
  - `feed()` in the event loop instead of the thread pool (`[False]` instead of
    `[True]`);
  - a single `feed(await request.body())` (0 blocks at the time of the last
    piece);
  - `pass` instead of `session.abort()` (exactly the four `cancelled()`
    assertions fail);
  - a plain `async for` instead of the manual read loop (200 instead of 408);
  - a fixed `sleep` per piece (1.80 s instead of 1.43 s);
  - the "end of body" mark in `main()` instead of the generator (1.43 s instead
    of 0.5 s);
  - no `np.clip` (`[-32768, -32768, -16384, 16384]`).

  Without this list none of the promises would be more than a claim.

## What each transport can do — measured, not guessed

| Way | Splitting | Gap in the middle of the body | Disconnect in the middle of the body |
|---|---|---|---|
| FastAPI `TestClient` | no | no | no |
| `httpx.ASGITransport` | yes | yes (`receive()` waits on `request_body_chunks.__anext__()`) | no (`http.disconnect` only after request AND response) |
| own driver (`scope`/`receive`/`send`) | yes | yes | yes |

- A body **generator that raises** is NO substitute for a disconnect: it
  surfaces as `RuntimeError`, not `ClientDisconnect`.
- Before leaving a rule, measure how far you really have to leave it. The first
  assumption was "two own drivers needed"; measuring showed `ASGITransport`
  covers two of three cases, leaving exactly one own driver for the disconnect.

## Library traps

- `request.stream()` yields every non-empty piece separately and finally
  exactly one `b''`; it raises `ClientDisconnect` on a disconnect.
- uvicorn 0.53.0: `send` returns SILENTLY after a disconnect; `receive()` then
  yields `http.disconnect`. That is why a 499 response costs nothing in
  production, while re-raising would show up as "Exception in ASGI application".
- **anyio 4 raises the BUILT-IN `TimeoutError`**, not its own. A cancel scope
  around exactly `__anext__()` produces no warning about a dangling async
  generator: the cancellation runs through its frame and closes it.
- **numpy 2.4.6:** `(x * 32768).astype("<i2")` wraps without a warning, even
  under `-W error::RuntimeWarning`: 1.0 becomes −32768, 1.5 becomes −16384. And
  `reshape(-2, n)` is byte for byte `reshape(-1, n)`: ANY negative dimension
  means "unknown".
- **requests 2.34.2:** `data=<generator>` sends `Transfer-Encoding: chunked`,
  `data=<bytes>` buffers with `Content-Length`. **curl 8.22.0:** `-T -` reads
  stdin and sends chunked plus `Expect: 100-continue` (the man page says the
  first, not the second); `--data-binary @-` buffers and sets
  `x-www-form-urlencoded`.
- **pytest:** a named, missing test file is exit code 4, usable as proof of red
  before building.

## Two kinds of bug that do not turn red but stay silent

- **The hang.** On the error paths `finish()` must not be called: it waits for
  the futures. A fake that returns an unresolved future (needed so
  `future.cancelled()` can prove the abort at all) makes a wrongly built
  implementation HANG there instead of failing. Remedy: a guard that resolves
  the future after at most 2 s, turning the hang into a failed assertion.
- **The sign flipper.** A missing `np.clip` only makes the WER worse. Nothing
  turns red, and the number gets blamed on the chunker or the VAD. A numeric bug
  in a measurement tool costs more than one in production code, because it
  poisons the measurement used to judge the production code.

## Checking a promise about the event loop without a stopwatch

The handler waits in the first `feed()` for a `threading.Event` with a 1 s
timeout that ONLY the `/health` handler sets; the test sends a parallel
`GET /health`. With `run_in_threadpool` the event arrives (`True`); waited
directly in the loop the timeout expires (`False`). Both directions shown, no
timing noise. Same pattern for "the block is queued before the end of the
body": release comes from the `submit` seam itself, never after a time.

## A grep without the `^ *` anchor counts a commented-out assertion

Checks that grep for assertions anchor on `^ *assert[^#]*== <code>`; otherwise
a commented-out assertion counts too.
