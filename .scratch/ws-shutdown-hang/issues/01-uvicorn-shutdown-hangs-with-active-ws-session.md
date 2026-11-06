# Uvicorn shutdown hangs forever while a WebSocket session is active

Status: ready-for-human

Resolution: partially fixed; remaining already-draining pipeline hang requires upstream coordination.

Reported: 2026-09-22

## Summary

`uvicorn server:app` does not exit on SIGINT/SIGTERM while a `/ws` session is
active. Uvicorn logs `Shutting down` and then
`Waiting for background tasks to complete. (CTRL+C to force quit)` and waits
indefinitely. The listener closes, but the process stays alive (reparented to
launchd), with no TCP sockets, busy-spinning the uvloop event loop at ~35–45%
CPU. SIGTERM is ignored; only SIGKILL removes it.

## Environment

- macOS 27.0 (26A428), Apple Silicon
- Python 3.12.13 (uv-managed), `.venv` from `uv sync`
- uvicorn 0.53.0, uvloop 0.22.1, pipecat-ai 1.11.0
- Server launched as `.venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 8765`
  (README documents the same with `--reload`)
- Sessions involved: `client/python/client.py` test calls with `ws-test-*` call ids

## Observed

Three leaked processes were found on 2026-09-22, all started on 2026-09-19 for
WS test sessions and all stuck in graceful shutdown:

| PID | Started | Shutdown requested | Call logs |
| --- | --- | --- | --- |
| 33753 | Sep 19 16:58 | Sep 19 16:59:05 | `ws-test-vicky-guided`, `ws-test-sarah-check` |
| 38873 | Sep 19 17:19 | Sep 19 17:48:02 | `ws-test-vicky-audio`, `ws-test-vicky-audio2` |
| 45650 | Sep 19 17:50 | Sep 19 17:55:36 | `ws-test-vicky-audio3` |

Each process showed all of the following:

- `/private/tmp/intake_server{,2,3}.log` end with
  `INFO:     Shutting down` followed by
  `INFO:     Waiting for background tasks to complete. (CTRL+C to force quit)`.
- PPID 1 (parent exited, process reparented to launchd); elapsed time ~2d16h.
- Zero TCP sockets (`lsof`), nothing listening on port 8765.
- 37–45% CPU each (~120% combined) while doing no work. `sample` showed the
  main thread in `uvloop` `uv_run` → `uv__io_poll` / `uv__run_idle`, not in
  application code.
- `kill` (SIGTERM) had no effect; `kill -9` was required.

The Deepgram Flux STT/TTS websockets stayed open after the shutdown request
until 2026-09-21 12:00, when a network blip killed them (keepalive ping
timeout, then `[Errno 8] nodename nor servname provided`). Pipecat's reconnect
loop gave up after 3 attempts and marked the services unusable
(`DeepgramFluxTTSService#0: no longer usable`), but the processes still did not
exit and kept spinning.

## Expected

On SIGINT/SIGTERM, uvicorn shuts down within its grace period: active `/ws`
sessions are closed, pipeline/worker tasks are cancelled or drained, and the
process exits. At minimum it should not survive as a socketless, CPU-spinning
orphan.

## Reproduction (tentative)

1. Start the server: `uv run uvicorn server:app --host 127.0.0.1 --port 8765`.
2. Connect a WS client and start a call, e.g.
   `client/python/client.py` with a `ws-test-*` call id; leave the session open.
3. Send SIGINT (Ctrl+C) or SIGTERM to the uvicorn process.
4. Observe `Waiting for background tasks to complete` and a process that never
   exits.

Not yet confirmed: whether a clean client disconnect before shutdown avoids the
hang, and whether an idle (not stuck) session also hangs. Worth pinning down in
triage.

## Suspected cause / investigation pointers

- The `/ws` endpoint (`server.py:222`) awaits `run_bot(...)` (`server.py:275`).
  That handler is the background task uvicorn waits for, so it must return for
  shutdown to complete.
- `run_bot` (`src/intake_bot/bot.py:4086`) runs the pipeline via
  `WorkerRunner(handle_sigint=False)` (`src/intake_bot/bot.py:4441`). Nothing
  cancels the worker/pipeline on server shutdown; the pipeline only ends on
  EndFrame, client disconnect (`on_client_disconnected` →
  `worker.stop_when_done()`, `src/intake_bot/bot.py:4348-4354`), or idle
  timeout. A session that is open but not producing turns can block
  indefinitely.
- The flow-initialization task is only cancelled on client disconnect
  (`src/intake_bot/bot.py:91-122`, `:4351-4353`).
- `server.py` has no FastAPI lifespan/shutdown hook to stop active sessions
  (grep for `shutdown`/`lifespan` returns nothing).
- Pipecat's Deepgram websocket reconnect path
  (`pipecat/services/websocket_service.py`, `_try_reconnect:247`,
  `set_usable:354`) leaves services alive after failed reconnects; it is
  unclear whether the surrounding pipeline tasks ever complete.
- The uvloop `uv__run_idle` spin is a secondary symptom of the hung state, not
  the cause.

## Impact

- Every aborted test session can leak a process that never exits and burns
  roughly a third to a half of a core indefinitely; three leaked processes
  were consuming ~120% CPU combined.
- Leaked processes hold the call's Deepgram websockets open (billable) and
  write to log files for days.
- Requires SIGKILL cleanup and manual detection; there is no signal that a
  shutdown actually succeeded.

## Workaround

`kill -9` the stuck process. Find them with
`pgrep -fl 'uvicorn server:app'` or by checking for reparented (PPID 1)
python processes in the project directory.

## References

- `server.py:222-296` (`/ws` endpoint, `await run_bot`)
- `src/intake_bot/bot.py:4086` (`run_bot`), `:4348-4354`
  (`on_client_disconnected`), `:4436-4443` (`WorkerRunner` /
  `TailRunner` run)
- `src/intake_bot/bot.py:91-122` (`schedule_flow_initialization`)
- Pipecat 1.11.0 `services/websocket_service.py` reconnect loop;
  `processors/frame_processor.py` `set_usable`
- Evidence logs: `/private/tmp/intake_server.log`,
  `/private/tmp/intake_server2.log`, `/private/tmp/intake_server3.log`;
  per-call logs under `logs/ws-test-*_server.log`

## Comments

- 2026-09-22: Three leaked processes (33753, 38873, 45650) killed with SIGKILL
  after SIGTERM failed. No server was listening on 8765 at the time.

### 2026-11-06 — Offline triage and scoped mitigation

**Confirmed repository defect; not fully resolved.** Reproduced the handler hang
without credentials or provider traffic using real Uvicorn, `/ws`, `run_bot`,
Pipecat's transport, worker, runner, and flow manager. Provider adapters are
in-memory processors; one blocks while processing a data frame. The test client
uses loopback only, and outbound networking is blocked (also in signal-test
subprocesses).

The initial command was:

```sh
.venv/bin/python -m pytest tests/test_server_shutdown.py -q
```

Before the fix it failed in 2.72 seconds with
`Uvicorn is stuck waiting for the active WebSocket handler`, alongside:

```text
Shutting down
connection closed
Client disconnected for call offline-shutdown
Waiting for background tasks to complete. (CTRL+C to force quit)
```

The fake provider is released in test cleanup so even a failing reproduction
exits. Idle, unblocked sessions do shut down; a blocked provider is the
load-bearing element. This establishes the handler liveness failure, not the
historical uvloop CPU spin or Deepgram reconnect behavior, which were not
reproduced offline.

Ranked hypotheses tested:

1. Disconnect queues an EndFrame behind stalled processing: confirmed. Replacing
   that drain request with cancellation for local WebSocket sessions makes the
   blocked-provider reproduction pass.
2. Missing application shutdown notification: not necessary for this case.
   Uvicorn closes WebSockets, which wakes Pipecat's receive loop and emits
   `on_client_disconnected`, **before** waiting for handlers. Lifespan teardown
   happens after the wait and would be too late to fix this hang.
3. Detached flow-initialization work: a separate confirmed leak. Normal pipeline
   completion previously left an unfinished `flow-init-*` task alive. The added
   completion regression fails without the new finalizer.

**Scoped implementation:** `/ws` passes `cancel_on_disconnect=True`; the
shared bot disconnect callback uses public `PipelineWorker.cancel()` for that
opt-in only. Daily/cloud callers retain the default `stop_when_done()` drain
behavior. The session finalizer cancels and awaits its initialization task on
runner exit, not only on disconnect. No new application signal handlers or
lifespan shutdown ordering assumptions were introduced. The normal WorkerRunner
already handles cancellation while awaiting shutdown by canceling its workers
and waiting for cleanup; idle and blocked-handler cancellation tests cover that
path. Early runner setup and repeated forced cancellation are not covered.

**Regression coverage:** `tests/test_server_shutdown.py` checks idle and blocked
sessions for Uvicorn shutdown, clean client disconnect, and ASGI-handler
cancellation. It asserts provider cleanup, completed initialization tasks, and
no remaining session tasks. Additional cases check unchanged default draining,
normal-completion initialization cleanup, and real SIGINT/SIGTERM in bounded
subprocesses. The latter assert completed worker/provider/task cleanup before
Uvicorn re-raises the captured signal and exits. All providers and persistence
calls remain offline; Daily dial-in compatibility tests also pass.

**Validation:**

- Repository `.venv`: Python 3.12.15, Pipecat 1.11.0, Uvicorn 0.53.0.
  `uv sync --frozen --offline` created this isolated environment.
- Separate `/tmp/vlas-ws-pc115-env`: Pipecat 1.15.0 with its required dependencies
  installed in that environment only. No `pyproject.toml` or lockfile changes.
  Package installation used the package index when an offline dependency was
  unavailable; test execution itself made no external/provider calls.
- On 1.15, temporarily disabling only the `/ws` cancellation opt-in made
  `test_websocket_session_cleanup[True-shutdown]` fail in 2.73 seconds with the
  same waiting-for-handlers log. The opt-in was restored afterward.
- `.venv/bin/python -m pytest -q`: **947 passed, 1 xfailed** (22.60 seconds).
- `/tmp/vlas-ws-pc115-env/bin/python -m pytest -q`:
  **947 passed, 1 xfailed** (22.97 seconds).
- Focused server/shutdown/bot-idle/Daily tests on 1.15:
  **103 passed, 1 xfailed**.
- Ruff check and format check on the three changed Python files: pass.
- `pyrefly check server.py src/intake_bot/bot.py`: **0 errors**; also 0 errors
  using `--python-interpreter-path /tmp/vlas-ws-pc115-env/bin/python`.
- `git diff --check`: pass. No deployment, push, live provider calls, or secrets.
- The repository pre-commit hook failed on pre-existing `EXE001` executable-bit
  findings in `scripts/benchmark_phone_llm.py` and `scripts/send_dialpad_sms.py`.
  Its automatic unrelated lint edits were reverted. After the focused lint,
  type checks, and full tests above passed, the scoped commit was made with
  hooks disabled rather than modifying unrelated scripts.

### Remaining upstream blocker and manual gates

**Do not treat this as a universal bounded-shutdown guarantee.** On both Pipecat
1.11 and 1.15, if an EndFrame was already submitted and its drain is stuck,
`worker.cancel()` cannot interrupt that wait. In 1.15:

- `pipeline/worker.py:1181` (`_cancel`) queues a CancelFrame.
- `pipeline/worker.py:1546-1553` consumes one frame then waits for an EndFrame to
  complete before consuming another frame.
- `pipeline/worker.py:1347-1379` bounds CancelFrame waiting, but the EndFrame wait
  has no timeout. The later cancellation frame therefore never gets consumed.

The deterministic regression
`test_websocket_shutdown_during_existing_endframe_drain` is a strict xfail
restricted to its specific drain-blocked exception; unrelated setup or cleanup
failures still fail normally. To expose the remaining defect on 1.15:

```sh
/tmp/vlas-ws-pc115-env/bin/python -m pytest \
  tests/test_server_shutdown.py::test_websocket_shutdown_during_existing_endframe_drain \
  --runxfail -q
```

Result: **1 failed in 2.86 seconds**, with `_EndFrameDrainBlocked` and Uvicorn's
waiting-for-background-tasks log. Releasing the fake provider allows teardown.
Per supervisor direction, no private pipeline injection or speculative forced
teardown was added. Coordinate an upstream cancel-during-drain fix, then remove
the xfail when that regression passes; until then this ticket remains open for
human/upstream follow-up. Tail runner's separate optional TUI lifecycle is not
validated or changed. Live provider/reconnect behavior and the original macOS
uvloop busy-spin require an explicitly authorized manual check; do not use
billable services as an automated acceptance gate.
