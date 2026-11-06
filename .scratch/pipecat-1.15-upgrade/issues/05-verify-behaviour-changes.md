# Verify the Pipecat 1.15 behaviour changes on the live path

Status: needs-info

## Context

The unit suite passes, but it stubs transports, STT and TTS. Five upstream
changes between 1.11 and 1.15 alter runtime behaviour in ways no existing test
covers. Each item below names the code it touches and what to look for. Record
an outcome (or "no change observed") next to each item under
`## Results` before closing this ticket.

## Checklist

### 1. Pipeline start ordering (v1.13.0, [PR #6167](https://github.com/pipecat-ai/pipecat/pull/6167))

`PipelineWorker` now pushes `StartFrame` while processors are still setting up,
and `on_pipeline_started` fires at the end of setup as before.

- `src/intake_bot/bot.py:4268` (`on_pipeline_started` → `pipeline_ready_event`)
  and `:4239` (`flow_context_ready_event`, set at `:345`, cleared in `_set_node`
  at `:138`, awaited in `_process_context` at `:3906-3911`).
- Confirm the first node's opening turn cannot start before
  `_update_llm_context()` has set `flow_context_ready_event` — i.e. no
  `_process_context` call can be blocked forever on a cleared event.
- Also note the new teardown rule: a worker cancelled or timed out during setup
  sends no `CancelFrame` and already-started processors are stopped by
  `cleanup()` only. Check the error path around
  `bot.py:4212-4275` and the `ws-shutdown-hang` repro (`.scratch/ws-shutdown-hang/`)
  before and after.

### 2. Turn-end semantics (v1.15.0, [PR #6346](https://github.com/pipecat-ai/pipecat/pull/6346))

- The stop strategy only reports; the turn controller runs the inference. Our
  `on_user_turn_stopped` handler (`bot.py:4304`, empty-turn recovery) and
  `on_user_turn_started` (`bot.py:4295`, idle-retry reset) must still fire once
  per turn.
- A reply that has started is now cancelled when the user speaks again before
  the turn ends, and `on_user_turn_resumed` is new. Check the interaction with
  `strict_user_muting` (`build_context_aggregator()`, `bot.py:595-622`) and with
  the `ServiceSwitcher` TTS: a barge-in mid-sentence should not leave
  `flow_manager._tts_stopped_queue` waiting (`bot.py:4276-4288`).
- `FilterIncompleteUserTurnStrategies` is not used here; nothing to migrate.

### 3. Deepgram Flux STT/TTS (v1.13.0–v1.14.0)

- STT reconnects in the background and ends a partial turn with the transcript
  so far ([PR #6219](https://github.com/pipecat-ai/pipecat/pull/6219)).
  Re-check `DEEPGRAM_STT_*` handling in `src/intake_bot/utils/ev.py` and
  `tests/test_flux_settings.py`; a settings value Deepgram rejects is now a
  permanent error naming the setting, which is a better log line but a hard
  stop.
- TTS becomes **unusable** after a refused connection
  ([PR #6248](https://github.com/pipecat-ai/pipecat/pull/6248)). **Correction from
  verification:** `run_bot` uses the default manual `ServiceSwitcher`, so an
  English refusal does **not** automatically select Spanish. The intended
  failure/language policy must be decided in
  [finding 07](07-tts-refusal-fallback-policy.md) before claiming error failover.
  Keep manual language selection distinct from provider-error recovery.
- `numerals` updates now go over the live connection instead of a reconnect.
- `ServiceSwitcher` forwards `ServiceMetadataFrame` to inactive services
  (v1.15.0, [PR #6365](https://github.com/pipecat-ai/pipecat/pull/6365)) and TTS
  metadata can now drive an LLM expression instruction
  ([PR #6315](https://github.com/pipecat-ai/pipecat/pull/6315)). Confirm the
  English/Spanish switcher does not inject unexpected prompt text.

### 4. Websocket send timeout (v1.14.0, [PR #6251](https://github.com/pipecat-ai/pipecat/pull/6251))

Each `WebsocketService` send is bounded at 5 s (`ws_send_timeout`), and an
overrun drops the connection into the service's reconnect path. Relevant to
`server.py` (`FastAPIWebsocketTransport` at `:257`) and to the client test path
in `client/python/`. Run one `ws-test-*` text session and one audio session from
`client/python/client.py` and confirm no new disconnect/reconnect churn in the
logs.

### 5. Sentence aggregation and VAD tuning

- Sentence splitting moved from NLTK/Punkt to sentencex (v1.12.0,
  [PR #5737](https://github.com/pipecat-ai/pipecat/pull/5737)); bundled Silero
  VAD moved to v6.2 (v1.13.0,
  [PR #6202](https://github.com/pipecat-ai/pipecat/pull/6202)).
- Check `EXTERNAL_TURN_STOP_TIMEOUT_SECS` (default `0.2`, `bot.py:4147`),
  `USER_IDLE_TIMEOUT_SECS` (default `15`, `bot.py:4143`) and
  `DEEPGRAM_STT_EOT_*` against a live call. VAD 6.2 can report speech-stop
  slightly later, which shifts where the 0.2 s transcript-settle window lands.
- Listen for Spanish segmentation: `DeepgramTTSService` receives the same
  sentence boundaries as Flux.

### 6. Per-node tool rebinding (v1.12.0, [PR #4823](https://github.com/pipecat-ai/pipecat/pull/4823))

Auto-registered tool handlers are now rebound when a node advertises the same
tool name with a different handler. The intake flow re-advertises tools per node
(`StateContextFlowManager._set_node`, `bot.py:137`) and PhoneLLM gates tools by
node (`_phone_llm_active_tool_names`). Verify a node transition that swaps a
tool's handler (e.g. `record_income` variants) calls the new handler, not the
previous node's.

### 7. RTVI client compatibility

Server RTVI protocol is 2.2.0 (v1.13.0) and `bot-output` now carries both
`output_type` and `text_type`; `user-transcription`, `bot-llm-text` and
`bot-tts-text` are deprecated but still sent until 2.0.0. The bundled client is
`@pipecat-ai/client-js` 1.12.0 (`client/typescript/dist/index.html`). Load the
client once and confirm `botTtsText` / `userTranscript` handlers still fire;
this should keep working unchanged.

## Acceptance

- Every checklist item has a result recorded below (observed behaviour, or
  "no change" with the evidence).
- One full live Daily/PSTN call completes an intake with at least one
  `ServiceSwitcher` switch and one barge-in.
- Any regression found is filed as a new ticket in this directory and linked
  from the result line.

## Results

**Offline verification complete; live acceptance is pending.** No deployment,
provider connection, Daily/PSTN call, websocket text/audio session, or browser
session was performed. The task explicitly limited this pass to offline work.
Do not close this ticket until the live gates below are observed.

### 1. Pipeline start ordering — offline pass, setup/live teardown pending

- Existing `tests/test_bot_idle.py::test_schedule_flow_initialization_waits_for_pipeline_start`
  confirms initialization waits on the stable readiness event; the corresponding
  outside-callback test also passes. `run_bot.mark_pipeline_ready` sets that
  event from `on_pipeline_started`, not the earlier transport callback.
- `StateContextFlowManager._set_node` clears the context barrier;
  `_update_llm_context` sets it in `finally`. The text-session context-barrier
  regression (`test_phone_llm_waits_for_node_context_before_processing_turn`)
  and initial/transition prompt regressions pass. The successful startup path
  is guarded; this does not prove every early setup/validation failure can
  release the barrier or cancel its waiter.
- Static review of locked `PipelineWorker._cancel`, `_watch_pipeline_setup`,
  `_wait_for_pipeline_start`, and `_cleanup` confirms pre-start cancellation
  relies on cleanup, not a delivered CancelFrame. `run_bot` cancels its separate
  initialization task on client disconnect, but installs no setup-failure
  cancellation hook for it. No shutdown fix was made.
- Read the existing [shutdown report](../../ws-shutdown-hang/issues/01-uvicorn-shutdown-hangs-with-active-ws-session.md).
  Before/after reproduction **not run**; no claim that start-order/send-timeout
  changes fix that hang. An authorized setup-timeout/cancellation and active-WS
  shutdown check is still required.

### 2. Turn-end semantics — offline pass, in-flight reply/barge-in pending

- `tests/test_turn_strategies.py` exercises once-only upstream decisions,
  transcript timeout reconsideration, repeat stop signals, and a new turn.
  Disabling upstream dedup makes both tests fail (see ticket 02).
- Added `test_shared_aggregator_reports_turns_once_and_respects_strict_muting`
  in `tests/test_empty_turn_retry.py`: a real shared aggregator/worker emits
  exactly one start and stop per accepted turn; strict muting suppresses a
  transcript during bot speech and accepts the next turn afterward. Both mute
  modes pass. Existing idle/empty-turn retry regressions also pass.
- This synthetic bot-speaking sequence is **not** an actual cancellation of an
  in-flight LLM response or mid-sentence TTS barge-in. The live TTSStoppedFrame
  collector and `_queue_tts_frame_and_wait` still need interruption validation;
  the waiter has no independent timeout. No resumed-event handler was added.

### 3. Deepgram Flux STT/TTS — offline/static checks, policy finding open

- Existing Flux settings tests pass for normal and `ws-test-*` defaults,
  overrides, and the valid 0.5–1.0 EOT threshold range. `run_bot` applies these
  via `DEEPGRAM_FLUX_*`; `DEEPGRAM_STT_MODEL` and `DEEPGRAM_STT_TTFS_P99_LATENCY`
  configure the model and latency hint. No new tuning or `numerals` override.
- Locked `flux/stt.py:_receive_messages` ends a cut-short turn in `finally`
  when not intentionally disconnecting; `run_stt` drops audio while inactive
  rather than blocking on reconnect. `flux/stt_base.py` sends live configuration
  updates including `numerals`. Provider settings rejection, reconnect, partial
  transcript delivery, and numerals acknowledgement are **not live-verified**.
- **Finding:** default manual switching is not automatic error failover. See
  [07](07-tts-refusal-fallback-policy.md); no cross-language recovery policy was
  introduced. New `tests/test_service_switcher.py` verifies manual English/
  Spanish routing and no switch on a simulated unusable-provider error.
- The same file verifies LLM metadata reaches both active/inactive provider
  stubs, with only one downstream copy. Static review: `run_bot` leaves
  `PipelineParams.enable_expressive_conversation=False`; `LLMService.process_frame`
  only composes TTS-expression instructions when that opt-in is enabled.
  Real-provider prompt/metadata behavior remains a live inspection gate.

### 4. Websocket timeout — offline/static checks, sessions pending

- `tests/test_server.py`, `tests/test_text_client.py`, and
  `tests/test_turn_detection.py` pass with network-blocking fixtures.
- Locked `WebsocketService` defaults to `ws_send_timeout=5.0`, using
  `_BoundedConnection.send` to abort a stalled provider connection and raise
  `ConnectionClosedError`. Flux STT/TTS open through `_websocket_connect`.
- Scope correction: `FastAPIWebsocketTransport` is not a `WebsocketService`;
  its client-facing sends call ASGI `send_bytes`/`send_text` directly, so the
  provider's five-second send bound must **not** be claimed for `/ws` output.
  It has a separate bounded close-handshake implementation.
- No `ws-test-*` text/audio sessions or churn/log comparison were run, and the
  existing shutdown reproduction remains unverified by this upgrade.

### 5. Sentence aggregation/VAD — static only, listening/tuning pending

- Locked sentence aggregation uses sentencex, and Silero loads the bundled
  `silero_vad.onnx` (upgrade release documents v6.2). No audio/model inference
  or English/Spanish listening was performed.
- `run_bot` still defaults to external stop **0.2 s**, idle **15 s**, normal
  Flux EOT **0.6 / 800 ms**; websocket Flux defaults remain **0.5 / 1500 ms**.
  Offline settings/timeout regressions pass. These do not establish perceptual
  timing or Spanish sentence-boundary equivalence; no tuning was changed.

### 6. Per-node rebinding — offline pass

- Added `tests/test_text_pipeline.py::test_text_session_rebinds_same_tool_name_after_node_transition`.
  A real StateContextFlowManager/text pipeline advertises the same tool name
  with different handlers in successive nodes. Calling it after transition
  records `handled_by == ["first", "second"]`, not the old handler. No live LLM
  or provider is involved. Existing PhoneLLM active-tool/context tests pass.

### 7. RTVI client compatibility — static only, browser pending

- Dist bundle still embeds `@pipecat-ai/client-js` **1.12.0** and the
  `botTtsText`/`userTranscript` event names. Current source callbacks use
  `onUserTranscript` and `onBotTranscript` (`client/typescript/src/app.ts`).
- Locked RTVI observer/models still define/send legacy text/transcription
  channels as well as new output messages. No browser was loaded, so actual
  callback delivery, protocol negotiation, and transcript display remain
  **pending**. The bundled client was not upgraded.

### Commands and boundaries

- `uv run pytest -q -W default tests/test_server.py tests/test_bot_idle.py
  tests/test_empty_turn_retry.py tests/test_turn_strategies.py
  tests/test_flux_settings.py tests/test_turn_detection.py
  tests/test_service_switcher.py tests/test_text_pipeline.py
  tests/test_text_client.py tests/test_nodes_nodes.py tests/test_utils_ev.py`
  — **379 passed, 7 upstream warnings**. No project-owned deprecation.
- `uv run pyrefly check` — **0 errors**. Focused Ruff lint/format and
  `tombi lint` / `tombi format --check` pass.
- An initial invocation with `test_turn_detection.py` collected before
  `test_server.py` failed collection: client import calls `logger.remove()`,
  then server import calls `logger.remove(0)` on a missing handler. These
  import-time calls predate this upgrade. Server-first (as in normal suite
  ordering) passes; unrelated logging code was not changed.
- Full-suite/integrated review belongs to the parent. The exact warning
  inventory and remaining manual gates are recorded in the
  [1.15 review](../../../docs/pipecat-1.15.0-review.md).
