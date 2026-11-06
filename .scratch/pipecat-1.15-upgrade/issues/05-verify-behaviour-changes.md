# Verify the Pipecat 1.15 behaviour changes on the live path

Status: ready-for-agent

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
  ([PR #6248](https://github.com/pipecat-ai/pipecat/pull/6248)), which is what
  makes the `ServiceSwitcher` at `bot.py:4138` fail over from English Flux TTS
  to Spanish `DeepgramTTSService`. Verify a refused English connection actually
  fails over rather than going silent.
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

_(fill in during verification)_
