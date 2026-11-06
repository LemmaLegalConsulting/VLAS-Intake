# Pipecat 1.11 → 1.15 upgrade

Status: needs-info

## Implementation disposition

Tickets 01–04 and 06 are resolved. Ticket 05 has offline evidence for every
checklist item but remains `needs-info` for authorized live acceptance. Finding
[07](issues/07-tts-refusal-fallback-policy.md) is `ready-for-human`: the existing
manual language selector is not automatic provider-error failover. See the
[current review](../../docs/pipecat-1.15.0-review.md) for exact evidence and gates.

## Context

`pyproject.toml` moved the `pipecat-ai` floor from `>=1.11.0` to `>=1.15.0` and
`uv.lock` now resolves `pipecat-ai==1.15.0` (PyPI's latest as of 2026-11-06).
The dependency change was landed without the matching source changes, so the
repository is in a half-upgraded state.

Verified state of the working tree (`refactor-cleanup-pc1100`, 2026-11-06):

| Gate | Command | Result |
| --- | --- | --- |
| lockfile | `uv lock --check` | pass (137 packages) |
| format/lint | `tombi lint`, `ruff check`, `ruff format --check` | pass |
| type check | `pyrefly check` | **4 errors** |
| tests | `mise run test` / `uv run pytest -q` | **937 passed**, 6 warnings |

`mise run check` runs tombi → ruff → pyrefly → pytest, and stops at the first
failure, so the observable breakage is pyrefly. The test suite itself is green
in this tree. The 6 warnings are the real work item: 3 come from this
repository's own code (see [Deprecations](#deprecations-that-fire-today)).

## What changed upstream (v1.12.0 → v1.15.0)

Read against the upstream
[CHANGELOG](https://github.com/pipecat-ai/pipecat/blob/main/CHANGELOG.md). Only
the entries that touch APIs or behaviour this repository uses are listed.

### Breaking / already broken in this repo

- **v1.15.0 — turn-strategy rework ([PR #6346](https://github.com/pipecat-ai/pipecat/pull/6346))**:
  a stop strategy reports its decision (`report_user_turn_stopped()`) and the
  turn controller runs the turn's inference. `trigger_user_turn_stopped()`,
  `trigger_user_turn_finalized()`, `deferred()`, `ProcessFrameResult` and
  `ExternalUserTurnCompletionStopStrategy` are deprecated. The upstream
  `ExternalUserTurnStopStrategy` gained a `_decided` guard so one buffered
  transcript decides once. `_maybe_trigger_user_turn_stopped()` on the
  *external* strategy was replaced by `_maybe_report_user_turn_stopped()`.
- **v1.15.0 — `LLMService.run_inference()` gained `response_schema`**, so any
  subclass override with the old signature is an invalid override.
- **v1.13.0 — `AggregatedTextFrame.aggregated_by` renamed to `text_type`**
  ([PR #6072](https://github.com/pipecat-ai/pipecat/pull/6072)). `text_type` is
  a required positional field on `AggregatedTextFrame`/`TTSTextFrame`.
- **v1.14.0 — `pipecat.adapters.schemas.*` moved to
  `pipecat.adapters.llm.schemas.*`** ([PR #6331](https://github.com/pipecat-ai/pipecat/pull/6331)),
  removed in 2.0.0.
- **v1.13.0 — pipecat's own deprecation warnings now always show**
  ([PR #6080](https://github.com/pipecat-ai/pipecat/pull/6080)):
  `warn_deprecated()` raises under `simplefilter("always")`, so
  `[tool.pytest.ini_options].filterwarnings` cannot hide them. They must be
  fixed at the source.

### Behaviour changes worth verifying (no code change expected yet)

- **v1.13.0 — `PipelineWorker` pushes `StartFrame` while processors are still
  setting up** ([PR #6167](https://github.com/pipecat-ai/pipecat/pull/6167)).
  `on_pipeline_started` still fires when `StartFrame` reaches the end, but an
  input transport's `on_client_connected` can now fire before downstream
  services connect, and `start_timeout_secs` counts from setup completion.
  `bot.py` gates node transitions on `pipeline_ready_event` /
  `_flow_context_ready_event`, so the ordering assumption must be re-checked.
- **v1.13.0 — bundled Silero VAD updated to v6.2**
  ([PR #6202](https://github.com/pipecat-ai/pipecat/pull/6202)): better phone
  audio detection, but speech-stop events can arrive slightly later.
- **v1.12.0 — sentence aggregation replaced NLTK/Punkt with sentencex**
  ([PR #5737](https://github.com/pipecat-ai/pipecat/pull/5737)): `nltk`,
  `joblib`, `regex`, `sympy`, `mpmath`, `cloudpickle` left the lockfile. TTS
  sentence boundaries may differ.
- **v1.14.0 — `WebsocketService` sends are bounded at 5 s**
  ([PR #6251](https://github.com/pipecat-ai/pipecat/pull/6251)); a slower send
  drops the connection and hands off to reconnect. Configurable via
  `ws_send_timeout`. Affects the `FastAPIWebsocketTransport` test path and the
  `DeepgramFlux*` services.
- **v1.14.0 — `DeepgramFluxSTTService` reconnects in the background and ends a
  partial turn instead of losing it** ([PR #6219](https://github.com/pipecat-ai/pipecat/pull/6219));
  **`DeepgramFluxTTSService` becomes unusable after a refused connection**
  ([PR #6248](https://github.com/pipecat-ai/pipecat/pull/6248)) instead of
  retrying forever. **Verification correction:** this only enables automatic
  fallback when a failover strategy is explicitly configured. `bot.py` uses
  the default manual/language-select strategy, not automatic failover; see
  [finding 07](issues/07-tts-refusal-fallback-policy.md).
- **v1.15.0 — `ServiceSwitcher` forwards `ServiceMetadataFrame` to inactive
  services** ([PR #6365](https://github.com/pipecat-ai/pipecat/pull/6365)), and
  TTS metadata now drives an LLM expression instruction
  ([PR #6315](https://github.com/pipecat-ai/pipecat/pull/6315)). The English
  (Flux) / Spanish (Deepgram) switcher is the one place this applies.
- **v1.15.0 — a user speaking again while a reply is still being generated now
  cancels that reply** ([PR #6346](https://github.com/pipecat-ai/pipecat/pull/6346));
  new `on_user_turn_resumed` event. Interacts with the empty-turn retry and
  strict user muting.
- **v1.14.0 — `strip_markdown` no longer reads URLs**; **v1.13.0 — RTVI protocol
  2.2.0 and `bot-output` gains `output_type`**. The bundled TypeScript client is
  `@pipecat-ai/client-js` 1.12.0; it consumes `bot-tts-text`, which the server
  still sends until 2.0.0.

### Tracking-only changes (fine, but noted)

- **v1.12.0** — Flows re-binds an auto-registered tool handler when the
  advertised handler changes ([PR #4823](https://github.com/pipecat-ai/pipecat/pull/4823)).
  This fixes per-node tool handlers; the intake flow re-advertises tools on
  every node, so it should behave better, not worse.
- **v1.14.0** — `aiohttp` floor raised to `3.14.4` for security fixes
  ([PR #6325](https://github.com/pipecat-ai/pipecat/pull/6325)); the project
  still declares `>=3.14.3`.
- **v1.13.0** — `DeepgramFluxSTTService` applies `numerals` updates over the live
  connection instead of reconnecting; `daily` extra now needs
  `daily-python>=0.36.0` (lock is at 0.37.0);
  `runner` extra now needs `pipecat-ai-prebuilt>=1.3.0` (lock moved 1.2.1 → 1.3.0).

## Deprecations that fire today

Project-owned (must be fixed):

1. `tests/test_text_pipeline.py:8-9` — `pipecat.adapters.schemas.{function,tools}_schema`.
2. `src/intake_bot/testing/text_pipeline.py:216` — `TTSTextFrame(..., aggregated_by="sentence")`.
3. `src/intake_bot/testing/text_pipeline.py:90-96` — `LLMSettings(filter_incomplete_user_turns=None, user_turn_completion_config=None)`;
   both fields are deprecated (since 1.7.0), the defaults should be left unset.

Upstream-only (ignore, do not chase):

- `AudioContextTTSService` deprecation (raised from `abc` while
  `DeepgramFluxTTSService` is defined).
- `websockets.legacy` deprecation (transitive dependency).
- `` `async def handler(action)` is deprecated `` from
  `pipecat/flows/manager.py:447` — raised by pipecat's own built-in
  `end_conversation` action (`self._handle_end_action` is a one-argument
  handler). Our `_speak_language_selection_prompt(action, flow_manager)` already
  uses the modern signature.

## Solution

Six tickets, in order. 01 and 02 restore a green `mise run check`; 03 and 04
clear the deprecation and dependency debt before 2.0.0; 05 is the behaviour
verification the test suite cannot cover; 06 records the outcome.

1. [01](issues/01-fix-text-harness-api-drift.md) — fix the two type errors in
   `testing/text_pipeline.py` (`run_inference` signature, `text_type`).
2. [02](issues/02-retire-deduplicating-stop-strategy.md) — retire
   `DeduplicatingExternalUserTurnStopStrategy`; upstream now dedupes.
3. [03](issues/03-clear-deprecations.md) — migrate adapter imports, drop
   deprecated `LLMSettings` fields, set a warning policy.
4. [04](issues/04-dependency-floors-and-pin.md) — `aiohttp>=3.14.4` floor, cap
   `pipecat-ai<2`, re-lock.
5. [05](issues/05-verify-behaviour-changes.md) — verify the live path against
   the behaviour changes above (Flux, websocket, SAPI, VAD, sentencex,
   pipeline start ordering, RTVI client).
6. [06](issues/06-record-upgrade-review.md) — replace
   `docs/pipecat-1.11.0-review.md` with a 1.15.0 review and note the 2.0.0
   horizon.

## Acceptance criteria

- `mise run check` is green end to end (tombi, ruff, pyrefly, pytest).
- `uv run pytest -q` reports no `DeprecationWarning` originating in
  `src/` or `tests/`.
- `grep -rn "aggregated_by\|adapters.schemas\|trigger_user_turn_stopped\|_maybe_trigger_user_turn_stopped"`
  over `src/` and `tests/` returns nothing.
- A live Daily/PSTN smoke call completes a turn with both the English (Flux) and
  Spanish (Deepgram) TTS services after a conversation with at least one
  `ServiceSwitcher` switch and one barge-in.
- `docs/pipecat-1.15.0-review.md` exists and states the validation performed.

## Out of scope

- Moving to Pipecat 2.0.0. Everything deprecated above is removed there; the
  `<2` cap in ticket 04 keeps that a deliberate, separate project.
- Replacing the bundled TypeScript client or upgrading `@pipecat-ai/client-js`.
  The server keeps sending `bot-tts-text`/`user-transcription` until 2.0.0.
- The uvicorn shutdown hang in `.scratch/ws-shutdown-hang/`. Ticket 05 only
  records whether the new `WebsocketService` send timeout or `PipelineWorker`
  start ordering changes the reproduction.

## Notes

- The working tree also carries two unrelated `# noqa` removals
  (`src/intake_bot/nodes/validator.py:253`,
  `tests/test_deployment_layout.py:232`). Neither rule (`DTZ`) is enabled in
  `[tool.ruff.lint]`, so both are harmless, but they do not belong in this
  change; they were left untouched and outside the upgrade commits.
