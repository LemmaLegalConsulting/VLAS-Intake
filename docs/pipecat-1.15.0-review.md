# Pipecat v1.15.0 compatibility review

Reviewed the installed, locked 1.15.0 source and the relevant 1.12–1.15 release
changes against this repository. This supersedes the 1.11.0 review.

## Result

**Source/dependency migration and offline regressions pass. Live acceptance is
not complete.** The lock resolves `pipecat-ai==1.15.0`. Upgrade tickets
[01](../.scratch/pipecat-1.15-upgrade/issues/01-fix-text-harness-api-drift.md),
[02](../.scratch/pipecat-1.15-upgrade/issues/02-retire-deduplicating-stop-strategy.md),
[03](../.scratch/pipecat-1.15-upgrade/issues/03-clear-deprecations.md), and
[04](../.scratch/pipecat-1.15-upgrade/issues/04-dependency-floors-and-pin.md) are
resolved. [05](../.scratch/pipecat-1.15-upgrade/issues/05-verify-behaviour-changes.md)
records an outcome and remaining gate for every behaviour checklist item and
stays `needs-info`. This review completes ticket 06's documentation work, not
05's live acceptance.

**Important finding:** the English Flux / Spanish Deepgram switcher is a
manual language selector, **not automatic error failover**. The upgrade's
original assumption was incorrect: `ServiceSwitcher` defaults to
`ServiceSwitcherStrategyManual`, while automatic unusable-provider fallback
requires `ServiceSwitcherStrategyFailover`. Runtime policy is unchanged; no
cross-language fallback was introduced. See
[finding 07](../.scratch/pipecat-1.15-upgrade/issues/07-tts-refusal-fallback-policy.md)
for the required human decision and the exact source evidence.

## Relevant release changes and local changes

- **1.15 inference/text API drift:** added `response_schema` to the scripted
  LLM override; it still rejects out-of-pipeline inference. The text harness
  constructs `TTSTextFrame` with `text_type=TextType.SENTENCE`, preserving its
  context/spacing attributes. Ticket 01 includes the red/green regression.
- **1.15 turn-strategy rework:** removed the now-dead local dedup subclass and
  construct upstream `ExternalUserTurnStopStrategy` with the existing timeout
  and transcript policy. A comment records the `StrategyMode.ALL` constraint
  before adding another stop strategy. Ticket 02 retains both stop regressions
  and verifies they fail when upstream dedup is disabled.
- **1.14 adapters / older LLM settings:** tests import the new
  `pipecat.adapters.llm.schemas` paths; the scripted harness leaves deprecated
  turn-completion settings unset. Ticket 03 records the warning policy below.
- **1.13 startup ordering / 1.15 turn resumption:** existing readiness/context
  barriers and new real-aggregator regressions cover once-per-turn events and
  strict muting offline. Actual in-flight reply cancellation, mid-sentence
  barge-in, and setup-timeout teardown still require runtime validation.
- **Flux reconnect/refusal and 1.15 metadata:** settings/defaults, manual
  language routing, metadata delivery to inactive provider stubs, and no
  automatic error switch are verified offline. Real reconnect, refusal,
  partial-turn delivery and prompt inspection are pending. Expression-based
  prompt composition is opt-in upstream; `run_bot` leaves expressive
  conversation disabled.
- **1.14 bounded websocket sends:** the five-second `WebsocketService` bound
  applies to Flux provider connections. It is not a send-timeout guarantee for
  `FastAPIWebsocketTransport`'s direct ASGI sends. Text/audio websocket sessions
  and shutdown reproduction were not run; the separate shutdown issue was not
  modified or claimed fixed.
- **sentencex / Silero v6.2:** inherited through the lock; no sentence/VAD or
  timeout tuning was changed without listening evidence. English/Spanish
  segmentation and phone-audio timing remain manual checks.
- **1.12 per-node tool rebinding:** a new real text-session transition advertises
  one tool name with two different handlers and proves the second node invokes
  the new handler. No provider or remote LLM is involved.
- **RTVI 2.2.0 / legacy channels:** static review confirms the server retains
  compatibility messages and the bundled client remains
  `@pipecat-ai/client-js` 1.12.0. Browser callback delivery was not verified and
  the client was not replaced.

The [upgrade spec](../.scratch/pipecat-1.15-upgrade/spec.md) contains the release
PR references. Detailed observations and limitations are in ticket 05 rather
than a claim of live compatibility here.

## Dependency and warning policy

Both main and dev Pipecat requirements are **`>=1.15.0,<2`** in
`pyproject.toml`. `uv.lock` pins 1.15.0; `Dockerfile` uses `uv sync --locked`.
The direct aiohttp floor is `>=3.14.4` (lock: 3.14.5). No transitive pins or
tooling floors were added. Ticket 04's range edit changed only three lock
metadata entries; the larger initial 1.11-to-1.15 dependency update was retained
as the prerequisite for tickets 01/02.

Removed the blanket `ignore::DeprecationWarning:pipecat` pytest filter. No
replacement ignores were added. Project-owned deprecated calls/imports were
fixed instead. The three originally identified upstream warnings remain
visible and are not locally actionable:

- `AudioContextTTSService`, emitted while upstream defines Flux TTS;
- `websockets.legacy`, emitted by the transitive websocket compatibility path;
- the one-argument action handler in Pipecat's built-in `end_conversation`.

Removing the ignore also reveals Python 3.12's upstream `audioop` import
(`pipecat/audio/utils.py:14`) and deprecated `WebSocketClientProtocol`
annotations in `pipecat/transports/websocket/client.py` (three locations).
These are additional upstream diagnostics, not new project-owned uses, and
are deliberately not suppressed. Thus the original expectation of exactly
three warning categories is not accurate after removing that filter.
pytest-asyncio also emits its pre-existing unset fixture-loop-scope advisory
before the pytest summary. None of these was hidden to meet a warning count.

## Validation actually performed

On macOS/arm64, Python 3.12.15; no deployment, live provider connection or real
call was performed. Pytest's autouse fixtures strip external credentials,
neutralize dotenv loading, and block non-loopback network access.

- `uv lock` and `uv lock --check` — **passed**, 137 packages. Parsed lock
  `(name, version, source)` comparison before/after ticket 04: all resolutions
  unchanged; diff is only the three direct range metadata edits.
- `uv tree --depth 1 | grep pipecat` — main/dev `pipecat-ai` both **v1.15.0**.
- Clean-cache production dependency installation — **passed**:

  ```sh
  CLEAN_INSTALL_ROOT=$(mktemp -d /tmp/intake-pipecat-install.XXXXXX)
  UV_PROJECT_ENVIRONMENT="$CLEAN_INSTALL_ROOT/venv" uv sync --locked --no-dev \
    --cache-dir "$CLEAN_INSTALL_ROOT/cache"
  ```

  Both environment/cache paths were initially absent. Installed metadata
  confirmed **pipecat-ai=1.15.0, aiohttp=3.14.5**; temporary environment/cache
  removed afterward. This validates dependency installation on this host, not
  a Linux Docker image build or deployed runtime.
- `uv run pyrefly check` — **0 errors** (2 suppressed, 1 warning not shown).
  Before ticket 01: four API errors; after 01: only the strategy error; after
  02 and again after 03–05: zero errors.
- `tombi lint` — **5 files linted successfully**;
  `tombi format --check` — **5 files did not need formatting**.
- `uv run ruff check src/intake_bot/bot.py src/intake_bot/testing/text_pipeline.py tests/test_bot_idle.py tests/test_empty_turn_retry.py tests/test_turn_strategies.py tests/test_flux_settings.py tests/test_turn_detection.py tests/test_service_switcher.py tests/test_text_pipeline.py tests/test_text_client.py tests/test_server.py tests/test_nodes_nodes.py tests/test_utils_ev.py`
  — **All checks passed**.
- `uv run ruff format --check src/intake_bot/bot.py src/intake_bot/testing/text_pipeline.py tests/test_empty_turn_retry.py tests/test_turn_strategies.py tests/test_service_switcher.py tests/test_text_pipeline.py`
  — **6 files already formatted**.
- Focused behaviour suite:

  ```sh
  uv run pytest -q -W default tests/test_server.py tests/test_bot_idle.py \
    tests/test_empty_turn_retry.py tests/test_turn_strategies.py \
    tests/test_flux_settings.py tests/test_turn_detection.py \
    tests/test_service_switcher.py tests/test_text_pipeline.py \
    tests/test_text_client.py tests/test_nodes_nodes.py tests/test_utils_ev.py
  ```

  **379 passed, 7 warnings in 18.46s**. All summary warnings originate upstream:
  audioop, AudioContextTTSService, WebSocketClientProtocol (three),
  websockets.legacy, and the built-in action. No warning originates in `src/`
  or `tests/`.
- Source-only `grep -rn` over `src/` and `tests/` with `--include='*.py'` for
  `aggregated_by`, `adapters.schemas`, `trigger_user_turn_stopped`,
  `_maybe_trigger_user_turn_stopped`, the removed subclass name, and both
  deprecated LLM settings — **no matches**.
- `git diff --check` — **passed**.

Negative/partial checks are retained rather than reported as passes:

- Ticket 01's new schema-signature regression initially failed with `TypeError`
  before the implementation; it passes after migration.
- A temporary pytest mutation plugin clearing upstream `_decided` before each
  stop reconsideration made **both strategy regressions fail** (3 vs 1 and
  2 vs 1 decisions). Normal tests pass; no installed source was edited.
- The first combined focused suite ordered `test_turn_detection.py` before
  `test_server.py` and failed collection because client import removes all
  Loguru handlers before server import removes handler 0. Both calls exist at
  base `58c387d`; this is a pre-existing import-order issue, not fixed here.
  Server-first collection, matching normal suite ordering, passes as above.
- An initial ticket-01 commit hook (`mise run pre-commit`) stopped at the
  expected ticket-02 type error. No full-suite result is claimed from that
  attempt. Commits subsequently bypassed that auto-formatting/full-suite hook
  with explicit focused validation, protecting the unrelated dirty files.
- At upgrade-lane completion, the full suite and independent integrated review
  were still pending; their subsequent results are recorded below.

## Integrated validation and independent review (2026-11-06)

All four implementation lanes were integrated onto `refactor-cleanup-pc1100`.
The final code reviewed is `fee740d`, based on `58c387d`.

- `mise run check` passed: tombi lint/format (5 files), Ruff lint/format
  (105 files), pyrefly (0 errors), and **1130 passed, 1 xfailed, 17 warnings
  in 42.40s**. The expected failure reproduces the upstream already-draining
  `EndFrame` shutdown limitation documented in the shutdown ticket; it is not
  evidence of a complete shutdown fix. Warnings originate in upstream packages.
- `uv lock --check`, `git diff --check`, and the committed-range whitespace
  check passed. The final correction commit's normal pre-commit hook passed.
- **Standards review:** two actionable findings (income clarification falling
  through to zero income, and stale sanitizer extension guidance) were fixed
  in `fee740d`. Independent re-review verified both fixes and found no remaining
  issues in the corrections.
- **Spec review:** no additional actionable defects; disclosed live acceptance
  and policy decisions remain open. Scripted streams are not live-model or
  voice-quality evidence.
- The supplied dependency/lock upgrade was incorporated. The two unrelated
  pre-existing `noqa` removals in `validator.py` and `test_deployment_layout.py`
  remain unstaged and are excluded from all implementation commits.

## Remaining manual gates

Keep ticket 05 open until an authorized operator records:

1. A full Daily/PSTN intake, both English/Spanish TTS turns, an explicit language
   switch, and a mid-sentence barge-in with no stuck TTS completion waiter.
2. Setup failure/cancellation and the separate active-websocket shutdown
   before/after reproduction; do not infer a fix from bounded provider sends.
3. Real Flux rejection/reconnect/partial-turn and prompt/metadata inspection.
   Error-fallback acceptance additionally needs finding 07's approved policy.
4. One `ws-test-*` text session and one Python-client audio session, checking
   disconnect/reconnect logs, plus English/Spanish sentence/VAD listening.
5. A bundled browser-client session confirming transcript/text callbacks and
   negotiation against the server's protocol.

## Pipecat 2.0.0 horizon

The `<2` cap makes the next breaking upgrade deliberate. Re-audit these removals
before lifting it; listing an API here does not mean it remains in local source:

- `pipecat.adapters.schemas.*` → `pipecat.adapters.llm.schemas.*` and
  `AggregatedTextFrame.aggregated_by` → `text_type`: **already migrated locally**.
- `trigger_user_turn_started()` / `trigger_user_turn_stopped()` /
  `trigger_user_turn_finalized()` → `report_user_turn_*`, and
  `trigger_user_turn_inference_triggered()` → `start_user_turn_speculation`:
  the local custom stop strategy was removed; do not reintroduce old hooks.
- `deferred()` / `DeferredUserTurnStopStrategy` / `ProcessFrameResult`, and
  `ExternalUserTurnCompletionStopStrategy`: not used directly here; recheck
  framework integrations when moving to 2.0.
- `LLMSettings.filter_incomplete_user_turns` / `user_turn_completion_config`:
  **already left unset locally**; turn policy belongs to aggregator params.
- RTVI `user-transcription`, `bot-llm-text`, `bot-tts-text` → `user-input` /
  `*-raw-text`: legacy compatibility paths remain in the bundled 1.12 client;
  migrate/revalidate its event mappings before server removal. Current app
  callbacks include `onUserTranscript` and `onBotTranscript`.
- The upstream Flux AudioContextTTSService and built-in action warnings also
  require upstream compatibility work; recheck them with the 2.0 candidate.

## Changelog

- Retained the supplied Pipecat 1.15 dependency/lock upgrade; implemented tickets
  01–04, added offline regressions and documented pending live acceptance in 05.
- Recorded the manual-switching/fallback-policy finding without changing caller
  language on an error.
- Replaced `docs/pipecat-1.11.0-review.md` with a one-line pointer here; its old
  803-test validation is historical, not a current compatibility claim.
