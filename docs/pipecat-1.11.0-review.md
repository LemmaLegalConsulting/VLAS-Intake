# Pipecat v1.11.0 compatibility review

Reviewed the official [v1.11.0 release](https://github.com/pipecat-ai/pipecat/releases/tag/v1.11.0) and the v1.10.0-to-v1.11.0 source changes against this repository's Pipecat usage.

## Result

The lockfile already resolves `pipecat-ai==1.11.0` and `pipecat-ai-prebuilt==1.2.1`. The project requirement is now also raised to `>=1.11.0` in `pyproject.toml`, so a fresh lock/install cannot silently fall back to 1.10.x.

No application source compatibility fix is required.

## Relevant release changes

- **Output audio resampling:** v1.11.0 adds explicit resampler flush/reset handling and fixes speech being dropped when TTS pauses between chunks ([release PR #5386](https://github.com/pipecat-ai/pipecat/pull/5386), [source](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/src/pipecat/transports/base_output.py)). This is directly relevant to the bot: it uses Flux TTS and an 8 kHz output pipeline. The fix is upstream; no local workaround is needed.
- **VAD activity throttling:** the release fixes `speech_activity_period` being ignored ([PR #5805](https://github.com/pipecat-ai/pipecat/pull/5805)). The Python test client uses Silero VAD, so it benefits automatically.
- **Async tools and tool timeouts:** the release changes deferred-result handling and keeps async tool deadlines armed across intermediate results ([PR #5820](https://github.com/pipecat-ai/pipecat/pull/5820), [PR #5760](https://github.com/pipecat-ai/pipecat/pull/5760)). This bot's FlowManager functions use Pipecat's default interruptible/synchronous registration and do not opt into async tool execution or tool timeouts, so no behavior change is required.
- **Deepgram Flux:** the endpoint change is documentation-only in the v1.10-to-v1.11 source comparison; this project already uses `wss://api.deepgram.com/v2/listen` by default. The expanded Flux TTS speed range is unused because this project does not set `speed`.
- **Runner UI / eval changes:** the runner's prebuilt UI update and eval deprecations do not affect this repository's custom TypeScript client or runtime code. The repository does not use the deprecated eval APIs.
- **Regional language resolution:** the changed providers are not used here; the project's Deepgram services are unaffected.

The local `SilenceMixer` remains necessary for the separate websocket test setup because it keeps Flux STT supplied with continuous silence; that is distinct from the upstream TTS-chunk resampling fix.

## Validation

- `uv lock --check` — passed
- `uv run pytest -q` — **803 passed**

A live Daily/PSTN or websocket provider smoke test is still recommended after deployment because the automated suite does not connect to Deepgram, Daily, or the configured LLM service.
