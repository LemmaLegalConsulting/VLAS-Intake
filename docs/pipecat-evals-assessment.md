# Pipecat Evals assessment

## Decision

**Do not connect Pipecat Evals directly to the existing Python test client or
replace the current tests with Evals.** Pipecat Evals are a useful, separate
behavioral/integration harness, but the repository is not currently compatible
with the eval transport and its existing test client exercises a different
protocol and a stronger state-level assertion.

Adopt Evals later as an optional or nightly suite after adding a dedicated eval
entry point to the bot. Keep `client/python/client.py`, `client/python/text_client.py`,
and the deterministic pytest suite as the primary workflow and correctness gate.

## What Pipecat Evals are

Pipecat v1.11 provides two related commands:

- `pipecat eval run SCENARIO.yaml --bot-url ...` connects scenarios to an
  already-running bot.
- `pipecat eval suite MANIFEST.yaml` starts one bot per run with the eval
  transport (`-t eval --port {port}`), connects the harness, and can run bots
  concurrently and repeatedly.

The suite writes per-run bot logs, harness decision logs, optional debug logs,
recordings, and machine-readable `results.jsonl`. Repetition is explicitly
supported for measuring flaky turn-taking, interruption, and tool-call behavior.

Those behaviors are implemented in the v1.11 source and release eval
instructions:

- [v1.11 release eval README](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/evals/release/README.md)
- [`pipecat eval` CLI](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/src/pipecat/cli/commands/eval.py)
- [suite manifest and runner](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/src/pipecat/evals/suite.py)

### Scripted scenarios

A scripted scenario sends fixed user turns and asserts on ordered semantic
RTVI events. It can check:

- bot/user speaking and transcription events;
- bot responses as text, LLM output, or transcribed synthesized audio;
- response latency (`within_ms`);
- function calls, names, argument subsets, and LLM-judged call criteria;
- interruptions and absence of duplicate output; and
- v1.11 turn-completion markers.

The scenario can be text-only or audio. Text mode sends RTVI `send-text` and
skips bot TTS; audio mode synthesizes the harness caller's turns and locally
transcribes the bot's audio. The audio harness therefore tests an end-to-end
Pipecat audio pipeline, but it does not reproduce a Daily/PSTN media path.

Source: [`src/pipecat/evals/script.py`](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/src/pipecat/evals/script.py).

### Simulated scenarios

A simulation gives an LLM persona a character and goal. The persona conducts
the call and ends it, while a judge evaluates the complete conversation. It can
also measure reply latency, duration, words, turn count, or the expected set of
function calls.

This is useful for broad conversational behavior, but it is probabilistic. The
judge sees bot tool-call names and arguments, not tool results. It is therefore
not a substitute for checking the repository's persisted intake state or the
results of service-area/eligibility validators.

Source: [`src/pipecat/evals/simulation.py`](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/src/pipecat/evals/simulation.py).

## Compatibility findings

### The current local WebSocket path is a different wire protocol

The repository's local server is [`server.py`](../server.py). It:

1. accepts a custom first-frame JSON metadata handshake;
2. creates `FastAPIWebsocketTransport`; and
3. uses `ProtobufFrameSerializer`.

The Python client in [`client/python/client.py`](../client/python/client.py)
implements that same protocol. It also uses 8 kHz audio, Deepgram Flux STT,
Deepgram TTS, Azure caller generation, a silence mixer, and an interim
transcription finalizer. This is intentionally close to the repository's
telephony-style audio path.

Pipecat Evals instead connect to a bot's `EvalTransport`, a separate
single-client WebSocket speaking JSON RTVI messages through `EvalSerializer`.
The harness expects the bot to expose RTVI events such as `bot-llm-text`,
`bot-tts-text`, and `function-call`; it does not send the repository's metadata
handshake or protobuf stream.

Sources:

- [repository WebSocket server](../server.py)
- [repository Python client](../client/python/client.py)
- [Pipecat eval transport](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/src/pipecat/evals/transport.py)
- [Pipecat eval serializer](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/src/pipecat/evals/serializer.py)

Consequently, pointing `pipecat eval run` at `ws://localhost:8765/ws` would
not be a supported integration and would not test the current client/server
contract.

### The bot does not currently select `EvalTransport`

The production entry point is [`src/intake_bot/bot.py`](../src/intake_bot/bot.py).
Its `bot(runner_args)` path handles Daily/Pipecat Cloud and constructs a
`DailyTransport` for the non-dial-in runner path. It does not branch on
`EvalRunnerArguments` or call Pipecat's `create_transport()` for eval sessions.

Pipecat's v1.11 runner invokes a bot started with `-t eval` using
`EvalRunnerArguments`; the normal integration pattern is for the bot to call
`create_transport()` with `EvalTransportParams`. The eval transport also needs
RTVI support in the pipeline worker so the harness can observe the events. The
repository currently creates its worker with `enable_rtvi=False`, which is
appropriate for the custom local server but not for the eval wire.

Sources:

- [Pipecat runner eval entry point](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/src/pipecat/runner/run.py)
- [Pipecat runner transport factory](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/src/pipecat/runner/utils.py)
- [Pipecat `EvalRunnerArguments`](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/src/pipecat/runner/types.py)
- [Pipecat worker RTVI setup](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/src/pipecat/pipeline/worker.py)
- [Pipecat v1.11 eval bot example](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/evals/turn-completion/bot.py)

### The existing scenarios assert a different contract

[`client/python/scripts.yml`](../client/python/scripts.yml) contains adaptive
caller prompts plus detailed expected intake state. The client lets the bot
ask dynamic questions, has an LLM caller answer from the scenario facts, then
validates the final state with [`TestRunner`](../client/python/test_manager.py).
That validator checks normalized addresses, phone numbers, names, eligibility,
income, assets, and other domain state.

Pipecat scripted scenarios use predetermined turns and event expectations.
Simulations use a free-running persona and a natural-language success judge.
Neither directly consumes `scripts.yml`'s `expected_state`, and the eval judge
cannot see the final internal `FlowManager.state` unless the application exposes
that state as an event or artifact.

The separate [`client/python/text_client.py`](../client/python/text_client.py)
runs `TextSession` in process. It avoids WebSocket, STT, TTS, and network audio
while retaining the real FlowManager, node functions, state transitions, and
state validator. Pipecat Evals cannot be attached to that in-process session
without building a new adapter, and doing so would not provide a benefit over
its existing tests.

## Relative strengths

| Concern | Pipecat Evals | Existing repository clients/tests |
| --- | --- | --- |
| RTVI event ordering and response latency | Strong | Not the primary assertion |
| Function-call names and argument subsets | Strong | State validation catches resulting state, not every wire event |
| Barge-in, duplicate output, turn markers, repeated flakiness | Strong | Possible through the audio client, but not first-class assertions |
| Actual repository WebSocket metadata/protobuf contract | No | Strong (`client.py` + `server.py`) |
| 8 kHz Deepgram Flux/TTS integration | Only after an eval adapter, and with a different transport | Stronger today (`client.py`) |
| Full intake state and domain normalization | Not built in | Strong (`TestRunner` and `TextSession`) |
| Deterministic, no-network regression tests | No | Strong (pytest and scripted text pipeline) |
| Broad conversational quality | Simulation can help | Caller scripts provide workflow coverage, but not a judge score |
| Daily/PSTN behavior | No; eval transport is local | Requires the existing/live smoke path |

## Recommended adoption plan

1. **Keep the current test layers unchanged.** Continue using pytest for
   deterministic node/FlowManager behavior, `text_client.py` for full workflow
   state validation, and `client.py` for the local 8 kHz WebSocket/provider
   smoke path.
2. **Do not make Pipecat Evals a pytest dependency or CI gate yet.** They need a
   running bot, provider credentials, and (for the default judge/audio path)
   local models or additional services. The simulation and LLM-judge results
   are not deterministic enough for the current correctness gate.
3. **If transport-level coverage is desired, add a separate eval target.** First
   refactor the bot's transport selection so `EvalRunnerArguments` creates an
   `EvalTransport` while Daily and the custom `server.py` path remain unchanged.
   Enable RTVI only for that path and keep the eval-specific function-call
   report settings explicit.
4. **Treat Evals as behavioral coverage, not state validation.** Add short,
   synthetic scripted scenarios for language selection, phone type, a couple of
   representative node transitions, function-call arguments, interruptions,
   and response timing. Keep `expected_state` validation in the repository
   client or a dedicated post-run validator.
5. **Run audio evals selectively.** They can detect TTS/STT/turn-taking and are
   a good follow-up to the Pipecat 1.11 resampler/VAD review, but they exercise
   the eval WebSocket and harness audio path rather than Daily/PSTN. Continue
   to run the existing client and a live Daily/WebSocket smoke test for that
   provider path.
6. **Isolate side effects before enabling suite concurrency.** The bot's
   `on_pipeline_finished` handler persists state and invokes LegalServer save
   logic. An eval suite must use synthetic data and per-run IDs, and must avoid
   external legal-record writes or shared state-file races.

If a single command is eventually wanted, the safe shape is an orchestration
script that runs the Pipecat eval suite for event/latency assertions and then
runs the repository's state validator against each run's isolated state
artifact. It should not make Pipecat's harness drive the existing
`client.py`, because that would combine two caller/session protocols and blur
which layer failed.

## Sources consulted

All Pipecat behavior above was checked against the v1.11.0 tag rather than a
moving branch:

- [v1.11.0 release notes](https://github.com/pipecat-ai/pipecat/releases/tag/v1.11.0)
- [release eval documentation](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/evals/release/README.md)
- [scripted scenario format](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/src/pipecat/evals/script.py)
- [simulation scenario format](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/src/pipecat/evals/simulation.py)
- [eval session and transport implementation](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/src/pipecat/evals/session.py)
- [eval suite implementation](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/src/pipecat/evals/suite.py)
- [runner transport factory](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/src/pipecat/runner/utils.py)
- [eval transport implementation](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/src/pipecat/evals/transport.py)
- [eval serializer implementation](https://github.com/pipecat-ai/pipecat/blob/v1.11.0/src/pipecat/evals/serializer.py)

Repository files reviewed:

- [`server.py`](../server.py)
- [`src/intake_bot/bot.py`](../src/intake_bot/bot.py)
- [`client/python/client.py`](../client/python/client.py)
- [`client/python/text_client.py`](../client/python/text_client.py)
- [`client/python/scripts.yml`](../client/python/scripts.yml)
- [`client/python/test_manager.py`](../client/python/test_manager.py)
- [`src/intake_bot/testing/text_pipeline.py`](../src/intake_bot/testing/text_pipeline.py)
- [`README.md`](../README.md)
