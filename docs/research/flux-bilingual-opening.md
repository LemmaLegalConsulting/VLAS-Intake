# Flux TTS bilingual opening lines: voice options for fixed EN/ES prompts

Question: what is the best way to give the fixed English and Spanish opening lines different Deepgram Flux TTS voices, staying inside Flux TTS, and is "two TTS services" the answer rather than LLM-generated text?

Scope: read-only research. Checked the working tree, the installed Pipecat wheel (1.17.0, byte-identical to tag [v1.17.0](https://github.com/pipecat-ai/pipecat/blob/v1.17.0/src/pipecat/services/deepgram/flux/tts_base.py)), the sibling checkout, and first-party Deepgram docs (accessed 2026-11-25). No runtime changes, no production credentials, no live `/v2/speak` or batch calls — every provider claim below is documentation, not measurement.

The sibling `/Users/jack/Lemma/vlas/pipecat` working tree is *behind* the tag (`git merge-base --is-ancestor HEAD v1.17.0` is true), so code references here cite the v1.17.0 tag, which is byte-identical to the wheel in the project's `.venv` (verified with `diff`).

## What the intake bot does today

One Flux TTS service per call, one voice, and the Spanish opening line is synthesized by the English voice:

- [bot.py:1220-1224](../../src/intake_bot/bot.py): a single `DeepgramFluxTTSService` built from `get_deepgram_tts_voice()`.
- [utils/ev.py:52-57](../../src/intake_bot/utils/ev.py): the only voice knob, `DEEPGRAM_TTS_VOICE`, default `flux-alexis-en` (mirrored in [.env.dist:21-22](../../.env.dist) and [README.md:21](../../README.md), which calls it a "Single multilingual Flux TTS voice").
- [nodes/nodes.py:535-553](../../src/intake_bot/nodes/nodes.py): `_speak_language_selection_prompt` queues `initial_greeting`, then the English question, waits for each `TTSStoppedFrame`, and queues the Spanish question only if the caller has not barged in (the check is at [line 550](../../src/intake_bot/nodes/nodes.py)).
- [nodes/nodes.py:1157-1173](../../src/intake_bot/nodes/nodes.py): `record_language` narrows Flux **STT** for the chosen language and stores `flow_manager.state["tts_voice"]`, but never changes the TTS voice.
- [data/node_prompts.yml:4,36,38](../../src/intake_bot/data/node_prompts.yml): the three fixed lines (48 + 49 + 43 = 140 characters total).
- [tests/test_nodes_nodes.py:413-422](../../tests/test_nodes_nodes.py) pins today's behaviour: after a Spanish choice, `tts_voice` is still `flux-alexis-en`.

So the "multilingual voice" premise is an assumption in this repo, not a documented Flux capability (see next section). Nothing in the code routes language to TTS.

## What Deepgram documents about Flux voices

**Voice identity is the model string, per language.** `flux-{voice}-{language}`, e.g. `flux-alexis-en` or `flux-desislava-bg`; "the language code at the end of the model string selects the language" ([quickstart → Model naming](https://developers.deepgram.com/docs/flux-tts/quickstart#model-naming), [voices](https://developers.deepgram.com/docs/flux-tts/voices)). The catalog is organised per language: English voices plus 41 other languages, including 19 Spanish voices — nine female (`flux-aina-es`, `flux-carmen-es`, `flux-cecilia-es`, `flux-fernanda-es`, `flux-fiorella-es`, `flux-pilar-es`, `flux-patricia-es`, `flux-valentina-es`, `flux-ysabel-es`) and ten male. Spanish is not marked Early Access and does have text normalization.

**No cross-language voice is documented.** `/docs/flux-tts/voices` never claims a voice speaks outside its language code, and the bilingual guidance is explicit ([Multilingual Voice Agents → Pick your TTS model](https://developers.deepgram.com/docs/multilingual-voice-agent#pick-your-tts-model)):

| Situation | Documented choice |
| --- | --- |
| "Agent that speaks one language per session…" | "Deepgram Flux TTS voice for that language" … "Pick a voice whose language matches your prompt and greeting." |
| "Bilingual English/Spanish agent" | "Deepgram Aura codeswitching voice" (`aura-2-aquila-es`, `-carina-es`, `-diana-es`, `-javier-es`, `-selena-es`) |
| Any other mix | Cartesia / OpenAI / ElevenLabs with `language: "multi"` |

Because this task fixes the provider to Flux, only the first row is available: **one Flux voice per language, chosen when opening a socket**. Aura cannot be mixed in (Aura is served only on `/v1/speak`; `/v2/speak` requires a `flux-*` model — [migrating](https://developers.deepgram.com/docs/flux-tts/migrating)).

**You cannot change voice on an open Flux socket.** `model` is a connection query parameter and is required ([quickstart → Connection query parameters](https://developers.deepgram.com/docs/flux-tts/quickstart#connection-query-parameters)); the only mid-stream control is `Configure`, and it "adjusts `speed` only" ([client messages → Configure](https://developers.deepgram.com/docs/flux-tts/client-messages#configure), [feature overview](https://developers.deepgram.com/docs/flux-tts/feature-overview#interruption--control)). Pipecat encodes exactly that: `DeepgramFluxTTSSettings` keeps `model` in sync with `voice` and `_update_settings` disconnects and reconnects for any changed field outside `_CONFIGURE_FIELDS = {"speed"}` ([tts_base.py:96, 265-298 at v1.17.0](https://github.com/pipecat-ai/pipecat/blob/v1.17.0/src/pipecat/services/deepgram/flux/tts_base.py)). The shipped example says it outright and switches voice with `TTSUpdateSettingsFrame(delta=Settings(voice="flux-cole-en"))`: "Voice and expressivity are fixed for the life of a connection, so these reconnect" ([examples/update-settings/tts/tts-deepgram-flux.py](https://github.com/pipecat-ai/pipecat/blob/v1.17.0/examples/update-settings/tts/tts-deepgram-flux.py)).

**What a reconnect costs.** "New connection — Yes — each session starts fresh" for cross-turn acoustic state ([cross-turn context](https://developers.deepgram.com/docs/flux-tts/context)); plus a TLS+WebSocket handshake to `api.deepgram.com` (unmeasured here). Sessions are also capped at 1 hour with a 60 s inactivity close (`NET-0004`) ([feature overview → session limits](https://developers.deepgram.com/docs/flux-tts/feature-overview#session-limits)), so long calls already reconnect at least once; the Pipecat service reconnects on demand in `run_tts` when the transport is gone ([tts_base.py:340-362 at v1.17.0](https://github.com/pipecat-ai/pipecat/blob/v1.17.0/src/pipecat/services/deepgram/flux/tts_base.py)).

**Batch transport is documented for exactly this kind of text.** `POST /v2/speak` with `model=flux-{voice}-{language}` exists to "pre-generate fixed audio — IVR prompts, notifications, audiobook lines — where the whole text is known up front" ([batch](https://developers.deepgram.com/docs/flux-tts/batch), [batch vs streaming](https://developers.deepgram.com/docs/flux-tts/batch-vs-streaming)). It serves the same voices and accepts `encoding=linear16`, `container=wav`, `sample_rate=8000`, `speed`, `expressivity`, `normalize_volume` — the exact shape this pipeline plays (8 kHz mono, `PipelineParams(audio_out_sample_rate=8000)`, [bot.py:1298-1305](../../src/intake_bot/bot.py)).

**Limits and cost.** Flux TTS streaming concurrency on Pay as You Go: 45 concurrent requests on global/US, **5** on EU/AU/IN (Growth: 60 and 5) ([API rate limits](https://developers.deepgram.com/reference/api-rate-limits)). Price: **$0.045 / 1,000 characters** PAYG ($0.0405 Growth) ([pricing](https://deepgram.com/pricing)). The three opening lines cost ≈ $0.0063 per call; the Spanish line alone ≈ $0.0019 per call.

## Three ways to get two voices, plus the baseline

All three keep the text fixed in [node_prompts.yml](../../src/intake_bot/data/node_prompts.yml) — the text source and the voice routing are independent axes (see the note on LLM text below).

Tradeoff legend: latency = added latency at the switch, sockets = concurrent Flux TTS sessions per call, code = production surface to change.

| | 1. One socket, switch voice | 2. Two TTS services | 3. Pre-rendered clips (batch) | 4. Baseline: one voice |
| --- | --- | --- | --- | --- |
| Mechanism | `TTSUpdateSettingsFrame(delta=Settings(voice=…))` → Pipecat disconnects + reconnects | `ServiceSwitcher([tts_en, tts_es])` + `ManuallySwitchServiceFrame` | Offline batch render, ship WAV, push `TTSAudioRawFrame`/`TTSTextFrame`/`TTSStoppedFrame` | Nothing changes |
| Latency at switch | One handshake, once per switch (in an inter-prompt gap the flow already waits through) | None if the target socket is still alive (60 s idle cap) | None — clip is in memory | None |
| Sockets per call | 1 | Up to 2 (confirm how idle sockets count toward the account limit) | 1 | 1 |
| Acoustic state | Reset at each switch (irrelevant for turn 2-3 of a call) | Each voice keeps its own history | Not applicable | Continuous |
| Code | Voice config and ordered updates in the prompt and language-selection handlers | Pipeline restructure to `ParallelPipeline`, switch plumbing into node actions, error/idle semantics to re-verify | Asset pipeline (`dg speak` job), loader, context/transcript parity work, Docker asset copy | 0 |
| Provider support | Documented ("these reconnect"), shipped example | Supported by Pipecat, not a Deepgram-documented pattern | Documented use case for batch | **Undocumented** for Spanish text |
| Interruption | Unchanged: barge-in `Interrupt`s the live socket | Unchanged per active socket; must confirm the switch happens between utterances | Clip frames are interruptible, but the `TTSStoppedFrame`/context side effects must be reproduced by hand | Unchanged |
| Recurring TTS cost | Same as today | Same as today | ~$0.0019/call less | Same as today |

### 1. One socket, switch voice (recommended)

Queue `TTSUpdateSettingsFrame(delta=DeepgramFluxTTSService.Settings(voice=<es voice>))` between the English and Spanish opening lines, and again in `record_language` for the chosen language. The `_speak_language_selection_prompt` handler already serialises on `TTSStoppedFrame` and already checks for barge-in between the two prompts ([nodes.py:535-553](../../src/intake_bot/nodes/nodes.py)), so the switch lands in an existing pause, after the caller has heard the English question and after the "did they barge in?" check — queue it after that check, or the call pays a reconnect for a prompt it then skips.

`_update_settings` runs inline in the TTS service's frame-processing task, so the subsequent speak frame is handled after the reconnect attempt. Wait for the prior utterance's downstream completion before changing voices, and bound that wait so a reconnect failure or interrupted utterance can't stall intake. Explicitly select English before the optional welcome and English question on every invocation: the same action runs again on retry, when the previous voice can still be Spanish. On the no-retry path there are at most two switches: EN → ES for the opening line, then ES → EN if the caller picks English; selecting Spanish is a no-op if ES is already active.

Between the switch and the chosen-language body, the caller hears one voice at a time; after `record_language`, the whole call runs on the chosen language's voice, which is what the docs prescribe.

### 2. Two TTS services behind `ServiceSwitcher`

`ServiceSwitcher` is a `ParallelPipeline` of active-gated branches, so both services get `StartFrame` and both `setup()` calls connect: up to two open Flux sessions per call, with two sockets to supervise. Deepgram publishes limits in concurrent requests; verify how idle sockets count before sizing. Switching needs `ManuallySwitchServiceFrame(service=…)` queued from the flow ([service_switcher.py:247-300 at v1.17.0](https://github.com/pipecat-ai/pipecat/blob/v1.17.0/src/pipecat/pipeline/service_switcher.py), [frames.py:3200 at v1.17.0](https://github.com/pipecat-ai/pipecat/blob/v1.17.0/src/pipecat/frames/frames.py#L3200)).

Gains over option 1: the second voice is already warm, so the opening-line switch costs nothing. Costs: a pipeline restructure around the `tts` slot; per-utterance routing decisions leaking into node code; and the 60 s inactivity close means the reserved socket is dead anyway by the time anything but the second opening line needs it — the reconnect fallback then runs inside `run_tts`, at the worst possible moment (mid-turn), canceling the benefit for every later utterance. Inactive-service errors are swallowed by the switcher unless they are fatal ([`ServiceSwitcher.push_frame`](https://github.com/pipecat-ai/pipecat/blob/v1.17.0/src/pipecat/pipeline/service_switcher.py)), and whether a `NET-0004` idle close arrives non-fatal is unverified from docs. For three fixed lines this is the most machinery for the least benefit.

### 3. Pre-rendered clips from the batch endpoint

Render the Spanish line once with `POST /v2/speak?model=flux-valentina-es&encoding=linear16&container=wav&sample_rate=8000`, check the WAV into `src/intake_bot/data/` (the Dockerfile copies `./src` wholesale, so Pipecat Cloud picks it up), and play it instead of synthesizing: no handshake, no per-call character cost, deterministic audio, and the clip is reused by the retry path (`post_context_actions` re-runs the same prompt).

The catch is parity. A cached clip has to reproduce what `TTSSpeakFrame` does today, or the flow breaks:

- `_queue_tts_frame_and_wait` blocks until a `TTSStoppedFrame` reaches downstream ([nodes.py:510-521](../../src/intake_bot/nodes/nodes.py)); a clip that pushes only audio hangs the language-selection step.
- The prompt's text reaches the LLM's assistant context through the TTS service's `TTSContext(append_to_context=True)` + `LLMAssistantPushAggregationFrame` ([tts_service.py:1497-1501 and 1630-1646 at v1.17.0](https://github.com/pipecat-ai/pipecat/blob/v1.17.0/src/pipecat/services/tts_service.py)); `_finish_tts_context` is a no-op for an unknown `context_id`, so a hand-pushed `TTSStoppedFrame` silently loses that turn from context unless the text is appended separately.
- Bot-speaking tracking keys off `TTSAudioRawFrame` specifically — a plain `OutputAudioRawFrame` does not set `_tts_audio_received` ([base_output.py:895-935 at v1.17.0](https://github.com/pipecat-ai/pipecat/blob/v1.17.0/src/pipecat/transports/base_output.py#L895-L935)) — so the clip should be `TTSAudioRawFrame`, not the `OutputAudioRawFrame` used in the sound-effects example.

The offline text pipeline's TTS double is the checklist for parity: `TTSStartedFrame` → `TTSTextFrame` → `TTSStoppedFrame` → `LLMAssistantPushAggregationFrame` when `append_to_context` ([testing/text_pipeline.py:225-245](../../src/intake_bot/testing/text_pipeline.py)). Also: every prompt edit needs a re-render, and the asset has to survive deploy packaging.

### 4. Baseline: keep one voice for both languages

Cheapest, and it is what ships today. It is also the only option the docs do not support: nothing documents `flux-alexis-en` reading Spanish, and the bilingual guidance pairs the voice's language with the prompt's. If the goal is "the Spanish opening line should not be an English voice reading Spanish", the baseline is the problem statement, not an option — but it is worth an offline listen (batch render + play, no live calls) before assuming the current audio is unacceptable.

### Note on "two TTS rather than LLM-generated text"

These are orthogonal. The opening lines are already fixed YAML strings spoken via `TTSSpeakFrame`; no LLM participates today, so "LLM-generated text" would only add latency and wording variance to a compliance-sensitive greeting. Voice routing (options 1-3) and text source are separate decisions, and every option above keeps the fixed text.

## Recommendation

Ship option 1: one Flux TTS service, `DEEPGRAM_TTS_VOICE_ES` (default some Spanish catalog voice, e.g. `flux-valentina-es` or `flux-carmen-es` — audition before picking), one `TTSUpdateSettingsFrame` before the Spanish opening line, one in `record_language` for the chosen language, and no second service.

Why: it is the only option that stays inside the documented Flux contract with a code change measured in lines, it keeps one socket and today's concurrency headroom, it puts the one unavoidable handshake in a gap the flow already waits through, and it fixes the Spanish body of the call too — which option 3 alone does not, and option 2 only does by paying for a second socket. Option 2 buys nothing that survives the 60 s idle close; option 3 can eliminate the inter-prompt handshake if it makes an audible pause, but it costs an asset pipeline and a context/transcript parity checklist for ~$0.002 per call.

Concrete seams (not changed here):

1. [utils/ev.py](../../src/intake_bot/utils/ev.py): `get_deepgram_spanish_tts_voice()` next to `get_deepgram_tts_voice()`, with a language→voice default and the same blank-means-default handling.
2. [nodes/nodes.py `_speak_language_selection_prompt`](../../src/intake_bot/nodes/nodes.py): select English before the welcome/question (including on retries), then queue the ES voice update after `_language_prompt_was_interrupted`, immediately before the Spanish `TTSSpeakFrame`.
3. [nodes/nodes.py `record_language`](../../src/intake_bot/nodes/nodes.py): queue the chosen language's voice when it differs from the current one, and keep `flow_manager.state["tts_voice"]` truthful (it is asserted in [test_nodes_nodes.py:346,422](../../tests/test_nodes_nodes.py)).
4. [.env.dist](../../.env.dist) + [README.md](../../README.md): document the second variable; the Pipecat Cloud secret set (`vlas-intake-bot-secrets-lemma` in [pcc-deploy.toml](../../pcc-deploy.toml)) needs the value added.
5. Tests: frame order (EN prompt → voice update → ES prompt), no update when the caller barges in, no update when EN and ES voices are configured equal, and the post-choice voice in `record_language` — all offline, mirroring the existing `_queue_tts_frame_and_wait` tests.

Things to measure before shipping, because docs cannot answer them: reconnect wall-clock on the production network (time `_connect` with a dev key); whether the handshake pause is audible between the two opening lines; and whether `flux-alexis-en` reading Spanish is actually bad enough to justify any of this.

## Caveats and open questions

- **Two people, not one bilingual person.** The Flux catalog has no documented EN/ES persona pairing; the Spanish table lists only name and gender (no accent or character descriptors), so "Alexis in Spanish" does not exist as a product. Callers will hear voice A for the English greeting and voice B for the Spanish question, then voice B (or A) for the rest of the call. If persona continuity across the language switch is a hard requirement, Deepgram's documented answer is the Aura-2 codeswitching voices, which this constraint excludes ([multilingual voice agents](https://developers.deepgram.com/docs/multilingual-voice-agent#deepgram-aura-codeswitching-englishspanish)).
- **Doc/code discrepancy on `speed`.** Deepgram documents `speed` as `0.5`-`1.5` in `0.05` steps and warns that unsupported model/language combinations return `SPEED_NOT_SUPPORTED`; the installed 1.17.0 docstring agrees, while the sibling checkout's older source says `0.85`-`1.15`. The repo sets no `speed` today — do not add one as part of a voice change.
- **`expressivity` and `normalize_volume` are connect-time.** Changing either reconnects too ([tts_base.py:96, 265-298](https://github.com/pipecat-ai/pipecat/blob/v1.17.0/src/pipecat/services/deepgram/flux/tts_base.py)). `normalize_volume` defaults to `true`, which is what keeps the two voices at comparable loudness; leave it alone.
- **A switch must never overlap an open utterance.** `_update_settings` disconnects immediately; audio the server had not yet sent for an in-flight turn would be lost. The repo's `TTSStoppedFrame` waits make that safe today, and the switch must stay behind them.
- **Long calls reconnect anyway.** The 1-hour session cap and 60 s inactivity close mean reconnect handling is already load-bearing; a voice switch adds one more reconnect of the same kind, not a new failure mode, but a failed reconnect at call start is caller-visible.
- **Concurrency math for option 2.** If both open sockets count toward the published five-concurrent-request limit in EU/AU/IN, that would allow only two calls with both sockets open. Verify quota accounting and the deployment endpoint rather than treating this as a measured capacity limit.
- **Nothing here was heard.** Whether the reconnected Spanish prompt is too abrupt, and whether today's `flux-alexis-en`-reading-Spanish is unacceptable, need an offline batch render and a listen — no live audio calls were made for this note.

Verification scope: static reading of the working tree, installed Pipecat 1.17.0, the sibling checkout at tag v1.17.0, and Deepgram's developer docs and pricing page. No `/v2/speak` call, no tests run against providers, no runtime files touched.
