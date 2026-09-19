# Guided replay harness, cross-stack benchmark, and rollout gates

Status: needs-info

## Context

`scripts/benchmark_phone_llm.py` now has guided cases (receivers, no-one,
packet, Social Security clarification, assets presence, correction). Raw
PhoneLLM validity is 0% on several bounded cases (boolean, no-one, packet,
assets presence), which is why the deterministic gate exists. There is no
committed live/replay harness for full guided conversations and no pass/fail
thresholds.

PhoneLLM will eventually run on a different serving stack, so this ticket also
covers verifying the portability path (`OPENAI_COMPATIBLE_*` variables, markup
recovery) on that stack.

## Work

- Commit a live guided-conversation smoke script (the temporary scripts used
  during hardening) under `scripts/` or behind a pytest marker.
- Run the benchmark against at least one alternative serving stack using
  `OPENAI_COMPATIBLE_*` env vars and record the results in the repo.
- Define rollout gates from observed data: completion rate, reprompts, false
  confirmations, fallbacks, latency (TTFB and total), tool-call validity.
- Compare guided vs legacy vs Azure on the same scenarios before a production
  rollout decision.

## Acceptance criteria

- Replay results for each configuration are recorded in the repo (for example
  under `docs/`).
- Thresholds are documented and enforced, or there is a controlled-call
  checklist.
- No production rollout decision without the comparison.

## References

- Spec: "Use the existing PhoneLLM benchmark/replay capability to measure ...
  for representative guided cases."
- `scripts/benchmark_phone_llm.py`
- `docs/phonellm-hardening-plan.md`
- `.env.dist` (`OPENAI_COMPATIBLE_*`)

Transport status (fixed in `cc367f6`): the audio websocket caller-simulation
client now connects and runs. Three problems were fixed:

- ws-test Flux defaults set `eot_threshold=0.3`, which Deepgram rejects (valid
  range 0.5..1.0); the server STT websocket no longer returns HTTP 400.
- The client created its input audio queue only in `start()`, so server audio
  arriving during `setup()` raised AttributeError; the queue is now created
  lazily in `on_message`.
- The client validated state before the server persisted it, reporting
  `call_id_not_found`; it now waits up to 15s for the call id.

Audio caller simulation (accepted as out of scope for this effort): a full
audio run of `vicky_guided` does not complete. The transcript shows the bot's
own speech being transcribed back as caller input and a "Thank you" / "You're
welcome" politeness loop, then the bot's fallback "I'm sorry, I'm not able to
help with that." Bot-to-bot audio with STT/TTS is known not to work well for
this use case, which is why `client/python/text_client.py` was added.

Use these paths instead:

- `client/python/text_client.py` for automated real-PhoneLLM scenario runs
  (real PhoneLLM service, FlowManager, and node functions with an Azure
  caller). The `vicky_guided` scenario passes there in 28 turns.
- The Vite client for hands-on manual audio testing.

Do not re-invest in the audio caller simulator; keep the transport fixes from
`cc367f6` and move on.
