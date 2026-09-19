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

Remaining audio-run blocker (caller simulation, not transport): a full audio
run of `vicky_guided` does not complete. The transcript shows the bot's own
speech being transcribed back as caller input and a "Thank you" / "You're
welcome" politeness loop, then the bot's fallback "I'm sorry, I'm not able to
help with that." The caller simulator's echo detection is weaker on STT text
than on the generated text, and the name step is sensitive to truncated
transcripts. Until that is improved, use `client/python/text_client.py` for
real-PhoneLLM scenario runs (it exercises the real PhoneLLM service,
FlowManager, and node functions with an Azure caller); the `vicky_guided`
scenario passes there in 28 turns. Fixing the audio caller simulation is part
of this ticket before controlled calls and rollout gates.
