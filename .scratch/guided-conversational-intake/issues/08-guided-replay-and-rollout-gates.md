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

Blocking infrastructure note (ticket 12): the audio websocket caller-simulation
client (`client/python/client.py`) is currently broken for every scenario with
`AttributeError ('WebsocketClientInputTransport' object has no attribute
'_audio_in_queue')`, and the server's Deepgram Flux STT connection is rejected
with HTTP 400. Until that is fixed, use `client/python/text_client.py` for
real-PhoneLLM scenario runs; it exercises the real PhoneLLM service, FlowManager,
and node functions with an Azure caller. The `vicky_guided` scenario is the
first guided-flow example.
