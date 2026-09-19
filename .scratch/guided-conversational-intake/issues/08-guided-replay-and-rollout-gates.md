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
