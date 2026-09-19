# Record multiple income sources from one caller answer

Status: resolved

## Context

The guided interview recorded one source per `record_income_source` call. A
caller who said "she gets $400 SSI and $200 food stamps" recorded the first
packet, then the "any other income?" question asked for the rest, adding an
unnecessary turn when extraction was unambiguous.

## Decision

Emit one `record_income_source` call per source in the same turn instead of
adding a list argument or a `record_income_sources` tool. Reasons:

- Pipecat's FlowManager stores only the last returned transition and executes
  it once after all function calls complete, so multiple calls in one turn
  are safe and the caller hears the follow-up question exactly once.
- A list-of-objects argument is the nested shape the spec warns can corrupt
  financial drafts when malformed; per-source calls keep every packet flat.
- The model path already supports multiple tool calls per response, so only
  the deterministic gate needed the change.

## Acceptance criteria

- [x] Unit tests: two/three clauses in one answer are all parsed, including
  mixed periods.
- [x] End-to-end test: one caller turn records two sources and the summary
  shows both.
- [x] No duplicate entries when the same source repeats later (`add_entry`
  already replaces same category/person; covered by existing tests).
- [x] Social Security clarification still takes precedence over multi-packet
  parsing.

## Comments

Implemented in commit `9d5a8cd`:

- `_income_packets_value` splits the answer into clauses (same split as the
  legacy parser) and parses one packet per clause; `_income_packet_value` is
  now the first packet of that parse.
- `_deterministic_function_requests` returns one call per packet;
  `_process_context` runs them in a single `run_function_calls` batch.
- The `record_income_source` prompt asks the model to call the function once
  per source in the same turn.

Tests: multi-clause parsing, mixed periods, Social Security clarification,
the multi-request gate, and a PhoneLLM TextSession conversation that records
SSI + Food Stamps in one turn, gets one follow-up question, and commits a
two-source listing. Live PhoneLLM run confirmed the same, including the
single "Do you receive any other income or benefits?" question.

## References

- `src/intake_bot/nodes/nodes.py` (`record_income_source`)
- `src/intake_bot/bot.py` (`_income_packets_value`,
  `_deterministic_function_requests`)
- `src/intake_bot/data/node_prompts.yml` (`record_income_source`)
- Spec: "give an income source, amount, and frequency together"

Real-program verification (ticket 12, commit `dec318b`): a caller answer with
one complete packet and one incomplete packet ("$1,200 a month from my job and
I don't know how much child support I get") records the complete packet, keeps
the flow on the source step for the missing detail, and commits both the known
source and `Income Not Provided`. That run also exposed and fixed two bugs:
guided error results were not JSON-serializable, and batched function calls
ran in parallel over shared draft state.
