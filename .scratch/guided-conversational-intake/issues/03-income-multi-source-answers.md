# Record multiple income sources from one caller answer

Status: ready-for-agent

## Context

The guided interview records one source per `record_income_source` call. A
caller who says "she gets $400 SSI and $200 food stamps" records the first
packet, then the "any other income?" question asks for the rest. The spec asks
for a compact source/amount/period packet per person where possible, and the
extra turn is unnecessary when extraction is unambiguous.

## Proposal

- Extend the guided income tool surface to accept multiple packets, either by
  adding a list argument to `record_income_source` or adding a
  `record_income_sources(sources: list[...])` tool. Keep the single-packet
  shape available for corrections and compatibility.
- `PhoneLLMService._income_packet_value` → parse all clauses in one answer
  (reuse the clause split used by the legacy `_income_value`).
- Update the `record_income_source` prompt: "If the caller gives more than one
  source in one answer, record them all."

## Acceptance criteria

- Unit tests: two/three clauses in one answer are all recorded; mixed periods;
  child support attributed to the recipient.
- End-to-end test: one caller turn records two sources and the summary shows
  both.
- No duplicate entries when the model repeats a source in a later turn
  (`add_entry` already replaces same category/person).

## References

- `src/intake_bot/nodes/nodes.py` (`record_income_source`)
- `src/intake_bot/bot.py` (`_income_packet_value`)
- `src/intake_bot/data/node_prompts.yml` (`record_income_source`)
