# Complete the global interaction-control layer

Status: ready-for-human

## Context

Implemented so far:

- `repeat` and `stop` are deterministic exact-phrase controls in
  `PhoneLLMService._GLOBAL_REPEAT_PHRASES` / `_GLOBAL_END_PHRASES`. Stop ends
  the call through the flow's `end_conversation` global function so
  persistence still runs.

Missing or partial:

- **Correction** ("I made a mistake", "go back"): node-level corrections exist
  (service area, address, names, SSN, DOB, income summary), but there is no
  global reopen/checkpoint contract. The spec explicitly defers arbitrary
  history rewind in the first migration.
- **Unknown vs refuse vs no**: boolean eligibility nodes (citizenship, DV,
  benefits) only accept yes/no. "I don't know" can loop. The spec asks to
  distinguish no, unknown, and refusal.
- **Agent/transfer**: no transfer or callback path exists; the only fallback
  is referral content. Real transfer is telephony/ops work and is out of scope
  of the current spec.

## Decisions needed

- Which steps get an explicit "unknown" answer, how it is recorded in state,
  and which LegalServer field (if any) represents it.
- Whether "correction" gets a per-node `reopen` contract or stays
  node-specific.
- Whether "agent" means live transfer, callback request, or referral-only.

## Acceptance criteria

- Per-node unknown/refuse semantics are documented and implemented with
  bounded retries; no eligibility question loops on "I don't know".
- Correction behavior is either implemented with tests or documented as
  intentionally per-node.
- Agent behavior is decided and documented (even if the decision is
  referral-only).

## References

- Spec user stories 6, 8, 13
- `src/intake_bot/bot.py` (global controls, boolean gate)
- `src/intake_bot/nodes/nodes.py` (node-level corrections)
