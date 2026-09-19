# People registry nickname and alias matching

Status: resolved

## Context

`PeopleRegistry._matches` (`src/intake_bot/people.py`) matches normalized full
names and token subsets, so "Victoria Rodriguez" matches
"Victoria Lynn Rodriguez". It does not match nicknames ("Vicky", "Vic") or
spelling variants ("Jon"/"John"). Callers commonly use nicknames, and when the
deterministic gate cannot resolve one it falls back to the model.

## Decision

Keep an explicit `aliases` list on `PersonRecord` rather than deriving
nicknames from a built-in dictionary. Aliases are captured only from what the
caller already says, so matching never invents a connection the caller did not
state, and the existing ambiguous-name rule still applies.

## Acceptance criteria

- [x] `PersonRecord.aliases` round-trips through call state.
- [x] `_matches` / `_find_unique` check aliases; two records sharing an alias
  return `None` instead of guessing.
- [x] `register_alias` ignores blanks, duplicates, and the display name.
- [x] `record_name` takes an optional `nickname` argument, and the prompt
  captures one only when the caller volunteers it.
- [x] `record_names` registers additional names (nicknames, maiden/former
  names) as caller aliases.
- [x] Deterministic test: "Vicky receives income" resolves to the caller when
  the alias exists.
- [x] No behavior change when no aliases are present.

## Comments

Implemented in commit `eceae83`:

- `PersonRecord.aliases` added; `_normalized_names`, `_name_matches`, and
  `_matches` cover the display name plus aliases; `_find_unique` uses the same
  set for its exact-match pass.
- `PeopleRegistry.register_alias(record, alias)` deduplicates by normalized
  name and skips the display name.
- `record_name(..., nickname="")` registers the alias; the name prompt only
  asks the model to fill it when the caller offers one.
- `record_names` registers each additional name as an alias on the caller.
- `StateContextFlowManager._build_state_context_message` attaches registry
  aliases to the household member entries in the model context, so the model
  and the PhoneLLM deterministic gate can resolve them without exposing the
  internal registry (ids, roles, links).
- The guided income receiver and correction parsers use aliases; the node-side
  `_resolve_household_person_id` already resolved through the alias-aware
  registry.

Tests: alias matching, ambiguity, state round-trip, dedupe, nickname capture
at the name and additional-names steps, deterministic gate resolution,
state-context enrichment, and node-level guided income resolution. Live
PhoneLLM run: "Vicky receives income" resolved to Victoria Rodriguez and
committed correctly.

Known gap (not required here): household-member nicknames are not captured
because the roster schema has no nickname field, and there is no built-in
nickname dictionary. Both would be separate changes if callers start naming
household members by nickname without a volunteered alias.

## References

- `src/intake_bot/people.py`
- `src/intake_bot/bot.py` (`_build_state_context_message`,
  `_income_receivers_value`, `_income_correction_value`)
- `src/intake_bot/nodes/nodes.py` (`record_name`, `record_names`,
  `_resolve_household_person_id`)
- Spec: "A canonical people registry prevents the same person from being
  reintroduced in every section."

Follow-up decision (ticket 11): household members will **not** get nickname
fields. Callers keep one recorded name per household member, the prompts now
ask for that name to stay consistent for later income questions, and the
income steps ask which recorded person is meant if an alternate name appears.
The caller's own nickname is persisted to LegalServer as a `Nickname` alias
(commit `db1af0a`).
