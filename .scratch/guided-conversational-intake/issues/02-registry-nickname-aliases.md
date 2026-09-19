# People registry nickname and alias matching

Status: ready-for-agent

## Context

`PeopleRegistry._matches` (`src/intake_bot/people.py`) matches normalized full
names and token subsets, so "Victoria Rodriguez" matches
"Victoria Lynn Rodriguez". It does not match nicknames ("Vicky", "Vic") or
spelling variants ("Jon"/"John"). Callers commonly use nicknames, and when the
deterministic gate cannot resolve one it falls back to the model.

## Proposal

- Add `aliases: list[str]` to `PersonRecord`; serialize it in `people` state.
- Match aliases in `_matches` / `_find_unique`, keeping the rule that an
  ambiguous name returns `None`.
- Capture aliases opportunistically from information already collected:
  - caller names (the name step already asks for spelling),
  - household member names,
  - adverse-party names.
- Do not add new questions only to collect aliases.

## Acceptance criteria

- Unit tests for alias matching, ambiguity, and state round-trip.
- Deterministic test: "Vicky receives income" resolves to the caller record
  when an alias exists.
- No behavior change when no aliases are present.

## References

- `src/intake_bot/people.py`
- `PhoneLLMService._income_receivers_value` and
  `src/intake_bot/nodes/nodes.py::_resolve_household_person_id`
- Spec: "A canonical people registry prevents the same person from being
  reintroduced in every section."
