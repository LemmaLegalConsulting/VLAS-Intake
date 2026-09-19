# Persist the caller nickname and keep household names single

Status: resolved

## Context

Ticket 02 added registry aliases and captured a caller nickname from the name
step, but the nickname only lived in the registry. LegalServer has an aliases
child collection (`AdditionalNamePayload` with a `Nickname` type), and the
`record_names` step already posts additional names there, so the caller's
nickname was not reaching the matter.

Household members have no LegalServer representation at all (`_build_matter_payload`
only sends `number_of_adults`/`number_of_children`), so a household nickname
field would be matching-only. The decision is not to add one.

## Decision

- Persist the caller's nickname as a `Nickname` alias on the matter.
- Do not add nickname fields to household members. Callers keep one recorded
  name per household member; the prompts ask for consistency and ask which
  recorded person is meant if an alternate name appears later.

## Acceptance criteria

- [x] `record_name(nickname=...)` appends a `CallerName` entry with type
  `Nickname` to `state["names"]["names"]`, so the existing
  `_save_additional_names` path posts it.
- [x] Only the nickname itself is stored: redundant values (legal first name,
  legal last name, full display name) are ignored, and a trailing legal last
  name is stripped (`Vicky Rodriguez` → first `Vicky`, last `Rodriguez`).
- [x] The registry alias is still registered for matching.
- [x] Prompts: the name step asks for just the nickname; household composition
  and roster steps record the caller's name and keep it consistent; income
  steps ask which recorded person is meant instead of guessing.
- [x] No nickname field on `HouseholdMember`/`KnownHouseholdMember`.
- [x] Tests for the persisted shape, redundant-nickname skip, trailing last
  name handling, and the LegalServer alias payload.

## Comments

Implemented in commit `db1af0a`:

- `record_name` builds the nickname `CallerName` with the legal last name and
  appends it to the result only when it adds information.
- `_save_additional_names` required no change; it posts `names[1:]` with the
  recorded type, which is now `Nickname`.
- Prompt updates in `node_prompts.yml` for `record_name`,
  `record_household_composition`, `record_household_members`,
  `record_income_who_receives`, and `record_income_source`.

Follow-up recorded in ticket 02: household-member nicknames remain out of
scope by decision.

## References

- `src/intake_bot/nodes/nodes.py` (`record_name`)
- `src/intake_bot/services/legalserver.py` (`_save_additional_names`)
- `src/intake_bot/data/node_prompts.yml`
- Ticket 02 (registry aliases), ticket 06 (DV exclusion identity capture)
