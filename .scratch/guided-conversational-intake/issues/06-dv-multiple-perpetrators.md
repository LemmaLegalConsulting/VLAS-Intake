# Domestic-violence exclusion for more than one person

Status: needs-info

## Context

`record_dv_exclusion` captures one name/relationship and registers it with the
`dv_excluded` role. Additional people rely on the prompt-level exclusion and
the guard (anyone registered as `dv_excluded` is blocked from household and
income questions). The spec says an excluded person must not be silently
reintroduced; it does not say how many people to capture.

## Decision needed

- Ask only once (current), repeat until the caller says no more, or accept a
  list in one answer?
- Privacy: how many names/relationships are appropriate to collect, and
  should they be retained beyond the call?

## Acceptance criteria

- The chosen behavior is documented.
- If multiple: the registry supports multiple `dv_excluded` records, the
  household/income guards cover all of them, and tests cover two excluded
  people and one excluded plus one included.
- Excluded people still never reach LegalServer payloads (only the existing
  `victim_of_domestic_violence` boolean is sent).

## References

- Spec: "Keep domestic-violence handling explicit."
- `src/intake_bot/people.py` (`register_dv_excluded`)
- `src/intake_bot/nodes/nodes.py` (`record_dv_exclusion`,
  `_dv_excluded_matches`, `_dv_exclusion_error`)
- Commit `d3ee637`
