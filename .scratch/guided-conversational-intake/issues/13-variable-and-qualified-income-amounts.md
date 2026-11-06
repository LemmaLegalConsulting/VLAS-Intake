# Decide normalization for variable and qualified income amounts

Status: needs-info

## Context

Ticket 10 replay found that the deterministic gate took the first numeric
amount in "sometimes $800 sometimes $1,200", "between $800 and $1,200",
"less than $800", or "a little over $800" as an exact whole-dollar amount.
The income contract stores one integer amount and one period. Neither the
spec nor ticket 04 defines averaging, bounds, estimate acceptance, or rounding.
Even "about", "around", and "roughly" do not explicitly confirm an exact amount.

## Decision needed

Define which caller-provided estimates may be recorded as-is, how variable,
seasonal, tip, and range answers become one amount/period (if at all), and the
fallback when the caller cannot supply a single value. Should ranges or
qualifiers be retained anywhere in the downstream contract?

## Interim behavior

Ticket 10 delegates these answers to a model clarification with no draft
mutation. It asks the caller for the single dollar amount to record; it does
not select an endpoint or average. Existing explicit unknown/refused amount
handling is unchanged. This is not a new financial eligibility policy.

## Acceptance criteria

- Document approved normalization and fallback rules.
- Add guided replay and handler tests proving no silent amount invention.
- Check LegalServer compatibility for any new representation.
