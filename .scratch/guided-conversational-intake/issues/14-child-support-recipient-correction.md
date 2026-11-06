# Clarify child-support reassignment during income correction

Status: needs-info

## Context

Ticket 10 includes "the child support is for Sophie". The spec requires
attributing support to the person who receives it, not automatically to the
child who benefits. The current correction tool edits one person/category;
it has no atomic move operation or source-entry identifier.

## Decision needed

After clarifying who actually receives the payment, how should a correction
move an existing support entry between people while preserving amount/period
and avoiding duplicate income? How should the caller identify the old entry
when multiple people have Child Support income, and should any child's
beneficiary status be recorded separately?

## Interim behavior

Ticket 10 asks who actually receives the payment and which entry changes.
It does not treat "for Sophie" as an instruction to add income to Sophie or
silently delete another person's income. Existing explicit per-person
corrections remain available; no new reassignment semantics are introduced.

## Acceptance criteria

- Define recipient-versus-beneficiary correction semantics and tool contract.
- Replay the clarified move with two support entries and prove no duplicate
  or lost income and no mutation before clarification/confirmation.
