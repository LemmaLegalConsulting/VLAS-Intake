# Unknown income amounts collapse to "No Household Income"

Status: needs-info

## Context

The guided income interview records an explicit `Income Not Provided` entry
when the caller does not know an amount, but the downstream validators collapse
it before commit:

- `MemberIncome.collapse_all_zero_income` (`src/intake_bot/models/validator.py`)
  turns any all-zero member into `{"No Household Income": {amount: 0, period: Monthly}}`.
- `HouseholdIncome.strip_zero_only_members` removes zero-only members when
  another member has income.

The guided draft preserves the distinction until `confirm_income_summary`
commits, but the persisted `state["income"]["listing"]` and the LegalServer
payload do not. The spec asks to "preserve the difference between no income
and income not provided".

## Decision needed

How should `Income Not Provided` be persisted?

1. Keep it as an income record with type `Income Not Provided`, amount 0,
   period Monthly (the category already exists in the prompt list and in the
   LegalServer income `type` lookup).
2. Represent it as a separate note/flag on the matter instead of an income
   record.
3. Accept the current collapse and document that the distinction is only kept
   during the interview.

## Acceptance criteria

- The chosen representation is recorded (ADR or a comment on this ticket).
- If option 1: `collapse_all_zero_income` and `strip_zero_only_members` treat
  `Income Not Provided` as meaningful, and the existing
  `test_record_income_collapses_exhaustive_zero_categories` test is updated to
  match the new intent.
- End-to-end test: caller says "I don't know" for an amount, and the final
  intake state preserves the distinction through to the LegalServer payload.
- Negative test: a model-exhaustive all-zero listing still collapses to
  `No Household Income` when the caller did not explicitly report unknown
  income (if the chosen rule keeps that behavior).

## References

- Spec: "Retain special income rules: ... preserve the difference between no
  income and income not provided"
- `src/intake_bot/models/validator.py` (`MemberIncome`, `HouseholdIncome`)
- `src/intake_bot/nodes/nodes.py` (`record_income_source`)
- Commit `224ce48` added prompt guidance to ask once more and use
  `Income Not Provided`.
