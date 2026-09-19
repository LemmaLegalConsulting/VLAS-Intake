# Unknown income amounts collapse to "No Household Income"

Status: resolved

## Context

The guided income interview records an explicit `Income Not Provided` entry
when the caller does not know an amount, but the downstream validators
collapsed it before commit:

- `MemberIncome.collapse_all_zero_income` (`src/intake_bot/models/validator.py`)
  turned any all-zero member into `{"No Household Income": {amount: 0, period: Monthly}}`.
- `HouseholdIncome.strip_zero_only_members` removes zero-only members when
  another member has income.

The guided draft preserved the distinction until `confirm_income_summary`
committed, but the persisted `state["income"]["listing"]` and the LegalServer
payload did not. The spec asks to "preserve the difference between no income
and income not provided".

## Decision

Keep it as an income record with type `Income Not Provided`, amount 0, period
Monthly. Evidence:

- `src/intake_bot/data/reference_data.yml` already lists `Income Not Provided`
  in `income_categories`, described as "Income category names for LegalServer
  matter_income field".
- The LegalServer adapter posts every category as `type.lookup_value_name`, so
  no adapter change is needed; a rejected lookup already falls back to a note.

To keep the existing cleanup of model noise, the preservation rule is narrow:
a member whose *only* entry is `Income Not Provided` at $0 is meaningful and
is kept. Any other all-zero listing (for example the model exhaustively
listing every category at $0) still collapses to `No Household Income`.

## Acceptance criteria

- [x] The chosen representation is recorded in this ticket.
- [x] `collapse_all_zero_income` preserves a sole `Income Not Provided` entry;
  `strip_zero_only_members` already keeps non-"No Household Income" members.
- [x] `test_record_income_collapses_exhaustive_zero_categories` still passes
  unchanged; new focused validator tests cover the sole-entry and alongside-
  real-income cases.
- [x] End-to-end test: caller says "I don't know" for an amount, and the final
  intake state preserves `Income Not Provided` through to the LegalServer
  payload.
- [x] Negative test: an exhaustive all-zero listing still collapses.

## Comments

Implemented in commit `4e71ebc`:

- `MemberIncome.collapse_all_zero_income` keeps a sole `Income Not Provided`
  entry; any other all-zero listing collapses as before.
- `guided_income.summary_sentences` says "received income but did not provide
  the amount" instead of "$0 from Income Not Provided".
- `has_any_reported_income` makes the essential-expenses follow-up fire only
  when the household reported no income; an unknown amount counts as reported.
- The PhoneLLM gate records "I don't know", "not sure", and refusal phrases as
  `Income Not Provided` deterministically.
- Tests: sole-entry preservation, exhaustive-zero collapse, alongside real
  income, summary phrasing, end-to-end unknown amount, LegalServer payload.
- Live PhoneLLM run: "I don't know how much" produced
  `{"Victoria Rodriguez": {"Income Not Provided": {"amount": 0, "period": "Monthly"}}}`
  in the committed listing with no essential-expenses step.

## References

- Spec: "Retain special income rules: ... preserve the difference between no
  income and income not provided"
- `src/intake_bot/models/validator.py` (`MemberIncome`, `HouseholdIncome`)
- `src/intake_bot/nodes/nodes.py` (`record_income_source`)
- `src/intake_bot/data/reference_data.yml` (`income_categories`)
