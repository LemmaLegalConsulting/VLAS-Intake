# Income amount and household count inference gaps

Status: ready-for-agent

## Context

Two deterministic-gate gaps found while hardening caller edge cases:

- `PhoneLLMService._word_amount` only parses scale words (hundred/thousand/
  grand), so "eight fifty" (850), "fifteen fifty" (1550), and "two fifty" are
  not parsed and fall to the model.
- `_household_counts` infers children from "my son"/"my daughter", but does
  not infer an adult from "my mom" / "my brother", so "my mom and my two
  kids" falls to the model.

## Proposal

- Amounts: add spoken-currency forms ("eight fifty" → 850, "fifteen fifty" →
  1550) when a currency or period context is present. Keep the existing guard
  that scale words are required for the word-number path so "one" in "no one"
  is never an amount.
- Counts: infer one adult per explicitly named adult relationship when no
  explicit adult count is given. Do not infer from plurals ("my brothers")
  without a count — return `None` so the model asks.
- Update the household composition and income source prompts for the cases
  that remain model-handled.

## Acceptance criteria

- Unit tests for the new phrasings and for the existing guards ("no one",
  "just me", "my husband and me").
- A live or scripted guided conversation using "eight fifty a month" and
  "my mom and my two kids" reaches the expected counts/amounts.

## References

- `src/intake_bot/bot.py` (`_word_amount`, `_amount_and_period`,
  `_household_counts`)
- `src/intake_bot/data/node_prompts.yml` (`record_household_composition`,
  `record_income_source`)
