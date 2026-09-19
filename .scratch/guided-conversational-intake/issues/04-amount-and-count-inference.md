# Income amount and household count inference gaps

Status: resolved

## Context

Two deterministic-gate gaps found while hardening caller edge cases:

- `PhoneLLMService._word_amount` only parsed scale words (hundred/thousand/
  grand), so "eight fifty" (850), "fifteen fifty" (1550), and "two fifty"
  fell to the model. It also scanned every number word in the sentence, so
  "two kids and twelve hundred dollars" could combine into 1400.
- `_household_counts` inferred children from "my son"/"my daughter", but not
  adults from "my mom" / "my brother", so "my mom and my two kids" fell to
  the model.

## Decision

- Read number words in runs so unrelated numbers in the same sentence are not
  combined.
- Accept the short spoken-money form (`<ones> <change>`: "eight fifty" = 850)
  only when a currency or period cue is present, because the form is otherwise
  ambiguous ("five fifty" as $5.50 vs $550). Without a cue it stays unparsed
  and the flow asks again.
- Keep the rule that a bare number word never becomes an amount without a
  scale word or money context ("one" in "no one").
- Infer one other adult per named singular adult relationship, deduplicating
  synonyms (mom/mother). Do not infer from plurals ("my brothers") without a
  count; ask for the missing count instead.

## Acceptance criteria

- [x] Unit tests: short money forms, mixed periods, run separation, the
  "no one" guard.
- [x] Unit tests: named adult relationships, partial counts, plural guard,
  and the existing "my husband and me" behavior.
- [x] Live PhoneLLM check: "It's me, my mom, and my two kids" → 2 adults /
  2 children; "I get eight fifty a month from my job" → Employment 850
  Monthly.
- [x] Prompts mention spoken amounts and named adult relationships for the
  model path.

## Comments

Implemented in commit `9f10f85`:

- `_word_amount` tokenizes into number-word runs and evaluates each run;
  `_number_run_value` handles scale words, the short money form, and the
  no-context guard.
- `_ADULT_RELATIONSHIP_WORDS` / `_PLURAL_ADULT_RELATIONSHIP_WORDS` and
  `_inferred_adult_relationships` replace the old partner-only branch in
  `_household_counts`. A lone spouse still implies 0 children when no child
  words are present.
- Prompt notes added to `record_household_composition` and
  `record_income_source`.

Known limits (unchanged): "her daughter" for a roommate's child is not
inferred, and "two brothers" still asks for the adult count rather than
using the number. Both fall to the model.

## References

- `src/intake_bot/bot.py` (`_word_amount`, `_number_run_value`,
  `_household_counts`, `_inferred_adult_relationships`)
- `src/intake_bot/data/node_prompts.yml`
- Ticket 10 (edge-case sweep) for any remaining phrasings
