# Guided prompt and edge-case sweep (next batch)

Status: ready-for-agent

## Context

Commit `224ce48` hardened the deterministic gate and prompts for: group
receivers ("everyone", "the kids", "my husband", "both of us"), no-income
source answers ("she doesn't work"), spoken amounts ("twelve hundred"),
"that's all" / "nothing else", correction cues ("yes, but ..."),
"none" / "a couple" / "my husband and me" household counts, and short repeat
phrases. The phrasings below still rely on the model or are unverified.

## Next batch to cover

For each: add a deterministic-gate case and/or a prompt instruction, plus a
scripted test. Any newly discovered semantic ambiguity should become its own
ticket.

### Who receives income

- "half of us", "just the adults", "the two of us"
- "my roommate", "my mother", "my daughter's father"
- "nobody gets anything except me"
- "I'm not sure", "I don't know", "can you ask me later"

### Income source, amount, period

- "it varies", "sometimes $X sometimes $Y", "it depends on the month"
- "I get tips", "under the table", "seasonal work"
- "she stopped working in June", "he was laid off"
- "about", "around", "roughly", "a little over", "less than",
  "between X and Y"
- "eight fifty", "fifteen fifty" (see ticket 04)

### Corrections

- "it's $950 not $1,200" without naming a category
- "remove my job income"
- "Michael doesn't get child support anymore"
- "the child support is for Sophie"

### Summary confirmation

- "everything is right except the child support"
- "that's not what I said"
- "go back to the amount"
- "yes" followed by a long pause then "wait"

### Household composition

- "my mom and my two kids" (see ticket 04)
- "a few adults", "several kids"
- "three of us total"
- "my roommate and her daughter"

### Interaction control

- repeat and stop at every guided node, including right after a tool call
- correction requested immediately after a recorded answer
- caller answers a different question than the one asked

## Acceptance criteria

- Each phrasing is either handled deterministically with a test, or
  explicitly delegated to the model with a prompt instruction and a scripted
  test proving that path.
- A live PhoneLLM spot-check of the batch is recorded in the ticket comments.
- Any new semantic ambiguity becomes its own ticket rather than being decided
  implicitly.

## References

- `src/intake_bot/bot.py` (deterministic gate)
- `src/intake_bot/data/node_prompts.yml` (guided prompts)
- `tests/test_text_pipeline.py`, `tests/test_guided_income_flow.py`
