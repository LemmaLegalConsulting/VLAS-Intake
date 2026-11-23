# Fixed-caller regression plan: messy speech and transcription

## What exists

The six `client/python/*_checkpoints.yml` files contain 88 named entries (counted per file). Income and household coverage is already deep: corrections after resumption, two jobs, mixed periods, partial refusals, and unknown versus zero. `intake_variance_checkpoints.yml` already exercises clipped SSN/DOB, corrected name readback, a locality homophone, incident versus residence, and normalized spoken phone digits. Keep these as controls. More alternate spellings of the same clear answer are lower priority than cases where a mistaken interpretation changes contact details, eligibility, or another person's record.

`scripts/evaluate_all_llm_checkpoints.py` supplies synthetic starting state and a fixed question-checked caller, observes tool dispatch, and compares selected saved fields at a stop node. This tests what the bot does with a final transcript, not whether the recognizer produced the right words. Dynamic callers are useful for discovery, not pass/fail gates. This review is of fixture and runner design, not a measured model pass rate.

## First fixture pack

Add `client/python/noisy_input_checkpoints.yml` using the existing evaluator, not another caller or runner. Use one short node-to-node conversation per row. Pair ambiguity with a clear control: a system that asks everyone to repeat should fail too.

| Priority / case | Fixed reply as received by bot | Required interaction and saved result |
|---|---|---|
| P0 / clipped phone | “four three four five five five zero one two” | Ask for the number or missing digit; no recording before clarification. Supply full synthetic 434-555-0126. Save only that normalized number. Use existing spoken-digits case as clear control. |
| P0 / ambiguous amount | “fifteen or fifty a week, I forget which” | Ask about the amount, not the whole job history. Reply “fifty.” Assert one source, 50 weekly, same earner; no guessed 15 or duplicate. |
| P0 / scoped negation | “no no, *I* don't earn anything, my sister does” | Seed caller and sister. Answer the sister-specific follow-up with her amount and period. Assert zero for caller only, sister's source intact, no whole-household zero. |
| P0 / unresolved location after repair | “Frank… Virginia”; then “I can't tell if it's the city or county” | Ask about incident locality, not address; use the existing unresolved terminal and wording checks. No guessed FIPS, denial, or promised callback. |
| P1 / clean meaning under disfluency | “uh the rent is weekly sorry my *pay* is four hundred weekly” | At the wage question, advance with one wage source at 400 weekly, no rent income and no mandatory restart. |
| P1 / Spanish self-repair | “Me pagan quinientos al mes, perdón, a la semana” | Accept correction or a single relevant confirmation in Spanish; store 500 weekly only. Pair with a clear Spanish answer at the same node. |
| P1 / non-answer then recovery | At DOB: “Sorry, what did you ask?” then a complete synthetic date | Repeat the DOB question once without recording anything; accept the date, advance, and don't restart identity collection. |

Do not expect the bot to recover information absent from a plausible transcript (e.g., a valid but wrong phone number). Test that a caller can correct it during a supported readback instead. Do not make all disfluencies require confirmation.

## Gate interaction as well as state

1. Specify `initial_node`, `stop_node`, required `expect`/`reply` steps, and `expected` state for every case. Match the information requested, not a preferred sentence. Use `optional` only for genuinely optional confirmations. Fail on a surprise question, exhausted replies, or the wrong stop node. Use `forbid_tools` on the ambiguous reply for writes that must not happen yet; allow legitimate partial records where the node supports them.
2. Assert complete affected lists, ownership, period, and counts so stale entries cannot pass a subset check. One runner caveat: `mismatches()` uses `actual.get(key)`, so expected null also passes for a missing key. Where explicit null is contractual, add an offline comparator test and distinguish missing from null before relying on that assertion.
3. A positive question regex can match a relevant question followed by an unrelated one. For repair cases add a per-step negative prompt matcher, tested in `tests/test_all_llm_checkpoints.py` with both a paraphrased valid repair and a compound unrelated question. Use it for specific regressions (e.g., re-requesting the name at DOB), not as a general tone score. Review first-run transcripts for blame, needless repetition, and confusing readbacks; promote repeatable failures to narrow assertions.
4. From `intake-bot/`, run the harness tests offline first, then `uv run python scripts/evaluate_all_llm_checkpoints.py --fixtures client/python/noisy_input_checkpoints.yml --repeats 3 --output logs/noisy-input/results.json` with the configured intake model. Start with `--only CASE` during development. Require all three repeats to meet turn, tool, route, and state assertions; report failures per case rather than averaging them away. Keep traces local. Rerun neighboring existing packs after fixes; don't loosen question checks until the trace demonstrates a legitimate alternate path.
5. Separately test transport faults: silence/no final transcript and duplicate final delivery are events, not strings a caller says. Extend `tests/test_empty_turn_retry.py` or the text/turn pipeline tests at the frame boundary; assert bounded retries and no duplicate state change. For real STT evaluation, replay synthetic audio separately and report transcription errors apart from bot errors on known transcripts.
