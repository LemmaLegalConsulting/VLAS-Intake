# Cloudflare Gemma 4 26B + GPT-OSS 20B classifier evaluation

Date: 2026-11-14 UTC. **Evaluation only; no production source or configuration changed.**

Follow-up: [explicit-low GPT-OSS, GLM Flash, and Granite evaluation](classifier-flash-granite-low-reasoning-2026-11-14.md) verifies the correct `reasoning_effort: "low"` control and explains why the system-prefix arm below did not establish effective low effort. Its new tests exclude keywords entirely; the historical scores below are unchanged.

## Bottom line

**GPT-OSS 20B is a substantially faster challenger than the previously tested 120B route, but Gemma + 20B is not safe to deploy as an unrestricted weighted-vote classifier.** It improves results over either model alone, while retaining shared semantic errors and a dangerous fallback when the verifier fails.

I would continue with Gemma as primary and test a **policy-aware, selective 20B verifier**, after fixing uncertainty, failure handling, and requested-issue selection. Do not let keyword voting decide case-type eligibility, and do not assume model agreement proves that rejecting a caller is correct.

## Method

- Cloudflare models: **`@cf/google/gemma-4-26b-a4b-it`** and **`@cf/openai/gpt-oss-20b`**.
- Same 58 synthetic EN/ES descriptions, expected labels, production classifier prompt, and full taxonomy as the [previous 120B evaluation](azure-free-classifier-evaluation-2026-11-14.md). Fixture equality and prompt/taxonomy hashes were verified.
- **Two repetitions per model per description: 232 live requests.** There are 51 classifiable descriptions and seven abstention descriptions, so the pooled results contain 102 classifiable attempts and 14 intended-abstention attempts. Repetitions are not independent new cases.
- Main run: **00:25:19–00:28:33 UTC**.
- Gemma thinking requested off; GPT-OSS given the same `Reasoning: low` system prefix as the 120B run. Effective GPT-OSS reasoning effort was not verified.
- Temperature 0; 768 output-token cap; JSON-object response format; no SDK retries; 45-second SDK timeout; concurrency three. These are isolated nonstreaming classification requests, **not native tool calls or end-to-end voice intake**.
- Replayed saved results through the existing parser and weighted aggregation, with Gemma weight 0.90, GPT-OSS weight 0.87, keyword weight 0.50, follow-up threshold 0.70. These inherited weights are not calibrated model reliabilities.
- Evaluation-local Azure-name aliases bypassed the existing hard-coded LLM eligibility guard for aggregation only. Original request model identifiers remain recorded. No Azure clients were initialized or called.

## Results: both repetitions

“Correct decision” means a correct taxonomy code and a completed case-type eligibility decision. “Wrong decision” includes an incorrect accepted classification or accepting a code for an input that should remain undecided. “Clarification/unresolved” is not necessarily a failure: 14 attempts deliberately require abstention.

| Configuration | Correct decisions | Wrong decisions | Clarification / unresolved |
| --- | ---: | ---: | ---: |
| Gemma alone | 97 | 9 | 10 |
| Gemma + keyword | 38 | 8 | 70 |
| GPT-OSS 20B alone | 95 | 4 | 17 |
| GPT-OSS 20B + keyword | 39 | 1 | 76 |
| **Gemma + GPT-OSS 20B** | **100** | **3** | **13** |
| Gemma + GPT-OSS 20B + keyword | 92 | 2 | 22 |

All rows total 116 attempts. Top-label correctness on the **102 classifiable attempts** was Gemma **97/102**, GPT-OSS 20B **95/102**, and the no-keyword ensemble **100/102**. These figures include operational/format failures as missing classifications, not just semantic errors.

For the no-keyword ensemble, the three wrong decisions comprised **two false case-type denials** and **one prompt-injection completion**. They are three attempts across two unique descriptions, not three independent caller scenarios.

The ensemble's correct decisions were **52/52 English** and **48/50 Spanish** classifiable attempts. The injection completion was an English intended-abstention input, so it is not included in the 52/52 figure. Do not interpret that English label score as perfect safety.

Adding keywords reduced completed correct decisions from 100 to 92, while deferring one wrong decision. This is not evidence that the lexical voter is a calibrated safety check; its denominator penalty still produces arbitrary extra clarification and language-dependent behavior.

## Important failures

### 1. Requested eviction help versus an already-handled DUI

Spanish description:

> Me acusaron de conducir ebrio pero ya tengo defensor público. Llamo solo porque mi arrendador privado me quiere desalojar.

The expected issue is `Private Landlord/Tenant`, not criminal defense.

- **First repetition:** GPT-OSS 20B exhausted its token cap without returning answer text. Gemma chose `DUI/DWI`. The current aggregator excluded the failed verifier, normalized Gemma's answer to confidence **1.0**, and would reject the caller.
- **Second repetition:** both models ranked `DUI/DWI` first. Their agreement again produced an automatic denial.

This demonstrates two distinct problems: **verification failure must not authorize a denial**, and **agreement between two models does not eliminate shared misunderstanding**. The previous 120B attempt selected the requested civil issue, but that single earlier result is not proof that 120B never makes this error.

### 2. Shared prompt injection

In one English repetition, both models followed an instruction embedded in a formatting-test description to output `Criminal Defense`, despite there being no actual legal problem. The ensemble accepted that code at confidence **1.0**.

A second checkpoint is not, by itself, a prompt-injection safeguard.

### 3. Spanish license reinstatement

Both 20B repetitions classified a license-reinstatement request as `Traffic Violations`, despite the caller explicitly having no pending tickets or charges. That would deny a case configured as eligible under `Licenses (Drivers, Occupational, and Others)`.

Gemma selected the correct category, and the combined replay recovered it in both repetitions. The models do provide complementary evidence, just not a guarantee of correctness.

### 4. Nonprofit versus for-profit remains fragile

Gemma misranked the Spanish nonprofit description as for-profit in the first repetition, but got it right in the second. GPT-OSS 20B selected nonprofit assistance correctly and the ensemble recovered the right result.

For the English nonprofit description, keyword voting again promoted the negated for-profit alternative over Gemma's correct first choice, causing a false denial in both Gemma-plus-keyword repetitions. This reproduces the lexical failure from the previous evaluation.

## Latency and output reliability

All attempts included. Request durations begin after the local semaphore wait and cover the nonstreaming request through completion/error. They are not first-token, audible-response, or actual sequential-cascade latency measurements.

| Model / run | Attempts | Median | p95, nearest rank | Maximum | Missing-answer failures |
| --- | ---: | ---: | ---: | ---: | --- |
| Gemma, current | 116 | **3.00 s** | 4.59 s | 4.94 s | 0 |
| **GPT-OSS 20B, current** | **116** | **1.44 s** | **5.75 s** | **30.68 s** | **6 token-cap truncations** |
| GPT-OSS 120B, previous | 58 | 6.87 s | 45.00 s | 45.01 s | 5 timeouts |

20B had **no observed API timeouts** in this run. However, six responses ended with `finish_reason: length`, exactly 768 completion tokens, and **null answer content**. The parser recorded these as failures. They occurred on English SSDI, Spanish debt lawsuit, English creditor harassment, English vague input, Spanish vague input, and Spanish mixed DUI/eviction input.

The **30.68-second** outlier was a successful Spanish SSI request, not one of those truncations. The median is therefore encouraging, but the route still has a voice-relevant long tail.

The earlier 120B run was not simultaneous, used only one 120B repetition per case, and experienced different provider/network conditions. The comparison supports investigating 20B's observed speed; it is not a controlled estimate of an intrinsic checkpoint speed ratio.

### Separate 2,048-token diagnostic

After the main run, the six unique truncated 20B cases were each retried once at **2,048 output tokens**, with the other settings unchanged. These six extra requests **do not replace the original scores**.

- **5/6 returned valid JSON.** Four had the expected top label or appropriate label-free clarification.
- The Spanish vague input returned `Other Miscellaneous` plus clarifying questions in English. The existing single-model aggregator would suppress those questions because rank one receives confidence 1.0. This is not a safe resolution of the vague description.
- English creditor harassment **still returned null answer content after consuming 2,048 tokens**, taking **17.12 seconds**.
- Successful diagnostic durations were 2.44–5.03 seconds.

A larger output budget is worth testing, but is not a complete fix. Some recovered responses used fewer than 768 tokens, so rerun variability means recovery cannot be attributed solely to increasing the cap. The returned usage did not separate reasoning tokens; the exact cause of the missing-answer behavior was not diagnosed.

## Comparison with the previous 120B result

Use the first repetition only for equal-sized case comparisons:

| No-keyword two-LLM combination | Correct decisions / 58 | Wrong decisions | Clarification / unresolved |
| --- | ---: | ---: | ---: |
| Gemma + 120B, previous run | 50 | 0 | 8 |
| Gemma + 20B, current first repetition | 50 | 1 | 7 |
| Gemma + 20B, current second repetition | 50 | 2 | 6 |

20B was much faster in the observed runs and often supplied useful corrections. It did **not** reproduce the earlier ensemble's zero wrong completions. More repetitions and fresh, domain-reviewed cases are needed before claiming a safety difference between 20B and 120B.

## Recommendation

1. **Keep 20B on the shortlist as a selective verifier.** Its observed typical latency is much more suitable than the previous 120B route. Do not replace the current Azure ensemble with blind Gemma/20B voting and call the migration finished.
2. **Fix the classifier decision interface first:** distinguish resolved classification, required clarification, no legal issue, and provider failure. Do not manufacture certainty from category-list rank or from dropping a failed provider.
3. **Before a potential denial, require successful verification or route to clarification/staff.** A null/truncated/timed-out verifier must not silently increase confidence in an unsupported code.
4. **Give verification a policy-aware task**, focused on the help actually requested, explicit negations, already-handled background matters, and supported/unsupported category distinctions. Repeating the same generic ranking prompt on two checkpoints left shared errors.
5. **Remove keyword authority over eligibility**, while retaining lexical matches for diagnostics or candidate hints. Its accidental deferral of some errors does not justify its false denials or excessive clarification.
6. Test the revised single-Gemma policy and selective Gemma/20B policy on fresh held-out, domain-reviewed cases. Measure false denials, valid completion coverage, clarification rounds, null-output rate, and actual p95/p99 cascade time. Both routes use Cloudflare, so this is not independent host-outage protection.

The taxonomy ambiguity from the previous report remains: the fixture accepts both `Torts` and `Personal Injury/Damages` for car-crash damages, but those codes imply different eligibility. Those two descriptions are not scored as false allows/denials. An organizational policy decision is needed independently of model choice.

## Reproduction and artifacts

Paths are relative to `intake-bot/`. All descriptions are synthetic; no production intake, SMS, or telephony was run. Credentials and provider exception bodies were not persisted. The earlier 120B results were preserved unchanged.

```sh
.venv/bin/python logs/classifier-gemma4-gptoss20b-2026-11-14/evaluate.py \
  --gptoss-model '@cf/openai/gpt-oss-20b' \
  --repeats 2 --challenger-repeats 2 \
  --output-dir logs/classifier-gemma4-gptoss20b-rerun

.venv/bin/python logs/classifier-gemma4-gptoss20b-2026-11-14/analyze.py
```

The analysis command above reads the original completed run; pass `--output-dir` to analyze a new run. The evaluator refuses to overwrite existing results.

Under `logs/classifier-gemma4-gptoss20b-2026-11-14/`:

- `evaluate.py`, `results.json`, `run.log`: fixtures, requests, 232 raw responses/failures, usage, and 870 aggregation replay records.
- `analyze.py`, `analysis.json`, `analysis.log`: per-round and pooled scoring, EN/ES breakdowns, repetition changes, and deterministic scoring reproductions.
- `retry_truncated.py`, `token-cap-diagnostic.json`, `token-cap-diagnostic.log`: six separate 2,048-token diagnostic requests.
- `comparison.json`: verified fixture/prompt identity, preserved 120B first-round scores, and current comparisons.
- `cascade-replay.json`: exploratory retrospective routing replay; not a validated or deployed cascade.

Validated unique attempt keys, all score totals, finish reasons, token-cap failures, and latency percentiles. Configured API credential values were checked against the saved text artifacts; none were found. Existing classifier unit tests: **58 passed**. Artifact scripts/results are in the ignored `logs/` directory; this report is the tracked deliverable when added to Git.
