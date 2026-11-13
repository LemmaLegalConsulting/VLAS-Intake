# Cloudflare Gemma-4: real text-client evaluation

Date: 2026-11-13. Model: `@cf/google/gemma-4-26b-a4b-it`.

## Bottom line

**The tool-stream compatibility fix held up. Gemma's usual conversational latency was good, but there were serious mid-conversation latency outliers. The current intake application is not yet reliable end to end.**

- Unchanged scripts: **3/9 passed** expected-state validation on their first attempt.
- Six diagnostic reruns: **3 passed, 1 failed validation, 2 ended with no assistant text**. These used temporary caller-wording constraints; they do not replace the original score.
- Across both batches: **89 completed Gemma requests and 43 native tool executions**, with 43 distinct tool-call IDs, zero missing tool indices, zero rejected streams, and zero markup-recovery messages. No stream-error completions were observed.
- Several failures demonstrably occurred in deterministic application code, before Gemma could interpret the answer. A 3/9 application score is therefore not a standalone Gemma accuracy score.
- Spanish support remains incomplete: the baseline never reached Gemma, and the diagnostic run exposed mixed-language output and an income-step failure.

## Method

Ran the existing client from `intake-bot/`:

```sh
uv run python client/python/text_client.py \
  --all \
  --bot-model '@cf/google/gemma-4-26b-a4b-it' \
  --scenario-attempts 1 \
  --continue-on-failure \
  --results-file "$OUTPUT/results.json" \
  --state-file "$OUTPUT/state.json"
```

`OUTPUT` was `logs/gemma4-text-eval-2026-11-13`. Baseline duration: 669.4 seconds.

The current `.env` already selected the Cloudflare OpenAI-compatible endpoint and this model. It did not contain Azure caller credentials. The runner supplied only the needed Azure credential/endpoint settings from the older local configuration to the child process, without changing `.env` or the Cloudflare bot configuration. Azure GPT-4.1-mini simulated the caller. SMS was simulated; no referral SMS was sent.

No application source code or original scenario definitions were changed. Diagnostic observation wrappers captured caller/bot turns and stream timing without changing stream contents. Diagnostic duration: 530.0 seconds.

This tests the real text intake pipeline, **not STT, TTS, telephony, or raw-model-only reasoning**. Deterministic extraction and backend classification remain enabled. Baseline logs show 145 deterministic tool executions in addition to 20 model-generated native executions.

## Scenario outcomes

| Scenario | Original scripts | Diagnostic rerun | Principal finding |
|---|---|---|---|
| Celeste | PASS, 48 turns | Not rerun | Expected intake state matched. |
| Sarah | FAIL, 9 turns | PASS, 27 turns | Natural-language county answer failed deterministic locality resolution; canonical county wording allowed completion. |
| Victoria | PASS, 25 turns | Not rerun | Expected household, income, assets, names, and address matched within the full application. |
| Victoria, Spanish | ERROR, 80-turn cap | ERROR, no assistant text after 18 turns | Baseline looped on phone type without any Gemma request. Diagnostic got past that, then failed at income. |
| Marcus | PASS, 26 turns | Not rerun | Expected individual and organization parties and remaining intake state matched. |
| Denise | FAIL, 8 turns | PASS, 21 turns | Same locality-wording problem as Sarah. |
| Raymond | FAIL, 29 turns | PASS, 26 turns | Deterministic opposing-party opener treated a child-support issue mentioning a lost job as an employment issue. |
| Angela | FAIL, 8 turns | ERROR, no assistant text after 12 turns | Locality wording blocked baseline; diagnostic subsequently failed at the DV/household-composition step. |
| Vicky, guided fixture | FAIL, 25 turns | FAIL, 25 turns | Deterministic income extraction saved zero income and skipped asking for amounts. |

Diagnostic caller changes, preserved in `diagnostic/scripts.yml`:

- Use the canonical locality name alone, rather than “I live in …”.
- For Spanish phone type, answer exactly `celular`.
- For Raymond's initial legal issue, say “I need help reducing my child support payments.” Employment facts remain available for income questions.
- Expected states and bot code were unchanged. Other caller responses can still vary between runs.

## Latency

### Original nine-scenario batch

Timing is the application log's conversational request start through the corresponding stream-completion summary. It includes network/provider waiting and generation, not just inference compute.

| Measurement | Value |
|---|---:|
| Completed requests | 42 |
| Minimum | 0.515 s |
| Median | **1.237 s** |
| Mean | 2.225 s |
| p95, nearest rank | 2.119 s |
| Maximum | **25.204 s** |
| Text-only response median | 1.102 s |
| Tool-bearing response median | 1.505 s |

Two requests dominate the long tail:

- **17.549 s** at Raymond's `record_household_members` step, for a 58-character text response.
- **25.204 s** at Raymond's `confirm_assets_over_limit` step, after “Yes, I want to continue.” The first tool fragment arrived at **24.275 s**; this was not time spent executing the tool handler.

**Both outliers occurred mid-conversation, not on the first request.** Idle-related warm-up may still contribute to the earlier manually supplied logs, but it cannot alone explain all observed slowness.

The first actual Gemma request in each of the eight baseline sessions that reached Gemma took **0.693–1.880 s**. Spanish made no baseline Gemma requests.

### Diagnostic batch: first-response measurements

Temporary instrumentation measured entry to `get_chat_completions`, stream acquisition, first delivered chunk, and first text/tool deltas. These measurements are a separate cohort, not retroactive first-token measurements for the baseline.

| Measurement | Median | p95 | Maximum |
|---|---:|---:|---:|
| First stream chunk, 47 requests | **0.600 s** | 2.519 s | 4.683 s |
| First nonempty text delta, 28 requests | 0.661 s | 3.492 s | 4.683 s |
| First tool delta, 23 requests | 0.797 s | 1.556 s | 1.789 s |
| Complete response, 47 requests | **1.227 s** | 3.380 s | 5.615 s |

These are client-observed deltas, not provider-reported token timings or audible response latency.

### Separate text-client delay

Some apparent ~30-second turn delays are **not Gemma latency**. `TextSession.send_user_turn` waits up to 30 seconds for a node change whenever a function call starts, even when validation keeps the same node active. The diagnostic trace contains 10 turns lasting at least 30 seconds, while no diagnostic Gemma request exceeded 5.615 seconds.

See `src/intake_bot/testing/text_pipeline.py`, particularly the `_function_call_started` / `_node_set_event` wait in `send_user_turn`. Do not use full scripted-session wall time as the LLM latency figure.

## Failure analysis and model behavior

### 1. Tool calling: successful transport/dispatch

The baseline had 20 tool-bearing model responses; the diagnostic batch had 23. All 43 corresponded to native function executions, with no repeated execution IDs. The compatibility workaround remained enabled throughout.

This demonstrates successful stream assembly and dispatch for the observed cases; it does **not** imply every function's semantic arguments were correct or every business validator accepted them.

Within successful English runs, the combined system preserved legal and maiden names, unit-bearing addresses, opposing organizations and individuals, and financial data. Gemma supplied useful name/address confirmations and follow-up questions. However, much of the financial extraction and eligibility handling happened outside Gemma, so those successes should not be attributed exclusively to the model.

### 2. Locality normalization blocked three original cases

The deterministic gate passed these full sentences directly to `record_service_area`:

- `I live in Amelia County.`
- `I live in Suffolk City.`
- `I live in Campbell County.`

The resolver returned `unresolved_service_area`, whereas each canonical locality name alone resolved exactly. The application repeated clarification and then offered a general referral rather than completing intake. Gemma was bypassed for this extraction.

Relevant code: deterministic service-area extraction in `src/intake_bot/bot.py`; `resolve_service_area` in `src/intake_bot/services/reference_data.py`.

### 3. Spanish: parser and language-consistency problems

The phone-type parser recognizes `movil` and `celular` but **does not recognize accented `móvil`**. If extraction fails at that step, a hard-coded English clarification is emitted and Gemma is not consulted. The baseline Spanish run repeated the phone-type step until its 80-turn cap.

After constraining the caller to `celular` and a canonical county name:

- Gemma made 13 requests and generated coherent Spanish opposing-party and household follow-ups.
- Its name-confirmation response was still in English. The current name prompt contains an exact English confirmation template; this is a model/prompt language-consistency limitation, not clean evidence of lack of Spanish comprehension.
- Several other English questions were deterministic application prompts.
- The simulated caller reported one other adult and three children, inconsistent with the expected household size. The Spanish fixture is less explicit about the separated partner's household membership than the English fixture; this is an additional fixture/caller confound.
- A Spanish income answer led to an empty assistant turn at the deterministic income step, without another Gemma request. The client then raised “The intake bot produced no text for the caller.”

Thus this does not establish that Gemma cannot handle Spanish, but **the current Spanish pipeline is not reliable or consistently Spanish**.

### 4. Raymond: keyword-selected question collected the wrong subject

The stored case description was about reducing child-support payments after losing a full-time job. The deterministic opener matched `job` and asked:

> Who is the employer or company involved?

The automated caller answered that he was not employed by any company; Gemma then called `record_adverse_parties` with an empty list. Patricia Ann Cooper and her phone number were missing at final validation.

Changing only the initial case-description wording to omit the job reference allowed a full pass. The known legal problem code was already `38 Support`. Relevant code: `PhoneLLMService._opening_prompt` in `src/intake_bot/bot.py`.

### 5. Vicky: income is defaulted to zero prematurely

In the diagnostic trace, the caller said:

> Vicky receives income.

The deterministic gate immediately recorded `No Household Income` with amount zero and advanced to assets, without asking for the amount or unknown child support. The baseline and diagnostic both failed the same four income comparisons.

A separate direct parser probe also shows that even the fixture's later full answer—“I get $1,200 a month from my job and I don't know how much child support I get.”—is interpreted as zero household income. The current `_income_value` implementation fills unmatched household members with zero-income entries; its employment category pattern does not cover this wording.

Relevant code: `_income_value` and the `record_income` deterministic branch in `src/intake_bot/bot.py`. This is not a Gemma extraction failure: the model is bypassed.

### 6. Angela: an additional DV/household failure remains

After the diagnostic locality fix, the caller identified Derek as the co-resident person who caused harm, then answered that one other adult and no children lived with her. The DV/household-composition path produced no assistant text and did not advance. This also happened without a new Gemma request. No application fix was attempted in this evaluation.

## Recommendation

Keep Gemma-4 as a viable candidate and retain the tool-stream fix. **Fix and regression-test the deterministic gating/normalization issues before judging model accuracy or comparing replacement models.** In particular, prevent “unknown/unparsed income” from silently becoming zero income.

Add permanent request/first-delta/completion timing and distinguish same-node tool validation from node transitions in the text-client wait logic. Investigate provider/network tail latency separately: short median latency does not make 17–25-second delays acceptable for voice intake.

After those fixes, rerun unchanged scenarios repeatedly, with explicit Spanish household facts and controlled idle intervals. This run alone is not a production-readiness verdict or a controlled cold-start experiment.

## Artifacts and reproduction

All paths below are relative to `intake-bot/`:

- `logs/gemma4-text-eval-2026-11-13/run.log`: baseline debug log.
- `logs/gemma4-text-eval-2026-11-13/results.json`: eight completed-state comparisons; Spanish's capped run has no completed snapshot/result entry.
- `logs/gemma4-text-eval-2026-11-13/state.json`: baseline completed-session states.
- `logs/gemma4-text-eval-2026-11-13/analysis.json`: per-request baseline timings and tool counts.
- `logs/gemma4-text-eval-2026-11-13/diagnostic/`: temporary caller fixtures, debug log, results, states, first-delta metrics, and turn-by-turn `observations.jsonl`.
- `logs/gemma4-text-eval-2026-11-13/probes.py`: direct deterministic-parser reproductions; its five assertions currently all fail, intentionally returning exit code 1. Results are in `probes.json` / `probes.log`.
- `run-baseline.py`, `run-diagnostic.py`, and `analyze-baseline.py` in the same artifact directory preserve the execution/analysis helpers. They contain environment-variable names and local paths, not credential values.

Both evaluation debug logs were checked against configured credential values; none were found. The logs contain the synthetic scenario intake data, so treat them as evaluation artifacts rather than production caller records.
