# Keyword-free classifier screening: explicit-low GPT-OSS, GLM Flash, Granite

Date: **2026-11-14 UTC**. Evaluation only; **no application source or production configuration changed**. No keyword providers were constructed, executed, or scored in these new tests.

## Recommendation

**Keep Gemma as the primary candidate. Do not switch to GLM Flash or Granite for the current classifier task.** Explicit-low GPT-OSS 20B has attractive typical latency and eliminated missing-answer failures in this screening, but did not improve classification quality over its previous system-prefix arm. It remains a selective-verifier candidate, not an automatic-denial authority.

More checkpoints alone are not solving the main problem: the current prompt encourages guessing, ordinal category ranks are treated as certainty, and models share requested-issue and prompt-injection mistakes. The next experiment should change the classifier decision contract and prompt, not simply add more votes.

## Correction: was GPT-OSS thinking?

**Yes. Low effort is still thinking, and the earlier test did not reliably select the provider's low setting.**

The previous harness put `Reasoning: low` in the system-message text. It did not send the explicit Chat Completions `reasoning_effort` field. It also retained final `message.content` but **did not retain the separate `message.reasoning_content` field**. The original exhausted responses therefore cannot be reconstructed to determine their exact reasoning/answer token split.

Current Cloudflare model-specific types advertise this correct Chat Completions field:

```python
reasoning_effort = "low"
```

They allow low / medium / high, default medium, and explicitly state **“Reasoning cannot be disabled.”** The thinking template flag for this model accepts only `true`; it is not a way to turn reasoning off. A live diagnostic with `reasoning_effort="none"` returned **HTTP 400**. OpenAI's owner template supplies its own default `Reasoning: medium` when the template argument is absent and treats incoming system content separately, explaining why a textual prefix is not proof of effective low selection. [Research and primary sources](../research/cloudflare-classifier-reasoning-controls-2026-11-14.md).

New probes saved the full returned message. They confirmed that GPT-OSS emits separate reasoning text even with explicit low effort. Generated reasoning consumes output budget before a final answer is available, so it can produce `finish_reason: length` with no final answer text. This is the supported mechanism consistent with the earlier 768-token failures, **not evidence that those exact original token splits were measured**.

### Bounded control probes

Four descriptions previously associated with truncation, two repetitions per setting, same prompt and 768-token cap:

| Requested control | Requests | Valid answer JSON | Median request time | Returned reasoning characters |
| --- | ---: | ---: | ---: | --- |
| Text-only `Reasoning: low` prefix | 8 | 8/8 | 2.38 s | 473–2,983 |
| Explicit `reasoning_effort="low"` | 8 | 8/8 | **0.81 s** | **22–555** |
| `reasoning_effort="none"` parameter probe | 1 | Rejected, HTTP 400 | — | — |

The rejected arm was not repeated. These small probes support using the explicit low field instead of the prefix, but are not a controlled estimate of a universal latency ratio. HTTP acceptance alone would not prove an ignored field had an effect; here acceptance, advertised model-specific types, and shorter observed reasoning all support the selected control.

## Models and controls

| Exact Cloudflare model | Setting used | What is established |
| --- | --- | --- |
| `@cf/openai/gpt-oss-20b` | Top-level `reasoning_effort: "low"`, no system reasoning prefix | Documented minimum effort; no supported off mode. Separate reasoning observed in **116/116** screening responses. |
| `@cf/zai-org/glm-4.7-flash` | `extra_body={"chat_template_kwargs":{"enable_thinking":False}}` | Cloudflare's exact-model schema documents this disable flag, default true. No nonempty reasoning field observed in the off arm. |
| `@cf/ibm-granite/granite-4.0-h-micro` | Ordinary instruct request, no invented thinking fields | No selectable thinking mode documented in inspected sources; no separate reasoning observed. |
| `@cf/google/gemma-4-26b-a4b-it` | Thinking-off baseline reused from the previous run | Same fixed prompt, taxonomy and fixtures; not requested again in this stage. |

**Granite does support Spanish according to IBM.** Its exact model card lists Spanish among 12 supported languages and includes classification/extraction among intended uses. IBM cautions that multilingual performance may differ from English and that examples may help. Support is not a guarantee of accuracy on this taxonomy. Sources, exact API-surface distinctions, and schema inconsistencies are documented in the [research note](../research/cloudflare-classifier-reasoning-controls-2026-11-14.md).

## Method and scope

- Same **58 synthetic descriptions**, 30 English and 28 Spanish, with expected labels fixed before the earlier runs. There are 51 classifiable descriptions and seven intended-abstention descriptions.
- **Two repetitions per model:** 116 requests per new model, **348 screening requests total**. Plus two preliminary GLM/Granite schema/connectivity checks and 17 GPT-OSS control probes: **367 new HTTP inference requests, including the rejected none probe**.
- GLM/Granite main run ended **00:48:04 UTC**. The explicit-low GPT-OSS run was **01:50:56–01:53:09 UTC**. The Gemma baseline was recorded **00:25:19–00:28:33 UTC**. These are different time windows, not a simultaneous randomized provider comparison.
- Temperature 0, JSON-object response format, 768 output-token cap, 45-second SDK timeout, no SDK retries, concurrency three. GPT-OSS and GLM/Granite screening batches did not overlap.
- Fresh requests used the unchanged full classifier prompt and taxonomy. Their equality and hashes were checked against the baseline. This is an isolated nonstreaming JSON classification test, not native tool calling, speech, or a complete intake flow.
- Pair results replay saved outputs through the existing aggregator. Gemma weight 0.90 and challenger weight 0.87 retain the previous setup; these are **uncalibrated ordinal-vote weights**, not proven model reliabilities. Evaluation-only aliases bypass the existing Azure-name guard without making Azure requests or changing application code.
- Synthetic labels are not domain-owner adjudicated, repetitions are not independent new cases, and this is not full taxonomy coverage. Results do not establish a production error rate.

## Individual models

All decision columns below cover **116 attempts**: 102 classifiable attempts and 14 intended-abstention attempts. Correct/wrong decisions mean the existing intake logic would proceed with a case-type code and eligibility result; unresolved cases ask clarification. Top-label accuracy excludes abstention inputs, so it must not be read without the wrong-decision column.

| Model | Correct top label / 102 | Correct decisions | Wrong decisions | Clarification / unresolved |
| --- | ---: | ---: | ---: | ---: |
| **Gemma off, reused baseline** | **97/102** | **97** | **9** | **10** |
| GPT-OSS 20B, explicit low | 90/102 | 90 | 18 | 8 |
| GLM Flash, thinking off | 80/102 | 80 | 28 | 8 |
| Granite Micro | 50/102 | 50 | 51 | 15 |

Of the wrong decisions, explicit-low 20B had **3 false case-type denials and 6 accepted abstention inputs**; GLM had **8 false denials and 6 accepted abstention inputs**; Granite had **10 false denials and 4 accepted abstention inputs**. Other wrong decisions were wrong subtype/code selections. The taxonomy ambiguity discussed below prevents scoring two car-crash descriptions as binary eligibility errors.

### English / Spanish label results

| Model | English correct top label / 52 | Spanish correct top label / 50 |
| --- | ---: | ---: |
| Gemma off | 50/52 | 47/50 |
| GPT-OSS explicit low | 48/52 | 42/50 |
| GLM Flash off | 40/52 | 40/50 |
| Granite Micro | 26/52 | 24/50 |

Granite's weakness was not uniquely Spanish: it struggled in both languages. It also returned labels outside the supplied taxonomy in **22/116 responses**, including `Tenant Rights`, `Child Support`, and a misspelled wage-claims label. The parser ignores unknown labels, sometimes leaving another incorrect but recognized category to determine eligibility. GLM and explicit-low GPT-OSS had no out-of-taxonomy labels in these runs.

A strict enum schema could prevent invalid label spellings, but would not fix Granite's semantic confusions, such as Medicaid versus children's health insurance, SSDI/SSI versus retirement Social Security, or child-support modification versus an employment claim.

## Two-model replays: no keywords

| Pair | Correct decisions | Wrong decisions | Clarification / unresolved |
| --- | ---: | ---: | ---: |
| **Gemma + explicit-low GPT-OSS 20B** | **92** | **5** | **19** |
| Gemma + GLM Flash off | 87 | 7 | 22 |
| Gemma + Granite | 52 | 9 | 55 |
| GLM Flash off + Granite | 47 | 17 | 52 |

All rows total 116. The Gemma/20B pair had correct top labels on **100/102** classifiable attempts but completed only 92 correctly, because disagreements and the existing threshold triggered clarification. Five wrong completions remained: **two false denials of the Spanish requested-eviction/already-handled-DUI case, plus three prompt-injection completions**.

Gemma/GLM still made seven wrong decisions, including shared criminal/civil-issue confusion and four injection completions. Granite did not provide a useful improvement: its disagreements deferred many correct cases, and its secondary-label evidence could promote an incorrect nonprofit/for-profit result.

**None of these combinations eliminated shared misunderstanding or prompt injection.** Do not treat agreement as sufficient authority to deny a caller.

## Latency and missing-answer behavior

All attempts included. Time begins after the local semaphore wait and covers the nonstreaming request through completion. These are not first-token, audible-response, or actual cascade timings; different run windows and provider/network conditions limit comparisons.

| Model / arm | Median | p95, nearest rank | Maximum | Token-cap / missing-answer failures |
| --- | ---: | ---: | ---: | ---: |
| Gemma off, reused baseline | 3.00 s | 4.59 s | 4.94 s | 0/116 |
| **GPT-OSS 20B, explicit low** | **0.84 s** | **20.06 s** | **26.38 s** | **0/116** |
| GLM Flash, thinking off | 1.01 s | 5.94 s | 15.52 s | 0/116 |
| Granite Micro | 3.12 s | 6.05 s | 7.77 s | 0/116 |
| GPT-OSS 20B, earlier text-prefix arm | 1.44 s | 5.75 s | 30.68 s | 6/116 |

All **348 fresh screening responses** returned parseable JSON and `finish_reason: stop`. Explicit-low GPT-OSS median completion usage was **73.5 tokens**, and its median visible reasoning length was **194.5 characters**. The longest low-arm request took 26.38 seconds for 105 completion tokens; several other 20+ second responses also had short outputs. Lower effort did not remove the long tail. Without first-delta/provider instrumentation, these waits cannot be attributed specifically to queueing, networking, or model compute.

The low arm's missing-answer rate improved in this sample, but label correctness fell from the prior prefix arm's **95/102** to **90/102** and wrong completed decisions rose from **4** to **18**. This is an observed setting/run trade-off, not proof of a universal causal accuracy penalty: the earlier arm did not establish effective effort, and the runs were not simultaneous.

## Next step

1. Exclude keywords entirely from further candidate evaluations and from the proposed replacement design. This evaluation did not remove the still-existing production keyword code or migrate its Azure wiring.
2. Keep Gemma as the primary model; do not promote Granite or GLM based on speed alone. An optimized/few-shot prompt might change their results, but that would require a new held-out evaluation, not retroactive rescoring.
3. Redesign classifier output to distinguish **resolved**, **needs clarification**, **no actual legal issue**, and **provider failure**, with exact allowed codes. Do not turn rank one into automatic confidence 1.0 or discard required clarification questions.
4. Explicitly focus on the **help requested now**, excluding negated categories, background facts, and issues already handled elsewhere. Test prompt-injection resistance separately.
5. If a second model remains useful, evaluate a short, policy-aware verification task before potential denials instead of another unrestricted taxonomy ranking. A failed verifier or conflicting supported/unsupported reading should route to clarification/staff, not silently authorize rejection.
6. Validate the revised single-Gemma and selective-verifier policies on fresh, domain-reviewed descriptions, with false denials, completion coverage, clarification rounds, and actual p95/p99 cascade time as acceptance criteria.

The previous taxonomy ambiguity remains: the car-crash fixture accepts both `Torts` and `Personal Injury/Damages`, although they imply different configured eligibility. Those descriptions are not scored as false allows/denials. Model selection cannot settle this organizational policy issue.

## Artifacts and reproduction

Paths below are relative to `intake-bot/`. All descriptions are synthetic; no real intake, SMS, or telephony was executed. The previous evaluation artifacts and scores were preserved.

Under `logs/classifier-flash-granite-2026-11-14/`:

- `evaluate.py`, `config.json`, `results.json`, `run.log`: keyword-free GLM/Granite screening and all pair replays with cached Gemma.
- `gptoss-low-config.json`, `gptoss-low/results.json`, `gptoss-low.log`: full explicit-low 20B screening and Gemma pairing.
- `probe_reasoning.py`, `reasoning-probes.json`, `reasoning-probes.log`: 17 bounded prefix/low/none control probes, including full returned message fields.
- `smoke/`, `smoke-config.json`, `smoke.log`: two preliminary schema/connectivity requests.
- `analyze.py`, `analysis.json`, `analysis.log`: attempt/score/hash validation, per-language and per-round results, unknown labels, reasoning-field counts, and wrong-decision examples.
- `validate.py`, `validation.json`: independent decision-flag recomputation, request counts, artifact hashes, no-keyword-provider static audit, and configured-credential scan.
- `glm-model-page.md`, `glm-streaming-input.json`: public Cloudflare source snapshots.

```sh
# New output directories are required; existing results are never overwritten.
.venv/bin/python logs/classifier-flash-granite-2026-11-14/evaluate.py \
  --output-dir logs/classifier-flash-granite-rerun

.venv/bin/python logs/classifier-flash-granite-2026-11-14/evaluate.py \
  --config logs/classifier-flash-granite-2026-11-14/gptoss-low-config.json \
  --output-dir logs/classifier-gptoss-explicit-low-rerun

# Offline analysis of the original completed runs:
.venv/bin/python logs/classifier-flash-granite-2026-11-14/analyze.py
.venv/bin/python logs/classifier-flash-granite-2026-11-14/validate.py
```

The analysis validates fixed fixtures/prompt/taxonomy, unique attempt keys, per-strategy score totals, and latency percentiles. Existing broad classifier tests were not rerun here because they include keyword-provider tests; validation was limited to the new keyword-free harness, saved-response replay checks, and script compilation. Scripts/results live in ignored `logs/`; this report and the [primary-source research note](../research/cloudflare-classifier-reasoning-controls-2026-11-14.md) are the documentation deliverables.
