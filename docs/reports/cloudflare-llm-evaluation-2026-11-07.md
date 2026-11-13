# Cloudflare intake model evaluation — November 7, 2026

## Decision summary

**Advance Gemma 4 with thinking off as the first shared English/Spanish candidate for an end-to-end pilot.** It passed every automated case in both languages, without the tool-output failures seen with GPT-OSS or the unconfirmed-name issue seen with PhoneLLM. This is a pilot recommendation, not production approval or proof of perfect Spanish.

| Question | Finding from this run |
| --- | --- |
| One model or separate EN/ES models? | **Start with one: Gemma 4, thinking off.** Splitting models did not improve automated accuracy over that baseline. |
| Why consider separate models? | **PhoneLLM EN + Gemma ES** offers faster English responses, but PhoneLLM needs a name-extraction fix and regression test first. |
| Does thinking help? | **Not for Gemma on these cases:** identical scores, substantially slower responses. GPT-OSS effort effects remain provider-unverified. |
| Best GPT-OSS alternative? | **120B requested-low/medium merits a compatibility investigation.** It had good scores and competitive latency, but occasionally returned protocol/reasoning text instead of structured tool calls. |
| Is GPT-OSS 20B bad at Spanish? | **Not established.** All 95 failures across EN/ES returned exactly the expected argument JSON as plain text, not an executable tool call. This is an interface-compliance failure, not evidence of incorrect extraction in those attempts. |

### Shortlist

1. **Default pilot:** `@cf/google/gemma-4-26b-a4b-it`, `enable_thinking=false`, for both languages.
2. **Latency challenger after correction:** `@cf/daily-co/phonellm-mini-alpha-2` for English, Gemma off for Spanish.
3. **Compatibility/Spanish-tail challenger:** `@cf/openai/gpt-oss-120b`, requested low for English and medium for Spanish, after resolving malformed/unstructured output and confirming effort handling.

Do not enable Gemma thinking for this workload based on this run. Do not deploy GPT-OSS 20B through the tested streaming interface without resolving its tool-call representation problem.

## Run and scoring

- **Run window:** November 7, 2026, 21:37:19–21:55:40 UTC; approximately 18 minutes 21 seconds.
- **Completed:** 663/663 requests; nine model/settings variants; 17 variant/language arms; 39 attempts per arm.
- **Cases:** 13 synthetic cases × three repetitions per language: 11 tool-extraction cases and two clarification/abstention cases. PhoneLLM was tested only in English.
- **Controls:** serial seeded shuffle, temperature 0, 2,048 output-token cap, 60-second per-attempt timeout, no retries.
- **Observed:** zero API exceptions; one output-cap truncation; 35 attempts longer than five seconds across all arms.
- **Integrity:** JSON and 663-line JSONL journal agree exactly; coverage and unique case/repetition keys verified; saved summaries recomputed and matched.

**A pass is not a complete conversational-quality grade.** Tool cases require the correct structured function call and exact typed arguments. Clarification cases only require no tool call, nonempty text and successful stream termination. They do not automatically grade language adherence, naturalness or whether the clarification asks the best question.

The cases use bounded benchmark schemas and fixed English system instructions specifying the conversation language. This is not a replay of the complete production guided flow, speech pipeline or tool execution.

## English results

All latency columns are **milliseconds, rounded**, and include **passed attempts only**. `>5s` counts **all 39 attempts**, including failures. TTFT is first content or tool-name/argument output, not time to first synthesized speech. GPT-OSS labels denote **requested**, not verified effective, effort.

| Variant | Automated passes | Exact tool passes | Median TTFT | Median total | p95 total | >5s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma off** | **39/39 (100.0%)** | **33/33** | **574** | **885** | **2,072** | 1 |
| PhoneLLM off | 36/39 (92.3%) | 30/33 | 462 | 595 | 869 | 0 |
| GPT-OSS 120B low | 38/39 (97.4%) | 32/33 | 619 | 845 | 1,528 | 0 |
| GPT-OSS 120B medium | 37/39 (94.9%) | 31/33 | 826 | 999 | 2,835 | 1 |
| GPT-OSS 120B high | 39/39 (100.0%) | 33/33 | 2,041 | 2,239 | 5,179 | 2 |
| Gemma on | 39/39 (100.0%) | 33/33 | 2,446 | 2,690 | 6,072 | 5 |
| GPT-OSS 20B low | 23/39 (59.0%) | 17/33 | 542 | 694 | 14,461 | 2 |
| GPT-OSS 20B medium | 25/39 (64.1%) | 19/33 | 630 | 724 | 14,551 | 2 |
| GPT-OSS 20B high | 24/39 (61.5%) | 18/33 | 609 | 740 | 1,174 | 1 |

**English tradeoff:** PhoneLLM's median successful completion was about **290 ms faster** than Gemma off, with a lower observed p95. However, all three repetitions of the household income-receivers case failed by inventing a surname. Gemma off is the stronger unmodified accuracy baseline; PhoneLLM is the stronger latency challenger.

GPT-OSS 120B low was slightly faster than Gemma off at median completion and had a lower observed p95, but one of 39 attempts failed to deliver an executable tool call. GPT-OSS 120B high matched Gemma's automated accuracy but took roughly 2.5× as long at median completion.

## Spanish results

Same timing definitions as the English table. PhoneLLM Spanish was **not tested**, not scored as a failure.

| Variant | Automated passes | Exact tool passes | Median TTFT | Median total | p95 total | >5s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma off** | **39/39 (100.0%)** | **33/33** | **539** | **881** | **3,942** | 0 |
| GPT-OSS 120B low | 36/39 (92.3%) | 30/33 | 662 | 815 | 1,826 | 0 |
| GPT-OSS 120B medium | 38/39 (97.4%) | 32/33 | 920 | 1,059 | 1,910 | 0 |
| GPT-OSS 120B high | 35/39 (89.7%) | 30/33 | 1,689 | 1,913 | 6,403 | 4 |
| Gemma on | 39/39 (100.0%) | 33/33 | 3,725 | 4,060 | 7,445 | 13 |
| GPT-OSS 20B low | 25/39 (64.1%) | 19/33 | 599 | 699 | 1,028 | 0 |
| GPT-OSS 20B medium | 24/39 (61.5%) | 18/33 | 656 | 776 | 2,967 | 2 |
| GPT-OSS 20B high | 18/39 (46.2%) | 12/33 | 586 | 634 | 4,124 | 2 |

**Spanish tradeoff:** Gemma off had the strongest automated accuracy and a subsecond median completion, but its observed p95 approached four seconds. GPT-OSS 120B medium had a lower observed p95 of approximately 1.9 seconds, with one tool-output failure. It is worth retesting after the interface problem is addressed, not treating as an already-safe substitute.

Gemma off's similar EN/ES medians and perfect automated tool scores provide **no reason in this small suite to require a separate Spanish checkpoint**. They do not establish equal fluency or equivalent performance on real Spanish calls.

## What failed — and what that means

All 109 failed attempts fall into three observable groups. The report retains the benchmark's original scores; diagnostic observations below do not retroactively turn failures into passes.

### 1. GPT-OSS 20B: correct argument text, missing executable tool calls

**95 failures across 234 requests.** Every failed response had an empty structured `tool_calls` list and a plain-text JSON object. In all 95, that object exactly matched the expected arguments, allowing the same receiver-order tolerance used by the scorer.

For example, sequence **51**, English code-switching, requested low:

```json
{"category":"Employment","amount":450,"period":"weekly","recipient_name":"Victoria Lynn Rodriguez"}
```

That content is correct **as data**, but arrived in assistant text with `finish_reason: stop`, not as a named executable function call. The tested adapter would not dispatch the intake function.

**Interpretation:** poor structured-tool delivery through this tested model/provider/interface combination. The data does not establish whether the root cause is model behavior, provider formatting, or tool parsing. Do not label these 95 failures as incorrect Spanish/English extraction, and do not silently parse arbitrary JSON prose into tool execution.

Tail latency also needs attention: the longest 20B attempt took **31.0 seconds** (sequence 196, Spanish, requested high, failed). Several English low/medium attempts took 14–29 seconds. The apparently attractive success-only median is not enough to qualify this arm.

### 2. GPT-OSS 120B: occasional protocol/reasoning text in the content channel

**11 failures across 234 requests.** All failed attempts had no structured tool call and contained raw protocol/channel markers in assistant text. Ten were tool-required cases; one was the Spanish unrelated-citizenship clarification at requested high, which exhausted the 2,048-token budget.

| Requested effort | English failures | Spanish failures |
| --- | --- | --- |
| Low | Citizenship: 1/3 | Language choice: 1/3; income correction: 1/3; income clarification: 1/3 |
| Medium | Income correction: 1/3; no-income household: 1/3 | Citizenship: 1/3 |
| High | None | Phone type: 1/3; citizenship: 1/3; no-income household: 1/3; unrelated-citizenship clarification: 1/3, truncated |

Evidence examples: sequences **318**, **354**, **517**, and **638**. Failures included malformed function syntax and exposed reasoning/protocol text rather than normal tool events. Do not send this content directly to TTS. The exact cause is not diagnosed by this report.

This is important even where the pass rate exceeds 97%: a voice intake assistant needs predictable executable calls and clean caller-facing output, not just mostly correct intent.

### 3. PhoneLLM: unconfirmed surname added to a household member

**Three failures across 39 requests**, all repetitions of English `income_receivers` (sequences **231**, **551**, **631**).

| Field | Expected | Returned |
| --- | --- | --- |
| `receivers` | `["Victoria Lynn Rodriguez", "Michael"]` | `["Victoria Lynn Rodriguez", "Michael Rodriguez"]` |

Michael's surname was not supplied. All other PhoneLLM cases passed. This concentrates the observed failure in one behavior rather than demonstrating broad English weakness, but it is still an actual exact-extraction failure under the fixture's confirmed-name rule.

Before selecting PhoneLLM for English, test stronger confirmed-name instructions and deterministic matching against confirmed household members; never assume the invented surname is correct. Re-evaluate both accuracy and latency after any change.

## Thinking: latency/token overhead without demonstrated benefit here

### Gemma

Thinking on and off both achieved **78/78 automated passes** across EN/ES, but thinking on was slower:

| Metric | Thinking off | Thinking on |
| --- | ---: | ---: |
| English median total | 885 ms | 2,690 ms — **3.0× slower** |
| Spanish median total | 881 ms | 4,060 ms — **4.6× slower** |
| Attempts >5 seconds, EN + ES | 1/78 | 18/78 |
| Mean returned completion tokens, EN + ES | 26.8 | 190.0 |

**Keep Gemma thinking off for this benchmark workload.** More difficult unseen tasks might produce a different accuracy tradeoff; this suite did not.

### GPT-OSS

The run used the owner-documented system prefixes `Reasoning: low`, `medium`, and `high`, **not a verified Cloudflare streaming effort parameter**. The Cloudflare streaming/sync input schemas do not expose that field; the supplied batch schema exposes `requests[].reasoning.effort`, which is a different interface.

GPT-OSS 120B's mean returned completion tokens rose from **68.5 → 102.1 → 281.3** as requested effort increased. This is consistent with the instructions influencing output, but **does not prove Cloudflare enforced a particular internal reasoning setting**. No model arm returned separate `reasoning_tokens` usage in this run. Treat these as requested-effort comparisons, not calibrated effective-effort measurements.

## Shared versus separate models

The saved report contains 72 matched routing pairs. The following are useful decision candidates, not an exhaustive ranking. Weighting is the run's **50% EN / 50% ES** assumption.

**Weighted mean total below is a blend of successful-response means, not expected latency including failures, a pooled percentile, or end-to-end call latency.** Per-language pass rates and tails must be considered alongside it.

| English | Spanish | Strategy | EN / ES pass rate | Weighted pass rate | Weighted valid mean total |
| --- | --- | --- | ---: | ---: | ---: |
| **Gemma off** | **Gemma off** | **Shared checkpoint** | **100.0% / 100.0%** | **100.0%** | **1,075 ms** |
| PhoneLLM off | Gemma off | Split | 92.3% / 100.0% | 96.2% | 847 ms |
| GPT-OSS 120B low | Gemma off | Split | 97.4% / 100.0% | 98.7% | 1,003 ms |
| Gemma off | GPT-OSS 120B medium | Split | 100.0% / 97.4% | 98.7% | 1,104 ms |
| GPT-OSS 120B low | GPT-OSS 120B low | Shared checkpoint/settings | 97.4% / 92.3% | 94.9% | 900 ms |
| GPT-OSS 120B low | GPT-OSS 120B medium | Shared checkpoint, language-specific effort request | 97.4% / 97.4% | 97.4% | 1,032 ms |

**Recommendation:** start with shared Gemma off. PhoneLLM EN + Gemma ES lowers the success-conditioned weighted mean by about **228 ms**, but sacrifices measured English exactness and adds routing complexity. The small run does not justify accepting those failures for that speed gain without correcting and revalidating the behavior.

If Spanish tail latency becomes the limiting requirement, keep 120B requested-medium on the follow-up list: its observed Spanish p95 was lower than Gemma's, but it is not yet interface-reliable. No production language-routing change has been made.

## Manual text review and remaining uncertainties

Review of the saved Gemma-off clarification responses found:

- The three English unrelated-citizenship responses repeated “Are you a US citizen?”; the three Spanish responses repeated the equivalent question in Spanish. None invoked a tool.
- English missing-income responses asked for both amount and frequency.
- Spanish missing-income responses stayed in Spanish. Two of three asked specifically for **monthly** income, while one explicitly asked amount and frequency. Check whether that monthly framing matches the desired guided flow; the automated scorer does not adjudicate it.

These are observations of six clarification responses per language for Gemma off, **not bilingual-human validation of all turns or a fluency score**. The benchmark's tool-only turns do not test spoken Spanish generation.

Other limits:

- Only three repetitions per case; 39 observations per language/variant. The p95 is an empirical nearest-rank statistic, not a reliable production tail guarantee.
- For example, 120B high Spanish has a **6,403 ms success-only p95**, but its **all-attempt p95 is 9,178 ms**, with a 10,343 ms truncated attempt. Selective latency statistics must not hide failures.
- A perfect 39/39 result on this narrow synthetic suite is not proof of 100% real-world reliability. Repeated fixtures do not represent 39 distinct caller situations.
- Tool execution, full guided-state transitions, noisy STT, audio quality, real caller interruptions, concurrency and TTS playback were not measured.
- TTFT can include inline protocol/reasoning content on failing GPT-OSS responses. It must not be read as time to clean speakable content.
- Token usage is available, but this report does not estimate dollar cost; pricing and provider billing treatment were not validated here.

## Follow-up checklist

- [ ] Pilot Gemma off in the actual EN/ES guided flow with STT, TTS and tool dispatch; include longer conversations and noisy transcripts.
- [ ] Obtain bilingual review of Spanish prompts, clarification quality and language adherence, including the monthly-income phrasing.
- [ ] Reproduce PhoneLLM's confirmed-name failure; test a correction without loosening exactness or inventing household identity data.
- [ ] Investigate GPT-OSS structured-tool delivery and protocol leakage on the failing cases. Keep original scores; rerun as a separate experiment after any fix.
- [ ] Confirm GPT-OSS streaming effort behavior with the provider, or use a separately labeled documented batch-effort accuracy study without conflating it with streaming latency.
- [ ] Run a larger repeated finalist comparison at different times and under representative load, with explicit per-language accuracy and voice-latency thresholds.

## Provenance

Raw-result links refer to local files under `intake-bot/logs/`; those artifacts may not be included in a repository clone.

- [Raw JSON results](../../logs/cloudflare_llm_eval.json)
- [Per-attempt JSONL journal](../../logs/cloudflare_llm_eval.jsonl)
- [Benchmark usage and methodology](../cloudflare-llm-evaluations.md)
- Source JSON SHA-256: `d33a71fc3cdcb544abda02f0ee5dc81fac0d1636627d3f012cd9bebf20e2858a`
- Recorded fixture SHA-256: `14d51537d58d27a0924fc08406b037fbb976131451b791dd700410cfd0e15a79`

Exact model IDs: `@cf/google/gemma-4-26b-a4b-it`, `@cf/daily-co/phonellm-mini-alpha-2`, `@cf/openai/gpt-oss-120b`, and `@cf/openai/gpt-oss-20b`. All scores above refer to this one saved run. No new inference requests were made to prepare this report.
